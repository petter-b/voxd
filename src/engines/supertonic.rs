use std::collections::BTreeMap;
use std::path::Path;
use std::sync::{Arc, Mutex};

use anyhow::{Context, Result, bail};
use async_trait::async_trait;
use ndarray::{Array, Array3};
use ort::session::Session;
use ort::value::Value;
use rand_distr::{Distribution, Normal};
use serde::Deserialize;
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;
use tracing::info;
use unicode_normalization::UnicodeNormalization;

use crate::audio::split_text_chunks;
use crate::config::ThreadingConfig;
use crate::engines::build_ort_session;
use crate::error::{VoxError, VoxResult};
use crate::traits::{AudioChunk, AudioChunkStream, SynthesizeRequest, TtsEngine};

const AVAILABLE_LANGS: &[&str] = &[
    "en", "ko", "ja", "ar", "bg", "cs", "da", "de", "el", "es", "et", "fi", "fr", "hi", "hr", "hu",
    "id", "it", "lt", "lv", "nl", "pl", "pt", "ro", "ru", "sk", "sl", "sv", "tr", "uk", "vi", "na",
];

#[derive(Debug, Clone, Deserialize)]
struct SupertonicConfig {
    ae: AeConfig,
    ttl: TtlConfig,
}

#[derive(Debug, Clone, Deserialize)]
struct AeConfig {
    sample_rate: u32,
    base_chunk_size: usize,
}

#[derive(Debug, Clone, Deserialize)]
struct TtlConfig {
    chunk_compress_factor: usize,
    latent_dim: usize,
}

#[derive(Debug, Deserialize)]
struct VoiceStyleFile {
    style_ttl: StyleTensorJson,
    style_dp: StyleTensorJson,
}

#[derive(Debug, Deserialize)]
struct StyleTensorJson {
    data: Vec<Vec<Vec<f32>>>,
    dims: Vec<usize>,
}

#[derive(Clone)]
struct VoiceStyle {
    ttl: Array3<f32>,
    dp: Array3<f32>,
}

struct SupertonicSessions {
    dp: Session,
    text_enc: Session,
    vector_est: Session,
    vocoder: Session,
}

/// Supertone Supertonic 3 ONNX TTS engine (31 languages including Swedish, 44.1 kHz).
pub struct SupertonicOnnxEngine {
    alias: String,
    cfg: SupertonicConfig,
    indexer: Vec<i64>,
    voices: BTreeMap<String, VoiceStyle>,
    default_voice: String,
    default_language: String,
    total_steps: usize,
    sessions: Arc<Mutex<SupertonicSessions>>,
}

struct ChunkSynthParams<'a> {
    cfg: &'a SupertonicConfig,
    indexer: &'a [i64],
    style: &'a VoiceStyle,
    lang: &'a str,
    total_steps: usize,
    speed: f32,
}

impl SupertonicOnnxEngine {
    pub fn load(
        alias: String,
        onnx_dir: &Path,
        voices_dir: &Path,
        default_voice: String,
        default_language: String,
        total_steps: usize,
        threading: &ThreadingConfig,
    ) -> Result<Self> {
        let cfg: SupertonicConfig = serde_json::from_str(
            &std::fs::read_to_string(onnx_dir.join("tts.json"))
                .with_context(|| format!("failed reading {}/tts.json", onnx_dir.display()))?,
        )
        .context("failed parsing Supertonic tts.json")?;

        let indexer: Vec<i64> = serde_json::from_str(
            &std::fs::read_to_string(onnx_dir.join("unicode_indexer.json")).with_context(|| {
                format!("failed reading {}/unicode_indexer.json", onnx_dir.display())
            })?,
        )
        .context("failed parsing Supertonic unicode_indexer.json")?;

        let dp = build_ort_session(onnx_dir.join("duration_predictor.onnx"), threading)?;
        let text_enc = build_ort_session(onnx_dir.join("text_encoder.onnx"), threading)?;
        let vector_est = build_ort_session(onnx_dir.join("vector_estimator.onnx"), threading)?;
        let vocoder = build_ort_session(onnx_dir.join("vocoder.onnx"), threading)?;

        let mut voices = BTreeMap::new();
        for entry in std::fs::read_dir(voices_dir)
            .with_context(|| format!("failed reading voices dir {}", voices_dir.display()))?
        {
            let entry = entry?;
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) != Some("json") {
                continue;
            }
            let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
                continue;
            };
            let parsed: VoiceStyleFile = serde_json::from_str(&std::fs::read_to_string(&path)?)
                .with_context(|| format!("failed parsing voice style {}", path.display()))?;
            let ttl = tensor_from_json(&parsed.style_ttl)?;
            let dp_tensor = tensor_from_json(&parsed.style_dp)?;
            voices.insert(stem.to_string(), VoiceStyle { ttl, dp: dp_tensor });
        }

        if voices.is_empty() {
            bail!(
                "no Supertonic voice style JSON files found in {}",
                voices_dir.display()
            );
        }

        info!(
            alias = %alias,
            sample_rate = cfg.ae.sample_rate,
            voices = ?voices.keys().collect::<Vec<_>>(),
            "loaded Supertonic 3 ONNX engine"
        );

        Ok(Self {
            alias,
            cfg,
            indexer,
            voices,
            default_voice,
            default_language,
            total_steps: total_steps.max(1),
            sessions: Arc::new(Mutex::new(SupertonicSessions {
                dp,
                text_enc,
                vector_est,
                vocoder,
            })),
        })
    }

    fn resolve_voice(&self, requested: Option<&str>) -> VoxResult<VoiceStyle> {
        let name = requested
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(&self.default_voice);
        self.voices
            .get(name)
            .or_else(|| self.voices.get(&self.default_voice))
            .or_else(|| self.voices.values().next())
            .cloned()
            .ok_or_else(|| VoxError::NotFound(format!("Supertonic voice '{name}' not found")))
    }

    fn synthesize_chunk_sync(
        sessions: &mut SupertonicSessions,
        params: &ChunkSynthParams<'_>,
        text: &str,
    ) -> VoxResult<Vec<f32>> {
        let cfg = params.cfg;
        let indexer = params.indexer;
        let style = params.style;
        let lang = params.lang;
        let total_steps = params.total_steps;
        let speed = params.speed;
        let processed = preprocess_text(text, lang);
        let unicode_vals: Vec<usize> = processed.chars().map(|c| c as usize).collect();
        let len = unicode_vals.len().max(1);
        let mut text_ids = vec![0_i64; len];
        for (i, &v) in unicode_vals.iter().enumerate() {
            text_ids[i] = indexer.get(v).copied().unwrap_or(-1);
        }

        let text_ids_arr = Array::from_shape_vec((1, len), text_ids)
            .map_err(|e| VoxError::Internal(format!("text_ids shape: {e}")))?;
        let text_mask = Array3::<f32>::ones((1, 1, len));

        let text_ids_val = Value::from_array(text_ids_arr)
            .map_err(|e| VoxError::Internal(format!("ort text_ids: {e}")))?;
        let text_mask_val = Value::from_array(text_mask.clone())
            .map_err(|e| VoxError::Internal(format!("ort text_mask: {e}")))?;
        let style_dp_val = Value::from_array(style.dp.clone())
            .map_err(|e| VoxError::Internal(format!("ort style_dp: {e}")))?;

        let dp_out = sessions
            .dp
            .run(ort::inputs! {
                "text_ids" => &text_ids_val,
                "style_dp" => &style_dp_val,
                "text_mask" => &text_mask_val,
            })
            .map_err(|e| VoxError::Internal(format!("supertonic dp run: {e}")))?;
        let (_, dur_slice) = dp_out["duration"]
            .try_extract_tensor::<f32>()
            .map_err(|e| VoxError::Internal(format!("supertonic dp extract: {e}")))?;
        let duration_sec = (dur_slice.first().copied().unwrap_or(1.0) / speed.max(0.25)).max(0.05);

        let style_ttl_val = Value::from_array(style.ttl.clone())
            .map_err(|e| VoxError::Internal(format!("ort style_ttl: {e}")))?;
        let enc_out = sessions
            .text_enc
            .run(ort::inputs! {
                "text_ids" => &text_ids_val,
                "style_ttl" => &style_ttl_val,
                "text_mask" => &text_mask_val,
            })
            .map_err(|e| VoxError::Internal(format!("supertonic text_enc run: {e}")))?;
        let (enc_shape, enc_data) = enc_out["text_emb"]
            .try_extract_tensor::<f32>()
            .map_err(|e| VoxError::Internal(format!("supertonic text_emb extract: {e}")))?;
        let text_emb = Array3::from_shape_vec(
            (
                enc_shape[0] as usize,
                enc_shape[1] as usize,
                enc_shape[2] as usize,
            ),
            enc_data.to_vec(),
        )
        .map_err(|e| VoxError::Internal(format!("supertonic text_emb shape: {e}")))?;

        let wav_len = (duration_sec * cfg.ae.sample_rate as f32).ceil() as usize;
        let chunk_size = cfg.ae.base_chunk_size * cfg.ttl.chunk_compress_factor;
        let latent_len = wav_len.div_ceil(chunk_size).max(1);
        let latent_dim = cfg.ttl.latent_dim * cfg.ttl.chunk_compress_factor;

        let mut rng = rand::rng();
        let normal = Normal::new(0.0_f32, 1.0_f32)
            .map_err(|e| VoxError::Internal(format!("normal dist: {e}")))?;
        let mut xt =
            Array3::from_shape_fn((1, latent_dim, latent_len), |_| normal.sample(&mut rng));
        let latent_mask = Array3::<f32>::ones((1, 1, latent_len));
        let total_step_val = Value::from_array(Array::from_elem(1, total_steps as f32))
            .map_err(|e| VoxError::Internal(format!("ort total_step: {e}")))?;
        let text_emb_val = Value::from_array(text_emb)
            .map_err(|e| VoxError::Internal(format!("ort text_emb: {e}")))?;
        let latent_mask_val = Value::from_array(latent_mask)
            .map_err(|e| VoxError::Internal(format!("ort latent_mask: {e}")))?;

        for step in 0..total_steps {
            let xt_val = Value::from_array(xt.clone())
                .map_err(|e| VoxError::Internal(format!("ort xt: {e}")))?;
            let current_step_val = Value::from_array(Array::from_elem(1, step as f32))
                .map_err(|e| VoxError::Internal(format!("ort current_step: {e}")))?;

            let est_out = sessions
                .vector_est
                .run(ort::inputs! {
                    "noisy_latent" => &xt_val,
                    "text_emb" => &text_emb_val,
                    "style_ttl" => &style_ttl_val,
                    "latent_mask" => &latent_mask_val,
                    "text_mask" => &text_mask_val,
                    "current_step" => &current_step_val,
                    "total_step" => &total_step_val,
                })
                .map_err(|e| VoxError::Internal(format!("supertonic vector_est run: {e}")))?;
            let (d_shape, d_data) = est_out["denoised_latent"]
                .try_extract_tensor::<f32>()
                .map_err(|e| VoxError::Internal(format!("supertonic denoised extract: {e}")))?;
            xt = Array3::from_shape_vec(
                (
                    d_shape[0] as usize,
                    d_shape[1] as usize,
                    d_shape[2] as usize,
                ),
                d_data.to_vec(),
            )
            .map_err(|e| VoxError::Internal(format!("supertonic denoised shape: {e}")))?;
        }

        let final_latent_val = Value::from_array(xt)
            .map_err(|e| VoxError::Internal(format!("ort final_latent: {e}")))?;
        let voc_out = sessions
            .vocoder
            .run(ort::inputs! { "latent" => &final_latent_val })
            .map_err(|e| VoxError::Internal(format!("supertonic vocoder run: {e}")))?;
        let (_, wav_slice) = voc_out["wav_tts"]
            .try_extract_tensor::<f32>()
            .map_err(|e| VoxError::Internal(format!("supertonic wav extract: {e}")))?;
        let actual_len = wav_len.min(wav_slice.len());
        Ok(wav_slice[..actual_len].to_vec())
    }
}

#[async_trait]
impl TtsEngine for SupertonicOnnxEngine {
    fn id(&self) -> &str {
        &self.alias
    }

    fn sample_rate(&self) -> u32 {
        self.cfg.ae.sample_rate
    }

    fn voices(&self) -> Vec<String> {
        self.voices.keys().cloned().collect()
    }

    async fn synthesize_stream(&self, req: SynthesizeRequest) -> VoxResult<AudioChunkStream> {
        let style = self.resolve_voice(req.voice.as_deref())?;
        let lang = req
            .language
            .as_deref()
            .map(str::trim)
            .filter(|l| AVAILABLE_LANGS.contains(l))
            .unwrap_or(&self.default_language)
            .to_string();
        let chunks = split_text_chunks(&req.text, 260);
        let cfg = self.cfg.clone();
        let indexer = self.indexer.clone();
        let sessions = self.sessions.clone();
        let total_steps = self.total_steps;
        let speed = req.speed;

        let (tx, rx) = mpsc::channel::<VoxResult<AudioChunk>>(4);
        tokio::task::spawn_blocking(move || {
            let mut guard = match sessions.lock() {
                Ok(g) => g,
                Err(_) => {
                    let _ = tx.blocking_send(Err(VoxError::Internal(
                        "supertonic session mutex poisoned".into(),
                    )));
                    return;
                }
            };
            let params = ChunkSynthParams {
                cfg: &cfg,
                indexer: &indexer,
                style: &style,
                lang: &lang,
                total_steps,
                speed,
            };
            for chunk_text in chunks {
                let res =
                    Self::synthesize_chunk_sync(&mut guard, &params, &chunk_text).map(|samples| {
                        AudioChunk {
                            samples,
                            sample_rate: cfg.ae.sample_rate,
                        }
                    });
                if tx.blocking_send(res).is_err() {
                    break;
                }
            }
        });

        Ok(Box::pin(ReceiverStream::new(rx)))
    }
}

fn tensor_from_json(t: &StyleTensorJson) -> Result<Array3<f32>> {
    if t.dims.len() != 3 {
        bail!("expected 3D Supertonic style tensor, got {:?}", t.dims);
    }
    let mut flat = Vec::with_capacity(t.dims[0] * t.dims[1] * t.dims[2]);
    for d0 in &t.data {
        for d1 in d0 {
            flat.extend_from_slice(d1);
        }
    }
    Array3::from_shape_vec((t.dims[0], t.dims[1], t.dims[2]), flat)
        .context("failed reshaping Supertonic style tensor")
}

fn preprocess_text(text: &str, lang: &str) -> String {
    let mut s: String = text.nfkd().collect();
    for (from, to) in [
        ("–", "-"),
        ("‑", "-"),
        ("—", "-"),
        ("“", "\""),
        ("”", "\""),
        ("‘", "'"),
        ("’", "'"),
    ] {
        s = s.replace(from, to);
    }
    let collapsed = s.split_whitespace().collect::<Vec<_>>().join(" ");
    let mut trimmed = collapsed.trim().to_string();
    if !trimmed.is_empty() && !trimmed.ends_with(['.', '!', '?', ';', ':']) {
        trimmed.push('.');
    }
    format!("<{lang}>{trimmed}</{lang}>")
}
