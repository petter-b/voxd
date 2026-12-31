use std::collections::BTreeMap;
use std::path::Path;
use std::sync::{Arc, Mutex};

use anyhow::{Context, Result, bail};
use async_trait::async_trait;
use ndarray::{Array, Array3};
use ort::session::Session;
use ort::tensor::PrimitiveTensorElementType;
use ort::value::{DynValue, OwnedTensorArrayData, Tensor};
use rand_distr::{Distribution, Normal};
use serde::Deserialize;
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;
use tracing::info;
use unicode_normalization::UnicodeNormalization;

use crate::audio::split_text_chunks;
use crate::config::ThreadingConfig;
use crate::engines::{build_ort_session, dim_to_usize};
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
    /// Load Supertonic 3 ONNX models, config, unicode indexer, and voice styles from disk.
    ///
    /// # Errors
    /// Returns an error if any required ONNX model, JSON config, or voice style is missing or invalid.
    pub fn load(
        alias: String,
        onnx_dir: &Path,
        voices_dir: &Path,
        default_voice: String,
        default_language: String,
        total_steps: usize,
        threading: &ThreadingConfig,
    ) -> Result<Self> {
        let cfg: SupertonicConfig = load_json(&onnx_dir.join("tts.json"))?;
        let indexer: Vec<i64> = load_json(&onnx_dir.join("unicode_indexer.json"))?;
        let sessions = load_sessions(onnx_dir, threading)?;
        let voices = load_voice_styles(voices_dir)?;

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
            sessions: Arc::new(Mutex::new(sessions)),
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
        let (text_ids_val, text_mask_val) = encode_text_ids(text, params.lang, params.indexer)?;
        let duration_sec = predict_duration(
            &mut sessions.dp,
            &text_ids_val,
            &text_mask_val,
            &params.style.dp,
            params.speed,
        )?;
        let style_ttl_val = to_ort_value(params.style.ttl.clone(), "style_ttl")?;
        let text_emb_val = encode_text_embeddings(
            &mut sessions.text_enc,
            &text_ids_val,
            &style_ttl_val,
            &text_mask_val,
        )?;
        let wav_len = duration_to_samples(duration_sec, params.cfg.ae.sample_rate);
        let denoised = denoise_latent(
            &mut sessions.vector_est,
            params.cfg,
            wav_len,
            &text_emb_val,
            &style_ttl_val,
            &text_mask_val,
            params.total_steps,
        )?;
        run_vocoder(&mut sessions.vocoder, denoised, wav_len)
    }
}

fn load_json<T: for<'de> Deserialize<'de>>(path: &Path) -> Result<T> {
    let raw = std::fs::read_to_string(path)
        .with_context(|| format!("failed reading {}", path.display()))?;
    serde_json::from_str(&raw).with_context(|| format!("failed parsing {}", path.display()))
}

fn load_sessions(onnx_dir: &Path, threading: &ThreadingConfig) -> Result<SupertonicSessions> {
    Ok(SupertonicSessions {
        dp: build_ort_session(onnx_dir.join("duration_predictor.onnx"), threading)?,
        text_enc: build_ort_session(onnx_dir.join("text_encoder.onnx"), threading)?,
        vector_est: build_ort_session(onnx_dir.join("vector_estimator.onnx"), threading)?,
        vocoder: build_ort_session(onnx_dir.join("vocoder.onnx"), threading)?,
    })
}

fn load_voice_styles(voices_dir: &Path) -> Result<BTreeMap<String, VoiceStyle>> {
    let mut voices = BTreeMap::new();
    for entry in std::fs::read_dir(voices_dir)
        .with_context(|| format!("failed reading voices dir {}", voices_dir.display()))?
    {
        let path = entry?.path();
        if path.extension().and_then(|e| e.to_str()) != Some("json") {
            continue;
        }
        let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
            continue;
        };
        let parsed: VoiceStyleFile = load_json(&path)?;
        voices.insert(
            stem.to_string(),
            VoiceStyle {
                ttl: tensor_from_json(&parsed.style_ttl)?,
                dp: tensor_from_json(&parsed.style_dp)?,
            },
        );
    }
    if voices.is_empty() {
        bail!(
            "no Supertonic voice style JSON files found in {}",
            voices_dir.display()
        );
    }
    Ok(voices)
}

fn encode_text_ids(
    text: &str,
    lang: &str,
    indexer: &[i64],
) -> VoxResult<(ort::value::DynValue, ort::value::DynValue)> {
    let processed = preprocess_text(text, lang);
    let len = processed.chars().count().max(1);
    let mut text_ids = vec![0_i64; len];
    for (slot, ch) in text_ids.iter_mut().zip(processed.chars()) {
        *slot = indexer.get(ch as usize).copied().unwrap_or(-1);
    }
    let ids_arr = Array::from_shape_vec((1, len), text_ids)
        .map_err(|e| VoxError::Internal(format!("text_ids shape: {e}")))?;
    let mask_arr = Array3::<f32>::ones((1, 1, len));
    Ok((
        to_ort_value(ids_arr, "text_ids")?,
        to_ort_value(mask_arr, "text_mask")?,
    ))
}

fn predict_duration(
    dp: &mut Session,
    text_ids_val: &ort::value::DynValue,
    text_mask_val: &ort::value::DynValue,
    style_dp: &Array3<f32>,
    speed: f32,
) -> VoxResult<f32> {
    let style_dp_val = to_ort_value(style_dp.clone(), "style_dp")?;
    let dp_out = dp
        .run(ort::inputs! {
            "text_ids" => text_ids_val,
            "style_dp" => &style_dp_val,
            "text_mask" => text_mask_val,
        })
        .map_err(|e| VoxError::Internal(format!("supertonic dp run: {e}")))?;
    let dur_tensor = dp_out
        .get("duration")
        .ok_or_else(|| VoxError::Internal("supertonic dp missing 'duration' output".into()))?;
    let (_, dur_slice) = dur_tensor
        .try_extract_tensor::<f32>()
        .map_err(|e| VoxError::Internal(format!("supertonic dp extract: {e}")))?;
    Ok((dur_slice.first().copied().unwrap_or(1.0) / speed.max(0.25)).max(0.05))
}

fn encode_text_embeddings(
    text_enc: &mut Session,
    text_ids_val: &ort::value::DynValue,
    style_ttl_val: &ort::value::DynValue,
    text_mask_val: &ort::value::DynValue,
) -> VoxResult<ort::value::DynValue> {
    let enc_out = text_enc
        .run(ort::inputs! {
            "text_ids" => text_ids_val,
            "style_ttl" => style_ttl_val,
            "text_mask" => text_mask_val,
        })
        .map_err(|e| VoxError::Internal(format!("supertonic text_enc run: {e}")))?;
    let emb_tensor = enc_out.get("text_emb").ok_or_else(|| {
        VoxError::Internal("supertonic text_enc missing 'text_emb' output".into())
    })?;
    let (shape, data) = emb_tensor
        .try_extract_tensor::<f32>()
        .map_err(|e| VoxError::Internal(format!("supertonic text_emb extract: {e}")))?;
    let arr = extract_array3(shape, data, "text_emb")?;
    to_ort_value(arr, "text_emb")
}

fn denoise_latent(
    vector_est: &mut Session,
    cfg: &SupertonicConfig,
    wav_len: usize,
    text_emb_val: &ort::value::DynValue,
    style_ttl_val: &ort::value::DynValue,
    text_mask_val: &ort::value::DynValue,
    total_steps: usize,
) -> VoxResult<Array3<f32>> {
    let chunk_size = (cfg.ae.base_chunk_size * cfg.ttl.chunk_compress_factor).max(1);
    let latent_len = wav_len.div_ceil(chunk_size).max(1);
    let latent_dim = cfg.ttl.latent_dim * cfg.ttl.chunk_compress_factor;

    let mut rng = rand::rng();
    let normal = Normal::new(0.0_f32, 1.0_f32)
        .map_err(|e| VoxError::Internal(format!("normal dist: {e}")))?;
    let mut xt = Array3::from_shape_fn((1, latent_dim, latent_len), |_| normal.sample(&mut rng));
    let latent_mask_val = to_ort_value(Array3::<f32>::ones((1, 1, latent_len)), "latent_mask")?;
    let total_step_val =
        to_ort_value(Array::from_elem(1, usize_to_f32(total_steps)), "total_step")?;

    let ctx = DenoiseContext {
        text_emb: text_emb_val,
        style_ttl: style_ttl_val,
        latent_mask: &latent_mask_val,
        text_mask: text_mask_val,
        total_step: &total_step_val,
    };
    for step in 0..total_steps {
        xt = run_denoise_step(vector_est, xt, step, &ctx)?;
    }
    Ok(xt)
}

struct DenoiseContext<'a> {
    text_emb: &'a DynValue,
    style_ttl: &'a DynValue,
    latent_mask: &'a DynValue,
    text_mask: &'a DynValue,
    total_step: &'a DynValue,
}

fn run_denoise_step(
    vector_est: &mut Session,
    xt: Array3<f32>,
    step: usize,
    ctx: &DenoiseContext<'_>,
) -> VoxResult<Array3<f32>> {
    let xt_val = to_ort_value(xt, "noisy_latent")?;
    let cur_step_val = to_ort_value(Array::from_elem(1, usize_to_f32(step)), "current_step")?;
    let est_out = vector_est
        .run(ort::inputs! {
            "noisy_latent" => &xt_val,
            "text_emb" => ctx.text_emb,
            "style_ttl" => ctx.style_ttl,
            "latent_mask" => ctx.latent_mask,
            "text_mask" => ctx.text_mask,
            "current_step" => &cur_step_val,
            "total_step" => ctx.total_step,
        })
        .map_err(|e| VoxError::Internal(format!("supertonic vector_est run: {e}")))?;
    let den_tensor = est_out.get("denoised_latent").ok_or_else(|| {
        VoxError::Internal("supertonic vector_est missing 'denoised_latent' output".into())
    })?;
    let (shape, data) = den_tensor
        .try_extract_tensor::<f32>()
        .map_err(|e| VoxError::Internal(format!("supertonic denoised extract: {e}")))?;
    extract_array3(shape, data, "denoised_latent")
}

fn run_vocoder(vocoder: &mut Session, xt: Array3<f32>, wav_len: usize) -> VoxResult<Vec<f32>> {
    let final_latent_val = to_ort_value(xt, "final_latent")?;
    let voc_out = vocoder
        .run(ort::inputs! { "latent" => &final_latent_val })
        .map_err(|e| VoxError::Internal(format!("supertonic vocoder run: {e}")))?;
    let wav_tensor = voc_out
        .get("wav_tts")
        .ok_or_else(|| VoxError::Internal("supertonic vocoder missing 'wav_tts' output".into()))?;
    let (_, wav_slice) = wav_tensor
        .try_extract_tensor::<f32>()
        .map_err(|e| VoxError::Internal(format!("supertonic wav extract: {e}")))?;
    let actual_len = wav_len.min(wav_slice.len());
    Ok(wav_slice.get(..actual_len).unwrap_or_default().to_vec())
}

fn extract_array3(shape: &[i64], data: &[f32], label: &str) -> VoxResult<Array3<f32>> {
    let (Some(&d0), Some(&d1), Some(&d2)) = (shape.first(), shape.get(1), shape.get(2)) else {
        return Err(VoxError::Internal(format!(
            "expected 3D {label} tensor, got shape {shape:?}"
        )));
    };
    let dims = (
        dim_to_usize(d0, label)?,
        dim_to_usize(d1, label)?,
        dim_to_usize(d2, label)?,
    );
    Array3::from_shape_vec(dims, data.to_vec())
        .map_err(|e| VoxError::Internal(format!("{label} shape: {e}")))
}

fn to_ort_value<T, A>(array: A, label: &str) -> VoxResult<DynValue>
where
    T: PrimitiveTensorElementType + std::fmt::Debug + 'static,
    A: OwnedTensorArrayData<T>,
{
    let val = Tensor::<T>::from_array(array)
        .map_err(|e| VoxError::Internal(format!("ort {label}: {e}")))?;
    Ok(val.into_dyn())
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
            let Ok(mut guard) = sessions.lock() else {
                drop(tx.blocking_send(Err(VoxError::Internal(
                    "supertonic session mutex poisoned".into(),
                ))));
                return;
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
    let [d0, d1, d2] = t.dims.as_slice() else {
        bail!("expected 3D Supertonic style tensor, got {:?}", t.dims);
    };
    let mut flat = Vec::with_capacity(d0 * d1 * d2);
    for a in &t.data {
        for b in a {
            flat.extend_from_slice(b);
        }
    }
    Array3::from_shape_vec((*d0, *d1, *d2), flat)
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

#[allow(clippy::cast_precision_loss)]
fn usize_to_f32(v: usize) -> f32 {
    v as f32
}

#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn duration_to_samples(duration_sec: f32, sample_rate: u32) -> usize {
    let samples = (f64::from(duration_sec) * f64::from(sample_rate)).ceil();
    if !samples.is_finite() || samples <= 0.0 {
        0
    } else {
        samples as usize
    }
}
