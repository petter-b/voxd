use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

use anyhow::{Context, Result, ensure};
use async_trait::async_trait;
use ndarray::{Array, Array3};
use num_traits::ToPrimitive;
use ort::session::Session;
use ort::tensor::PrimitiveTensorElementType;
use ort::value::{DynValue, OwnedTensorArrayData, Tensor};
use rand_distr::{Distribution, Normal};
use serde::Deserialize;
use tokio::sync::Mutex;
use tracing::info;
use unicode_normalization::UnicodeNormalization;

use crate::audio::{split_text_chunks, usize_to_f32};
use crate::config::ThreadingConfig;
use crate::engines::{
    MAX_CHUNK_SAMPLES, build_ort_session, check_mono_output, dim_to_usize, load_json, load_voices,
    normalize_language, resolve_voice, stream_synthesis,
};
use crate::error::{VoxError, VoxResult};
use crate::traits::{AudioChunk, AudioChunkStream, SynthesizeRequest, TtsEngine};

// Supertonic 3 model card: "na" is not one of the 31 advertised languages.
const AVAILABLE_LANGS: [&str; 31] = [
    "en", "ko", "ja", "ar", "bg", "cs", "da", "de", "el", "es", "et", "fi", "fr", "hi", "hr", "hu",
    "id", "it", "lt", "lv", "nl", "pl", "pt", "ro", "ru", "sk", "sl", "sv", "tr", "uk", "vi",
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
    dims: [usize; 3],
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

struct ChunkSynthParams {
    cfg: SupertonicConfig,
    style: VoiceStyle,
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
        cfg.validate()?;
        ensure!(!indexer.is_empty(), "empty Supertonic Unicode indexer");
        supertonic_language(&default_language)?;
        let voices = load_voices(voices_dir, "json", load_voice_style)?;
        resolve_voice(&voices, None, &default_voice)?;
        let sessions = load_sessions(onnx_dir, threading)?;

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

    fn synthesize_chunk_sync(
        sessions: &mut SupertonicSessions,
        params: &ChunkSynthParams,
        text_ids: Vec<i64>,
    ) -> VoxResult<Vec<f32>> {
        let (text_ids_val, text_mask_val) = text_inputs(text_ids)?;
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
        let wav_len = duration_to_samples(duration_sec, params.cfg.ae.sample_rate)?;
        let denoised = denoise_latent(
            &mut sessions.vector_est,
            &params.cfg,
            wav_len,
            &text_emb_val,
            &style_ttl_val,
            &text_mask_val,
            params.total_steps,
        )?;
        run_vocoder(&mut sessions.vocoder, denoised, wav_len)
    }
}

impl SupertonicConfig {
    fn validate(&self) -> Result<()> {
        ensure!(
            crate::audio::SPEECH_SAMPLE_RATES.contains(&self.ae.sample_rate),
            "invalid Supertonic sample rate"
        );
        ensure!(
            (1..=65_536).contains(&self.ae.base_chunk_size),
            "invalid Supertonic base chunk size"
        );
        ensure!(
            (1..=64).contains(&self.ttl.chunk_compress_factor),
            "invalid Supertonic compression factor"
        );
        ensure!(
            (1..=4096).contains(&self.ttl.latent_dim),
            "invalid Supertonic latent dimension"
        );
        Ok(())
    }
}

fn supertonic_language(language: &str) -> VoxResult<&'static str> {
    let tag = normalize_language(language)?;
    let base = tag.split_once('-').map_or(tag.as_str(), |(base, _)| base);
    AVAILABLE_LANGS
        .into_iter()
        .find(|code| *code == base)
        .ok_or_else(|| {
            VoxError::BadRequest(format!("unsupported Supertonic language '{language}'"))
        })
}

fn load_sessions(onnx_dir: &Path, threading: &ThreadingConfig) -> Result<SupertonicSessions> {
    Ok(SupertonicSessions {
        dp: build_ort_session(onnx_dir.join("duration_predictor.onnx"), threading)?,
        text_enc: build_ort_session(onnx_dir.join("text_encoder.onnx"), threading)?,
        vector_est: build_ort_session(onnx_dir.join("vector_estimator.onnx"), threading)?,
        vocoder: build_ort_session(onnx_dir.join("vocoder.onnx"), threading)?,
    })
}

fn load_voice_style(path: &Path) -> Result<VoiceStyle> {
    let parsed: VoiceStyleFile = load_json(path)?;
    Ok(VoiceStyle {
        ttl: tensor_from_json(parsed.style_ttl, [1, 50, 256])?,
        dp: tensor_from_json(parsed.style_dp, [1, 8, 16])?,
    })
}

fn encode_text_ids(text: &str, lang: &str, indexer: &[i64]) -> VoxResult<Vec<i64>> {
    preprocess_text(text, lang)
        .chars()
        .map(|ch| {
            indexer
                .get(ch as usize)
                .copied()
                .filter(|id| *id >= 0)
                .ok_or_else(|| {
                    VoxError::BadRequest(format!(
                        "unsupported Supertonic character U+{:04X}",
                        u32::from(ch)
                    ))
                })
        })
        .collect()
}

fn text_inputs(text_ids: Vec<i64>) -> VoxResult<(DynValue, DynValue)> {
    let len = text_ids.len();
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
    let [duration] = dur_slice else {
        return Err(VoxError::Internal(
            "expected one Supertonic duration".into(),
        ));
    };
    if !duration.is_finite() || *duration <= 0.0 {
        return Err(VoxError::Internal("invalid Supertonic duration".into()));
    }
    Ok((duration / speed.max(0.25)).max(0.05))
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
    let chunk_size = cfg.ae.base_chunk_size * cfg.ttl.chunk_compress_factor;
    let latent_len = wav_len.div_ceil(chunk_size);
    let latent_dim = cfg.ttl.latent_dim * cfg.ttl.chunk_compress_factor;

    if latent_dim.saturating_mul(latent_len) > 8 * 1024 * 1024 {
        return Err(VoxError::Internal(
            "oversized Supertonic latent tensor".into(),
        ));
    }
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
    let expected_shape = xt.dim();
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
    let denoised = extract_array3(shape, data, "denoised_latent")?;
    if denoised.dim() != expected_shape {
        return Err(VoxError::Internal("Supertonic latent shape changed".into()));
    }
    Ok(denoised)
}

fn run_vocoder(vocoder: &mut Session, xt: Array3<f32>, wav_len: usize) -> VoxResult<Vec<f32>> {
    let final_latent_val = to_ort_value(xt, "final_latent")?;
    let voc_out = vocoder
        .run(ort::inputs! { "latent" => &final_latent_val })
        .map_err(|e| VoxError::Internal(format!("supertonic vocoder run: {e}")))?;
    let wav_tensor = voc_out
        .get("wav_tts")
        .ok_or_else(|| VoxError::Internal("supertonic vocoder missing 'wav_tts' output".into()))?;
    let (shape, wav_slice) = wav_tensor
        .try_extract_tensor::<f32>()
        .map_err(|e| VoxError::Internal(format!("supertonic wav extract: {e}")))?;
    check_mono_output(shape, wav_slice)?;
    Ok(wav_slice.iter().take(wav_len).copied().collect())
}

fn extract_array3(shape: &[i64], data: &[f32], label: &str) -> VoxResult<Array3<f32>> {
    let &[1, d1, d2] = shape else {
        return Err(VoxError::Internal(format!(
            "expected 3D {label} tensor, got shape {shape:?}"
        )));
    };
    if data.is_empty() {
        return Err(VoxError::Internal(format!("empty {label} tensor")));
    }
    let dims = (1, dim_to_usize(d1, label)?, dim_to_usize(d2, label)?);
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
        let (_, style) = resolve_voice(&self.voices, req.voice.as_deref(), &self.default_voice)?;
        let lang = supertonic_language(req.language.as_deref().unwrap_or(&self.default_language))?;
        let chunks = split_text_chunks(&req.text, 260)
            .into_iter()
            .map(|text| encode_text_ids(&text, lang, &self.indexer))
            .collect::<VoxResult<Vec<_>>>()?;
        let params = ChunkSynthParams {
            cfg: self.cfg.clone(),
            style: style.clone(),
            total_steps: self.total_steps,
            speed: req.speed,
        };
        Ok(stream_synthesis(
            Arc::clone(&self.sessions),
            chunks,
            move |sessions, ids| {
                Ok(AudioChunk {
                    samples: Self::synthesize_chunk_sync(sessions, &params, ids)?,
                    sample_rate: params.cfg.ae.sample_rate,
                })
            },
        ))
    }
}

fn tensor_from_json(t: StyleTensorJson, expected: [usize; 3]) -> Result<Array3<f32>> {
    let [batch, rows, cols] = expected;
    ensure!(
        t.dims == expected && t.data.len() == batch,
        "expected Supertonic style dimensions {expected:?}, got {:?}",
        t.dims
    );
    let mut flat = Vec::new();
    for matrix in t.data {
        ensure!(matrix.len() == rows, "incorrect Supertonic style row count");
        for row in matrix {
            ensure!(row.len() == cols, "incorrect Supertonic style column count");
            flat.extend(row);
        }
    }
    Array3::from_shape_vec(expected, flat).context("failed reshaping Supertonic style tensor")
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

fn duration_to_samples(duration_sec: f32, sample_rate: u32) -> VoxResult<usize> {
    let samples = (f64::from(duration_sec) * f64::from(sample_rate)).ceil();
    samples
        .to_usize()
        .filter(|n| (1..=MAX_CHUNK_SAMPLES).contains(n))
        .ok_or_else(|| VoxError::Internal("invalid Supertonic sample count".into()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn language_variants_resolve_only_to_published_codes() -> Result<()> {
        assert_eq!(supertonic_language(" SV_se ")?, "sv");
        assert_eq!(supertonic_language("pt-BR")?, "pt");
        for invalid in ["na", "zz", "en-", ""] {
            assert!(supertonic_language(invalid).is_err());
        }
        Ok(())
    }

    #[test]
    fn unknown_codepoints_never_become_negative_tensor_ids() {
        let mut indexer = [1; 128];
        assert!(encode_text_ids("hi", "en", &indexer).is_ok());
        assert!(encode_text_ids("hi🙂", "en", &indexer).is_err());
        indexer.fill(-1);
        assert!(encode_text_ids("hi", "en", &indexer).is_err());
    }

    #[test]
    fn reject_ragged_or_overflowing_style_shapes() {
        for dims in [[1, 2, 2], [usize::MAX; 3]] {
            let style = StyleTensorJson {
                dims,
                data: vec![vec![vec![0.0], vec![0.0; 3]]],
            };
            assert!(tensor_from_json(style, [1, 2, 2]).is_err());
        }
        assert!(extract_array3(&[1, 1, 1, 1], &[0.0], "latent").is_err());
    }

    #[test]
    fn duration_rejects_nonfinite_and_oversized_sample_counts() -> Result<()> {
        assert_eq!(duration_to_samples(0.5, 44_100)?, 22_050);
        for seconds in [f32::NAN, f32::INFINITY, -1.0, f32::MAX] {
            assert!(duration_to_samples(seconds, 44_100).is_err());
        }
        Ok(())
    }
}
