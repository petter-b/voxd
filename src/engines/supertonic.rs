use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, ensure};
use async_trait::async_trait;
use futures_util::stream;
use ndarray::{Array, Array3, Axis, Slice};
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
    normalize_language, resolve_voice,
};
use crate::error::{VoxError, VoxResult};
use crate::traits::{AudioChunk, AudioChunkStream, SynthesizeRequest, TtsEngine};

// Supertonic 3 model card: "na" is not one of the 31 advertised languages.
const AVAILABLE_LANGS: [&str; 31] = [
    "en", "ko", "ja", "ar", "bg", "cs", "da", "de", "el", "es", "et", "fi", "fr", "hi", "hr", "hu",
    "id", "it", "lt", "lv", "nl", "pl", "pt", "ro", "ru", "sk", "sl", "sv", "tr", "uk", "vi",
];

// First vocoder slice: 12 compressed latent frames (~840 ms at 44.1 kHz) for low TTFA.
const VOCODER_FIRST_FRAMES: usize = 12;
// Subsequent vocoder slices balance streaming latency against causal context re-computation.
const VOCODER_CHUNK_FRAMES: usize = 48;
// Exact causal left-context receptive field of Supertonic 3's AE decoder:
// (7 - 1) + 6 * (1 + 2 + 4 + 1 + 2 + 4 + 1 + 1 + 1 + 1) + (3 - 1) = 116 AE frames,
// which is ceil(116 / 6) = 20 compressed latent frames.
const VOCODER_OVERLAP_FRAMES: usize = 20;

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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct VocoderWindow {
    ctx_start: usize,
    emit_start: usize,
    emit_end: usize,
}

struct PendingVocode {
    latent: Array3<f32>,
    wav_len: usize,
    next_frame: usize,
}

struct SupertonicStreamState {
    sessions: Arc<Mutex<SupertonicSessions>>,
    params: Arc<ChunkSynthParams>,
    chunks: std::vec::IntoIter<Vec<i64>>,
    pending: Option<PendingVocode>,
}

struct DenoiseTimings {
    dp: Duration,
    text_enc: Duration,
    denoise: Duration,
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

    fn denoise_chunk_sync(
        sessions: &mut SupertonicSessions,
        params: &ChunkSynthParams,
        text_ids: Vec<i64>,
    ) -> VoxResult<(Array3<f32>, usize, DenoiseTimings)> {
        let (text_ids_val, text_mask_val) = text_inputs(text_ids)?;
        let t_dp = Instant::now();
        let duration_sec = predict_duration(
            &mut sessions.dp,
            &text_ids_val,
            &text_mask_val,
            &params.style.dp,
            params.speed,
        )?;
        let dp = t_dp.elapsed();

        let t_enc = Instant::now();
        let style_ttl_val = to_ort_value(params.style.ttl.clone(), "style_ttl")?;
        let text_emb_val = encode_text_embeddings(
            &mut sessions.text_enc,
            &text_ids_val,
            &style_ttl_val,
            &text_mask_val,
        )?;
        let text_enc = t_enc.elapsed();

        let wav_len = duration_to_samples(duration_sec, params.cfg.ae.sample_rate)?;
        let t_den = Instant::now();
        let denoised = denoise_latent(
            &mut sessions.vector_est,
            &params.cfg,
            wav_len,
            &text_emb_val,
            &style_ttl_val,
            &text_mask_val,
            params.total_steps,
        )?;
        let denoise = t_den.elapsed();

        Ok((
            denoised,
            wav_len,
            DenoiseTimings {
                dp,
                text_enc,
                denoise,
            },
        ))
    }

    fn synthesize_first_vocode_sync(
        sessions: &mut SupertonicSessions,
        params: &ChunkSynthParams,
        text_ids: Vec<i64>,
    ) -> VoxResult<(Vec<f32>, Option<PendingVocode>)> {
        let text_tokens = text_ids.len();
        let (denoised, wav_len, timings) = Self::denoise_chunk_sync(sessions, params, text_ids)?;
        let total_frames = denoised.dim().2;
        let window = next_vocoder_window(0, total_frames)
            .ok_or_else(|| VoxError::Internal("empty Supertonic latent".into()))?;
        let t_voc = Instant::now();
        let samples = vocode_window(
            &mut sessions.vocoder,
            &denoised,
            window,
            params.cfg.chunk_size(),
            wav_len,
        )?;
        let vocode_first_ms = t_voc.elapsed().as_millis();
        info!(
            text_tokens,
            frames = total_frames,
            first_frames = window.emit_end,
            steps = params.total_steps,
            dp_ms = timings.dp.as_millis(),
            text_enc_ms = timings.text_enc.as_millis(),
            denoise_ms = timings.denoise.as_millis(),
            vocode_first_ms,
            "supertonic first chunk synthesized"
        );
        let pending = (window.emit_end < total_frames).then_some(PendingVocode {
            latent: denoised,
            wav_len,
            next_frame: window.emit_end,
        });
        Ok((samples, pending))
    }
}

impl SupertonicConfig {
    fn chunk_size(&self) -> usize {
        self.ae.base_chunk_size * self.ttl.chunk_compress_factor
    }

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
    let mut enc_out = text_enc
        .run(ort::inputs! {
            "text_ids" => text_ids_val,
            "style_ttl" => style_ttl_val,
            "text_mask" => text_mask_val,
        })
        .map_err(|e| VoxError::Internal(format!("supertonic text_enc run: {e}")))?;
    let emb_tensor = enc_out.remove("text_emb").ok_or_else(|| {
        VoxError::Internal("supertonic text_enc missing 'text_emb' output".into())
    })?;
    let (shape, data) = emb_tensor
        .try_extract_tensor::<f32>()
        .map_err(|e| VoxError::Internal(format!("supertonic text_emb extract: {e}")))?;
    let _dims = validate_array3_shape(shape, data, "text_emb")?;
    Ok(emb_tensor)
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
    let expected_shape = (1, latent_dim, latent_len);
    let mut rng = rand::rng();
    let normal = Normal::new(0.0_f32, 1.0_f32)
        .map_err(|e| VoxError::Internal(format!("normal dist: {e}")))?;
    let mut xt_val = to_ort_value(
        Array3::from_shape_fn(expected_shape, |_| normal.sample(&mut rng)),
        "noisy_latent",
    )?;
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
        xt_val = run_denoise_step(vector_est, &xt_val, expected_shape, step, &ctx)?;
    }
    let (shape, data) = xt_val
        .try_extract_tensor::<f32>()
        .map_err(|e| VoxError::Internal(format!("supertonic denoised extract: {e}")))?;
    extract_array3(shape, data, "denoised_latent")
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
    xt_val: &DynValue,
    expected_shape: (usize, usize, usize),
    step: usize,
    ctx: &DenoiseContext<'_>,
) -> VoxResult<DynValue> {
    let cur_step_val = to_ort_value(Array::from_elem(1, usize_to_f32(step)), "current_step")?;
    let mut est_out = vector_est
        .run(ort::inputs! {
            "noisy_latent" => xt_val,
            "text_emb" => ctx.text_emb,
            "style_ttl" => ctx.style_ttl,
            "latent_mask" => ctx.latent_mask,
            "text_mask" => ctx.text_mask,
            "current_step" => &cur_step_val,
            "total_step" => ctx.total_step,
        })
        .map_err(|e| VoxError::Internal(format!("supertonic vector_est run: {e}")))?;
    let den_tensor = est_out.remove("denoised_latent").ok_or_else(|| {
        VoxError::Internal("supertonic vector_est missing 'denoised_latent' output".into())
    })?;
    let (shape, data) = den_tensor
        .try_extract_tensor::<f32>()
        .map_err(|e| VoxError::Internal(format!("supertonic denoised extract: {e}")))?;
    let dims = validate_array3_shape(shape, data, "denoised_latent")?;
    if dims != expected_shape {
        return Err(VoxError::Internal("Supertonic latent shape changed".into()));
    }
    Ok(den_tensor)
}

fn next_vocoder_window(emit_start: usize, total_frames: usize) -> Option<VocoderWindow> {
    if emit_start >= total_frames {
        return None;
    }
    let emit_end = if emit_start == 0 {
        total_frames.min(VOCODER_FIRST_FRAMES)
    } else {
        let target = emit_start.saturating_add(VOCODER_CHUNK_FRAMES);
        if total_frames <= target.saturating_add(VOCODER_OVERLAP_FRAMES) {
            total_frames
        } else {
            target
        }
    };
    Some(VocoderWindow {
        ctx_start: emit_start.saturating_sub(VOCODER_OVERLAP_FRAMES),
        emit_start,
        emit_end,
    })
}

fn vocode_window_with<F>(
    latent: &Array3<f32>,
    window: VocoderWindow,
    chunk_size: usize,
    wav_len: usize,
    mut run: F,
) -> VoxResult<Vec<f32>>
where
    F: FnMut(Array3<f32>) -> VoxResult<Vec<f32>>,
{
    let slice = latent
        .slice_axis(Axis(2), Slice::from(window.ctx_start..window.emit_end))
        .to_owned();
    let wav = run(slice)?;
    let skip = (window.emit_start - window.ctx_start).saturating_mul(chunk_size);
    let emitted_so_far = window.emit_start.saturating_mul(chunk_size);
    let target_end = window.emit_end.saturating_mul(chunk_size).min(wav_len);
    let take = target_end.saturating_sub(emitted_so_far);
    let end = skip.saturating_add(take);
    wav.get(skip..end)
        .map(<[f32]>::to_vec)
        .ok_or_else(|| VoxError::Internal("supertonic vocoder returned too few samples".into()))
}

fn vocode_window(
    vocoder: &mut Session,
    latent: &Array3<f32>,
    window: VocoderWindow,
    chunk_size: usize,
    wav_len: usize,
) -> VoxResult<Vec<f32>> {
    vocode_window_with(latent, window, chunk_size, wav_len, |slice| {
        run_vocoder_raw(vocoder, slice)
    })
}

fn run_vocoder_raw(vocoder: &mut Session, xt: Array3<f32>) -> VoxResult<Vec<f32>> {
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
    Ok(wav_slice.to_vec())
}

fn validate_array3_shape(
    shape: &[i64],
    data: &[f32],
    label: &str,
) -> VoxResult<(usize, usize, usize)> {
    let &[1, d1, d2] = shape else {
        return Err(VoxError::Internal(format!(
            "expected 3D {label} tensor, got shape {shape:?}"
        )));
    };
    if data.is_empty() {
        return Err(VoxError::Internal(format!("empty {label} tensor")));
    }
    Ok((1, dim_to_usize(d1, label)?, dim_to_usize(d2, label)?))
}

fn extract_array3(shape: &[i64], data: &[f32], label: &str) -> VoxResult<Array3<f32>> {
    let dims = validate_array3_shape(shape, data, label)?;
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
        let params = Arc::new(ChunkSynthParams {
            cfg: self.cfg.clone(),
            style: style.clone(),
            total_steps: self.total_steps,
            speed: req.speed,
        });
        let state = SupertonicStreamState {
            sessions: Arc::clone(&self.sessions),
            params,
            chunks: chunks.into_iter(),
            pending: None,
        };
        Ok(Box::pin(stream::try_unfold(state, next_stream_chunk)))
    }
}

async fn next_stream_chunk(
    mut state: SupertonicStreamState,
) -> VoxResult<Option<(AudioChunk, SupertonicStreamState)>> {
    let sample_rate = state.params.cfg.ae.sample_rate;
    let samples = if let Some(pending) = state.pending.take() {
        let (samples, next_pending) = run_pending_vocode(&state, pending).await?;
        state.pending = next_pending;
        samples
    } else {
        let Some(text_ids) = state.chunks.next() else {
            return Ok(None);
        };
        let (samples, next_pending) = run_initial_chunk(&state, text_ids).await?;
        state.pending = next_pending;
        samples
    };
    Ok(Some((
        AudioChunk {
            samples,
            sample_rate,
        },
        state,
    )))
}

async fn run_pending_vocode(
    state: &SupertonicStreamState,
    mut pending: PendingVocode,
) -> VoxResult<(Vec<f32>, Option<PendingVocode>)> {
    let total_frames = pending.latent.dim().2;
    let window = next_vocoder_window(pending.next_frame, total_frames)
        .ok_or_else(|| VoxError::Internal("invalid Supertonic vocoder window".into()))?;
    let chunk_size = state.params.cfg.chunk_size();
    let mut guard = Arc::clone(&state.sessions).lock_owned().await;
    tokio::task::spawn_blocking(move || {
        let samples = vocode_window(
            &mut guard.vocoder,
            &pending.latent,
            window,
            chunk_size,
            pending.wav_len,
        )?;
        pending.next_frame = window.emit_end;
        let next = (pending.next_frame < total_frames).then_some(pending);
        Ok::<_, VoxError>((samples, next))
    })
    .await
    .map_err(|e| VoxError::Internal(format!("Supertonic vocoder task failed: {e}")))?
}

async fn run_initial_chunk(
    state: &SupertonicStreamState,
    text_ids: Vec<i64>,
) -> VoxResult<(Vec<f32>, Option<PendingVocode>)> {
    let params = Arc::clone(&state.params);
    let mut guard = Arc::clone(&state.sessions).lock_owned().await;
    tokio::task::spawn_blocking(move || {
        SupertonicOnnxEngine::synthesize_first_vocode_sync(&mut guard, &params, text_ids)
    })
    .await
    .map_err(|e| VoxError::Internal(format!("Supertonic synthesis task failed: {e}")))?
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

    fn collect_windows(total_frames: usize) -> Vec<VocoderWindow> {
        let mut windows = Vec::new();
        let mut cursor = 0;
        while let Some(window) = next_vocoder_window(cursor, total_frames) {
            windows.push(window);
            cursor = window.emit_end;
        }
        windows
    }

    #[test]
    fn vocoder_windows_flush_first_slice_and_absorb_short_tails() {
        assert_eq!(
            collect_windows(10),
            vec![VocoderWindow {
                ctx_start: 0,
                emit_start: 0,
                emit_end: 10,
            }]
        );
        assert_eq!(
            collect_windows(64),
            vec![
                VocoderWindow {
                    ctx_start: 0,
                    emit_start: 0,
                    emit_end: 12,
                },
                VocoderWindow {
                    ctx_start: 0,
                    emit_start: 12,
                    emit_end: 64,
                },
            ]
        );
        assert_eq!(
            collect_windows(144),
            vec![
                VocoderWindow {
                    ctx_start: 0,
                    emit_start: 0,
                    emit_end: 12,
                },
                VocoderWindow {
                    ctx_start: 0,
                    emit_start: 12,
                    emit_end: 60,
                },
                VocoderWindow {
                    ctx_start: 40,
                    emit_start: 60,
                    emit_end: 108,
                },
                VocoderWindow {
                    ctx_start: 88,
                    emit_start: 108,
                    emit_end: 144,
                },
            ]
        );
    }

    // Strictly causal multi-tap vocoder whose receptive field spans VOCODER_OVERLAP_FRAMES.
    fn synthetic_causal_vocode(latent: &Array3<f32>, chunk_size: usize) -> Vec<f32> {
        const TAPS: [(usize, f32); 4] = [(0, 0.5), (1, 0.25), (5, 0.15), (19, 0.1)];
        let frames = latent.dim().2;
        let mut out = Vec::with_capacity(frames * chunk_size);
        for t in 0..frames {
            let mut acc = 0.0_f32;
            for (lag, weight) in TAPS {
                if let Some(src) = t.checked_sub(lag) {
                    acc += weight * latent.get((0, 0, src)).copied().unwrap_or_default();
                }
            }
            for s_idx in 0..chunk_size {
                let ramp = usize_to_f32(s_idx) / usize_to_f32(chunk_size.max(1));
                out.push(acc + ramp * 0.01);
            }
        }
        out
    }

    fn test_latent(frames: usize) -> Array3<f32> {
        Array3::from_shape_fn((1, 2, frames), |(_, c, t)| {
            (usize_to_f32(t) * 0.37 + usize_to_f32(c) * 0.7).sin()
        })
    }

    #[test]
    fn causal_chunked_vocoding_matches_full_pass_without_seam() -> Result<()> {
        let chunk_size = 16;
        for (frames, trim, expected_chunks) in [(8, 3, 1), (64, 5, 2), (144, 7, 4)] {
            let wav_len = frames * chunk_size - trim;
            let latent = test_latent(frames);
            let full: Vec<f32> = synthetic_causal_vocode(&latent, chunk_size)
                .into_iter()
                .take(wav_len)
                .collect();
            let windows = collect_windows(frames);
            assert_eq!(windows.len(), expected_chunks);

            let mut streamed = Vec::with_capacity(wav_len);
            for (idx, window) in windows.into_iter().enumerate() {
                let piece = vocode_window_with(&latent, window, chunk_size, wav_len, |slice| {
                    Ok(synthetic_causal_vocode(&slice, chunk_size))
                })?;
                if idx == 0 {
                    assert_eq!(
                        piece.len(),
                        (VOCODER_FIRST_FRAMES * chunk_size).min(wav_len)
                    );
                }
                streamed.extend_from_slice(&piece);
            }
            assert_eq!(streamed.len(), wav_len);
            let max_err = streamed
                .iter()
                .zip(&full)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_err < 1e-6,
                "seam mismatch for {frames} frames: {max_err}"
            );
        }
        Ok(())
    }

    #[test]
    fn omitting_causal_overlap_creates_detectable_seam_error() -> Result<()> {
        let chunk_size = 16;
        let frames = 64;
        let wav_len = frames * chunk_size;
        let latent = test_latent(frames);
        let full = synthetic_causal_vocode(&latent, chunk_size);
        let no_overlap = VocoderWindow {
            ctx_start: VOCODER_FIRST_FRAMES,
            emit_start: VOCODER_FIRST_FRAMES,
            emit_end: frames,
        };
        let second = vocode_window_with(&latent, no_overlap, chunk_size, wav_len, |slice| {
            Ok(synthetic_causal_vocode(&slice, chunk_size))
        })?;
        let seam_start = VOCODER_FIRST_FRAMES * chunk_size;
        let expected_tail = full.get(seam_start..).unwrap_or_default();
        let max_err = second
            .iter()
            .zip(expected_tail)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_err > 0.01,
            "expected seam error without overlap: {max_err}"
        );
        Ok(())
    }
}
