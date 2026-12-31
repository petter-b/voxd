use std::sync::Arc;

use axum::Json;
use axum::body::Body;
use axum::extract::multipart::Field;
use axum::extract::{Multipart, State};
use axum::http::header::{CONTENT_TYPE, TRANSFER_ENCODING};
use axum::http::{HeaderMap, HeaderName, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use bytes::Bytes;
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};

use crate::audio::{decode_audio_to_16k_mono, encode_wav_pcm16, f32_to_pcm16le_bytes};
use crate::error::{VoxError, VoxResult};
use crate::registry::ModelDescriptor;
use crate::server::AppState;
use crate::traits::{
    SynthesizeRequest, TranscribeOptions, TranscriptWord, TranscriptionResult, TtsEngine,
};

pub async fn healthz() -> impl IntoResponse {
    (StatusCode::OK, Json(serde_json::json!({ "status": "ok" })))
}

pub async fn readyz(State(state): State<AppState>) -> impl IntoResponse {
    if state.registry.is_ready() {
        (
            StatusCode::OK,
            Json(serde_json::json!({ "status": "ready" })),
        )
    } else {
        (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(serde_json::json!({ "status": "not_ready" })),
        )
    }
}

#[derive(Serialize)]
struct ModelsListResponse {
    object: &'static str,
    data: Vec<ModelDescriptor>,
}

pub async fn list_models(State(state): State<AppState>) -> impl IntoResponse {
    Json(ModelsListResponse {
        object: "list",
        data: state.registry.list_models(),
    })
}

#[derive(Serialize)]
struct TranscriptionJsonResponse {
    text: String,
}

#[derive(Serialize)]
struct TranscriptionVerboseResponse {
    task: &'static str,
    language: Option<String>,
    duration: f32,
    text: String,
    words: Vec<TranscriptWord>,
}

struct TranscriptionForm {
    audio_bytes: Option<Vec<u8>>,
    model_alias: Option<String>,
    language: Option<String>,
    prompt: Option<String>,
    response_format: String,
}

impl Default for TranscriptionForm {
    fn default() -> Self {
        Self {
            audio_bytes: None,
            model_alias: None,
            language: None,
            prompt: None,
            response_format: "json".to_string(),
        }
    }
}

/// Handle `POST /v1/audio/transcriptions` multipart uploads.
///
/// # Errors
/// Returns [`VoxError::BadRequest`] on invalid form/audio or [`VoxError::NotFound`] on unknown alias.
pub async fn transcriptions(
    State(state): State<AppState>,
    multipart: Multipart,
) -> VoxResult<Response> {
    let form = parse_transcription_form(multipart).await?;
    let bytes = form
        .audio_bytes
        .ok_or_else(|| VoxError::BadRequest("missing required multipart field 'file'".into()))?;
    let alias = form
        .model_alias
        .unwrap_or_else(|| state.realtime.default_stt_model.clone());
    let engine = state.registry.get_stt(&alias)?;
    let samples_16k = decode_audio_to_16k_mono(&bytes)?;

    let res = engine
        .transcribe(
            samples_16k,
            TranscribeOptions {
                language: form.language,
                prompt: form.prompt,
            },
        )
        .await?;

    format_transcription_response(res, &form.response_format)
}

async fn parse_transcription_form(mut multipart: Multipart) -> VoxResult<TranscriptionForm> {
    let mut form = TranscriptionForm::default();
    while let Some(field) = multipart
        .next_field()
        .await
        .map_err(|e| VoxError::BadRequest(format!("multipart error: {e}")))?
    {
        apply_multipart_field(&mut form, field).await?;
    }
    Ok(form)
}

async fn apply_multipart_field(form: &mut TranscriptionForm, field: Field<'_>) -> VoxResult<()> {
    let name = field.name().unwrap_or_default().to_string();
    if name == "file" {
        form.audio_bytes = Some(read_bytes_field(field).await?);
        return Ok(());
    }
    if matches!(
        name.as_str(),
        "model" | "language" | "prompt" | "response_format"
    ) {
        let val = read_text_field(field, &name).await?;
        apply_text_field(form, &name, val);
    }
    Ok(())
}

fn apply_text_field(form: &mut TranscriptionForm, name: &str, val: String) {
    match name {
        "model" => form.model_alias = Some(val),
        "language" => {
            let trimmed = val.trim();
            if !trimmed.is_empty() {
                form.language = Some(trimmed.to_string());
            }
        }
        "prompt" if !val.trim().is_empty() => form.prompt = Some(val),
        "response_format" => form.response_format = val,
        _ => {}
    }
}

async fn read_bytes_field(field: Field<'_>) -> VoxResult<Vec<u8>> {
    let data = field
        .bytes()
        .await
        .map_err(|e| VoxError::BadRequest(format!("failed reading file field: {e}")))?;
    Ok(data.to_vec())
}

async fn read_text_field(field: Field<'_>, label: &str) -> VoxResult<String> {
    field
        .text()
        .await
        .map_err(|e| VoxError::BadRequest(format!("invalid {label} field: {e}")))
}

fn format_transcription_response(res: TranscriptionResult, format: &str) -> VoxResult<Response> {
    match format {
        "text" => Ok((
            StatusCode::OK,
            [(CONTENT_TYPE, "text/plain; charset=utf-8")],
            res.text,
        )
            .into_response()),
        "verbose_json" => Ok(Json(TranscriptionVerboseResponse {
            task: "transcribe",
            language: res.language,
            duration: res.duration_secs,
            text: res.text,
            words: res.words,
        })
        .into_response()),
        "json" => Ok(Json(TranscriptionJsonResponse { text: res.text }).into_response()),
        other => Err(VoxError::BadRequest(format!(
            "unsupported response_format '{other}' (expected json, text, or verbose_json)"
        ))),
    }
}

#[derive(Deserialize)]
pub struct SpeechRequest {
    pub model: String,
    pub input: String,
    #[serde(default)]
    pub voice: Option<String>,
    #[serde(default = "default_speech_format")]
    pub response_format: String,
    #[serde(default = "default_speed")]
    pub speed: f32,
    #[serde(default)]
    pub language: Option<String>,
}

fn default_speech_format() -> String {
    "pcm".to_string()
}

fn default_speed() -> f32 {
    1.0
}

/// Handle `POST /v1/audio/speech` for streaming PCM16 or WAV synthesis.
///
/// # Errors
/// Returns [`VoxError::BadRequest`] on invalid parameters or [`VoxError::NotFound`] on unknown alias.
pub async fn speech(
    State(state): State<AppState>,
    Json(req): Json<SpeechRequest>,
) -> VoxResult<Response> {
    if req.input.trim().is_empty() {
        return Err(VoxError::BadRequest("input text must not be empty".into()));
    }
    if !(0.25..=4.0).contains(&req.speed) {
        return Err(VoxError::BadRequest(
            "speed must be between 0.25 and 4.0".into(),
        ));
    }

    let engine = state.registry.get_tts(&req.model)?;
    let synth_req = SynthesizeRequest {
        text: req.input,
        voice: req.voice,
        language: req.language,
        speed: req.speed,
    };

    match req.response_format.as_str() {
        "pcm" => stream_pcm_response(engine, synth_req).await,
        "wav" => render_wav_response(engine, synth_req).await,
        other => Err(VoxError::BadRequest(format!(
            "unsupported response_format '{other}' (expected pcm or wav)"
        ))),
    }
}

async fn stream_pcm_response(
    engine: Arc<dyn TtsEngine>,
    synth_req: SynthesizeRequest,
) -> VoxResult<Response> {
    let sample_rate = engine.sample_rate();
    let chunk_stream = engine.synthesize_stream(synth_req).await?;
    let byte_stream = chunk_stream.map(|item| {
        item.map(|chunk| Bytes::from(f32_to_pcm16le_bytes(&chunk.samples)))
            .map_err(std::io::Error::other)
    });

    let mut headers = HeaderMap::new();
    headers.insert(CONTENT_TYPE, HeaderValue::from_static("audio/pcm"));
    headers.insert(TRANSFER_ENCODING, HeaderValue::from_static("chunked"));
    headers.insert(
        HeaderName::from_static("x-audio-sample-rate"),
        HeaderValue::from_str(&sample_rate.to_string())
            .unwrap_or_else(|_| HeaderValue::from_static("24000")),
    );
    headers.insert(
        HeaderName::from_static("x-audio-channels"),
        HeaderValue::from_static("1"),
    );
    headers.insert(
        HeaderName::from_static("x-audio-format"),
        HeaderValue::from_static("s16le"),
    );

    Ok((StatusCode::OK, headers, Body::from_stream(byte_stream)).into_response())
}

async fn render_wav_response(
    engine: Arc<dyn TtsEngine>,
    synth_req: SynthesizeRequest,
) -> VoxResult<Response> {
    let mut sr = engine.sample_rate();
    let mut chunk_stream = engine.synthesize_stream(synth_req).await?;
    let mut all_samples = Vec::new();
    while let Some(chunk) = chunk_stream.next().await {
        let c = chunk?;
        sr = c.sample_rate;
        all_samples.extend_from_slice(&c.samples);
    }
    let wav_bytes = encode_wav_pcm16(&all_samples, sr)?;
    Ok((StatusCode::OK, [(CONTENT_TYPE, "audio/wav")], wav_bytes).into_response())
}
