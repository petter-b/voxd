use axum::Json;
use axum::body::Body;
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
use crate::traits::{SynthesizeRequest, TranscribeOptions, TranscriptWord};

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

pub async fn transcriptions(
    State(state): State<AppState>,
    mut multipart: Multipart,
) -> VoxResult<Response> {
    let mut audio_bytes: Option<Vec<u8>> = None;
    let mut model_alias: Option<String> = None;
    let mut language: Option<String> = None;
    let mut prompt: Option<String> = None;
    let mut response_format = "json".to_string();

    while let Some(field) = multipart
        .next_field()
        .await
        .map_err(|e| VoxError::BadRequest(format!("multipart error: {e}")))?
    {
        let name = field.name().unwrap_or_default().to_string();
        match name.as_str() {
            "file" => {
                let data = field
                    .bytes()
                    .await
                    .map_err(|e| VoxError::BadRequest(format!("failed reading file field: {e}")))?;
                audio_bytes = Some(data.to_vec());
            }
            "model" => {
                model_alias = Some(
                    field
                        .text()
                        .await
                        .map_err(|e| VoxError::BadRequest(format!("invalid model field: {e}")))?,
                );
            }
            "language" => {
                let val = field
                    .text()
                    .await
                    .map_err(|e| VoxError::BadRequest(format!("invalid language field: {e}")))?;
                if !val.trim().is_empty() {
                    language = Some(val.trim().to_string());
                }
            }
            "prompt" => {
                let val = field
                    .text()
                    .await
                    .map_err(|e| VoxError::BadRequest(format!("invalid prompt field: {e}")))?;
                if !val.trim().is_empty() {
                    prompt = Some(val);
                }
            }
            "response_format" => {
                response_format = field
                    .text()
                    .await
                    .map_err(|e| VoxError::BadRequest(format!("invalid response_format: {e}")))?;
            }
            _ => {}
        }
    }

    let bytes = audio_bytes
        .ok_or_else(|| VoxError::BadRequest("missing required multipart field 'file'".into()))?;
    let alias = model_alias.unwrap_or_else(|| state.realtime.default_stt_model.clone());
    let engine = state.registry.get_stt(&alias)?;
    let samples_16k = decode_audio_to_16k_mono(&bytes)?;

    let res = engine
        .transcribe(samples_16k, TranscribeOptions { language, prompt })
        .await?;

    match response_format.as_str() {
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
    let sample_rate = engine.sample_rate();
    let synth_req = SynthesizeRequest {
        text: req.input,
        voice: req.voice,
        language: req.language,
        speed: req.speed,
    };

    match req.response_format.as_str() {
        "pcm" => {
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
        "wav" => {
            let mut chunk_stream = engine.synthesize_stream(synth_req).await?;
            let mut all_samples = Vec::new();
            let mut sr = sample_rate;
            while let Some(chunk) = chunk_stream.next().await {
                let c = chunk?;
                sr = c.sample_rate;
                all_samples.extend_from_slice(&c.samples);
            }
            let wav_bytes = encode_wav_pcm16(&all_samples, sr)?;
            Ok((StatusCode::OK, [(CONTENT_TYPE, "audio/wav")], wav_bytes).into_response())
        }
        other => Err(VoxError::BadRequest(format!(
            "unsupported response_format '{other}' (expected pcm or wav)"
        ))),
    }
}
