use std::convert::Infallible;
use std::sync::Arc;

use axum::Json;
use axum::extract::multipart::{Field, MultipartError, MultipartRejection};
use axum::extract::{Multipart, State};
use axum::http::StatusCode;
use axum::response::sse::{Event, Sse};
use axum::response::{IntoResponse, Response};
use bytes::Bytes;
use serde_json::json;
use tokio::sync::mpsc;

use super::{request_error, required_value};
use crate::audio::decode_audio_to_16k_mono;
use crate::error::{VoxError, VoxResult};
use crate::server::AppState;
use crate::traits::{SttEngine, TranscribeOptions, TranscriptionResult};

#[derive(Clone, Copy, Default, PartialEq)]
enum TranscriptionFormat {
    #[default]
    Json,
    Text,
    VerboseJson,
}

#[derive(Default)]
struct TranscriptionForm {
    audio: Option<Bytes>,
    model: String,
    options: TranscribeOptions,
    format: TranscriptionFormat,
    stream: bool,
}

/// Handle multipart `POST /v1/audio/transcriptions`, including streamed JSON events.
///
/// # Errors
/// Returns an API error for invalid audio, missing fields, unknown models or failed inference.
pub async fn transcriptions(
    State(state): State<AppState>,
    multipart: Result<Multipart, MultipartRejection>,
) -> VoxResult<Response> {
    let form = match parse_transcription_form(multipart).await {
        Ok(form) => form,
        Err(error) => return Ok(error.into_response()),
    };
    required_value(&form.model, "model")?;
    let audio = form
        .audio
        .ok_or_else(|| VoxError::BadRequest("missing required multipart field 'file'".into()))?;
    let engine = state.registry.get_stt(&form.model)?;
    let samples = tokio::task::spawn_blocking(move || decode_audio_to_16k_mono(&audio))
        .await
        .map_err(|_| VoxError::Internal("audio decoder task failed".into()))??;
    if form.stream {
        return Ok(stream_transcription(engine, samples, form.options));
    }
    let result = engine.transcribe(samples, form.options).await?;
    Ok(format_transcription(result, form.format))
}

type FormError = (StatusCode, VoxError);

fn multipart_error(error: &MultipartError) -> FormError {
    request_error(error.status(), error.body_text())
}

fn invalid_form(message: &str) -> FormError {
    request_error(StatusCode::BAD_REQUEST, message.into())
}

async fn parse_transcription_form(
    multipart: Result<Multipart, MultipartRejection>,
) -> Result<TranscriptionForm, FormError> {
    let mut multipart = multipart.map_err(|err| request_error(err.status(), err.body_text()))?;
    let mut form = TranscriptionForm::default();
    while let Some(field) = multipart
        .next_field()
        .await
        .map_err(|err| multipart_error(&err))?
    {
        apply_multipart_field(&mut form, field).await?;
    }
    if form.stream && form.format != TranscriptionFormat::Json {
        return Err(invalid_form("stream=true requires response_format=json"));
    }
    form.options.verbose = form.format == TranscriptionFormat::VerboseJson;
    Ok(form)
}

async fn apply_multipart_field(
    form: &mut TranscriptionForm,
    field: Field<'_>,
) -> Result<(), FormError> {
    let name = field.name().unwrap_or_default().to_owned();
    if name == "file" {
        form.audio = Some(field.bytes().await.map_err(|err| multipart_error(&err))?);
    } else if matches!(
        name.as_str(),
        "language" | "model" | "prompt" | "response_format" | "stream"
    ) {
        let value = field.text().await.map_err(|err| multipart_error(&err))?;
        apply_text_field(form, &name, value)?;
    }
    Ok(())
}

fn apply_text_field(
    form: &mut TranscriptionForm,
    name: &str,
    value: String,
) -> Result<(), FormError> {
    match name {
        "model" => form.model = value,
        "language" => {
            form.options.language = (!value.trim().is_empty()).then(|| value.trim().to_owned());
        }
        "prompt" => form.options.prompt = parse_prompt(value)?,
        "stream" => {
            form.stream = value
                .parse()
                .map_err(|_| invalid_form("stream must be true or false"))?;
        }
        "response_format" => form.format = parse_format(&value)?,
        _ => {}
    }
    Ok(())
}

fn parse_prompt(prompt: String) -> Result<Option<String>, FormError> {
    if prompt.chars().count() > 4096 {
        return Err(invalid_form("prompt exceeds 4096 characters"));
    }
    Ok((!prompt.trim().is_empty()).then_some(prompt))
}

fn parse_format(value: &str) -> Result<TranscriptionFormat, FormError> {
    match value {
        "json" => Ok(TranscriptionFormat::Json),
        "text" => Ok(TranscriptionFormat::Text),
        "verbose_json" => Ok(TranscriptionFormat::VerboseJson),
        _ => Err(invalid_form(
            "unsupported response_format (expected json, text, or verbose_json)",
        )),
    }
}

fn format_transcription(result: TranscriptionResult, format: TranscriptionFormat) -> Response {
    match format {
        TranscriptionFormat::Text => result.text.into_response(),
        TranscriptionFormat::Json => Json(json!({"text":result.text})).into_response(),
        TranscriptionFormat::VerboseJson => Json(json!({
            "task":"transcribe",
            "language":result.language,
            "duration":result.duration_secs,
            "text":result.text,
            "words":result.words,
            "segments":[],
        }))
        .into_response(),
    }
}

fn delta_event(delta: &str) -> Event {
    Event::default().data(json!({"type":"transcript.text.delta", "delta":delta}).to_string())
}

fn stream_transcription(
    engine: Arc<dyn SttEngine>,
    samples: Vec<f32>,
    options: TranscribeOptions,
) -> Response {
    // Poll inference in the response body: dropping the connection drops the engine future.
    let events = async_stream::stream! {
        let (sender, mut receiver) = mpsc::channel(8);
        let inference = engine.transcribe_with_deltas(samples, options, sender);
        tokio::pin!(inference);
        let mut sent_delta = false;
        let result = loop {
            tokio::select! {
                Some(delta) = receiver.recv() => {
                    sent_delta = true;
                    yield Ok::<_, Infallible>(delta_event(&delta));
                }
                result = &mut inference => break result,
            }
        };
        while let Ok(delta) = receiver.try_recv() {
            sent_delta = true;
            yield Ok(delta_event(&delta));
        }
        let terminal = match result {
            Ok(result) => {
                if !sent_delta && !result.text.is_empty() {
                    yield Ok(delta_event(&result.text));
                }
                json!({"type":"transcript.text.done", "text":result.text})
            }
            Err(error) => {
                tracing::warn!(%error, "transcription stream failed");
                json!({"type":"error", "message":"transcription stream failed"})
            }
        };
        yield Ok(Event::default().data(terminal.to_string()));
    };
    Sse::new(events).into_response()
}
