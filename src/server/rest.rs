mod speech;
mod transcription;

use axum::Json;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::IntoResponse;
use serde::Serialize;

use crate::error::{VoxError, VoxResult};
use crate::registry::ModelDescriptor;
use crate::server::AppState;

pub use speech::{SpeechRequest, speech};
pub use transcription::transcriptions;

/// Report process liveness independently of model loading.
pub async fn healthz() -> impl IntoResponse {
    (StatusCode::OK, Json(serde_json::json!({ "status": "ok" })))
}

/// Return 503 until at least one model is available.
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

/// List configured aliases, not underlying model paths.
pub async fn list_models(State(state): State<AppState>) -> impl IntoResponse {
    Json(ModelsListResponse {
        object: "list",
        data: state.registry.list_models(),
    })
}

fn required_value(value: &str, name: &str) -> VoxResult<()> {
    if value.trim().is_empty() {
        return Err(VoxError::BadRequest(format!(
            "missing required field '{name}'"
        )));
    }
    Ok(())
}

// Keep payload limits and the API error envelope even for extractor rejections.
fn request_error(status: StatusCode, message: String) -> (StatusCode, VoxError) {
    let status = match status {
        StatusCode::UNPROCESSABLE_ENTITY => StatusCode::BAD_REQUEST,
        other => other,
    };
    (status, VoxError::BadRequest(message))
}

#[cfg(test)]
mod rest_tests;
