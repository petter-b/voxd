pub mod realtime;
pub mod rest;

use std::sync::Arc;

use axum::Router;
use axum::extract::DefaultBodyLimit;
use axum::middleware;
use axum::routing::{get, post};
use tower_http::cors::CorsLayer;
use tower_http::trace::TraceLayer;

use crate::auth::{AuthConfig, require_bearer_auth};
use crate::config::RealtimeConfig;
use crate::registry::EngineRegistry;

#[derive(Clone)]
pub struct AppState {
    pub registry: Arc<EngineRegistry>,
    pub realtime: RealtimeConfig,
}

pub fn build_router(state: AppState, auth: AuthConfig, max_body_bytes: usize) -> Router {
    let api_routes = Router::new()
        .route("/v1/models", get(rest::list_models))
        .route("/v1/audio/transcriptions", post(rest::transcriptions))
        .route("/v1/audio/speech", post(rest::speech))
        .route("/v1/realtime", get(realtime::realtime_ws))
        .route_layer(middleware::from_fn_with_state(auth, require_bearer_auth));

    Router::new()
        .route("/healthz", get(rest::healthz))
        .route("/readyz", get(rest::readyz))
        .merge(api_routes)
        .layer(DefaultBodyLimit::max(max_body_bytes))
        .layer(CorsLayer::permissive())
        .layer(TraceLayer::new_for_http())
        .with_state(state)
}
