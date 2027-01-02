use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;

use anyhow::{Context, Result};
use clap::Parser;
use tracing::{info, warn};
use tracing_subscriber::EnvFilter;

use voxd::auth::AuthConfig;
use voxd::config::Config;
use voxd::registry::EngineRegistry;
use voxd::server::{AppState, build_router};

#[derive(Debug, Parser)]
#[command(
    name = "voxd",
    version,
    about = "Low-latency modular Rust speech server"
)]
struct Cli {
    /// Path to TOML configuration file.
    #[arg(long, env = "VOXD_CONFIG")]
    config: PathBuf,

    /// Optional override for bind address (e.g. 0.0.0.0:8000).
    #[arg(long, env = "VOXD_BIND")]
    bind: Option<String>,

    /// Bearer token required on /v1/* endpoints. Leave unset only for local dev.
    #[arg(long, env = "VOXD_API_KEY", hide_env_values = true)]
    api_key: Option<String>,

    /// Emit JSON-formatted logs (recommended in containers).
    #[arg(long, env = "VOXD_LOG_JSON", default_value_t = false)]
    log_json: bool,
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();
    init_tracing(cli.log_json);

    anyhow::ensure!(
        !cli.api_key
            .as_deref()
            .is_some_and(|key| key.trim().is_empty()),
        "VOXD_API_KEY must not be blank"
    );
    let cfg = Config::from_file(&cli.config)?;
    let bind_str = cli.bind.unwrap_or_else(|| cfg.server.bind.clone());
    let addr: SocketAddr = bind_str
        .parse()
        .with_context(|| format!("invalid bind address '{bind_str}'"))?;

    voxd::engines::init_ort_environment(&cfg.threading)?;
    let registry = EngineRegistry::from_config(&cfg)?;
    let auth = cli
        .api_key
        .map_or_else(AuthConfig::disabled, AuthConfig::with_bearer_token);
    if !auth.is_enabled() {
        warn!("VOXD_API_KEY is unset; API endpoints are running without bearer authentication");
    }

    let state = AppState {
        registry: Arc::new(registry),
        realtime: cfg.realtime.clone(),
    };
    let router = build_router(state, auth, cfg.server.max_body_bytes);

    info!(%addr, "starting voxd speech server");
    let listener = tokio::net::TcpListener::bind(addr)
        .await
        .with_context(|| format!("failed binding {addr}"))?;

    axum::serve(listener, router)
        .with_graceful_shutdown(shutdown_signal())
        .await
        .context("server exited with error")?;

    Ok(())
}

fn init_tracing(json: bool) {
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"));
    if json {
        tracing_subscriber::fmt()
            .with_env_filter(filter)
            .json()
            .init();
    } else {
        tracing_subscriber::fmt().with_env_filter(filter).init();
    }
}

async fn shutdown_signal() {
    let ctrl_c = async {
        if let Err(e) = tokio::signal::ctrl_c().await {
            warn!("failed installing Ctrl+C handler: {e}");
        }
    };
    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sig) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            sig.recv().await;
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        () = ctrl_c => {},
        () = terminate => {},
    }
    info!("received shutdown signal, draining connections");
}
