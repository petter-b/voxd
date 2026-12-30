use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;

use anyhow::{Context, Result};
use clap::Parser;
use tracing::{info, warn};
use tracing_subscriber::EnvFilter;

use voxd::auth::AuthConfig;
use voxd::config::{Config, SttModelConfig, TtsModelConfig};
use voxd::engines::kokoro::KokoroOnnxEngine;
use voxd::engines::supertonic::SupertonicOnnxEngine;
use voxd::engines::tinyasr::TinyAsrEngine;
use voxd::engines::turn::HybridTurnDetector;
use voxd::engines::upstream::OpenAiHttpUpstream;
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
    #[arg(long, env = "VOXD_API_KEY")]
    api_key: Option<String>,

    /// Emit JSON-formatted logs (recommended in containers).
    #[arg(long, env = "VOXD_LOG_JSON", default_value_t = false)]
    log_json: bool,
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();
    init_tracing(cli.log_json);

    let cfg = Config::from_file(&cli.config)?;
    let bind_str = cli.bind.unwrap_or_else(|| cfg.server.bind.clone());
    let addr: SocketAddr = bind_str
        .parse()
        .with_context(|| format!("invalid bind address '{bind_str}'"))?;

    let registry = load_registry(&cfg)?;
    let auth = AuthConfig {
        bearer_token: cli.api_key.filter(|k| !k.is_empty()),
    };
    if auth.bearer_token.is_none() {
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

fn load_registry(cfg: &Config) -> Result<EngineRegistry> {
    let mut registry = EngineRegistry::new();

    if let Some(td) = &cfg.turn_detector {
        let detector = HybridTurnDetector::load(
            &td.silero_vad_path,
            td.smart_turn_onnx_path.as_deref(),
            &cfg.threading,
        )?;
        registry.set_turn_detector(Arc::new(detector));
    }

    for stt in &cfg.stt {
        match stt {
            SttModelConfig::Tinyasr {
                alias,
                vad_path,
                lid_path,
                default_language,
                beam,
                packs,
            } => {
                let engine = TinyAsrEngine::load(
                    alias.clone(),
                    packs,
                    vad_path,
                    lid_path.as_ref(),
                    default_language.clone(),
                    *beam,
                    cfg.threading.tinyasr_threads,
                )?;
                registry.register_stt(alias.clone(), Arc::new(engine));
            }
            SttModelConfig::OpenaiHttp {
                alias,
                base_url,
                upstream_model,
                api_key_env,
            } => {
                let api_key = api_key_env.as_ref().and_then(|k| std::env::var(k).ok());
                let engine = OpenAiHttpUpstream::new(
                    alias.clone(),
                    base_url.clone(),
                    upstream_model.clone(),
                    api_key,
                    16_000,
                );
                registry.register_stt(alias.clone(), Arc::new(engine));
            }
        }
    }

    for tts in &cfg.tts {
        match tts {
            TtsModelConfig::Kokoro {
                alias,
                model_path,
                tokenizer_path,
                voices_dir,
                default_voice,
                espeak_bin,
            } => {
                let engine = KokoroOnnxEngine::load(
                    alias.clone(),
                    model_path,
                    tokenizer_path,
                    voices_dir,
                    default_voice.clone(),
                    espeak_bin.clone(),
                    &cfg.threading,
                )?;
                registry.register_tts(alias.clone(), Arc::new(engine));
            }
            TtsModelConfig::Supertonic {
                alias,
                onnx_dir,
                voices_dir,
                default_voice,
                default_language,
                total_steps,
            } => {
                let engine = SupertonicOnnxEngine::load(
                    alias.clone(),
                    onnx_dir,
                    voices_dir,
                    default_voice.clone(),
                    default_language.clone(),
                    *total_steps,
                    &cfg.threading,
                )?;
                registry.register_tts(alias.clone(), Arc::new(engine));
            }
            TtsModelConfig::OpenaiHttp {
                alias,
                base_url,
                upstream_model,
                api_key_env,
                sample_rate,
            } => {
                let api_key = api_key_env.as_ref().and_then(|k| std::env::var(k).ok());
                let engine = OpenAiHttpUpstream::new(
                    alias.clone(),
                    base_url.clone(),
                    upstream_model.clone(),
                    api_key,
                    *sample_rate,
                );
                registry.register_tts(alias.clone(), Arc::new(engine));
            }
        }
    }

    Ok(registry)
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
        let _ = tokio::signal::ctrl_c().await;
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
        _ = ctrl_c => {},
        _ = terminate => {},
    }
    info!("received shutdown signal, draining connections");
}
