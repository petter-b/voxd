//! Run the real recognizer with assets in the locked `TinyASR` dependency, offline.
use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use voxd::config::ThreadingConfig;
use voxd::engines::tinyasr::TinyAsrEngine;
use voxd::engines::turn::HybridTurnDetector;
use voxd::traits::{SttEngine, TranscribeOptions, TurnDetector};

#[derive(Deserialize)]
struct Metadata {
    packages: Vec<Package>,
}

#[derive(Deserialize)]
struct Package {
    name: String,
    manifest_path: PathBuf,
}

fn model_directory() -> Result<PathBuf> {
    let version = Command::new("rustc").arg("-vV").output()?;
    let target = std::str::from_utf8(&version.stdout)?
        .lines()
        .find_map(|line| line.strip_prefix("host: "))
        .context("rustc host")?;
    let output = Command::new(env!("CARGO"))
        .args([
            "metadata",
            "--locked",
            "--offline",
            "--format-version=1",
            "--filter-platform",
            target,
        ])
        .output()?;
    ensure!(
        output.status.success(),
        "cargo metadata failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let metadata: Metadata = serde_json::from_slice(&output.stdout)?;
    let package = metadata
        .packages
        .iter()
        .find(|p| p.name == "tinyasr")
        .context("TinyASR dependency")?;
    Ok(package
        .manifest_path
        .parent()
        .context("TinyASR root")?
        .join("models"))
}

fn load_recognizer(dir: &Path) -> Result<TinyAsrEngine> {
    TinyAsrEngine::load(
        "stt-default".into(),
        &[
            dir.join("en-es-it-pt.tzf.gz"),
            dir.join("nl-sv-no-da-is-af.tzf.gz"),
        ],
        &dir.join("silero_vad.onnx.gz"),
        Some(&dir.join("tinylid.bin.gz")),
        "en".into(),
        2,
        1,
    )
}

#[tokio::test]
async fn real_gzipped_packs_batch_auto_language_stream_and_silero() -> Result<()> {
    let dir = model_directory()?;
    let engine = load_recognizer(&dir)?;
    let options = TranscribeOptions {
        language: Some("sv-SE".into()),
        ..TranscribeOptions::default()
    };
    let result = engine.transcribe(vec![0.0; 8000], options).await?;
    assert_eq!(result.language.as_deref(), Some("sv"));
    assert!(result.text.is_empty());
    let mut stream = engine
        .create_stream(&TranscribeOptions::default())?
        .context("live stream")?;
    stream.push(&vec![0.0; 8000])?;
    stream.finish()?;
    check_silero(&dir)
}

fn check_silero(dir: &Path) -> Result<()> {
    let detector = HybridTurnDetector::load(
        &dir.join("silero_vad.onnx.gz"),
        None,
        &ThreadingConfig::default(),
    )?;
    let mut session = detector.create_session()?;
    assert!(session.process_vad(&[0.0; 512])? < 0.5);
    assert!(session.evaluate_eot(&[0.0; 512])?.is_none());
    Ok(())
}
