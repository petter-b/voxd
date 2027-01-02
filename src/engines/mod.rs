pub mod kokoro;
pub mod supertonic;
pub mod tinyasr;
pub mod turn;
pub mod upstream;

use std::collections::BTreeMap;
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, Result, ensure};
use flate2::read::MultiGzDecoder;
use futures_util::stream;
use ort::environment::GlobalThreadPoolOptions;
use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;
use serde::de::DeserializeOwned;
use tokio::sync::Mutex;

use crate::config::ThreadingConfig;
use crate::error::{VoxError, VoxResult};
use crate::traits::{AudioChunk, AudioChunkStream};

const MODEL_BYTES: u64 = 1024 * 1024 * 1024;
const ASSET_BYTES: u64 = 8 * 1024 * 1024;
// One chunk of synthesis must fit in 64 MB of float PCM.
const MAX_CHUNK_SAMPLES: usize = 16_000_000;

fn is_gzip(path: &Path) -> bool {
    path.extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("gz"))
}

fn model_path(path: &Path) -> Result<PathBuf> {
    let path = if is_gzip(path) || path.try_exists()? {
        path.to_owned()
    } else {
        path.with_added_extension("gz")
    };
    let metadata = path
        .metadata()
        .with_context(|| format!("failed inspecting model file {}", path.display()))?;
    ensure!(
        metadata.is_file() && metadata.len() <= MODEL_BYTES,
        "invalid or oversized model file {}",
        path.display()
    );
    Ok(path)
}

/// Read a model file or its `.gz` sibling, limiting both stored and decoded size to 1 GiB.
///
/// # Errors
/// Returns an error on I/O failure, invalid gzip data or an oversized model.
pub fn read_maybe_gzip(path: impl AsRef<Path>) -> Result<Vec<u8>> {
    read_asset(path.as_ref(), MODEL_BYTES)
}

fn read_asset(path: &Path, limit: u64) -> Result<Vec<u8>> {
    let path = model_path(path)?;
    read_model_file(&path, limit)
}

fn read_model_file(path: &Path, limit: u64) -> Result<Vec<u8>> {
    let file = File::open(path).with_context(|| format!("failed opening {}", path.display()))?;
    let reader: Box<dyn Read> = if is_gzip(path) {
        Box::new(MultiGzDecoder::new(file))
    } else {
        Box::new(file)
    };
    let mut bytes = Vec::new();
    reader
        .take(limit + 1)
        .read_to_end(&mut bytes)
        .with_context(|| format!("failed reading {}", path.display()))?;
    ensure!(
        u64::try_from(bytes.len())? <= limit,
        "{} exceeds {limit} decoded bytes",
        path.display()
    );
    Ok(bytes)
}

fn load_json<T: DeserializeOwned>(path: &Path) -> Result<T> {
    serde_json::from_slice(&read_asset(path, ASSET_BYTES)?)
        .with_context(|| format!("failed parsing {}", path.display()))
}

fn voice_name(path: &Path, extension: &str) -> Option<String> {
    let filename = if is_gzip(path) {
        Path::new(path.file_stem()?)
    } else {
        path
    };
    if filename.extension()? != extension {
        return None;
    }
    Some(filename.file_stem()?.to_str()?.to_owned())
}

fn load_voices<T>(
    dir: &Path,
    extension: &str,
    load: impl Fn(&Path) -> Result<T>,
) -> Result<BTreeMap<String, T>> {
    let mut voices = BTreeMap::new();
    for entry in std::fs::read_dir(dir)
        .with_context(|| format!("failed reading voices {}", dir.display()))?
    {
        let path = entry?.path();
        let Some(name) = voice_name(&path, extension) else {
            continue;
        };
        let voice = load(&path).with_context(|| format!("invalid voice {}", path.display()))?;
        ensure!(
            voices.insert(name.clone(), voice).is_none(),
            "duplicate voice '{name}' in {}",
            dir.display()
        );
    }
    ensure!(
        !voices.is_empty(),
        "no .{extension} voices found in {}",
        dir.display()
    );
    Ok(voices)
}

fn resolve_voice<'a, T>(
    voices: &'a BTreeMap<String, T>,
    requested: Option<&str>,
    default: &str,
) -> VoxResult<(&'a String, &'a T)> {
    let name = requested.unwrap_or(default).trim();
    voices
        .get_key_value(name)
        .ok_or_else(|| VoxError::BadRequest(format!("unknown voice '{name}'")))
}

fn normalize_language(language: &str) -> VoxResult<String> {
    let tag = language.trim().replace('_', "-").to_ascii_lowercase();
    let mut parts = tag.split('-');
    let base = parts.next().unwrap_or_default();
    if base.len() != 2
        || !base.bytes().all(|b| b.is_ascii_alphabetic())
        || parts.any(|part| {
            !(2..=8).contains(&part.len()) || !part.bytes().all(|b| b.is_ascii_alphanumeric())
        })
    {
        return Err(VoxError::BadRequest(format!(
            "invalid language '{language}'"
        )));
    }
    Ok(tag)
}

fn check_mono_output(shape: &[i64], samples: &[f32]) -> VoxResult<()> {
    let count = match shape {
        [n] | [1, n] | [1, 1, n] => dim_to_usize(*n, "audio")?,
        _ => {
            return Err(VoxError::Internal(format!(
                "expected mono audio, got shape {shape:?}"
            )));
        }
    };
    if count != samples.len() || !(1..=MAX_CHUNK_SAMPLES).contains(&count) {
        return Err(VoxError::Internal(format!(
            "invalid audio tensor length {count}"
        )));
    }
    if samples.iter().any(|sample| !sample.is_finite()) {
        return Err(VoxError::Internal("non-finite synthesized audio".into()));
    }
    Ok(())
}

// Acquire only when polled. Dropping the stream cancels queued lock acquisition;
// a running inference finishes, but never holds the session across backpressure.
fn stream_synthesis<S, T, F>(
    sessions: Arc<Mutex<S>>,
    chunks: Vec<T>,
    synthesize: F,
) -> AudioChunkStream
where
    S: Send + 'static,
    T: Send + 'static,
    F: Fn(&mut S, T) -> VoxResult<AudioChunk> + Send + 'static,
{
    let state = (chunks.into_iter(), synthesize);
    Box::pin(stream::try_unfold(
        state,
        move |(mut chunks, synthesize)| {
            let sessions = Arc::clone(&sessions);
            async move {
                let Some(chunk) = chunks.next() else {
                    return Ok(None);
                };
                let mut guard = sessions.lock_owned().await;
                let (audio, synthesize) = tokio::task::spawn_blocking(move || {
                    let audio = synthesize(&mut guard, chunk)?;
                    Ok::<_, VoxError>((audio, synthesize))
                })
                .await
                .map_err(|e| VoxError::Internal(format!("TTS chunk task failed: {e}")))??;
                Ok(Some((audio, (chunks, synthesize))))
            }
        },
    ))
}

/// Configure a shared, non-spinning ONNX Runtime global thread pool before loading sessions.
///
/// Prevents multiple ONNX sessions from spawning competing spin-waiting thread pools that
/// exhaust container CFS CPU quotas. Returns `Ok(false)` if the environment was already
/// initialized earlier in the process.
///
/// # Errors
/// Returns an error if ONNX Runtime fails to configure or commit the global thread pool.
pub fn init_ort_environment(threading: &ThreadingConfig) -> Result<bool> {
    let pool = GlobalThreadPoolOptions::default()
        .with_intra_threads(threading.intra_op_threads.max(1))?
        .with_inter_threads(threading.inter_op_threads.max(1))?
        .with_spin_control(threading.ort_spin_control)?
        .with_flush_to_zero()?;
    ort::init()
        .with_name("voxd")
        .with_global_thread_pool(pool)
        .commit()
        .context("failed initializing ORT global environment")
}

fn configure_ort_threading(
    builder: ort::session::builder::SessionBuilder,
    threading: &ThreadingConfig,
) -> ort::Result<ort::session::builder::SessionBuilder> {
    builder
        .with_parallel_execution(threading.inter_op_threads > 1)?
        .with_intra_threads(threading.intra_op_threads.max(1))?
        .with_inter_threads(threading.inter_op_threads.max(1))?
        .with_intra_op_spinning(threading.ort_spin_control)?
        .with_inter_op_spinning(threading.ort_spin_control)
}

fn configure_ort_builder(
    threading: &ThreadingConfig,
) -> Result<ort::session::builder::SessionBuilder> {
    let builder = Session::builder()?
        .with_optimization_level(GraphOptimizationLevel::Level3)?
        .with_denormal_as_zero()?
        .with_approximate_gelu()?;
    configure_ort_threading(builder, threading).context("failed configuring ORT session")
}

/// Build an ONNX Runtime session with explicit CPU thread limits so 2–4 core nodes never thrash.
///
/// # Errors
/// Returns an error if ONNX Runtime fails to initialize or load the model file.
pub fn build_ort_session(path: impl AsRef<Path>, threading: &ThreadingConfig) -> Result<Session> {
    let path = model_path(path.as_ref())?;
    let builder = configure_ort_builder(threading)?;
    if is_gzip(&path) {
        builder.commit_from_memory(&read_model_file(&path, MODEL_BYTES)?)
    } else {
        // Preserve relative external tensor paths for uncompressed ONNX models.
        builder.commit_from_file(&path)
    }
    .with_context(|| format!("failed loading ONNX model {}", path.display()))
}

/// Convert an ONNX dynamic tensor dimension (`i64`) into a validated `usize`.
///
/// # Errors
/// Returns an error if the dimension is negative or out of `usize` range.
pub(crate) fn dim_to_usize(dim: i64, label: &str) -> Result<usize, crate::error::VoxError> {
    usize::try_from(dim)
        .map_err(|_| crate::error::VoxError::Internal(format!("invalid {label} dimension: {dim}")))
}

#[cfg(test)]
mod tests {
    use std::io::Write;

    use flate2::{Compression, write::GzEncoder};
    use futures_util::TryStreamExt;

    use super::*;

    pub(super) fn write_gzip(path: &Path, bytes: &[u8]) -> Result<()> {
        let mut encoder = GzEncoder::new(File::create(path)?, Compression::fast());
        encoder.write_all(bytes)?;
        encoder.finish()?;
        Ok(())
    }

    #[test]
    fn mono_output_rejects_stereo_or_invalid_samples() -> Result<()> {
        check_mono_output(&[1, 1, 2], &[0.0, 0.1])?;
        assert!(check_mono_output(&[1, 2, 1], &[0.0, 0.1]).is_err());
        assert!(check_mono_output(&[1, 1], &[f32::NAN]).is_err());
        Ok(())
    }

    #[test]
    fn onnx_session_loads_compressed_sibling() -> Result<()> {
        // ONNX IR 8 protobuf: test(x: float[1]) -> y: float[1] = Identity(x), opset 13.
        let identity = b"\x08\x08\x3a\x3a\x0a\x10\x0a\x01x\x12\x01y\x22\x08Identity\x12\x04test\
            \x5a\x0f\x0a\x01x\x12\x0a\x0a\x08\x08\x01\x12\x04\x0a\x02\x08\x01\
            \x62\x0f\x0a\x01y\x12\x0a\x0a\x08\x08\x01\x12\x04\x0a\x02\x08\x01\
            \x42\x02\x10\x0d";
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("model.onnx");
        write_gzip(&path.with_added_extension("gz"), identity)?;
        let threading = ThreadingConfig::default();
        let _ = init_ort_environment(&threading)?;
        let session = build_ort_session(&path, &threading)?;
        assert_eq!(session.outputs.len(), 1);
        Ok(())
    }

    #[test]
    fn decoded_limit_applies_to_plain_and_compressed_assets() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("tts.json");
        write_gzip(&path.with_added_extension("gz"), b"[15]")?;
        assert_eq!(load_json::<Vec<i64>>(&path)?, [15]);
        assert!(read_asset(&path, 3).is_err());
        std::fs::write(&path, b"[42]")?;
        assert_eq!(read_asset(&path, 4)?, b"[42]");
        assert!(read_asset(&path, 3).is_err());
        Ok(())
    }

    #[test]
    fn model_read_rejects_bad_gzip_and_oversized_files() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("model.onnx.gz");
        std::fs::write(&path, b"not compressed")?;
        assert!(read_maybe_gzip(&path).is_err());
        let oversized = dir.path().join("model.onnx");
        File::create(&oversized)?.set_len(MODEL_BYTES + 1)?;
        assert!(model_path(&oversized).is_err());
        Ok(())
    }

    #[test]
    fn compressed_voice_names_require_exact_selection() -> Result<()> {
        let dir = tempfile::tempdir()?;
        write_gzip(&dir.path().join("F1.json.gz"), b"42")?;
        let voices = load_voices(dir.path(), "json", load_json::<i64>)?;
        assert_eq!(resolve_voice(&voices, None, "F1")?.1, &42);
        assert!(resolve_voice(&voices, Some("F2"), "F1").is_err());
        assert!(resolve_voice(&voices, None, "missing").is_err());
        std::fs::write(dir.path().join("F1.json"), b"99")?;
        assert!(load_voices(dir.path(), "json", load_json::<i64>).is_err());
        Ok(())
    }

    #[tokio::test]
    async fn backpressure_releases_session_and_drop_skips_remaining_chunks() -> Result<()> {
        let sessions = Arc::new(Mutex::new(Vec::new()));
        let mut stream = stream_synthesis(Arc::clone(&sessions), vec![1, 2], |calls, id| {
            calls.push(id);
            Ok(AudioChunk {
                samples: vec![0.0],
                sample_rate: 24_000,
            })
        });
        assert!(stream.try_next().await?.is_some());
        assert_eq!(*sessions.try_lock()?, [1]);
        drop(stream);
        assert_eq!(*sessions.try_lock()?, [1]);
        Ok(())
    }
}
