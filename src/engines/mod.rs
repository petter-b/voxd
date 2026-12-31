pub mod kokoro;
pub mod supertonic;
pub mod tinyasr;
pub mod turn;
pub mod upstream;

use std::io::Read;
use std::path::Path;

use anyhow::{Context, Result};
use flate2::read::GzDecoder;
use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;

use crate::config::ThreadingConfig;

/// Read a model file, transparently gunzipping if the path ends with `.gz`.
///
/// # Errors
/// Returns an error if the file cannot be read or gzip decompression fails.
pub fn read_maybe_gzip(path: impl AsRef<Path>) -> Result<Vec<u8>> {
    let path = path.as_ref();
    let raw = std::fs::read(path)
        .with_context(|| format!("failed to read model file {}", path.display()))?;
    let is_gz = path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("gz"));
    if is_gz {
        let mut decoder = GzDecoder::new(raw.as_slice());
        let mut out = Vec::new();
        decoder
            .read_to_end(&mut out)
            .with_context(|| format!("failed to gunzip {}", path.display()))?;
        Ok(out)
    } else {
        Ok(raw)
    }
}

/// Build an ONNX Runtime session with explicit CPU thread limits so 2–4 core nodes never thrash.
///
/// # Errors
/// Returns an error if ONNX Runtime fails to initialize or load the model file.
pub fn build_ort_session(path: impl AsRef<Path>, threading: &ThreadingConfig) -> Result<Session> {
    let path = path.as_ref();
    Session::builder()
        .context("failed creating ORT session builder")?
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .context("failed setting ORT optimization level")?
        .with_intra_threads(threading.intra_op_threads.max(1))
        .context("failed setting ORT intra_op threads")?
        .with_inter_threads(threading.inter_op_threads.max(1))
        .context("failed setting ORT inter_op threads")?
        .commit_from_file(path)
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
