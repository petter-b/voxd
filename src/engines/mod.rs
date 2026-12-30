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
pub fn read_maybe_gzip(path: impl AsRef<Path>) -> Result<Vec<u8>> {
    let path = path.as_ref();
    let raw = std::fs::read(path)
        .with_context(|| format!("failed to read model file {}", path.display()))?;
    let is_gz = path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("gz"));
    if is_gz {
        let mut decoder = GzDecoder::new(&raw[..]);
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
