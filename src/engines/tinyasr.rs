use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use anyhow::{Context, Result, bail};
use async_trait::async_trait;
use tracing::info;

use crate::engines::read_maybe_gzip;
use crate::error::{VoxError, VoxResult};
use crate::traits::{
    SttEngine, SttStream, SttStreamEvent, TranscribeOptions, TranscriptWord, TranscriptionResult,
};

struct LoadedPack {
    models: Arc<tinyasr::Models>,
    langs: Vec<String>,
}

/// Multi-pack `TinyASR` engine (e.g. English + Nordic packs behind one semantic alias)
/// with optional `tinylid` automatic language detection.
pub struct TinyAsrEngine {
    alias: String,
    packs: Vec<LoadedPack>,
    lid: Option<Mutex<tinyasr::lid::Model>>,
    default_language: String,
    beam: usize,
}

impl TinyAsrEngine {
    /// Load one or more `TinyASR` language packs alongside Silero VAD and optional `tinylid`.
    ///
    /// # Errors
    /// Returns an error if no packs are given or any model file cannot be read or parsed.
    pub fn load(
        alias: String,
        pack_paths: &[PathBuf],
        vad_path: &Path,
        lid_path: Option<&Path>,
        default_language: String,
        beam: usize,
        threads: usize,
    ) -> Result<Self> {
        if pack_paths.is_empty() {
            bail!("TinyASR alias '{alias}' requires at least one model pack");
        }
        let vad_bytes = read_maybe_gzip(vad_path)?;
        let packs = pack_paths
            .iter()
            .map(|p| load_pack(&alias, p, &vad_bytes, threads))
            .collect::<Result<Vec<_>>>()?;
        let lid = lid_path
            .map(|lp| load_lid(&alias, lp, &vad_bytes))
            .transpose()?;

        Ok(Self {
            alias,
            packs,
            lid,
            default_language,
            beam: beam.max(1),
        })
    }

    fn all_langs(&self) -> Vec<String> {
        let mut out = Vec::new();
        for p in &self.packs {
            for l in &p.langs {
                if !out.contains(l) {
                    out.push(l.clone());
                }
            }
        }
        out
    }

    fn resolve_pack_and_lang(
        &self,
        requested: Option<&str>,
        samples_16k: Option<&[f32]>,
    ) -> VoxResult<(Arc<tinyasr::Models>, String)> {
        if let Some(req) = requested.map(str::trim).filter(|s| !s.is_empty()) {
            return self.find_pack(req).ok_or_else(|| {
                VoxError::BadRequest(format!(
                    "language '{req}' is not supported by alias '{}' (available: {:?})",
                    self.alias,
                    self.all_langs()
                ))
            });
        }

        if let Some(detected) = self.detect_language(samples_16k) {
            return Ok(detected);
        }

        if let Some(default_match) = self.find_pack(&self.default_language) {
            return Ok(default_match);
        }

        let first = self
            .packs
            .first()
            .context("TinyASR engine has no loaded packs")?;
        let fallback_lang = first
            .langs
            .first()
            .cloned()
            .context("TinyASR pack has no languages")?;
        Ok((first.models.clone(), fallback_lang))
    }

    fn detect_language(
        &self,
        samples_16k: Option<&[f32]>,
    ) -> Option<(Arc<tinyasr::Models>, String)> {
        let lid_mutex = self.lid.as_ref()?;
        let audio = samples_16k.filter(|a| a.len() >= 4_000)?;
        let langs = self.all_langs();
        let lang_refs: Vec<&str> = langs.iter().map(String::as_str).collect();
        let lid = lid_mutex.lock().ok()?;
        let (detected, _prob) = lid.detect(audio, &lang_refs)?;
        self.find_pack(&detected)
    }

    fn find_pack(&self, code: &str) -> Option<(Arc<tinyasr::Models>, String)> {
        let needle = code.trim().to_ascii_lowercase();
        for p in &self.packs {
            for l in &p.langs {
                let lower = l.to_ascii_lowercase();
                if lower == needle || lower.split(['-', '_']).next() == Some(needle.as_str()) {
                    return Some((p.models.clone(), l.clone()));
                }
            }
        }
        None
    }
}

fn load_pack(alias: &str, path: &Path, vad_bytes: &[u8], threads: usize) -> Result<LoadedPack> {
    let asr_bytes = read_maybe_gzip(path)?;
    let mut models = tinyasr::Models::load(tinyasr::Files {
        asr: &asr_bytes,
        vad: vad_bytes,
    })
    .map_err(|e| anyhow::anyhow!("failed loading TinyASR pack {}: {e}", path.display()))?;
    if threads > 1 {
        models.set_threads(threads);
    }
    let langs: Vec<String> = models.langs().into_iter().map(str::to_string).collect();
    info!(alias = %alias, pack = %path.display(), languages = ?langs, "loaded TinyASR pack");
    Ok(LoadedPack {
        models: Arc::new(models),
        langs,
    })
}

fn load_lid(alias: &str, path: &Path, vad_bytes: &[u8]) -> Result<Mutex<tinyasr::lid::Model>> {
    let lid_bytes = read_maybe_gzip(path)?;
    let mut lid_model = tinyasr::lid::Model::from_bytes(&lid_bytes)
        .map_err(|e| anyhow::anyhow!("failed loading tinylid {}: {e}", path.display()))?;
    lid_model
        .set_vad(vad_bytes)
        .map_err(|e| anyhow::anyhow!("failed binding VAD to tinylid: {e}"))?;
    info!(alias = %alias, lid = %path.display(), "loaded tinylid model");
    Ok(Mutex::new(lid_model))
}

#[async_trait]
impl SttEngine for TinyAsrEngine {
    fn id(&self) -> &str {
        &self.alias
    }

    fn supported_languages(&self) -> Vec<String> {
        self.all_langs()
    }

    async fn transcribe(
        &self,
        samples_16k: Vec<f32>,
        opts: TranscribeOptions,
    ) -> VoxResult<TranscriptionResult> {
        let duration_secs = sample_count_to_secs(samples_16k.len(), tinyasr::SAMPLE_RATE);
        let (models, lang) =
            self.resolve_pack_and_lang(opts.language.as_deref(), Some(&samples_16k))?;
        let beam = self.beam;

        tokio::task::spawn_blocking(move || {
            run_batch_transcription(&models, &lang, beam, &samples_16k, duration_secs)
        })
        .await
        .map_err(|e| VoxError::Internal(format!("tinyasr worker panicked: {e}")))?
    }

    fn create_stream(&self, opts: &TranscribeOptions) -> VoxResult<Option<Box<dyn SttStream>>> {
        let (models, lang) = self.resolve_pack_and_lang(opts.language.as_deref(), None)?;
        let stream = TinyAsrStream::new(models, lang)?;
        Ok(Some(Box::new(stream)))
    }
}

fn run_batch_transcription(
    models: &tinyasr::Models,
    lang: &str,
    beam: usize,
    samples_16k: &[f32],
    duration_secs: f32,
) -> VoxResult<TranscriptionResult> {
    let mut tx = tinyasr::Transcription::new(models, lang, beam)
        .map_err(|e| VoxError::Internal(format!("tinyasr transcription init: {e}")))?;
    tx.push(samples_16k);
    tx.finish();

    let mut words = Vec::new();
    let mut text = String::new();
    for piece in tx {
        for w in piece {
            append_word(&mut text, &w);
            words.push(TranscriptWord {
                word: w.text,
                start: w.start,
                end: w.end,
            });
        }
    }

    Ok(TranscriptionResult {
        text: text.trim().to_string(),
        language: Some(lang.to_string()),
        duration_secs,
        words,
    })
}

/// Owns an `Arc<tinyasr::Models>` alongside a live `tinyasr::Session` via a
/// small synchronous worker thread so we avoid self-referential lifetimes and
/// keep `Send` cleanly without any `unsafe` code.
struct TinyAsrStream {
    req_tx: std::sync::mpsc::Sender<StreamCmd>,
    resp_rx: std::sync::mpsc::Receiver<VoxResult<Vec<SttStreamEvent>>>,
}

enum StreamCmd {
    Push(Vec<f32>),
    Finish,
}

impl TinyAsrStream {
    fn new(models: Arc<tinyasr::Models>, lang: String) -> VoxResult<Self> {
        let (req_tx, req_rx) = std::sync::mpsc::channel::<StreamCmd>();
        let (resp_tx, resp_rx) = std::sync::mpsc::channel::<VoxResult<Vec<SttStreamEvent>>>();
        let (init_tx, init_rx) = std::sync::mpsc::channel::<VoxResult<()>>();

        std::thread::Builder::new()
            .name("voxd-tinyasr-stream".to_string())
            .spawn(move || run_stream_worker(&models, &lang, &init_tx, &req_rx, &resp_tx))
            .map_err(|e| {
                VoxError::Internal(format!("failed spawning tinyasr stream thread: {e}"))
            })?;

        init_rx
            .recv()
            .map_err(|_| VoxError::Internal("tinyasr stream init channel closed".into()))??;

        Ok(Self { req_tx, resp_rx })
    }
}

fn run_stream_worker(
    models: &tinyasr::Models,
    lang: &str,
    init_tx: &std::sync::mpsc::Sender<VoxResult<()>>,
    req_rx: &std::sync::mpsc::Receiver<StreamCmd>,
    resp_tx: &std::sync::mpsc::Sender<VoxResult<Vec<SttStreamEvent>>>,
) {
    let mut session = match tinyasr::Session::new(models, lang, tinyasr::Options::default()) {
        Ok(s) => {
            if init_tx.send(Ok(())).is_err() {
                return;
            }
            s
        }
        Err(e) => {
            drop(init_tx.send(Err(VoxError::Internal(format!(
                "tinyasr session init failed: {e}"
            )))));
            return;
        }
    };

    while let Ok(cmd) = req_rx.recv() {
        let raw_events = match cmd {
            StreamCmd::Push(samples) => session.push(&samples),
            StreamCmd::Finish => session.finish(),
        };
        if resp_tx.send(Ok(map_tinyasr_events(raw_events))).is_err() {
            break;
        }
    }
}

impl SttStream for TinyAsrStream {
    fn push(&mut self, samples_16k: &[f32]) -> VoxResult<Vec<SttStreamEvent>> {
        self.req_tx
            .send(StreamCmd::Push(samples_16k.to_vec()))
            .map_err(|_| VoxError::Internal("tinyasr stream closed".into()))?;
        self.resp_rx
            .recv()
            .map_err(|_| VoxError::Internal("tinyasr stream response closed".into()))?
    }

    fn finish(&mut self) -> VoxResult<Vec<SttStreamEvent>> {
        self.req_tx
            .send(StreamCmd::Finish)
            .map_err(|_| VoxError::Internal("tinyasr stream closed".into()))?;
        self.resp_rx
            .recv()
            .map_err(|_| VoxError::Internal("tinyasr stream response closed".into()))?
    }
}

fn map_tinyasr_events(events: Vec<tinyasr::Event>) -> Vec<SttStreamEvent> {
    events.into_iter().filter_map(map_single_event).collect()
}

fn map_single_event(ev: tinyasr::Event) -> Option<SttStreamEvent> {
    match ev {
        tinyasr::Event::Partial { open, tail } => {
            let mut text = String::new();
            for w in open.iter().chain(tail.iter()) {
                append_word(&mut text, w);
            }
            let trimmed = text.trim();
            (!trimmed.is_empty()).then(|| SttStreamEvent::Partial(trimmed.to_string()))
        }
        tinyasr::Event::Commit(words) | tinyasr::Event::Replace(words) => {
            let mut text = String::new();
            let mut mapped_words = Vec::with_capacity(words.len());
            for w in words {
                append_word(&mut text, &w);
                mapped_words.push(TranscriptWord {
                    word: w.text,
                    start: w.start,
                    end: w.end,
                });
            }
            let trimmed = text.trim();
            (!trimmed.is_empty()).then(|| SttStreamEvent::Final {
                text: trimmed.to_string(),
                words: mapped_words,
            })
        }
        tinyasr::Event::Eou { at, p } => Some(SttStreamEvent::EndOfUtterance {
            at_secs: at,
            probability: p,
        }),
    }
}

fn append_word(buf: &mut String, word: &tinyasr::Word) {
    if !buf.is_empty() && !word.join {
        buf.push(' ');
    }
    buf.push_str(&word.text);
}

#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
fn sample_count_to_secs(samples: usize, sample_rate: u32) -> f32 {
    (samples as f64 / f64::from(sample_rate.max(1))) as f32
}
