use std::path::{Path, PathBuf};
use std::sync::{Arc, mpsc};

use anyhow::{Result, bail};
use async_trait::async_trait;
use tracing::info;

use crate::audio::sample_count_to_secs;
use crate::engines::read_maybe_gzip;
use crate::error::{VoxError, VoxResult};
use crate::traits::{
    SttEngine, SttStream, SttStreamEvent, TranscribeOptions, TranscriptWord, TranscriptionResult,
};

// Silero inside tinylid needs at least 250 ms of voiced audio.
const LID_INTERVAL: usize = 8_000;
const LID_MAX_PREFIX: usize = 16_000 * 8;
const LID_PROBE_SAMPLES: usize = 16_000 * 2;
// tinylid always picks a winner for speech, even on a very weak match.
// Wait for more evidence in live mode, but use the best guess at flush.
const LID_MIN_LIVE_PROBABILITY: f32 = 0.25;

struct LoadedPack {
    models: Arc<tinyasr::Models>,
    langs: Vec<String>,
}

/// Multi-pack `TinyASR` engine (e.g. English + Nordic packs behind one semantic alias)
/// with optional `tinylid` automatic language detection.
/// A prompt biases rare words during full-context decoding.
#[derive(Clone)]
pub struct TinyAsrEngine {
    alias: String,
    packs: Arc<[LoadedPack]>,
    lid: Option<Arc<tinyasr::lid::Model>>,
    default_language: String,
    beam: usize,
}

impl TinyAsrEngine {
    /// Load one or more `TinyASR` language packs alongside Silero VAD and optional `tinylid`.
    ///
    /// # Errors
    /// Returns an error if no packs are given, if the default language is unsupported, or if any model fails to load.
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

        let engine = Self {
            alias,
            packs: packs.into(),
            lid,
            default_language,
            beam: beam.max(1),
        };
        engine.find_pack(&engine.default_language)?;
        Ok(engine)
    }

    fn detect_language(
        &self,
        audio: &[f32],
        minimum_probability: f32,
    ) -> VoxResult<Option<String>> {
        let Some(lid) = &self.lid else {
            return Ok(None);
        };
        let langs = self.supported_languages();
        let candidates: Vec<_> = langs.iter().map(String::as_str).collect();
        let Some((language, probability)) = lid.detect(audio, &candidates) else {
            return Ok(None);
        };
        if !(0.0..=1.0).contains(&probability) {
            return Err(VoxError::Internal(
                "tinylid returned an invalid probability".into(),
            ));
        }
        if probability < minimum_probability {
            return Ok(None);
        }
        let code = match_language(&langs, &language).ok_or_else(|| {
            VoxError::Internal(format!(
                "tinylid returned unsupported language '{language}'"
            ))
        })?;
        Ok(Some(code.clone()))
    }

    fn find_pack(&self, code: &str) -> VoxResult<(Arc<tinyasr::Models>, String)> {
        let langs = self.supported_languages();
        let matched = match_language(&langs, code).ok_or_else(|| {
            VoxError::BadRequest(format!(
                "language '{code}' is unsupported or ambiguous for alias '{}' (available: {langs:?})",
                self.alias,
            ))
        })?;
        let pack = self
            .packs
            .iter()
            .find(|pack| pack.langs.contains(matched))
            .ok_or_else(|| VoxError::Internal("TinyASR language has no model pack".into()))?;
        Ok((pack.models.clone(), matched.clone()))
    }

    fn start_stream(
        &self,
        language: Option<&str>,
        prompt: Option<String>,
    ) -> VoxResult<Box<dyn SttStream>> {
        let (models, lang) = self.find_pack(language.unwrap_or(&self.default_language))?;
        let stream = TinyAsrStream::new(models, lang, self.beam, prompt)?;
        Ok(Box::new(stream))
    }
}

// Prefer an exact code across all packs. A bare subtag must identify one variant.
fn match_language<'a>(langs: &'a [String], code: &str) -> Option<&'a String> {
    let code = code.trim().replace('_', "-");
    if let Some(exact) = langs
        .iter()
        .find(|lang| lang.replace('_', "-").eq_ignore_ascii_case(&code))
    {
        return Some(exact);
    }
    if let Some((base, suffix)) = code.split_once('-') {
        if !is_language_variant(suffix) {
            return None;
        }
        // An explicitly requested variant may use its generic pack, never
        // a different regional variant just because it happens to be first.
        return langs.iter().find(|lang| lang.eq_ignore_ascii_case(base));
    }
    let mut variants = langs.iter().filter(|lang| {
        lang.split_once(['-', '_'])
            .is_some_and(|(base, _)| base.eq_ignore_ascii_case(&code))
    });
    let matched = variants.next()?;
    variants.next().is_none().then_some(matched)
}

fn is_language_variant(suffix: &str) -> bool {
    suffix.split('-').all(|part| {
        (2..=8).contains(&part.len()) && part.bytes().all(|byte| byte.is_ascii_alphanumeric())
    })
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

fn load_lid(alias: &str, path: &Path, vad_bytes: &[u8]) -> Result<Arc<tinyasr::lid::Model>> {
    let lid_bytes = read_maybe_gzip(path)?;
    let mut lid_model = tinyasr::lid::Model::from_bytes(&lid_bytes)
        .map_err(|e| anyhow::anyhow!("failed loading tinylid {}: {e}", path.display()))?;
    lid_model
        .set_vad(vad_bytes)
        .map_err(|e| anyhow::anyhow!("failed binding VAD to tinylid: {e}"))?;
    info!(alias = %alias, lid = %path.display(), "loaded tinylid model");
    Ok(Arc::new(lid_model))
}

#[async_trait]
impl SttEngine for TinyAsrEngine {
    fn id(&self) -> &str {
        &self.alias
    }

    fn supports_eou(&self) -> bool {
        true
    }

    fn supported_languages(&self) -> Vec<String> {
        let mut langs = Vec::new();
        for code in self.packs.iter().flat_map(|pack| &pack.langs) {
            if !langs.contains(code) {
                langs.push(code.clone());
            }
        }
        langs
    }

    async fn transcribe(
        &self,
        samples_16k: Vec<f32>,
        opts: TranscribeOptions,
    ) -> VoxResult<TranscriptionResult> {
        let engine = self.clone();
        tokio::task::spawn_blocking(move || {
            let language = match opts.language {
                Some(language) => language,
                None => engine
                    .detect_language(&samples_16k, 0.0)?
                    .unwrap_or_else(|| engine.default_language.clone()),
            };
            let (models, lang) = engine.find_pack(&language)?;
            run_batch_transcription(
                &models,
                &lang,
                engine.beam,
                &samples_16k,
                opts.prompt.as_deref(),
            )
        })
        .await
        .map_err(|e| VoxError::Internal(format!("tinyasr worker panicked: {e}")))?
    }

    fn create_stream(&self, opts: &TranscribeOptions) -> VoxResult<Option<Box<dyn SttStream>>> {
        if opts.language.is_some() || self.lid.is_none() {
            return self
                .start_stream(opts.language.as_deref(), opts.prompt.clone())
                .map(Some);
        }
        let detector = self.clone();
        let engine = self.clone();
        let prompt = opts.prompt.clone();
        Ok(Some(Box::new(AutoLanguageStream::Buffering {
            audio: Vec::with_capacity(LID_INTERVAL),
            detect: move |audio: &[f32], minimum| detector.detect_language(audio, minimum),
            start: move |language: Option<&str>| engine.start_stream(language, prompt.clone()),
        })))
    }
}

fn run_batch_transcription(
    models: &tinyasr::Models,
    lang: &str,
    beam: usize,
    samples_16k: &[f32],
    prompt: Option<&str>,
) -> VoxResult<TranscriptionResult> {
    let mut tx = tinyasr::Transcription::new(models, lang, beam)
        .map_err(|e| VoxError::Internal(format!("tinyasr transcription init: {e}")))?;
    if let Some(prompt) = prompt {
        tx.set_context(&[(prompt, 1.0)], tinyasr::DEFAULT_CONTEXT_SCORE);
    }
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
        duration_secs: sample_count_to_secs(samples_16k.len(), tinyasr::SAMPLE_RATE),
        words,
    })
}

// Probe every half second, retrying after leading silence. Bound the audio
// retained for replay even when the detector never recognizes speech.
enum AutoLanguageStream<D, S> {
    Buffering {
        audio: Vec<f32>,
        detect: D,
        start: S,
    },
    Running(Box<dyn SttStream>),
}

impl<D, S> SttStream for AutoLanguageStream<D, S>
where
    D: Fn(&[f32], f32) -> VoxResult<Option<String>> + Send,
    S: Fn(Option<&str>) -> VoxResult<Box<dyn SttStream>> + Send,
{
    fn push(&mut self, mut samples: &[f32]) -> VoxResult<Vec<SttStreamEvent>> {
        let (audio, detect, start) = match self {
            Self::Running(stream) => return stream.push(samples),
            Self::Buffering {
                audio,
                detect,
                start,
            } => (audio, detect, start),
        };
        while !samples.is_empty() {
            let needed = LID_INTERVAL - audio.len() % LID_INTERVAL;
            let (prefix, rest) = samples.split_at(needed.min(samples.len()));
            audio.extend_from_slice(prefix);
            samples = rest;
            if prefix.len() < needed {
                break;
            }
            let language = probe_live_language(audio, &*detect)?;
            if language.is_some() || audio.len() >= LID_MAX_PREFIX {
                let mut stream = start(language.as_deref())?;
                let events = replay_audio(stream.as_mut(), audio, samples)?;
                *self = Self::Running(stream);
                return Ok(events);
            }
        }
        Ok(Vec::new())
    }

    fn finish(&mut self) -> VoxResult<Vec<SttStreamEvent>> {
        match self {
            Self::Running(stream) => stream.finish(),
            Self::Buffering {
                audio,
                detect,
                start,
            } => {
                if audio.is_empty() {
                    return Ok(Vec::new());
                }
                let language = detect(audio, 0.0)?;
                let mut stream = start(language.as_deref())?;
                let mut events = stream.push(audio)?;
                events.extend(stream.finish()?);
                *self = Self::Running(stream);
                Ok(events)
            }
        }
    }
}

fn probe_live_language(
    audio: &[f32],
    detect: impl Fn(&[f32], f32) -> VoxResult<Option<String>>,
) -> VoxResult<Option<String>> {
    if audio.len() >= LID_MAX_PREFIX {
        return detect(audio, 0.0);
    }
    // Avoid re-running Silero over the entire prefix after each silent window.
    let recent = audio
        .last_chunk::<LID_PROBE_SAMPLES>()
        .map_or(audio, |window| window.as_slice());
    detect(recent, LID_MIN_LIVE_PROBABILITY)
}

fn replay_audio(
    stream: &mut dyn SttStream,
    audio: &[f32],
    rest: &[f32],
) -> VoxResult<Vec<SttStreamEvent>> {
    let mut events = stream.push(audio)?;
    if !rest.is_empty() {
        events.extend(stream.push(rest)?);
    }
    Ok(events)
}

/// Owns an `Arc<tinyasr::Models>` alongside a live `tinyasr::Session` via a
/// small synchronous worker thread so we avoid self-referential lifetimes and
/// keep `Send` cleanly without any `unsafe` code.
struct TinyAsrStream {
    req_tx: mpsc::Sender<StreamCmd>,
    resp_rx: mpsc::Receiver<Vec<SttStreamEvent>>,
}

enum StreamCmd {
    Push(Vec<f32>),
    Finish,
}

impl TinyAsrStream {
    fn new(
        models: Arc<tinyasr::Models>,
        lang: String,
        beam: usize,
        prompt: Option<String>,
    ) -> VoxResult<Self> {
        let (req_tx, req_rx) = mpsc::channel::<StreamCmd>();
        let (resp_tx, resp_rx) = mpsc::channel::<Vec<SttStreamEvent>>();
        let (init_tx, init_rx) = mpsc::channel::<VoxResult<()>>();

        std::thread::Builder::new()
            .name("voxd-tinyasr-stream".to_string())
            .spawn(move || {
                run_stream_worker(
                    &models,
                    &lang,
                    beam,
                    prompt.as_deref(),
                    &init_tx,
                    &req_rx,
                    &resp_tx,
                );
            })
            .map_err(|e| {
                VoxError::Internal(format!("failed spawning tinyasr stream thread: {e}"))
            })?;

        init_rx
            .recv()
            .map_err(|_| VoxError::Internal("tinyasr stream init channel closed".into()))??;

        Ok(Self { req_tx, resp_rx })
    }

    fn exchange(&self, command: StreamCmd) -> VoxResult<Vec<SttStreamEvent>> {
        self.req_tx
            .send(command)
            .map_err(|_| VoxError::Internal("tinyasr stream closed".into()))?;
        self.resp_rx
            .recv()
            .map_err(|_| VoxError::Internal("tinyasr stream response closed".into()))
    }
}

fn run_stream_worker(
    models: &tinyasr::Models,
    lang: &str,
    beam: usize,
    prompt: Option<&str>,
    init_tx: &mpsc::Sender<VoxResult<()>>,
    req_rx: &mpsc::Receiver<StreamCmd>,
    resp_tx: &mpsc::Sender<Vec<SttStreamEvent>>,
) {
    let mut session = match tinyasr::Session::new(
        models,
        lang,
        tinyasr::Options {
            beam,
            ..Default::default()
        },
    ) {
        Ok(mut s) => {
            if let Some(prompt) = prompt {
                s.set_context(&[(prompt, 1.0)], tinyasr::DEFAULT_CONTEXT_SCORE);
            }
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
        if resp_tx.send(map_tinyasr_events(raw_events)).is_err() {
            break;
        }
    }
}

impl SttStream for TinyAsrStream {
    fn push(&mut self, samples_16k: &[f32]) -> VoxResult<Vec<SttStreamEvent>> {
        self.exchange(StreamCmd::Push(samples_16k.to_vec()))
    }

    fn finish(&mut self) -> VoxResult<Vec<SttStreamEvent>> {
        self.exchange(StreamCmd::Finish)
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn language_routing_prefers_exact_codes_and_rejects_ambiguous_variants() {
        let codes = ["en-GB", "en", "ku-Sorani", "ku-Kurmanji", "pt_BR"].map(str::to_owned);
        let matched = |code: &str| match_language(&codes, code).map(String::as_str);
        assert_eq!(matched(" EN "), Some("en"));
        assert_eq!(matched("en_GB"), Some("en-GB"));
        assert_eq!(matched("pt"), Some("pt_BR"));
        assert_eq!(matched("ku"), None);
        assert_eq!(matched("en-US"), Some("en"));
        assert_eq!(matched("pt-PT"), None);
        assert_eq!(matched("en--US"), None);
        assert_eq!(matched(""), None);
    }

    struct EchoStream;

    impl SttStream for EchoStream {
        fn push(&mut self, samples: &[f32]) -> VoxResult<Vec<SttStreamEvent>> {
            Ok(vec![SttStreamEvent::Partial(format!(
                "{} samples: {:?}",
                samples.len(),
                samples.last()
            ))])
        }

        fn finish(&mut self) -> VoxResult<Vec<SttStreamEvent>> {
            Ok(vec![SttStreamEvent::Final {
                text: "done".into(),
                words: vec![],
            }])
        }
    }

    fn echo_after_detection(expected: Vec<f32>) -> impl SttStream {
        AutoLanguageStream::Buffering {
            audio: Vec::new(),
            detect: move |audio: &[f32], _| {
                assert_eq!(audio, expected);
                Ok(Some("sv".into()))
            },
            start: |language: Option<&str>| -> VoxResult<Box<dyn SttStream>> {
                assert_eq!(language, Some("sv"));
                Ok(Box::new(EchoStream))
            },
        }
    }

    #[test]
    fn live_language_window_replays_the_prefix_and_overflow_once() -> VoxResult<()> {
        let mut prefix = vec![0.125; 7999];
        prefix.push(0.25);
        let expected = SttStreamEvent::Partial("8000 samples: Some(0.25)".into());
        let mut stream = echo_after_detection(prefix);
        assert!(stream.push(&vec![0.125; 7999])?.is_empty());
        assert_eq!(
            stream.push(&[0.25, 0.5])?,
            [
                expected,
                SttStreamEvent::Partial("1 samples: Some(0.5)".into())
            ],
        );
        assert_eq!(
            stream.push(&[1.0])?,
            [SttStreamEvent::Partial("1 samples: Some(1.0)".into())]
        );
        Ok(())
    }

    #[test]
    fn short_turn_flushes_replayed_events_before_final() -> VoxResult<()> {
        let mut stream = echo_after_detection(vec![0.25]);
        assert!(stream.push(&[0.25])?.is_empty());
        assert_eq!(
            stream.finish()?,
            [
                SttStreamEvent::Partial("1 samples: Some(0.25)".into()),
                SttStreamEvent::Final {
                    text: "done".into(),
                    words: vec![]
                },
            ]
        );
        Ok(())
    }

    #[test]
    fn leading_silence_retries_language_detection_without_dropping_audio() -> VoxResult<()> {
        let mut stream = AutoLanguageStream::Buffering {
            audio: Vec::new(),
            detect: |audio: &[f32], _| {
                Ok(audio
                    .iter()
                    .any(|sample| *sample > 0.0)
                    .then(|| "sv".to_owned()))
            },
            start: |language: Option<&str>| -> VoxResult<Box<dyn SttStream>> {
                assert_eq!(language, Some("sv"));
                Ok(Box::new(EchoStream))
            },
        };
        assert!(stream.push(&vec![0.0; 8000])?.is_empty());
        assert_eq!(
            stream.push(&vec![0.25; 8000])?,
            [SttStreamEvent::Partial("16000 samples: Some(0.25)".into())]
        );
        Ok(())
    }

    #[test]
    fn weak_detection_waits_for_more_audio_but_uses_best_guess_at_cap() -> VoxResult<()> {
        let mut stream = AutoLanguageStream::Buffering {
            audio: Vec::new(),
            detect: |_: &[f32], minimum: f32| Ok((0.05 >= minimum).then(|| "sv".to_owned())),
            start: |language: Option<&str>| -> VoxResult<Box<dyn SttStream>> {
                assert_eq!(language, Some("sv"));
                Ok(Box::new(EchoStream))
            },
        };
        assert!(stream.push(&vec![0.0; 127_999])?.is_empty());
        assert_eq!(
            stream.push(&[0.25])?,
            [SttStreamEvent::Partial("128000 samples: Some(0.25)".into())]
        );
        Ok(())
    }

    #[test]
    fn live_language_initialization_errors_reach_the_caller() {
        let mut stream = AutoLanguageStream::Buffering {
            audio: Vec::new(),
            detect: |_: &[f32], _| Ok(Some("sv".into())),
            start: |_: Option<&str>| -> VoxResult<Box<dyn SttStream>> {
                Err(VoxError::Internal("language detection failed".into()))
            },
        };
        assert!(matches!(
            stream.push(&vec![0.0; 8000]),
            Err(VoxError::Internal(_))
        ));
    }
}
