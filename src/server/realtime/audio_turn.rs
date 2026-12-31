use std::mem;
use std::sync::Arc;
use std::vec::IntoIter;

use base64::Engine;
use base64::engine::general_purpose::STANDARD as B64;
use serde_json::json;
use tokio::sync::{mpsc, oneshot};
use tokio::task::spawn_blocking;

use super::session_config::SessionConfig;
use super::{Outbound, RealtimeSession, bad_request, new_id, worker_error};
use crate::audio::{pcm16le_bytes_to_f32, resample_linear};
use crate::error::{VoxError, VoxResult};
use crate::registry::EngineRegistry;
use crate::traits::{SttStream, SttStreamEvent, TurnDetectorSession};

const MAX_PCM_BYTES: usize = 512 * 1024;
const ASR_RATE: u32 = 16_000;
const MAX_TURN_SAMPLES: usize = 120 * ASR_RATE as usize;
const VAD_FRAME: usize = 512;
const MAX_SEMANTIC_CHECKS: u8 = 3;

fn decode_audio(audio: &str, rate: u32, buffered: usize) -> VoxResult<Vec<u8>> {
    if audio.len() > MAX_PCM_BYTES.div_ceil(3) * 4 {
        return Err(bad_request("base64 audio exceeds append limit"));
    }
    let padding = audio
        .bytes()
        .rev()
        .take(2)
        .take_while(|b| *b == b'=')
        .count();
    let decoded = (audio.len() / 4 * 3).saturating_sub(padding);
    check_append(decoded, rate, buffered)?;
    B64.decode(audio)
        .map_err(|e| bad_request(&format!("invalid base64 audio: {e}")))
}

fn check_append(bytes: usize, rate: u32, buffered: usize) -> VoxResult<()> {
    if bytes == 0 || !bytes.is_multiple_of(2) || bytes > MAX_PCM_BYTES {
        return Err(bad_request("expected 1..=262144 complete PCM16 samples"));
    }
    // Round up before decoding or resampling: even one input sample produces output.
    let samples = (bytes as u64 / 2 * u64::from(ASR_RATE)).div_ceil(u64::from(rate));
    if samples > MAX_TURN_SAMPLES.saturating_sub(buffered) as u64 {
        return Err(bad_request(
            "realtime audio exceeds 120 seconds; commit or clear the buffer",
        ));
    }
    Ok(())
}

#[derive(Default)]
pub(super) struct AudioInput {
    detector: Option<Box<dyn TurnDetectorSession>>,
    turn: AudioTurn,
    elapsed_samples: u64,
}

struct AudioTurn {
    item_id: String,
    samples: Vec<f32>,
    speech: SpeechState,
    stream: Option<Box<dyn SttStream>>,
    transcript: Vec<String>,
}

impl Default for AudioTurn {
    fn default() -> Self {
        Self {
            item_id: new_id("item"),
            samples: Vec::new(),
            speech: SpeechState::default(),
            stream: None,
            transcript: Vec::new(),
        }
    }
}

#[derive(Default)]
struct SpeechState {
    started: bool,
    silence: usize,
    checks: u8,
}

#[derive(Default)]
struct TurnUpdate {
    end: Option<TurnEnd>,
    deltas: Vec<String>,
}

struct TurnEnd {
    probability: Option<f32>,
}

impl SpeechState {
    fn detect(
        &mut self,
        detector: &mut dyn TurnDetectorSession,
        samples: &[f32],
        config: &SessionConfig,
    ) -> VoxResult<Option<TurnEnd>> {
        let Some(frame) = samples.last_chunk::<VAD_FRAME>() else {
            return Ok(None);
        };
        let probability = detector.process_vad(frame)?;
        if probability >= config.vad_threshold {
            self.started = true;
            self.silence = 0;
            self.checks = 0;
            return Ok(None);
        }
        if !self.started {
            return Ok(None);
        }
        self.silence += VAD_FRAME;
        if self.silence < config.silence_ms as usize * 16 {
            return Ok(None);
        }
        self.silence = 0;
        self.checks += 1;
        let probability = detector.evaluate_eot(samples)?;
        if self.checks < MAX_SEMANTIC_CHECKS
            && probability.is_some_and(|p| p < config.eot_threshold)
        {
            return Ok(None);
        }
        Ok(Some(TurnEnd { probability }))
    }
}

impl AudioInput {
    pub fn new(registry: &EngineRegistry) -> VoxResult<Self> {
        Ok(Self {
            detector: registry.create_turn_session()?,
            ..Self::default()
        })
    }

    pub fn buffered(&self) -> bool {
        self.turn.buffered_samples() != 0
    }

    pub fn clear(&mut self) {
        self.take_turn();
    }

    fn take_turn(&mut self) -> AudioTurn {
        if let Some(detector) = self.detector.as_mut() {
            detector.reset();
        }
        mem::take(&mut self.turn)
    }

    fn append(
        &mut self,
        samples: &mut IntoIter<f32>,
        config: &SessionConfig,
        registry: &EngineRegistry,
        started: oneshot::Sender<(String, u64)>,
    ) -> VoxResult<TurnUpdate> {
        self.turn.append(
            samples,
            config,
            registry,
            self.detector.as_deref_mut(),
            &mut self.elapsed_samples,
            started,
        )
    }

    pub fn decode_append(&self, audio: &str, rate: u32) -> VoxResult<Vec<u8>> {
        decode_audio(audio, rate, self.turn.buffered_samples())
    }

    fn check_bytes(&self, bytes: usize, rate: u32) -> VoxResult<()> {
        check_append(bytes, rate, self.turn.buffered_samples())
    }

    fn item_id(&self) -> &str {
        &self.turn.item_id
    }
}

impl AudioTurn {
    fn buffered_samples(&self) -> usize {
        self.samples.len()
    }

    fn append(
        &mut self,
        samples: &mut IntoIter<f32>,
        config: &SessionConfig,
        registry: &EngineRegistry,
        detector: Option<&mut (dyn TurnDetectorSession + 'static)>,
        elapsed: &mut u64,
        started: oneshot::Sender<(String, u64)>,
    ) -> VoxResult<TurnUpdate> {
        let mut update = TurnUpdate::default();
        let previous = self.samples.len();
        if let Some(detector) = detector.filter(|_| config.automatic) {
            update.end = self.detect_frames(samples, detector, config, *elapsed, started)?;
        } else {
            self.samples.extend(samples);
        }
        *elapsed += (self.samples.len() - previous) as u64;
        if previous == 0 {
            self.stream = registry
                .get_stt(&config.stt_model)?
                .create_stream(&config.transcription_options())?;
        }
        if let Some(stream) = self.stream.as_mut() {
            let events = stream.push(self.samples.get(previous..).unwrap_or_default())?;
            self.collect(events, config, &mut update);
        }
        Ok(update)
    }

    fn detect_frames(
        &mut self,
        samples: &mut IntoIter<f32>,
        detector: &mut dyn TurnDetectorSession,
        config: &SessionConfig,
        elapsed: u64,
        notify: oneshot::Sender<(String, u64)>,
    ) -> VoxResult<Option<TurnEnd>> {
        let mut notify = Some(notify);
        let initial = self.samples.len();
        while samples.len() > 0 {
            let needed = VAD_FRAME - self.samples.len() % VAD_FRAME;
            self.samples.extend(samples.by_ref().take(needed));
            if !self.samples.len().is_multiple_of(VAD_FRAME) {
                break;
            }
            let started = self.speech.started;
            if let Some(end) = self.speech.detect(detector, &self.samples, config)? {
                return Ok(Some(end));
            }
            if !started
                && self.speech.started
                && let Some(tx) = notify.take()
            {
                let frame_end = elapsed + (self.samples.len() - initial) as u64;
                let ms = (frame_end - VAD_FRAME as u64) / 16;
                drop(tx.send((self.item_id.clone(), ms)));
            }
        }
        Ok(None)
    }

    fn collect(
        &mut self,
        events: Vec<SttStreamEvent>,
        config: &SessionConfig,
        update: &mut TurnUpdate,
    ) {
        for event in events {
            match event {
                SttStreamEvent::Partial(delta) => update.deltas.push(delta),
                SttStreamEvent::Final { text, .. } => self.transcript.push(text),
                SttStreamEvent::EndOfUtterance { probability, .. } => {
                    if config.automatic && probability >= config.eot_threshold {
                        update.end.get_or_insert(TurnEnd {
                            probability: Some(probability),
                        });
                    }
                }
            }
        }
    }

    async fn finish(
        mut self,
        config: &SessionConfig,
        registry: &EngineRegistry,
        out: &Outbound,
    ) -> VoxResult<String> {
        if let Some(mut stream) = self.stream.take() {
            let events = spawn_blocking(move || stream.finish())
                .await
                .map_err(|e| worker_error(&e))??;
            let mut final_update = TurnUpdate::default();
            self.collect(events, config, &mut final_update);
            for delta in final_update.deltas {
                out.transcription_delta(&self.item_id, &delta).await?;
            }
            return Ok(self.transcript.join(" ").trim().to_owned());
        }
        let engine = registry.get_stt(&config.stt_model)?;
        let (tx, mut rx) = mpsc::channel(8);
        let transcription =
            engine.transcribe_with_deltas(self.samples, config.transcription_options(), tx);
        let forward = async {
            while let Some(delta) = rx.recv().await {
                out.transcription_delta(&self.item_id, &delta).await?;
            }
            Ok::<_, VoxError>(())
        };
        let (result, ()) = tokio::try_join!(transcription, forward)?;
        Ok(result.text)
    }
}

impl Outbound {
    async fn transcription_delta(&self, item_id: &str, delta: &str) -> VoxResult<()> {
        if delta.is_empty() {
            return Ok(());
        }
        self.send(
            json!({"type":"conversation.item.input_audio_transcription.delta","item_id":item_id,
                         "content_index":0,"delta":delta}),
        )
        .await
    }
}

impl RealtimeSession {
    pub(super) async fn append_pcm(&mut self, raw: &[u8]) -> VoxResult<()> {
        let rate = self.config.input_sample_rate;
        self.audio.check_bytes(raw.len(), rate)?;
        let mut samples = resample_linear(&pcm16le_bytes_to_f32(raw), rate, ASR_RATE).into_iter();
        while samples.len() > 0 {
            let registry = Arc::clone(&self.state.registry);
            let config = Arc::clone(&self.config);
            let mut audio = mem::take(&mut self.audio);
            // Notify barge-in at the first positive VAD frame, before potentially
            // expensive STT startup, decoding or semantic inference.
            let (tx, started) = oneshot::channel();
            let worker = spawn_blocking(move || {
                let result = audio.append(&mut samples, &config, &registry, tx);
                (audio, samples, result)
            });
            if let Ok((id, ms)) = started.await {
                self.speech_started(&id, ms).await?;
            }
            let (mut audio, remaining, result) = worker.await.map_err(|e| worker_error(&e))?;
            if result.is_err() {
                audio.take_turn();
            }
            self.audio = audio;
            samples = remaining;
            self.publish_update(result?).await?;
        }
        Ok(())
    }

    async fn speech_started(&mut self, id: &str, ms: u64) -> VoxResult<()> {
        if self.config.interrupt_response {
            self.cancel_response(None).await?;
        }
        self.out.send(json!({"type":"input_audio_buffer.speech_started","item_id":id,"audio_start_ms":ms})).await
    }

    async fn publish_update(&mut self, update: TurnUpdate) -> VoxResult<()> {
        for delta in update.deltas {
            self.out
                .transcription_delta(self.audio.item_id(), &delta)
                .await?;
        }
        if let Some(end) = update.end {
            self.out.send(json!({"type":"input_audio_buffer.speech_stopped","item_id":self.audio.item_id(),
                            "audio_end_ms":self.audio.elapsed_samples/16,"eot_probability":end.probability})).await?;
            self.commit_audio().await?;
        }
        Ok(())
    }

    pub(super) async fn commit_audio(&mut self) -> VoxResult<()> {
        if !self.audio.buffered() {
            return Ok(());
        }
        let turn = self.audio.take_turn();
        let id = turn.item_id.clone();
        self.out
            .send(
                json!({"type":"input_audio_buffer.committed","item_id":id,"previous_item_id":null}),
            )
            .await?;
        // A successful decoder may find no words (e.g. a manually committed
        // silent buffer). Complete that item with an empty transcript.
        let transcript = turn
            .finish(&self.config, &self.state.registry, &self.out)
            .await?;
        self.out
            .send(
                json!({"type":"conversation.item.input_audio_transcription.completed",
            "item_id":id,"content_index":0,"transcript":transcript}),
            )
            .await
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::thread::{self, ThreadId};

    use async_trait::async_trait;
    use serde_json::Value;

    use super::*;
    use crate::config::RealtimeConfig;
    use crate::server::AppState;
    use crate::traits::{SttEngine, TranscribeOptions, TranscriptionResult};

    #[test]
    fn pcm_limits_account_for_padding_and_upsampling() {
        assert!(decode_audio("AAA=", 8000, MAX_TURN_SAMPLES - 2).is_ok());
        assert!(decode_audio("AAA=", 8000, MAX_TURN_SAMPLES - 1).is_err());
        assert!(decode_audio("AA==", 16000, 0).is_err());
        assert!(check_append(MAX_PCM_BYTES, 16000, 0).is_ok());
        assert!(check_append(MAX_PCM_BYTES + 2, 16000, 0).is_err());
        assert!(check_append(2, 48000, MAX_TURN_SAMPLES).is_err());
    }

    struct LowConfidenceDetector;

    impl TurnDetectorSession for LowConfidenceDetector {
        fn process_vad(&mut self, frame: &[f32]) -> VoxResult<f32> {
            assert_eq!(frame.len(), 512);
            Ok(frame.first().copied().unwrap_or_default())
        }
        fn evaluate_eot(&mut self, _: &[f32]) -> VoxResult<Option<f32>> {
            Ok(Some(0.1))
        }
        fn reset(&mut self) {}
    }

    #[test]
    fn vad_waits_for_complete_frames_and_bounds_semantic_retries() -> VoxResult<()> {
        let config = SessionConfig::new(&RealtimeConfig {
            silence_ms: 64,
            ..Default::default()
        });
        let mut turn = AudioTurn::default();
        let (tx, mut rx) = oneshot::channel();
        let mut samples = vec![1.0; 511].into_iter();
        turn.detect_frames(&mut samples, &mut LowConfidenceDetector, &config, 0, tx)?;
        assert!(rx.try_recv().is_err());
        let (tx, mut rx) = oneshot::channel();
        let mut samples = vec![0.0; 512 * 6].into_iter();
        let end = turn.detect_frames(&mut samples, &mut LowConfidenceDetector, &config, 511, tx)?;
        assert!(matches!(rx.try_recv(), Ok((_, 0))));
        assert!(end.is_none());
        let (tx, _rx) = oneshot::channel();
        let mut samples = vec![0.0; 2].into_iter();
        let end = turn.detect_frames(
            &mut samples,
            &mut LowConfidenceDetector,
            &config,
            511 + 512 * 6,
            tx,
        )?;
        assert!(end.is_some());
        assert_eq!(samples.len(), 1);
        Ok(())
    }

    struct EouEngine(ThreadId);

    #[async_trait]
    impl SttEngine for EouEngine {
        fn id(&self) -> &'static str {
            "stt-default"
        }
        fn supports_eou(&self) -> bool {
            true
        }
        fn supported_languages(&self) -> Vec<String> {
            Vec::new()
        }
        async fn transcribe(
            &self,
            _: Vec<f32>,
            _: TranscribeOptions,
        ) -> VoxResult<TranscriptionResult> {
            Err(VoxError::Internal("unexpected batch transcription".into()))
        }
        fn create_stream(&self, _: &TranscribeOptions) -> VoxResult<Option<Box<dyn SttStream>>> {
            assert_ne!(thread::current().id(), self.0);
            Ok(Some(Box::new(Self(self.0))))
        }
    }

    impl SttStream for EouEngine {
        fn push(&mut self, _: &[f32]) -> VoxResult<Vec<SttStreamEvent>> {
            assert_ne!(thread::current().id(), self.0);
            Ok(vec![
                SttStreamEvent::Final {
                    text: "one".into(),
                    words: vec![],
                },
                SttStreamEvent::EndOfUtterance {
                    at_secs: 0.1,
                    probability: 0.95,
                },
            ])
        }
        fn finish(&mut self) -> VoxResult<Vec<SttStreamEvent>> {
            assert_ne!(thread::current().id(), self.0);
            Ok(vec![
                SttStreamEvent::Partial("tw".into()),
                SttStreamEvent::Final {
                    text: "two".into(),
                    words: vec![],
                },
                SttStreamEvent::EndOfUtterance {
                    at_secs: 0.1,
                    probability: 0.95,
                },
            ])
        }
    }

    #[tokio::test]
    async fn streaming_eou_finishes_once_off_the_runtime_thread() -> anyhow::Result<()> {
        let engine: Arc<dyn SttEngine> = Arc::new(EouEngine(thread::current().id()));
        let registry = EngineRegistry::from_parts(
            BTreeMap::from([(engine.id().into(), engine)]),
            BTreeMap::new(),
            None,
        );
        let realtime = RealtimeConfig::default();
        let (tx, mut rx) = mpsc::channel(16);
        let snapshot = SessionConfig::new(&realtime).snapshot(&registry);
        assert_eq!(snapshot.get("engine_eou"), Some(&Value::Bool(true)));
        assert_eq!(snapshot.get("turn_detection"), Some(&Value::Null));
        let state = AppState {
            registry: Arc::new(registry),
            realtime,
        };
        let mut session = RealtimeSession::open(state, Outbound(tx)).await?;
        session.append_pcm(&[0; 256]).await?;
        session.commit_audio().await?;
        let stopped = rx.try_recv()?;
        let committed = rx.try_recv()?;
        let delta = rx.try_recv()?;
        assert_eq!(delta.get("delta").and_then(Value::as_str), Some("tw"));
        let completed = rx.try_recv()?;
        assert_eq!(
            stopped.get("type").and_then(Value::as_str),
            Some("input_audio_buffer.speech_stopped")
        );
        assert_eq!(
            committed.get("type").and_then(Value::as_str),
            Some("input_audio_buffer.committed")
        );
        assert_eq!(
            completed.get("transcript").and_then(Value::as_str),
            Some("one two")
        );
        assert_eq!(stopped.get("item_id"), completed.get("item_id"));
        assert!(rx.try_recv().is_err());
        Ok(())
    }
}
