use std::pin::Pin;

use async_trait::async_trait;
use futures_util::Stream;
use serde::{Deserialize, Serialize};

use crate::error::{VoxError, VoxResult};

/// A transcribed word with timestamps (seconds).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TranscriptWord {
    pub word: String,
    pub start: f32,
    pub end: f32,
}

/// Result of a batch transcription request.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TranscriptionResult {
    pub text: String,
    pub language: Option<String>,
    pub duration_secs: f32,
    pub words: Vec<TranscriptWord>,
}

/// Request options for batch or streaming STT.
#[derive(Debug, Clone, Default)]
pub struct TranscribeOptions {
    pub language: Option<String>,
    pub prompt: Option<String>,
    /// Request word timestamps and language metadata when available.
    pub verbose: bool,
}

/// Live streaming STT event emitted as audio chunks are pushed.
#[derive(Debug, Clone, PartialEq)]
pub enum SttStreamEvent {
    Partial(String),
    Final {
        text: String,
        words: Vec<TranscriptWord>,
    },
    EndOfUtterance {
        at_secs: f32,
        probability: f32,
    },
}

/// Stateful per-connection streaming STT session.
pub trait SttStream: Send {
    /// Push 16 kHz mono `f32` samples in `[-1.0, 1.0]`.
    ///
    /// # Errors
    /// Returns an error if the underlying streaming recognizer fails.
    fn push(&mut self, samples_16k: &[f32]) -> VoxResult<Vec<SttStreamEvent>>;

    /// Flush any pending partial words at end-of-turn or disconnect.
    ///
    /// # Errors
    /// Returns an error if final decoding fails.
    fn finish(&mut self) -> VoxResult<Vec<SttStreamEvent>>;
}

/// Speech-to-Text engine boundary.
#[async_trait]
pub trait SttEngine: Send + Sync {
    fn id(&self) -> &str;

    /// Whether a live stream can signal end of utterance without a separate VAD.
    fn supports_eou(&self) -> bool {
        false
    }

    fn supported_languages(&self) -> Vec<String>;

    /// Transcribe a complete 16 kHz mono `f32` audio buffer.
    ///
    /// # Errors
    /// Returns an error if the language is unsupported or transcription fails.
    async fn transcribe(
        &self,
        samples_16k: Vec<f32>,
        opts: TranscribeOptions,
    ) -> VoxResult<TranscriptionResult>;

    /// Forward incremental transcript text while processing an uploaded clip.
    /// Batch engines only return the final transcript.
    ///
    /// # Errors
    /// Returns an error if transcription or the upstream stream fails.
    async fn transcribe_with_deltas(
        &self,
        samples_16k: Vec<f32>,
        opts: TranscribeOptions,
        _deltas: tokio::sync::mpsc::Sender<String>,
    ) -> VoxResult<TranscriptionResult> {
        self.transcribe(samples_16k, opts).await
    }

    /// Create a live streaming STT session if supported by this engine.
    ///
    /// # Errors
    /// Returns an error if the streaming session cannot be initialized.
    fn create_stream(&self, _opts: &TranscribeOptions) -> VoxResult<Option<Box<dyn SttStream>>> {
        Ok(None)
    }
}

/// Request options for TTS synthesis.
#[derive(Debug, Clone)]
pub struct SynthesizeRequest {
    pub text: String,
    pub voice: Option<String>,
    pub language: Option<String>,
    pub speed: f32,
}

impl Default for SynthesizeRequest {
    fn default() -> Self {
        Self {
            text: String::new(),
            voice: None,
            language: None,
            speed: 1.0,
        }
    }
}

/// A chunk of synthesized mono PCM audio (`f32` in `[-1.0, 1.0]`).
#[derive(Debug, Clone)]
pub struct AudioChunk {
    pub samples: Vec<f32>,
    pub sample_rate: u32,
}

pub type AudioChunkStream = Pin<Box<dyn Stream<Item = VoxResult<AudioChunk>> + Send>>;

/// Text-to-Speech engine boundary.
#[async_trait]
pub trait TtsEngine: Send + Sync {
    fn id(&self) -> &str;

    fn sample_rate(&self) -> u32;

    fn voices(&self) -> Vec<String>;

    /// Stream synthesized audio chunks (typically sentence-by-sentence for low TTFA).
    ///
    /// # Errors
    /// Returns an error if synthesis cannot be started (e.g., unknown voice or backend fault).
    async fn synthesize_stream(&self, req: SynthesizeRequest) -> VoxResult<AudioChunkStream>;
}

/// Per-connection stateful VAD + semantic turn detector.
pub trait TurnDetectorSession: Send {
    /// Feed 16 kHz mono `f32` audio (typically 32 ms / 512 samples) and get speech probability.
    ///
    /// # Errors
    /// Returns an error if VAD inference fails.
    fn process_vad(&mut self, samples_16k: &[f32]) -> VoxResult<f32>;

    /// Evaluate semantic end-of-turn probability over recent utterance audio (16 kHz mono `f32`).
    ///
    /// # Errors
    /// Returns an error if semantic EOT inference fails.
    fn evaluate_eot(&mut self, utterance_16k: &[f32]) -> VoxResult<Option<f32>>;

    /// Reset internal VAD/turn state after turn commit or clear.
    fn reset(&mut self);
}

/// Factory for per-connection turn detector sessions.
pub trait TurnDetector: Send + Sync {
    /// Create a fresh turn-detection session for one connection.
    ///
    /// # Errors
    /// Returns an error if session state cannot be initialized.
    fn create_session(&self) -> VoxResult<Box<dyn TurnDetectorSession>>;
}

impl SynthesizeRequest {
    /// Validate synthesis limits before starting REST or realtime inference.
    ///
    /// # Errors
    /// Rejects empty or oversized input and speeds outside the speech API range.
    pub fn validate(&self) -> VoxResult<()> {
        if self.text.trim().is_empty() || self.text.chars().count() > 4096 {
            return Err(VoxError::BadRequest(
                "input must contain 1–4096 characters of nonblank text".into(),
            ));
        }
        validate_speed(self.speed)
    }
}

/// Validate speech speed in both session updates and synthesis requests.
///
/// # Errors
/// Returns a bad request for nonfinite or out-of-range speeds.
pub fn validate_speed(speed: f32) -> VoxResult<()> {
    if !(0.25..=4.0).contains(&speed) {
        return Err(VoxError::BadRequest(
            "speed must be between 0.25 and 4.0".into(),
        ));
    }
    Ok(())
}
