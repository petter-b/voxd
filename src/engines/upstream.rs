use async_trait::async_trait;
use bytes::Bytes;
use futures_util::{Stream, StreamExt};
use reqwest::multipart::{Form, Part};
use serde::Deserialize;
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;

use crate::audio::{encode_wav_pcm16, pcm16le_bytes_to_f32};
use crate::error::{VoxError, VoxResult};
use crate::traits::{
    AudioChunk, AudioChunkStream, SttEngine, SynthesizeRequest, TranscribeOptions,
    TranscriptionResult, TtsEngine,
};

/// Proxies STT and/or TTS calls to an external OpenAI-compatible HTTP server so
/// future SOTA containers can sit behind stable semantic aliases without changing consumers.
#[derive(Clone)]
pub struct OpenAiHttpUpstream {
    alias: String,
    base_url: String,
    upstream_model: String,
    api_key: Option<String>,
    sample_rate: u32,
    client: reqwest::Client,
}

impl OpenAiHttpUpstream {
    #[must_use]
    pub fn new(
        alias: String,
        base_url: &str,
        upstream_model: String,
        api_key: Option<String>,
        sample_rate: u32,
    ) -> Self {
        Self {
            alias,
            base_url: base_url.trim_end_matches('/').to_string(),
            upstream_model,
            api_key,
            sample_rate,
            client: reqwest::Client::new(),
        }
    }
}

#[derive(Deserialize)]
struct UpstreamTranscriptionJson {
    text: String,
    #[serde(default)]
    language: Option<String>,
}

#[async_trait]
impl SttEngine for OpenAiHttpUpstream {
    fn id(&self) -> &str {
        &self.alias
    }

    fn supported_languages(&self) -> Vec<String> {
        vec!["*".to_string()]
    }

    async fn transcribe(
        &self,
        samples_16k: Vec<f32>,
        opts: TranscribeOptions,
    ) -> VoxResult<TranscriptionResult> {
        let duration_secs = sample_count_to_secs(samples_16k.len(), 16_000);
        let form = build_stt_form(&samples_16k, &self.upstream_model, opts)?;

        let url = format!("{}/v1/audio/transcriptions", self.base_url);
        let mut req = self.client.post(&url).multipart(form);
        if let Some(key) = &self.api_key {
            req = req.bearer_auth(key);
        }

        let resp = req
            .send()
            .await
            .map_err(|e| VoxError::Upstream(format!("upstream STT request failed: {e}")))?;
        if !resp.status().is_success() {
            let status = resp.status();
            let body = resp.text().await.unwrap_or_default();
            return Err(VoxError::Upstream(format!(
                "upstream STT returned {status}: {body}"
            )));
        }
        let parsed: UpstreamTranscriptionJson = resp
            .json()
            .await
            .map_err(|e| VoxError::Upstream(format!("invalid upstream STT JSON: {e}")))?;

        Ok(TranscriptionResult {
            text: parsed.text,
            language: parsed.language,
            duration_secs,
            words: Vec::new(),
        })
    }
}

fn build_stt_form(
    samples_16k: &[f32],
    upstream_model: &str,
    opts: TranscribeOptions,
) -> VoxResult<Form> {
    let wav = encode_wav_pcm16(samples_16k, 16_000)?;
    let part = Part::bytes(wav)
        .file_name("audio.wav")
        .mime_str("audio/wav")
        .map_err(|e| VoxError::Internal(format!("multipart mime error: {e}")))?;

    let mut form = Form::new()
        .part("file", part)
        .text("model", upstream_model.to_string())
        .text("response_format", "json");
    if let Some(lang) = opts.language {
        form = form.text("language", lang);
    }
    if let Some(prompt) = opts.prompt {
        form = form.text("prompt", prompt);
    }
    Ok(form)
}

#[async_trait]
impl TtsEngine for OpenAiHttpUpstream {
    fn id(&self) -> &str {
        &self.alias
    }

    fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    fn voices(&self) -> Vec<String> {
        vec!["default".to_string()]
    }

    async fn synthesize_stream(&self, req: SynthesizeRequest) -> VoxResult<AudioChunkStream> {
        let url = format!("{}/v1/audio/speech", self.base_url);
        let payload = serde_json::json!({
            "model": self.upstream_model,
            "input": req.text,
            "voice": req.voice.unwrap_or_else(|| "alloy".to_string()),
            "response_format": "pcm",
            "speed": req.speed,
        });

        let mut builder = self.client.post(&url).json(&payload);
        if let Some(key) = &self.api_key {
            builder = builder.bearer_auth(key);
        }

        let resp = builder
            .send()
            .await
            .map_err(|e| VoxError::Upstream(format!("upstream TTS request failed: {e}")))?;
        if !resp.status().is_success() {
            let status = resp.status();
            let body = resp.text().await.unwrap_or_default();
            return Err(VoxError::Upstream(format!(
                "upstream TTS returned {status}: {body}"
            )));
        }

        let sample_rate = resp
            .headers()
            .get("x-audio-sample-rate")
            .and_then(|v| v.to_str().ok())
            .and_then(|s| s.parse::<u32>().ok())
            .unwrap_or(self.sample_rate);

        let (tx, rx) = mpsc::channel::<VoxResult<AudioChunk>>(8);
        let byte_stream = resp.bytes_stream();
        tokio::spawn(pump_pcm_stream(byte_stream, sample_rate, tx));

        Ok(Box::pin(ReceiverStream::new(rx)))
    }
}

async fn pump_pcm_stream<S>(
    mut byte_stream: S,
    sample_rate: u32,
    tx: mpsc::Sender<VoxResult<AudioChunk>>,
) where
    S: Stream<Item = Result<Bytes, reqwest::Error>> + Unpin,
{
    let mut leftover: Option<u8> = None;
    while let Some(item) = byte_stream.next().await {
        match item {
            Ok(chunk) => {
                if !forward_pcm_bytes(&chunk, &mut leftover, sample_rate, &tx).await {
                    return;
                }
            }
            Err(e) => {
                drop(
                    tx.send(Err(VoxError::Upstream(format!(
                        "upstream TTS stream error: {e}"
                    ))))
                    .await,
                );
                return;
            }
        }
    }
}

async fn forward_pcm_bytes(
    chunk: &[u8],
    leftover: &mut Option<u8>,
    sample_rate: u32,
    tx: &mpsc::Sender<VoxResult<AudioChunk>>,
) -> bool {
    let mut buf = Vec::with_capacity(chunk.len() + 1);
    if let Some(b) = leftover.take() {
        buf.push(b);
    }
    buf.extend_from_slice(chunk);
    if buf.len() % 2 == 1 {
        *leftover = buf.pop();
    }
    if buf.is_empty() {
        return true;
    }
    let samples = pcm16le_bytes_to_f32(&buf);
    tx.send(Ok(AudioChunk {
        samples,
        sample_rate,
    }))
    .await
    .is_ok()
}

#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
fn sample_count_to_secs(samples: usize, sample_rate: u32) -> f32 {
    (samples as f64 / f64::from(sample_rate.max(1))) as f32
}
