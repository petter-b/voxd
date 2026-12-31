use std::time::Duration;

use async_trait::async_trait;
use bytes::Bytes;
use futures_util::{Stream, StreamExt, TryStreamExt};
use reqwest::multipart::{Form, Part};
use reqwest::{RequestBuilder, Response};
use serde::{Deserialize, Serialize};
use tokio::io::{AsyncBufRead, AsyncBufReadExt, AsyncReadExt, Lines};
use tokio::sync::mpsc;
use tokio_util::io::StreamReader;

use crate::audio::{encode_wav_pcm16, pcm16le_bytes_to_f32, sample_count_to_secs};
use crate::error::{VoxError, VoxResult};
use crate::traits::{
    AudioChunk, AudioChunkStream, SttEngine, SynthesizeRequest, TranscribeOptions, TranscriptWord,
    TranscriptionResult, TtsEngine,
};

const UPSTREAM_TIMEOUT: Duration = Duration::from_secs(120);
const DEFAULT_VOICE: &str = "alloy";
const MAX_TRANSCRIPT_BYTES: u64 = 16 * 1024 * 1024;

/// Proxies speech requests to an external OpenAI-compatible HTTP server.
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
    /// Use the configured PCM sample rate when the server omits its rate header.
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

    fn post_audio(&self, endpoint: &str) -> RequestBuilder {
        let url = format!("{}/v1/audio/{endpoint}", self.base_url);
        let request = self.client.post(url).timeout(UPSTREAM_TIMEOUT);
        match &self.api_key {
            Some(key) => request.bearer_auth(key),
            None => request,
        }
    }

    async fn transcribe_upload(
        &self,
        samples_16k: Vec<f32>,
        opts: TranscribeOptions,
        deltas: Option<mpsc::Sender<String>>,
    ) -> VoxResult<TranscriptionResult> {
        let duration_secs = sample_count_to_secs(samples_16k.len(), 16_000);
        let wav = tokio::task::spawn_blocking(move || encode_wav_pcm16(&samples_16k, 16_000))
            .await
            .map_err(|_| VoxError::Internal("WAV encoder task failed".into()))??;
        let form = build_stt_form(wav, &self.upstream_model, opts, deltas.is_some())?;
        let request = self.post_audio("transcriptions").multipart(form);
        let response = send_audio_request(request).await?;
        // Batch-only servers may ignore stream=true. Consume their JSON without
        // submitting the same clip a second time.
        let streaming = is_event_stream(&response);
        let bytes = response.bytes_stream().map_err(std::io::Error::other);
        let reader = StreamReader::new(bytes).take(MAX_TRANSCRIPT_BYTES + 1);
        let parsed = match deltas {
            Some(tx) if streaming => read_transcript_events(reader, &tx).await?,
            _ => read_transcript_json(reader).await?,
        };
        Ok(TranscriptionResult {
            text: parsed.text,
            language: parsed.language,
            duration_secs,
            words: parsed.words.unwrap_or_default(),
        })
    }
}

async fn send_audio_request(request: RequestBuilder) -> VoxResult<Response> {
    let response = request
        .send()
        .await
        .map_err(|e| upstream_transport_error(&e))?;
    let status = response.status();
    if !status.is_success() {
        // Never echo a provider's error body or URL to the caller.
        return Err(VoxError::Upstream(format!(
            "audio request returned {status}"
        )));
    }
    Ok(response)
}

fn upstream_transport_error(error: &reqwest::Error) -> VoxError {
    let message = if error.is_timeout() {
        "audio request timed out"
    } else {
        "audio transport failed"
    };
    VoxError::Upstream(message.into())
}

#[derive(Deserialize)]
struct UpstreamTranscriptionJson {
    text: String,
    language: Option<String>,
    words: Option<Vec<TranscriptWord>>,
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
        self.transcribe_upload(samples_16k, opts, None).await
    }

    async fn transcribe_with_deltas(
        &self,
        samples_16k: Vec<f32>,
        opts: TranscribeOptions,
        deltas: mpsc::Sender<String>,
    ) -> VoxResult<TranscriptionResult> {
        // OpenAI's verbose_json word timestamps require a batch response.
        let stream = (!opts.verbose).then_some(deltas);
        self.transcribe_upload(samples_16k, opts, stream).await
    }
}

fn build_stt_form(
    wav: Vec<u8>,
    upstream_model: &str,
    opts: TranscribeOptions,
    stream: bool,
) -> VoxResult<Form> {
    let part = Part::bytes(wav)
        .file_name("audio.wav")
        .mime_str("audio/wav")
        .map_err(|e| VoxError::Internal(format!("multipart mime error: {e}")))?;
    let mut form = Form::new()
        .part("file", part)
        .text("model", upstream_model.to_string());
    if opts.verbose {
        form = form
            .text("response_format", "verbose_json")
            .text("timestamp_granularities[]", "word");
    } else {
        form = form.text("response_format", "json");
    }
    if stream {
        form = form.text("stream", "true");
    }
    if let Some(lang) = opts.language {
        form = form.text("language", lang);
    }
    if let Some(prompt) = opts.prompt {
        form = form.text("prompt", prompt);
    }
    Ok(form)
}

fn is_event_stream(response: &Response) -> bool {
    response
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.split(';').next())
        .is_some_and(|mime| mime.trim().eq_ignore_ascii_case("text/event-stream"))
}

async fn read_transcript_json(
    mut reader: impl AsyncBufRead + Unpin,
) -> VoxResult<UpstreamTranscriptionJson> {
    let mut bytes = Vec::new();
    let size = reader
        .read_to_end(&mut bytes)
        .await
        .map_err(|_| VoxError::Upstream("failed reading transcription JSON".into()))?;
    if size as u64 > MAX_TRANSCRIPT_BYTES {
        return Err(VoxError::Upstream(
            "transcription response too large".into(),
        ));
    }
    serde_json::from_slice(&bytes)
        .map_err(|_| VoxError::Upstream("invalid transcription JSON".into()))
}

#[derive(Deserialize)]
#[serde(tag = "type")]
enum TranscriptEvent {
    #[serde(rename = "transcript.text.delta")]
    Delta { delta: String },
    #[serde(rename = "transcript.text.done")]
    Done(UpstreamTranscriptionJson),
    #[serde(rename = "error")]
    Error,
    #[serde(other)]
    Other,
}

async fn read_transcript_events(
    reader: impl AsyncBufRead + Unpin,
    deltas: &mpsc::Sender<String>,
) -> VoxResult<UpstreamTranscriptionJson> {
    let mut lines = reader.lines();
    loop {
        match next_transcript_event(&mut lines).await? {
            TranscriptEvent::Delta { delta } => deltas
                .send(delta)
                .await
                .map_err(|_| VoxError::Unavailable("transcription receiver closed".into()))?,
            TranscriptEvent::Done(result) => return Ok(result),
            TranscriptEvent::Error => {
                return Err(VoxError::Upstream("transcription stream failed".into()));
            }
            TranscriptEvent::Other => {}
        }
    }
}

// SSE joins consecutive data lines until a blank line. The buffered reader
// handles fragmented UTF-8 characters and either LF or CRLF line endings.
async fn next_transcript_event(
    lines: &mut Lines<impl AsyncBufRead + Unpin>,
) -> VoxResult<TranscriptEvent> {
    let mut data = String::new();
    while let Some(line) = lines
        .next_line()
        .await
        .map_err(|_| VoxError::Upstream("failed reading transcription events".into()))?
    {
        if let Some(value) = line.strip_prefix("data:") {
            data.push_str(value);
            data.push('\n');
        }
        if line.is_empty() && !data.is_empty() {
            return serde_json::from_str(&data)
                .map_err(|_| VoxError::Upstream("invalid transcription event".into()));
        }
    }
    Err(VoxError::Upstream("incomplete transcription stream".into()))
}

#[derive(Serialize)]
struct UpstreamSpeechRequest<'a> {
    model: &'a str,
    input: &'a str,
    voice: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    language: Option<&'a str>,
    response_format: &'static str,
    speed: f32,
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
        vec![DEFAULT_VOICE.into()]
    }

    async fn synthesize_stream(&self, req: SynthesizeRequest) -> VoxResult<AudioChunkStream> {
        let payload = UpstreamSpeechRequest {
            model: &self.upstream_model,
            input: &req.text,
            voice: req.voice.as_deref().unwrap_or(DEFAULT_VOICE),
            language: req.language.as_deref(),
            response_format: "pcm",
            speed: req.speed,
        };
        let response = send_audio_request(self.post_audio("speech").json(&payload)).await?;
        validate_pcm_response(&response)?;
        let sample_rate = match response.headers().get("x-audio-sample-rate") {
            Some(rate) => rate
                .to_str()
                .ok()
                .and_then(|value| value.parse::<u32>().ok())
                .filter(|rate| crate::audio::SPEECH_SAMPLE_RATES.contains(rate))
                .ok_or_else(|| VoxError::Upstream("invalid PCM sample rate".into()))?,
            None => self.sample_rate,
        };
        Ok(pcm_audio_stream(response.bytes_stream(), sample_rate))
    }
}

fn validate_pcm_response(response: &Response) -> VoxResult<()> {
    let Some(header) = response.headers().get(reqwest::header::CONTENT_TYPE) else {
        return Ok(());
    };
    let mime = header
        .to_str()
        .ok()
        .and_then(|value| value.split(';').next())
        .unwrap_or_default()
        .trim();
    if ["application/octet-stream", "audio/pcm", "audio/x-pcm"]
        .iter()
        .any(|expected| mime.eq_ignore_ascii_case(expected))
    {
        return Ok(());
    }
    Err(VoxError::Upstream(
        "upstream did not return PCM audio".into(),
    ))
}

// Poll the HTTP body only when the caller wants more audio. Dropping this
// stream cancels an outstanding read without waiting on a background pump.
fn pcm_audio_stream<S>(bytes: S, sample_rate: u32) -> AudioChunkStream
where
    S: Stream<Item = Result<Bytes, reqwest::Error>> + Send + Unpin + 'static,
{
    Box::pin(async_stream::try_stream! {
        let mut bytes = bytes;
        let mut leftover = None;
        while let Some(chunk) = bytes.next().await {
            let chunk = chunk.map_err(|e| upstream_transport_error(&e))?;
            let samples = decode_pcm_chunk(&chunk, &mut leftover);
            if !samples.is_empty() {
                yield AudioChunk { samples, sample_rate };
            }
        }
        if leftover.is_some() {
            Err(VoxError::Upstream("truncated PCM16 sample".into()))?;
        }
    })
}

fn decode_pcm_chunk(chunk: &[u8], leftover: &mut Option<u8>) -> Vec<f32> {
    let mut joined = Vec::new();
    let bytes = if let Some(byte) = leftover.take() {
        joined.reserve(chunk.len() + 1);
        joined.push(byte);
        joined.extend_from_slice(chunk);
        joined.as_slice()
    } else {
        chunk
    };
    if !bytes.len().is_multiple_of(2) {
        *leftover = bytes.last().copied();
    }
    pcm16le_bytes_to_f32(bytes)
}

#[cfg(test)]
mod tests {
    use anyhow::{Context, Result};
    use axum::{Router, http::StatusCode, routing::post};
    use futures_util::{StreamExt, TryStreamExt, stream};
    use serde_json::json;
    use tokio::net::TcpListener;
    use tokio::time::timeout;

    use super::{
        Bytes, Duration, OpenAiHttpUpstream, SttEngine, SynthesizeRequest, TranscribeOptions,
        TranscriptWord, TtsEngine, VoxError, mpsc, pcm_audio_stream, read_transcript_events,
    };

    async fn serve_upstream(router: Router) -> Result<OpenAiHttpUpstream> {
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let url = format!("http://{}", listener.local_addr()?);
        tokio::spawn(async move { axum::serve(listener, router).await });
        Ok(OpenAiHttpUpstream::new(
            "alias".into(),
            &url,
            "model-name".into(),
            None,
            24_000,
        ))
    }

    #[tokio::test]
    async fn verbose_transcription_requests_and_preserves_word_times() -> Result<()> {
        let handler = post(|body: Bytes| async move {
            let form = String::from_utf8_lossy(&body);
            assert!(form.contains("name=\"response_format\"\r\n\r\nverbose_json"));
            assert!(form.contains("name=\"timestamp_granularities[]\"\r\n\r\nword"));
            assert!(form.contains("name=\"language\"\r\n\r\nsv"));
            assert!(form.contains("name=\"prompt\"\r\n\r\ngreeting"));
            axum::Json(json!({
                "text": "hej",
                "language": "sv",
                "words": [{"word": "hej", "start": 0.0, "end": 0.1}]
            }))
        });
        let router = Router::new().route("/v1/audio/transcriptions", handler);
        let engine = serve_upstream(router).await?;
        let result = engine
            .transcribe(
                vec![0.0; 1600],
                TranscribeOptions {
                    language: Some("sv".into()),
                    prompt: Some("greeting".into()),
                    verbose: true,
                },
            )
            .await?;
        assert_eq!(result.language.as_deref(), Some("sv"));
        assert_eq!(
            result.words,
            [TranscriptWord {
                word: "hej".into(),
                start: 0.0,
                end: 0.1
            }]
        );
        Ok(())
    }

    #[tokio::test]
    async fn speech_forwards_language_and_uses_advertised_voice() -> Result<()> {
        let handler = post(
            |axum::Json(payload): axum::Json<serde_json::Value>| async move {
                assert_eq!(
                    payload,
                    json!({
                        "model": "model-name",
                        "input": "hej",
                        "voice": "alloy",
                        "response_format": "pcm",
                        "speed": 1.0,
                        "language": "sv"
                    })
                );
                ([("x-audio-sample-rate", "16000")], [0_u8, 64])
            },
        );
        let router = Router::new().route("/v1/audio/speech", handler);
        let engine = serve_upstream(router).await?;
        assert_eq!(engine.voices(), ["alloy"]);
        let mut audio = engine
            .synthesize_stream(SynthesizeRequest {
                text: "hej".into(),
                language: Some("sv".into()),
                ..SynthesizeRequest::default()
            })
            .await?;
        let chunk = audio.try_next().await?.context("expected audio")?;
        assert_eq!(chunk.sample_rate, 16_000);
        assert_eq!(chunk.samples, [0.5]);
        Ok(())
    }

    #[tokio::test]
    async fn reject_compressed_speech_instead_of_playing_as_pcm() -> Result<()> {
        let handler = post(|| async { ([("content-type", "audio/mpeg")], [0_u8, 64]) });
        let engine = serve_upstream(Router::new().route("/v1/audio/speech", handler)).await?;
        assert!(matches!(
            engine.synthesize_stream(SynthesizeRequest::default()).await,
            Err(VoxError::Upstream(_))
        ));
        Ok(())
    }

    #[tokio::test]
    async fn speech_reassembles_split_samples_and_reports_truncated_tail() -> Result<()> {
        let chunks = stream::iter([
            Ok(Bytes::from_static(&[0])),
            Ok(Bytes::new()),
            Ok(Bytes::from_static(&[64, 0, 128, 0])),
        ]);
        let mut audio = pcm_audio_stream(chunks, 24_000);
        let chunk = audio.try_next().await?.context("expected audio")?;
        assert_eq!(chunk.samples, [0.5, -1.0]);
        assert!(matches!(
            audio.next().await,
            Some(Err(VoxError::Upstream(_)))
        ));
        assert!(audio.next().await.is_none());
        Ok(())
    }

    #[tokio::test]
    async fn cancelling_speech_drops_the_byte_stream() -> Result<()> {
        let (sender, receiver) = mpsc::channel(1);
        let mut audio = pcm_audio_stream(
            tokio_stream::wrappers::ReceiverStream::new(receiver),
            24_000,
        );
        sender.send(Ok(Bytes::from_static(&[0, 64]))).await?;
        assert!(audio.try_next().await?.is_some());
        drop(audio);
        assert!(sender.is_closed());
        Ok(())
    }

    #[tokio::test]
    async fn upstream_status_does_not_expose_provider_error_body() -> Result<()> {
        let router = Router::new().route(
            "/v1/audio/speech",
            post(|| async { (StatusCode::FORBIDDEN, "private upstream details") }),
        );
        let engine = serve_upstream(router).await?;
        let result = engine.synthesize_stream(SynthesizeRequest::default()).await;
        let error = result.err().context("expected upstream error")?.to_string();
        assert!(error.contains("403"));
        assert!(!error.contains("private"));
        Ok(())
    }

    #[tokio::test]
    async fn streamed_upload_accepts_batch_json_without_retry() -> Result<()> {
        let (calls, mut requests) = mpsc::channel(2);
        let router = Router::new().route(
            "/v1/audio/transcriptions",
            post(move |body: Bytes| async move {
                let streaming =
                    String::from_utf8_lossy(&body).contains("name=\"stream\"\r\n\r\ntrue");
                assert!(calls.try_send(streaming).is_ok());
                axum::Json(json!({"text":"batch"}))
            }),
        );
        let engine = serve_upstream(router).await?;
        let (tx, mut rx) = mpsc::channel(1);
        let result = engine
            .transcribe_with_deltas(vec![0.0], TranscribeOptions::default(), tx)
            .await?;
        assert_eq!(result.text, "batch");
        assert!(requests.try_recv()?);
        assert!(requests.try_recv().is_err());
        assert!(rx.recv().await.is_none());
        Ok(())
    }

    #[tokio::test]
    async fn transcription_delta_arrives_before_server_finishes() -> Result<()> {
        let release = std::sync::Arc::new(tokio::sync::Notify::new());
        let wait = release.clone();
        let handler = post(move || async move {
            let events = async_stream::stream! {
                yield Ok::<_, std::convert::Infallible>(": comment\r\ndata: {\"type\":\"transcript.text.delta\",\r\ndata: \"delta\":\"hå\"}\r\n\r\n");
                wait.notified().await;
                yield Ok("data: {\"type\":\"transcript.text.done\",\"text\":\"hålla\"}\n\n");
            };
            (
                [("content-type", "text/event-stream; charset=utf-8")],
                axum::body::Body::from_stream(events),
            )
        });
        let router = Router::new().route("/v1/audio/transcriptions", handler);
        let engine = serve_upstream(router).await?;
        let (tx, mut rx) = mpsc::channel(1);
        let task = tokio::spawn(async move {
            engine
                .transcribe_with_deltas(vec![0.0], TranscribeOptions::default(), tx)
                .await
        });
        assert_eq!(
            timeout(Duration::from_secs(5), rx.recv()).await?.as_deref(),
            Some("hå")
        );
        release.notify_one();
        assert_eq!(timeout(Duration::from_secs(5), task).await???.text, "hålla");
        Ok(())
    }

    #[tokio::test]
    async fn transcription_requires_done_even_after_partial_output() {
        let (tx, mut rx) = mpsc::channel(1);
        let truncated = b"data: {\"type\":\"transcript.text.delta\",\"delta\":\"partial\"}\n\n";
        assert!(
            read_transcript_events(truncated.as_slice(), &tx)
                .await
                .is_err()
        );
        assert_eq!(rx.try_recv().as_deref().ok(), Some("partial"));
    }
}
