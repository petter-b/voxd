use std::sync::Arc;

use base64::Engine;
use base64::engine::general_purpose::STANDARD as B64;
use futures_util::StreamExt;
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::sync::oneshot;
use tokio::task::JoinHandle;

use crate::audio::{SPEECH_SAMPLE_RATES, f32_to_pcm16le_bytes, resample_linear};
use crate::error::{VoxError, VoxResult};
use crate::traits::{AudioChunk, SynthesizeRequest, TtsEngine};

use super::session_config::{ResponseParams, WIRE_RATE};
use super::{Outbound, RealtimeSession, bad_request, new_id};

#[derive(Deserialize)]
pub(super) struct MessageItem {
    id: Option<String>,
    r#type: String,
    role: String,
    content: Vec<TextPart>,
}

#[derive(Deserialize)]
struct TextPart {
    r#type: String,
    text: String,
}

impl MessageItem {
    fn into_item(self) -> VoxResult<(String, Value)> {
        let text = self.text()?;
        let id = self.id.unwrap_or_else(|| new_id("item"));
        let kind = if self.role == "user" {
            "input_text"
        } else {
            "text"
        };
        let item = json!({"id":id,"object":"realtime.item","type":"message","status":"completed",
            "role":self.role,"content":[{"type":kind,"text":text}]});
        Ok((text, item))
    }

    fn text(&self) -> VoxResult<String> {
        if self.r#type != "message" || !matches!(self.role.as_str(), "user" | "assistant") {
            return Err(bad_request(
                "conversation.item.create requires a user or assistant message",
            ));
        }
        let mut parts = Vec::new();
        for part in &self.content {
            if !matches!(part.r#type.as_str(), "input_text" | "text" | "output_text") {
                return Err(bad_request(
                    "conversation.item.create supports only text content",
                ));
            }
            parts.push(part.text.as_str());
        }
        let text = parts.join("\n");
        if text.trim().is_empty() {
            return Err(bad_request(
                "conversation.item.create requires non-empty text",
            ));
        }
        Ok(text)
    }
}

pub(super) struct ActiveResponse {
    id: String,
    cancel: oneshot::Sender<()>,
    task: JoinHandle<()>,
}

impl RealtimeSession {
    pub(super) async fn create_item(&mut self, item: MessageItem) -> VoxResult<()> {
        let (text, item) = item.into_item()?;
        self.latest_text = Some(text);
        if self.config.nested_audio {
            self.out
                .send(json!({"type":"conversation.item.added","item":item}))
                .await?;
            self.out
                .send(json!({"type":"conversation.item.done","item":item}))
                .await
        } else {
            self.out
                .send(json!({"type":"conversation.item.created","item":item}))
                .await
        }
    }

    pub(super) async fn create_response(&mut self, params: ResponseParams) -> VoxResult<()> {
        let model = params.model.as_ref().unwrap_or(&self.config.tts_model);
        let engine = self.state.registry.get_tts(model)?;
        let request = self
            .config
            .synthesis_request(params, self.latest_text.as_deref())?;
        self.cancel_response(None).await?;
        let response = SpeechResponse {
            id: new_id("resp"),
            item_id: new_id("item"),
            transcript: request.text.clone(),
            out: self.out.clone(),
            nested: self.config.nested_audio,
        };
        response
            .lifecycle("response.created", "in_progress")
            .await?;
        let (cancel, rx) = oneshot::channel();
        self.active_response = Some(ActiveResponse {
            id: response.id.clone(),
            cancel,
            task: tokio::spawn(response.run(engine, request, rx)),
        });
        Ok(())
    }

    pub(super) async fn cancel_response(&mut self, id: Option<&str>) -> VoxResult<()> {
        let Some(active) = self.active_response.as_ref() else {
            return Ok(());
        };
        if id.is_some_and(|id| id != active.id) {
            return Err(bad_request(
                "response.cancel response_id does not match active response",
            ));
        }
        if let Some(active) = self.active_response.take() {
            if active.cancel.send(()).is_err() {
                tracing::debug!("realtime response already terminated");
            }
            active.task.await.map_err(|e| super::worker_error(&e))?;
        }
        Ok(())
    }
}

struct SpeechResponse {
    id: String,
    item_id: String,
    transcript: String,
    out: Outbound,
    nested: bool,
}

impl SpeechResponse {
    // Only this task can publish terminal events. Cancellation drops the synthesis
    // stream before publishing response.done and before a successor may start.
    async fn run(
        self,
        engine: Arc<dyn TtsEngine>,
        request: SynthesizeRequest,
        mut cancel: oneshot::Receiver<()>,
    ) {
        let result = tokio::select! {
            biased;
            _ = &mut cancel => None,
            result = self.stream(engine,request) => Some(result),
        };
        let status = match result {
            None => "cancelled",
            Some(Ok(())) => "completed",
            Some(Err(e)) => {
                self.out.error(&e).await;
                "failed"
            }
        };
        drop(self.lifecycle("response.done", status).await);
    }

    async fn lifecycle(&self, kind: &str, status: &str) -> VoxResult<()> {
        let output = if status == "completed" {
            let audio_type = if self.nested { "output_audio" } else { "audio" };
            json!([{"id":self.item_id,"object":"realtime.item","type":"message","role":"assistant",
                    "status":status,"content":[{"type":audio_type,"transcript":self.transcript}]}])
        } else {
            json!([])
        };
        self.out.send(json!({"type":kind,"response_id":self.id,"status":status,
            "response":{"id":self.id,"object":"realtime.response","status":status,"output":output}})).await
    }

    async fn audio_event(&self, kind: &str, fields: Value) -> VoxResult<()> {
        let mut event = json!({"type":kind,"response_id":self.id,"item_id":self.item_id,
                            "output_index":0,"content_index":0});
        if let (Value::Object(target), Value::Object(extra)) = (&mut event, fields) {
            target.extend(extra);
        }
        self.out.send(event).await
    }

    async fn send_chunk(&self, kind: &str, chunk: AudioChunk) -> VoxResult<()> {
        let input_rate = chunk.sample_rate;
        if !SPEECH_SAMPLE_RATES.contains(&input_rate) {
            return Err(VoxError::Internal(format!(
                "TTS returned invalid sample rate: {input_rate}"
            )));
        }
        let sample_rate = if self.nested { WIRE_RATE } else { input_rate };
        // Limit both the resampling scratch space and the size of each queued event.
        // 40 ms is an integral number of samples at common rates, including 44.1 kHz.
        for samples in chunk.samples.chunks(input_rate as usize / 25) {
            let pcm = if sample_rate == input_rate {
                f32_to_pcm16le_bytes(samples)
            } else {
                f32_to_pcm16le_bytes(&resample_linear(samples, input_rate, sample_rate))
            };
            self.audio_event(
                kind,
                json!({"delta":B64.encode(pcm),"sample_rate":sample_rate}),
            )
            .await?;
        }
        Ok(())
    }

    async fn stream(
        &self,
        engine: Arc<dyn TtsEngine>,
        request: SynthesizeRequest,
    ) -> VoxResult<()> {
        let mut stream = engine.synthesize_stream(request).await?;
        let (delta, done, transcript_delta, transcript_done) = if self.nested {
            (
                "response.output_audio.delta",
                "response.output_audio.done",
                "response.output_audio_transcript.delta",
                "response.output_audio_transcript.done",
            )
        } else {
            (
                "response.audio.delta",
                "response.audio.done",
                "response.audio_transcript.delta",
                "response.audio_transcript.done",
            )
        };
        self.audio_event(transcript_delta, json!({"delta":self.transcript}))
            .await?;
        while let Some(chunk) = stream.next().await {
            self.send_chunk(delta, chunk?).await?;
        }
        self.audio_event(transcript_done, json!({"transcript":self.transcript}))
            .await?;
        self.audio_event(done, json!({})).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn output_audio_is_bounded_and_resampled_for_nested_audio() -> anyhow::Result<()> {
        let (tx, mut rx) = tokio::sync::mpsc::channel(4);
        let response = SpeechResponse {
            id: new_id("resp"),
            item_id: new_id("item"),
            transcript: "sample".into(),
            out: Outbound(tx),
            nested: true,
        };
        let kind = "response.output_audio.delta";
        let invalid = AudioChunk {
            samples: vec![0.0],
            sample_rate: 1,
        };
        assert!(response.send_chunk(kind, invalid).await.is_err());
        let chunk = AudioChunk {
            samples: vec![0.0; 4410],
            sample_rate: 44100,
        };
        response.send_chunk(kind, chunk).await?;
        for samples in [960, 960, 480] {
            let event = rx.try_recv()?;
            assert_eq!(
                event.get("sample_rate").and_then(Value::as_u64),
                Some(24_000)
            );
            let data = event
                .get("delta")
                .and_then(Value::as_str)
                .unwrap_or_default();
            assert_eq!(B64.decode(data)?.len(), 2 * samples);
        }
        assert!(rx.try_recv().is_err());
        Ok(())
    }
}
