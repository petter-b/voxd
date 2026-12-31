use std::collections::BTreeMap;
use std::sync::Arc;

use anyhow::{Context, Result};
use async_trait::async_trait;
use axum::body::Body;
use axum::http::{Request, StatusCode};
use axum::response::Response;
use bytes::Bytes;
use futures_util::stream;
use http_body_util::BodyExt;
use serde_json::{Value, json};
use tokio::sync::mpsc;
use tower::ServiceExt;

use crate::audio::encode_wav_pcm16;
use crate::auth::AuthConfig;
use crate::config::RealtimeConfig;
use crate::error::{VoxError, VoxResult};
use crate::registry::EngineRegistry;
use crate::server::{AppState, build_router};
use crate::traits::{
    AudioChunk, AudioChunkStream, SttEngine, SynthesizeRequest, TranscribeOptions, TranscriptWord,
    TranscriptionResult, TtsEngine,
};

struct TestSpeech;

#[async_trait]
impl TtsEngine for TestSpeech {
    fn id(&self) -> &'static str {
        "tts"
    }
    fn sample_rate(&self) -> u32 {
        24_000
    }
    fn voices(&self) -> Vec<String> {
        vec!["a".into()]
    }
    async fn synthesize_stream(&self, req: SynthesizeRequest) -> VoxResult<AudioChunkStream> {
        let rates = match req.text.as_str() {
            "change" => [16_000, 24_000],
            "invalid" => [0, 0],
            _ => [16_000, 16_000],
        };
        Ok(Box::pin(stream::iter(rates.map(|sample_rate| {
            Ok(AudioChunk {
                sample_rate,
                samples: vec![0.25; 8193],
            })
        }))))
    }
}

#[async_trait]
impl SttEngine for TestSpeech {
    fn id(&self) -> &'static str {
        "stt"
    }
    fn supported_languages(&self) -> Vec<String> {
        vec!["sv".into()]
    }
    async fn transcribe(
        &self,
        _: Vec<f32>,
        opts: TranscribeOptions,
    ) -> VoxResult<TranscriptionResult> {
        let mut words = Vec::new();
        if opts.verbose {
            words.push(TranscriptWord {
                word: "hej".into(),
                start: 0.0,
                end: 0.5,
            });
        }
        Ok(TranscriptionResult {
            text: "hej".into(),
            language: opts.language,
            duration_secs: 0.5,
            words,
        })
    }
    async fn transcribe_with_deltas(
        &self,
        samples: Vec<f32>,
        opts: TranscribeOptions,
        deltas: mpsc::Sender<String>,
    ) -> VoxResult<TranscriptionResult> {
        for delta in ["he", "j"] {
            deltas
                .send(delta.to_owned())
                .await
                .map_err(|_| VoxError::Internal("delta receiver dropped".into()))?;
        }
        self.transcribe(samples, opts).await
    }
}

async fn post(request: Request<Body>) -> Result<Response> {
    let registry = EngineRegistry::from_parts(
        BTreeMap::from([("stt".into(), Arc::new(TestSpeech) as Arc<dyn SttEngine>)]),
        BTreeMap::from([("tts".into(), Arc::new(TestSpeech) as Arc<dyn TtsEngine>)]),
        None,
    );
    let state = AppState {
        registry: Arc::new(registry),
        realtime: RealtimeConfig::default(),
    };
    Ok(build_router(state, AuthConfig::disabled(), 100_000)
        .oneshot(request)
        .await?)
}

async fn speech(payload: Value) -> Result<Response> {
    post(
        Request::post("/v1/audio/speech")
            .header("content-type", "application/json")
            .body(Body::from(payload.to_string()))?,
    )
    .await
}

async fn transcribe(fields: &[(&str, &str)]) -> Result<Response> {
    let mut body = Vec::new();
    for (name, value) in fields {
        body.extend_from_slice(
            format!(
                "--boundary\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n"
            )
            .as_bytes(),
        );
    }
    body.extend_from_slice(b"--boundary\r\nContent-Disposition: form-data; name=\"file\"; filename=\"test.wav\"\r\n\r\n");
    body.extend_from_slice(&encode_wav_pcm16(&vec![0.1; 8000], 16_000)?);
    body.extend_from_slice(b"\r\n--boundary--\r\n");
    post(
        Request::post("/v1/audio/transcriptions")
            .header("content-type", "multipart/form-data; boundary=boundary")
            .body(Body::from(body))?,
    )
    .await
}

async fn assert_invalid(response: Response) -> Result<()> {
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    let body = response.into_body().collect().await?.to_bytes();
    let error: Value = serde_json::from_slice(&body)?;
    assert_eq!(
        error.pointer("/error/type"),
        Some(&json!("invalid_request_error"))
    );
    Ok(())
}

#[tokio::test]
async fn validates_fields_before_model_lookup() -> Result<()> {
    for payload in [
        json!({"model":"unknown","input":"test"}),
        json!({"model":"unknown","input":"test","voice":" "}),
        json!({"model":"unknown","voice":"a","input":"test","response_format":"bogus"}),
    ] {
        assert_invalid(speech(payload).await?).await?;
    }
    assert_invalid(transcribe(&[]).await?).await?;
    assert_invalid(transcribe(&[("model", "unknown"), ("response_format", "bogus")]).await?)
        .await?;
    Ok(())
}

#[tokio::test]
async fn rejects_oversized_prompt_before_model_lookup() -> Result<()> {
    let prompt = "å".repeat(4097);
    assert_invalid(transcribe(&[("model", "unknown"), ("prompt", &prompt)]).await?).await
}

#[tokio::test]
async fn verbose_json_preserves_word_timestamps() -> Result<()> {
    let response = transcribe(&[
        ("model", "stt"),
        ("response_format", "verbose_json"),
        ("language", "sv"),
    ])
    .await?;
    let body = response.into_body().collect().await?.to_bytes();
    let result: Value = serde_json::from_slice(&body)?;
    assert_eq!(result.get("language"), Some(&json!("sv")));
    assert_eq!(result.pointer("/words/0/end"), Some(&json!(0.5)));
    assert_eq!(result.pointer("/words/0/word"), Some(&json!("hej")));
    Ok(())
}

#[tokio::test]
async fn streamed_transcript_drains_deltas_before_done() -> Result<()> {
    let response = transcribe(&[("model", "stt"), ("stream", "true")]).await?;
    assert_eq!(
        response
            .headers()
            .get("content-type")
            .context("missing SSE type")?,
        "text/event-stream"
    );
    let body = response.into_body().collect().await?.to_bytes();
    let events = std::str::from_utf8(&body)?
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .map(serde_json::from_str::<Value>)
        .collect::<Result<Vec<_>, _>>()?;
    assert_eq!(
        events,
        vec![
            json!({"type":"transcript.text.delta","delta":"he"}),
            json!({"type":"transcript.text.delta","delta":"j"}),
            json!({"type":"transcript.text.done","text":"hej"})
        ]
    );
    Ok(())
}

async fn collect_file(response: Response, mime: &str) -> Result<Bytes> {
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(
        response
            .headers()
            .get("content-type")
            .context("missing type")?,
        mime
    );
    let length = response
        .headers()
        .get("content-length")
        .context("missing length")?
        .to_str()?
        .parse::<usize>()?;
    let data = response.into_body().collect().await?.to_bytes();
    assert_eq!(data.len(), length);
    Ok(data)
}

#[tokio::test]
async fn wav_header_covers_every_sample_at_actual_rate() -> Result<()> {
    let response =
        speech(json!({"model":"tts","voice":"a","input":"test","response_format":"wav"})).await?;
    let body = collect_file(response, "audio/wav").await?;
    let reader = hound::WavReader::new(body.as_ref())?;
    assert_eq!(reader.duration(), 2 * 8193);
    assert_eq!(reader.spec().sample_rate, 16_000);
    assert_eq!(reader.spec().bits_per_sample, 16);
    assert_eq!(body.len(), 44 + 2 * 8193 * 2);
    Ok(())
}

#[tokio::test]
async fn invalid_or_changing_rates_fail_speech() -> Result<()> {
    for input in ["change", "invalid"] {
        let response =
            speech(json!({"model":"tts","voice":"a","input":input,"response_format":"wav"}))
                .await?;
        assert_eq!(response.status(), StatusCode::BAD_GATEWAY);
    }
    let response =
        speech(json!({"model":"tts","voice":"a","input":"change","response_format":"pcm"})).await?;
    assert_eq!(
        response
            .headers()
            .get("x-audio-sample-rate")
            .context("missing sample rate")?,
        "16000"
    );
    assert!(response.into_body().collect().await.is_err());
    Ok(())
}

#[tokio::test]
async fn default_mp3_and_explicit_audio_codecs() -> Result<()> {
    for (format, mime, magic) in [
        (None, "audio/mpeg", b"ID3".as_slice()),
        (Some("aac"), "audio/aac", b"\xff\xf1"),
        (Some("opus"), "audio/ogg", b"OggS"),
        (Some("flac"), "audio/flac", b"fLaC"),
    ] {
        let mut payload = json!({"model":"tts","voice":"a","input":"test"});
        if let Some(format) = format {
            payload
                .as_object_mut()
                .context("missing fields")?
                .insert("response_format".into(), json!(format));
        }
        let body = collect_file(speech(payload).await?, mime).await?;
        assert!(body.starts_with(magic), "invalid {mime} header");
    }
    Ok(())
}

#[tokio::test]
async fn body_limits_preserve_error_envelopes() -> Result<()> {
    let oversized = "a".repeat(101_000);
    for response in [
        speech(json!({"input":oversized})).await?,
        transcribe(&[("model", &oversized)]).await?,
    ] {
        assert_eq!(response.status(), StatusCode::PAYLOAD_TOO_LARGE);
        let body = response.into_body().collect().await?.to_bytes();
        let result: Value = serde_json::from_slice(&body)?;
        assert_eq!(
            result.pointer("/error/type"),
            Some(&json!("invalid_request_error"))
        );
    }
    Ok(())
}

#[tokio::test]
async fn text_response_contains_only_transcript() -> Result<()> {
    let response = transcribe(&[("model", "stt"), ("response_format", "text")]).await?;
    assert_eq!(response.status(), StatusCode::OK);
    let body = response.into_body().collect().await?.to_bytes();
    assert_eq!(body, "hej");
    Ok(())
}
