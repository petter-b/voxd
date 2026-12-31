use std::collections::BTreeMap;
use std::sync::Arc;

use async_trait::async_trait;
use axum::body::Body;
use axum::http::{Request, StatusCode};
use base64::Engine;
use base64::engine::general_purpose::STANDARD as B64;
use futures_util::{SinkExt, StreamExt};
use http_body_util::BodyExt;
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;
use tokio_tungstenite::tungstenite::Message as WsMsg;
use tower::ServiceExt;

use voxd::audio::{encode_wav_pcm16, f32_to_pcm16le_bytes};
use voxd::auth::AuthConfig;
use voxd::config::RealtimeConfig;
use voxd::engines::upstream::OpenAiHttpUpstream;
use voxd::error::VoxResult;
use voxd::registry::EngineRegistry;
use voxd::server::{AppState, build_router};
use voxd::traits::{
    AudioChunk, AudioChunkStream, SttEngine, SttStream, SttStreamEvent, SynthesizeRequest,
    TranscribeOptions, TranscriptWord, TranscriptionResult, TtsEngine, TurnDetector,
    TurnDetectorSession,
};

struct MockStt;

struct MockSttStream {
    chunks: usize,
}

impl SttStream for MockSttStream {
    fn push(&mut self, _samples_16k: &[f32]) -> VoxResult<Vec<SttStreamEvent>> {
        self.chunks += 1;
        Ok(vec![SttStreamEvent::Partial(format!(
            "chunk {}",
            self.chunks
        ))])
    }

    fn finish(&mut self) -> VoxResult<Vec<SttStreamEvent>> {
        Ok(vec![SttStreamEvent::Final {
            text: "hej världen".to_string(),
            words: vec![
                TranscriptWord {
                    word: "hej".to_string(),
                    start: 0.0,
                    end: 0.2,
                },
                TranscriptWord {
                    word: "världen".to_string(),
                    start: 0.2,
                    end: 0.5,
                },
            ],
        }])
    }
}

#[async_trait]
impl SttEngine for MockStt {
    fn id(&self) -> &'static str {
        "stt-default"
    }

    fn supported_languages(&self) -> Vec<String> {
        vec!["en".to_string(), "sv".to_string()]
    }

    async fn transcribe(
        &self,
        samples_16k: Vec<f32>,
        opts: TranscribeOptions,
    ) -> VoxResult<TranscriptionResult> {
        let lang = opts.language.unwrap_or_else(|| "en".to_string());
        let text = if lang == "sv" {
            "hej världen".to_string()
        } else {
            "hello world".to_string()
        };
        Ok(TranscriptionResult {
            text,
            language: Some(lang),
            duration_secs: f32::from(u16::try_from(samples_16k.len()).unwrap_or(u16::MAX))
                / 16_000.0,
            words: vec![TranscriptWord {
                word: "hello".to_string(),
                start: 0.0,
                end: 0.3,
            }],
        })
    }

    fn create_stream(&self, _opts: &TranscribeOptions) -> VoxResult<Option<Box<dyn SttStream>>> {
        Ok(Some(Box::new(MockSttStream { chunks: 0 })))
    }
}

struct MockTts {
    alias: &'static str,
    sample_rate: u32,
}

#[async_trait]
impl TtsEngine for MockTts {
    fn id(&self) -> &str {
        self.alias
    }

    fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    fn voices(&self) -> Vec<String> {
        vec!["af_heart".to_string(), "F1".to_string()]
    }

    async fn synthesize_stream(&self, _req: SynthesizeRequest) -> VoxResult<AudioChunkStream> {
        let sr = self.sample_rate;
        let (tx, rx) = mpsc::channel(4);
        tokio::spawn(async move {
            drop(
                tx.send(Ok(AudioChunk {
                    samples: vec![0.25; 480],
                    sample_rate: sr,
                }))
                .await,
            );
            drop(
                tx.send(Ok(AudioChunk {
                    samples: vec![-0.25; 480],
                    sample_rate: sr,
                }))
                .await,
            );
        });
        Ok(Box::pin(ReceiverStream::new(rx)))
    }
}

struct MockTurnDetector;

struct MockTurnSession;

impl TurnDetector for MockTurnDetector {
    fn create_session(&self) -> VoxResult<Box<dyn TurnDetectorSession>> {
        Ok(Box::new(MockTurnSession))
    }
}

impl TurnDetectorSession for MockTurnSession {
    fn process_vad(&mut self, samples_16k: &[f32]) -> VoxResult<f32> {
        let energy = samples_16k.iter().map(|s| s.abs()).fold(0.0_f32, f32::max);
        Ok(if energy > 0.1 { 0.95 } else { 0.05 })
    }

    fn evaluate_eot(&mut self, _utterance_16k: &[f32]) -> VoxResult<Option<f32>> {
        Ok(Some(0.92))
    }

    fn reset(&mut self) {}
}

fn test_state() -> AppState {
    let mut stt: BTreeMap<String, Arc<dyn SttEngine>> = BTreeMap::new();
    stt.insert("stt-default".to_string(), Arc::new(MockStt));

    let mut tts: BTreeMap<String, Arc<dyn TtsEngine>> = BTreeMap::new();
    tts.insert(
        "tts-default".to_string(),
        Arc::new(MockTts {
            alias: "tts-default",
            sample_rate: 24_000,
        }),
    );
    tts.insert(
        "tts-sv".to_string(),
        Arc::new(MockTts {
            alias: "tts-sv",
            sample_rate: 44_100,
        }),
    );

    let reg = EngineRegistry::from_parts(stt, tts, Some(Arc::new(MockTurnDetector)));

    AppState {
        registry: Arc::new(reg),
        realtime: RealtimeConfig {
            silence_ms: 100,
            ..RealtimeConfig::default()
        },
    }
}

#[tokio::test]
async fn health_auth_and_models_contract() {
    let app = build_router(
        test_state(),
        AuthConfig::with_bearer_token("test-secret"),
        10 * 1024 * 1024,
    );

    // Unauthenticated healthz & readyz succeed
    let resp = app
        .clone()
        .oneshot(Request::get("/healthz").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);

    let resp = app
        .clone()
        .oneshot(Request::get("/readyz").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);

    // /v1/models rejects missing token
    let resp = app
        .clone()
        .oneshot(Request::get("/v1/models").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);

    // /v1/models succeeds with valid token
    let resp = app
        .oneshot(
            Request::get("/v1/models")
                .header("authorization", "Bearer test-secret")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let body = resp.into_body().collect().await.unwrap().to_bytes();
    let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
    let ids: Vec<&str> = json["data"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| m["id"].as_str().unwrap())
        .collect();
    assert!(ids.contains(&"stt-default"));
    assert!(ids.contains(&"tts-default"));
    assert!(ids.contains(&"tts-sv"));
}

#[tokio::test]
async fn rest_transcriptions_and_streaming_speech() {
    let app = build_router(test_state(), AuthConfig::default(), 10 * 1024 * 1024);

    // 1. Streaming PCM TTS
    let speech_req = serde_json::json!({
        "model": "tts-default",
        "input": "Hello homelab!",
        "voice": "af_heart",
        "response_format": "pcm",
        "speed": 1.0
    });
    let resp = app
        .clone()
        .oneshot(
            Request::post("/v1/audio/speech")
                .header("content-type", "application/json")
                .body(Body::from(speech_req.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(resp.headers()["content-type"], "audio/pcm");
    assert_eq!(resp.headers()["x-audio-sample-rate"], "24000");
    let pcm_bytes = resp.into_body().collect().await.unwrap().to_bytes();
    // 2 chunks * 480 samples * 2 bytes
    assert_eq!(pcm_bytes.len(), 960 * 2);

    // 2. WAV TTS
    let wav_req = serde_json::json!({
        "model": "tts-sv",
        "input": "Hej!",
        "response_format": "wav"
    });
    let resp = app
        .clone()
        .oneshot(
            Request::post("/v1/audio/speech")
                .header("content-type", "application/json")
                .body(Body::from(wav_req.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let wav_bytes = resp.into_body().collect().await.unwrap().to_bytes();
    assert_eq!(&wav_bytes[0..4], b"RIFF");
    assert_eq!(&wav_bytes[8..12], b"WAVE");

    // 3. Multipart STT transcription
    let sample_wav = encode_wav_pcm16(&vec![0.1; 1600], 16_000).unwrap();
    let boundary = "voxd-test-boundary";
    let mut multipart_body = Vec::new();
    multipart_body.extend_from_slice(
        format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nstt-default\r\n"
        )
        .as_bytes(),
    );
    multipart_body.extend_from_slice(
        format!("--{boundary}\r\nContent-Disposition: form-data; name=\"language\"\r\n\r\nsv\r\n")
            .as_bytes(),
    );
    multipart_body.extend_from_slice(
        format!("--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\nContent-Type: audio/wav\r\n\r\n")
            .as_bytes(),
    );
    multipart_body.extend_from_slice(&sample_wav);
    multipart_body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());

    let resp = app
        .oneshot(
            Request::post("/v1/audio/transcriptions")
                .header(
                    "content-type",
                    format!("multipart/form-data; boundary={boundary}"),
                )
                .body(Body::from(multipart_body))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let body = resp.into_body().collect().await.unwrap().to_bytes();
    let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(json["text"], "hej världen");
}

#[tokio::test]
async fn realtime_ws_vad_eot_and_tts_stream() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let app = build_router(test_state(), AuthConfig::default(), 10 * 1024 * 1024);

    let server_task = tokio::spawn(async move {
        drop(axum::serve(listener, app).await);
    });

    let url = format!("ws://{addr}/v1/realtime");
    let (mut ws, _) = tokio_tungstenite::connect_async(&url).await.unwrap();

    // 1. Expect session.created
    let first = ws.next().await.unwrap().unwrap();
    let created: serde_json::Value = serde_json::from_str(first.to_text().unwrap()).unwrap();
    assert_eq!(created["type"], "session.created");

    // 2. Push loud speech chunk (triggers speech_started + delta) then silence (triggers speech_stopped + completed)
    let loud_pcm = f32_to_pcm16le_bytes(&vec![0.5; 2400]);
    ws.send(WsMsg::Text(
        serde_json::json!({
            "type": "input_audio_buffer.append",
            "audio": B64.encode(&loud_pcm),
        })
        .to_string()
        .into(),
    ))
    .await
    .unwrap();

    let quiet_pcm = f32_to_pcm16le_bytes(&vec![0.0; 4800]);
    ws.send(WsMsg::Text(
        serde_json::json!({
            "type": "input_audio_buffer.append",
            "audio": B64.encode(&quiet_pcm),
        })
        .to_string()
        .into(),
    ))
    .await
    .unwrap();

    let mut saw_started = false;
    let mut saw_stopped = false;
    let mut saw_completed = false;
    for _ in 0..6 {
        let msg = ws.next().await.unwrap().unwrap();
        let ev: serde_json::Value = serde_json::from_str(msg.to_text().unwrap()).unwrap();
        match ev["type"].as_str().unwrap() {
            "input_audio_buffer.speech_started" => saw_started = true,
            "input_audio_buffer.speech_stopped" => {
                saw_stopped = true;
                assert!(ev["eot_probability"].as_f64().unwrap() > 0.9);
            }
            "conversation.item.input_audio_transcription.completed" => {
                assert_eq!(ev["transcript"], "hej världen");
                saw_completed = true;
                break;
            }
            _ => {}
        }
    }
    assert!(saw_started && saw_stopped && saw_completed);

    // 3. Request streaming TTS over WS
    ws.send(WsMsg::Text(
        serde_json::json!({
            "type": "response.create",
            "response": { "text": "Hello realtime", "model": "tts-default" }
        })
        .to_string()
        .into(),
    ))
    .await
    .unwrap();

    let mut audio_deltas = 0;
    let mut saw_done = false;
    for _ in 0..8 {
        let msg = ws.next().await.unwrap().unwrap();
        let ev: serde_json::Value = serde_json::from_str(msg.to_text().unwrap()).unwrap();
        match ev["type"].as_str().unwrap() {
            "response.audio.delta" => audio_deltas += 1,
            "response.done" => {
                assert_eq!(ev["status"], "completed");
                saw_done = true;
                break;
            }
            _ => {}
        }
    }
    assert_eq!(audio_deltas, 2);
    assert!(saw_done);

    server_task.abort();
}

#[tokio::test]
async fn openai_http_upstream_proxy_works_end_to_end() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let app = build_router(test_state(), AuthConfig::default(), 10 * 1024 * 1024);

    let server_task = tokio::spawn(async move {
        drop(axum::serve(listener, app).await);
    });

    let upstream = OpenAiHttpUpstream::new(
        "stt-accurate".to_string(),
        &format!("http://{addr}"),
        "stt-default".to_string(),
        None,
        24_000,
    );
    let stt_res = upstream
        .transcribe(vec![0.1; 1600], TranscribeOptions::default())
        .await
        .unwrap();
    assert_eq!(stt_res.text, "hello world");

    let upstream_tts = OpenAiHttpUpstream::new(
        "tts-proxy".to_string(),
        &format!("http://{addr}"),
        "tts-default".to_string(),
        None,
        24_000,
    );
    let mut stream = upstream_tts
        .synthesize_stream(SynthesizeRequest {
            text: "Hello proxy".to_string(),
            ..SynthesizeRequest::default()
        })
        .await
        .unwrap();
    let mut total_samples = 0;
    while let Some(chunk) = stream.next().await {
        total_samples += chunk.unwrap().samples.len();
    }
    assert_eq!(total_samples, 960);

    server_task.abort();
}
