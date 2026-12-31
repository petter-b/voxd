use anyhow::{Context, Result};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::sync::Arc;
use tokio_tungstenite::{MaybeTlsStream, WebSocketStream, tungstenite::client::IntoClientRequest};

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

    async fn synthesize_stream(&self, req: SynthesizeRequest) -> VoxResult<AudioChunkStream> {
        if req.text == "hold open" {
            let first = AudioChunk {
                samples: vec![0.1; 240],
                sample_rate: self.sample_rate,
            };
            return Ok(Box::pin(
                futures_util::stream::iter([Ok(first)]).chain(futures_util::stream::pending()),
            ));
        }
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
async fn health_auth_and_models_contract() -> Result<()> {
    let app = build_router(
        test_state(),
        AuthConfig::with_bearer_token("test-secret"),
        10 * 1024 * 1024,
    );

    // Unauthenticated healthz & readyz succeed
    let resp = app
        .clone()
        .oneshot(Request::get("/healthz").body(Body::empty())?)
        .await?;
    assert_eq!(resp.status(), StatusCode::OK);

    let resp = app
        .clone()
        .oneshot(Request::get("/readyz").body(Body::empty())?)
        .await?;
    assert_eq!(resp.status(), StatusCode::OK);

    check_models_auth(app).await
}
async fn check_models_auth(app: axum::Router) -> Result<()> {
    // /v1/models rejects missing token
    let resp = app
        .clone()
        .oneshot(Request::get("/v1/models").body(Body::empty())?)
        .await?;
    assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);

    // /v1/models succeeds with valid token
    let resp = app
        .oneshot(
            Request::get("/v1/models")
                .header("authorization", "Bearer test-secret")
                .body(Body::empty())?,
        )
        .await?;
    assert_eq!(resp.status(), StatusCode::OK);
    let body = resp.into_body().collect().await?.to_bytes();
    let json: serde_json::Value = serde_json::from_slice(&body)?;
    let ids: Vec<&str> = json
        .get("data")
        .and_then(Value::as_array)
        .context("model data")?
        .iter()
        .filter_map(|m| m.get("id").and_then(Value::as_str))
        .collect();
    assert!(ids.contains(&"stt-default"));
    assert!(ids.contains(&"tts-default"));
    assert!(ids.contains(&"tts-sv"));
    Ok(())
}

#[tokio::test]
async fn rest_streaming_speech() -> Result<()> {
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
                .body(Body::from(speech_req.to_string()))?,
        )
        .await?;
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(
        resp.headers().get("content-type").context("content type")?,
        "audio/pcm"
    );
    assert_eq!(
        resp.headers().get("x-audio-sample-rate").context("rate")?,
        "24000"
    );
    let pcm_bytes = resp.into_body().collect().await?.to_bytes();
    // 2 chunks * 480 samples * 2 bytes
    assert_eq!(pcm_bytes.len(), 960 * 2);

    // 2. WAV TTS
    let wav_req = serde_json::json!({
        "model": "tts-sv",
        "input": "Hej!",
        "voice": "F1",
        "response_format": "wav"
    });
    let resp = app
        .clone()
        .oneshot(
            Request::post("/v1/audio/speech")
                .header("content-type", "application/json")
                .body(Body::from(wav_req.to_string()))?,
        )
        .await?;
    assert_eq!(resp.status(), StatusCode::OK);
    let wav_bytes = resp.into_body().collect().await?.to_bytes();
    assert_eq!(wav_bytes.get(0..4).context("RIFF")?, b"RIFF");
    assert_eq!(wav_bytes.get(8..12).context("WAVE")?, b"WAVE");

    assert_eq!(
        hound::WavReader::new(std::io::Cursor::new(wav_bytes))?
            .spec()
            .sample_rate,
        44100
    );
    Ok(())
}

#[tokio::test]
async fn multipart_transcription() -> Result<()> {
    let app = build_router(test_state(), AuthConfig::default(), 10 * 1024 * 1024);
    let sample_wav = encode_wav_pcm16(&vec![0.1; 1600], 16_000)?;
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
                .body(Body::from(multipart_body))?,
        )
        .await?;
    assert_eq!(resp.status(), StatusCode::OK);
    let body = resp.into_body().collect().await?.to_bytes();
    let json: serde_json::Value = serde_json::from_slice(&body)?;
    assert_eq!(field(&json, "/text"), "hej världen");
    Ok(())
}

#[tokio::test]
async fn realtime_ws_vad_eot_and_tts_stream() -> Result<()> {
    let (addr, server_task) = start_server(AuthConfig::disabled()).await?;

    let mut ws = open_session(addr).await?;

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
    .await?;

    let quiet_pcm = f32_to_pcm16le_bytes(&vec![0.0; 4800]);
    ws.send(WsMsg::Text(
        serde_json::json!({
            "type": "input_audio_buffer.append",
            "audio": B64.encode(&quiet_pcm),
        })
        .to_string()
        .into(),
    ))
    .await?;

    expect_event(&mut ws, "input_audio_buffer.speech_started").await?;
    let stopped = expect_event(&mut ws, "input_audio_buffer.speech_stopped").await?;
    assert!(
        stopped
            .get("eot_probability")
            .and_then(Value::as_f64)
            .is_some_and(|p| p > 0.9)
    );
    let completed = expect_event(
        &mut ws,
        "conversation.item.input_audio_transcription.completed",
    )
    .await?;
    assert_eq!(field(&completed, "/transcript"), "hej världen");

    check_tts_stream(&mut ws).await?;
    server_task.abort();
    Ok(())
}
async fn check_tts_stream(ws: &mut Socket) -> Result<()> {
    ws.send(WsMsg::Text(
        serde_json::json!({
            "type": "response.create",
            "response": { "text": "Hello realtime", "model": "tts-default" }
        })
        .to_string()
        .into(),
    ))
    .await?;

    let mut audio_deltas = 0;
    let mut saw_done = false;
    for _ in 0..32 {
        let ev = next_event(ws).await?;
        match field(&ev, "/type") {
            "response.audio.delta" => audio_deltas += 1,
            "response.done" => {
                assert_eq!(field(&ev, "/status"), "completed");
                saw_done = true;
                break;
            }
            _ => {}
        }
    }
    assert_eq!(audio_deltas, 2);
    assert!(saw_done);
    Ok(())
}

#[tokio::test]
async fn openai_http_upstream_proxy_works_end_to_end() -> Result<()> {
    let (addr, server_task) = start_server(AuthConfig::disabled()).await?;

    let upstream = OpenAiHttpUpstream::new(
        "stt-accurate".to_string(),
        &format!("http://{addr}"),
        "stt-default".to_string(),
        None,
        24_000,
    );
    let stt_res = upstream
        .transcribe(vec![0.1; 1600], TranscribeOptions::default())
        .await?;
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
            voice: Some("af_heart".into()),
            ..SynthesizeRequest::default()
        })
        .await?;
    let mut total_samples = 0;
    while let Some(chunk) = stream.next().await {
        total_samples += chunk?.samples.len();
    }
    assert_eq!(total_samples, 960);

    server_task.abort();
    Ok(())
}

fn field<'a>(event: &'a Value, path: &str) -> &'a str {
    event
        .pointer(path)
        .and_then(Value::as_str)
        .unwrap_or_default()
}

type Socket = WebSocketStream<MaybeTlsStream<tokio::net::TcpStream>>;

async fn next_event(ws: &mut Socket) -> Result<Value> {
    let msg = tokio::time::timeout(std::time::Duration::from_secs(5), ws.next())
        .await?
        .context("session ended")??;
    Ok(serde_json::from_str(msg.to_text()?)?)
}

async fn send_event(ws: &mut Socket, event: Value) -> Result<()> {
    ws.send(WsMsg::Text(event.to_string().into())).await?;
    Ok(())
}

async fn expect_event(ws: &mut Socket, expected: &str) -> Result<Value> {
    for _ in 0..32 {
        let event = next_event(ws).await?;
        if field(&event, "/type") == expected {
            return Ok(event);
        }
        anyhow::ensure!(
            field(&event, "/type") != "error" && field(&event, "/type") != "response.done",
            "unexpected terminal event: {event}"
        );
    }
    anyhow::bail!("missing event: {expected}")
}

async fn start_server(
    auth: AuthConfig,
) -> Result<(std::net::SocketAddr, tokio::task::JoinHandle<()>)> {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    let app = build_router(test_state(), auth, 10 * 1024 * 1024);
    let task = tokio::spawn(async move {
        drop(axum::serve(listener, app).await);
    });
    Ok((addr, task))
}

#[tokio::test]
async fn protected_audio_routes_and_ws_upgrade_require_bearer() -> Result<()> {
    let (addr, task) = start_server(AuthConfig::with_bearer_token("secret")).await?;
    for route in ["speech", "transcriptions"] {
        let response = reqwest::Client::new()
            .post(format!("http://{addr}/v1/audio/{route}"))
            .send()
            .await?;
        assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
    }
    let url = format!("ws://{addr}/v1/realtime");
    let result = tokio_tungstenite::connect_async(&url).await;
    assert!(
        matches!(result,Err(tokio_tungstenite::tungstenite::Error::Http(r)) if r.status()==StatusCode::UNAUTHORIZED)
    );
    let mut request = url.into_client_request()?;
    request
        .headers_mut()
        .insert("authorization", "Bearer secret".parse()?);
    let (mut ws, _) = tokio_tungstenite::connect_async(request).await?;
    assert_eq!(
        field(&next_event(&mut ws).await?, "/type"),
        "session.created"
    );
    task.abort();
    Ok(())
}

#[tokio::test]
async fn ws_rejects_bad_updates_and_synthesizes_conversation_item() -> Result<()> {
    let (addr, task) = start_server(AuthConfig::disabled()).await?;
    let (mut ws, _) = tokio_tungstenite::connect_async(format!("ws://{addr}/v1/realtime")).await?;
    reject_bad_updates(&mut ws).await?;
    send_event(&mut ws,json!({"type":"session.update","session":{"audio":{"input":{"format":{"type":"audio/pcm","rate":24000},"transcription":{"model":"stt-default","language":"sv"}},"output":{"voice":"F1"}}}})).await?;
    expect_event(&mut ws, "session.updated").await?;
    send_event(&mut ws,json!({"type":"conversation.item.create","item":{"type":"message","role":"user","content":[{"type":"input_text","text":"Hej"}]}})).await?;
    send_event(&mut ws, json!({"type":"response.create"})).await?;
    expect_event(&mut ws, "response.output_audio.delta").await?;
    let done = expect_event(&mut ws, "response.done").await?;
    assert_eq!(field(&done, "/response/status"), "completed");
    task.abort();
    Ok(())
}

#[tokio::test]
async fn cancel_and_small_frame_barge_in_each_stop_tts_once() -> Result<()> {
    let (addr, task) = start_server(AuthConfig::disabled()).await?;
    let (mut ws, _) = tokio_tungstenite::connect_async(format!("ws://{addr}/v1/realtime")).await?;
    for explicit in [true, false] {
        send_event(
            &mut ws,
            json!({"type":"response.create","response":{"text":"hold open"}}),
        )
        .await?;
        let delta = expect_event(&mut ws, "response.audio.delta").await?;
        interrupt_tts(&mut ws, explicit).await?;
        let done = expect_event(&mut ws, "response.done").await?;
        assert_eq!(field(&done, "/status"), "cancelled");
        assert!(!field(&delta, "/response_id").is_empty());
        assert_eq!(field(&done, "/response_id"), field(&delta, "/response_id"));
        send_event(&mut ws, json!({"type":"input_audio_buffer.clear"})).await?;
        expect_event(&mut ws, "input_audio_buffer.cleared").await?;
    }
    task.abort();
    Ok(())
}

async fn reject_bad_updates(ws: &mut Socket) -> Result<()> {
    for invalid in [
        json!({"type":"session.update","session":{"vad_threshold":2.0}}),
        json!({"type":"response.create","response":{"text":"hi","speed":0}}),
    ] {
        send_event(ws, invalid).await?;
        let error = expect_event(ws, "error").await?;
        assert!(!field(&error, "/error/message").is_empty());
    }
    Ok(())
}
async fn interrupt_tts(ws: &mut Socket, explicit: bool) -> Result<()> {
    if explicit {
        send_event(ws, json!({"type":"response.cancel"})).await?;
    } else {
        for _ in 0..4 {
            ws.send(WsMsg::Binary(f32_to_pcm16le_bytes(&[0.5; 192]).into()))
                .await?;
        }
    }
    Ok(())
}
async fn open_session(addr: std::net::SocketAddr) -> Result<Socket> {
    let (mut ws, _) = tokio_tungstenite::connect_async(format!("ws://{addr}/v1/realtime")).await?;
    assert_eq!(
        field(&next_event(&mut ws).await?, "/type"),
        "session.created"
    );
    Ok(ws)
}

#[tokio::test]
async fn empty_registry_is_live_but_not_ready() -> Result<()> {
    let state = AppState {
        registry: Arc::new(EngineRegistry::default()),
        realtime: RealtimeConfig::default(),
    };
    let app = build_router(state, AuthConfig::disabled(), 1024);
    let ready = app
        .clone()
        .oneshot(Request::get("/readyz").body(Body::empty())?)
        .await?;
    assert_eq!(ready.status(), StatusCode::SERVICE_UNAVAILABLE);
    let health = app
        .oneshot(Request::get("/healthz").body(Body::empty())?)
        .await?;
    assert_eq!(health.status(), StatusCode::OK);
    Ok(())
}
