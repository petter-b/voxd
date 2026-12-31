use std::sync::Arc;

use axum::extract::State;
use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::response::IntoResponse;
use base64::Engine;
use base64::engine::general_purpose::STANDARD as B64;
use futures_util::{SinkExt, StreamExt};
use serde::{Deserialize, Serialize};
use tokio::sync::mpsc;
use tokio::task::JoinHandle;
use tracing::{debug, warn};
use uuid::Uuid;

use crate::audio::{f32_to_pcm16le_bytes, pcm16le_bytes_to_f32, resample_linear};
use crate::server::AppState;
use crate::traits::{
    SttStream, SttStreamEvent, SynthesizeRequest, TranscribeOptions, TtsEngine, TurnDetectorSession,
};

const REALTIME_WIRE_SAMPLE_RATE: u32 = 24_000;
const INTERNAL_ASR_SAMPLE_RATE: u32 = 16_000;

pub async fn realtime_ws(ws: WebSocketUpgrade, State(state): State<AppState>) -> impl IntoResponse {
    ws.on_upgrade(move |socket| handle_socket(socket, state))
}

#[derive(Debug, Deserialize)]
#[serde(tag = "type")]
enum ClientEvent {
    #[serde(rename = "session.update")]
    SessionUpdate { session: SessionPatch },
    #[serde(rename = "input_audio_buffer.append")]
    InputAudioAppend { audio: String },
    #[serde(rename = "input_audio_buffer.commit")]
    InputAudioCommit,
    #[serde(rename = "input_audio_buffer.clear")]
    InputAudioClear,
    #[serde(rename = "response.create")]
    ResponseCreate {
        #[serde(default)]
        response: ResponseCreateParams,
    },
    #[serde(rename = "response.cancel")]
    ResponseCancel,
}

#[derive(Debug, Default, Deserialize)]
struct SessionPatch {
    #[serde(default)]
    stt_model: Option<String>,
    #[serde(default)]
    tts_model: Option<String>,
    #[serde(default)]
    voice: Option<String>,
    #[serde(default)]
    language: Option<String>,
    #[serde(default)]
    input_sample_rate: Option<u32>,
    #[serde(default)]
    vad_threshold: Option<f32>,
    #[serde(default)]
    eot_threshold: Option<f32>,
    #[serde(default)]
    silence_ms: Option<u32>,
}

#[derive(Debug, Default, Deserialize)]
struct ResponseCreateParams {
    #[serde(default)]
    text: Option<String>,
    #[serde(default)]
    voice: Option<String>,
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    language: Option<String>,
    #[serde(default)]
    speed: Option<f32>,
}

#[derive(Debug, Serialize)]
#[serde(tag = "type")]
enum ServerEvent {
    #[serde(rename = "session.created")]
    SessionCreated { session: SessionSnapshot },
    #[serde(rename = "session.updated")]
    SessionUpdated { session: SessionSnapshot },
    #[serde(rename = "input_audio_buffer.speech_started")]
    SpeechStarted { item_id: String },
    #[serde(rename = "input_audio_buffer.speech_stopped")]
    SpeechStopped {
        item_id: String,
        eot_probability: Option<f32>,
    },
    #[serde(rename = "conversation.item.input_audio_transcription.delta")]
    TranscriptionDelta { item_id: String, delta: String },
    #[serde(rename = "conversation.item.input_audio_transcription.completed")]
    TranscriptionCompleted { item_id: String, transcript: String },
    #[serde(rename = "response.audio.delta")]
    ResponseAudioDelta {
        response_id: String,
        delta: String,
        sample_rate: u32,
    },
    #[serde(rename = "response.audio.done")]
    ResponseAudioDone { response_id: String },
    #[serde(rename = "response.done")]
    ResponseDone {
        response_id: String,
        status: &'static str,
    },
    #[serde(rename = "error")]
    Error { message: String },
}

#[derive(Debug, Clone, Serialize)]
struct SessionSnapshot {
    id: String,
    stt_model: String,
    tts_model: String,
    voice: String,
    language: Option<String>,
    input_sample_rate: u32,
    vad_threshold: f32,
    eot_threshold: f32,
    silence_ms: u32,
}

struct RealtimeSession {
    state: AppState,
    out_tx: mpsc::Sender<ServerEvent>,
    config: SessionSnapshot,
    turn_detector: Option<Box<dyn TurnDetectorSession>>,
    active_item_id: String,
    audio_buf_16k: Vec<f32>,
    in_speech: bool,
    silence_samples: usize,
    stt_stream: Option<Box<dyn SttStream>>,
    active_tts: Option<(String, JoinHandle<()>)>,
}

async fn handle_socket(socket: WebSocket, state: AppState) {
    let (mut ws_tx, mut ws_rx) = socket.split();
    let (out_tx, mut out_rx) = mpsc::channel::<ServerEvent>(128);

    let writer_task = tokio::spawn(async move {
        while let Some(evt) = out_rx.recv().await {
            match serde_json::to_string(&evt) {
                Ok(text) => {
                    if ws_tx.send(Message::Text(text.into())).await.is_err() {
                        break;
                    }
                }
                Err(e) => warn!("failed serializing realtime server event: {e}"),
            }
        }
    });

    let mut session = RealtimeSession::new(state, out_tx);
    session
        .send(ServerEvent::SessionCreated {
            session: session.config.clone(),
        })
        .await;

    while let Some(msg_res) = ws_rx.next().await {
        if !session.handle_ws_frame(msg_res).await {
            break;
        }
    }

    session.shutdown();
    drop(session);
    if let Err(e) = writer_task.await {
        debug!("realtime writer task exited: {e}");
    }
}

impl RealtimeSession {
    fn new(state: AppState, out_tx: mpsc::Sender<ServerEvent>) -> Self {
        let turn_detector = state.registry.create_turn_session();
        let config = SessionSnapshot {
            id: format!("sess_{}", Uuid::new_v4().simple()),
            stt_model: state.realtime.default_stt_model.clone(),
            tts_model: state.realtime.default_tts_model.clone(),
            voice: state.realtime.default_tts_voice.clone(),
            language: None,
            input_sample_rate: REALTIME_WIRE_SAMPLE_RATE,
            vad_threshold: state.realtime.vad_threshold,
            eot_threshold: state.realtime.eot_threshold,
            silence_ms: state.realtime.silence_ms,
        };
        Self {
            state,
            out_tx,
            config,
            turn_detector,
            active_item_id: new_item_id(),
            audio_buf_16k: Vec::new(),
            in_speech: false,
            silence_samples: 0,
            stt_stream: None,
            active_tts: None,
        }
    }

    fn shutdown(&mut self) {
        if let Some((_, handle)) = self.active_tts.take() {
            handle.abort();
        }
    }

    async fn send(&mut self, evt: ServerEvent) {
        if self.out_tx.send(evt).await.is_err() {
            debug!("realtime outbound channel closed");
        }
    }

    async fn send_error(&mut self, message: String) {
        self.send(ServerEvent::Error { message }).await;
    }

    async fn handle_ws_frame(&mut self, msg_res: Result<Message, axum::Error>) -> bool {
        let msg = match msg_res {
            Ok(m) => m,
            Err(e) => {
                debug!("realtime ws receive error: {e}");
                return false;
            }
        };

        let text = match msg {
            Message::Text(t) => t,
            Message::Close(_) => return false,
            Message::Ping(_) | Message::Pong(_) | Message::Binary(_) => return true,
        };

        match serde_json::from_str::<ClientEvent>(&text) {
            Ok(evt) => self.handle_client_event(evt).await,
            Err(e) => {
                self.send_error(format!("invalid realtime client event: {e}"))
                    .await;
            }
        }
        true
    }

    async fn handle_client_event(&mut self, evt: ClientEvent) {
        match evt {
            ClientEvent::SessionUpdate { session } => self.apply_session_patch(session).await,
            ClientEvent::InputAudioAppend { audio } => self.handle_audio_append(&audio).await,
            ClientEvent::InputAudioCommit => {
                self.in_speech = false;
                self.silence_samples = 0;
                self.commit_audio_turn().await;
            }
            ClientEvent::InputAudioClear => self.clear_audio_buffer(),
            ClientEvent::ResponseCreate { response } => self.handle_response_create(response).await,
            ClientEvent::ResponseCancel => self.cancel_active_tts().await,
        }
    }

    async fn apply_session_patch(&mut self, patch: SessionPatch) {
        self.apply_tuning_patch(&patch);
        if let Some(m) = patch.stt_model {
            self.config.stt_model = m;
            self.stt_stream = None;
        }
        if let Some(m) = patch.tts_model {
            self.config.tts_model = m;
        }
        if let Some(v) = patch.voice {
            self.config.voice = v;
        }
        if let Some(l) = patch.language {
            self.config.language = (!l.trim().is_empty()).then_some(l);
            self.stt_stream = None;
        }
        self.send(ServerEvent::SessionUpdated {
            session: self.config.clone(),
        })
        .await;
    }

    fn apply_tuning_patch(&mut self, patch: &SessionPatch) {
        if let Some(sr) = patch.input_sample_rate
            && (8_000..=48_000).contains(&sr)
        {
            self.config.input_sample_rate = sr;
        }
        if let Some(t) = patch.vad_threshold {
            self.config.vad_threshold = t;
        }
        if let Some(t) = patch.eot_threshold {
            self.config.eot_threshold = t;
        }
        if let Some(ms) = patch.silence_ms {
            self.config.silence_ms = ms;
        }
    }

    fn clear_audio_buffer(&mut self) {
        self.in_speech = false;
        self.silence_samples = 0;
        self.audio_buf_16k.clear();
        self.stt_stream = None;
        if let Some(td) = self.turn_detector.as_mut() {
            td.reset();
        }
        self.active_item_id = new_item_id();
    }

    async fn handle_audio_append(&mut self, audio_b64: &str) {
        let raw = match B64.decode(audio_b64.as_bytes()) {
            Ok(b) => b,
            Err(e) => {
                self.send_error(format!("invalid base64 audio: {e}")).await;
                return;
            }
        };
        let samples_in = pcm16le_bytes_to_f32(&raw);
        let samples_16k = resample_linear(
            &samples_in,
            self.config.input_sample_rate,
            INTERNAL_ASR_SAMPLE_RATE,
        );
        if samples_16k.is_empty() {
            return;
        }

        self.ensure_stt_stream();
        self.audio_buf_16k.extend_from_slice(&samples_16k);

        if self.process_vad_and_eot(&samples_16k).await {
            return;
        }
        self.drain_stt_stream(&samples_16k).await;
    }

    fn ensure_stt_stream(&mut self) {
        if self.stt_stream.is_some() {
            return;
        }
        let Ok(engine) = self.state.registry.get_stt(&self.config.stt_model) else {
            return;
        };
        let opts = TranscribeOptions {
            language: self.config.language.clone(),
            prompt: None,
        };
        if let Ok(Some(stream)) = engine.create_stream(&opts) {
            self.stt_stream = Some(stream);
        }
    }

    async fn process_vad_and_eot(&mut self, samples_16k: &[f32]) -> bool {
        let Some(prob) = self
            .turn_detector
            .as_mut()
            .and_then(|td| td.process_vad(samples_16k).ok())
        else {
            return false;
        };

        if prob >= self.config.vad_threshold {
            self.silence_samples = 0;
            if !self.in_speech {
                self.in_speech = true;
                self.cancel_active_tts().await;
                self.send(ServerEvent::SpeechStarted {
                    item_id: self.active_item_id.clone(),
                })
                .await;
            }
            return false;
        }

        if self.in_speech {
            return self.handle_silence_after_speech(samples_16k.len()).await;
        }
        false
    }

    async fn handle_silence_after_speech(&mut self, sample_count: usize) -> bool {
        self.silence_samples += sample_count;
        let threshold_samples =
            (self.config.silence_ms as usize * INTERNAL_ASR_SAMPLE_RATE as usize) / 1000;
        if self.silence_samples < threshold_samples {
            return false;
        }

        let eot_prob = self
            .turn_detector
            .as_mut()
            .and_then(|td| td.evaluate_eot(&self.audio_buf_16k).ok().flatten());
        if eot_prob.is_some_and(|p| p < self.config.eot_threshold) {
            return false;
        }

        self.in_speech = false;
        self.silence_samples = 0;
        self.send(ServerEvent::SpeechStopped {
            item_id: self.active_item_id.clone(),
            eot_probability: eot_prob,
        })
        .await;
        self.commit_audio_turn().await;
        true
    }

    async fn drain_stt_stream(&mut self, samples_16k: &[f32]) {
        let Some(stream) = self.stt_stream.as_mut() else {
            return;
        };
        match stream.push(samples_16k) {
            Ok(events) => {
                for ev in events {
                    self.handle_stt_stream_event(ev).await;
                }
            }
            Err(e) => self.send_error(format!("stt stream error: {e}")).await,
        }
    }

    async fn handle_stt_stream_event(&mut self, ev: SttStreamEvent) {
        match ev {
            SttStreamEvent::Partial(delta) => {
                if !delta.is_empty() {
                    self.send(ServerEvent::TranscriptionDelta {
                        item_id: self.active_item_id.clone(),
                        delta,
                    })
                    .await;
                }
            }
            SttStreamEvent::Final { text, .. } => {
                if !text.is_empty() {
                    self.send(ServerEvent::TranscriptionCompleted {
                        item_id: self.active_item_id.clone(),
                        transcript: text,
                    })
                    .await;
                    self.active_item_id = new_item_id();
                }
            }
            SttStreamEvent::EndOfUtterance { probability, .. } => {
                if probability >= self.config.eot_threshold {
                    self.in_speech = false;
                    self.send(ServerEvent::SpeechStopped {
                        item_id: self.active_item_id.clone(),
                        eot_probability: Some(probability),
                    })
                    .await;
                }
            }
        }
    }

    async fn handle_response_create(&mut self, response: ResponseCreateParams) {
        self.cancel_active_tts().await;
        let Some(text) = response.text.filter(|t| !t.trim().is_empty()) else {
            self.send_error("response.create requires non-empty 'response.text'".into())
                .await;
            return;
        };

        let tts_model = response
            .model
            .unwrap_or_else(|| self.config.tts_model.clone());
        let engine = match self.state.registry.get_tts(&tts_model) {
            Ok(e) => e,
            Err(e) => {
                self.send_error(e.to_string()).await;
                return;
            }
        };

        let response_id = format!("resp_{}", Uuid::new_v4().simple());
        let req = SynthesizeRequest {
            text,
            voice: response.voice.or_else(|| Some(self.config.voice.clone())),
            language: response.language.or_else(|| self.config.language.clone()),
            speed: response.speed.unwrap_or(1.0),
        };
        let handle = tokio::spawn(stream_tts_response(
            engine,
            req,
            response_id.clone(),
            self.out_tx.clone(),
        ));
        self.active_tts = Some((response_id, handle));
    }

    async fn cancel_active_tts(&mut self) {
        if let Some((response_id, handle)) = self.active_tts.take()
            && !handle.is_finished()
        {
            handle.abort();
            self.send(ServerEvent::ResponseDone {
                response_id,
                status: "cancelled",
            })
            .await;
        }
    }

    async fn commit_audio_turn(&mut self) {
        let samples = std::mem::take(&mut self.audio_buf_16k);
        if let Some(td) = self.turn_detector.as_mut() {
            td.reset();
        }
        if let Some(stream) = self.stt_stream.take() {
            self.finish_streaming_stt(stream).await;
            return;
        }
        if !samples.is_empty() {
            self.transcribe_buffered_audio(samples).await;
        }
    }

    async fn finish_streaming_stt(&mut self, mut stream: Box<dyn SttStream>) {
        match stream.finish() {
            Ok(events) => {
                let transcript = collect_final_transcript(events);
                self.send(ServerEvent::TranscriptionCompleted {
                    item_id: self.active_item_id.clone(),
                    transcript,
                })
                .await;
            }
            Err(e) => self.send_error(format!("stt finish error: {e}")).await,
        }
        self.active_item_id = new_item_id();
    }

    async fn transcribe_buffered_audio(&mut self, samples: Vec<f32>) {
        let engine = match self.state.registry.get_stt(&self.config.stt_model) {
            Ok(e) => e,
            Err(e) => {
                self.send_error(e.to_string()).await;
                self.active_item_id = new_item_id();
                return;
            }
        };
        let opts = TranscribeOptions {
            language: self.config.language.clone(),
            prompt: None,
        };
        match engine.transcribe(samples, opts).await {
            Ok(res) => {
                self.send(ServerEvent::TranscriptionCompleted {
                    item_id: self.active_item_id.clone(),
                    transcript: res.text,
                })
                .await;
            }
            Err(e) => self.send_error(format!("stt transcribe error: {e}")).await,
        }
        self.active_item_id = new_item_id();
    }
}

async fn stream_tts_response(
    engine: Arc<dyn TtsEngine>,
    req: SynthesizeRequest,
    response_id: String,
    out_tx: mpsc::Sender<ServerEvent>,
) {
    let mut stream = match engine.synthesize_stream(req).await {
        Ok(s) => s,
        Err(e) => {
            drop(
                out_tx
                    .send(ServerEvent::Error {
                        message: format!("tts error: {e}"),
                    })
                    .await,
            );
            return;
        }
    };

    while let Some(chunk_res) = stream.next().await {
        match chunk_res {
            Ok(chunk) => {
                let pcm = f32_to_pcm16le_bytes(&chunk.samples);
                let evt = ServerEvent::ResponseAudioDelta {
                    response_id: response_id.clone(),
                    delta: B64.encode(pcm),
                    sample_rate: chunk.sample_rate,
                };
                if out_tx.send(evt).await.is_err() {
                    return;
                }
            }
            Err(e) => {
                drop(
                    out_tx
                        .send(ServerEvent::Error {
                            message: format!("tts stream error: {e}"),
                        })
                        .await,
                );
                return;
            }
        }
    }

    drop(
        out_tx
            .send(ServerEvent::ResponseAudioDone {
                response_id: response_id.clone(),
            })
            .await,
    );
    drop(
        out_tx
            .send(ServerEvent::ResponseDone {
                response_id,
                status: "completed",
            })
            .await,
    );
}

fn collect_final_transcript(events: Vec<SttStreamEvent>) -> String {
    let parts: Vec<String> = events
        .into_iter()
        .filter_map(|ev| match ev {
            SttStreamEvent::Final { text, .. } if !text.trim().is_empty() => Some(text),
            SttStreamEvent::Partial(_)
            | SttStreamEvent::Final { .. }
            | SttStreamEvent::EndOfUtterance { .. } => None,
        })
        .collect();
    parts.join(" ").trim().to_string()
}

fn new_item_id() -> String {
    format!("item_{}", Uuid::new_v4().simple())
}
