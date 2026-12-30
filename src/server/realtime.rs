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
    SttStream, SttStreamEvent, SynthesizeRequest, TranscribeOptions, TurnDetectorSession,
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

async fn handle_socket(socket: WebSocket, state: AppState) {
    let (mut ws_tx, mut ws_rx) = socket.split();
    let (out_tx, mut out_rx) = mpsc::channel::<ServerEvent>(128);

    // Outbound serializer task so TTS streaming and STT events never block each other.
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

    let mut session = SessionSnapshot {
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

    let _ = out_tx
        .send(ServerEvent::SessionCreated {
            session: session.clone(),
        })
        .await;

    let mut turn_detector: Option<Box<dyn TurnDetectorSession>> = state
        .registry
        .turn_detector()
        .and_then(|td| td.create_session().ok());

    let mut active_item_id = new_item_id();
    let mut audio_buf_16k: Vec<f32> = Vec::new();
    let mut in_speech = false;
    let mut silence_samples: usize = 0;
    let mut stt_stream: Option<Box<dyn SttStream>> = None;
    let mut active_tts: Option<(String, JoinHandle<()>)> = None;

    while let Some(msg_res) = ws_rx.next().await {
        let msg = match msg_res {
            Ok(m) => m,
            Err(e) => {
                debug!("realtime ws receive error: {e}");
                break;
            }
        };

        let text = match msg {
            Message::Text(t) => t,
            Message::Close(_) => break,
            Message::Ping(_) | Message::Pong(_) | Message::Binary(_) => continue,
        };

        let evt: ClientEvent = match serde_json::from_str(&text) {
            Ok(e) => e,
            Err(e) => {
                let _ = out_tx
                    .send(ServerEvent::Error {
                        message: format!("invalid realtime client event: {e}"),
                    })
                    .await;
                continue;
            }
        };

        match evt {
            ClientEvent::SessionUpdate { session: patch } => {
                if let Some(m) = patch.stt_model {
                    session.stt_model = m;
                    stt_stream = None;
                }
                if let Some(m) = patch.tts_model {
                    session.tts_model = m;
                }
                if let Some(v) = patch.voice {
                    session.voice = v;
                }
                if let Some(l) = patch.language {
                    session.language = if l.trim().is_empty() { None } else { Some(l) };
                    stt_stream = None;
                }
                if let Some(sr) = patch.input_sample_rate
                    && (8_000..=48_000).contains(&sr)
                {
                    session.input_sample_rate = sr;
                }
                if let Some(t) = patch.vad_threshold {
                    session.vad_threshold = t;
                }
                if let Some(t) = patch.eot_threshold {
                    session.eot_threshold = t;
                }
                if let Some(ms) = patch.silence_ms {
                    session.silence_ms = ms;
                }
                let _ = out_tx
                    .send(ServerEvent::SessionUpdated {
                        session: session.clone(),
                    })
                    .await;
            }

            ClientEvent::InputAudioAppend { audio } => {
                let raw = match B64.decode(audio.as_bytes()) {
                    Ok(b) => b,
                    Err(e) => {
                        let _ = out_tx
                            .send(ServerEvent::Error {
                                message: format!("invalid base64 audio: {e}"),
                            })
                            .await;
                        continue;
                    }
                };
                let samples_in = pcm16le_bytes_to_f32(&raw);
                let samples_16k = resample_linear(
                    &samples_in,
                    session.input_sample_rate,
                    INTERNAL_ASR_SAMPLE_RATE,
                );
                if samples_16k.is_empty() {
                    continue;
                }

                // Lazily initialize streaming STT session if supported by engine.
                if stt_stream.is_none()
                    && let Ok(engine) = state.registry.get_stt(&session.stt_model)
                    && let Ok(Some(stream)) = engine.create_stream(&TranscribeOptions {
                        language: session.language.clone(),
                        prompt: None,
                    })
                {
                    stt_stream = Some(stream);
                }

                audio_buf_16k.extend_from_slice(&samples_16k);

                // Run VAD if configured; barge-in cancels active TTS on speech start.
                if let Some(td) = turn_detector.as_mut()
                    && let Ok(prob) = td.process_vad(&samples_16k)
                {
                    if prob >= session.vad_threshold {
                        silence_samples = 0;
                        if !in_speech {
                            in_speech = true;
                            cancel_active_tts(&mut active_tts, &out_tx).await;
                            let _ = out_tx
                                .send(ServerEvent::SpeechStarted {
                                    item_id: active_item_id.clone(),
                                })
                                .await;
                        }
                    } else if in_speech {
                        silence_samples += samples_16k.len();
                        let threshold_samples = (session.silence_ms as usize
                            * INTERNAL_ASR_SAMPLE_RATE as usize)
                            / 1000;
                        if silence_samples >= threshold_samples {
                            let eot_prob = td.evaluate_eot(&audio_buf_16k).ok().flatten();
                            let should_end = eot_prob.is_none_or(|p| p >= session.eot_threshold);
                            if should_end {
                                in_speech = false;
                                silence_samples = 0;
                                let _ = out_tx
                                    .send(ServerEvent::SpeechStopped {
                                        item_id: active_item_id.clone(),
                                        eot_probability: eot_prob,
                                    })
                                    .await;
                                commit_audio_turn(
                                    &state,
                                    &session,
                                    &mut active_item_id,
                                    &mut audio_buf_16k,
                                    &mut stt_stream,
                                    &mut turn_detector,
                                    &out_tx,
                                )
                                .await;
                                continue;
                            }
                        }
                    }
                }

                // Feed streaming STT engine for live partial deltas.
                if let Some(stream) = stt_stream.as_mut() {
                    match stream.push(&samples_16k) {
                        Ok(events) => {
                            for ev in events {
                                match ev {
                                    SttStreamEvent::Partial(delta) if !delta.is_empty() => {
                                        let _ = out_tx
                                            .send(ServerEvent::TranscriptionDelta {
                                                item_id: active_item_id.clone(),
                                                delta,
                                            })
                                            .await;
                                    }
                                    SttStreamEvent::Final { text, .. } if !text.is_empty() => {
                                        let _ = out_tx
                                            .send(ServerEvent::TranscriptionCompleted {
                                                item_id: active_item_id.clone(),
                                                transcript: text,
                                            })
                                            .await;
                                        active_item_id = new_item_id();
                                    }
                                    SttStreamEvent::EndOfUtterance { probability, .. }
                                        if probability >= session.eot_threshold =>
                                    {
                                        in_speech = false;
                                        let _ = out_tx
                                            .send(ServerEvent::SpeechStopped {
                                                item_id: active_item_id.clone(),
                                                eot_probability: Some(probability),
                                            })
                                            .await;
                                    }
                                    _ => {}
                                }
                            }
                        }
                        Err(e) => {
                            let _ = out_tx
                                .send(ServerEvent::Error {
                                    message: format!("stt stream error: {e}"),
                                })
                                .await;
                        }
                    }
                }
            }

            ClientEvent::InputAudioCommit => {
                in_speech = false;
                silence_samples = 0;
                commit_audio_turn(
                    &state,
                    &session,
                    &mut active_item_id,
                    &mut audio_buf_16k,
                    &mut stt_stream,
                    &mut turn_detector,
                    &out_tx,
                )
                .await;
            }

            ClientEvent::InputAudioClear => {
                in_speech = false;
                silence_samples = 0;
                audio_buf_16k.clear();
                stt_stream = None;
                if let Some(td) = turn_detector.as_mut() {
                    td.reset();
                }
                active_item_id = new_item_id();
            }

            ClientEvent::ResponseCreate { response } => {
                cancel_active_tts(&mut active_tts, &out_tx).await;
                let Some(text) = response.text.filter(|t| !t.trim().is_empty()) else {
                    let _ = out_tx
                        .send(ServerEvent::Error {
                            message: "response.create requires non-empty 'response.text'".into(),
                        })
                        .await;
                    continue;
                };

                let tts_model = response.model.unwrap_or_else(|| session.tts_model.clone());
                let engine = match state.registry.get_tts(&tts_model) {
                    Ok(e) => e,
                    Err(e) => {
                        let _ = out_tx
                            .send(ServerEvent::Error {
                                message: e.to_string(),
                            })
                            .await;
                        continue;
                    }
                };

                let response_id = format!("resp_{}", Uuid::new_v4().simple());
                let req = SynthesizeRequest {
                    text,
                    voice: response.voice.or_else(|| Some(session.voice.clone())),
                    language: response.language.or_else(|| session.language.clone()),
                    speed: response.speed.unwrap_or(1.0),
                };
                let tx_clone = out_tx.clone();
                let resp_id_clone = response_id.clone();

                let handle = tokio::spawn(async move {
                    match engine.synthesize_stream(req).await {
                        Ok(mut stream) => {
                            while let Some(chunk_res) = stream.next().await {
                                match chunk_res {
                                    Ok(chunk) => {
                                        let pcm = f32_to_pcm16le_bytes(&chunk.samples);
                                        if tx_clone
                                            .send(ServerEvent::ResponseAudioDelta {
                                                response_id: resp_id_clone.clone(),
                                                delta: B64.encode(pcm),
                                                sample_rate: chunk.sample_rate,
                                            })
                                            .await
                                            .is_err()
                                        {
                                            return;
                                        }
                                    }
                                    Err(e) => {
                                        let _ = tx_clone
                                            .send(ServerEvent::Error {
                                                message: format!("tts stream error: {e}"),
                                            })
                                            .await;
                                        return;
                                    }
                                }
                            }
                            let _ = tx_clone
                                .send(ServerEvent::ResponseAudioDone {
                                    response_id: resp_id_clone.clone(),
                                })
                                .await;
                            let _ = tx_clone
                                .send(ServerEvent::ResponseDone {
                                    response_id: resp_id_clone,
                                    status: "completed",
                                })
                                .await;
                        }
                        Err(e) => {
                            let _ = tx_clone
                                .send(ServerEvent::Error {
                                    message: format!("tts error: {e}"),
                                })
                                .await;
                        }
                    }
                });
                active_tts = Some((response_id, handle));
            }

            ClientEvent::ResponseCancel => {
                cancel_active_tts(&mut active_tts, &out_tx).await;
            }
        }
    }

    if let Some((_, handle)) = active_tts.take() {
        handle.abort();
    }
    drop(out_tx);
    let _ = writer_task.await;
}

async fn cancel_active_tts(
    active_tts: &mut Option<(String, JoinHandle<()>)>,
    out_tx: &mpsc::Sender<ServerEvent>,
) {
    if let Some((response_id, handle)) = active_tts.take()
        && !handle.is_finished()
    {
        handle.abort();
        let _ = out_tx
            .send(ServerEvent::ResponseDone {
                response_id,
                status: "cancelled",
            })
            .await;
    }
}

async fn commit_audio_turn(
    state: &AppState,
    session: &SessionSnapshot,
    active_item_id: &mut String,
    audio_buf_16k: &mut Vec<f32>,
    stt_stream: &mut Option<Box<dyn SttStream>>,
    turn_detector: &mut Option<Box<dyn TurnDetectorSession>>,
    out_tx: &mpsc::Sender<ServerEvent>,
) {
    let samples = std::mem::take(audio_buf_16k);
    if let Some(td) = turn_detector.as_mut() {
        td.reset();
    }

    if let Some(mut stream) = stt_stream.take() {
        match stream.finish() {
            Ok(events) => {
                let mut final_parts = Vec::new();
                for ev in events {
                    if let SttStreamEvent::Final { text, .. } = ev
                        && !text.trim().is_empty()
                    {
                        final_parts.push(text);
                    }
                }
                let transcript = final_parts.join(" ").trim().to_string();
                let _ = out_tx
                    .send(ServerEvent::TranscriptionCompleted {
                        item_id: active_item_id.clone(),
                        transcript,
                    })
                    .await;
            }
            Err(e) => {
                let _ = out_tx
                    .send(ServerEvent::Error {
                        message: format!("stt finish error: {e}"),
                    })
                    .await;
            }
        }
        *active_item_id = new_item_id();
        return;
    }

    if samples.is_empty() {
        return;
    }

    match state.registry.get_stt(&session.stt_model) {
        Ok(engine) => {
            match engine
                .transcribe(
                    samples,
                    TranscribeOptions {
                        language: session.language.clone(),
                        prompt: None,
                    },
                )
                .await
            {
                Ok(res) => {
                    let _ = out_tx
                        .send(ServerEvent::TranscriptionCompleted {
                            item_id: active_item_id.clone(),
                            transcript: res.text,
                        })
                        .await;
                }
                Err(e) => {
                    let _ = out_tx
                        .send(ServerEvent::Error {
                            message: format!("stt transcribe error: {e}"),
                        })
                        .await;
                }
            }
        }
        Err(e) => {
            let _ = out_tx
                .send(ServerEvent::Error {
                    message: e.to_string(),
                })
                .await;
        }
    }
    *active_item_id = new_item_id();
}

fn new_item_id() -> String {
    format!("item_{}", Uuid::new_v4().simple())
}
