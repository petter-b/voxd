mod audio_turn;
mod response;
mod session_config;

use std::sync::Arc;

use axum::extract::State;
use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::response::IntoResponse;
use futures_util::{SinkExt, StreamExt};
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::sync::mpsc;
use tokio::task::JoinError;
use tracing::debug;
use uuid::Uuid;

use crate::error::{VoxError, VoxResult};
use crate::server::AppState;
use audio_turn::AudioInput;
use response::{ActiveResponse, MessageItem};
use session_config::{ResponseParams, SessionConfig, SessionPatch};

const MAX_MESSAGE_BYTES: usize = 1024 * 1024;

/// Bound both individual frames and messages assembled from fragments.
pub async fn realtime_ws(ws: WebSocketUpgrade, State(state): State<AppState>) -> impl IntoResponse {
    ws.max_frame_size(MAX_MESSAGE_BYTES)
        .max_message_size(MAX_MESSAGE_BYTES)
        .on_upgrade(move |socket| handle_socket(socket, state))
}

#[derive(Deserialize)]
#[serde(tag = "type")]
enum ClientEvent {
    #[serde(rename = "session.update")]
    SessionUpdate { session: Box<SessionPatch> },
    #[serde(rename = "input_audio_buffer.append")]
    InputAudioAppend { audio: String },
    #[serde(rename = "input_audio_buffer.commit")]
    InputAudioCommit,
    #[serde(rename = "input_audio_buffer.clear")]
    InputAudioClear,
    #[serde(rename = "conversation.item.create")]
    ItemCreate { item: MessageItem },
    #[serde(rename = "response.create")]
    ResponseCreate {
        #[serde(default)]
        response: Box<ResponseParams>,
    },
    #[serde(rename = "response.cancel")]
    ResponseCancel { response_id: Option<String> },
}

#[derive(Clone)]
struct Outbound(mpsc::Sender<Value>);

impl Outbound {
    async fn send(&self, event: Value) -> VoxResult<()> {
        self.0
            .send(event)
            .await
            .map_err(|_| VoxError::Unavailable("realtime socket closed".into()))
    }

    async fn error(&self, error: &VoxError) {
        drop(self.send(error_event(error)).await);
    }
}

fn wire_message(mut event: Value) -> Message {
    if let Value::Object(fields) = &mut event {
        fields.insert("event_id".into(), json!(new_id("event")));
    }
    Message::Text(event.to_string().into())
}

fn error_event(error: &VoxError) -> Value {
    let (kind, code) = match error {
        VoxError::BadRequest(_) | VoxError::NotFound(_) => {
            ("invalid_request_error", "invalid_request")
        }
        VoxError::Internal(_)
        | VoxError::Unavailable(_)
        | VoxError::Upstream(_)
        | VoxError::Unauthorized(_) => ("server_error", "server_error"),
    };
    let message = error.to_string();
    json!({
        "type":"error", "message":message,
        "error":{"type":kind,"code":code,"message":message,"param":null}
    })
}

struct RealtimeSession {
    state: AppState,
    out: Outbound,
    config: Arc<SessionConfig>,
    audio: AudioInput,
    latest_text: Option<String>,
    active_response: Option<ActiveResponse>,
}

async fn handle_socket(socket: WebSocket, state: AppState) {
    let (mut ws_tx, ws_rx) = socket.split();
    let (tx, mut rx) = mpsc::channel::<Value>(16);
    let mut session = match RealtimeSession::open(state, Outbound(tx)).await {
        Ok(session) => session,
        Err(error) => {
            drop(ws_tx.send(wire_message(error_event(&error))).await);
            return;
        }
    };
    let writer = async {
        while let Some(event) = rx.recv().await {
            ws_tx.send(wire_message(event)).await?;
        }
        Ok::<_, axum::Error>(())
    };
    tokio::select! {
        result = session.read_socket(ws_rx) => debug!(?result,"realtime reader exited"),
        result = writer => debug!(?result,"realtime writer exited"),
    }
}

impl RealtimeSession {
    async fn open(state: AppState, out: Outbound) -> VoxResult<Self> {
        let registry = Arc::clone(&state.registry);
        let audio = tokio::task::spawn_blocking(move || AudioInput::new(&registry))
            .await
            .map_err(|e| worker_error(&e))??;
        Ok(Self {
            config: Arc::new(SessionConfig::new(&state.realtime)),
            state,
            out,
            audio,
            latest_text: None,
            active_response: None,
        })
    }

    async fn read_socket(
        &mut self,
        mut ws_rx: futures_util::stream::SplitStream<WebSocket>,
    ) -> VoxResult<()> {
        self.out
            .send(json!({"type":"session.created","session":self.config.snapshot(&self.state.registry)}))
            .await?;
        while let Some(frame) = ws_rx.next().await {
            let message = frame
                .map_err(|e| VoxError::Unavailable(format!("realtime ws receive error: {e}")))?;
            if matches!(message, Message::Close(_)) {
                break;
            }
            if let Err(error) = self.handle_frame(message).await {
                self.out.error(&error).await;
            }
        }
        Ok(())
    }

    async fn handle_frame(&mut self, message: Message) -> VoxResult<()> {
        match message {
            Message::Text(text) => {
                let event = serde_json::from_str(&text)
                    .map_err(|e| bad_request(&format!("invalid realtime client event: {e}")))?;
                self.handle_client_event(event).await
            }
            Message::Binary(raw) => self.append_pcm(&raw).await,
            Message::Close(_) | Message::Ping(_) | Message::Pong(_) => Ok(()),
        }
    }

    async fn handle_client_event(&mut self, event: ClientEvent) -> VoxResult<()> {
        match event {
            ClientEvent::SessionUpdate { session } => self.apply_session_patch(*session).await,
            ClientEvent::InputAudioAppend { audio } => {
                let pcm = self
                    .audio
                    .decode_append(&audio, self.config.input_sample_rate)?;
                self.append_pcm(&pcm).await
            }
            ClientEvent::InputAudioCommit => self.commit_audio().await,
            ClientEvent::InputAudioClear => {
                self.audio.clear();
                self.out
                    .send(json!({"type":"input_audio_buffer.cleared"}))
                    .await
            }
            ClientEvent::ItemCreate { item } => self.create_item(item).await,
            ClientEvent::ResponseCreate { response } => self.create_response(*response).await,
            ClientEvent::ResponseCancel { response_id } => {
                self.cancel_response(response_id.as_deref()).await
            }
        }
    }

    async fn apply_session_patch(&mut self, patch: SessionPatch) -> VoxResult<()> {
        let next = self.config.patched(patch, &self.state.registry)?;
        if self.audio.buffered() && self.config.input_changed(&next) {
            return Err(bad_request(
                "commit or clear audio before changing input settings",
            ));
        }
        self.config = Arc::new(next);
        self.out
            .send(json!({"type":"session.updated","session":self.config.snapshot(&self.state.registry)}))
            .await
    }
}

fn bad_request(message: &str) -> VoxError {
    VoxError::BadRequest(message.to_owned())
}

fn worker_error(error: &JoinError) -> VoxError {
    VoxError::Internal(format!("realtime worker failed: {error}"))
}

fn new_id(prefix: &str) -> String {
    format!("{prefix}_{}", Uuid::new_v4().simple())
}
