use std::io;
use std::process::Stdio;

use axum::Json;
use axum::body::Body;
use axum::extract::State;
use axum::extract::rejection::JsonRejection;
use axum::http::HeaderValue;
use axum::http::header::{CONTENT_LENGTH, CONTENT_TYPE};
use axum::response::{IntoResponse, Response};
use bytes::{BufMut, Bytes, BytesMut};
use futures_util::{Stream, StreamExt, TryStreamExt, stream};
use serde::Deserialize;
use tokio::fs::File;
use tokio::io::{AsyncReadExt, AsyncSeekExt, AsyncWrite, AsyncWriteExt};
use tokio::process::Command;
use tokio_util::io::ReaderStream;

use super::{request_error, required_value};
use crate::audio::f32_to_pcm16le_bytes;
use crate::error::{VoxError, VoxResult};
use crate::server::AppState;
use crate::traits::{AudioChunkStream, SynthesizeRequest};

/// REST speech input. Model and voice are required even when realtime defaults exist.
#[derive(Deserialize)]
pub struct SpeechRequest {
    pub model: String,
    pub input: String,
    pub voice: String,
    #[serde(default = "default_speech_format")]
    pub response_format: String,
    #[serde(default = "default_speed")]
    pub speed: f32,
    #[serde(default)]
    pub language: Option<String>,
}

fn default_speech_format() -> String {
    "mp3".into()
}

fn default_speed() -> f32 {
    1.0
}

enum SpeechFormat {
    Pcm,
    Wav,
    Encoded {
        muxer: &'static str,
        mime: &'static str,
    },
}

impl SpeechFormat {
    fn parse(value: &str) -> VoxResult<Self> {
        let (muxer, mime) = match value {
            "pcm" => return Ok(Self::Pcm),
            "wav" => return Ok(Self::Wav),
            "mp3" => ("mp3", "audio/mpeg"),
            "opus" => ("opus", "audio/ogg"),
            "aac" => ("adts", "audio/aac"),
            "flac" => ("flac", "audio/flac"),
            _ => {
                return Err(VoxError::BadRequest(
                    "unsupported response_format (expected mp3, opus, aac, flac, pcm or wav)"
                        .into(),
                ));
            }
        };
        Ok(Self::Encoded { muxer, mime })
    }
}

/// Handle `POST /v1/audio/speech`. PCM streams immediately; file formats finalize before headers.
///
/// # Errors
/// Returns an API error for invalid parameters, unknown aliases or synthesis/encoding failures.
pub async fn speech(
    State(state): State<AppState>,
    payload: Result<Json<SpeechRequest>, JsonRejection>,
) -> VoxResult<Response> {
    let Json(req) = match payload {
        Ok(payload) => payload,
        Err(err) => return Ok(request_error(err.status(), err.body_text()).into_response()),
    };
    required_value(&req.model, "model")?;
    required_value(&req.voice, "voice")?;
    let format = SpeechFormat::parse(&req.response_format)?;
    let synth = SynthesizeRequest {
        text: req.input,
        voice: Some(req.voice),
        language: req.language,
        speed: req.speed,
    };
    synth.validate()?;
    let engine = state.registry.get_tts(&req.model)?;
    let chunks = engine.synthesize_stream(synth).await?;
    speech_response(chunks, format).await
}

async fn speech_response(chunks: AudioChunkStream, format: SpeechFormat) -> VoxResult<Response> {
    let (rate, pcm) = validated_pcm(chunks).await?;
    match format {
        SpeechFormat::Pcm => {
            let mut response = Body::from_stream(pcm).into_response();
            let headers = response.headers_mut();
            headers.insert(CONTENT_TYPE, HeaderValue::from_static("audio/pcm"));
            headers.insert("x-audio-sample-rate", rate.into());
            headers.insert("x-audio-channels", HeaderValue::from_static("1"));
            headers.insert("x-audio-format", HeaderValue::from_static("s16le"));
            Ok(response)
        }
        SpeechFormat::Wav => {
            let mut file = speech_spool().await?;
            let len = write_bounded_audio(&mut file, pcm).await?;
            file_response(file, "audio/wav", len, wav_header(rate, len)).await
        }
        SpeechFormat::Encoded { muxer, mime } => {
            let mut file = speech_spool().await?;
            let len = encode_speech(&mut file, pcm, rate, muxer).await?;
            file_response(file, mime, len, Bytes::new()).await
        }
    }
}

async fn validated_pcm(
    chunks: AudioChunkStream,
) -> VoxResult<(u32, impl Stream<Item = VoxResult<Bytes>>)> {
    // An upstream may override the configured default rate via response headers.
    let mut chunks = chunks.try_filter(|chunk| std::future::ready(!chunk.samples.is_empty()));
    let first = chunks
        .try_next()
        .await?
        .ok_or_else(|| VoxError::Upstream("speech stream returned no audio".into()))?;
    let rate = first.sample_rate;
    if !crate::audio::SPEECH_SAMPLE_RATES.contains(&rate) {
        return Err(VoxError::Upstream(format!(
            "invalid speech sample rate: {rate}"
        )));
    }
    let pcm = async_stream::try_stream! {
        let mut audio = stream::iter([Ok(first)]).chain(chunks);
        while let Some(chunk) = audio.try_next().await? {
            if chunk.sample_rate != rate {
                Err(VoxError::Upstream("speech sample rate changed during synthesis".into()))?;
            }
            for block in chunk.samples.chunks(8192) {
                yield Bytes::from(f32_to_pcm16le_bytes(block));
            }
        }
    };
    Ok((rate, pcm))
}

// Bound both the raw PCM sent to an encoder and the resulting file per request.
const MAX_SPEECH_BYTES: u32 = 64 * 1024 * 1024;

async fn speech_spool() -> VoxResult<File> {
    tokio::task::spawn_blocking(tempfile::tempfile)
        .await
        .map_err(|_| VoxError::Internal("speech spool task failed".into()))?
        .map(File::from_std)
        .map_err(|err| speech_io_error(&err))
}

fn speech_io_error(err: &io::Error) -> VoxError {
    tracing::error!(%err,"speech file I/O failed");
    VoxError::Internal("speech file I/O failed".into())
}

fn check_speech_size(len: u64) -> VoxResult<u32> {
    u32::try_from(len)
        .ok()
        .filter(|&n| n <= MAX_SPEECH_BYTES)
        .ok_or_else(|| VoxError::Upstream("speech output exceeded 64 MiB limit".into()))
}

async fn write_bounded_audio(
    mut writer: impl AsyncWrite + Unpin,
    audio: impl Stream<Item = VoxResult<Bytes>>,
) -> VoxResult<u32> {
    tokio::pin!(audio);
    let mut len = 0;
    while let Some(block) = audio.try_next().await? {
        len = check_speech_size(u64::from(len) + block.len() as u64)?;
        writer
            .write_all(&block)
            .await
            .map_err(|err| speech_io_error(&err))?;
    }
    writer.flush().await.map_err(|err| speech_io_error(&err))?;
    Ok(len)
}

// Canonical little-endian PCM16 mono header. The 64 MiB cap leaves room for RIFF overhead.
fn wav_header(rate: u32, len: u32) -> Bytes {
    let mut header = BytesMut::with_capacity(44);
    header.put_slice(b"RIFF");
    header.put_u32_le(36 + len);
    header.put_slice(b"WAVEfmt ");
    header.put_u32_le(16);
    header.put_u16_le(1); // PCM
    header.put_u16_le(1); // mono
    header.put_u32_le(rate);
    header.put_u32_le(rate * 2);
    header.put_u16_le(2);
    header.put_u16_le(16);
    header.put_slice(b"data");
    header.put_u32_le(len);
    header.freeze()
}

async fn file_response(
    mut file: File,
    mime: &'static str,
    len: u32,
    prefix: Bytes,
) -> VoxResult<Response> {
    file.rewind().await.map_err(|err| speech_io_error(&err))?;
    let total = u64::from(len) + prefix.len() as u64;
    let body = ReaderStream::new(io::Cursor::new(prefix).chain(file));
    let mut response = Body::from_stream(body).into_response();
    response
        .headers_mut()
        .insert(CONTENT_TYPE, HeaderValue::from_static(mime));
    response.headers_mut().insert(CONTENT_LENGTH, total.into());
    Ok(response)
}

async fn encode_speech(
    file: &mut File,
    pcm: impl Stream<Item = VoxResult<Bytes>>,
    rate: u32,
    muxer: &str,
) -> VoxResult<u32> {
    let mut encoder = Command::new("ffmpeg")
        .args([
            "-nostdin",
            "-loglevel",
            "error",
            "-f",
            "s16le",
            "-ar",
            &rate.to_string(),
            "-ac",
            "1",
            "-i",
            "pipe:0",
            "-f",
            muxer,
            "pipe:1",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .kill_on_drop(true)
        .spawn()
        .map_err(|err| {
            tracing::error!(%err,"failed to start ffmpeg speech encoder");
            VoxError::Unavailable("speech encoder unavailable".into())
        })?;
    let input = encoder
        .stdin
        .take()
        .ok_or_else(|| VoxError::Internal("missing ffmpeg stdin".into()))?;
    let output = encoder
        .stdout
        .take()
        .ok_or_else(|| VoxError::Internal("missing ffmpeg stdout".into()))?;
    // Drain stdout while feeding stdin, otherwise the child can block on a full pipe.
    let compressed_audio = ReaderStream::new(output).map_err(|err| speech_io_error(&err));
    let (_, len) = tokio::try_join!(
        write_bounded_audio(input, pcm),
        write_bounded_audio(file, compressed_audio),
    )?;
    let status = encoder.wait().await.map_err(|err| speech_io_error(&err))?;
    if !status.success() || len == 0 {
        return Err(VoxError::Internal("ffmpeg speech encoding failed".into()));
    }
    Ok(len)
}

#[tokio::test]
async fn speech_spool_rejects_audio_over_limit() {
    let block = Bytes::from(vec![0; 1024 * 1024]);
    let audio = stream::iter(std::iter::repeat_n(block, 65).map(Ok));
    let result = write_bounded_audio(tokio::io::sink(), audio).await;
    assert!(matches!(result, Err(VoxError::Upstream(_))));
}
