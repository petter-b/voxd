use std::io::{Read, Seek, Write};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use super::{MAX_AUDIO_SECONDS, pcm16le_bytes_to_f32};
use crate::error::{VoxError, VoxResult};

const MAX_PCM_BYTES: u64 = MAX_AUDIO_SECONDS as u64 * 16_000 * 2;

// Seekable input lets the MOV demuxer read M4A metadata after the audio payload.
// Restrict both protocols and demuxers: never resolve user-provided playlists or URLs.
pub(super) fn decode_compressed_audio(bytes: &[u8]) -> VoxResult<Vec<f32>> {
    let input = tempfile::NamedTempFile::new().map_err(|e| codec_io(&e))?;
    input.as_file().write_all(bytes).map_err(|e| codec_io(&e))?;
    let output = tempfile::tempfile().map_err(|e| codec_io(&e))?;
    let mut child = Command::new("ffmpeg")
        .args([
            "-nostdin",
            "-v",
            "error",
            "-xerror",
            "-protocol_whitelist",
            "file",
            "-format_whitelist",
            "mp3,mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,ogg,flac,aac",
            "-threads",
            "1",
            "-i",
        ])
        .arg(input.path())
        .args([
            "-map", "0:a:0", "-ac", "1", "-ar", "16000", "-f", "s16le", "-t",
        ])
        .arg((MAX_AUDIO_SECONDS + 1).to_string())
        .arg("pipe:1")
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .stdout(output.try_clone().map_err(|e| codec_io(&e))?)
        .spawn()
        .map_err(|e| codec_io(&e))?;
    wait_for_decoder(&mut child)?;
    read_decoded_audio(output)
}
fn read_decoded_audio(mut output: std::fs::File) -> VoxResult<Vec<f32>> {
    let size = output.metadata().map_err(|e| codec_io(&e))?.len();
    if !(2..=MAX_PCM_BYTES).contains(&size) {
        return Err(VoxError::BadRequest(
            "audio must contain up to 30 minutes of samples".into(),
        ));
    }
    output.rewind().map_err(|e| codec_io(&e))?;
    let mut pcm = Vec::new();
    output.read_to_end(&mut pcm).map_err(|e| codec_io(&e))?;
    Ok(pcm16le_bytes_to_f32(&pcm))
}

fn codec_io(error: &std::io::Error) -> VoxError {
    VoxError::Unavailable(format!("audio decoder unavailable: {error}"))
}

fn wait_for_decoder(child: &mut Child) -> VoxResult<()> {
    let started = Instant::now();
    while started.elapsed() < Duration::from_secs(60) {
        if let Some(status) = child.try_wait().map_err(|e| codec_io(&e))? {
            return if status.success() {
                Ok(())
            } else {
                Err(VoxError::BadRequest(
                    "unsupported or malformed audio upload".into(),
                ))
            };
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    drop(child.kill());
    drop(child.wait());
    Err(VoxError::BadRequest("audio decoder timed out".into()))
}
