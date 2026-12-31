//! Exercise real container handling without shipping model weights or binary fixtures.
use std::process::Command;

use anyhow::{Result, ensure};
use voxd::audio::{decode_audio_to_16k_mono, encode_wav_pcm16};

#[test]
fn decode_common_upload_formats() -> Result<()> {
    let dir = tempfile::tempdir()?;
    for extension in ["mp3", "m4a", "flac", "webm", "ogg"] {
        let file = dir.path().join(format!("clip.{extension}"));
        let status = Command::new("ffmpeg")
            .args([
                "-nostdin",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=440:duration=0.25",
                "-ac",
                "2",
            ])
            .arg(&file)
            .status()?;
        ensure!(status.success(), "failed to generate {extension}");
        let samples = decode_audio_to_16k_mono(&std::fs::read(file)?)?;
        ensure!(
            (3800..=4500).contains(&samples.len()),
            "{extension} length: {}",
            samples.len()
        );
        assert!(samples.iter().any(|sample| sample.abs() > 0.05));
    }
    Ok(())
}

#[test]
fn reject_invalid_audio_and_extreme_resample_ratios() -> Result<()> {
    let slow = encode_wav_pcm16(&[0.0; 1024], 1)?;
    assert!(decode_audio_to_16k_mono(&slow).is_err());
    assert!(decode_audio_to_16k_mono(b"not an audio stream").is_err());
    Ok(())
}
