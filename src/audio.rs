use std::io::Cursor;

use crate::error::{VoxError, VoxResult};

/// Decode WAV (16/24/32-bit int or 32-bit float) into mono f32 samples at 16 kHz.
pub fn decode_audio_to_16k_mono(bytes: &[u8]) -> VoxResult<Vec<f32>> {
    if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WAVE" {
        decode_wav_to_16k_mono(bytes)
    } else {
        Err(VoxError::BadRequest(
            "unsupported audio container: expected RIFF/WAVE (.wav) audio".to_string(),
        ))
    }
}

/// Decode a WAV byte slice into mono 16 kHz f32 samples in `[-1.0, 1.0]`.
pub fn decode_wav_to_16k_mono(bytes: &[u8]) -> VoxResult<Vec<f32>> {
    let mut reader = hound::WavReader::new(Cursor::new(bytes))
        .map_err(|e| VoxError::BadRequest(format!("invalid WAV header: {e}")))?;
    let spec = reader.spec();
    let channels = spec.channels as usize;
    if channels == 0 {
        return Err(VoxError::BadRequest("WAV has 0 channels".to_string()));
    }

    let raw_samples: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => reader
            .samples::<f32>()
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| VoxError::BadRequest(format!("WAV float decode error: {e}")))?,
        hound::SampleFormat::Int => {
            let max_val = (1_i64 << (spec.bits_per_sample.saturating_sub(1))) as f32;
            reader
                .samples::<i32>()
                .map(|r| r.map(|s| (s as f32 / max_val).clamp(-1.0, 1.0)))
                .collect::<Result<Vec<_>, _>>()
                .map_err(|e| VoxError::BadRequest(format!("WAV int decode error: {e}")))?
        }
    };

    let mono: Vec<f32> = if channels == 1 {
        raw_samples
    } else {
        raw_samples
            .chunks_exact(channels)
            .map(|frame| frame.iter().sum::<f32>() / channels as f32)
            .collect()
    };

    if spec.sample_rate == 16_000 {
        Ok(mono)
    } else {
        Ok(resample_linear(&mono, spec.sample_rate, 16_000))
    }
}

/// Convert little-endian signed 16-bit PCM bytes into normalized f32 samples.
pub fn pcm16le_bytes_to_f32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(2)
        .map(|b| i16::from_le_bytes([b[0], b[1]]) as f32 / 32768.0)
        .collect()
}

/// Convert normalized f32 samples into little-endian signed 16-bit PCM bytes.
pub fn f32_to_pcm16le_bytes(samples: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(samples.len() * 2);
    for &s in samples {
        let clamped = s.clamp(-1.0, 1.0);
        let v = (clamped * 32767.0).round() as i16;
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

/// Encode normalized mono f32 samples into an in-memory 16-bit PCM WAV file.
pub fn encode_wav_pcm16(samples: &[f32], sample_rate: u32) -> VoxResult<Vec<u8>> {
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut cursor = Cursor::new(Vec::with_capacity(44 + samples.len() * 2));
    {
        let mut writer = hound::WavWriter::new(&mut cursor, spec)
            .map_err(|e| VoxError::Internal(format!("wav writer init failed: {e}")))?;
        for &s in samples {
            let v = (s.clamp(-1.0, 1.0) * 32767.0).round() as i16;
            writer
                .write_sample(v)
                .map_err(|e| VoxError::Internal(format!("wav write error: {e}")))?;
        }
        writer
            .finalize()
            .map_err(|e| VoxError::Internal(format!("wav finalize error: {e}")))?;
    }
    Ok(cursor.into_inner())
}

/// Fast linear resampler suitable for speech rates (e.g., 24 kHz <-> 16 kHz, 44.1 kHz <-> 16 kHz).
pub fn resample_linear(input: &[f32], from_rate: u32, to_rate: u32) -> Vec<f32> {
    if input.is_empty() || from_rate == 0 || to_rate == 0 {
        return Vec::new();
    }
    if from_rate == to_rate {
        return input.to_vec();
    }
    let ratio = from_rate as f64 / to_rate as f64;
    let out_len = ((input.len() as f64) / ratio).round().max(1.0) as usize;
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let src_pos = i as f64 * ratio;
        let idx = src_pos.floor() as usize;
        let frac = (src_pos - idx as f64) as f32;
        let a = input.get(idx).copied().unwrap_or(0.0);
        let b = input.get(idx + 1).copied().unwrap_or(a);
        out.push(a + (b - a) * frac);
    }
    out
}

/// Split long text into natural sentence chunks for low-TTFA streaming TTS.
pub fn split_text_chunks(text: &str, max_chars: usize) -> Vec<String> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    let max_chars = max_chars.max(1);
    let mut chunks = Vec::new();
    let mut current = String::new();

    for segment in trimmed.split_inclusive(['.', '!', '?', '\n']) {
        let seg = segment.trim();
        if seg.is_empty() {
            continue;
        }
        if !current.is_empty() && current.chars().count() + seg.chars().count() + 1 > max_chars {
            chunks.push(std::mem::take(&mut current));
        }
        if seg.chars().count() > max_chars {
            for word in seg.split_whitespace() {
                if !current.is_empty()
                    && current.chars().count() + word.chars().count() + 1 > max_chars
                {
                    chunks.push(std::mem::take(&mut current));
                }
                if !current.is_empty() {
                    current.push(' ');
                }
                current.push_str(word);
            }
        } else {
            if !current.is_empty() {
                current.push(' ');
            }
            current.push_str(seg);
        }
    }

    if !current.is_empty() {
        chunks.push(current);
    }
    chunks
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_wav_and_resample() {
        let samples: Vec<f32> = (0..2400).map(|i| ((i as f32) * 0.05).sin() * 0.5).collect();
        let wav = encode_wav_pcm16(&samples, 24_000).unwrap();
        let decoded = decode_audio_to_16k_mono(&wav).unwrap();
        assert_eq!(decoded.len(), 1600);
        assert!(decoded.iter().any(|&s| s.abs() > 0.2));
    }

    #[test]
    fn pcm16_roundtrip() {
        let src = vec![-1.0_f32, -0.5, 0.0, 0.5, 1.0];
        let bytes = f32_to_pcm16le_bytes(&src);
        let back = pcm16le_bytes_to_f32(&bytes);
        for (a, b) in src.iter().zip(back.iter()) {
            assert!((a - b).abs() < 0.001);
        }
    }

    #[test]
    fn splits_sentences_for_streaming() {
        let chunks = split_text_chunks("Hello world. How are you today? Great!", 20);
        assert_eq!(chunks, vec!["Hello world.", "How are you today?", "Great!"]);
    }
}
