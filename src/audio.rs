use num_traits::ToPrimitive;
use std::io::Cursor;
mod compressed;
/// Accepted sample rates (Hz) for PCM speech output, including upstream headers.
pub(crate) const SPEECH_SAMPLE_RATES: std::ops::RangeInclusive<u32> = 8_000..=192_000;
const MAX_AUDIO_SECONDS: u32 = 1800;

use crate::error::{VoxError, VoxResult};

/// Decode WAV or compressed audio into mono `f32` samples at 16 kHz.
///
/// # Errors
/// Returns [`VoxError::BadRequest`] for invalid audio or clips over 30 minutes.
pub fn decode_audio_to_16k_mono(bytes: &[u8]) -> VoxResult<Vec<f32>> {
    let is_riff = bytes.get(0..4) == Some(b"RIFF");
    let is_wave = bytes.get(8..12) == Some(b"WAVE");
    if is_riff && is_wave {
        decode_wav_to_16k_mono(bytes)
    } else {
        compressed::decode_compressed_audio(bytes)
    }
}

/// Decode a WAV byte slice into mono 16 kHz `f32` samples in `[-1.0, 1.0]`.
///
/// # Errors
/// Returns [`VoxError::BadRequest`] if the WAV header or sample payload is malformed.
pub fn decode_wav_to_16k_mono(bytes: &[u8]) -> VoxResult<Vec<f32>> {
    let mut reader = hound::WavReader::new(Cursor::new(bytes))
        .map_err(|e| VoxError::BadRequest(format!("invalid WAV header: {e}")))?;
    let spec = reader.spec();
    let channels = usize::from(spec.channels);
    if channels == 0 {
        return Err(VoxError::BadRequest("WAV has 0 channels".to_string()));
    }

    if !(8_000..=384_000).contains(&spec.sample_rate)
        || reader.duration() > MAX_AUDIO_SECONDS * spec.sample_rate
        || reader.duration() == 0
    {
        return Err(VoxError::BadRequest("invalid WAV rate or duration".into()));
    }
    let raw_samples = read_wav_samples(&mut reader, spec)?;
    if raw_samples
        .iter()
        .any(|sample| !sample.is_finite() || sample.abs() > 1.0)
    {
        return Err(VoxError::BadRequest(
            "invalid normalized WAV samples".into(),
        ));
    }
    let mono = downmix_to_mono(raw_samples, spec.channels);
    if spec.sample_rate == 16_000 {
        Ok(mono)
    } else {
        Ok(resample_linear(&mono, spec.sample_rate, 16_000))
    }
}

fn read_wav_samples(
    reader: &mut hound::WavReader<Cursor<&[u8]>>,
    spec: hound::WavSpec,
) -> VoxResult<Vec<f32>> {
    match spec.sample_format {
        hound::SampleFormat::Float => reader
            .samples::<f32>()
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| VoxError::BadRequest(format!("WAV float decode error: {e}"))),
        hound::SampleFormat::Int => {
            let shift = u32::from(spec.bits_per_sample.saturating_sub(1)).min(31);
            let scale = f64::from(1_u32 << shift);
            reader
                .samples::<i32>()
                .map(|r| {
                    r.map(|s| {
                        (f64::from(s) / scale)
                            .clamp(-1.0, 1.0)
                            .to_f32()
                            .unwrap_or_default()
                    })
                })
                .collect::<Result<Vec<_>, _>>()
                .map_err(|e| VoxError::BadRequest(format!("WAV int decode error: {e}")))
        }
    }
}

fn downmix_to_mono(samples: Vec<f32>, channels: u16) -> Vec<f32> {
    if channels <= 1 {
        return samples;
    }
    let ch_usize = usize::from(channels);
    let ch_f32 = f32::from(channels);
    samples
        .chunks_exact(ch_usize)
        .map(|frame| frame.iter().sum::<f32>() / ch_f32)
        .collect()
}

/// Convert little-endian signed 16-bit PCM bytes into normalized `f32` samples.
///
/// ```
/// let pcm = voxd::audio::f32_to_pcm16le_bytes(&[0.0, 0.5, -0.5]);
/// let samples = voxd::audio::pcm16le_bytes_to_f32(&pcm);
/// assert_eq!(samples.len(), 3);
/// assert!((samples[1] - 0.5).abs() < 0.001);
/// ```
#[must_use]
pub fn pcm16le_bytes_to_f32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(2)
        .filter_map(|b| <[u8; 2]>::try_from(b).ok())
        .map(|arr| f32::from(i16::from_le_bytes(arr)) / 32_768.0)
        .collect()
}

/// Convert normalized `f32` samples into little-endian signed 16-bit PCM bytes.
#[must_use]
pub fn f32_to_pcm16le_bytes(samples: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(samples.len() * 2);
    for &s in samples {
        let v = sample_f32_to_i16(s);
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

/// Encode normalized mono `f32` samples into an in-memory 16-bit PCM WAV file.
///
/// # Errors
/// Returns [`VoxError::Internal`] if WAV encoding fails.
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
            writer
                .write_sample(sample_f32_to_i16(s))
                .map_err(|e| VoxError::Internal(format!("wav write error: {e}")))?;
        }
        writer
            .finalize()
            .map_err(|e| VoxError::Internal(format!("wav finalize error: {e}")))?;
    }
    Ok(cursor.into_inner())
}

/// Fast linear resampler suitable for speech rates (e.g., 24 kHz <-> 16 kHz, 44.1 kHz <-> 16 kHz).
#[must_use]
pub fn resample_linear(input: &[f32], from_rate: u32, to_rate: u32) -> Vec<f32> {
    if input.is_empty() || from_rate == 0 || to_rate == 0 {
        return Vec::new();
    }
    if from_rate == to_rate {
        return input.to_vec();
    }
    let ratio = f64::from(from_rate) / f64::from(to_rate);
    let out_len = ((input.len().to_f64().unwrap_or_default() / ratio).round())
        .to_usize()
        .unwrap_or_default()
        .max(1);
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let src_pos = i.to_f64().unwrap_or_default() * ratio;
        let idx = src_pos.to_usize().unwrap_or_default();
        let frac = src_pos.fract().to_f32().unwrap_or_default();
        let a = input.get(idx).copied().unwrap_or(0.0);
        let b = input.get(idx + 1).copied().unwrap_or(a);
        out.push(a + (b - a) * frac);
    }
    out
}

// Smaller first-chunk budget so multi-sentence replies start speaking sooner.
const FIRST_CHUNK_MAX_CHARS: usize = 80;

/// Split long text into natural sentence chunks for low-TTFA streaming TTS.
///
/// Uses a smaller budget for the first chunk (splitting long opening sentences at
/// clause punctuation when possible) so playback begins sooner, then uses
/// `max_chars` for subsequent chunks.
#[must_use]
pub fn split_text_chunks(text: &str, max_chars: usize) -> Vec<String> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    let limit = max_chars.max(1);
    let mut chunks = Vec::new();
    let mut current = String::new();

    for segment in trimmed.split_inclusive(['.', '!', '?', '\n']) {
        let seg = segment.trim();
        if seg.is_empty() {
            continue;
        }
        append_segment(&mut chunks, &mut current, seg, limit);
    }

    if !current.is_empty() {
        chunks.push(current);
    }
    chunks
}

fn active_chunk_limit(chunks: &[String], limit: usize) -> usize {
    if chunks.is_empty() {
        limit.min(FIRST_CHUNK_MAX_CHARS)
    } else {
        limit
    }
}

fn append_segment(chunks: &mut Vec<String>, current: &mut String, segment: &str, limit: usize) {
    let seg_len = segment.chars().count();
    let cur_limit = active_chunk_limit(chunks, limit);
    if !current.is_empty() && current.chars().count() + seg_len + 1 > cur_limit {
        chunks.push(std::mem::take(current));
    }
    let next_limit = active_chunk_limit(chunks, limit);
    if seg_len > next_limit {
        append_oversized_segment(chunks, current, segment, limit);
    } else {
        append_piece(chunks, current, segment, next_limit);
    }
}

fn append_oversized_segment(
    chunks: &mut Vec<String>,
    current: &mut String,
    segment: &str,
    limit: usize,
) {
    for clause in segment.split_inclusive([',', ';', ':']) {
        let clause = clause.trim();
        if clause.is_empty() {
            continue;
        }
        let clause_len = clause.chars().count();
        let cur_limit = active_chunk_limit(chunks, limit);
        if !current.is_empty() && current.chars().count() + clause_len + 1 > cur_limit {
            chunks.push(std::mem::take(current));
        }
        let next_limit = active_chunk_limit(chunks, limit);
        if clause_len > next_limit {
            append_oversized_words(chunks, current, clause, limit);
        } else {
            append_piece(chunks, current, clause, next_limit);
        }
    }
}

fn append_oversized_words(
    chunks: &mut Vec<String>,
    current: &mut String,
    text: &str,
    limit: usize,
) {
    for word in text.split_whitespace() {
        let cur_limit = active_chunk_limit(chunks, limit);
        let chars: Vec<_> = word.chars().collect();
        for part in chars.chunks(cur_limit) {
            let piece: String = part.iter().collect();
            let piece_limit = active_chunk_limit(chunks, limit);
            append_piece(chunks, current, &piece, piece_limit);
        }
    }
}

fn append_piece(chunks: &mut Vec<String>, current: &mut String, piece: &str, limit: usize) {
    let cur_len = current.chars().count();
    let piece_len = piece.chars().count();
    if cur_len > 0 && cur_len + piece_len + 1 > limit {
        chunks.push(std::mem::take(current));
    }
    if !current.is_empty() {
        current.push(' ');
    }
    current.push_str(piece);
}

fn sample_f32_to_i16(sample: f32) -> i16 {
    (sample.clamp(-1.0, 1.0) * 32_767.0)
        .round()
        .to_i16()
        .unwrap_or_default()
}

/// Convert tensor dimensions to model precision for floating-point arithmetic.
pub(crate) fn usize_to_f32(value: usize) -> f32 {
    value.to_f32().unwrap_or_default()
}

/// Audio duration in seconds at the supplied PCM sample rate.
pub(crate) fn sample_count_to_secs(samples: usize, sample_rate: u32) -> f32 {
    (samples.to_f64().unwrap_or_default() / f64::from(sample_rate.max(1)))
        .to_f32()
        .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_wav_and_resample() -> VoxResult<()> {
        let samples: Vec<f32> = (0..2400_u16)
            .map(|i| (f32::from(i) * 0.05).sin() * 0.5)
            .collect();
        let wav = encode_wav_pcm16(&samples, 24_000)?;
        let decoded = decode_audio_to_16k_mono(&wav)?;
        assert_eq!(decoded.len(), 1600);
        assert!(decoded.iter().any(|&s| s.abs() > 0.2));
        Ok(())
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

    #[test]
    fn flushes_first_sentence_early_then_uses_full_budget() {
        let text = "I checked the cluster status. \
            All three nodes are healthy and the speech deployment is running smoothly on the latest image. \
            Let me know if you want to inspect the logs.";
        let chunks = split_text_chunks(text, 260);
        assert_eq!(
            chunks,
            vec![
                "I checked the cluster status.",
                "All three nodes are healthy and the speech deployment is running smoothly on the latest image. Let me know if you want to inspect the logs.",
            ]
        );
    }

    #[test]
    fn splits_long_opening_sentence_at_clause_boundary() {
        let text = "The weather in Stockholm today is mostly sunny with light winds, \
            and temperatures will reach eighteen degrees in the afternoon before cooling down tonight.";
        let chunks = split_text_chunks(text, 260);
        assert_eq!(
            chunks,
            vec![
                "The weather in Stockholm today is mostly sunny with light winds,",
                "and temperatures will reach eighteen degrees in the afternoon before cooling down tonight.",
            ]
        );
    }

    #[test]
    fn splits_long_opening_without_punctuation_at_word_boundary() {
        let text = "This single unpunctuated opening sentence keeps going past eighty characters so streaming still flushes an initial chunk quickly before the rest";
        let chunks = split_text_chunks(text, 260);
        assert_eq!(chunks.len(), 2);
        assert!(chunks.first().is_some_and(|c| c.chars().count() <= 80));
        assert_eq!(chunks.join(" "), text);
    }
}
