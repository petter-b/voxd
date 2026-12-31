use std::f32::consts::PI;
use std::path::Path;
use std::sync::{Arc, Mutex};

use anyhow::Result;
use ndarray::Array3;
use num_traits::ToPrimitive;
use ort::session::Session;
use ort::value::Value;
use rustfft::FftPlanner;
use rustfft::num_complex::Complex;
use tracing::info;

use crate::audio::usize_to_f32;
use crate::config::ThreadingConfig;
use crate::engines::{build_ort_session, read_maybe_gzip};
use crate::error::{VoxError, VoxResult};
use crate::traits::{TurnDetector, TurnDetectorSession};

const VAD_CHUNK: usize = 512;
const SMART_TURN_FRAMES: usize = 800;
const SMART_TURN_MELS: usize = 80;
const SMART_TURN_MAX_SAMPLES: usize = 16_000 * 8;
const N_FFT: usize = 400;
const HOP_LENGTH: usize = 160;

/// Combines pure-Rust Silero VAD (`tinyasr::Vad`) on 512-sample frames
/// with optional Pipecat Smart Turn v3 ONNX (`smart-turn-v3.2-cpu.onnx`) for semantic EOT.
pub struct HybridTurnDetector {
    vad: Arc<tinyasr::Vad>,
    smart_turn: Option<Arc<Mutex<Session>>>,
    mel_filters: Arc<Vec<Vec<f32>>>,
}

impl HybridTurnDetector {
    /// Load Silero VAD weights and an optional Smart Turn ONNX model.
    ///
    /// # Errors
    /// Returns an error if the VAD or ONNX model files cannot be read or initialized.
    pub fn load(
        silero_vad_path: &Path,
        smart_turn_onnx_path: Option<&Path>,
        threading: &ThreadingConfig,
    ) -> Result<Self> {
        let vad_bytes = read_maybe_gzip(silero_vad_path)?;
        let vad = tinyasr::Vad::from_onnx(&vad_bytes)
            .map_err(|e| anyhow::anyhow!("failed loading Silero VAD: {e}"))?;

        let smart_turn = match smart_turn_onnx_path {
            Some(p) => {
                let s = build_ort_session(p, threading)?;
                info!(path = %p.display(), "loaded Smart Turn ONNX EOT detector");
                Some(Arc::new(Mutex::new(s)))
            }
            None => None,
        };

        info!(path = %silero_vad_path.display(), "loaded Silero VAD turn detector");
        Ok(Self {
            vad: Arc::new(vad),
            smart_turn,
            mel_filters: Arc::new(build_whisper_mel_filterbank()),
        })
    }
}

impl TurnDetector for HybridTurnDetector {
    fn create_session(&self) -> VoxResult<Box<dyn TurnDetectorSession>> {
        Ok(Box::new(HybridTurnSession {
            vad: self.vad.clone(),
            vad_state: tinyasr::VadState::new(),
            smart_turn: self.smart_turn.clone(),
            mel_filters: self.mel_filters.clone(),
        }))
    }
}

struct HybridTurnSession {
    vad: Arc<tinyasr::Vad>,
    vad_state: tinyasr::VadState,
    smart_turn: Option<Arc<Mutex<Session>>>,
    mel_filters: Arc<Vec<Vec<f32>>>,
}

impl TurnDetectorSession for HybridTurnSession {
    fn process_vad(&mut self, samples_16k: &[f32]) -> VoxResult<f32> {
        validate_vad_frame(samples_16k)?;
        let probability = self.vad.chunk(&mut self.vad_state, samples_16k);
        checked_probability("Silero VAD", probability)
    }

    fn evaluate_eot(&mut self, utterance_16k: &[f32]) -> VoxResult<Option<f32>> {
        let Some(session_arc) = &self.smart_turn else {
            return Ok(None);
        };
        if utterance_16k.len() < 1_600 {
            return Ok(None);
        }

        let features = extract_whisper_log_mel(utterance_16k, &self.mel_filters)?;
        let input_val = Value::from_array(features)
            .map_err(|e| VoxError::Internal(format!("smart-turn input value: {e}")))?;

        let mut guard = session_arc
            .lock()
            .map_err(|_| VoxError::Internal("smart-turn mutex poisoned".into()))?;
        let outputs = guard
            .run(ort::inputs! { "input_features" => &input_val })
            .map_err(|e| VoxError::Internal(format!("smart-turn run error: {e}")))?;
        let (_, first_out) = outputs
            .iter()
            .next()
            .ok_or_else(|| VoxError::Internal("smart-turn returned no output tensors".into()))?;
        let (_, probabilities) = first_out
            .try_extract_tensor::<f32>()
            .map_err(|e| VoxError::Internal(format!("smart-turn extract error: {e}")))?;
        smart_turn_probability(probabilities).map(Some)
    }

    fn reset(&mut self) {
        self.vad_state = tinyasr::VadState::new();
    }
}

fn validate_vad_frame(samples: &[f32]) -> VoxResult<()> {
    if samples.len() != VAD_CHUNK {
        return Err(VoxError::BadRequest(format!(
            "Silero VAD requires {VAD_CHUNK} samples per frame"
        )));
    }
    if samples.iter().any(|sample| !sample.is_finite()) {
        return Err(VoxError::BadRequest(
            "Silero VAD received non-finite audio".into(),
        ));
    }
    Ok(())
}

// Smart Turn v3 applies sigmoid inside the ONNX graph.
fn smart_turn_probability(outputs: &[f32]) -> VoxResult<f32> {
    let &[probability] = outputs else {
        return Err(VoxError::Internal(format!(
            "smart-turn expected one probability, received {}",
            outputs.len()
        )));
    };
    checked_probability("smart-turn", probability)
}

fn checked_probability(model: &str, probability: f32) -> VoxResult<f32> {
    if !(0.0..=1.0).contains(&probability) {
        return Err(VoxError::Internal(format!(
            "{model} returned invalid probability {probability}"
        )));
    }
    Ok(probability)
}

/// Compute Whisper-compatible 80x800 log-mel spectrogram for Smart Turn v3.
fn extract_whisper_log_mel(audio: &[f32], mel_filters: &[Vec<f32>]) -> VoxResult<Array3<f32>> {
    let mut padded = pad_or_trim_trailing(audio, SMART_TURN_MAX_SAMPLES);
    normalize_waveform(&mut padded)?;
    let hann = hann_window(N_FFT);

    let mut planner = FftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(N_FFT);
    let mut mel_spec = Array3::<f32>::zeros((1, SMART_TURN_MELS, SMART_TURN_FRAMES));
    let mut fft_buf = vec![Complex::new(0.0_f32, 0.0); N_FFT];
    let mut power = vec![0.0_f32; N_FFT / 2 + 1];
    let mut max_val = f32::NEG_INFINITY;

    for frame in 0..SMART_TURN_FRAMES {
        let start = frame * HOP_LENGTH;
        compute_frame_power(&padded, start, &hann, &*fft, &mut fft_buf, &mut power);
        let frame_max = apply_mel_filters(&power, mel_filters, frame, &mut mel_spec);
        max_val = max_val.max(frame_max);
    }

    normalize_log_mel(&mut mel_spec, max_val);
    Ok(mel_spec)
}

fn pad_or_trim_trailing(audio: &[f32], target_len: usize) -> Vec<f32> {
    let mut padded = vec![0.0_f32; target_len];
    if let Some(tail) = audio
        .len()
        .checked_sub(target_len)
        .and_then(|s| audio.get(s..))
    {
        padded.copy_from_slice(tail);
    } else if let Some(dst) = padded.get_mut(target_len - audio.len()..) {
        dst.copy_from_slice(audio);
    }
    padded
}

// Pipecat normalizes the entire left-padded waveform before Whisper's STFT.
fn normalize_waveform(samples: &mut [f32]) -> VoxResult<()> {
    // Accumulate in f64 so a long, nearly constant signal stays near zero.
    let count = f64::from(usize_to_f32(samples.len()));
    let mean = samples.iter().copied().map(f64::from).sum::<f64>() / count;
    let variance = samples
        .iter()
        .map(|&s| (f64::from(s) - mean).powi(2))
        .sum::<f64>()
        / count;
    let scale = (variance + 1e-7).sqrt();
    if !scale.is_finite() {
        return Err(VoxError::BadRequest(
            "smart-turn received non-finite audio".into(),
        ));
    }
    for sample in samples {
        *sample = ((f64::from(*sample) - mean) / scale)
            .to_f32()
            .ok_or_else(|| VoxError::Internal("smart-turn normalization overflow".into()))?;
    }
    Ok(())
}

fn hann_window(len: usize) -> Vec<f32> {
    let denom = usize_to_f32(len);
    (0..len)
        .map(|i| 0.5 * (1.0 - (2.0 * PI * usize_to_f32(i) / denom).cos()))
        .collect()
}

fn compute_frame_power(
    padded: &[f32],
    start: usize,
    hann: &[f32],
    fft: &dyn rustfft::Fft<f32>,
    fft_buf: &mut [Complex<f32>],
    power: &mut [f32],
) {
    for (i, (slot, &win)) in fft_buf.iter_mut().zip(hann.iter()).enumerate() {
        // Center each window at the hop and reflect at both boundaries.
        let index = (start + i).abs_diff(N_FFT / 2);
        let reflected = index.min(2 * (padded.len() - 1) - index);
        let s = padded.get(reflected).copied().unwrap_or(0.0);
        *slot = Complex::new(s * win, 0.0);
    }
    fft.process(fft_buf);
    for (p, c) in power.iter_mut().zip(fft_buf.iter()) {
        *p = c.norm_sqr();
    }
}

fn apply_mel_filters(
    power: &[f32],
    mel_filters: &[Vec<f32>],
    frame: usize,
    mel_spec: &mut Array3<f32>,
) -> f32 {
    let mut frame_max = f32::NEG_INFINITY;
    for (m, filter) in mel_filters.iter().enumerate() {
        let sum: f32 = filter.iter().zip(power.iter()).map(|(&w, &p)| w * p).sum();
        let log_v = sum.max(1e-10).log10();
        frame_max = frame_max.max(log_v);
        if let Some(cell) = mel_spec.get_mut((0, m, frame)) {
            *cell = log_v;
        }
    }
    frame_max
}

fn normalize_log_mel(mel_spec: &mut Array3<f32>, max_val: f32) {
    let floor = max_val - 8.0;
    for v in mel_spec.iter_mut() {
        *v = ((*v).max(floor) + 4.0) / 4.0;
    }
}

fn build_whisper_mel_filterbank() -> Vec<Vec<f32>> {
    let mel_points = slaney_mel_hz_points();
    let bin_hz = 16_000.0 / usize_to_f32(N_FFT);
    let fft_freqs: Vec<f32> = (0..=N_FFT / 2).map(|i| usize_to_f32(i) * bin_hz).collect();

    mel_points
        .windows(3)
        .map(|tri| build_triangular_filter(tri, &fft_freqs))
        .collect()
}

// Whisper uses the Slaney scale: linear to 1 kHz, logarithmic above.
fn slaney_mel_hz_points() -> Vec<f32> {
    let log_step = 6.4_f32.ln() / 27.0;
    let max_mel = 15.0 + 8.0_f32.ln() / log_step;
    (0..SMART_TURN_MELS + 2)
        .map(|i| {
            let mel = max_mel * usize_to_f32(i) / usize_to_f32(SMART_TURN_MELS + 1);
            if mel <= 15.0 {
                mel * (1000.0 / 15.0)
            } else {
                1000.0 * ((mel - 15.0) * log_step).exp()
            }
        })
        .collect()
}

fn build_triangular_filter(tri: &[f32], fft_freqs: &[f32]) -> Vec<f32> {
    let (Some(&f_left), Some(&f_center), Some(&f_right)) = (tri.first(), tri.get(1), tri.get(2))
    else {
        return vec![0.0; fft_freqs.len()];
    };
    let norm = 2.0 / (f_right - f_left).max(1e-6);
    fft_freqs
        .iter()
        .map(|&f| {
            let val = if f >= f_left && f <= f_center {
                (f - f_left) / (f_center - f_left).max(1e-6)
            } else if f > f_center && f <= f_right {
                (f_right - f) / (f_right - f_center).max(1e-6)
            } else {
                0.0
            };
            val * norm
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vad_rejects_partial_or_multiple_frames_instead_of_reusing_probabilities() {
        assert!(validate_vad_frame(&[0.0; 511]).is_err());
        assert!(validate_vad_frame(&[0.0; 1024]).is_err());
        assert!(validate_vad_frame(&[f32::NAN; 512]).is_err());
        assert!(validate_vad_frame(&[0.0; 512]).is_ok());
    }

    #[test]
    fn smart_turn_requires_one_sigmoid_probability() -> VoxResult<()> {
        assert!(smart_turn_probability(&[]).is_err());
        assert!(smart_turn_probability(&[0.0, 0.5]).is_err());
        for invalid in [f32::NAN, f32::INFINITY, -0.01, 1.1] {
            assert!(smart_turn_probability(&[invalid]).is_err());
        }
        assert!((smart_turn_probability(&[0.75])? - 0.75).abs() < f32::EPSILON);
        Ok(())
    }

    #[test]
    fn smart_turn_features_match_whisper_reference() -> Result<()> {
        let filters = build_whisper_mel_filterbank();
        let audio = vec![0.125_f32; 16_000];
        let mel = extract_whisper_log_mel(&audio, &filters)?;
        assert_eq!(mel.shape(), &[1, 80, 800]);
        assert!(mel.iter().all(|v| v.is_finite()));

        // transformers 4.57.3 WhisperFeatureExtractor(chunk_length=8,
        // do_normalize=True), 7 s of zeros followed by 1 s at 0.125.
        for (band, frame, expected) in [
            (0, 0, 1.387_606),
            (5, 699, 0.850_905),
            (20, 700, 1.096_771),
            (79, 701, 0.174_012),
            (0, 799, 1.810_155),
        ] {
            let actual = mel
                .get((0, band, frame))
                .ok_or_else(|| anyhow::anyhow!("missing feature"))?;
            assert!(
                (actual - expected).abs() < 0.001,
                "band {band} frame {frame}: {actual}"
            );
        }
        Ok(())
    }
}
