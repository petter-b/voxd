use std::f32::consts::PI;
use std::path::Path;
use std::sync::{Arc, Mutex};

use anyhow::Result;
use ndarray::Array3;
use ort::session::Session;
use ort::value::Value;
use rustfft::FftPlanner;
use rustfft::num_complex::Complex;
use tracing::info;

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

/// Combines pure-Rust Silero VAD (`tinyasr::Vad`) for frame-level speech detection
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
            mel_filters: Arc::new(build_whisper_mel_filterbank(SMART_TURN_MELS, N_FFT, 16_000)),
        })
    }
}

impl TurnDetector for HybridTurnDetector {
    fn create_session(&self) -> VoxResult<Box<dyn TurnDetectorSession>> {
        Ok(Box::new(HybridTurnSession {
            vad: self.vad.clone(),
            vad_state: tinyasr::VadState::new(),
            pending: Vec::with_capacity(VAD_CHUNK * 2),
            last_prob: 0.0,
            smart_turn: self.smart_turn.clone(),
            mel_filters: self.mel_filters.clone(),
        }))
    }
}

struct HybridTurnSession {
    vad: Arc<tinyasr::Vad>,
    vad_state: tinyasr::VadState,
    pending: Vec<f32>,
    last_prob: f32,
    smart_turn: Option<Arc<Mutex<Session>>>,
    mel_filters: Arc<Vec<Vec<f32>>>,
}

impl TurnDetectorSession for HybridTurnSession {
    fn process_vad(&mut self, samples_16k: &[f32]) -> VoxResult<f32> {
        self.pending.extend_from_slice(samples_16k);
        let mut max_prob = self.last_prob;
        let mut processed = 0;

        while let Some(chunk) = self.pending.get(processed..processed + VAD_CHUNK) {
            let p = self.vad.chunk(&mut self.vad_state, chunk);
            max_prob = if processed == 0 { p } else { max_prob.max(p) };
            self.last_prob = p;
            processed += VAD_CHUNK;
        }
        if processed > 0 {
            self.pending.drain(..processed);
        }
        Ok(max_prob)
    }

    fn evaluate_eot(&mut self, utterance_16k: &[f32]) -> VoxResult<Option<f32>> {
        let Some(session_arc) = &self.smart_turn else {
            return Ok(None);
        };
        if utterance_16k.len() < 1_600 {
            return Ok(None);
        }

        let features = extract_whisper_log_mel(utterance_16k, &self.mel_filters);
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
        let (_, logits) = first_out
            .try_extract_tensor::<f32>()
            .map_err(|e| VoxError::Internal(format!("smart-turn extract error: {e}")))?;
        let raw = logits.first().copied().unwrap_or(0.0);
        let prob = if (0.0..=1.0).contains(&raw) {
            raw
        } else {
            1.0 / (1.0 + (-raw).exp())
        };
        Ok(Some(prob))
    }

    fn reset(&mut self) {
        self.vad_state = tinyasr::VadState::new();
        self.pending.clear();
        self.last_prob = 0.0;
    }
}

/// Compute Whisper-compatible 80x800 log-mel spectrogram for Smart Turn v3.
fn extract_whisper_log_mel(audio: &[f32], mel_filters: &[Vec<f32>]) -> Array3<f32> {
    let padded = pad_or_trim_trailing(audio, SMART_TURN_MAX_SAMPLES);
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
    mel_spec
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
        let s = padded.get(start + i).copied().unwrap_or(0.0);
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

fn build_whisper_mel_filterbank(n_mels: usize, n_fft: usize, sample_rate: u32) -> Vec<Vec<f32>> {
    let n_bins = n_fft / 2 + 1;
    let mel_points = mel_hz_points(n_mels, sample_rate);
    let sr_f32 = u32_to_f32(sample_rate);
    let fft_f32 = usize_to_f32(n_fft);
    let fft_freqs: Vec<f32> = (0..n_bins)
        .map(|i| usize_to_f32(i) * (sr_f32 / fft_f32))
        .collect();

    mel_points
        .windows(3)
        .map(|tri| build_triangular_filter(tri, &fft_freqs))
        .collect()
}

fn mel_hz_points(n_mels: usize, sample_rate: u32) -> Vec<f32> {
    let hz_to_mel = |hz: f32| 2595.0 * (1.0 + hz / 700.0).log10();
    let mel_to_hz = |mel: f32| 700.0 * (10.0_f32.powf(mel / 2595.0) - 1.0);
    let min_mel = hz_to_mel(0.0);
    let max_mel = hz_to_mel(u32_to_f32(sample_rate) / 2.0);
    let steps = usize_to_f32(n_mels + 1);
    (0..n_mels + 2)
        .map(|i| mel_to_hz(min_mel + (max_mel - min_mel) * usize_to_f32(i) / steps))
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

#[allow(clippy::cast_precision_loss)]
fn usize_to_f32(v: usize) -> f32 {
    v as f32
}

#[allow(clippy::cast_precision_loss)]
fn u32_to_f32(v: u32) -> f32 {
    v as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn whisper_log_mel_has_expected_shape() {
        let filters = build_whisper_mel_filterbank(SMART_TURN_MELS, N_FFT, 16_000);
        let audio = vec![0.1_f32; 16_000];
        let mel = extract_whisper_log_mel(&audio, &filters);
        assert_eq!(mel.shape(), &[1, 80, 800]);
        assert!(mel.iter().all(|v| v.is_finite()));
    }
}
