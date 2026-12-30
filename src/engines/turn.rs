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

        while self.pending.len().saturating_sub(processed) >= VAD_CHUNK {
            let chunk = &self.pending[processed..processed + VAD_CHUNK];
            let p = self.vad.chunk(&mut self.vad_state, chunk);
            if processed == 0 {
                max_prob = p;
            } else {
                max_prob = max_prob.max(p);
            }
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
        let (_, logits) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| VoxError::Internal(format!("smart-turn extract error: {e}")))?;
        let raw = logits.first().copied().unwrap_or(0.0);
        // Smart Turn v3 outputs a probability or logit depending on export; if outside [0,1], apply sigmoid.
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
/// Takes the trailing 8 seconds (128,000 samples) and left-pads with zeros if shorter.
fn extract_whisper_log_mel(audio: &[f32], mel_filters: &[Vec<f32>]) -> Array3<f32> {
    let mut padded = vec![0.0_f32; SMART_TURN_MAX_SAMPLES];
    if audio.len() >= SMART_TURN_MAX_SAMPLES {
        padded.copy_from_slice(&audio[audio.len() - SMART_TURN_MAX_SAMPLES..]);
    } else {
        let offset = SMART_TURN_MAX_SAMPLES - audio.len();
        padded[offset..].copy_from_slice(audio);
    }

    let hann: Vec<f32> = (0..N_FFT)
        .map(|i| 0.5 * (1.0 - (2.0 * PI * i as f32 / N_FFT as f32).cos()))
        .collect();

    let mut planner = FftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(N_FFT);
    let n_bins = N_FFT / 2 + 1;

    let mut mel_spec = Array3::<f32>::zeros((1, SMART_TURN_MELS, SMART_TURN_FRAMES));
    let mut fft_buf = vec![Complex::new(0.0_f32, 0.0); N_FFT];
    let mut power = vec![0.0_f32; n_bins];
    let mut max_val = f32::NEG_INFINITY;

    for frame in 0..SMART_TURN_FRAMES {
        let start = frame * HOP_LENGTH;
        for i in 0..N_FFT {
            let s = padded.get(start + i).copied().unwrap_or(0.0);
            fft_buf[i] = Complex::new(s * hann[i], 0.0);
        }
        fft.process(&mut fft_buf);
        for k in 0..n_bins {
            power[k] = fft_buf[k].norm_sqr();
        }
        for (m, filter) in mel_filters.iter().enumerate() {
            let mut sum = 0.0_f32;
            for (k, &w) in filter.iter().enumerate() {
                sum += w * power[k];
            }
            let log_v = sum.max(1e-10).log10();
            if log_v > max_val {
                max_val = log_v;
            }
            mel_spec[[0, m, frame]] = log_v;
        }
    }

    let floor = max_val - 8.0;
    for v in mel_spec.iter_mut() {
        *v = ((*v).max(floor) + 4.0) / 4.0;
    }
    mel_spec
}

fn build_whisper_mel_filterbank(n_mels: usize, n_fft: usize, sample_rate: u32) -> Vec<Vec<f32>> {
    let n_bins = n_fft / 2 + 1;
    let hz_to_mel = |hz: f32| 2595.0 * (1.0 + hz / 700.0).log10();
    let mel_to_hz = |mel: f32| 700.0 * (10.0_f32.powf(mel / 2595.0) - 1.0);

    let min_mel = hz_to_mel(0.0);
    let max_mel = hz_to_mel(sample_rate as f32 / 2.0);
    let mel_points: Vec<f32> = (0..n_mels + 2)
        .map(|i| mel_to_hz(min_mel + (max_mel - min_mel) * i as f32 / (n_mels + 1) as f32))
        .collect();

    let fft_freqs: Vec<f32> = (0..n_bins)
        .map(|i| i as f32 * (sample_rate as f32 / n_fft as f32))
        .collect();

    let mut filters = vec![vec![0.0_f32; n_bins]; n_mels];
    for m in 0..n_mels {
        let f_left = mel_points[m];
        let f_center = mel_points[m + 1];
        let f_right = mel_points[m + 2];
        let norm = 2.0 / (f_right - f_left).max(1e-6);
        for (k, &f) in fft_freqs.iter().enumerate() {
            let val = if f >= f_left && f <= f_center {
                (f - f_left) / (f_center - f_left).max(1e-6)
            } else if f > f_center && f <= f_right {
                (f_right - f) / (f_right - f_center).max(1e-6)
            } else {
                0.0
            };
            filters[m][k] = val * norm;
        }
    }
    filters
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
