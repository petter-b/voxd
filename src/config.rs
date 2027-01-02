use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Config {
    #[serde(default)]
    pub server: ServerConfig,
    #[serde(default)]
    pub threading: ThreadingConfig,
    #[serde(default)]
    pub realtime: RealtimeConfig,
    #[serde(default)]
    pub turn_detector: Option<TurnDetectorConfig>,
    #[serde(default)]
    pub stt: Vec<SttModelConfig>,
    #[serde(default)]
    pub tts: Vec<TtsModelConfig>,
}

impl Config {
    /// Load and parse a TOML configuration file from disk.
    ///
    /// # Errors
    /// Returns an error if the file cannot be read or fails TOML deserialization.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let raw = std::fs::read_to_string(path.as_ref())
            .with_context(|| format!("failed to read config {}", path.as_ref().display()))?;
        toml::from_str(&raw)
            .with_context(|| format!("failed to parse TOML config {}", path.as_ref().display()))
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ServerConfig {
    #[serde(default = "default_bind")]
    pub bind: String,
    #[serde(default = "default_max_body_bytes")]
    pub max_body_bytes: usize,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            bind: default_bind(),
            max_body_bytes: default_max_body_bytes(),
        }
    }
}

fn default_bind() -> String {
    "0.0.0.0:8000".to_string()
}

fn default_max_body_bytes() -> usize {
    25 * 1024 * 1024
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ThreadingConfig {
    #[serde(default = "default_intra_op_threads")]
    pub intra_op_threads: usize,
    #[serde(default = "default_inter_op_threads")]
    pub inter_op_threads: usize,
    #[serde(default = "default_intra_op_threads")]
    pub tinyasr_threads: usize,
    #[serde(default = "default_ort_spin_control")]
    pub ort_spin_control: bool,
}

impl Default for ThreadingConfig {
    fn default() -> Self {
        Self {
            intra_op_threads: default_intra_op_threads(),
            inter_op_threads: default_inter_op_threads(),
            tinyasr_threads: default_intra_op_threads(),
            ort_spin_control: default_ort_spin_control(),
        }
    }
}

fn default_intra_op_threads() -> usize {
    2
}

fn default_inter_op_threads() -> usize {
    1
}

fn default_ort_spin_control() -> bool {
    true
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RealtimeConfig {
    #[serde(default = "default_stt_alias")]
    pub default_stt_model: String,
    #[serde(default = "default_tts_alias")]
    pub default_tts_model: String,
    #[serde(default = "default_tts_voice")]
    pub default_tts_voice: String,
    #[serde(default = "default_vad_threshold")]
    pub vad_threshold: f32,
    #[serde(default = "default_eot_threshold")]
    pub eot_threshold: f32,
    #[serde(default = "default_silence_ms")]
    pub silence_ms: u32,
}

impl Default for RealtimeConfig {
    fn default() -> Self {
        Self {
            default_stt_model: default_stt_alias(),
            default_tts_model: default_tts_alias(),
            default_tts_voice: default_tts_voice(),
            vad_threshold: default_vad_threshold(),
            eot_threshold: default_eot_threshold(),
            silence_ms: default_silence_ms(),
        }
    }
}

fn default_stt_alias() -> String {
    "stt-default".to_string()
}

fn default_tts_alias() -> String {
    "tts-default".to_string()
}

fn default_tts_voice() -> String {
    "af_heart".to_string()
}

fn default_vad_threshold() -> f32 {
    0.5
}

fn default_eot_threshold() -> f32 {
    0.5
}

fn default_silence_ms() -> u32 {
    600
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TurnDetectorConfig {
    pub silero_vad_path: PathBuf,
    #[serde(default)]
    pub smart_turn_onnx_path: Option<PathBuf>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SttModelConfig {
    Tinyasr {
        alias: String,
        vad_path: PathBuf,
        #[serde(default)]
        lid_path: Option<PathBuf>,
        #[serde(default = "default_en_lang")]
        default_language: String,
        #[serde(default = "default_beam")]
        beam: usize,
        packs: Vec<PathBuf>,
    },
    OpenaiHttp {
        alias: String,
        base_url: String,
        upstream_model: String,
        #[serde(default)]
        api_key_env: Option<String>,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum TtsModelConfig {
    Kokoro {
        alias: String,
        model_path: PathBuf,
        tokenizer_path: PathBuf,
        voices_dir: PathBuf,
        #[serde(default = "default_tts_voice")]
        default_voice: String,
        #[serde(default = "default_espeak_bin")]
        espeak_bin: String,
    },
    Supertonic {
        alias: String,
        onnx_dir: PathBuf,
        voices_dir: PathBuf,
        #[serde(default = "default_supertonic_voice")]
        default_voice: String,
        #[serde(default = "default_en_lang")]
        default_language: String,
        #[serde(default = "default_supertonic_steps")]
        total_steps: usize,
    },
    OpenaiHttp {
        alias: String,
        base_url: String,
        upstream_model: String,
        #[serde(default)]
        api_key_env: Option<String>,
        #[serde(default = "default_pcm_sample_rate")]
        sample_rate: u32,
    },
}

fn default_en_lang() -> String {
    "en".to_string()
}

fn default_beam() -> usize {
    4
}

fn default_espeak_bin() -> String {
    "espeak-ng".to_string()
}

fn default_supertonic_voice() -> String {
    "F1".to_string()
}

fn default_supertonic_steps() -> usize {
    8
}

fn default_pcm_sample_rate() -> u32 {
    24_000
}

/// Check both static and per-session turn detection settings.
///
/// # Errors
/// Rejects invalid probabilities or silence windows beyond one minute.
pub fn validate_turn_tuning(vad: f32, eot: f32, silence_ms: u32) -> crate::error::VoxResult<()> {
    if !(0.0..=1.0).contains(&vad) || !(0.0..=1.0).contains(&eot) {
        return Err(crate::error::VoxError::BadRequest(
            "vad_threshold and eot_threshold must be probabilities in [0, 1]".into(),
        ));
    }
    if !(1..=60_000).contains(&silence_ms) {
        return Err(crate::error::VoxError::BadRequest(
            "silence_ms must be between 1 and 60000".into(),
        ));
    }
    Ok(())
}
