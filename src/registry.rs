use std::collections::BTreeMap;
use std::sync::Arc;

use anyhow::Result;
use serde::Serialize;

use crate::config::{Config, SttModelConfig, TtsModelConfig};
use crate::engines::kokoro::KokoroOnnxEngine;
use crate::engines::supertonic::SupertonicOnnxEngine;
use crate::engines::tinyasr::TinyAsrEngine;
use crate::engines::turn::HybridTurnDetector;
use crate::engines::upstream::OpenAiHttpUpstream;
use crate::error::{VoxError, VoxResult};
use crate::traits::{SttEngine, TtsEngine, TurnDetector, TurnDetectorSession};

/// Semantic model metadata returned by `GET /v1/models`.
#[derive(Debug, Clone, Serialize)]
pub struct ModelDescriptor {
    pub id: String,
    pub object: &'static str,
    pub owned_by: &'static str,
    pub kind: &'static str,
}

#[derive(Default)]
pub struct EngineRegistry {
    stt: BTreeMap<String, Arc<dyn SttEngine>>,
    tts: BTreeMap<String, Arc<dyn TtsEngine>>,
    turn_detector: Option<Arc<dyn TurnDetector>>,
}

impl EngineRegistry {
    /// Construct an [`EngineRegistry`] directly from pre-built engine maps and an optional turn detector.
    #[must_use]
    pub fn from_parts(
        stt: BTreeMap<String, Arc<dyn SttEngine>>,
        tts: BTreeMap<String, Arc<dyn TtsEngine>>,
        turn_detector: Option<Arc<dyn TurnDetector>>,
    ) -> Self {
        Self {
            stt,
            tts,
            turn_detector,
        }
    }

    /// Load and wire all configured STT, TTS, and turn-detection engines from [`Config`].
    ///
    /// # Errors
    /// Returns an error if any configured model file or runtime engine fails to initialize.
    pub fn from_config(cfg: &Config) -> Result<Self> {
        let turn_detector = match &cfg.turn_detector {
            Some(td) => {
                let detector = HybridTurnDetector::load(
                    &td.silero_vad_path,
                    td.smart_turn_onnx_path.as_deref(),
                    &cfg.threading,
                )?;
                Some(Arc::new(detector) as Arc<dyn TurnDetector>)
            }
            None => None,
        };
        let stt = load_stt_models(cfg)?;
        let tts = load_tts_models(cfg)?;
        Ok(Self::from_parts(stt, tts, turn_detector))
    }

    /// Look up an STT engine by semantic alias.
    ///
    /// # Errors
    /// Returns [`VoxError::NotFound`] if the alias is not registered.
    pub fn get_stt(&self, alias: &str) -> VoxResult<Arc<dyn SttEngine>> {
        self.stt
            .get(alias)
            .cloned()
            .ok_or_else(|| VoxError::NotFound(format!("unknown STT model alias: {alias}")))
    }

    /// Look up a TTS engine by semantic alias.
    ///
    /// # Errors
    /// Returns [`VoxError::NotFound`] if the alias is not registered.
    pub fn get_tts(&self, alias: &str) -> VoxResult<Arc<dyn TtsEngine>> {
        self.tts
            .get(alias)
            .cloned()
            .ok_or_else(|| VoxError::NotFound(format!("unknown TTS model alias: {alias}")))
    }

    /// Create a fresh turn-detection session if a turn detector is configured.
    #[must_use]
    pub fn create_turn_session(&self) -> Option<Box<dyn TurnDetectorSession>> {
        self.turn_detector
            .as_ref()
            .and_then(|td| td.create_session().ok())
    }

    #[must_use]
    pub fn is_ready(&self) -> bool {
        !self.stt.is_empty() || !self.tts.is_empty()
    }

    #[must_use]
    pub fn list_models(&self) -> Vec<ModelDescriptor> {
        let mut out = Vec::with_capacity(self.stt.len() + self.tts.len());
        for alias in self.stt.keys() {
            out.push(ModelDescriptor {
                id: alias.clone(),
                object: "model",
                owned_by: "voxd",
                kind: "stt",
            });
        }
        for alias in self.tts.keys() {
            out.push(ModelDescriptor {
                id: alias.clone(),
                object: "model",
                owned_by: "voxd",
                kind: "tts",
            });
        }
        out
    }
}

fn load_stt_models(cfg: &Config) -> Result<BTreeMap<String, Arc<dyn SttEngine>>> {
    let mut map: BTreeMap<String, Arc<dyn SttEngine>> = BTreeMap::new();
    for stt in &cfg.stt {
        match stt {
            SttModelConfig::Tinyasr {
                alias,
                vad_path,
                lid_path,
                default_language,
                beam,
                packs,
            } => {
                let engine = TinyAsrEngine::load(
                    alias.clone(),
                    packs,
                    vad_path,
                    lid_path.as_deref(),
                    default_language.clone(),
                    *beam,
                    cfg.threading.tinyasr_threads,
                )?;
                map.insert(alias.clone(), Arc::new(engine));
            }
            SttModelConfig::OpenaiHttp {
                alias,
                base_url,
                upstream_model,
                api_key_env,
            } => {
                let api_key = api_key_env.as_ref().and_then(|k| std::env::var(k).ok());
                let engine = OpenAiHttpUpstream::new(
                    alias.clone(),
                    base_url,
                    upstream_model.clone(),
                    api_key,
                    16_000,
                );
                map.insert(alias.clone(), Arc::new(engine));
            }
        }
    }
    Ok(map)
}

fn load_tts_models(cfg: &Config) -> Result<BTreeMap<String, Arc<dyn TtsEngine>>> {
    let mut map: BTreeMap<String, Arc<dyn TtsEngine>> = BTreeMap::new();
    for tts in &cfg.tts {
        match tts {
            TtsModelConfig::Kokoro {
                alias,
                model_path,
                tokenizer_path,
                voices_dir,
                default_voice,
                espeak_bin,
            } => {
                let engine = KokoroOnnxEngine::load(
                    alias.clone(),
                    model_path,
                    tokenizer_path,
                    voices_dir,
                    default_voice.clone(),
                    espeak_bin.clone(),
                    &cfg.threading,
                )?;
                map.insert(alias.clone(), Arc::new(engine));
            }
            TtsModelConfig::Supertonic {
                alias,
                onnx_dir,
                voices_dir,
                default_voice,
                default_language,
                total_steps,
            } => {
                let engine = SupertonicOnnxEngine::load(
                    alias.clone(),
                    onnx_dir,
                    voices_dir,
                    default_voice.clone(),
                    default_language.clone(),
                    *total_steps,
                    &cfg.threading,
                )?;
                map.insert(alias.clone(), Arc::new(engine));
            }
            TtsModelConfig::OpenaiHttp {
                alias,
                base_url,
                upstream_model,
                api_key_env,
                sample_rate,
            } => {
                let api_key = api_key_env.as_ref().and_then(|k| std::env::var(k).ok());
                let engine = OpenAiHttpUpstream::new(
                    alias.clone(),
                    base_url,
                    upstream_model.clone(),
                    api_key,
                    *sample_rate,
                );
                map.insert(alias.clone(), Arc::new(engine));
            }
        }
    }
    Ok(map)
}
