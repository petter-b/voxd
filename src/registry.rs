use std::collections::BTreeMap;
use std::sync::Arc;

use anyhow::{Context, Result, ensure};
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
        validate_engine_config(cfg)?;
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

    /// Whether automatic server VAD is available to realtime clients.
    #[must_use]
    pub fn has_turn_detector(&self) -> bool {
        self.turn_detector.is_some()
    }

    /// Create a fresh turn-detection session if a turn detector is configured.
    ///
    /// # Errors
    /// Propagates initialization errors instead of silently disabling turn detection.
    pub fn create_turn_session(&self) -> VoxResult<Option<Box<dyn TurnDetectorSession>>> {
        self.turn_detector
            .as_ref()
            .map(|td| td.create_session())
            .transpose()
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

fn upstream_api_key(name: Option<&str>) -> Result<Option<String>> {
    name.map(|name| {
        let key =
            std::env::var(name).with_context(|| format!("missing upstream API key: {name}"))?;
        ensure!(!key.trim().is_empty(), "empty upstream API key: {name}");
        Ok(key)
    })
    .transpose()
}

fn validate_engine_config(cfg: &Config) -> Result<()> {
    let rt = &cfg.realtime;
    crate::config::validate_turn_tuning(rt.vad_threshold, rt.eot_threshold, rt.silence_ms)?;
    let threads = &cfg.threading;
    ensure!(
        [
            threads.intra_op_threads,
            threads.inter_op_threads,
            threads.tinyasr_threads
        ]
        .into_iter()
        .all(|n| n > 0),
        "thread counts must be positive"
    );
    ensure!(
        cfg.server.max_body_bytes > 0,
        "max_body_bytes must be positive"
    );
    let mut aliases = std::collections::BTreeSet::new();
    for model in &cfg.stt {
        let alias = match model {
            SttModelConfig::Tinyasr { alias, .. } | SttModelConfig::OpenaiHttp { alias, .. } => {
                alias
            }
        };
        register_alias(&mut aliases, alias)?;
    }
    for model in &cfg.tts {
        register_alias(&mut aliases, validated_tts_alias(model)?)?;
    }
    Ok(())
}

fn register_alias<'a>(
    aliases: &mut std::collections::BTreeSet<&'a str>,
    alias: &'a str,
) -> Result<()> {
    ensure!(
        !alias.trim().is_empty() && alias == alias.trim(),
        "model aliases must be nonempty and trimmed"
    );
    ensure!(aliases.insert(alias), "duplicate model alias: {alias}");
    Ok(())
}

fn validated_tts_alias(model: &TtsModelConfig) -> Result<&str> {
    match model {
        TtsModelConfig::Kokoro { alias, .. } => Ok(alias),
        TtsModelConfig::Supertonic {
            alias, total_steps, ..
        } => {
            ensure!(*total_steps > 0, "Supertonic total_steps must be positive");
            Ok(alias)
        }
        TtsModelConfig::OpenaiHttp {
            alias, sample_rate, ..
        } => {
            ensure!(
                crate::audio::SPEECH_SAMPLE_RATES.contains(sample_rate),
                "invalid upstream PCM sample_rate"
            );
            Ok(alias)
        }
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
                let api_key = upstream_api_key(api_key_env.as_deref())?;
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
                let api_key = upstream_api_key(api_key_env.as_deref())?;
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reject_duplicate_aliases_before_loading_model_files() -> Result<()> {
        let mut cfg: Config = toml::from_str(include_str!("../config.example.toml"))?;
        validate_engine_config(&cfg)?;
        cfg.stt.extend_from_within(..);
        let err = EngineRegistry::from_config(&cfg)
            .err()
            .context("accepted duplicate alias")?;
        assert!(
            err.to_string()
                .contains("duplicate model alias: stt-default")
        );
        Ok(())
    }

    #[test]
    fn reject_invalid_turn_tuning() {
        for (vad, eot, silence) in [(f32::NAN, 0.5, 50), (0.5, 1.1, 50), (0.1, 0.1, 0)] {
            assert!(crate::config::validate_turn_tuning(vad, eot, silence).is_err());
        }
    }

    #[test]
    fn upstream_credentials_are_optional_but_never_silently_discarded() -> Result<()> {
        assert!(upstream_api_key(None)?.is_none());
        assert!(upstream_api_key(Some("")).is_err());
        Ok(())
    }
}
