use std::collections::BTreeMap;
use std::sync::Arc;

use serde::Serialize;

use crate::error::{VoxError, VoxResult};
use crate::traits::{SttEngine, TtsEngine, TurnDetector};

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
    pub fn new() -> Self {
        Self::default()
    }

    pub fn register_stt(&mut self, alias: impl Into<String>, engine: Arc<dyn SttEngine>) {
        self.stt.insert(alias.into(), engine);
    }

    pub fn register_tts(&mut self, alias: impl Into<String>, engine: Arc<dyn TtsEngine>) {
        self.tts.insert(alias.into(), engine);
    }

    pub fn set_turn_detector(&mut self, detector: Arc<dyn TurnDetector>) {
        self.turn_detector = Some(detector);
    }

    pub fn get_stt(&self, alias: &str) -> VoxResult<Arc<dyn SttEngine>> {
        self.stt
            .get(alias)
            .cloned()
            .ok_or_else(|| VoxError::NotFound(format!("unknown STT model alias: {alias}")))
    }

    pub fn get_tts(&self, alias: &str) -> VoxResult<Arc<dyn TtsEngine>> {
        self.tts
            .get(alias)
            .cloned()
            .ok_or_else(|| VoxError::NotFound(format!("unknown TTS model alias: {alias}")))
    }

    pub fn turn_detector(&self) -> Option<Arc<dyn TurnDetector>> {
        self.turn_detector.clone()
    }

    pub fn is_ready(&self) -> bool {
        !self.stt.is_empty() || !self.tts.is_empty()
    }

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
