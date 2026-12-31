use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::{bad_request, new_id};
use crate::config::{RealtimeConfig, validate_turn_tuning};
use crate::error::VoxResult;
use crate::registry::EngineRegistry;
use crate::traits::{SynthesizeRequest, TranscribeOptions};

pub(super) const WIRE_RATE: u32 = 24_000;

#[derive(Clone, Serialize)]
pub(super) struct SessionConfig {
    id: String,
    pub stt_model: String,
    pub tts_model: String,
    voice: String,
    speed: f32,
    language: Option<String>,
    prompt: Option<String>,
    pub input_sample_rate: u32,
    pub vad_threshold: f32,
    pub eot_threshold: f32,
    pub silence_ms: u32,
    #[serde(skip)]
    pub automatic: bool,
    #[serde(skip)]
    pub interrupt_response: bool,
    #[serde(skip)]
    pub nested_audio: bool,
}

#[derive(Default, Deserialize)]
#[serde(default)]
pub(super) struct SessionPatch {
    stt_model: Option<String>,
    tts_model: Option<String>,
    voice: Option<String>,
    speed: Option<f32>,
    language: Option<String>,
    input_sample_rate: Option<u32>,
    vad_threshold: Option<f32>,
    eot_threshold: Option<f32>,
    silence_ms: Option<u32>,
    input_audio_transcription: Option<Transcription>,
    turn_detection: TurnPatch,
    input_audio_format: Option<String>,
    output_audio_format: Option<String>,
    audio: Option<AudioPatch>,
}

#[derive(Default, Deserialize)]
#[serde(default)]
struct AudioPatch {
    input: AudioInput,
    output: AudioOutput,
}

#[derive(Default, Deserialize)]
#[serde(default)]
struct AudioInput {
    format: Option<PcmFormat>,
    transcription: Option<Transcription>,
    turn_detection: TurnPatch,
}

#[derive(Default, Deserialize)]
struct AudioOutput {
    format: Option<PcmFormat>,
    voice: Option<String>,
    speed: Option<f32>,
}

#[derive(Deserialize)]
struct PcmFormat {
    r#type: String,
    rate: Option<u32>,
}

#[derive(Default, Deserialize)]
struct Transcription {
    model: Option<String>,
    language: Option<String>,
    prompt: Option<String>,
}

#[derive(Default, Deserialize)]
#[serde(untagged)]
enum TurnPatch {
    Enabled {
        r#type: Option<String>,
        threshold: Option<f32>,
        silence_duration_ms: Option<u32>,
        interrupt_response: Option<bool>,
    },
    Disabled(()),
    #[default]
    #[serde(skip)]
    Unchanged,
}

#[derive(Default, Deserialize)]
pub(super) struct ResponseParams {
    text: Option<String>,
    voice: Option<String>,
    pub model: Option<String>,
    language: Option<String>,
    speed: Option<f32>,
    #[serde(default)]
    audio: AudioPatch,
}

impl SessionConfig {
    pub fn new(defaults: &RealtimeConfig) -> Self {
        Self {
            id: new_id("sess"),
            stt_model: defaults.default_stt_model.clone(),
            tts_model: defaults.default_tts_model.clone(),
            voice: defaults.default_tts_voice.clone(),
            language: None,
            prompt: None,
            speed: 1.0,
            input_sample_rate: WIRE_RATE,
            vad_threshold: defaults.vad_threshold,
            eot_threshold: defaults.eot_threshold,
            silence_ms: defaults.silence_ms,
            interrupt_response: true,
            automatic: true,
            nested_audio: false,
        }
    }

    pub fn snapshot(&self, registry: &EngineRegistry) -> Value {
        let mut session = json!(self);
        let turn = (self.automatic && registry.has_turn_detector()).then(|| {
            json!({
                "type":"server_vad", "threshold":self.vad_threshold,
                "silence_duration_ms":self.silence_ms, "interrupt_response":self.interrupt_response,
                "create_response":false
            })
        });
        let engine_eou = self.automatic
            && registry
                .get_stt(&self.stt_model)
                .is_ok_and(|engine| engine.supports_eou());
        let transcription =
            json!({"model":self.stt_model,"language":self.language,"prompt":self.prompt});
        if let Value::Object(fields) = &mut session {
            fields.insert("type".into(), json!("realtime"));
            fields.insert("object".into(), json!("realtime.session"));
            fields.insert("audio".into(),json!({
                "input": {"format":{"type":"audio/pcm","rate":self.input_sample_rate},
                          "turn_detection":turn,"transcription":transcription},
                "output":{"format":{"type":"audio/pcm","rate":WIRE_RATE},"voice":self.voice,"speed":self.speed}
            }));
            fields.insert("engine_eou".into(), json!(engine_eou));
            fields.insert("turn_detection".into(), json!(turn));
            fields.insert("input_audio_transcription".into(), transcription);
        }
        session
    }

    pub fn input_changed(&self, next: &Self) -> bool {
        self.stt_model != next.stt_model
            || self.language != next.language
            || self.prompt != next.prompt
            || self.input_sample_rate != next.input_sample_rate
            || self.automatic != next.automatic
    }

    pub fn transcription_options(&self) -> TranscribeOptions {
        TranscribeOptions {
            language: self.language.clone(),
            prompt: self.prompt.clone(),
            verbose: false,
        }
    }

    pub fn synthesis_request(
        &self,
        params: ResponseParams,
        latest: Option<&str>,
    ) -> VoxResult<SynthesizeRequest> {
        let output = params.audio.output;
        validate_output_format(output.format.as_ref())?;
        let req = SynthesizeRequest {
            text: params
                .text
                .or_else(|| latest.map(str::to_owned))
                .unwrap_or_default(),
            voice: Some(
                output
                    .voice
                    .or(params.voice)
                    .unwrap_or_else(|| self.voice.clone()),
            ),
            language: params.language.or_else(|| self.language.clone()),
            speed: output.speed.or(params.speed).unwrap_or(self.speed),
        };
        if req.voice.as_ref().is_some_and(|v| v.trim().is_empty()) {
            return Err(bad_request("voice must not be blank"));
        }
        req.validate()?;
        Ok(req)
    }

    /// Validate the whole update before installing it; a rejected patch changes nothing.
    pub fn patched(&self, patch: SessionPatch, registry: &EngineRegistry) -> VoxResult<Self> {
        let mut next = self.clone();
        validate_legacy_format(patch.input_audio_format)?;
        validate_legacy_format(patch.output_audio_format)?;
        next.nested_audio |= patch.audio.is_some();
        let AudioPatch { input, output } = patch.audio.unwrap_or_default();
        validate_output_format(output.format.as_ref())?;
        next.input_sample_rate = pcm_rate(input.format.as_ref())?
            .or(patch.input_sample_rate)
            .unwrap_or(self.input_sample_rate);
        next.vad_threshold = patch.vad_threshold.unwrap_or(self.vad_threshold);
        next.eot_threshold = patch.eot_threshold.unwrap_or(self.eot_threshold);
        next.silence_ms = patch.silence_ms.unwrap_or(self.silence_ms);
        next.apply_turn_detection(patch.turn_detection, registry)?;
        next.apply_turn_detection(input.turn_detection, registry)?;
        let stt = input
            .transcription
            .or(patch.input_audio_transcription)
            .unwrap_or_default();
        next.set_models(registry, stt.model.or(patch.stt_model), patch.tts_model)?;
        if let Some(lang) = stt.language.or(patch.language) {
            next.language = (!lang.trim().is_empty()).then_some(lang);
        }
        next.prompt = stt.prompt.or(next.prompt);
        next.voice = output.voice.or(patch.voice).unwrap_or(next.voice);
        next.speed = output.speed.or(patch.speed).unwrap_or(next.speed);
        next.validate()?;
        Ok(next)
    }

    fn set_models(
        &mut self,
        registry: &EngineRegistry,
        stt: Option<String>,
        tts: Option<String>,
    ) -> VoxResult<()> {
        if let Some(model) = stt {
            registry.get_stt(&model)?;
            self.stt_model = model;
        }
        if let Some(model) = tts {
            registry.get_tts(&model)?;
            self.tts_model = model;
        }
        Ok(())
    }

    fn apply_turn_detection(
        &mut self,
        turn: TurnPatch,
        registry: &EngineRegistry,
    ) -> VoxResult<()> {
        match turn {
            TurnPatch::Unchanged => (),
            TurnPatch::Disabled(()) => self.automatic = false,
            TurnPatch::Enabled {
                r#type,
                threshold,
                silence_duration_ms,
                interrupt_response,
            } => {
                if !matches!(
                    r#type.as_deref(),
                    None | Some("server_vad" | "semantic_vad")
                ) {
                    return Err(bad_request("unsupported turn_detection type"));
                }
                if !registry.has_turn_detector() {
                    return Err(bad_request(
                        "turn_detection requires a configured turn detector",
                    ));
                }
                self.automatic = true;
                self.vad_threshold = threshold.unwrap_or(self.vad_threshold);
                self.silence_ms = silence_duration_ms.unwrap_or(self.silence_ms);
                self.interrupt_response = interrupt_response.unwrap_or(self.interrupt_response);
            }
        }
        Ok(())
    }

    fn validate(&self) -> VoxResult<()> {
        if !(8_000..=48_000).contains(&self.input_sample_rate) {
            return Err(bad_request("input_sample_rate must be 8000..=48000 Hz"));
        }
        if self.voice.trim().is_empty() {
            return Err(bad_request("voice must not be blank"));
        }
        if self
            .prompt
            .as_ref()
            .is_some_and(|p| p.chars().count() > 4096)
        {
            return Err(bad_request("transcription prompt exceeds 4096 characters"));
        }
        validate_turn_tuning(self.vad_threshold, self.eot_threshold, self.silence_ms)?;
        crate::traits::validate_speed(self.speed)
    }
}

fn validate_legacy_format(format: Option<String>) -> VoxResult<()> {
    if format.is_some_and(|s| s != "pcm16") {
        return Err(bad_request("realtime audio requires pcm16"));
    }
    Ok(())
}

fn pcm_rate(format: Option<&PcmFormat>) -> VoxResult<Option<u32>> {
    let Some(format) = format else {
        return Ok(None);
    };
    if format.r#type != "audio/pcm" {
        return Err(bad_request("realtime audio requires audio/pcm"));
    }
    Ok(Some(format.rate.unwrap_or(WIRE_RATE)))
}

fn validate_output_format(format: Option<&PcmFormat>) -> VoxResult<()> {
    if pcm_rate(format)?.is_some_and(|rate| rate != WIRE_RATE) {
        return Err(bad_request("output audio requires 24000 Hz"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    struct ConfiguredDetector;

    impl crate::traits::TurnDetector for ConfiguredDetector {
        fn create_session(&self) -> VoxResult<Box<dyn crate::traits::TurnDetectorSession>> {
            Err(crate::error::VoxError::Internal(
                "detector initialization failed".into(),
            ))
        }
    }

    #[test]
    fn unavailable_detector_is_not_advertised_or_silently_enabled() -> anyhow::Result<()> {
        let config = SessionConfig::new(&RealtimeConfig::default());
        let registry = EngineRegistry::default();
        let snapshot = config.snapshot(&registry);
        assert_eq!(
            snapshot.pointer("/audio/input/turn_detection"),
            Some(&Value::Null)
        );
        assert_eq!(snapshot.get("turn_detection"), Some(&Value::Null));
        let patch = serde_json::from_value(json!({"turn_detection":{"type":"server_vad"}}))?;
        assert!(config.patched(patch, &registry).is_err());
        Ok(())
    }

    #[test]
    fn session_updates_support_manual_commit_and_legacy_turn_detection() -> anyhow::Result<()> {
        let config = SessionConfig::new(&RealtimeConfig::default());
        let registry = EngineRegistry::from_parts(
            std::collections::BTreeMap::new(),
            std::collections::BTreeMap::new(),
            Some(std::sync::Arc::new(ConfiguredDetector)),
        );
        assert!(super::super::AudioInput::new(&registry).is_err());
        let patch = serde_json::from_value(json!({"audio":{"input":{"turn_detection":null}}}))?;
        let manual = config.patched(patch, &registry)?;
        assert!(!manual.automatic);
        let legacy = serde_json::from_value(
            json!({"turn_detection":{"type":"server_vad","silence_duration_ms":99,"interrupt_response":false},"input_audio_transcription":{"language":"sv"}}),
        )?;
        let enabled = manual.patched(legacy, &registry)?;
        assert!(enabled.automatic);
        assert_eq!(enabled.silence_ms, 99);
        assert!(!enabled.interrupt_response);
        assert_eq!(
            enabled.transcription_options().language.as_deref(),
            Some("sv")
        );
        Ok(())
    }

    #[test]
    fn invalid_session_updates_fail_before_installation() -> anyhow::Result<()> {
        let config = SessionConfig::new(&RealtimeConfig::default());
        let registry = EngineRegistry::default();
        for invalid in [
            json!({"input_sample_rate":0}),
            json!({"eot_threshold":-1}),
            json!({"silence_ms":60001}),
            json!({"audio":{"input":{"transcription":{"prompt":"x".repeat(4097)}}}}),
            json!({"tts_model":"missing"}),
            json!({"audio":{"input":{"turn_detection":{"threshold":2}}}}),
            json!({"audio":{"output":{"speed":5}}}),
            json!({"input_audio_format":"g711_ulaw"}),
        ] {
            let patch = serde_json::from_value(invalid)?;
            assert!(config.patched(patch, &registry).is_err());
        }
        Ok(())
    }
}
