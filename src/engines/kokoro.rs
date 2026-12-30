use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::process::Command;
use std::sync::{Arc, Mutex};

use anyhow::{Context, Result, bail};
use async_trait::async_trait;
use ndarray::{Array1, Array2};
use ort::session::Session;
use ort::value::Value;
use serde::Deserialize;
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;
use tracing::info;

use crate::audio::split_text_chunks;
use crate::config::ThreadingConfig;
use crate::engines::build_ort_session;
use crate::error::{VoxError, VoxResult};
use crate::traits::{AudioChunk, AudioChunkStream, SynthesizeRequest, TtsEngine};

const KOKORO_SAMPLE_RATE: u32 = 24_000;
const STYLE_DIM: usize = 256;
const MAX_PHONEME_TOKENS: usize = 510;

#[derive(Deserialize)]
struct KokoroTokenizer {
    model: KokoroTokenizerModel,
}

#[derive(Deserialize)]
struct KokoroTokenizerModel {
    vocab: HashMap<String, i64>,
}

/// Kokoro-82M v1.0 ONNX TTS engine (24 kHz mono, natural English prosody).
pub struct KokoroOnnxEngine {
    alias: String,
    vocab: HashMap<char, i64>,
    voices: BTreeMap<String, Vec<f32>>,
    default_voice: String,
    espeak_bin: String,
    session: Arc<Mutex<Session>>,
}

impl KokoroOnnxEngine {
    pub fn load(
        alias: String,
        model_path: &Path,
        tokenizer_path: &Path,
        voices_dir: &Path,
        default_voice: String,
        espeak_bin: String,
        threading: &ThreadingConfig,
    ) -> Result<Self> {
        let tok: KokoroTokenizer = serde_json::from_str(
            &std::fs::read_to_string(tokenizer_path)
                .with_context(|| format!("failed reading {}", tokenizer_path.display()))?,
        )
        .context("failed parsing Kokoro tokenizer.json")?;

        let mut vocab = HashMap::with_capacity(tok.model.vocab.len());
        for (k, v) in tok.model.vocab {
            let mut chars = k.chars();
            if let (Some(c), None) = (chars.next(), chars.next()) {
                vocab.insert(c, v);
            }
        }

        let mut voices = BTreeMap::new();
        for entry in std::fs::read_dir(voices_dir)
            .with_context(|| format!("failed reading Kokoro voices {}", voices_dir.display()))?
        {
            let entry = entry?;
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) != Some("bin") {
                continue;
            }
            let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
                continue;
            };
            let raw = std::fs::read(&path)?;
            if raw.len() < STYLE_DIM * 4 || raw.len() % 4 != 0 {
                continue;
            }
            let floats: Vec<f32> = raw
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect();
            voices.insert(stem.to_string(), floats);
        }

        if voices.is_empty() {
            bail!(
                "no Kokoro voice .bin packs found in {}",
                voices_dir.display()
            );
        }

        let session = build_ort_session(model_path, threading)?;
        info!(
            alias = %alias,
            voices = ?voices.keys().collect::<Vec<_>>(),
            "loaded Kokoro-82M ONNX engine"
        );

        Ok(Self {
            alias,
            vocab,
            voices,
            default_voice,
            espeak_bin,
            session: Arc::new(Mutex::new(session)),
        })
    }

    fn resolve_voice(&self, requested: Option<&str>) -> VoxResult<(String, Vec<f32>)> {
        let name = requested
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(&self.default_voice);
        if let Some(v) = self.voices.get(name) {
            return Ok((name.to_string(), v.clone()));
        }
        if let Some((k, v)) = self
            .voices
            .get_key_value(&self.default_voice)
            .or_else(|| self.voices.iter().next())
        {
            return Ok((k.clone(), v.clone()));
        }
        Err(VoxError::NotFound(format!(
            "Kokoro voice '{name}' not found"
        )))
    }
}

#[async_trait]
impl TtsEngine for KokoroOnnxEngine {
    fn id(&self) -> &str {
        &self.alias
    }

    fn sample_rate(&self) -> u32 {
        KOKORO_SAMPLE_RATE
    }

    fn voices(&self) -> Vec<String> {
        self.voices.keys().cloned().collect()
    }

    async fn synthesize_stream(&self, req: SynthesizeRequest) -> VoxResult<AudioChunkStream> {
        let (voice_name, voice_table) = self.resolve_voice(req.voice.as_deref())?;
        let espeak_voice = if voice_name.starts_with('b') {
            "en-gb"
        } else {
            "en-us"
        };
        let chunks = split_text_chunks(&req.text, 220);
        let vocab = self.vocab.clone();
        let espeak_bin = self.espeak_bin.clone();
        let session = self.session.clone();
        let speed = req.speed;

        let (tx, rx) = mpsc::channel::<VoxResult<AudioChunk>>(4);
        tokio::task::spawn_blocking(move || {
            for chunk_text in chunks {
                let res = (|| -> VoxResult<AudioChunk> {
                    let phonemes = phonemize_espeak(&espeak_bin, espeak_voice, &chunk_text)?;
                    let mut tokens = Vec::with_capacity(phonemes.len().min(MAX_PHONEME_TOKENS) + 2);
                    tokens.push(0_i64);
                    for ch in phonemes.chars() {
                        if let Some(&id) = vocab.get(&ch) {
                            if tokens.len() > MAX_PHONEME_TOKENS {
                                break;
                            }
                            tokens.push(id);
                        }
                    }
                    tokens.push(0_i64);
                    if tokens.len() <= 2 {
                        return Ok(AudioChunk {
                            samples: Vec::new(),
                            sample_rate: KOKORO_SAMPLE_RATE,
                        });
                    }

                    let style_idx =
                        (tokens.len() - 2).min((voice_table.len() / STYLE_DIM).saturating_sub(1));
                    let style_slice =
                        &voice_table[style_idx * STYLE_DIM..(style_idx + 1) * STYLE_DIM];

                    let input_ids = Array2::from_shape_vec((1, tokens.len()), tokens)
                        .map_err(|e| VoxError::Internal(format!("kokoro input_ids: {e}")))?;
                    let style = Array2::from_shape_vec((1, STYLE_DIM), style_slice.to_vec())
                        .map_err(|e| VoxError::Internal(format!("kokoro style: {e}")))?;
                    let speed_arr = Array1::from_vec(vec![speed]);

                    let input_ids_val = Value::from_array(input_ids)
                        .map_err(|e| VoxError::Internal(format!("ort input_ids: {e}")))?;
                    let style_val = Value::from_array(style)
                        .map_err(|e| VoxError::Internal(format!("ort style: {e}")))?;
                    let speed_val = Value::from_array(speed_arr)
                        .map_err(|e| VoxError::Internal(format!("ort speed: {e}")))?;

                    let mut guard = session
                        .lock()
                        .map_err(|_| VoxError::Internal("kokoro session mutex poisoned".into()))?;
                    let outputs = guard
                        .run(ort::inputs! {
                            "input_ids" => &input_ids_val,
                            "style" => &style_val,
                            "speed" => &speed_val,
                        })
                        .map_err(|e| VoxError::Internal(format!("kokoro inference error: {e}")))?;

                    let (_, wav) = outputs[0]
                        .try_extract_tensor::<f32>()
                        .map_err(|e| VoxError::Internal(format!("kokoro output extract: {e}")))?;

                    Ok(AudioChunk {
                        samples: wav.to_vec(),
                        sample_rate: KOKORO_SAMPLE_RATE,
                    })
                })();

                if tx.blocking_send(res).is_err() {
                    break;
                }
            }
        });

        Ok(Box::pin(ReceiverStream::new(rx)))
    }
}

fn phonemize_espeak(espeak_bin: &str, voice: &str, text: &str) -> VoxResult<String> {
    let output = Command::new(espeak_bin)
        .args(["-q", "--ipa", "-v", voice, text])
        .output()
        .map_err(|e| {
            VoxError::Unavailable(format!(
                "failed executing phonemizer '{espeak_bin}': {e} (install espeak-ng)"
            ))
        })?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(VoxError::Internal(format!(
            "espeak-ng failed ({}): {}",
            output.status,
            stderr.trim()
        )));
    }
    let ipa = String::from_utf8_lossy(&output.stdout);
    Ok(ipa.split_whitespace().collect::<Vec<_>>().join(" "))
}
