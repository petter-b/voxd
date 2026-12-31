use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::process::Command;
use std::sync::Arc;

use anyhow::{Result, ensure};
use async_trait::async_trait;
use ndarray::{Array1, Array2};
use ort::session::Session;
use ort::value::Value;
use serde::Deserialize;
use tokio::sync::Mutex;
use tracing::info;

use crate::audio::split_text_chunks;
use crate::config::ThreadingConfig;
use crate::engines::{
    ASSET_BYTES, build_ort_session, check_mono_output, load_json, load_voices, normalize_language,
    read_asset, resolve_voice, stream_synthesis,
};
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
    voices: BTreeMap<String, Arc<[f32]>>,
    default_voice: String,
    espeak_bin: String,
    session: Arc<Mutex<Session>>,
}

struct KokoroChunkContext {
    vocab: HashMap<char, i64>,
    voice_table: Arc<[f32]>,
    espeak_bin: String,
    espeak_voice: &'static str,
    speed: f32,
}

impl KokoroOnnxEngine {
    /// Load Kokoro-82M ONNX model, tokenizer vocabulary, and voice `.bin` style packs.
    ///
    /// # Errors
    /// Returns an error if the ONNX file, tokenizer JSON, or voice packs cannot be loaded.
    pub fn load(
        alias: String,
        model_path: &Path,
        tokenizer_path: &Path,
        voices_dir: &Path,
        default_voice: String,
        espeak_bin: String,
        threading: &ThreadingConfig,
    ) -> Result<Self> {
        let vocab = load_vocab(tokenizer_path)?;
        let voices = load_voices(voices_dir, "bin", read_voice_pack)?;
        resolve_voice(&voices, None, &default_voice)?;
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
}

fn load_vocab(tokenizer_path: &Path) -> Result<HashMap<char, i64>> {
    let tok: KokoroTokenizer = load_json(tokenizer_path)?;
    let mut vocab = HashMap::with_capacity(tok.model.vocab.len());
    for (k, v) in tok.model.vocab {
        let mut chars = k.chars();
        if let (Some(c), None) = (chars.next(), chars.next()) {
            vocab.insert(c, v);
        }
    }
    ensure!(
        !vocab.is_empty() && vocab.values().all(|id| *id >= 0),
        "invalid Kokoro vocabulary"
    );
    Ok(vocab)
}

fn read_voice_pack(path: &Path) -> Result<Arc<[f32]>> {
    let raw = read_asset(path, ASSET_BYTES)?;
    ensure!(
        !raw.is_empty() && raw.len().is_multiple_of(STYLE_DIM * size_of::<f32>()),
        "expected whole Kokoro style vectors of {STYLE_DIM} floats"
    );
    let (values, _) = raw.as_chunks::<4>();
    let floats: Vec<_> = values.iter().copied().map(f32::from_le_bytes).collect();
    ensure!(
        floats.iter().all(|x| x.is_finite()),
        "non-finite Kokoro style vector"
    );
    Ok(floats.into())
}

// Kokoro voice prefix, language tag, eSpeak NG voice.
const KOKORO_LANGUAGES: &[(char, &str, &str)] = &[
    ('a', "en", "en-us"),
    ('b', "en-gb", "en-gb"),
    ('j', "ja", "ja"),
    ('z', "zh", "cmn"),
    ('e', "es", "es"),
    ('f', "fr", "fr-fr"),
    ('h', "hi", "hi"),
    ('i', "it", "it"),
    ('p', "pt", "pt-br"),
];

fn espeak_language(voice: &str, requested: Option<&str>) -> VoxResult<&'static str> {
    let Some(language) = requested else {
        return Ok(KOKORO_LANGUAGES
            .iter()
            .find(|(prefix, _, _)| voice.starts_with(*prefix))
            .map_or("en-us", |(_, _, espeak)| *espeak));
    };
    let tag = normalize_language(language)?;
    if tag == "en-gb" || (tag == "en" && voice.starts_with('b')) {
        return Ok("en-gb");
    }
    let base = tag.split_once('-').map_or(tag.as_str(), |(base, _)| base);
    KOKORO_LANGUAGES
        .iter()
        .find(|(_, code, _)| *code == base)
        .map(|(_, _, espeak)| *espeak)
        .ok_or_else(|| VoxError::BadRequest(format!("unsupported Kokoro language '{language}'")))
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
        let (voice_name, voice_table) =
            resolve_voice(&self.voices, req.voice.as_deref(), &self.default_voice)?;
        let ctx = KokoroChunkContext {
            vocab: self.vocab.clone(),
            voice_table: Arc::clone(voice_table),
            espeak_bin: self.espeak_bin.clone(),
            espeak_voice: espeak_language(voice_name, req.language.as_deref())?,
            speed: req.speed,
        };
        let chunks = split_text_chunks(&req.text, 220);
        Ok(stream_synthesis(
            Arc::clone(&self.session),
            chunks,
            move |session, text| synthesize_chunk(session, &ctx, &text),
        ))
    }
}

fn synthesize_chunk(
    session: &mut Session,
    ctx: &KokoroChunkContext,
    chunk_text: &str,
) -> VoxResult<AudioChunk> {
    let phonemes = phonemize_espeak(&ctx.espeak_bin, ctx.espeak_voice, chunk_text)?;
    let tokens = encode_phonemes(&phonemes, &ctx.vocab);
    if tokens.len() <= 2 {
        return Ok(AudioChunk {
            samples: Vec::new(),
            sample_rate: KOKORO_SAMPLE_RATE,
        });
    }

    let style_slice = select_style_vector(&ctx.voice_table, tokens.len() - 2)?;
    let (input_ids_val, style_val, speed_val) =
        build_kokoro_inputs(tokens, style_slice, ctx.speed)?;
    let wav = run_kokoro_session(session, &input_ids_val, &style_val, &speed_val)?;
    Ok(AudioChunk {
        samples: wav,
        sample_rate: KOKORO_SAMPLE_RATE,
    })
}

fn build_kokoro_inputs(
    tokens: Vec<i64>,
    style_slice: &[f32],
    speed: f32,
) -> VoxResult<(
    ort::value::Tensor<i64>,
    ort::value::Tensor<f32>,
    ort::value::Tensor<f32>,
)> {
    let input_ids_val = Value::from_array(
        Array2::from_shape_vec((1, tokens.len()), tokens)
            .map_err(|e| VoxError::Internal(format!("kokoro input_ids: {e}")))?,
    )
    .map_err(|e| VoxError::Internal(format!("ort input_ids: {e}")))?;
    let style_val = Value::from_array(
        Array2::from_shape_vec((1, STYLE_DIM), style_slice.to_vec())
            .map_err(|e| VoxError::Internal(format!("kokoro style: {e}")))?,
    )
    .map_err(|e| VoxError::Internal(format!("ort style: {e}")))?;
    let speed_val = Value::from_array(Array1::from_vec(vec![speed]))
        .map_err(|e| VoxError::Internal(format!("ort speed: {e}")))?;
    Ok((input_ids_val, style_val, speed_val))
}

fn run_kokoro_session(
    session: &mut Session,
    input_ids_val: &ort::value::Tensor<i64>,
    style_val: &ort::value::Tensor<f32>,
    speed_val: &ort::value::Tensor<f32>,
) -> VoxResult<Vec<f32>> {
    let outputs = session
        .run(ort::inputs! {
            "input_ids" => input_ids_val,
            "style" => style_val,
            "speed" => speed_val,
        })
        .map_err(|e| VoxError::Internal(format!("kokoro inference error: {e}")))?;

    let (_, first_out) = outputs
        .iter()
        .next()
        .ok_or_else(|| VoxError::Internal("kokoro returned no output tensors".into()))?;
    let (shape, wav) = first_out
        .try_extract_tensor::<f32>()
        .map_err(|e| VoxError::Internal(format!("kokoro output extract: {e}")))?;
    check_mono_output(shape, wav)?;
    Ok(wav.to_vec())
}

fn encode_phonemes(phonemes: &str, vocab: &HashMap<char, i64>) -> Vec<i64> {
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
    tokens
}

fn select_style_vector(voice_table: &[f32], token_count: usize) -> VoxResult<&[f32]> {
    let max_idx = (voice_table.len() / STYLE_DIM).saturating_sub(1);
    let idx = token_count.min(max_idx);
    let start = idx * STYLE_DIM;
    voice_table
        .get(start..start + STYLE_DIM)
        .ok_or_else(|| VoxError::Internal("kokoro voice style table out of bounds".into()))
}

fn phonemize_espeak(espeak_bin: &str, voice: &str, text: &str) -> VoxResult<String> {
    let output = Command::new(espeak_bin)
        .args(["-q", "--ipa", "-v", voice, "--", text])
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engines::tests::write_gzip;

    #[test]
    fn phonemizer_uses_explicit_language_before_voice_prefix() -> Result<()> {
        assert_eq!(espeak_language("bf_emma", None)?, "en-gb");
        assert_eq!(espeak_language("bf_emma", Some("EN_us"))?, "en-us");
        assert_eq!(espeak_language("af_heart", Some("en-GB"))?, "en-gb");
        assert_eq!(espeak_language("af_heart", Some("fr-FR"))?, "fr-fr");
        assert!(espeak_language("af_heart", Some("zz")).is_err());
        Ok(())
    }

    #[test]
    fn compressed_voice_pack_requires_complete_style_vectors() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let file = dir.path().join("af_heart.bin.gz");
        write_gzip(&file, &[0; 1024])?;
        let voices = load_voices(dir.path(), "bin", read_voice_pack)?;
        assert_eq!(resolve_voice(&voices, None, "af_heart")?.1.len(), 256);
        write_gzip(&file, &[0; 1028])?;
        assert!(load_voices(dir.path(), "bin", read_voice_pack).is_err());
        Ok(())
    }
}
