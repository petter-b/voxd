# voxd

Run transcription and speech synthesis on CPU with local models or an HTTP backend. `voxd` implements the speech portions of the OpenAI Audio and Realtime APIs. It does not run a conversational language model or generate replies from conversation history.

## Quick start

Install Rust through rustup, Git, curl, FFmpeg (including MP3 and Opus codecs), and Python 3.11+ or `uv`. Kokoro also needs `espeak-ng`. The repository pins Rust and the analysis tools. Building requires network access; local inference does not.

```sh
./scripts/install-tools.sh
./scripts/check
# Edit model paths and aliases in config.example.toml before starting the server.
cargo run --release -- --config config.example.toml --bind 127.0.0.1:8000
```

Set `VOXD_API_KEY` before exposing the service. When set, every `/v1/*` request, including the WebSocket upgrade, needs `Authorization: Bearer <token>`. Unset disables authentication; a blank value fails startup. The example configuration binds to all interfaces unless overridden. The server does not grant cross-origin access. Browser WebSocket clients that cannot set headers need a trusted proxy.

`GET /healthz` reports liveness. `GET /readyz` requires at least one configured model; STT-only and TTS-only deployments are valid. Both probes are public. `GET /v1/models` lists aliases and their `kind`. Aliases must be unique across both types. If `api_key_env` names an upstream credential, it must exist and be nonblank.

## Audio REST

- `POST /v1/audio/transcriptions`: multipart `model` and `file` are required. WAV is decoded locally; FFmpeg handles MP3, M4A, FLAC, Ogg, AAC and WebM. Limits: 25 MiB request body by default and 30 minutes of decoded audio. Optional `language`, `prompt` (up to 4,096 characters), and `response_format` (`json`, `text`, `verbose_json`). Verbose output includes word times when the engine provides them. With `stream=true` and JSON, the server sends `transcript.text.delta` and `transcript.text.done` over SSE. A batch engine can emit only one delta at completion.
- `POST /v1/audio/speech`: JSON `model`, `voice` and `input` are required. Input length is 1–4,096 characters; `speed` is 0.25–4. Optional `language` selects pronunciation. Set `response_format: "pcm"` for live mono signed PCM16 little-endian; read `x-audio-sample-rate` for the rate in Hz. WAV, MP3 (default), Opus, AAC and FLAC finalize before the response starts. Temporary files keep memory bounded; raw PCM and encoded files each have a 64 MiB limit for file responses. Use PCM for low latency.

**Migration from the first PR revision:** supply `model` on transcription and `voice` on speech. Request `pcm` explicitly if you previously relied on the default. Local TTS now rejects unknown voices and unsupported languages instead of substituting defaults.

## Realtime speech

Connect to `GET /v1/realtime` and wait for `session.created`. Send one JSON object per text frame. This example configures transcription and synthesizes the latest text item:

```jsonl
{"type":"session.update","session":{"audio":{"input":{"format":{"type":"audio/pcm","rate":24000},"transcription":{"model":"stt-default","language":"en"}},"output":{"voice":"af_heart"}}}}
{"type":"conversation.item.create","item":{"type":"message","role":"user","content":[{"type":"input_text","text":"Welcome home."}]}}
{"type":"response.create"}
```

- Send mono PCM16 LE (24 kHz by default) as base64 `audio` in `input_audio_buffer.append` or as binary frames. Limit: 1 MiB per frame/message, 512 KiB of PCM per append and 120 seconds per uncommitted turn. Commit or clear before changing input settings. `input_audio_buffer.commit` finishes transcription; `input_audio_buffer.clear` discards it. A silent clip can complete with an empty transcript.
- `[turn_detector]` enables server VAD and barge-in. Without it, use manual commits or the recognizer's end-of-utterance events (`engine_eou` in the session snapshot). `smart_turn_onnx_path` adds semantic checks; otherwise silence ends the turn. After speech, the server checks at `silence_ms` intervals and commits after at most three consecutive silent checks. Set `audio.input.turn_detection` to `null` for manual commits. Detector failures produce errors.
- Transcription uses `conversation.item.input_audio_transcription.delta` and `.completed`. Nested `session.audio` selects 24 kHz output with `response.output_audio.*` and `response.output_audio_transcript.*` events. Legacy flat settings (`stt_model`, `tts_model`, `input_sample_rate`, `voice`, `language`) and `response.text` remain supported, with `response.audio.*` and `response.audio_transcript.*` events at the indicated rate.
- `response.cancel` or speech onset during playback stops further synthesis. A running local inference chunk can finish, but no subsequent chunks are requested. Each response has one terminal `response.done`. `response.create` reads supplied text aloud; it does not invoke tools or an LLM.

## Engines and files

- **TinyASR:** local language packs, Silero VAD and optional `tinylid`. Without a language hint, live recognition buffers and replays up to eight seconds for language identification. It probes up to two seconds of recent audio every 500 ms, retrying below 0.25 confidence. At finish or eight seconds it takes the best available guess or the default. Short utterances can be misclassified; set `language` for deterministic routing. The prompt biases full-context decoding; `beam` affects the full-context pass, not greedy live partials.
- **Kokoro and Supertonic 3:** sentence-based local ONNX synthesis. Kokoro uses eSpeak NG for pronunciation. Supertonic supports 31 languages including Swedish. Configure `intra_op_threads` and `inter_op_threads` to match CPU limits.
- **Local assets:** give a plain path or `.gz` path. When a plain file is missing, loaders also try its `.gz` sibling. Compressed ONNX models must be self-contained. Limits: 1 GiB per model and 8 MiB per JSON or voice asset after decompression. Voice names must be unique within their directory.
- **OpenAI HTTP upstream:** set `base_url` without `/v1`. Speech requires a backend that returns raw PCM; the server forwards the requested voice, speed and language. Transcription uploads a completed clip and forwards SSE deltas after upload. A JSON-only response works without retrying the request. This is not a live microphone transport; use TinyASR for pre-commit deltas. HTTP requests time out after 120 seconds including body reads; transcript responses are limited to 16 MiB.

## Verification

`./scripts/check` verifies local tool integrity and runs gate self-tests, repository-wide Rust policy and complexity checks, formatting, strict Clippy, locked unit and integration tests, doctests and structural analysis. CI uses the same command on every push and pull request. Tests use actual codecs, TinyASR packs and Silero from the locked dependency, a small ONNX graph and mock HTTP/WS peers. They do not measure production voice quality.

`rust-code-analysis-cli` checks cyclomatic and cognitive complexity separately (both ≤10), including tests and closures. It rejects parse errors and incomplete reports. It parses raw Rust, not expanded macros or evaluated `cfg` predicates. `deslop-please` analyzes the host configuration. These tools do not prove correctness on other targets.

## License

Apache-2.0 — see [LICENSE](LICENSE).
