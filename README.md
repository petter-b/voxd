# voxd

Low-latency, model-swappable Rust speech server exposing the **OpenAI Audio REST** API and **OpenAI Realtime WebSocket** API on CPU-only hardware.

## Features

- **OpenAI Audio REST**
  - `GET /v1/models` — lists configured semantic model aliases (`stt-default`, `tts-default`, `tts-sv`, etc.)
  - `POST /v1/audio/transcriptions` — multipart audio transcription (`json`, `text`, `verbose_json`)
  - `POST /v1/audio/speech` — streaming PCM16 (`response_format: "pcm"`) and WAV (`response_format: "wav"`) synthesis
- **OpenAI Realtime WebSocket** (`GET /v1/realtime`)
  - Continuous microphone PCM16 streaming, server-side VAD + semantic end-of-turn (EOT) detection, streaming transcription deltas, and duplex TTS barge-in cancellation
- **Pluggable Engine Traits** (`SttEngine`, `TtsEngine`, `TurnDetector`)
  - `TinyAsrEngine` — INT4 Zipformer (`dkaraush/tinyasr`) with multi-pack routing, `tinylid` language detection, and bundled Silero VAD + EOU
  - `KokoroOnnxEngine` — Kokoro-82M v1.0 ONNX (`ort`) with sentence-chunked streaming
  - `SupertonicOnnxEngine` — Supertonic 3 ONNX (`ort`, 31 languages including Swedish) with sentence-chunked streaming
  - `HybridTurnDetector` — Silero VAD + Pipecat Smart Turn v3 ONNX
  - `OpenAiHttpUpstream` — forward any semantic alias to an external OpenAI-compatible HTTP server
- **Air-gapped & CPU-tuned**
  - Models preloaded in RAM from local storage (zero runtime downloads)
  - Explicit `intra_op` / `inter_op` ONNX thread pinning to prevent thread thrashing on 2–4 core CPUs
  - Optional constant-time bearer-token authentication (`VOXD_API_KEY`)

## Quick Start

```bash
./scripts/install-tools.sh   # provisions pinned repo-local tools in .tools/bin
./scripts/check              # fmt, strict clippy, tests, doctests, complexity, structural checks
cargo run -- --config config.example.toml
```

## Quality Gates & Analysis Limits

`./scripts/check` is the single local and CI entry point:

1. `cargo fmt --all -- --check`
2. `cargo clippy --locked --all-targets -- -D warnings` (default + `pedantic` + explicit restriction lints; `unsafe_code = "forbid"`)
3. `cargo test --locked --all-targets` and `cargo test --locked --doc`
4. `scripts/check-complexity.py src` (`rust-code-analysis-cli` @ `50f61cd7`: own cyclomatic ≤ 10 and cognitive ≤ 10 per function/closure, failing on tree-sitter parse errors or incomplete reports)
5. `deslop-please --lang rust` (`0.3.0`: `module-cycle`, `tangle`, `field-leak`, `shallow-module`)

**Known static-analysis blind spots:**
- `rust-code-analysis-cli` parses raw Rust syntax via `tree-sitter-rust` without macro expansion (`macro_rules!` / proc-macros) and without evaluating `#[cfg(...)]` predicates; complex control flow hidden inside declarative macros is not expanded, and `#[cfg]`-gated branches are parsed syntactically regardless of active target features.
- `deslop-please` checks one Rust target/feature configuration at a time (default host features); `#[cfg(not(unix))]` paths on Unix hosts are not analyzed unless checked with `--target`.

## License

Apache-2.0 — see [LICENSE](LICENSE).
