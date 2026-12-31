# voxd Agent Guidance

- Provision pinned tools with `./scripts/install-tools.sh` after checkout or changes to tool inputs. Never restore `.tools` from a shared cache.
- Run `./scripts/check` before delivery. Local and CI gates must all pass, including Rust tests and examples. Do not skip tests, suppress lints, add `unsafe`, exclude files, or raise complexity limits.
- When changing API, auth, audio formats, streaming, or cancellation, add regression coverage and document intentional contract changes in `README.md`.
