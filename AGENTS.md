# voxd Agent Guidance

Policy is enforced by executable configuration (`rust-toolchain.toml`, `Cargo.toml`, `clippy.toml`, `scripts/check`, `.github/workflows/ci.yml`).

- Run `./scripts/install-tools.sh` once to provision pinned repo-local tools in `.tools/bin`.
- Run `./scripts/check` as the required local and CI verification gate.
- Do not add `unsafe`, suppressions, allow-files, or higher complexity limits without explicit justification.
- Preserve API, auth, audio-format, streaming, and cancellation contracts; document any intentional behavior change separately.
