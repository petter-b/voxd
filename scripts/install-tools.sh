#!/usr/bin/env bash
# Provision from pinned inputs, or verify without downloading or executing either tool.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
DESLOP_VERSION="0.3.0"
RCA_REV="50f61cd7b675beda39d006f40ef8d1cd5f53153b"
RCA_LOCKFILE="tools/rust-code-analysis.Cargo.lock"
DESLOP_BIN=".tools/bin/deslop-please"
RCA_BIN=".tools/bin/rust-code-analysis-cli"
RCA_RECEIPT=".tools/rca-build.sha256"

fail() {
  echo "ERROR: $1" >&2
  exit 2
}

sha256_file() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum < "$1" | awk '{print $1}'
  else
    shasum -a 256 < "$1" | awk '{print $1}'
  fi
}

# Pin both the published archive and the extracted executable for offline verification.
platform="$(uname -s):$(uname -m)"
case "$platform" in
  Darwin:arm64)
    target="aarch64-apple-darwin"
    archive_sha="589a0bc4795301273a3d5c973231bf9ed2ced0970f559720eeb91f757f8dc847"
    binary_sha="6e0e4c5b73ed815bb0fba482cda51b0edf9ca1549520f0dd735a902b233f0b83"
    ;;
  Linux:x86_64)
    target="x86_64-unknown-linux-musl"
    archive_sha="e14473cc75c707dbfb277cecebc336ba88de27412dfc534da69b24513ac98676"
    binary_sha="826911c967e26cbd3ba7e1e23232ef1892d20e815aa183e612c0db33620eb917"
    ;;
  Linux:aarch64)
    target="aarch64-unknown-linux-musl"
    archive_sha="566bfd7b111eb9f45a3dba123639e771878624e8ff8042f8c046e00b1afca6fb"
    binary_sha="59646d3e25abc8c6fdcf4c2ad2279c86ee0e9ec858a49b2e7830190675faf270"
    ;;
  *) fail "unsupported platform for prebuilt deslop-please: $platform" ;;
esac

[[ ! -L .tools && ! -L .tools/bin ]] || fail "repo-local tool directories must not be symlinks"
lock_sha="$(sha256_file "$RCA_LOCKFILE")"
toolchain_sha="$(sha256_file rust-toolchain.toml)"
rustc_version="$(rustc -Vv)"

# Local integrity record, not a signature. Never restore this or the tools from a cache.
rca_receipt() {
  local executable_sha
  executable_sha="$(sha256_file "$1")" || return 1
  printf '%s\n' "$RCA_REV" "$lock_sha" "$toolchain_sha" "$platform" "$rustc_version" "$executable_sha"
}

verify_deslop() {
  local actual
  actual="$(sha256_file "$1")"
  [[ "$actual" == "$binary_sha" ]] || fail "deslop-please binary SHA-256 mismatch; run ./scripts/install-tools.sh"
}

verify_tools() {
  local tool
  for tool in "$DESLOP_BIN" "$RCA_BIN"; do
    [[ -f "$tool" && -x "$tool" && ! -L "$tool" ]] || fail "missing or invalid $tool; run ./scripts/install-tools.sh"
  done
  verify_deslop "$DESLOP_BIN"
  [[ -f "$RCA_RECEIPT" && ! -L "$RCA_RECEIPT" ]] || fail "missing RCA build receipt; run ./scripts/install-tools.sh"
  rca_receipt "$RCA_BIN" | cmp -s - "$RCA_RECEIPT" || fail "rust-code-analysis-cli binary or build inputs changed; run ./scripts/install-tools.sh"
}

install_deslop() {
  local url actual
  url="https://github.com/deterministic-machines/deslop-please/releases/download/v${DESLOP_VERSION}/deslop-please-${target}-v${DESLOP_VERSION}.tar.gz"
  curl -q --proto '=https' -fsSL -o "$tmp/deslop.tar.gz" "$url"
  actual="$(sha256_file "$tmp/deslop.tar.gz")"
  [[ "$actual" == "$archive_sha" ]] || fail "deslop-please archive SHA-256 mismatch"
  tar -xzf "$tmp/deslop.tar.gz" -C "$tmp" deslop-please
  verify_deslop "$tmp/deslop-please"
}

install_rca() {
  git init -q "$tmp/src"
  git -C "$tmp/src" fetch --depth 1 https://github.com/mozilla/rust-code-analysis.git "$RCA_REV"
  git -C "$tmp/src" checkout -q --detach FETCH_HEAD
  [[ "$(git -C "$tmp/src" rev-parse HEAD)" == "$RCA_REV" ]] || fail "rust-code-analysis checkout SHA mismatch"

  cp "$RCA_LOCKFILE" "$tmp/src/Cargo.lock"
  cargo build --release --locked --manifest-path "$tmp/src/Cargo.toml" \
    --target-dir "$tmp/target" -p rust-code-analysis-cli
  rca_receipt "$tmp/target/release/rust-code-analysis-cli" > "$tmp/rca-build.sha256"
}

case "${1:-}" in
  --verify) verify_tools; exit 0 ;;
  '') ;;
  *) fail "usage: ./scripts/install-tools.sh [--verify]" ;;
esac

# Always build from scratch. Publish only after both tools have passed verification.
mkdir -p .tools/bin
tmp="$(mktemp -d .tools/install.XXXXXXXX)"
trap 'rm -rf -- "$tmp"' EXIT
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM
install_deslop
install_rca
mv -f "$tmp/deslop-please" "$DESLOP_BIN"
mv -f "$tmp/target/release/rust-code-analysis-cli" "$RCA_BIN"
mv -f "$tmp/rca-build.sha256" "$RCA_RECEIPT"
verify_tools
echo "Provisioned deslop-please $DESLOP_VERSION and rust-code-analysis-cli @ $RCA_REV (locked)"
