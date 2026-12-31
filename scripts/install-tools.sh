#!/usr/bin/env bash
# Provision pinned quality-gate tools into repo-local .tools/bin (no global installs).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TOOLS_DIR="${REPO_ROOT}/.tools"
BIN_DIR="${TOOLS_DIR}/bin"
mkdir -p "${BIN_DIR}"

DESLOP_VERSION="0.3.0"
RCA_REV="50f61cd7b675beda39d006f40ef8d1cd5f53153b"
RCA_LOCKFILE="${REPO_ROOT}/tools/rust-code-analysis.Cargo.lock"

sha256_file() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | awk '{print $1}'
  else
    shasum -a 256 "$1" | awk '{print $1}'
  fi
}

install_deslop() {
  if [[ -x "${BIN_DIR}/deslop-please" ]]; then
    local cur
    cur="$("${BIN_DIR}/deslop-please" --version 2>/dev/null || true)"
    if [[ "${cur}" == "deslop-please ${DESLOP_VERSION}" ]]; then
      echo "deslop-please ${DESLOP_VERSION} already provisioned in ${BIN_DIR}"
      return 0
    fi
  fi

  local os arch target expected_sha
  os="$(uname -s)"
  arch="$(uname -m)"
  case "${os}:${arch}" in
    Darwin:arm64)
      target="aarch64-apple-darwin"
      expected_sha="589a0bc4795301273a3d5c973231bf9ed2ced0970f559720eeb91f757f8dc847"
      ;;
    Linux:x86_64)
      target="x86_64-unknown-linux-musl"
      expected_sha="e14473cc75c707dbfb277cecebc336ba88de27412dfc534da69b24513ac98676"
      ;;
    Linux:aarch64)
      target="aarch64-unknown-linux-musl"
      expected_sha="566bfd7b111eb9f45a3dba123639e771878624e8ff8042f8c046e00b1afca6fb"
      ;;
    *)
      echo "ERROR: unsupported platform for prebuilt deslop-please: ${os}/${arch}" >&2
      exit 1
      ;;
  esac

  local tmp
  tmp="$(mktemp -d)"
  trap 'rm -rf "${tmp}"' RETURN
  local url="https://github.com/deterministic-machines/deslop-please/releases/download/v${DESLOP_VERSION}/deslop-please-${target}-v${DESLOP_VERSION}.tar.gz"
  curl -fsSL -o "${tmp}/deslop.tar.gz" "${url}"

  local actual_sha
  actual_sha="$(sha256_file "${tmp}/deslop.tar.gz")"
  if [[ "${actual_sha}" != "${expected_sha}" ]]; then
    echo "ERROR: deslop-please SHA-256 mismatch: expected ${expected_sha}, got ${actual_sha}" >&2
    exit 1
  fi

  tar -xzf "${tmp}/deslop.tar.gz" -C "${tmp}"
  local bin_path
  bin_path="$(find "${tmp}" -type f -name deslop-please | head -n 1)"
  if [[ -z "${bin_path}" ]]; then
    echo "ERROR: deslop-please binary not found in archive" >&2
    exit 1
  fi
  cp "${bin_path}" "${BIN_DIR}/deslop-please"
  chmod +x "${BIN_DIR}/deslop-please"
  echo "Provisioned $("${BIN_DIR}/deslop-please" --version)"
}

install_rca() {
  if [[ ! -f "${RCA_LOCKFILE}" ]]; then
    echo "ERROR: missing pinned RCA lockfile: ${RCA_LOCKFILE}" >&2
    exit 1
  fi

  local lock_sha expected_stamp rev_stamp
  lock_sha="$(sha256_file "${RCA_LOCKFILE}")"
  expected_stamp="${RCA_REV}:${lock_sha}"
  rev_stamp="${TOOLS_DIR}/.rca-stamp"

  if [[ -x "${BIN_DIR}/rust-code-analysis-cli" && -f "${rev_stamp}" ]]; then
    if [[ "$(cat "${rev_stamp}")" == "${expected_stamp}" ]]; then
      echo "rust-code-analysis-cli (${RCA_REV:0:8}, lock ${lock_sha:0:8}) already provisioned in ${BIN_DIR}"
      return 0
    fi
  fi

  local tmp
  tmp="$(mktemp -d)"
  trap 'rm -rf "${tmp}"' RETURN

  # Shallow fetch without test submodules; verify exact commit SHA and build with committed Cargo.lock.
  git init -q "${tmp}/src"
  git -C "${tmp}/src" remote add origin https://github.com/mozilla/rust-code-analysis.git
  git -C "${tmp}/src" fetch --depth 1 origin "${RCA_REV}"
  git -C "${tmp}/src" checkout -q FETCH_HEAD
  if [[ "$(git -C "${tmp}/src" rev-parse HEAD)" != "${RCA_REV}" ]]; then
    echo "ERROR: rust-code-analysis checkout SHA mismatch" >&2
    exit 1
  fi

  cp "${RCA_LOCKFILE}" "${tmp}/src/Cargo.lock"
  cargo build --release --locked \
    --manifest-path "${tmp}/src/Cargo.toml" \
    --target-dir "${tmp}/target" \
    -p rust-code-analysis-cli

  cp "${tmp}/target/release/rust-code-analysis-cli" "${BIN_DIR}/rust-code-analysis-cli"
  chmod +x "${BIN_DIR}/rust-code-analysis-cli"
  printf '%s\n' "${expected_stamp}" > "${rev_stamp}"
  echo "Provisioned $("${BIN_DIR}/rust-code-analysis-cli" --version) @ ${RCA_REV:0:8} (locked)"
}

install_deslop
install_rca
