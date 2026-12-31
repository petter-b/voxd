#!/usr/bin/env bash
# Provision pinned quality-gate tools into repo-local .tools/bin (no global installs).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TOOLS_DIR="${REPO_ROOT}/.tools"
BIN_DIR="${TOOLS_DIR}/bin"
mkdir -p "${BIN_DIR}"

DESLOP_VERSION="0.3.0"
RCA_REV="50f61cd7b675beda39d006f40ef8d1cd5f53153b"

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
  if command -v sha256sum >/dev/null 2>&1; then
    actual_sha="$(sha256sum "${tmp}/deslop.tar.gz" | awk '{print $1}')"
  else
    actual_sha="$(shasum -a 256 "${tmp}/deslop.tar.gz" | awk '{print $1}')"
  fi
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
  local rev_stamp="${TOOLS_DIR}/.rca-rev"
  if [[ -x "${BIN_DIR}/rust-code-analysis-cli" && -f "${rev_stamp}" ]]; then
    if [[ "$(cat "${rev_stamp}")" == "${RCA_REV}" ]]; then
      echo "rust-code-analysis-cli (${RCA_REV:0:8}) already provisioned in ${BIN_DIR}"
      return 0
    fi
  fi
  cargo install --root "${TOOLS_DIR}" \
    --git https://github.com/mozilla/rust-code-analysis.git \
    --rev "${RCA_REV}" \
    rust-code-analysis-cli
  printf '%s\n' "${RCA_REV}" > "${rev_stamp}"
  echo "Provisioned $("${BIN_DIR}/rust-code-analysis-cli" --version) @ ${RCA_REV:0:8}"
}

install_deslop
install_rca
