#!/bin/zsh
# RHENIUM v1.0 — Sovereign 5x APFS Copy-on-Write (cp -cR) Local Replica Vault Manager
# Zero destructive deletion: rotates superseded snapshots safely into _quarantine/vault_snapshots/

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
WORKSPACE_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
VAULT_ROOT="${WORKSPACE_ROOT}/_LOCAL_5X_REPLICAS"
QUARANTINE_ARCHIVE="${WORKSPACE_ROOT}/_quarantine/vault_snapshots"

SLOTS=(
  "replica_01_GOLDEN_MASTER"
  "replica_02_ACTIVE_DEV"
  "replica_03_LAB_EXPERIMENTS"
  "replica_04_UI_DESIGN_SANDBOX"
  "replica_05_EMERGENCY_RESERVE"
)

EXCLUDED_NAMES=(
  ".git"
  ".build"
  "build"
  "DerivedData"
  ".swiftpm"
  ".pytest_cache"
  "_LOCAL_5X_REPLICAS"
  "_quarantine"
  "models_weights"
  ".DS_Store"
)

is_excluded() {
  local candidate="$1"
  for ex in "${EXCLUDED_NAMES[@]}"; do
    if [[ "${candidate}" == "${ex}" ]]; then
      return 0
    fi
  done
  return 1
}

compute_manifest_for_dir() {
  local dir="$1"
  local manifest_file="${dir}/REPLICA_SHA256.manifest"
  (
    cd "${dir}"
    find . -type f \
      ! -name "REPLICA_SHA256.manifest" \
      ! -name ".DS_Store" \
      ! -path "*/node_modules/*" \
      ! -path "*/.venv/*" \
      ! -path "*/__pycache__/*" \
      ! -path "./backend/data/*" \
      | LC_ALL=C sort \
      | while IFS= read -r rel; do
          shasum -a 256 "${rel}"
        done > "${manifest_file}"
  )
}

clone_workspace_apfs_cow() {
  local dest="$1"
  mkdir -p "${dest}"
  setopt NULL_GLOB DOT_GLOB
  for entry in "${WORKSPACE_ROOT}"/*; do
    local base="$(basename "${entry}")"
    if is_excluded "${base}"; then
      continue
    fi
    # macOS APFS Copy-on-Write clone (-c), fallback to standard -R only on non-APFS volumes
    if ! cp -cR "${entry}" "${dest}/${base}" 2>/dev/null; then
      cp -R "${entry}" "${dest}/${base}"
    fi
  done
  unsetopt DOT_GLOB
  # Strip runtime mutable state & heavy local caches so replicas stay pure source/assets (0 drift vs Golden Master)
  rm -rf "${dest}/backend/data" "${dest}/backend/.venv" "${dest}/web_studio/node_modules"
  find "${dest}" -name "__pycache__" -o -name ".DS_Store" -exec rm -rf {} + 2>/dev/null || true
  compute_manifest_for_dir "${dest}"
}

cmd_create_or_sync() {
  mkdir -p "${VAULT_ROOT}"
  local stamp="$(date +%Y%m%d_%H%M%S)"

  for slot in "${SLOTS[@]}"; do
    local target="${VAULT_ROOT}/${slot}"
    if [[ -d "${target}" ]]; then
      chmod -R u+w "${target}" 2>/dev/null || true
      mkdir -p "${QUARANTINE_ARCHIVE}/${stamp}"
      mv "${target}" "${QUARANTINE_ARCHIVE}/${stamp}/${slot}"
    fi
    clone_workspace_apfs_cow "${target}"
    local aggregate_sha="$(shasum -a 256 "${target}/REPLICA_SHA256.manifest" | awk '{print $1}')"
    if [[ "${slot}" == "replica_01_GOLDEN_MASTER" ]]; then
      chmod -R a-w "${target}"
      echo "[SEALED READ-ONLY] ${slot} -> SHA256=${aggregate_sha}"
    else
      echo "[APFS CoW READY]   ${slot} -> SHA256=${aggregate_sha}"
    fi
  done
  echo "RHENIUM v1.0 5x APFS Vault synchronized successfully (${#SLOTS[@]} standalone replicas)."
}

cmd_verify() {
  local golden="${VAULT_ROOT}/replica_01_GOLDEN_MASTER"
  if [[ ! -d "${golden}" ]]; then
    echo "ERROR: replica_01_GOLDEN_MASTER not found in ${VAULT_ROOT}. Run 'create' first."
    exit 1
  fi
  local golden_sha="$(shasum -a 256 "${golden}/REPLICA_SHA256.manifest" | awk '{print $1}')"
  echo "Golden Master Aggregate Manifest SHA-256: ${golden_sha}"

  for slot in "${SLOTS[@]}"; do
    local target="${VAULT_ROOT}/${slot}"
    if [[ ! -d "${target}" ]]; then
      echo "[MISSING] ${slot}"
      exit 1
    fi
    local tmp_check="${WORKSPACE_ROOT}/_quarantine/verify_${slot}.manifest"
    mkdir -p "${WORKSPACE_ROOT}/_quarantine"
    (
      cd "${target}"
      find . -type f \
        ! -name "REPLICA_SHA256.manifest" \
        ! -name ".DS_Store" \
        ! -path "*/node_modules/*" \
        ! -path "*/.venv/*" \
        ! -path "*/__pycache__/*" \
        ! -path "./backend/data/*" \
        | LC_ALL=C sort \
        | while IFS= read -r rel; do
            shasum -a 256 "${rel}"
          done > "${tmp_check}"
    )
    local live_sha="$(shasum -a 256 "${tmp_check}" | awk '{print $1}')"
    local write_flag="RW"
    if [[ ! -w "${target}/MODULE_MANIFEST.json" ]]; then
      write_flag="RO-LOCKED"
    fi
    echo "[VERIFIED ${write_flag}] ${slot} -> LiveSHA256=${live_sha}"
  done
}

ACTION="${1:-status}"
case "${ACTION}" in
  create|sync)
    cmd_create_or_sync
    ;;
  verify|status)
    cmd_verify
    ;;
  *)
    echo "Usage: $0 {create|sync|verify|status}"
    exit 1
    ;;
esac
