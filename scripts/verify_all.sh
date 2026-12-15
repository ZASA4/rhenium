#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

if [ -x "backend/.venv/bin/python" ]; then
  PY="backend/.venv/bin/python"
else
  PY="$(command -v python3)"
fi

if [ -x "backend/.venv/bin/ruff" ]; then
  RUFF="backend/.venv/bin/ruff"
elif command -v ruff >/dev/null 2>&1; then
  RUFF="$(command -v ruff)"
else
  RUFF=""
fi

export PYTHONUNBUFFERED=1
export RHENIUM_HEADLESS=1

echo "=== [1/6] LUT-GEMM v2 C++20 Build & Honest Metal 3 Probe ==="
"$PY" -m rhenium_stack.lut_gemm --bench

echo "=== [2/6] Ruff Static Lint (F4/F5 Vertical Stack) ==="
if [ -n "$RUFF" ]; then
  "$RUFF" check backend/services rhenium_stack tests/test_f4_f5_vertical_stack.py tests/test_memory_and_account.py tests/test_precision_gate.py tests/test_sovereign_full_stack.py tests/test_arabic_stream_and_media_tools.py tests/test_media_ensemble_and_downloader.py tests/test_downloader_gallery_and_models.py tests/test_five_pillars_rebuild.py tests/test_sovereign_6die_dual_core.py tests/test_flagship_20_features.py tests/test_principal_silicon_media_stack.py tests/test_world_synthesis_os.py tests/test_true_video_dit_and_auditors.py tests/test_mlx_stack_unification_2026.py tests/test_flagship_7_systems.py
else
  echo "ruff not installed; skipping lint"
fi

echo "=== [3/6] rhen-verify 5-Proof Zero-Trust Kernel ==="
"$PY" -m rhenium_stack.verify

echo "=== [4/6] rhen-snapshot CWE-22 & Tamper Self-Test ==="
"$PY" -m rhenium_stack.snapshot self-test

echo "=== [5/6] Generate Signed v1.0 Receipt ==="
"$PY" -c "from rhenium_stack.receipt import generate_signed_receipt; r = generate_signed_receipt(); print('Receipt signed:', r['body']['rhen_verify_proofs'])"

echo "=== [6/6] Full Cross-Platform Pytest Suite (F1-F5) ==="
"$PY" -m pytest -q
