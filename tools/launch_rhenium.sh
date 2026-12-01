#!/bin/zsh
# RHENIUM v1.0 — One-command launcher (FastAPI backend + Native Studio Shell)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
WORKSPACE_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
HOST="127.0.0.1"
PORT="${RHENIUM_PORT:-8765}"
URL="http://${HOST}:${PORT}"
PY_BIN="${WORKSPACE_ROOT}/backend/.venv/bin/python"
LOG_DIR="${WORKSPACE_ROOT}/backend/data/logs"
PID_FILE="${LOG_DIR}/rhenium_backend.pid"
APP_BUNDLE="${WORKSPACE_ROOT}/build/RHENIUM Studio.app"

mkdir -p "${LOG_DIR}"

check_health() {
  curl -fsS "${URL}/api/health" >/dev/null 2>&1
}

start_backend() {
  if check_health; then
    return 0
  fi
  (
    cd "${WORKSPACE_ROOT}"
    PYTHONPATH="${WORKSPACE_ROOT}" nohup "${PY_BIN}" -m uvicorn backend.app.main:app \
      --host "${HOST}" --port "${PORT}" \
      > "${LOG_DIR}/backend.log" 2>&1 &
    echo $! > "${PID_FILE}"
  )
  for _ in {1..40}; do
    if check_health; then
      return 0
    fi
    sleep 0.25
  done
  echo "ERROR: RHENIUM v1.0 backend failed to start on ${URL}" >&2
  exit 1
}

if [[ "${1:-}" == "--check" ]]; then
  STARTED_TEMP=0
  if ! check_health; then
    start_backend
    STARTED_TEMP=1
  fi
  for route in "/" "/api/health" "/api/system/telemetry" "/api/models" "/api/conversations" "/api/media/vault" "/api/self-edit/doctor" "/api/self-edit/topology" "/api/replicas" "/api/core/benchmarks"; do
    code="$(curl -s -o /dev/null -w "%{http_code}" "${URL}${route}")"
    echo "[HTTP ${code}] ${route}"
    if [[ "${code}" != "200" ]]; then
      echo "ERROR: Expected HTTP 200 on ${route}, got ${code}" >&2
      exit 1
    fi
  done
  if [[ "${STARTED_TEMP}" == "1" && -f "${PID_FILE}" ]]; then
    kill "$(cat "${PID_FILE}")" 2>/dev/null || true
    rm -f "${PID_FILE}"
  fi
  echo "RHENIUM v1.0 smoke check PASSED (all core routes HTTP 200)."
  exit 0
fi

start_backend

if [[ ! -d "${APP_BUNDLE}" ]]; then
  "${WORKSPACE_ROOT}/native_shell/build_native_shell.sh"
fi

echo "RHENIUM v1.0 running at ${URL}"
open -a "${APP_BUNDLE}" --env RHENIUM_URL="${URL}" 2>/dev/null || open "${APP_BUNDLE}"
