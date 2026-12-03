#!/bin/zsh
# RHENIUM v1.0 — One-command launcher (Authenticated FastAPI backend + Native macOS Shell)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
WORKSPACE_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
HOST="127.0.0.1"
PORT="${RHENIUM_PORT:-8765}"
URL="http://${HOST}:${PORT}"
PY_BIN="${WORKSPACE_ROOT}/backend/.venv/bin/python"
LOG_DIR="${WORKSPACE_ROOT}/backend/data/logs"
PID_FILE="${LOG_DIR}/rhenium_backend.pid"
TOKEN_FILE="${LOG_DIR}/rhenium_session.token"
APP_BUNDLE="${WORKSPACE_ROOT}/build/RHENIUM Studio.app"

mkdir -p "${LOG_DIR}"

generate_token() {
  "${PY_BIN}" -c "import secrets; print(secrets.token_urlsafe(32))"
}

if [[ -n "${RHENIUM_SESSION_TOKEN:-}" ]]; then
  SESSION_TOKEN="${RHENIUM_SESSION_TOKEN}"
elif [[ -n "${RHENIUM_TOKEN:-}" ]]; then
  SESSION_TOKEN="${RHENIUM_TOKEN}"
else
  SESSION_TOKEN="$(generate_token)"
fi

check_health() {
  local tok="${1:-${SESSION_TOKEN}}"
  curl --noproxy '*' -fsS -H "X-Rhenium-Token: ${tok}" "${URL}/api/health" >/dev/null 2>&1
}

stop_existing_if_needed() {
  if [[ -f "${PID_FILE}" ]]; then
    local old_pid
    old_pid="$(cat "${PID_FILE}" 2>/dev/null || true)"
    if [[ -n "${old_pid}" ]] && kill -0 "${old_pid}" 2>/dev/null; then
      kill "${old_pid}" 2>/dev/null || true
      sleep 0.3
    fi
    rm -f "${PID_FILE}"
  fi
}

start_backend() {
  if [[ -f "${TOKEN_FILE}" ]]; then
    local existing_tok
    existing_tok="$(cat "${TOKEN_FILE}" 2>/dev/null || true)"
    if [[ -n "${existing_tok}" ]] && check_health "${existing_tok}"; then
      SESSION_TOKEN="${existing_tok}"
      return 0
    fi
  fi

  stop_existing_if_needed
  umask 077
  printf "%s" "${SESSION_TOKEN}" > "${TOKEN_FILE}"
  chmod 600 "${TOKEN_FILE}"

  (
    cd "${WORKSPACE_ROOT}"
    RHENIUM_TOKEN="${SESSION_TOKEN}" RHENIUM_PORT="${PORT}" PYTHONPATH="${WORKSPACE_ROOT}" \
      nohup "${PY_BIN}" -m uvicorn backend.app.main:app \
      --host "${HOST}" --port "${PORT}" \
      > "${LOG_DIR}/backend.log" 2>&1 &
    echo $! > "${PID_FILE}"
  )
  for _ in {1..40}; do
    if check_health "${SESSION_TOKEN}"; then
      return 0
    fi
    sleep 0.25
  done
  echo "ERROR: RHENIUM v1.0 backend failed to start on ${URL}" >&2
  exit 1
}

if [[ "${1:-}" == "--check" ]]; then
  PORT="${RHENIUM_CHECK_PORT:-8795}"
  URL="http://${HOST}:${PORT}"
  SESSION_TOKEN="$(generate_token)"
  (
    cd "${WORKSPACE_ROOT}"
    RHENIUM_TOKEN="${SESSION_TOKEN}" RHENIUM_PORT="${PORT}" PYTHONPATH="${WORKSPACE_ROOT}" \
      nohup "${PY_BIN}" -m uvicorn backend.app.main:app \
      --host "${HOST}" --port "${PORT}" \
      > "${LOG_DIR}/check_backend.log" 2>&1 &
    echo $! > "${LOG_DIR}/check_backend.pid"
  )
  CHECK_PID="$(cat "${LOG_DIR}/check_backend.pid")"
  trap 'kill "${CHECK_PID}" 2>/dev/null || true; rm -f "${LOG_DIR}/check_backend.pid"' EXIT

  for _ in {1..40}; do
    if check_health "${SESSION_TOKEN}"; then
      break
    fi
    sleep 0.25
  done

  # 1. Unauthenticated /api/health MUST return HTTP 401
  unauth_code="$(curl --noproxy '*' -s -o /dev/null -w "%{http_code}" "${URL}/api/health")"
  echo "[UNAUTH HTTP ${unauth_code}] /api/health"
  if [[ "${unauth_code}" != "401" ]]; then
    echo "ERROR: Expected HTTP 401 for unauthenticated /api/health, got ${unauth_code}" >&2
    exit 1
  fi

  # 2. Authenticated core routes MUST return HTTP 200
  for route in "/" "/api/health" "/api/system/telemetry" "/api/models" "/api/conversations" "/api/media/vault" "/api/personalize/profile" "/api/projects" "/api/privacy/status" "/api/system/engine-metrics"; do
    code="$(curl --noproxy '*' -s -o /dev/null -w "%{http_code}" -H "X-Rhenium-Token: ${SESSION_TOKEN}" "${URL}${route}")"
    echo "[HTTP ${code}] ${route}"
    if [[ "${code}" != "200" ]]; then
      echo "ERROR: Expected HTTP 200 on ${route}, got ${code}" >&2
      exit 1
    fi
  done

  # 3. Deleted internal file endpoint MUST return HTTP 404
  del_code="$(curl --noproxy '*' -s -o /dev/null -w "%{http_code}" -H "X-Rhenium-Token: ${SESSION_TOKEN}" "${URL}/api/self-edit/file?path=backend/app/main.py")"
  echo "[SEALED HTTP ${del_code}] /api/self-edit/file"
  if [[ "${del_code}" != "404" ]]; then
    echo "ERROR: Expected HTTP 404 on deleted endpoint, got ${del_code}" >&2
    exit 1
  fi

  echo "RHENIUM v1.0 smoke check PASSED (unauth=401, core=200, sealed=404)."
  exit 0
fi

start_backend

if [[ ! -d "${APP_BUNDLE}" ]]; then
  "${WORKSPACE_ROOT}/native_shell/build_native_shell.sh"
fi

echo "RHENIUM v1.0 running at ${URL}"
RHENIUM_URL="${URL}" RHENIUM_SESSION_TOKEN="${SESSION_TOKEN}" \
  open -a "${APP_BUNDLE}" --env RHENIUM_URL="${URL}" --env RHENIUM_SESSION_TOKEN="${SESSION_TOKEN}" 2>/dev/null \
  || open "${APP_BUNDLE}"
