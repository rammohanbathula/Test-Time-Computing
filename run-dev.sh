#!/usr/bin/env bash
#
# Start the Test-Time Compute Playground.
#
#   ./run-dev.sh                 both services
#   ./run-dev.sh --backend       FastAPI only, on $TTC_PORT
#   ./run-dev.sh --frontend      Next.js only, on $TTC_WEB_PORT
#
# Ports default to 8010 and 3001 rather than 8000 and 3000, which are commonly
# taken by other projects. Override with TTC_PORT and TTC_WEB_PORT.
#
# Ctrl-C stops whatever this script started. ./stop-dev.sh stops services left
# running from an earlier session.

set -euo pipefail
cd "$(dirname "$0")"
ROOT="$(pwd)"
PY="$ROOT/.venv/bin/python"
PORT="${TTC_PORT:-8010}"
WEB_PORT="${TTC_WEB_PORT:-3001}"

WANT_BACKEND=1
WANT_FRONTEND=1
case "${1:-}" in
  --backend|--backend-only)   WANT_FRONTEND=0 ;;
  --frontend|--frontend-only) WANT_BACKEND=0 ;;
  "") ;;
  *) echo "usage: ./run-dev.sh [--backend | --frontend]"; exit 2 ;;
esac

# --- preflight -------------------------------------------------------------

if [[ ! -x "$PY" ]]; then
  echo "No virtualenv at $ROOT/.venv. Create one:"
  echo "  python3 -m venv .venv && .venv/bin/pip install -r requirements.txt"
  exit 1
fi

if [[ $WANT_FRONTEND -eq 1 && ! -d "$ROOT/frontend/node_modules" ]]; then
  echo "Frontend dependencies are not installed:"
  echo "  cd frontend && npm install"
  exit 1
fi

port_busy() { lsof -ti tcp:"$1" >/dev/null 2>&1; }

for spec in "$WANT_BACKEND:$PORT:backend:TTC_PORT" "$WANT_FRONTEND:$WEB_PORT:frontend:TTC_WEB_PORT"; do
  IFS=: read -r want port name var <<< "$spec"
  if [[ $want -eq 1 ]] && port_busy "$port"; then
    echo "Port $port is already in use, so the $name cannot start."
    echo "  ./stop-dev.sh          if it is a leftover from an earlier run"
    echo "  $var=<other> ./run-dev.sh   to use a different port"
    exit 1
  fi
done

# Some machines export SSL_CERT_FILE pointing at a path that no longer exists,
# which breaks every HTTPS call. The Python entrypoint repairs this itself
# (backend/app/env_fix.py); this mirrors it for anything started from here.
if [[ -n "${SSL_CERT_FILE:-}" && ! -f "${SSL_CERT_FILE}" ]]; then
  export SSL_CERT_FILE="$("$PY" -c 'import certifi;print(certifi.where())')"
  echo "[env] repaired stale SSL_CERT_FILE -> $SSL_CERT_FILE"
fi

if [[ $WANT_BACKEND -eq 1 && ! -f "$ROOT/backend/.env" ]]; then
  echo "[note] backend/.env not found, so new runs will be refused."
  echo "[note] The bundled runs are still fully explorable without a key."
fi

mkdir -p "$ROOT/logs"
PIDS=()
cleanup() {
  echo ""
  echo "stopping..."
  for pid in "${PIDS[@]:-}"; do kill "$pid" 2>/dev/null || true; done
  wait 2>/dev/null || true
}
trap cleanup EXIT INT TERM

# Generous, because first start can be very slow on a cloud-synced folder: macOS
# evicts file contents and re-downloads them on first read, so importing a few
# hundred library files can take minutes the first time and seconds thereafter.
# See "Slow first start" in README.md.
wait_for() {  # wait_for <url> <label>
  local waited=0
  for i in $(seq 1 240); do
    if curl -s -o /dev/null --max-time 2 "$1"; then echo "  ok  $2  (${waited}s)"; return 0; fi
    sleep 1
    waited=$((waited + 1))
    if [[ $waited -eq 20 ]]; then
      echo "  ... still starting. If this is the first run after a while, the files"
      echo "      are probably being re-downloaded from iCloud. See README, Slow first start."
    fi
  done
  echo "  FAILED  $2 did not come up within ${waited}s, see logs/"
  return 1
}

# --- start -----------------------------------------------------------------

if [[ $WANT_BACKEND -eq 1 ]]; then
  echo "starting FastAPI backend..."
  "$PY" -m uvicorn backend.app.main:app --host 127.0.0.1 --port "$PORT" \
    > "$ROOT/logs/backend.log" 2>&1 & PIDS+=($!)
  wait_for "http://127.0.0.1:$PORT/api/health" "backend   http://127.0.0.1:$PORT"
fi

if [[ $WANT_FRONTEND -eq 1 ]]; then
  echo "starting Next.js frontend..."
  ( cd "$ROOT/frontend" \
    && BACKEND_URL="http://127.0.0.1:$PORT" PORT="$WEB_PORT" npm run dev \
    > "$ROOT/logs/frontend.log" 2>&1 ) & PIDS+=($!)
  wait_for "http://127.0.0.1:$WEB_PORT" "frontend  http://localhost:$WEB_PORT"
fi

echo ""
if [[ $WANT_FRONTEND -eq 1 ]]; then
  echo "  open http://localhost:$WEB_PORT"
else
  echo "  API at http://127.0.0.1:$PORT/api/health  (docs at /docs)"
fi
echo "  logs in ./logs/    stop with Ctrl-C, or ./stop-dev.sh from another shell"
echo ""
wait
