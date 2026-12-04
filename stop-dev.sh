#!/usr/bin/env bash
#
# Stop services started by run-dev.sh, including ones left over from a previous
# session where Ctrl-C did not reach them.
#
#   ./stop-dev.sh

set -uo pipefail
cd "$(dirname "$0")"
PORT="${TTC_PORT:-8010}"
WEB_PORT="${TTC_WEB_PORT:-3001}"

stopped=0
for spec in "$PORT:backend" "$WEB_PORT:frontend"; do
  IFS=: read -r port name <<< "$spec"
  pids=$(lsof -ti tcp:"$port" 2>/dev/null || true)
  if [[ -n "$pids" ]]; then
    # shellcheck disable=SC2086
    kill $pids 2>/dev/null || true
    echo "stopped $name on port $port"
    stopped=1
  fi
done

pkill -f "run-dev.sh" 2>/dev/null && echo "stopped run-dev.sh" && stopped=1

sleep 1
for spec in "$PORT:backend" "$WEB_PORT:frontend"; do
  IFS=: read -r port name <<< "$spec"
  if lsof -ti tcp:"$port" >/dev/null 2>&1; then
    echo "WARNING: something is still listening on port $port"
  fi
done

[[ $stopped -eq 0 ]] && echo "nothing was running on ports $PORT or $WEB_PORT"
exit 0
