#!/usr/bin/env bash
set -euo pipefail
PORT=8765
if command -v lsof >/dev/null 2>&1; then
  pids="$(lsof -t -iTCP:${PORT} -sTCP:LISTEN || true)"
  if [ -n "${pids}" ]; then
    kill -9 ${pids} || true
  fi
fi
export FOODAI_CAMERA_INDEX="${FOODAI_CAMERA_INDEX:-0}"
exec python3 -m uvicorn app.main:app --host 127.0.0.1 --port ${PORT} --reload
