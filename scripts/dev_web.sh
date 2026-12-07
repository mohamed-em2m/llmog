#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
# dev_web.sh — hot-reload development for the React console.
#
#   ./scripts/dev_web.sh
#
# Runs:
#   * uvicorn --reload on :8000  (API + SPA fallback)
#   * Vite dev server on :5173   (proxies /api to :8000, including WebSockets)
#
# Open http://localhost:5173. No tunnel is started in dev mode.
# ─────────────────────────────────────────────────────────────────────────────
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PY="$ROOT/.venv/bin/python"
[[ -x "$PY" ]] || { echo "Run ./scripts/setup_web.sh first." >&2; exit 1; }
command -v node >/dev/null 2>&1 || export PATH="$ROOT/.tools/node/bin:$PATH"

mkdir -p "$ROOT/.web_logs"
BACKEND_PID=""
cleanup() {
  [[ -n "$BACKEND_PID" ]] && kill "$BACKEND_PID" 2>/dev/null || true
  wait 2>/dev/null || true
}
trap cleanup EXIT INT TERM

echo "[dev] Backend: http://127.0.0.1:8000"
"$PY" -m uvicorn api.main:app --host 127.0.0.1 --port 8000 --reload \
  >"$ROOT/.web_logs/backend-dev.log" 2>&1 &
BACKEND_PID=$!

echo "[dev] Frontend: http://localhost:5173"
(cd "$ROOT/web" && npm run dev)
