#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
# start_web.sh — start the React console, the FastAPI backend, and a free
# Cloudflare quick tunnel from a single command.
#
#   ./scripts/start_web.sh                 # local + public quick tunnel
#   ./scripts/start_web.sh --no-tunnel     # local only
#   ./scripts/start_web.sh --no-auth       # disable token auth
#   ./scripts/start_web.sh --port 8001     # custom internal port
#   CLOUDFLARE_TUNNEL_TOKEN=… ./scripts/start_web.sh   # named tunnel
#
# The backend binds to 127.0.0.1 only; cloudflared is the sole public ingress.
# ─────────────────────────────────────────────────────────────────────────────
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

HOST="127.0.0.1"
PORT="8000"
AUTH=1
TUNNEL=1
NAMED_TOKEN="${CLOUDFLARE_TUNNEL_TOKEN:-}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --host)
      shift
      HOST="${1:-127.0.0.1}"
      ;;
    --host=*) HOST="${1#*=}" ;;
    --port)
      shift
      PORT="${1:-8000}"
      ;;
    --port=*) PORT="${1#*=}" ;;
    --no-auth) AUTH=0 ;;
    --no-tunnel) TUNNEL=0 ;;
    --named-token)
      shift
      NAMED_TOKEN="${1:-}"
      ;;
    --named-token=*) NAMED_TOKEN="${1#*=}" ;;
    -h|--help) grep '^#' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
  shift
done

log()  { printf '\033[1;36m[start]\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33m[start]\033[0m %s\n' "$*" >&2; }
fail() { printf '\033[1;31m[start]\033[0m %s\n' "$*" >&2; exit 1; }

PY="$ROOT/.venv/bin/python"
[[ -x "$PY" ]] || fail "Virtualenv missing. Run ./scripts/setup_web.sh first."

if [[ ! -f "$ROOT/web/dist/index.html" ]]; then
  warn "Frontend build missing; running setup build…"
  "$ROOT/scripts/setup_web.sh" --skip-build --no-tunnel || fail "Setup failed."
  (cd "$ROOT/web" && npm run build) || fail "Frontend build failed."
fi

mkdir -p "$ROOT/.web_logs"

# ── Auth token ──────────────────────────────────────────────────────────────
TOKEN_FILE="$ROOT/.web_data/web_token"
if [[ "$AUTH" -eq 1 ]]; then
  if [[ ! -s "$TOKEN_FILE" ]]; then
    mkdir -p "$ROOT/.web_data"
    "$PY" - <<'PY'
import secrets, pathlib
p = pathlib.Path(".web_data/web_token")
p.parent.mkdir(parents=True, exist_ok=True)
p.write_text(secrets.token_urlsafe(24), encoding="utf-8")
p.chmod(0o600)
PY
  fi
  export LLMOG_WEB_TOKEN="$(cat "$TOKEN_FILE")"
else
  unset LLMOG_WEB_TOKEN || true
fi

# ── Local backend ───────────────────────────────────────────────────────────
BACKEND_PID=""
TUNNEL_PID=""
cleanup() {
  [[ -n "$TUNNEL_PID" ]] && kill "$TUNNEL_PID" 2>/dev/null || true
  [[ -n "$BACKEND_PID" ]] && kill "$BACKEND_PID" 2>/dev/null || true
  wait 2>/dev/null || true
}
trap cleanup EXIT INT TERM

log "Starting FastAPI backend on http://$HOST:$PORT …"
"$PY" -m uvicorn api.main:app --host "$HOST" --port "$PORT" \
  >"$ROOT/.web_logs/backend.log" 2>&1 &
BACKEND_PID=$!

ready=0
for _ in $(seq 1 60); do
  if curl -fsS --max-time 2 "http://$HOST:$PORT/api/health" >/dev/null 2>&1; then
    ready=1
    break
  fi
  if ! kill -0 "$BACKEND_PID" 2>/dev/null; then
    warn "Backend exited early. Last log lines:"
    tail -n 40 "$ROOT/.web_logs/backend.log" >&2 || true
    fail "Backend failed to start."
  fi
  sleep 0.5
done
[[ "$ready" -eq 1 ]] || { tail -n 40 "$ROOT/.web_logs/backend.log" >&2 || true; fail "Backend did not become healthy."; }
log "Backend healthy."

PUBLIC_URL=""
if [[ "$TUNNEL" -eq 1 ]]; then
  CF="$ROOT/.bin/cloudflared"
  if [[ ! -x "$CF" ]]; then
    if command -v cloudflared >/dev/null 2>&1; then
      CF="$(command -v cloudflared)"
    else
      warn "cloudflared not found; running local only. Re-run setup_web.sh."
      TUNNEL=0
    fi
  fi
fi

if [[ "$TUNNEL" -eq 1 ]]; then
  : >"$ROOT/.web_logs/tunnel.log"
  if [[ -n "$NAMED_TOKEN" ]]; then
    log "Starting named Cloudflare tunnel…"
    "$CF" tunnel --no-autoupdate run --token "$NAMED_TOKEN" \
      >>"$ROOT/.web_logs/tunnel.log" 2>&1 &
    TUNNEL_PID=$!

    NAMED_READY=0
    for _ in $(seq 1 60); do
      if grep -q 'Registered tunnel connection' "$ROOT/.web_logs/tunnel.log" 2>/dev/null; then
        NAMED_READY=1
        break
      fi
      if ! kill -0 "$TUNNEL_PID" 2>/dev/null; then
        warn "cloudflared exited early. Last log lines:"
        tail -n 30 "$ROOT/.web_logs/tunnel.log" >&2 || true
        break
      fi
      sleep 0.5
    done
    if [[ "$NAMED_READY" -eq 1 ]]; then
      log "Named tunnel connected (public hostname is managed in Cloudflare)."
    elif kill -0 "$TUNNEL_PID" 2>/dev/null; then
      warn "Named tunnel did not confirm a connection within 30s. Check .web_logs/tunnel.log."
    fi
  else
    log "Starting free Cloudflare quick tunnel…"
    "$CF" tunnel --no-autoupdate --url "http://$HOST:$PORT" \
      >>"$ROOT/.web_logs/tunnel.log" 2>&1 &
    TUNNEL_PID=$!

    for _ in $(seq 1 60); do
      PUBLIC_URL="$(grep -Eo 'https://[a-zA-Z0-9.-]+\.trycloudflare\.com' "$ROOT/.web_logs/tunnel.log" 2>/dev/null | head -n1 || true)"
      [[ -n "$PUBLIC_URL" ]] && break
      if ! kill -0 "$TUNNEL_PID" 2>/dev/null; then
        warn "cloudflared exited early. Last log lines:"
        tail -n 30 "$ROOT/.web_logs/tunnel.log" >&2 || true
        break
      fi
      sleep 0.5
    done
    if [[ -n "$PUBLIC_URL" ]]; then
      log "Public tunnel ready: $PUBLIC_URL"
    else
      warn "Tunnel did not report a public URL. Check .web_logs/tunnel.log."
    fi
  fi
fi

echo
echo "──────────────────────────────────────────────────────────────────────"
echo "  Local URL : http://$HOST:$PORT"
if [[ -n "$PUBLIC_URL" ]]; then
  echo "  Public URL: $PUBLIC_URL"
else
  echo "  Public URL: (disabled)"
fi
if [[ "$AUTH" -eq 1 ]]; then
  echo "  Access token: $LLMOG_WEB_TOKEN"
  echo "  (paste it into the console login screen)"
else
  echo "  Access token: disabled (--no-auth)"
fi
echo "──────────────────────────────────────────────────────────────────────"
echo "  Logs: .web_logs/backend.log  .web_logs/tunnel.log"
echo "  Press Ctrl+C to stop everything."
echo

# Keep the script alive so the trap cleans up; tail backend output.
tail -n 0 -f "$ROOT/.web_logs/backend.log" &
TAIL_PID=$!
wait "$BACKEND_PID" "$TAIL_PID" 2>/dev/null || true
