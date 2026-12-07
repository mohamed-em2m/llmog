#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
# setup_web.sh — one-shot installer for the React web console.
#
# Installs/verifies:
#   * Python deps (fastapi / uvicorn / python-multipart) via uv
#   * Node.js (portable download if missing) and frontend node_modules
#   * cloudflared (portable binary for the free quick tunnel)
#   * an optional access token at .web_data/web_token
#   * the production frontend build (web/dist)
#
# Usage:
#   ./scripts/setup_web.sh                 # install everything + token + build
#   ./scripts/setup_web.sh --no-auth       # no token (open local access)
#   ./scripts/setup_web.sh --skip-build    # skip npm build
#   ./scripts/setup_web.sh --no-tunnel     # skip cloudflared download
# ─────────────────────────────────────────────────────────────────────────────
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

AUTH=1
BUILD=1
TUNNEL=1
for arg in "$@"; do
  case "$arg" in
    --no-auth) AUTH=0 ;;
    --skip-build) BUILD=0 ;;
    --no-tunnel) TUNNEL=0 ;;
    -h|--help)
      grep '^#' "$0" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    *) echo "Unknown option: $arg" >&2; exit 2 ;;
  esac
done

log()  { printf '\033[1;36m[setup]\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33m[setup]\033[0m %s\n' "$*" >&2; }
fail() { printf '\033[1;31m[setup]\033[0m %s\n' "$*" >&2; exit 1; }

PY="$ROOT/.venv/bin/python"
DATA_DIR="$ROOT/.web_data"
mkdir -p "$DATA_DIR" "$ROOT/.web_logs" "$ROOT/.tools" "$ROOT/.bin"

# ── 1. Python environment ────────────────────────────────────────────────────
if [[ ! -x "$PY" ]]; then
  log "Creating Python virtualenv (uv sync)…"
  command -v uv >/dev/null 2>&1 || fail "uv is not installed. Install it: https://docs.astral.sh/uv/"
  uv sync || fail "uv sync failed."
fi

if ! "$PY" -c "import fastapi, uvicorn, multipart" >/dev/null 2>&1; then
  log "Installing Python web dependencies…"
  command -v uv >/dev/null 2>&1 || fail "uv is not installed."
  uv sync || fail "uv sync failed while installing web dependencies."
fi
"$PY" -c "import fastapi, uvicorn, multipart" || fail "Python web deps still missing."
log "Python web dependencies OK."

# ── 2. Node.js ───────────────────────────────────────────────────────────────
need_node=1
if command -v node >/dev/null 2>&1; then
  NODE_MAJOR="$(node -p 'process.versions.node.split(".")[0]' 2>/dev/null || echo 0)"
  if [[ "$NODE_MAJOR" -ge 18 ]]; then
    need_node=0
    log "Node.js $(node -v) detected."
  fi
fi

export PATH="$ROOT/.tools/node/bin:$PATH"
if [[ "$need_node" -eq 1 ]]; then
  NODE_VERSION="v22.14.0"
  ARCH="$(uname -m)"
  case "$ARCH" in
    x86_64|amd64) NODE_ARCH="x64" ;;
    aarch64|arm64) NODE_ARCH="arm64" ;;
    *) fail "Unsupported architecture for Node download: $ARCH" ;;
  esac
  URL="https://nodejs.org/dist/${NODE_VERSION}/node-${NODE_VERSION}-linux-${NODE_ARCH}.tar.xz"
  log "Downloading portable Node ${NODE_VERSION}…"
  if command -v curl >/dev/null 2>&1; then
    curl -fsSL "$URL" -o "$ROOT/.tools/node.tar.xz" || fail "Node download failed."
  else
    wget -q "$URL" -O "$ROOT/.tools/node.tar.xz" || fail "Node download failed."
  fi
  rm -rf "$ROOT/.tools/node"
  mkdir -p "$ROOT/.tools/node"
  tar -xJf "$ROOT/.tools/node.tar.xz" -C "$ROOT/.tools/node" --strip-components=1
  rm -f "$ROOT/.tools/node.tar.xz"
  node -v >/dev/null 2>&1 || fail "Portable Node install failed."
  log "Portable Node $(node -v) ready in .tools/node."
fi

# ── 3. Frontend dependencies + build ────────────────────────────────────────
if [[ ! -d "$ROOT/web/node_modules" ]]; then
  log "Installing frontend dependencies…"
  (cd "$ROOT/web" && npm install --no-audit --no-fund) || fail "npm install failed."
else
  log "Frontend dependencies already installed."
fi

if [[ "$BUILD" -eq 1 ]]; then
  log "Building production frontend…"
  (cd "$ROOT/web" && npm run build) || fail "Frontend build failed."
  log "Frontend build ready at web/dist."
fi

# ── 4. cloudflared ──────────────────────────────────────────────────────────
if [[ "$TUNNEL" -eq 1 ]]; then
  if [[ -x "$ROOT/.bin/cloudflared" ]]; then
    log "cloudflared already installed."
  elif command -v cloudflared >/dev/null 2>&1; then
    log "Using system cloudflared: $(command -v cloudflared)"
    ln -sf "$(command -v cloudflared)" "$ROOT/.bin/cloudflared"
  else
    ARCH="$(uname -m)"
    case "$ARCH" in
      x86_64|amd64) CF_ARCH="amd64" ;;
      aarch64|arm64) CF_ARCH="arm64" ;;
      *) fail "Unsupported architecture for cloudflared: $ARCH" ;;
    esac
    URL="https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-${CF_ARCH}"
    log "Downloading cloudflared…"
    if command -v curl >/dev/null 2>&1; then
      curl -fsSL "$URL" -o "$ROOT/.bin/cloudflared" || fail "cloudflared download failed."
    else
      wget -q "$URL" -O "$ROOT/.bin/cloudflared" || fail "cloudflared download failed."
    fi
    chmod +x "$ROOT/.bin/cloudflared"
    "$ROOT/.bin/cloudflared" --version >/dev/null 2>&1 || fail "cloudflared is not executable."
    log "cloudflared installed."
  fi
else
  log "Skipping cloudflared (--no-tunnel)."
fi

# ── 5. Access token ─────────────────────────────────────────────────────────
TOKEN_FILE="$DATA_DIR/web_token"
if [[ "$AUTH" -eq 1 ]]; then
  if [[ ! -s "$TOKEN_FILE" ]]; then
    "$PY" - <<'PY'
import secrets, pathlib
path = pathlib.Path(".web_data/web_token")
path.parent.mkdir(parents=True, exist_ok=True)
path.write_text(secrets.token_urlsafe(24), encoding="utf-8")
path.chmod(0o600)
PY
  fi
  log "Access token: $(cat "$TOKEN_FILE")"
  log "Stored at .web_data/web_token (chmod 600)."
else
  rm -f "$TOKEN_FILE"
  log "Access token disabled (--no-auth). Do not expose this console publicly."
fi

log "Setup complete."
log "Start it with: ./scripts/start_web.sh"
if [[ "$TUNNEL" -eq 1 ]]; then
  log "A free public URL will be printed when the tunnel connects."
fi
