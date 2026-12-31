# React Web Console

A modern React + TypeScript front-end and FastAPI back-end for the LLM object
detection console. The Python detection pipeline, Gradio UI and every CLI entry
point remain intact — the web console is an additional, primary interface that
reuses the same engine.

```
Browser (React SPA)
   │  relative /api/*  +  WebSocket  +  SSE
   ▼
FastAPI (api.main:app)  ── serves web/dist + /api
   │
   ├── interface.batch.runner.run_batch_detection_gui   (batch engine, unchanged)
   ├── interface.batch.reclassification.*               (region classify)
   ├── interface.realtime.handlers.process_single_frame  (webcam)
   ├── interface.realtime.handlers.process_video_frames  (video)
   ├── servers + interface.tab_server                    (local VLM lifecycle)
   └── settings_store / config                           (persistence)
   ▼
OpenAI-compatible VLM (local llama.cpp/vLLM or any external API)
or OpenRouter Decisions API (decision models such as Jev, optional)
```

Everything is served from **one origin**, so there is no CORS, no hard-coded
backend port in the browser, and a single Cloudflare tunnel covers the SPA,
API, uploads, downloads, SSE and WebSocket.

## Feature parity

| Gradio tab | React route | Notes |
| --- | --- | --- |
| Model / Endpoint | `/endpoint` | Local server lifecycle, external API test, Decisions API endpoint, logs |
| Batch Processing | `/batch` | Uploads, folder/archive and Kaggle/Hugging Face/Roboflow/path/URL dataset import, queued batches, categories, rounds, preprocessing, live grid (SSE), detail viewer, ZIP |
| Draw & Recognize | `/draw` | Canvas drawing, crop classify (sequential / parallel / batched), YOLO output |
| Prompts | `/prompts` | Detector/judge template overrides |
| Real-Time Detection | `/realtime` | Webcam over WebSocket, tracker/motion gate, video sampling |
| Real-Time Draw | `/realtime-draw` | Camera freeze-frame + draw + classify |

Defaults, category presets, preprocessing options, prompt defaults and output
layouts are read from the existing Python code (`CATEGORY_PRESETS`,
`MODEL_PRESETS`, `settings_store.DEFAULTS`, batch runner) so the two UIs stay in
sync.

## Requirements

* Python 3.12+ and [`uv`](https://docs.astral.sh/uv/)
* Node.js 18+ (the setup script can download a portable Node 22 into `.tools/`)
* `cloudflared` for the public tunnel (downloaded automatically into `.bin/`)
* A running VLM: either the built-in local server or an OpenAI-compatible API;
  or an OpenRouter API key for the optional Decisions API mode

## Setup

```bash
./scripts/setup_web.sh            # deps + token + frontend build + cloudflared
./scripts/setup_web.sh --no-auth  # no token (local/private networks only)
./scripts/setup_web.sh --skip-build
./scripts/setup_web.sh --no-tunnel
```

The script is idempotent. It:

1. ensures the `.venv` exists and `fastapi`, `uvicorn`, `python-multipart` import;
2. finds Node 18+ or installs a portable Node 22 in `.tools/node`;
3. runs `npm install` in `web/` and builds `web/dist`;
4. installs `cloudflared` in `.bin/` (or links a system install);
5. writes an access token to `.web_data/web_token` (mode `600`) unless
   `--no-auth` was passed.

## Start

```bash
./scripts/start_web.sh                    # backend + free quick tunnel
./scripts/start_web.sh --no-tunnel        # local only
./scripts/start_web.sh --require-tunnel   # fail instead of local fallback
./scripts/start_web.sh --port 8001        # custom internal port
./scripts/start_web.sh --no-auth          # disable token auth
CLOUDFLARE_TUNNEL_TOKEN=… ./scripts/start_web.sh   # named tunnel
```

`start_web.sh` binds uvicorn to `127.0.0.1` only, waits for `/api/health`, then
starts `cloudflared tunnel --url http://127.0.0.1:<port>`. If `cloudflared` is
missing it downloads it into `.bin/cloudflared` automatically. It prints:

```
Local URL : http://127.0.0.1:8000
Cloudflare Tunnel URL: https://<random>.trycloudflare.com
Access token: <token>
```

When the tunnel is active, the React header also shows a clickable **Tunnel**
badge pointing at the public URL; the URL is published via `/api/meta` and
`/api/tunnel` from `.web_data/tunnel_url`.

Press `Ctrl+C` to stop the backend and tunnel together. Logs live in
`.web_logs/backend.log` and `.web_logs/tunnel.log`.

> Quick tunnels get a random `*.trycloudflare.com` hostname each start. Use a
> named tunnel (`CLOUDFLARE_TUNNEL_TOKEN`) if you need a stable hostname.

## Development

```bash
./scripts/dev_web.sh
```

Runs uvicorn with `--reload` on `:8000` and Vite on `:5173`. Vite proxies
`/api` (including WebSockets) to the backend, so relative URLs keep working.

Frontend scripts:

```bash
cd web
npm run dev        # Vite
npm run typecheck  # tsc --noEmit
npm run build      # production build into web/dist
```

## Authentication

Token auth is optional and on by default:

* Token source (first match): `LLMOG_WEB_TOKEN` env var, then
  `.web_data/web_token`.
* Static assets and the login screen stay public.
* Every `/api/*` route except `/api/health`, `/api/auth/login`,
  `/api/auth/session`, `/api/auth/logout` requires either:
  * the `llmog_web_session` cookie set by logging in, or
  * an `X-API-Token: <token>` header, or
  * a `?token=<token>` query parameter (for images, SSE and WebSocket).
* WebSocket upgrades validate the same token via query parameter, cookie or
  header before accepting.

## Configuration

Environment variables (all optional):

| Variable | Default | Purpose |
| --- | --- | --- |
| `LLMOG_WEB_HOST` | `127.0.0.1` | Bind host for the API |
| `LLMOG_WEB_PORT` | `8000` | Bind port |
| `LLMOG_WEB_TOKEN` | — | Access token override |
| `LLMOG_WEB_DIST` | `web/dist` | SPA build directory |
| `LLMOG_WEB_DATA` | `.web_data` | Uploads, settings, token, tunnel URL, video jobs |
| `LLMOG_RUNS_DIR` | `gui_runs` | Batch run output directory |
| `LLMOG_MAX_UPLOAD_MB` | `64` | Per-image upload limit |
| `LLMOG_MAX_BATCH_IMAGES` | `200` | Max images per batch |
| `LLMOG_MAX_IMPORT_MB` | `512` | Max download/archive size per dataset import |
| `LLMOG_MAX_IMPORT_FILES` | `LLMOG_MAX_BATCH_IMAGES` | Max images imported per source |
| `LLMOG_ALLOW_LOCAL_IMPORT` | `1` | Allow server-local path imports |
| `LLMOG_IMPORT_ROOTS` | project root (`os.pathsep`-separated) | Folders allowed for local path import |
| `LLMOG_IMPORT_ALLOW_PRIVATE_URLS` | `0` | Allow URL imports from private/loopback hosts |
| `LLMOG_PUBLIC_URL` | — | Optional public URL shown in metadata |
| `KAGGLE_USERNAME` / `KAGGLE_KEY` | — | Kaggle basic-auth credentials (fallback when not entered in the UI) |
| `KAGGLE_API_TOKEN` | — | Kaggle bearer token (e.g. `KGAT_…`) fallback |
| `HF_TOKEN` / `HUGGINGFACE_HUB_TOKEN` | — | Hugging Face token fallback for private/gated datasets |
| `ROBOFLOW_API_KEY` | — | Roboflow private API key fallback |

Persisted UI settings (endpoint mode, external API key, local launch flags,
categories, pipeline, draw, realtime, preprocessing, prompts, and optionally
dataset-provider tokens) live in `.web_data/web_settings.json`. Secrets are
masked when read by the browser and treated as unchanged when a masked value is
round-tripped.

### Grid coordinate modes

Two independent settings change how coordinates are requested and displayed:

- **Batch / Realtime → Preprocessing → Coordinate grid → Coordinate mode /
  Grid cells (N)** (local and external chat VLM paths): `numeric` keeps the
  0–1000 axis grid; `cell` draws an N×N grid labelled `col,row` (1..N,
  `(1,1)` top-left) and uses the grid-cell detector/realtime prompts. Parsed
  cell corners are converted back to standard `bbox_2d`.
- **Batch / Realtime → Preprocessing → Coordinate mode / Grid cells (N)**
  (shown when `endpoint_mode="decisions"`): `box` uses Jev Box questions
  (Jev 1.14+ required); `grid` asks four classification-only row/column Choice
  questions per instance and accepts any Decisions model. Defaults remain
  `box` / 10. The active value is summarized on the Model & Endpoint page.

### Decisions API endpoint mode

The **Model & Endpoint** page supports `endpoint_mode="decisions"` alongside
`local` and `external`. In this mode the backend uses
`llmog/decisions/` (`POST {decision_base_url}/decisions`) instead of an
OpenAI-compatible chat endpoint for classification, region/crop
reclassification, batch detection, realtime and Realtime Draw. Configure
`base_url`, `api_key`, `model` (default `typesafe/jev-1.14`), `min_confidence`,
`box_min_confidence`, `existence_threshold`, `timeout` and `retries`; the
Test button calls `/api/settings/test-endpoint` with `mode="decisions"`, lists
decisions+image models, and reports whether the selected model supports Box
questions. `OPENROUTER_API_KEY` is used when no key is stored.

Decisions mode is closed-set: Batch, Draw, Realtime and video requests reject
`free` strategy and `*` / empty category lists and require explicit classes.
Classification-only decision models can classify but fail clearly on Box-based
detection; Box detection requires Jev 1.14+ (`typesafe/jev-1.14` or
`~typesafe/jev-latest`). There is no Decisions Batch API. The Gradio console
continues to expose only Local/External endpoints.

Uploads are cached under `.web_data/uploads/<id>/` with the original filename,
`thumb.jpg` and `meta.json` (hash, dimensions, source) so images can be
re-selected without uploading again. Batch output keeps the exact Gradio
layout: `gui_runs/run_<id>/<stem>/` with `original*`, `best_annotated.jpg`,
`best_detections.json`, `history.json`, plus a ZIP per run.

### Dataset import and batch queue

The Batch page **Images** card accepts individual images, whole folders
(`webkitdirectory`/drag-drop), and `.zip`/`.tar`/`.tar.gz` archives directly.
The **Import dataset** panel supports provider tabs (**Auto**, **Path**,
**URL**, **Kaggle**, **Hugging Face**, **Roboflow**) and also imports:

* an allowlisted server folder (recursive by default) or image/archive path;
* a direct image URL, archive URL, or JSON manifest URL
  (`{"images": ["relative-or-absolute-url", ...]}` or a plain URL list);
* **Kaggle** datasets from `https://www.kaggle.com/datasets/<owner>/<dataset>`
  (or `owner/dataset[/version]`), using a username + API key or a `KGAT_…`
  bearer token, with an optional dataset version;
* **Hugging Face** datasets from
  `https://huggingface.co/datasets/<org>/<repo>[/tree|blob|resolve/<rev>/<path>]`
  or `hf://datasets/<org>/<repo>`, with revision/subfolder options, image and
  archive files, and Parquet image columns (when `pyarrow` is installed);
* **Roboflow** Universe exports from
  `https://universe.roboflow.com/<workspace>/<project>/dataset/<version>`, the
  shorthand `<workspace>/<project>[/<version>[/<format>]]`, or `roboflow://…`.
  Version is resolved when omitted; export format defaults to `coco`
  (`coco`, `yolov8`, `yolov11`, `voc`, `folder`). Roboflow may return `202` while
  preparing the archive before the signed download link is available.

With **Auto**, the provider is detected from Kaggle/Hugging Face/Roboflow links
and `provider://` prefixes; direct `http(s)://` links otherwise use the URL
importer and non-URLs use server paths. Selecting a provider tab exposes its
token/option fields and configured indicator. Tokens entered in the form apply
only to that import unless **Save token on server** is checked; saved tokens are
stored in `.web_data/web_settings.json` and returned masked. Resolution order
is request token → saved token → provider environment variable. Provider
requests are streamed into the temporary import directory within
`LLMOG_MAX_IMPORT_MB`, and credentials are only forwarded to the provider's
allowlisted hosts (never to unrelated redirect hosts).

Imports validate every image with Pillow, generate thumbnails, preserve
relative names, skip unreadable/unsafe/duplicate files (content-hash dedupe)
and return `{items, imported, skipped, skipped_count, total_scanned,
truncated, provider, ...}`. Imported images are added to the library, selected,
and can be queued automatically for processing. Archives reject traversal paths
and symlinks and enforce size/entry limits.

Batches run **FIFO, one at a time** through a single worker; additional
`POST /api/batch/runs` submissions are queued instead of failing with `409`.
Each queued job snapshots the endpoint/settings, appears in `/api/batch/runs`
with `status: "queued"` and 1-based queue display, and can be removed via the
cancel endpoint before it starts. Uploads referenced by a queued or running
batch cannot be deleted (`409`). Import auto-queue splits imported images into
chunks of `max_batch_images` when a source exceeds one batch.

## API overview

| Area | Endpoints |
| --- | --- |
| Meta | `GET /api/health`, `GET /api/meta`, `GET /api/sample-image`, `GET /api/tunnel` |
| Auth | `GET /api/auth/session`, `POST /api/auth/login`, `POST /api/auth/logout` |
| Settings | `GET/PUT /api/settings`, `POST /api/settings/test-endpoint` |
| Server | `GET /api/server/status`, `POST /api/server/start`, `POST /api/server/stop`, `GET/DELETE /api/server/logs`, `GET /api/server/events` |
| Uploads | `POST/GET /api/uploads`, `GET /api/uploads/{id}/source`, `GET /api/uploads/{id}/thumb`, `DELETE /api/uploads/{id}` |
| Datasets | `POST /api/datasets/import` (`{source, source_type: auto\|path\|url, provider: auto\|path\|url\|kaggle\|huggingface\|roboflow, version, format, revision, subpath, token, username, save_credentials, recursive, max_items}`), `POST /api/datasets/import-upload` (multipart archive/image) |
| Batch | `POST/GET /api/batch/runs`, `GET /api/batch/runs/{id}`, `GET /api/batch/runs/{id}/events` (SSE), `POST …/cancel`, `GET …/images/{stem}`, `GET …/images/{stem}/source`, `GET …/download`, `GET …/logs` |
| Classify | `POST /api/classify/regions` |
| Realtime | `WS /api/realtime/stream`, `POST /api/realtime/video`, `GET /api/realtime/video/{id}`, `GET …/events` (SSE), `GET …/frames/{i}`, `GET …/last-image` |

Interactive schema: `http://127.0.0.1:8000/api/docs`.

```bash
# Import a server folder, remote archive or manifest (auto-select in the UI;
# API returns the created upload items)
curl -X POST http://127.0.0.1:8000/api/datasets/import \
  -H 'Content-Type: application/json' \
  -d '{"source": "/data/datasets/defects", "source_type": "auto"}'

# Kaggle dataset (omit username/token to use KAGGLE_USERNAME/KAGGLE_KEY or saved creds)
curl -X POST http://127.0.0.1:8000/api/datasets/import \
  -H 'Content-Type: application/json' \
  -d '{"source": "https://www.kaggle.com/datasets/owner/dataset", "provider": "kaggle", "version": "1", "username": "owner", "token": "…"}'

# Hugging Face dataset (token optional for public datasets)
curl -X POST http://127.0.0.1:8000/api/datasets/import \
  -H 'Content-Type: application/json' \
  -d '{"source": "https://huggingface.co/datasets/org/repo", "provider": "huggingface", "revision": "main", "token": "hf_…"}'

# Roboflow export (format defaults to coco; version resolves when omitted)
curl -X POST http://127.0.0.1:8000/api/datasets/import \
  -H 'Content-Type: application/json' \
  -d '{"source": "workspace/project/1", "provider": "roboflow", "format": "coco", "token": "…"}'

# Upload a zip/tar dataset archive as multipart
curl -X POST http://127.0.0.1:8000/api/datasets/import-upload \
  -F 'file=@dataset.zip'
```

## Security notes

* The backend binds to loopback; only `cloudflared` is publicly reachable.
* A quick-tunnel URL is publicly resolvable while it runs. Keep token auth on
  and treat the printed token like a password.
* `--no-auth` is intended for trusted local networks only.
* API keys are stored locally in `.web_data/web_settings.json` (mode `600`)
  and masked in API responses.
* Local dataset path import is restricted to `LLMOG_IMPORT_ROOTS` (default:
  project root) and can be disabled with `LLMOG_ALLOW_LOCAL_IMPORT=0`. When
  exposing the console through a public tunnel, set this to an explicit
  data folder or disable it.
* URL and provider import block loopback/private/link-local/multicast targets
  by default (SSRF guard), follow at most 5 redirects (each re-validated), and
  enforce `LLMOG_MAX_IMPORT_MB` and per-image limits. Provider tokens are never
  included in API errors or logs and are stripped when a redirect leaves the
  provider's allowlisted hosts. Set `LLMOG_IMPORT_ALLOW_PRIVATE_URLS=1` only for
  trusted local networks.

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| `Frontend build not found` | `cd web && npm run build`, or re-run setup |
| `cloudflared not found` | `./scripts/setup_web.sh` (without `--no-tunnel`) |
| Tunnel prints no URL | Check `.web_logs/tunnel.log`; retry, quick tunnel names are random |
| Login loops | Confirm the token matches `.web_data/web_token`; clear the cookie |
| Batch stays queued | Batches run FIFO one at a time; check the queue list or `.web_logs/backend.log` |
| Dataset path rejected | Add its parent folder to `LLMOG_IMPORT_ROOTS` (or use folder/archive upload) |
| Dataset URL rejected | Private/local hosts are blocked by default; use a public URL or set `LLMOG_IMPORT_ALLOW_PRIVATE_URLS=1` |
| Kaggle/HF/Roboflow auth failed | Enter a token in that provider tab or set the matching env var; HF also offers a public-dataset indicator when no token is configured |
| Roboflow import times out while preparing | Keep waiting/retry, pick a smaller export format, or use a version explicitly; Roboflow returns `202` while building the archive |
| Webcam blocked | Browsers require HTTPS or localhost for `getUserMedia`; the tunnel provides HTTPS |
| Local server never becomes healthy | Open `/endpoint` → load logs; verify the model path/port |

## Tests

```bash
uv run pytest -q                     # backend suite (2 known pre-existing failures)
cd web && npm run typecheck          # frontend types
cd web && npm run build              # production bundle
```

The fake VLM used for local end-to-end checks lives in `scripts/fake_vlm.py`:

```bash
uv run python scripts/fake_vlm.py --port 9099
# then set the external endpoint to http://127.0.0.1:9099/v1
```

## Recent UI/UX & Theme Notes

- **Themes** (`web/src/index.css`, `web/src/state/AppContext.tsx`, `web/src/components/Layout.tsx`): Two appearance modes persisted in `localStorage` (`llmog.theme`) — **Unsloth** light (white/emerald green) and **Claude** dark (warm charcoal/terracotta). Switch via the sidebar Appearance control or the header theme button on mobile; legacy `terminal`/`midnight` values migrate to Claude dark.
- **App shell** (`web/src/components/Layout.tsx`, `web/src/components/ui.tsx`): Grouped sidebar navigation (Workspace / Live / Setup), page-level `PageHeader` action rows, and full-width underline tabs keep primary actions in a consistent place across pages. Theme switching is a single icon button (sun/moon) in the sidebar and mobile header, with no text labels. Batch processing displays images, then settings, with a single Start/Stop action in the header; results open in a side drawer and run history is a dropdown in the results header. Mobile keeps the bottom tab bar and adds header access to the theme toggle.
- **DetectionViewer** (`web/src/components/DetectionViewer.tsx`):
  - `Escape` exits maximized view; `Escape` in `Layout.tsx` closes the mobile drawer.
  - Hovering/clicking an annotation in the list highlights its box on the canvas and dims others.
  - Toolbar includes live zoom percentage readout and one-click **Copy visible annotations JSON**.
- **Toasts** (`web/src/state/AppContext.tsx`, `web/src/components/Layout.tsx`): `dismissToast(id)` + close (`×`) button on each toast.
- **RealtimeDrawPage** (`web/src/pages/RealtimeDrawPage.tsx`): Guards `navigator.mediaDevices?.getUserMedia` with a clear `"Camera access requires HTTPS or localhost."` toast.
- **BatchPage & EndpointPage**: `BatchPage.tsx` shows active/queued batches (`done / total`, percentage, queue list with per-job cancel) and dataset import (drop files/folders/archives plus Kaggle/Hugging Face/Roboflow/path/URL provider tabs with token/options and auto-queue checkbox, inline import summary); `EndpointPage.tsx` renders clickable model chips from connection test results.
