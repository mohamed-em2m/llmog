# React Web Console Migration Plan

## Objective

Migrate the Gradio GUI of **llmog** (LLM Object Detection Console) to a modern,
professional React web application while preserving every existing feature and the
Python backend.

- **Frontend:** React 19 + Vite + TypeScript + Tailwind CSS.
- **Backend:** existing `llmog` core stays intact; a new FastAPI layer (`llmog/api/`)
  exposes it.
- **Public access:** free Cloudflare quick tunnel (`cloudflared`) whose origin is a
  single FastAPI process serving both the SPA and `/api/*`. No internal port is exposed.
- **Gradio remains available** as a legacy entry point (`uv run detection-gui`).

## Current Application (source of truth)

Six Gradio tabs sharing one global endpoint mode (local llama.cpp / llama-cpp-python /
vLLM, or an external OpenAI-compatible API):

1. **Model / Endpoint** – start/stop servers, live status, logs, external API config.
2. **Batch Processing** – upload images, strict/hybrid/free categories, presets,
   rounds/temps/concurrency, full preprocessing, live queue + explorer, ZIP download.
3. **Draw & Recognize** – HTML5 canvas (box/brush/circle/eraser, zoom/pan, undo/redo,
   auto-recognize), VLM region classification, YOLO output.
4. **Prompts** – detector/judge templates with reset-to-default.
5. **Real-Time Detection** – webcam streaming, motion gate, trackers, video sampling,
   viewer/gallery.
6. **Real-Time Draw** – live camera canvas, freeze/flip, draw + classify.

Reusable backend pieces:

- `free_detection.agent.ObjectDetectionPipeline` (LangGraph Detector-Judge loop).
- `interface.batch.runner.run_batch_detection_gui` (batch engine + progress queue).
- `interface.batch.reclassification.classify_regions_gui` (region classification).
- `interface.realtime.handlers.process_single_frame` / `process_video_frames`.
- `interface.realtime.state.SessionDetector`, `resolve_endpoint`, pipeline cache.
- `interface.tab_server` server lifecycle helpers.
- `interface.viewer_utils` bbox→annotation converters and `build_prep_config`.
- `detection_viewer` payload contract, `servers.*`, `zip_results_folder`.
- Run output layout: `best_annotated.jpg`, `best_detections.json`, `history.json`.

## Target Architecture

```
Browser (React SPA)
   │  HTTPS + WSS, single origin
   ▼
Cloudflare edge ── free cloudflared quick tunnel ──▶ FastAPI :8000
                                                     ├── /api/*   REST + SSE + WebSocket
                                                     ├── /assets/* built React assets
                                                     └── existing llmog core (unchanged)
```

- React app and API are served from **one origin**, so there is no CORS, no exposed
  backend port, and relative API/WS URLs work through the tunnel.
- Dev mode uses Vite on `:5173` with `/api` + `/ws` proxied to `:8000`.
- Production uses the built SPA served by FastAPI with SPA fallback.

## Backend Implementation — `llmog/api/`

- `main.py` – FastAPI app factory, SPA static serving/catch-all, CLI entry point
  `detection-web`.
- `config.py` – env/config paths, upload limits, tunnel/token settings.
- `schemas.py` – Pydantic models for pipeline/preprocessing/category/realtime options.
- `state.py` – thread-safe settings store, batch job registry, subscriber queues,
  active-run lock.
- `security.py` – optional token auth (cookie + `X-API-Token`); static assets public.
- `routers/` – `meta`, `settings`, `server`, `uploads`, `batch`, `classify`, `realtime`,
  `files`.
- `services/` – endpoint resolution, batch adapter, structured region classification,
  video processing, media encoding / safe file serving.

### Reuse strategy (minimal additive changes)

1. **Batch** – call the existing `run_batch_detection_gui` generator. Add an optional
   `event_callback` keyword (default `None`) receiving structured snapshots
   (`started`, `progress`, `round`, `image_done`, `image_error`, `done`, `cancelled`,
   `error`). Existing Gradio yields/behavior stay identical. The API drives the
   generator in a worker thread and streams events over SSE.
2. **Draw / region classification** – extract the `classify_regions_gui` body into a
   structured core returning regions, row data, YOLO text, annotations, and discovered
   classes. The Gradio wrapper renders the same HTML from that result; the API returns
   JSON.
3. **Server control** – consume `start_server_wrapper` / `stop_server_wrapper` /
   `get_server_status_and_logs` / log helpers directly. No duplicate process management.
4. **Realtime webcam** – call `process_single_frame(..., same_window_on=True)` per
   WebSocket frame, reusing `SessionDetector`, motion gate, tracker, VLM submission.
5. **Video** – call `process_video_frames` with a progress callable; convert frames to
   JPEG URLs and annotations to JSON.
6. **Pipeline** – keep `ObjectDetectionPipeline`, `build_prep_config`,
   `detections_to_yolo`, `zip_results_folder`, `_cache_*`, `draw_grid` as-is.

Files touched outside `llmog/api/`: `pyproject.toml`, the two additive hooks above,
docs, scripts, `.gitignore`.

### API surface

| Area | Endpoints |
|---|---|
| Meta | `GET /api/health`, `GET /api/meta` (presets, tracker algorithms, defaults, sample image) |
| Settings | `GET/PUT /api/settings`, `POST /api/settings/test-endpoint`, auth endpoints |
| Server | `GET /api/server/status`, `GET/DELETE /api/server/logs`, `GET /api/server/logs/download`, `POST /api/server/start` + SSE events, `POST /api/server/stop` |
| Uploads | `POST /api/uploads` (multi-file, validated, thumbnails), `DELETE /api/uploads/{id}` |
| Batch | `POST /api/batch/runs`, `GET /api/batch/runs`, `GET /api/batch/runs/{id}`, `GET .../events` (SSE), `POST .../cancel`, `GET .../images/{stem}/source`, `GET .../images/{stem}/detail`, `GET .../download` |
| Classify | `POST /api/classify/regions` (image + regions + options), `GET /api/sample-image` |
| Realtime | `WS /api/realtime/stream` (binary JPEG frames + JSON config/results), `POST /api/realtime/video` + SSE progress/result |
| Files | Range-capable file serving for run clips/zips with path validation |

**SSE:** heartbeat every 15s, `Cache-Control: no-cache`, `X-Accel-Buffering: no`,
replay of terminal events, client retry/backoff. Cloudflare supports SSE and WebSocket
on quick tunnels.

**Security/robustness:** upload size/type validation via Pillow, safe run/stem path
resolution, masked API keys persisted `0600`, single active batch run, cancellation via
the existing global event, graceful job failure events, no server-rendered HTML passed
to React.

## Frontend Implementation — `web/`

### Stack

- Vite + React 19 + TypeScript
- Tailwind CSS with CSS-variable theming
- Radix UI primitives (shadcn-style local components)
- `react-router-dom` for deep-linkable routes
- `@tanstack/react-query` for polling/caching
- `lucide-react` icons
- Self-hosted Inter + JetBrains Mono via `@fontsource`
- Custom canvas implementations for viewer and draw editor (no heavy canvas dependency)

### Routes / layout

`/endpoint`, `/batch`, `/draw`, `/prompts`, `/realtime`, `/realtime-draw`

- Persistent shell: sidebar (collapsible / mobile drawer), top bar with global endpoint
  mode, server health badge, tunnel/connection indicator, theme toggle.
- Responsive: two-column workspaces collapse to stacked panes; canvas/viewer keep fixed
  aspect ratios; touch drawing supported.
- Dark and light themes; professional editorial layout, subtle borders, clear hierarchy,
  skeleton loaders, empty states, inline errors, toasts.

### Shared components

- `DetectionViewer` – canvas, zoom/pan/fit/maximize, annotation list, score filter, label
  colors, bbox/mask/keypoint support, keyboard shortcuts.
- `DrawCanvas` – box/brush/circle/eraser, zoom/pan, undo/redo, drag/drop/paste, region
  chips, auto-recognize, keyboard shortcuts.
- `CategoryPanel` – strict/hybrid/free, presets, definitions, dynamic placeholders.
- `PreprocessingPanel` – every current option: short edge, pad, custom resize, contrast,
  gamma, denoise, sharpen, white balance, grid style/step/width/font/colors, SoM, tiling,
  crop-verify, pixel bounds.
- `UploadDropzone`, `BatchQueue`, `BatchProgress`, `BatchExplorer`, `BatchDetailTabs`,
  `EndpointForm`, `ServerAdvancedForm`, `PromptsEditor`, `CameraStream`,
  `VideoProcessor`, `YoloOutput`, `CopyButton`.

### Feature parity

Preserve every existing input, output, workflow, and default without changing pipeline
semantics:

- Global endpoint mode governs all tabs.
- Batch run/cancel, queue removal, live per-round explorer, ZIP, YOLO behavior.
- Draw manual/auto modes, region request modes (`sequential`/`parallel`/`batched`),
  confidence filtering, YOLO mapping.
- Realtime motion gate, sensitivity, stale refresh, tracker selection, temperature,
  preprocessing; video sampling capped at 60 frames.
- Real-Time Draw camera start/freeze/flip/stop, upload/sample, classification.
- Prompt templates editable/resettable and sent to the batch pipeline.

**UX improvements:** URL-addressable tabs, restored settings after reload, rehydrated
completed runs from disk, live connection banners, clearer errors, copy/download actions,
responsive mobile layouts.

## Cloudflare Tunnel + Automation

### Scripts

- `scripts/setup_web.sh`
  - Verify `uv`, Python, Node ≥ 20, npm.
  - Run `uv sync`, `npm ci/install`, frontend typecheck/build.
  - Download the correct `cloudflared` binary into `.tools/` if missing, verify.
  - Check API imports, optionally run tests.
  - Create `logs/`, `gui_runs/`, print next steps.
- `scripts/start_web.sh`
  - Start FastAPI on `127.0.0.1:8000` (single worker).
  - Wait for `/api/health`; on failure print backend logs and exit cleanly.
  - Start `cloudflared tunnel --url http://127.0.0.1:8000 --no-autoupdate`.
  - Parse and print the public `https://*.trycloudflare.com` URL, local URL, auth note.
  - Support `--no-tunnel`, `--port`, `--require-tunnel`, and named-tunnel
    `--token`/`CLOUDFLARE_TUNNEL_TOKEN`.
  - Trap SIGINT/SIGTERM and clean up both processes; write logs and PID files; never
    expose the backend directly.
- `scripts/dev_web.sh` – Vite dev server + backend + Vite proxy.

### Documentation

- `docs/web.md` – architecture, API reference, env vars, quick/named tunnel setup,
  webcam-over-HTTPS notes, upload limits, security/token usage, troubleshooting
  (502, SSE buffering, WS failures, port conflicts), development workflow.
- README updated: React web console is the primary UI, Gradio is legacy.
- AGENTS.md updated with new package, entry point, scripts, routes, test commands.

### Environment variables

`LLMOG_WEB_HOST`, `LLMOG_WEB_PORT`, `LLMOG_WEB_TOKEN`, `LLMOG_EXTERNAL_API_URL`,
`LLMOG_EXTERNAL_API_KEY`, `LLMOG_EXTERNAL_API_MODEL`, `LLMOG_TUNNEL_TOKEN`,
`LLMOG_PUBLIC_URL`, `LLMOG_CLOUDFLARED`, `LLMOG_MAX_UPLOAD_MB`, `LLMOG_NO_TUNNEL`.

## Testing and Verification

1. **Existing tests:** `uv run pytest -q` before/after; only the two known pre-existing
   failures (`test_pipeline_execution_tiled`, `test_load_image_variants`) allowed.
2. **New backend tests:** settings/auth, uploads, batch callback/parser, detail/ZIP,
   structured classification, realtime WS, SSE keepalive, path traversal, cancellation,
   error paths.
3. **Frontend:** `npm run typecheck`, `npm run lint`, `npm run test` (Vitest/RTL),
   `npm run build`.
4. **Full integration with a fake VLM:** run a local OpenAI-compatible stub; exercise
   batch, draw classification, realtime WS, and video through the real pipeline.
5. **Tunnel test:** start `cloudflared`, then verify through the public URL: `GET /` and
   hashed assets, `/api/health`, `/api/meta`, multipart upload, batch SSE, ZIP download,
   WebSocket frames and `wss://` box responses, draw classification and YOLO response.
6. **Browser smoke test:** Playwright (if installable) for navigation, uploads, canvas
   drawing, responsive/mobile viewport, console errors, screenshots.

## Implementation Phases

### Phase 1 — Backend foundation

Create `llmog/api/` with FastAPI app, SPA serving, `/assets` caching, SPA fallback,
`detection-web` entry point; Pydantic schemas; settings store; optional token auth;
health/meta/settings endpoints and endpoint connectivity test.

**Verify:** API imports, health/meta/settings/auth tests, SPA fallback does not shadow
`/api`.

### Phase 2 — Server control + Endpoint page

Reuse server lifecycle helpers; start server as a background job with SSE phase/log
events; structured status response. React `/endpoint` page with local/external
segmented control, model/backend selections, advanced llama/vLLM fields, external API
form, live status card, log console. Global header badge polling every 5s.

**Verify:** start/stop mocked managers, SSE phases, external mode form, logs, no API key
leakage.

### Phase 3 — Uploads + Batch

`POST /api/uploads` with validation/thumbnails/tokens; batch run registry, single-active
lock, SSE snapshots, cancel; additive `event_callback` hook; live detail from
`state.batch_cache`; completed detail/source/grid/ZIP from `gui_runs/run_*`; disk
rehydration. React `/batch` with upload queue, category/pipeline/preprocessing panels,
run/stop, progress, queue monitor, explorer, diagnostics tabs, ZIP. React
`DetectionViewer`.

**Verify:** batch run against fake VLM through SSE, per-round explorer, cancellation,
ZIP, YOLO semantics, cache eviction/rehydration.

### Phase 4 — Draw & Recognize

Extract structured classification core; `POST /api/classify/regions`; `GET
/api/sample-image`. React `/draw` with `DrawCanvas` port (all tools, zoom/pan, undo/redo,
drag-drop/paste, sample/upload, auto/manual recognize, shortcuts), result viewer,
structured results table, YOLO copy panel, class mode/presets/definitions, confidence,
padding, request modes.

**Verify:** region math, auto mode, YOLO mapping, all three request modes,
clear/undo/redo.

### Phase 5 — Realtime + Real-Time Draw

`WS /api/realtime/stream` with binary JPEG frames + JSON config/results, per-connection
`SessionDetector`, `process_single_frame(..., same_window_on=True)`, motion
gate/tracker/VLM submit; `POST /api/realtime/video` + SSE, reusing
`process_video_frames`. React `/realtime` camera start/stop, WS frame loop, HUD/FPS/
latency, tracker/motion/stale/temp controls, same-window toggle, video gallery/last
frame. React `/realtime-draw` camera start/freeze/resume/flip/stop, upload/sample, draw,
recognize, settings, result viewer/table/YOLO.

**Verify:** WS through tunnel, motion gate, video cap, camera failure states, cleanup.

### Phase 6 — Prompts + UX polish

`/prompts` dual editor with reset-to-default, variable legend, unsaved indicator;
templates sent to batch. Loading skeletons, empty/error states, toasts, connection
banners, retry actions, responsive/mobile layouts, touch support, settings persistence,
deep links, accessibility/focus, warm light/dark themes.

### Phase 7 — Tunnel, scripts, docs

`scripts/setup_web.sh`, `scripts/start_web.sh`, `scripts/dev_web.sh`, `docs/web.md`,
README and AGENTS.md updates, `pyproject.toml` dependency/entry-point/package updates,
lock update.

### Phase 8 — Verification

Existing + new backend tests, frontend typecheck/lint/test/build, fake-VLM integration,
public tunnel test, Playwright smoke test, docs update with actual tunnel URL and
caveats.

## Files Created / Modified

**New:** `llmog/api/**`, `web/**`, `scripts/setup_web.sh`, `scripts/start_web.sh`,
`scripts/dev_web.sh`, `docs/web.md`, `docs/web-migration-plan.md`, API/frontend tests,
optional fake-VLM integration fixture.

**Additive only:** `interface/batch/runner.py` event callback,
`interface/batch/reclassification.py` structured core, `pyproject.toml`, README,
AGENTS.md, `.gitignore`.

**Unchanged:** `free_detection`, `auto_annotation`, `image_classification`, `servers`,
`detection_viewer`, existing Gradio tabs and `detection-gui`.

## Definition of Done

- `uv run detection-web` serves the React app and API.
- `./scripts/setup_web.sh && ./scripts/start_web.sh` starts everything and prints a
  working Cloudflare URL.
- All six workflows match current Gradio behavior.
- REST, uploads, SSE, downloads, and WebSocket traffic work through the tunnel.
- Startup failures are handled with actionable messages.
- No new test failures; docs and automation complete.
