"""FastAPI application factory + ``detection-web`` CLI entry point."""

from __future__ import annotations

import argparse
import logging
import mimetypes
import os
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from . import config, security
from .routers import (
    auth,
    batch,
    classify,
    datasets,
    meta,
    realtime,
    server,
    settings,
    uploads,
)

logger = logging.getLogger("detection_pipeline.web")


def _spa_index() -> Path:
    return config.WEB_DIST / "index.html"


def create_app() -> FastAPI:
    config.ensure_dirs()

    app = FastAPI(
        title="LLM Object Detection Console",
        version="1.0.0",
        docs_url="/api/docs",
        openapi_url="/api/openapi.json",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:3000",
            "http://127.0.0.1:3000",
        ],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.middleware("http")(security.auth_middleware)

    for router in (
        meta.router,
        auth.router,
        settings.router,
        server.router,
        uploads.router,
        datasets.router,
        batch.router,
        classify.router,
        realtime.router,
    ):
        app.include_router(router)

    assets_dir = config.WEB_DIST / "assets"
    if assets_dir.is_dir():
        app.mount("/assets", StaticFiles(directory=assets_dir), name="assets")

    @app.get("/favicon.ico", include_in_schema=False)
    def favicon():
        icon = config.WEB_DIST / "favicon.ico"
        if icon.is_file():
            return FileResponse(icon)
        return JSONResponse({}, status_code=204)

    @app.get("/", include_in_schema=False)
    def index():
        if _spa_index().is_file():
            return FileResponse(_spa_index(), media_type="text/html")
        return JSONResponse(
            {
                "detail": "Frontend build not found. Run `npm run build` in web/.",
                "web_dist": str(config.WEB_DIST),
            },
            status_code=503,
        )

    @app.get("/{full_path:path}", include_in_schema=False)
    def spa_fallback(full_path: str, request: Request):
        if full_path.startswith("api/") or full_path == "api":
            return JSONResponse({"detail": "Not found."}, status_code=404)
        # Serve real files (images, fonts) directly; otherwise SPA route.
        candidate = (config.WEB_DIST / full_path).resolve()
        try:
            candidate.relative_to(config.WEB_DIST.resolve())
        except ValueError:
            candidate = None
        if candidate is not None and candidate.is_file():
            media_type, _ = mimetypes.guess_type(str(candidate))
            return FileResponse(candidate, media_type=media_type)
        if _spa_index().is_file():
            return FileResponse(_spa_index(), media_type="text/html")
        return JSONResponse({"detail": "Frontend build not found."}, status_code=503)

    return app


app = create_app()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="detection-web",
        description="Launch the React web console + FastAPI backend.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--host", default=config.HOST)
    parser.add_argument("--port", type=int, default=config.PORT)
    parser.add_argument("--token", default="", help="Optional access token.")
    parser.add_argument("--reload", action="store_true", help="Auto-reload (dev).")
    args = parser.parse_args(argv)

    if args.token:
        os.environ["LLMOG_WEB_TOKEN"] = args.token
        config.WEB_TOKEN = args.token

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
    )

    import uvicorn

    uvicorn.run(
        "api.main:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        log_level="info",
    )


if __name__ == "__main__":  # pragma: no cover
    main()
