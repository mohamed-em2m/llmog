"""FastAPI web console for the LLM Object Detection Console.

The React SPA lives in ``web/`` and is served by this same process so that the
Cloudflare Tunnel exposes one origin (no CORS, no exposed backend port).
"""

from __future__ import annotations

__all__ = ["create_app"]


def create_app(*args, **kwargs):
    from .main import create_app as _create_app

    return _create_app(*args, **kwargs)
