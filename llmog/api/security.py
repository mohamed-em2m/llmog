"""Optional token authentication for the public tunnel.

Static SPA assets stay public so the login screen can load. Every ``/api``
route except health/auth requires either the session cookie or ``X-API-Token``.
"""

from __future__ import annotations

import hmac

from fastapi import Request, WebSocket
from fastapi.responses import JSONResponse

from . import config, settings_store

PUBLIC_API_PATHS = {
    "/api/health",
    "/api/auth/login",
    "/api/auth/logout",
    "/api/auth/session",
}


def token_required() -> bool:
    return bool(settings_store.get_token())


def _matches(candidate: str | None) -> bool:
    expected = settings_store.get_token()
    if not expected:
        return True
    if not candidate:
        return False
    return hmac.compare_digest(candidate, expected)


def is_authorized(request: Request) -> bool:
    if not token_required():
        return True
    if _matches(request.query_params.get("token")):
        return True
    header = request.headers.get("x-api-token")
    if _matches(header):
        return True
    cookie = request.cookies.get(config.SESSION_COOKIE)
    return _matches(cookie)


async def auth_middleware(request: Request, call_next):
    path = request.url.path
    if path.startswith("/api/") and path not in PUBLIC_API_PATHS:
        if not is_authorized(request):
            return JSONResponse(
                {"detail": "Authentication required.", "code": "unauthorized"},
                status_code=401,
            )
    return await call_next(request)


def websocket_authorized(websocket: WebSocket) -> bool:
    if not token_required():
        return True
    token = websocket.query_params.get("token")
    if _matches(token):
        return True
    if _matches(websocket.cookies.get(config.SESSION_COOKIE)):
        return True
    return _matches(websocket.headers.get("x-api-token"))


def session_cookie_value() -> str:
    return settings_store.get_token()
