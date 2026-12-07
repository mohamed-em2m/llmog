"""Authentication endpoints."""

from __future__ import annotations

import hmac

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from .. import config, security, settings_store
from ..schemas import LoginRequest

router = APIRouter(prefix="/api/auth", tags=["auth"])


def _auth_state(request: Request) -> dict:
    required = security.token_required()
    return {
        "required": required,
        "authenticated": (not required) or security.is_authorized(request),
    }


@router.get("/session")
def session(request: Request) -> dict:
    return _auth_state(request)


@router.post("/login")
def login(payload: LoginRequest) -> JSONResponse:
    expected = settings_store.get_token()
    if not expected:
        return JSONResponse({"ok": True, "required": False})
    if not hmac.compare_digest(payload.token or "", expected):
        return JSONResponse(
            {"detail": "Invalid access token.", "code": "invalid_token"},
            status_code=401,
        )
    response = JSONResponse({"ok": True, "required": True})
    response.set_cookie(
        key=config.SESSION_COOKIE,
        value=expected,
        httponly=True,
        samesite="lax",
        secure=False,
        max_age=60 * 60 * 24 * 30,
        path="/",
    )
    return response


@router.post("/logout")
def logout() -> JSONResponse:
    response = JSONResponse({"ok": True})
    response.delete_cookie(config.SESSION_COOKIE, path="/")
    return response
