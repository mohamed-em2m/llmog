"""Persisted settings + endpoint connectivity test."""

from __future__ import annotations

import httpx
from fastapi import APIRouter, HTTPException

from .. import settings_store
from ..schemas import EndpointTestRequest, SettingsPatch

router = APIRouter(prefix="/api/settings", tags=["settings"])


@router.get("")
def get_settings() -> dict:
    return settings_store.get_settings(mask=True)


@router.put("")
def put_settings(patch: SettingsPatch) -> dict:
    return settings_store.update_settings(patch.model_dump(exclude_none=True))


@router.post("/test-endpoint")
def test_endpoint(payload: EndpointTestRequest) -> dict:
    url = (payload.url or "").strip().rstrip("/")
    if not url:
        raise HTTPException(status_code=400, detail="Endpoint URL is required.")
    headers = {}
    if payload.api_key:
        headers["Authorization"] = f"Bearer {payload.api_key}"
    try:
        with httpx.Client(timeout=15.0) as client:
            resp = client.get(f"{url}/models", headers=headers)
        if resp.status_code >= 400:
            return {
                "ok": False,
                "status": resp.status_code,
                "message": f"Endpoint responded with HTTP {resp.status_code}.",
            }
        data = (
            resp.json()
            if resp.headers.get("content-type", "").startswith("application/json")
            else {}
        )
        models = [m.get("id") for m in data.get("data", []) if isinstance(m, dict)]
        found = payload.model in models if (payload.model and models) else None
        return {
            "ok": True,
            "status": resp.status_code,
            "models": models[:100],
            "model_available": found,
            "message": (
                f"Connected. {len(models)} model(s) available."
                if models
                else "Connected to endpoint."
            ),
        }
    except Exception as exc:
        return {"ok": False, "message": f"Connection failed: {exc}"}
