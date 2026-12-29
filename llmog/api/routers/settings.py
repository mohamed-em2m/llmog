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
    if payload.mode == "decisions":
        from decisions import DecisionsClient, DecisionsError, model_supports_box

        api_key = payload.api_key
        if not api_key or api_key == settings_store._MASK:
            raw = settings_store.get_raw_settings()
            api_key = str((raw.get("decisions") or {}).get("api_key") or "")
        try:
            client = DecisionsClient(
                base_url=url,
                api_key=api_key,
                model=payload.model or "typesafe/jev-1.14",
                retries=1,
            )
            try:
                models = client.list_models(
                    output_modalities="decisions", input_modalities="image"
                )
            except DecisionsError as exc:
                if exc.status_code != 400:
                    raise
                models = client.list_models()
            finally:
                client.close()
        except Exception as exc:
            return {"ok": False, "message": f"Decisions endpoint failed: {exc}"}
        ids = [str(m.get("id")) for m in models if m.get("id")]
        found = payload.model in ids if (payload.model and ids) else None
        box_support = model_supports_box(payload.model) if payload.model else None
        capability = (
            "Classification + Box detection"
            if box_support
            else "Classification only (no Box questions)"
            if payload.model
            else ""
        )
        msg = (
            f"Connected. {len(ids)} decision-capable image model(s) available."
            if ids
            else "Connected to decisions endpoint."
        )
        if capability:
            msg += f" Selected model: {capability}."
        return {
            "ok": True,
            "models": ids[:100],
            "model_available": found,
            "box_support": box_support,
            "message": msg,
        }
    headers = {}
    api_key = payload.api_key
    if api_key == settings_store._MASK:
        raw = settings_store.get_raw_settings()
        api_key = str((raw.get("external") or {}).get("api_key") or "")
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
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
