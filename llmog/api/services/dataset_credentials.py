"""Credential resolution for third-party dataset providers.

Request credentials override UI-saved settings which override environment
variables. Secrets are stored masked in the public API but persisted locally
for convenience when the user opts in via ``save_credentials``.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass
from typing import Any

from .. import config, settings_store


@dataclass(frozen=True)
class ProviderCredential:
    provider: str
    token: str = ""
    username: str = ""
    mode: str = ""  # "basic" | "bearer" | "token" | ""

    def headers(self) -> dict[str, str]:
        if self.mode == "basic" and self.username and self.token:
            raw = f"{self.username}:{self.token}".encode()
            return {"Authorization": f"Basic {base64.b64encode(raw).decode('ascii')}"}
        if self.mode in {"bearer", "token"} and self.token:
            return {"Authorization": f"Bearer {self.token}"}
        return {}


def _saved() -> dict[str, Any]:
    raw = settings_store.get_raw_settings()
    section = raw.get("datasets")
    return section if isinstance(section, dict) else {}


def _clean(value: Any) -> str:
    return str(value or "").strip()


def resolve_credentials(
    provider: str,
    *,
    token: str = "",
    username: str = "",
    save: bool = False,
) -> ProviderCredential:
    """Resolve the effective credential for ``provider`` without leaking secrets."""
    provider = (provider or "").strip().lower()
    req_token = _clean(token)
    req_username = _clean(username)
    saved = _saved()

    if provider == "kaggle":
        saved_user = _clean(saved.get("kaggle_username"))
        saved_key = _clean(saved.get("kaggle_key"))
        env_user = _clean(config.KAGGLE_USERNAME)
        env_key = _clean(config.KAGGLE_KEY)
        env_bearer = _clean(config.KAGGLE_API_TOKEN)

        if save:
            patch: dict[str, str] = {}
            if req_username:
                patch["kaggle_username"] = req_username
            if req_token:
                patch["kaggle_key"] = req_token
            if patch:
                settings_store.update_settings({"datasets": patch})

        eff_user = req_username or saved_user or env_user
        eff_token = req_token or saved_key or env_key
        if eff_token:
            # Newer Kaggle API tokens are bearer tokens (KGAT_...).
            if eff_token.startswith("KGAT_") or not eff_user:
                return ProviderCredential(
                    provider=provider, token=eff_token, mode="bearer"
                )
            return ProviderCredential(
                provider=provider,
                token=eff_token,
                username=eff_user,
                mode="basic",
            )
        if env_bearer:
            return ProviderCredential(
                provider=provider, token=env_bearer, mode="bearer"
            )
        return ProviderCredential(provider=provider)

    if provider == "huggingface":
        eff_token = (
            req_token or _clean(saved.get("hf_token")) or _clean(config.HF_TOKEN)
        )
        if save and req_token:
            settings_store.update_settings({"datasets": {"hf_token": req_token}})
        return ProviderCredential(
            provider=provider,
            token=eff_token,
            mode="bearer" if eff_token else "",
        )

    if provider == "roboflow":
        eff_token = (
            req_token
            or _clean(saved.get("roboflow_api_key"))
            or _clean(config.ROBOFLOW_API_KEY)
        )
        if save and req_token:
            settings_store.update_settings(
                {"datasets": {"roboflow_api_key": req_token}}
            )
        return ProviderCredential(
            provider=provider,
            token=eff_token,
            mode="bearer" if eff_token else "",
        )

    return ProviderCredential(provider=provider)


def provider_status() -> dict[str, dict[str, Any]]:
    """Return non-secret configuration status for the UI."""
    kaggle = resolve_credentials("kaggle")
    huggingface = resolve_credentials("huggingface")
    roboflow = resolve_credentials("roboflow")
    return {
        "kaggle": {
            "configured": bool(kaggle.token),
            "username_configured": bool(kaggle.username),
            "token_configured": bool(kaggle.token),
            "auth_mode": kaggle.mode,
        },
        "huggingface": {
            "configured": bool(huggingface.token),
        },
        "roboflow": {
            "configured": bool(roboflow.token),
        },
    }
