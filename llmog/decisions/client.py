"""OpenRouter Decisions API client (typed questions -> probabilistic answers).

The Decisions API is a separate surface from Chat Completions:
``POST {base_url}/decisions`` with ``{model, state, questions}`` and a
typed ``answers`` object back.  ``base_url`` defaults to OpenRouter's
``https://openrouter.ai/api/v1``.
"""

from __future__ import annotations

import os
import re
import time
from typing import Any, Dict, List, Optional

import httpx

DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_DECISION_MODEL = "typesafe/jev-1.14"

# Models known to support Box questions (Jev 1.14+ / the latest alias).
_BOX_MODEL_HINTS = ("jev-1.14", "jev-latest", "jev-1.15", "jev-1.16")


class DecisionsError(RuntimeError):
    """Raised when a Decisions API request fails."""

    def __init__(self, message: str, status_code: Optional[int] = None):
        super().__init__(message)
        self.status_code = status_code


def normalize_base_url(base_url: Optional[str]) -> str:
    url = (base_url or DEFAULT_BASE_URL).strip().rstrip("/")
    if url.endswith("/decisions"):
        url = url[: -len("/decisions")]
    return url or DEFAULT_BASE_URL


def model_supports_box(model: Optional[str]) -> bool:
    """Best-effort check whether a decision model accepts Box questions.

    Per the OpenRouter Decisions docs, Box questions are served by TypeSafe
    Jev 1.14+ (including the ``~typesafe/jev-latest`` alias) only.
    """
    mid = (model or "").strip().lower()
    if "jev" not in mid:
        return False
    if "latest" in mid:
        return True
    match = re.search(r"jev[-_ ]?(\d+)\.(\d+)", mid)
    if match:
        return (int(match.group(1)), int(match.group(2))) >= (1, 14)
    return any(hint in mid for hint in _BOX_MODEL_HINTS)


def _extract_error_detail(response: httpx.Response) -> str:
    try:
        data = response.json()
        if isinstance(data, dict):
            err = data.get("error")
            if isinstance(err, dict):
                return str(err.get("message") or err)
            if err:
                return str(err)
            detail = data.get("detail")
            if detail:
                return str(detail)
            return str(data)[:500]
    except Exception:
        pass
    text = response.text or ""
    return text[:500] or f"HTTP {response.status_code}"


class DecisionsClient:
    """Thin HTTP client for the OpenRouter Decisions API with retries."""

    def __init__(
        self,
        base_url: str = DEFAULT_BASE_URL,
        api_key: str = "",
        model: str = DEFAULT_DECISION_MODEL,
        timeout: float = 90.0,
        retries: int = 3,
        transport: Optional[httpx.BaseTransport] = None,
    ):
        self.base_url = normalize_base_url(base_url)
        self.decisions_url = f"{self.base_url}/decisions"
        self.api_key = (api_key or os.environ.get("OPENROUTER_API_KEY") or "").strip()
        self.model = model or DEFAULT_DECISION_MODEL
        self.timeout = float(timeout or 90.0)
        self.retries = max(1, int(retries or 3))
        self._client = httpx.Client(timeout=self.timeout, transport=transport)

    def close(self) -> None:
        try:
            self._client.close()
        except Exception:
            pass

    def _headers(self) -> Dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def request(
        self,
        state: Any,
        questions: Dict[str, Any],
        model: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Submit one Decisions request and return the decoded response JSON."""
        model_id = model or self.model
        body = {"model": model_id, "state": state, "questions": questions}
        last_exc: Optional[Exception] = None
        for attempt in range(self.retries):
            try:
                resp = self._client.post(
                    self.decisions_url, headers=self._headers(), json=body
                )
            except httpx.HTTPError as exc:
                last_exc = exc
                if attempt + 1 < self.retries:
                    time.sleep(min(30.0, 1.5 * (2**attempt)))
                    continue
                raise DecisionsError(f"Decisions request failed: {exc}") from exc

            if resp.status_code < 400:
                try:
                    data = resp.json()
                except Exception as exc:  # pragma: no cover - defensive
                    raise DecisionsError(
                        f"Decisions API returned invalid JSON: {resp.text[:300]}"
                    ) from exc
                if not isinstance(data, dict):
                    raise DecisionsError(
                        "Decisions API returned a non-object response."
                    )
                return data

            detail = _extract_error_detail(resp)
            if resp.status_code == 429 or resp.status_code >= 500:
                last_exc = DecisionsError(
                    f"Decisions API HTTP {resp.status_code}: {detail}",
                    status_code=resp.status_code,
                )
                if attempt + 1 < self.retries:
                    delay = 1.5 * (2**attempt)
                    retry_after = resp.headers.get("retry-after")
                    if retry_after:
                        try:
                            delay = float(retry_after)
                        except ValueError:
                            pass
                    time.sleep(max(0.5, min(60.0, delay)))
                    continue
                raise last_exc

            if resp.status_code == 400 and "box" in detail.lower():
                raise DecisionsError(
                    "This decision model rejected Box questions. Box-based "
                    "detection requires Jev 1.14 or newer "
                    "(typesafe/jev-1.14 or ~typesafe/jev-latest). "
                    f"Detail: {detail}",
                    status_code=resp.status_code,
                )
            if (
                resp.status_code == 400
                and "image" in detail.lower()
                and "dimension" in detail.lower()
            ):
                raise DecisionsError(
                    "The Decisions API rejected the image dimensions "
                    f"(allowed: sides 280-1568 px, area 78,400-2,458,624 px). "
                    f"Detail: {detail}",
                    status_code=resp.status_code,
                )
            raise DecisionsError(
                f"Decisions API HTTP {resp.status_code}: {detail}",
                status_code=resp.status_code,
            )

        raise DecisionsError(f"Decisions request failed: {last_exc}")

    def list_models(
        self,
        output_modalities: Optional[str] = None,
        input_modalities: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """List models available on the same base URL (filtered when requested)."""
        params: Dict[str, str] = {}
        if output_modalities:
            params["output_modalities"] = output_modalities
        if input_modalities:
            params["input_modalities"] = input_modalities
        try:
            resp = self._client.get(
                f"{self.base_url}/models", headers=self._headers(), params=params
            )
        except httpx.HTTPError as exc:
            raise DecisionsError(f"Could not list models: {exc}") from exc
        if resp.status_code >= 400:
            raise DecisionsError(
                f"Could not list models (HTTP {resp.status_code}): "
                f"{_extract_error_detail(resp)}",
                status_code=resp.status_code,
            )
        try:
            data = resp.json()
        except Exception as exc:
            raise DecisionsError("Models endpoint returned invalid JSON.") from exc
        return [m for m in (data.get("data") or []) if isinstance(m, dict)]
