"""Package exports for the interface module."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from interface.app_builder import build_app

__all__ = ["build_app"]


def __getattr__(name: str):
    if name == "build_app":
        from interface.app_builder import build_app

        return build_app
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
