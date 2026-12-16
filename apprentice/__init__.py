"""Apprentice — Wave-Gated, Portable Local Engineering Sidecar."""
from __future__ import annotations

_FALLBACK_VERSION = "1.3.0"
_CACHED_VERSION: str | None = None


def _load_version() -> str:
    global _CACHED_VERSION
    if _CACHED_VERSION is not None:
        return _CACHED_VERSION
    import json
    from pathlib import Path

    try:
        meta = json.loads((Path(__file__).resolve().parent.parent / "plugin" / "plugin.json").read_text(encoding="utf-8"))
        val = str(meta.get("version") or "").strip()
        _CACHED_VERSION = val or _FALLBACK_VERSION
    except (OSError, json.JSONDecodeError, AttributeError):
        _CACHED_VERSION = _FALLBACK_VERSION
    return _CACHED_VERSION


def __getattr__(name: str) -> str:
    if name == "__version__":
        return _load_version()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["__version__"]
