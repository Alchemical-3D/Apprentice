"""Apprentice — Wave-Gated, Portable Local Engineering Sidecar."""
from __future__ import annotations

import json
from pathlib import Path

_FALLBACK_VERSION = "1.2.0"


def _load_version() -> str:
    try:
        meta = json.loads((Path(__file__).resolve().parent.parent / "plugin" / "plugin.json").read_text(encoding="utf-8"))
        val = str(meta.get("version") or "").strip()
        return val or _FALLBACK_VERSION
    except (OSError, json.JSONDecodeError, AttributeError):
        return _FALLBACK_VERSION


__version__ = _load_version()

__all__ = ["__version__"]
