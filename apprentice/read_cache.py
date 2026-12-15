"""Thread-safe LRU read cache keyed by file mtime+size, wave, mode, task, and diff SHA.

Extracted from `core.py` so cache storage and lock-minimized JSON snapshotting stay
isolated from orchestration logic.
"""
from __future__ import annotations

import hashlib
import json
import threading
from pathlib import Path
from typing import Any

_READ_CACHE_LOCK = threading.Lock()
_READ_CACHE: dict[str, str] = {}
_READ_CACHE_MAX = 64


def clear_read_cache() -> None:
    """Clear all cached read results."""
    with _READ_CACHE_LOCK:
        _READ_CACHE.clear()


def read_cache_key(
    wave: str,
    mode: str,
    task: str,
    context_items: list[tuple[Path, tuple[int, int] | None]],
    repo_root: Path | None,
    *,
    include_git_diff: bool = False,
    diff_sha: str = "",
    backend_key: str = "0-GPU",
) -> str | None:
    """Build a deterministic SHA-256 cache key bound to file mtimes/sizes and diff state."""
    if not context_items:
        return None
    sig_files = []
    for p, sl in context_items:
        try:
            st = p.stat()
        except OSError:
            return None
        sig_files.append([str(p), st.st_mtime_ns, st.st_size, list(sl) if sl else []])
    payload = [wave, mode, str(repo_root or ""), task.strip(), bool(include_git_diff), diff_sha, backend_key, sorted(sig_files)]
    return hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode("utf-8")).hexdigest()


def cache_get(key: str | None) -> dict[str, Any] | None:
    """Fetch a deep-copied cached read response (JSON decode runs outside the cache lock)."""
    if not key:
        return None
    with _READ_CACHE_LOCK:
        raw = _READ_CACHE.pop(key, None)
        if raw is not None:
            _READ_CACHE[key] = raw
    return json.loads(raw) if raw is not None else None


def cache_put(key: str | None, val: dict[str, Any]) -> None:
    """Store an immutable JSON snapshot of a read response (JSON encode runs outside the cache lock)."""
    if not key:
        return
    encoded = json.dumps(val, separators=(",", ":"))
    with _READ_CACHE_LOCK:
        _READ_CACHE.pop(key, None)
        _READ_CACHE[key] = encoded
        while len(_READ_CACHE) > _READ_CACHE_MAX:
            _READ_CACHE.pop(next(iter(_READ_CACHE)))


def stamp_cache_hit(hit: dict[str, Any], *, routed_from: str | None = None, route_reason: str = "") -> dict[str, Any]:
    """Stamp zero-latency cache metadata onto a copied response."""
    hit["cached"] = True
    if routed_from:
        hit["routed_from"] = routed_from
        hit["route_reason"] = route_reason
    if isinstance(hit.get("metrics"), dict):
        hit["metrics"].update({"elapsed_s": 0.0, "gpu_elapsed_s": 0.0, "cached": True})
    return hit
