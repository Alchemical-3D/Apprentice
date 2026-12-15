"""Intra-turn TTL + `profiles.json`-keyed backend probe cache for Apprentice hooks.

Keeps mid-turn `PreInvocation` free of heavy eager imports (`core`, `backends`,
`planner`, `sprint`, `capabilities`, `urllib`) by sharing leaf primitives from
`_hook_io.py` and `_telemetry_core.py`.
"""
from __future__ import annotations

import contextlib
import math
import os
from pathlib import Path

from ._fs_io import (
    atomic_write_json,
    is_symlink_or_junction,
    read_json_dict,
    read_versioned_cache_entries,
    resolve_cache_dir,
    safe_float,
    stat_signature,
    strip_context_slice as strip_context_slice_fast,
    strip_dot_slash as strip_dot_slash_fast,
    write_versioned_cache_entries,
)
from ._profile_schema import (
    PROFILE_VIEW_FIELDS as _PROFILE_FIELDS,
    VALID_PROFILE_STATES as _VALID_STATES,
    VALID_PROFILE_TIERS as _VALID_TIERS,
    VALID_VRAM_REGIMES as _VALID_VRAM_REGIMES,
    coerce_profile_field as _coerce_field,
    serialize_profile_view,
)
from ._session_store import set_session_control as set_session_control_fast
from ._telemetry_core import (
    format_conversation_ledger as format_conversation_ledger_fast,
    read_telemetry_tail_lines as _read_telemetry_tail_lines_fast,
    summarize_goal_metrics_cached as _summarize_goal_metrics_cached_core,
)

DEFAULT_BACKEND_CACHE_TTL_S = 15.0
OFFLINE_BACKEND_CACHE_TTL_S = 5.0
_CACHE_SCHEMA_VERSION = 1
_MAX_BACKEND_CACHE_ENTRIES = 4


def summarize_goal_metrics_cached(
    *, started_at: float, last_reported_ts: float, now: float,
    session_ids: set[str] | None = None, exclude_session_ids: set[str] | None = None,
    cache_dir: Path | None = None, limit: int = 500,
) -> tuple[dict[str, object], dict[str, object] | None]:
    """Delegate to `_telemetry_core.summarize_goal_metrics_cached` preserving module test seams."""
    return _summarize_goal_metrics_cached_core(
        started_at=started_at, last_reported_ts=last_reported_ts, now=now,
        session_ids=session_ids, exclude_session_ids=exclude_session_ids,
        cache_dir=cache_dir, limit=limit, tail_reader=_read_telemetry_tail_lines_fast,
    )


class CachedBackendProfile:
    """Lightweight ModelProfile view reconstructed from disk cache without importing backends."""

    __slots__ = tuple(name for name, *_ in _PROFILE_FIELDS)

    def __init__(self, data: dict[str, object]) -> None:
        for name, kind, req, default in _PROFILE_FIELDS:
            raw = data[name] if req else data.get(name)
            setattr(self, name, _coerce_field(name, kind, raw, default))
        if self.state not in _VALID_STATES:
            raise ValueError(f"invalid state: {self.state!r}")
        if self.tier not in _VALID_TIERS:
            raise ValueError(f"invalid tier: {self.tier!r}")
        if self.vram_regime not in _VALID_VRAM_REGIMES:
            raise ValueError(f"invalid vram_regime: {self.vram_regime!r}")

    def to_dict(self, *, wave: str) -> dict[str, object]:
        out: dict[str, object] = {name: getattr(self, name) for name, *_ in _PROFILE_FIELDS}
        out["wave"] = wave
        return out


def _backend_cache_ttl_s(state: str) -> float:
    raw = (os.environ.get("APPRENTICE_HOOK_CACHE_TTL_S") or "").strip()
    base = DEFAULT_BACKEND_CACHE_TTL_S
    if raw:
        try:
            val = float(raw)
            if math.isfinite(val):
                base = val
        except ValueError:
            base = DEFAULT_BACKEND_CACHE_TTL_S
    if base <= 0.0:
        return 0.0
    return min(base, OFFLINE_BACKEND_CACHE_TTL_S) if state != "ONLINE_READY" else base


def _backend_env_sig(api_url: str | None) -> str:
    keys = (
        "APPRENTICE_API_URL",
        "APPRENTICE_MODEL",
        "APPRENTICE_CTX",
        "APPRENTICE_SLOTS",
        "APPRENTICE_TIER",
        "APPRENTICE_BACKEND",
        "APPRENTICE_BENCH_GPU",
        "APPRENTICE_DEGRADED_TG_FLOOR",
        "APPRENTICE_DEGRADED_PP_FLOOR",
    )
    return "|".join((str(api_url or "").strip(), *(os.environ.get(k, "").strip() for k in keys)))


def invalidate_backend_probe_cache(*, cache_dir: Path | None = None) -> None:
    """Drop cached backend probe snapshot immediately (symlink-safe, non-throwing)."""
    cdir = cache_dir if cache_dir is not None else resolve_cache_dir()
    if is_symlink_or_junction(cdir):
        return
    cache_path = cdir / "hook_backend_cache.json"
    if not is_symlink_or_junction(cache_path):
        with contextlib.suppress(OSError):
            cache_path.unlink()


def load_backend_probe_cache(*, cache_dir: Path, api_url: str | None, now: float) -> CachedBackendProfile | None:
    """Return cached backend profile if TTL, env signature, and profiles.json stat all match."""
    if _backend_cache_ttl_s("ONLINE_READY") <= 0.0:
        return None
    if is_symlink_or_junction(cache_dir):
        return None
    entries = read_versioned_cache_entries(cache_dir / "hook_backend_cache.json", schema_version=_CACHE_SCHEMA_VERSION)
    entry = entries.get(_backend_env_sig(api_url))
    if not isinstance(entry, dict) or not isinstance(entry.get("profile"), dict):
        return None
    cached_at = entry.get("cached_at")
    if isinstance(cached_at, bool) or not isinstance(cached_at, (int, float)) or not math.isfinite(float(cached_at)):
        return None
    prof_data = entry["profile"]
    state = prof_data.get("state")
    if not isinstance(state, str) or state not in _VALID_STATES:
        return None
    eff_ttl = _backend_cache_ttl_s(state)
    age = now - float(cached_at)
    if eff_ttl <= 0.0 or not math.isfinite(age) or age < 0.0 or age > eff_ttl:
        return None
    if entry.get("profiles_sig") != stat_signature(cache_dir / "profiles.json"):
        return None
    try:
        return CachedBackendProfile(prof_data)
    except (KeyError, TypeError, ValueError, OverflowError):
        return None


def save_backend_probe_cache(*, cache_dir: Path, api_url: str | None, now: float, prof: object) -> None:
    """Atomically store live backend probe snapshot keyed by env signature & profiles.json stat."""
    if prof is None or _backend_cache_ttl_s("ONLINE_READY") <= 0.0:
        return
    if is_symlink_or_junction(cache_dir):
        return
    cache_path = cache_dir / "hook_backend_cache.json"
    entries = read_versioned_cache_entries(cache_path, schema_version=_CACHE_SCHEMA_VERSION)
    try:
        prof_dict = serialize_profile_view(prof)
    except (TypeError, ValueError):
        return
    entries[_backend_env_sig(api_url)] = {
        "cached_at": now,
        "profiles_sig": stat_signature(cache_dir / "profiles.json"),
        "profile": prof_dict,
    }
    write_versioned_cache_entries(cache_path, entries, max_entries=_MAX_BACKEND_CACHE_ENTRIES, schema_version=_CACHE_SCHEMA_VERSION)
