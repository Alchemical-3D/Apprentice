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

from ._hook_io import (
    atomic_write_json,
    is_symlink_or_junction,
    read_json_dict,
    resolve_cache_dir,
    safe_float,
    set_session_control as set_session_control_fast,
    stat_signature,
    strip_context_slice as strip_context_slice_fast,
    strip_dot_slash as strip_dot_slash_fast,
)
from ._telemetry_core import (
    format_conversation_ledger as format_conversation_ledger_fast,
    read_telemetry_tail_lines as _read_telemetry_tail_lines_fast,
    summarize_goal_metrics_cached as _summarize_goal_metrics_cached_core,
)

DEFAULT_BACKEND_CACHE_TTL_S = 15.0
OFFLINE_BACKEND_CACHE_TTL_S = 5.0
_CACHE_SCHEMA_VERSION = 1
_MAX_BACKEND_CACHE_ENTRIES = 4
_VALID_STATES = frozenset({"ONLINE_READY", "UNLOADED", "OFFLINE"})
_VALID_TIERS = frozenset({"S", "M", "L", "0-GPU"})
_VALID_VRAM_REGIMES = frozenset({"full_vram", "degraded_offload"})

# Declarative profile schema: (field_name, kind, required_in_cache, default_value)
_PROFILE_FIELDS: tuple[tuple[str, str, bool, object], ...] = (
    ("backend", "str", True, ""),
    ("api_url", "str", True, ""),
    ("state", "str", True, "OFFLINE"),
    ("model_id", "str", True, "none"),
    ("context_length", "int", True, 0),
    ("tier", "str", True, "S"),
    ("is_thinking_model", "bool", False, False),
    ("pp_tok_s", "float", False, 0.0),
    ("tg_tok_s", "float", False, 0.0),
    ("max_slots", "int", True, 1),
    ("allow_deep", "bool", False, False),
    ("effective_slots", "int", False, 0),
    ("slot_stepdown_at", "float", False, 0.0),
    ("bytes_per_token", "float", False, 3.1),
    ("kv_is_unified", "bool", False, True),
    ("vram_regime", "str", False, "full_vram"),
    ("runtime_sig", "str", False, ""),
    ("error", "raw", False, None),
)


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


def _coerce_field(name: str, kind: str, val: object, default: object) -> object:
    if kind == "raw":
        if val is not None and not isinstance(val, str):
            raise TypeError(f"expected str|None for {name}")
        return val
    if kind == "bool":
        if val is None:
            return bool(default)
        if not isinstance(val, bool):
            raise TypeError(f"expected bool for {name}")
        return val
    if kind == "str":
        if val is None:
            return str(default)
        if not isinstance(val, str):
            raise TypeError(f"expected str for {name}")
        return val or str(default)
    if kind == "int":
        raw = default if val is None else val
        if isinstance(raw, bool) or not isinstance(raw, int):
            raise TypeError(f"expected int for {name}")
        if name == "max_slots" and not (1 <= raw <= 64):
            raise ValueError(f"out-of-range max_slots: {raw}")
        if name == "effective_slots" and not (0 <= raw <= 64):
            raise ValueError(f"out-of-range effective_slots: {raw}")
        if name == "context_length" and not (0 <= raw <= 16_777_216):
            raise ValueError(f"out-of-range context_length: {raw}")
        return raw
    raw_f = default if val is None else val
    if isinstance(raw_f, bool) or not isinstance(raw_f, (int, float)):
        raise TypeError(f"expected float for {name}")
    out = float(raw_f)
    if not math.isfinite(out) or out < 0.0:
        raise ValueError(f"invalid float for {name}: {out}")
    if name == "bytes_per_token" and out <= 0.0:
        raise ValueError(f"non-positive bytes_per_token: {out}")
    return out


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
    raw = read_json_dict(cache_dir / "hook_backend_cache.json")
    if raw.get("v") != _CACHE_SCHEMA_VERSION or not isinstance(raw.get("entries"), dict):
        return None
    entry = raw["entries"].get(_backend_env_sig(api_url))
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
    raw = read_json_dict(cache_path)
    entries = raw.get("entries") if (raw.get("v") == _CACHE_SCHEMA_VERSION and isinstance(raw.get("entries"), dict)) else {}
    try:
        prof_dict = {name: _coerce_field(name, kind, getattr(prof, name, default), default) for name, kind, _req, default in _PROFILE_FIELDS}
    except (TypeError, ValueError):
        return
    new_entries: dict[str, object] = dict(entries) if isinstance(entries, dict) else {}
    new_entries[_backend_env_sig(api_url)] = {
        "cached_at": now,
        "profiles_sig": stat_signature(cache_dir / "profiles.json"),
        "profile": prof_dict,
    }
    if len(new_entries) > _MAX_BACKEND_CACHE_ENTRIES:
        ordered = sorted(new_entries.items(), key=lambda kv: safe_float(kv[1].get("cached_at"), 0.0) if isinstance(kv[1], dict) else 0.0)
        new_entries = dict(ordered[-_MAX_BACKEND_CACHE_ENTRIES:])
    atomic_write_json(cache_path, {"v": _CACHE_SCHEMA_VERSION, "entries": new_entries})
