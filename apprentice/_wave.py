"""Layer-0 zero-heavy-import wave policy & normalization single source of truth."""
from __future__ import annotations

import os

DEFAULT_ENABLED_WAVE: int | str = "4"
ENABLED_WAVE: int | str = DEFAULT_ENABLED_WAVE
WAVE_RANK: dict[str, int] = {"0": 0, "1": 1, "2": 2, "3A": 3, "3B": 4, "4": 5}
WAVE_ALIASES: dict[str, str] = {"0": "0", "1": "1", "2": "2", "3": "3A", "3a": "3A", "3b": "3B", "4": "4"}


def normalize_wave(val: int | str | None, *, default_wave: int | str | None = None) -> str:
    """Normalize a wave specifier (`0`, `1`, `2`, `3`/`3A`, `3B`, `4`) fail-closed to `'0'`."""
    base = ENABLED_WAVE if default_wave is None else default_wave
    return WAVE_ALIASES.get(str(base if val is None else val).strip().lower(), "0")


def wave_rank(val: int | str | None) -> int:
    """Return monotonic integer rank for a wave specifier."""
    return WAVE_RANK[normalize_wave(val)]


def get_active_wave(*, default_wave: int | str | None = None) -> str:
    """Return active wave (honors `APPRENTICE_WAVE_OVERRIDE` strictly when valid)."""
    raw_ov = os.environ.get("APPRENTICE_WAVE_OVERRIDE", "").strip().lower()
    return WAVE_ALIASES[raw_ov] if raw_ov in WAVE_ALIASES else normalize_wave(None, default_wave=default_wave)


def is_wave_enabled(min_wave: int | str, *, wave: int | str | None = None) -> bool:
    """Return True when active (or given) wave >= `min_wave`."""
    cur = get_active_wave() if wave is None else normalize_wave(wave)
    return WAVE_RANK.get(cur, 0) >= WAVE_RANK.get(normalize_wave(min_wave), 0)


def wave0_profile_dict(wave: str = "0") -> dict[str, object]:
    """Return canonical synthetic 0-GPU profile dict for Wave 0 / GPU-off status & ledgers."""
    return {"state": "WAVE_0_READY", "wave": wave, "tier": "0-GPU", "model_id": "0-gpu-python", "context_length": 0}
