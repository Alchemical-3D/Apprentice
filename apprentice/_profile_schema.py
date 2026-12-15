"""Layer-0 zero-heavy-import canonical ModelProfile view schema.

Shared single source of truth between `backends.py` and `hook_cache.py`
so cached backend profile serialization/validation never drifts from `ModelProfile`.
"""
from __future__ import annotations

import math

VALID_PROFILE_STATES = frozenset({"ONLINE_READY", "UNLOADED", "OFFLINE"})
VALID_PROFILE_TIERS = frozenset({"S", "M", "L", "0-GPU"})
VALID_VRAM_REGIMES = frozenset({"full_vram", "degraded_offload"})

# Declarative profile view schema: (field_name, kind, required_in_cache, default_value)
PROFILE_VIEW_FIELDS: tuple[tuple[str, str, bool, object], ...] = (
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


def coerce_profile_field(name: str, kind: str, val: object, default: object) -> object:
    """Validate and coerce one profile view field fail-closed."""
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


def serialize_profile_view(prof: object) -> dict[str, object]:
    """Extract a validated JSON-serializable view dict from any ModelProfile-like object."""
    return {
        name: coerce_profile_field(name, kind, getattr(prof, name, default), default)
        for name, kind, _req, default in PROFILE_VIEW_FIELDS
    }



def ctx_safety_margin(ctx_tokens: int) -> int:
    """Bounded per-slot template/variance cushion (384..2048 tok); proportional slack lives in fit_bpt."""
    return max(384, min(2048, int(max(2048, int(ctx_tokens)) * 0.06)))


def unified_slot_cap(ctx_tokens: int, slots: int, eff_out: int, extra_overhead: int = 448) -> int:
    """Single-source-of-truth per-slot input ceiling on unified-KV backends."""
    slot_ctx = int(max(2048, int(ctx_tokens)) / max(1, int(slots)))
    return max(768, slot_ctx - (int(eff_out) + ctx_safety_margin(slot_ctx) + int(extra_overhead)))
