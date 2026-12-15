"""Wave x Tier Capability Registry — delegates tier specialization cleanly to `apprentice.tiers`.

MCP tool JSON schemas live in `mcp_schemas.py` and inline host contracts live in
`contracts.py` (re-exported cleanly here with `ENABLED_WAVE` override propagation).
"""
from __future__ import annotations

from typing import Any

from ._wave import (
    DEFAULT_ENABLED_WAVE,
    WAVE_RANK,
    get_active_wave as _io_get_active_wave,
    is_wave_enabled as _io_is_wave_enabled,
    normalize_wave as _io_normalize_wave,
    wave0_profile_dict,
)
from .contracts import build_inline_contract as _build_inline_contract, build_tier_routing_hint
from .mcp_schemas import (
    active_read_modes as _active_read_modes,
    active_runtime_actions as _active_runtime_actions,
    active_tool_definitions as _active_tool_definitions,
    server_instructions as _server_instructions,
)
from .tiers import TIER_PROFILES, get_tier_profile, get_tier_strategy, normalize_tier

# Code-pinned active wave — bump ONLY after Wave N passes R1 + R2 + R3 gates.
ENABLED_WAVE: int | str = DEFAULT_ENABLED_WAVE

ALL_TIERS: tuple[str, ...] = ("0-GPU", "S", "M", "L")
GPU_TIERS: tuple[str, ...] = ("S", "M", "L")
MEDIUM_PLUS_TIERS: tuple[str, ...] = ("M", "L")
LARGE_ONLY_TIERS: tuple[str, ...] = ("L",)

CAPABILITY_MATRIX: dict[str, dict[str, Any]] = {
    # Wave 0 — 0-GPU Deterministic Python Foundation (Universal / Offline)
    "read.outline":        {"min_wave": "0",  "tiers": ALL_TIERS,         "gpu": False},
    "read.extract":        {"min_wave": "0",  "tiers": ALL_TIERS,         "gpu": False},
    "read.sieve":          {"min_wave": "0",  "tiers": ALL_TIERS,         "gpu": False},
    "read.slice":          {"min_wave": "0",  "tiers": ALL_TIERS,         "gpu": False},
    "review.cpu":          {"min_wave": "0",  "tiers": ALL_TIERS,         "gpu": False},
    "review.tests":        {"min_wave": "0",  "tiers": ALL_TIERS,         "gpu": False},
    "review.validators":   {"min_wave": "0",  "tiers": ALL_TIERS,         "gpu": False},
    "runtime.control":     {"min_wave": "0",  "tiers": ALL_TIERS,         "gpu": False},
    # Wave 1 — All GPU Tiers (S/M/L): Single-File Architecture C Span-Locator Read
    "read.answer":         {"min_wave": "1",  "tiers": GPU_TIERS,         "gpu": True},
    "read.auto":           {"min_wave": "1",  "tiers": GPU_TIERS,         "gpu": True, "allow_degraded": True},
    "runtime.calibrate":   {"min_wave": "1",  "tiers": GPU_TIERS,         "gpu": True, "allow_degraded": True},
    # Wave 2 — Tier S Specialization, Async Hiding, Lifecycle & Tight 1-File Diff
    "read.async":          {"min_wave": "2",  "tiers": GPU_TIERS,         "gpu": True},
    "review.gpu_1file":    {"min_wave": "2",  "tiers": GPU_TIERS,         "gpu": True},
    "runtime.async_pool":  {"min_wave": "2",  "tiers": ALL_TIERS,         "gpu": False},
    "runtime.lifecycle":   {"min_wave": "2",  "tiers": ALL_TIERS,         "gpu": False},
    # Wave 3A — Tier M/L: 2-Slot Parallel Fan-Out, Multi-File GPU & Diff Review
    "read.tasks":          {"min_wave": "3A", "tiers": MEDIUM_PLUS_TIERS, "gpu": True},
    "read.multi_file_gpu": {"min_wave": "3A", "tiers": MEDIUM_PLUS_TIERS, "gpu": True},
    "read.git_diff":       {"min_wave": "3A", "tiers": MEDIUM_PLUS_TIERS, "gpu": True},
    "review.gpu":          {"min_wave": "3A", "tiers": MEDIUM_PLUS_TIERS, "gpu": True},
    # Wave 3B — Tier M/L: Bounded 30-80L Drafts
    "draft.bounded":       {"min_wave": "3B", "tiers": MEDIUM_PLUS_TIERS, "gpu": True},
    # Wave 4 — Tier L ONLY: Wide Fan-Out, 80-130L Draft, Deep (read.map intentionally deferred)
    "read.map":            {"min_wave": "4",  "tiers": LARGE_ONLY_TIERS,  "gpu": True, "deferred": True},
    "draft.large":         {"min_wave": "4",  "tiers": LARGE_ONLY_TIERS,  "gpu": True},
    "deep":                {"min_wave": "4",  "tiers": LARGE_ONLY_TIERS,  "gpu": True},
}

MIN_READ_FLOOR_BYTES = 4096


def normalize_wave(val: int | str | None) -> str:
    return _io_normalize_wave(val, default_wave=ENABLED_WAVE)


def wave_rank(val: int | str | None) -> int:
    return WAVE_RANK[normalize_wave(val)]


def get_active_wave() -> str:
    """Return active wave (honors APPRENTICE_WAVE_OVERRIDE strictly when valid)."""
    return _io_get_active_wave(default_wave=ENABLED_WAVE)


def build_arch_c_system(tier: str | None = "M") -> str:
    """Delegate Arch-C system prompt composition to the active runtime TierStrategy."""
    return get_tier_strategy(tier).build_arch_c_system()


def build_review_1file_system(tier: str | None = "M") -> str:
    """Delegate 1-file diff critic prompt composition to the active runtime TierStrategy."""
    return get_tier_strategy(tier).build_review_1file_system()


def build_draft_system(tier: str | None = "M") -> str:
    """Delegate bounded draft prompt composition to the active runtime TierStrategy."""
    return get_tier_strategy(tier).build_draft_system()


def is_wave_enabled(min_wave: int | str, *, wave: int | str | None = None) -> bool:
    return _io_is_wave_enabled(min_wave, wave=(get_active_wave() if wave is None else normalize_wave(wave)))


def check_allowed(
    op: str, *, tier: str = "0-GPU", wave: int | str | None = None, vram_regime: str = "full_vram",
) -> tuple[bool, dict[str, Any] | None]:
    """Fail-closed capability gate returning (allowed, rejection_payload | None)."""
    cur_wave = get_active_wave() if wave is None else normalize_wave(wave)
    norm_tier = normalize_tier(tier)
    spec = CAPABILITY_MATRIX.get(op)
    if spec is None:
        return False, {"status": "wave_disabled", "capability": op, "active_wave": cur_wave, "reason": f"Unknown capability '{op}'."}
    req_wave = str(spec["min_wave"])
    if wave_rank(cur_wave) < wave_rank(req_wave):
        return False, {
            "status": "wave_disabled", "capability": op, "active_wave": cur_wave, "required_wave": req_wave,
            "reason": f"Capability '{op}' requires Wave {req_wave} (active: Wave {cur_wave}). Use active Wave {cur_wave} tools or handle natively.",
        }
    if spec.get("deferred"):
        return False, {
            "status": "wave_disabled", "capability": op, "active_wave": cur_wave,
            "reason": f"Capability '{op}' is deferred and not yet activated.",
        }
    if spec["gpu"] and norm_tier not in spec["tiers"]:
        allowed = list(spec["tiers"])
        return False, {
            "status": "handoff_to_cloud", "capability": op, "active_wave": cur_wave, "tier": norm_tier, "allowed_tiers": allowed,
            "reason": f"Capability '{op}' requires Tier {'/'.join(allowed)} (active: {norm_tier}); handle natively on cloud.",
        }
    if spec["gpu"] and vram_regime == "degraded_offload" and not spec.get("allow_degraded", False):
        return False, {
            "status": "handoff_to_cloud", "capability": op, "active_wave": cur_wave, "tier": norm_tier, "vram_regime": "degraded_offload",
            "reason": "Local backend in degraded CPU-offload regime; use Wave 0 0-GPU tools or handle natively on cloud.",
        }
    return True, None


def active_read_modes(wave: int | str | None = None, tier: str | None = "0-GPU") -> list[str]:
    cur = get_active_wave() if wave is None else normalize_wave(wave)
    return _active_read_modes(cur, tier)


def active_runtime_actions(wave: int | str | None = None) -> list[str]:
    cur = get_active_wave() if wave is None else normalize_wave(wave)
    return _active_runtime_actions(cur)


def active_tool_definitions(wave: int | str | None = None, tier: str | None = None) -> list[dict[str, Any]]:
    cur = get_active_wave() if wave is None else normalize_wave(wave)
    return _active_tool_definitions(cur, tier)


def server_instructions(wave: int | str | None = None) -> str:
    cur = get_active_wave() if wave is None else normalize_wave(wave)
    return _server_instructions(cur)


def build_inline_contract(
    wave: int | str | None = None,
    tier: str = "0-GPU",
    *,
    validators: list[str] | None = None,
    vram_regime: str = "full_vram",
) -> dict[str, Any]:
    cur = get_active_wave() if wave is None else normalize_wave(wave)
    return _build_inline_contract(cur, tier, validators=validators, vram_regime=vram_regime, check_allowed_fn=check_allowed)
