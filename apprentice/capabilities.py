"""Tier Capability Registry — delegates tier specialization cleanly to `apprentice.tiers`.

Single clean runtime: all shipped capabilities are governed strictly by active hardware
tier (`0-GPU`, `S`, `M`, `L`) and `vram_regime` (`full_vram` vs `degraded_offload`).
MCP tool JSON schemas live in `mcp_schemas.py` and inline host contracts live in `contracts.py`.
"""
from __future__ import annotations

from typing import Any

from .contracts import build_inline_contract as _build_inline_contract, build_tier_routing_hint
from .mcp_schemas import (
    active_read_modes,
    active_runtime_actions,
    active_tool_definitions,
    server_instructions,
)
from .tiers import TIER_PROFILES, get_tier_profile, get_tier_strategy, normalize_tier

ALL_TIERS: tuple[str, ...] = ("0-GPU", "S", "M", "L")
GPU_TIERS: tuple[str, ...] = ("S", "M", "L")
MEDIUM_PLUS_TIERS: tuple[str, ...] = ("M", "L")
LARGE_ONLY_TIERS: tuple[str, ...] = ("L",)

CAPABILITY_MATRIX: dict[str, dict[str, Any]] = {
    # 0-GPU Deterministic Python Foundation (Universal / Offline)
    "read.outline":        {"tiers": ALL_TIERS,         "gpu": False},
    "read.extract":        {"tiers": ALL_TIERS,         "gpu": False},
    "read.sieve":          {"tiers": ALL_TIERS,         "gpu": False},
    "read.slice":          {"tiers": ALL_TIERS,         "gpu": False},
    "review.cpu":          {"tiers": ALL_TIERS,         "gpu": False},
    "review.tests":        {"tiers": ALL_TIERS,         "gpu": False},
    "review.validators":   {"tiers": ALL_TIERS,         "gpu": False},
    "runtime.control":     {"tiers": ALL_TIERS,         "gpu": False},
    "runtime.async_pool":  {"tiers": ALL_TIERS,         "gpu": False},
    "runtime.lifecycle":   {"tiers": ALL_TIERS,         "gpu": False},
    # All GPU Tiers (S/M/L): Grounded Arch-C Span-Locator Read, Async & 1-File Diff Critic
    "read.answer":         {"tiers": GPU_TIERS,         "gpu": True},
    "read.auto":           {"tiers": GPU_TIERS,         "gpu": True, "allow_degraded": True},
    "read.async":          {"tiers": GPU_TIERS,         "gpu": True},
    "review.gpu_1file":    {"tiers": GPU_TIERS,         "gpu": True},
    "runtime.calibrate":   {"tiers": GPU_TIERS,         "gpu": True, "allow_degraded": True},
    # Tier M/L: Multi-Slot Parallel Fan-Out, Multi-File GPU Read, Diff Review & Bounded Drafts
    "read.tasks":          {"tiers": MEDIUM_PLUS_TIERS, "gpu": True},
    "read.multi_file_gpu": {"tiers": MEDIUM_PLUS_TIERS, "gpu": True},
    "read.git_diff":       {"tiers": MEDIUM_PLUS_TIERS, "gpu": True},
    "review.gpu":          {"tiers": MEDIUM_PLUS_TIERS, "gpu": True},
    "draft.bounded":       {"tiers": MEDIUM_PLUS_TIERS, "gpu": True},
    # Tier L ONLY: Large Draft, Exclusive Deep Reasoning (read.map intentionally deferred)
    "read.map":            {"tiers": LARGE_ONLY_TIERS,  "gpu": True, "deferred": True},
    "draft.large":         {"tiers": LARGE_ONLY_TIERS,  "gpu": True},
    "deep":                {"tiers": LARGE_ONLY_TIERS,  "gpu": True},
}

MIN_READ_FLOOR_BYTES = 4096


def zero_gpu_profile_dict() -> dict[str, object]:
    """Return canonical synthetic 0-GPU profile dict for offline / GPU-off status & ledgers."""
    return {"state": "0GPU_READY", "tier": "0-GPU", "model_id": "0-gpu-python", "context_length": 0}


def build_arch_c_system(tier: str | None = "M") -> str:
    """Delegate Arch-C system prompt composition to the active runtime TierStrategy."""
    return get_tier_strategy(tier).build_arch_c_system()


def build_review_1file_system(tier: str | None = "M") -> str:
    """Delegate 1-file diff critic prompt composition to the active runtime TierStrategy."""
    return get_tier_strategy(tier).build_review_1file_system()


def build_draft_system(tier: str | None = "M") -> str:
    """Delegate bounded draft prompt composition to the active runtime TierStrategy."""
    return get_tier_strategy(tier).build_draft_system()


def check_allowed(
    op: str, *, tier: str = "0-GPU", vram_regime: str = "full_vram",
) -> tuple[bool, dict[str, Any] | None]:
    """Fail-closed tier capability gate returning (allowed, rejection_payload | None)."""
    norm_tier = normalize_tier(tier)
    spec = CAPABILITY_MATRIX.get(op)
    if spec is None:
        return False, {"status": "unsupported", "capability": op, "reason": f"Unknown capability '{op}'."}
    if spec.get("deferred"):
        return False, {
            "status": "unsupported", "capability": op,
            "reason": f"Capability '{op}' is deferred and not yet activated.",
        }
    if spec["gpu"] and norm_tier not in spec["tiers"]:
        allowed = list(spec["tiers"])
        return False, {
            "status": "handoff_to_cloud", "capability": op, "tier": norm_tier, "allowed_tiers": allowed,
            "reason": f"Capability '{op}' requires Tier {'/'.join(allowed)} (active: {norm_tier}); handle natively on cloud.",
        }
    if spec["gpu"] and vram_regime == "degraded_offload" and not spec.get("allow_degraded", False):
        return False, {
            "status": "handoff_to_cloud", "capability": op, "tier": norm_tier, "vram_regime": "degraded_offload",
            "reason": "Local backend in degraded CPU-offload regime; use 0-GPU tools or handle natively on cloud.",
        }
    return True, None


def build_inline_contract(
    tier: str = "0-GPU",
    *,
    validators: list[str] | None = None,
    vram_regime: str = "full_vram",
) -> dict[str, Any]:
    return _build_inline_contract(tier, validators=validators, vram_regime=vram_regime, check_allowed_fn=check_allowed)


__all__ = [
    "ALL_TIERS",
    "CAPABILITY_MATRIX",
    "GPU_TIERS",
    "LARGE_ONLY_TIERS",
    "MEDIUM_PLUS_TIERS",
    "MIN_READ_FLOOR_BYTES",
    "TIER_PROFILES",
    "active_read_modes",
    "active_runtime_actions",
    "active_tool_definitions",
    "build_arch_c_system",
    "build_draft_system",
    "build_inline_contract",
    "build_review_1file_system",
    "build_tier_routing_hint",
    "check_allowed",
    "get_tier_profile",
    "get_tier_strategy",
    "normalize_tier",
    "server_instructions",
    "zero_gpu_profile_dict",
]
