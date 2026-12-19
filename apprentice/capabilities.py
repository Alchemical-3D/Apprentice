"""Public capability, inline-contract, and MCP schema facade over `tiers.py`.

Kept strictly acyclic (`[.tiers, .contracts, .mcp_schemas]`) so callers resolve
unified tier gates, contracts, and tool schemas cleanly without circular imports.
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
from .tiers import (
    ALL_TIERS,
    CAPABILITY_MATRIX,
    GPU_TIERS,
    LARGE_ONLY_TIERS,
    MEDIUM_PLUS_TIERS,
    MIN_READ_FLOOR_BYTES,
    TIER_PROFILES,
    build_arch_c_system,
    build_draft_system,
    build_review_1file_system,
    check_allowed,
    get_tier_profile,
    get_tier_strategy,
    normalize_tier,
    zero_gpu_profile_dict,
)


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
