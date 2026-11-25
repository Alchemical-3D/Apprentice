"""Runtime-selected Tier Strategy registry (`0-GPU`, `S`, `M`, `L`) — Branch B + 2a."""
from __future__ import annotations

from .base import (
    ARCH_C_MANDATORY_RULES,
    ARCH_C_SYSTEM_BASE,
    REVIEW_1FILE_MANDATORY_RULES,
    REVIEW_1FILE_SYSTEM_BASE,
    BaseTierStrategy,
    TierProfileSpec,
)
from .tier_0gpu import STRATEGY as _S_0GPU
from .tier_l import STRATEGY as _S_L
from .tier_m import STRATEGY as _S_M
from .tier_s import STRATEGY as _S_S

TIER_STRATEGIES: dict[str, BaseTierStrategy] = {
    "0-GPU": _S_0GPU,
    "S": _S_S,
    "M": _S_M,
    "L": _S_L,
}

TIER_PROFILES: dict[str, TierProfileSpec] = {k: strat.spec for k, strat in TIER_STRATEGIES.items()}


def normalize_tier(tier: str | None) -> str:
    t = str(tier or "").strip().upper()
    return t if t in {"S", "M", "L"} else "0-GPU"


def get_tier_strategy(tier: str | None) -> BaseTierStrategy:
    """Return the active runtime TierStrategy for `0-GPU`, `S`, `M`, or `L` (<0.01 ms)."""
    return TIER_STRATEGIES[normalize_tier(tier)]


def get_tier_profile(tier: str | None) -> TierProfileSpec:
    """Return the immutable TierProfileSpec for `0-GPU`, `S`, `M`, or `L`."""
    return TIER_PROFILES[normalize_tier(tier)]


__all__ = [
    "ARCH_C_MANDATORY_RULES", "ARCH_C_SYSTEM_BASE",
    "REVIEW_1FILE_MANDATORY_RULES", "REVIEW_1FILE_SYSTEM_BASE",
    "BaseTierStrategy", "TierProfileSpec",
    "TIER_PROFILES", "TIER_STRATEGIES", "get_tier_profile", "get_tier_strategy", "normalize_tier",
]
