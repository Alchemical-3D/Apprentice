"""Tier L (Powerhouse >=30B @ >=49K / >=27B dense @ >=65K, <=3 slots) isolated strategy module."""
from __future__ import annotations

from .base import MultiSlotTierStrategy, TierProfileSpec


class TierLStrategy(MultiSlotTierStrategy):
    spec = TierProfileSpec(
        tier="L", pp_seed=1400.0, tg_seed=45.0, max_slots=3, allow_deep=True,
        max_raw_chunks=32, max_post_pf_targeted=32, max_post_pf_untargeted=32,
        repack_chunk_tokens=24000, arch_c_max_out=2048, arch_c_prompt_delta="",
        review_diff_bytes=327_680,
        review_1file_max_lines=0, review_1file_max_bytes=327_680, review_max_out=1024, review_error_only=True, review_prompt_delta="",
        schema_include_summary=False, arch_c_max_items=8,
        eta_guard_enabled=False, multi_file_auto_fallback=False, allow_second_eyes_nudge=True,
        draft_max_out=3584,
    )


STRATEGY = TierLStrategy()
