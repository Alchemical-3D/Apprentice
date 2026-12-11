"""Tier L (Powerhouse >=30B @ >=49K / >=27B dense @ >=65K, <=3 slots) isolated strategy module."""
from __future__ import annotations

from .base import MultiSlotTierStrategy, TierProfileSpec


class TierLStrategy(MultiSlotTierStrategy):
    spec = TierProfileSpec(
        tier="L", pp_seed=1400.0, tg_seed=45.0, max_slots=3, allow_deep=True,
        max_raw_chunks=32, max_post_pf_targeted=32, max_post_pf_untargeted=32,
        repack_chunk_tokens=24000, arch_c_max_out=2048,
        arch_c_prompt_delta="5. Output raw JSON starting directly with { (never use markdown code fences).",
        review_diff_bytes=327_680,
        review_1file_max_lines=0, review_1file_max_bytes=327_680, review_max_out=1024, review_error_only=True, review_prompt_delta="",
        schema_include_summary=False, arch_c_max_items=8,
        eta_guard_enabled=False, multi_file_auto_fallback=False, allow_second_eyes_nudge=True,
        draft_max_out=3584, bpt_low_max=2.25, bpt_mid_max=3.45, tasks_sync_max_bytes=160_000, tasks_wire_budget=9_600,
    )


STRATEGY = TierLStrategy()
