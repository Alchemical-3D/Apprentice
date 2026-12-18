"""Tier M (Workhorse 12B-26B / >12K ctx, <=2 slots) isolated strategy module."""
from __future__ import annotations

from .base import MultiSlotTierStrategy, TierProfileSpec


class TierMStrategy(MultiSlotTierStrategy):
    spec = TierProfileSpec(
        tier="M", pp_seed=1600.0, tg_seed=55.0, max_slots=2, allow_deep=False,
        max_raw_chunks=32, max_post_pf_targeted=32, max_post_pf_untargeted=32,
        repack_chunk_tokens=18000, arch_c_max_out=1536,
        arch_c_prompt_delta="5. Output raw JSON starting directly with { (never use markdown code fences).",
        review_diff_bytes=163_840,
        review_1file_max_lines=0, review_1file_max_bytes=163_840, review_max_out=768, review_error_only=True, review_prompt_delta="",
        schema_include_summary=False, arch_c_max_items=8,
        eta_guard_enabled=False, multi_file_auto_fallback=False, allow_second_eyes_nudge=True,
        draft_max_out=2560, tasks_wire_budget=14_000,
    )


STRATEGY = TierMStrategy()
