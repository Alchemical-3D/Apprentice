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
        draft_max_out=4096, bpt_low_max=2.25, bpt_mid_max=3.45, tasks_sync_max_bytes=160_000, tasks_wire_budget=18_000,
        deep_read_max_out=6144, deep_review_max_out=4096, deep_max_input_tokens=28_000, review_max_gpu_files=12,
        review_crossfile_deep=True,
    )

    def build_routing_hint(self, *, wave: str, kb: int, eff_slots: int) -> str:
        if wave != "4":
            return super().build_routing_hint(wave=wave, kb=kb, eff_slots=eff_slots)
        slot_lbl = f"{eff_slots} slots" if eff_slots > 1 else "1-file sync"
        cap_f = self.spec.review_max_gpu_files
        cap_kb = self.spec.tasks_sync_max_bytes // 1000
        parts = [
            f"Wave 4 Tier L ({slot_lbl}, <~{kb}KB/chunk): triage/Q&A/diffs/multi-file >=4KB -> `apprentice_read` (`tasks=[<= {eff_slots} sync]` <={cap_kb}KB)",
            f"dirty diffs/tests -> `apprentice_review(focus='tests:<path>' | 'gpu' <={cap_f}f)`",
            "native `read_file` ONLY for <4KB or active edits (full-file or targeted `#L` ranges)",
            "call tools directly (skip MCP schema `.json`)",
            "exclusive high-reasoning -> `deep=True, async_job=True` (read/review)",
            "`apprentice_draft(<=130L brand-new; async_job=True >100L)`",
        ]
        return "[APPRENTICE TIER L] " + "; ".join(parts) + "."

    def build_contract_rule(self, *, wave: str) -> str:
        if wave != "4":
            return super().build_contract_rule(wave=wave)
        cap_f = self.spec.review_max_gpu_files
        cap_kb = self.spec.tasks_sync_max_bytes // 1000
        return (
            f"Tier L ({self.spec.max_slots}-slot parallel tasks=[<={self.spec.max_slots} <={cap_kb}KB]): "
            f"mode='extract' for exact-symbol/table lookups, 'outline' for maps, 'auto' (+include_git_diff), "
            f"review(focus='gpu' <={cap_f}f|'tests:<path>'), deep=True (async_job=True only; exclusive full-ctx read/review), draft(<=130L new files)."
        )


STRATEGY = TierLStrategy()
