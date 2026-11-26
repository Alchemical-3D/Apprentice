"""Tier L (Powerhouse >=30B @ >=49K / >=27B dense @ >=65K, <=3 slots) isolated strategy module (Branch B+)."""
from __future__ import annotations

from .base import BaseTierStrategy, TierProfileSpec


class TierLStrategy(BaseTierStrategy):
    spec = TierProfileSpec(
        tier="L", pp_seed=1400.0, tg_seed=45.0, max_slots=3, allow_deep=True,
        max_raw_chunks=32, max_post_pf_targeted=32, max_post_pf_untargeted=32,
        max_chunk_tokens=32768, repack_chunk_tokens=24000, arch_c_max_out=2048, arch_c_prompt_delta="",
        review_untracked_file_bytes=65_536, review_untracked_total_bytes=262_144, review_diff_bytes=327_680,
        review_1file_max_lines=0, review_1file_max_bytes=327_680, review_max_out=1024, review_error_only=True, review_prompt_delta="",
        schema_include_summary=False, arch_c_max_items=8,
        eta_guard_enabled=False, multi_file_auto_fallback=False, allow_second_eyes_nudge=True,
        draft_max_out=3584,
    )

    def arch_c_task_rules(self) -> str:
        return (
            "1. Cover EVERY numbered item, sub-question, and listed Required target present in this chunk (up to 6 concise, non-overlapping spans per chunk; "
            "keep each span tight—<=16 lines on the exact enforcement/guard/config/table/definition lines, preferring real logic/tables over doc/help strings; "
            "never emit whole multi-branch bodies, bare import lines, tangential helpers, or redundant sub-spans).\n"
            "2. For any named function, class, constant, or heading, set start_line on its `def`/`class`/assignment/heading header line. "
            "When an answer depends on module constants/enums/tables referenced by a function, include their definition lines too."
        )

    def review_task_rules(self) -> str:
        return (
            "1. Report ONLY definite, directly visible bugs introduced by `+` added or `-:` removed lines (keep each finding <=25 words, 1 crisp sentence): "
            "'error' = proven broken logic, runtime crash, security bypass, race/lock leak, inverted condition, deleted safety/zero/null check, or wrong slice indexing; "
            "'warn' = definite unhandled runtime edge case or resource hazard proven by the shown lines.\n"
            "2. Return items: [] whenever no definite bug is proven in the diff. NEVER speculate ('potential', 'likely', 'might', 'possibly'), "
            "NEVER flag unchanged context lines, NEVER assume variables/helpers defined or updated outside the shown diff hunks are missing or buggy, "
            "and NEVER flag equivalent refactors, valid Python idioms, defensive guards, or style/typing."
        )

    def build_routing_hint(self, *, wave: str, kb: int, eff_slots: int) -> str:
        if wave == "1":
            return f"[APPRENTICE TIER L] Wave 1 Tier L (1-file sync, <~{kb}KB/chunk): use `apprentice_read` (auto/answer 1-file >=4KB; extract multi-file 0-GPU)."
        if wave == "2":
            return (
                f"[APPRENTICE TIER L] Wave 2 Tier L (1-slot async/sync, <~{kb}KB/chunk): "
                "overlap `apprentice_read(async_job=True)` with `0-GPU extract`/`outline`/edits/`apprentice_review(focus='tests', async_job=True)`; "
                f"use 1-file `apprentice_review(files=[f], focus='gpu')` (<={self.spec.review_1file_max_bytes // 1024}KB code diffs; never solo async+collect)."
            )
        slot_lbl = f"{eff_slots} slots" if eff_slots > 1 else "1-file sync"
        parts = [f"Wave {wave} Tier L ({slot_lbl}, <~{kb}KB/chunk): use `apprentice_read`", f"`tasks=[<= {eff_slots} sync]` & diff-only `apprentice_review`"]
        if wave in {"3B", "4"}:
            parts.append("bounded 30-80L `apprentice_draft`")
        return "[APPRENTICE TIER L] " + "; ".join(parts) + "."

    def build_contract_rule(self, *, wave: str) -> str:
        cap_kb = self.spec.review_1file_max_bytes // 1024
        if wave in {"3A", "3B", "4"}:
            dr = ", bounded file-grounded apprentice_draft" if wave in {"3B", "4"} else ""
            return (
                f"Wave {wave} Tier L: {self.spec.max_slots}-slot parallel tasks=[<={self.spec.max_slots} sync], multi-file GPU reads, include_git_diff, "
                f"multi-file code diff critic focus='gpu' (<={cap_kb}KB total; non-code auto-skips){dr}. "
                "Use mode='outline' (2ms) for module maps, mode='extract' (0-GPU, <15ms) for pure exact-symbol/keyword lookups; NEVER pair outline+extract."
            )
        return (
            f"Wave {wave} Tier L: 1-file GPU reads (Prefilter-First; offline/degraded auto falls back to 0-GPU extract) & opt-in 1-file code diff critic "
            f"focus='gpu' (pass files=[1_file], <={cap_kb}KB; non-code auto-skips). "
            "Use mode='outline' (2ms, 100% symbols) for whole-file architecture maps, mode='extract' for multi-file batches; NEVER pair outline+extract."
        )


STRATEGY = TierLStrategy()
