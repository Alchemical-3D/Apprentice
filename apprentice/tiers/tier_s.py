"""Tier S (Compact 4B-8B / <=12K ctx, 1-slot) isolated strategy module (Branch B+)."""
from __future__ import annotations

from .base import BaseTierStrategy, TierProfileSpec


class TierSStrategy(BaseTierStrategy):
    spec = TierProfileSpec(
        tier="S", pp_seed=1000.0, tg_seed=55.0, max_slots=1, allow_deep=False,
        max_raw_chunks=64, max_post_pf_targeted=2, max_post_pf_untargeted=1,
        repack_chunk_tokens=6000, arch_c_max_out=1024,
        arch_c_prompt_delta="5. Keep findings terse and non-overlapping while covering every requested question and target.",
        review_untracked_file_bytes=16_384, review_untracked_total_bytes=49_152, review_diff_bytes=65_536,
        review_1file_max_lines=80, review_1file_max_bytes=8192, review_max_out=512, review_error_only=False,
        review_prompt_delta="5. When in doubt on a clean refactor, return items: [] — never emit informational or approval notes.",
        schema_include_summary=True, arch_c_max_items=8,
        eta_guard_enabled=True, multi_file_auto_fallback=True, allow_second_eyes_nudge=False,
    )

    def arch_c_task_rules(self) -> str:
        return (
            "1. Cover EVERY numbered item, sub-question, and listed Required target present in this chunk (1-15 lines per span, up to 8 concise, non-overlapping spans per chunk "
            "on the exact enforcement/guard/config/table/definition lines, preferring real logic/tables over doc/help strings; "
            "never emit whole multi-branch bodies, bare import lines, tangential helpers, or redundant sub-spans).\n"
            "2. For any named function, class, constant, or heading, set start_line on its `def`/`class`/assignment/heading header line. "
            "When an answer depends on module constants/enums/tables referenced by a function, include their definition lines too."
        )

    def build_routing_hint(self, *, wave: str, kb: int, eff_slots: int) -> str:
        if wave == "1":
            return f"[APPRENTICE TIER S] Wave 1 Tier S (1-file <=1 chunk, <~{kb}KB/chunk): use `apprentice_read` (auto/answer 1-file >=4KB; extract multi-file 0-GPU)."
        if wave in {"2", "3A", "3B", "4"}:
            return (
                f"[APPRENTICE TIER S] Wave {wave} Tier S (1-slot async/sync, Prefilter-First <={self.spec.max_post_pf_targeted} targeted ch, <~{kb}KB/chunk): "
                "overlap `apprentice_read(async_job=True)` with `0-GPU extract`/`outline` or `apprentice_review(focus='tests', async_job=True)`; "
                f"opt-in 1-file `focus='gpu'` (<={self.spec.review_1file_max_lines}L/{self.spec.review_1file_max_bytes // 1024}KB code diffs); never solo async+collect."
            )
        return f"[APPRENTICE TIER S] Wave {wave} Tier S (1-file sync, <~{kb}KB/chunk): use `apprentice_read`."

    def build_contract_rule(self, *, wave: str) -> str:
        if wave in {"3A", "3B", "4"}:
            return (
                f"Tier S (1-slot, <={self.spec.max_post_pf_targeted} targeted / <={self.spec.max_post_pf_untargeted} untargeted ch): "
                "mode='extract' for multi-file/symbol lookups, 'outline' for maps, 'auto' (1-file GPU w/ 2ms 0-GPU fallback), "
                f"1-file review(focus='gpu' <={self.spec.review_1file_max_lines}L/{self.spec.review_1file_max_bytes // 1024}KB | 'tests:<path>')."
            )
        return (
            f"Wave {wave} Tier S: 1-file GPU reads (Prefilter-First <={self.spec.max_post_pf_targeted} targeted / <={self.spec.max_post_pf_untargeted} untargeted ch; "
            f"mode='auto' overflow & offline/degraded fall back in 2ms to 0-GPU extract/outline) & scoped 1-file diff critic focus='gpu' (<={self.spec.review_1file_max_lines}L/{self.spec.review_1file_max_bytes // 1024}KB; non-code auto-skips). "
            "Use mode='outline' for module maps, mode='extract' for multi-file batches; NEVER pair outline+extract."
        )


STRATEGY = TierSStrategy()
