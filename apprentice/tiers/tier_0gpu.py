"""0-GPU (Offline / Unloaded / Wave 0) tier strategy."""
from __future__ import annotations

from .base import BaseTierStrategy, TierProfileSpec


class Tier0GpuStrategy(BaseTierStrategy):
    spec = TierProfileSpec(
        tier="0-GPU", pp_seed=0.0, tg_seed=0.0, max_slots=0, allow_deep=False,
        max_raw_chunks=0, max_post_pf_targeted=0, max_post_pf_untargeted=0,
        repack_chunk_tokens=0, arch_c_max_out=0, arch_c_prompt_delta="",
        review_diff_bytes=65_536,
        review_1file_max_lines=0, review_1file_max_bytes=0, review_max_out=0, review_error_only=False, review_prompt_delta="",
        schema_include_summary=True, arch_c_max_items=8,
        eta_guard_enabled=False, multi_file_auto_fallback=False, allow_second_eyes_nudge=False,
    )

    def build_routing_hint(self, *, wave: str, kb: int, eff_slots: int) -> str:
        if wave in {"3B", "4"}:
            gpu_ban = "; GPU tools disabled — do NOT call `apprentice_draft`, `mode='answer'`, or `focus='gpu'` (write new files natively)"
        elif wave != "0":
            gpu_ban = "; GPU tools disabled — do NOT call `mode='answer'` or `focus='gpu'`"
        else:
            gpu_ban = ""
        return (
            f"[APPRENTICE WAVE {wave} — 0-GPU] Keep ALL <4KB single files native{gpu_ban}. "
            "For >=4KB files/logs/batches, use 1-call OR-matched `apprentice_read(mode='extract'|'outline'|'sieve'|'slice')` (never pair outline+extract). "
            "Call tools directly (skip MCP schema `.json`). Use `apprentice_review(repo, focus=''|'tests:<a.py b.py>'|'validators:<a,b>')` for 1-call checks+receipts."
        )

    def build_contract_rule(self, *, wave: str) -> str:
        if wave in {"3A", "3B", "4"}:
            return f"Wave {wave} (0-GPU offline): mode='extract' for exact-symbol/multi-file lookups, 'outline' for maps, 'sieve' for logs ('auto' falls back to 0-GPU), review(focus=''|'tests:<path>')."
        return f"Wave {wave} (0-GPU offline): auto falls back to 0-GPU extract; use mode='outline' for module maps, mode='extract' for multi-file; NEVER pair outline+extract."


STRATEGY = Tier0GpuStrategy()
