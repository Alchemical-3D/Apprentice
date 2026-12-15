"""Plane-1 inline cloud-host contract & 1-line hook tier routing hint builders.

Extracted from `capabilities.py` so compact wire-budgeted contract rendering
stays cleanly separated from capability matrix policy and MCP tool schemas.
"""
from __future__ import annotations

from typing import Any

from ._wave import get_active_wave, is_wave_enabled, normalize_wave
from .mcp_schemas import active_read_modes, active_runtime_actions
from .tiers import get_tier_profile, get_tier_strategy, normalize_tier


def build_tier_routing_hint(
    *, wave: str, tier: str, kb: int, eff_slots: int, vram_regime: str = "full_vram",
) -> str:
    """Single source of truth for Hook PreInvocation/UserPromptSubmit 1-line tier routing hints."""
    cur, norm = normalize_wave(wave), normalize_tier(tier)
    if cur == "0" or norm == "0-GPU":
        return get_tier_strategy("0-GPU").build_routing_hint(wave=cur, kb=kb, eff_slots=eff_slots)
    if vram_regime == "degraded_offload":
        return "[APPRENTICE DEGRADED OFFLOAD — 0-GPU PREFERRED] Slow offload detected; use Wave 0 `apprentice_read` & `apprentice_review` CPU receipts."
    return get_tier_strategy(norm).build_routing_hint(wave=cur, kb=kb, eff_slots=eff_slots)


def build_inline_contract(
    wave: int | str | None = None,
    tier: str = "0-GPU",
    *,
    validators: list[str] | None = None,
    vram_regime: str = "full_vram",
    check_allowed_fn: Any = None,
) -> dict[str, Any]:
    """Return compact, tier-specialized Cloud-Host contract (Plane 1) driven from active TierStrategy."""
    cur, norm = (get_active_wave() if wave is None else normalize_wave(wave)), normalize_tier(tier)
    has_w1, has_w2, has_w3a = (
        is_wave_enabled("1", wave=cur), is_wave_enabled("2", wave=cur), is_wave_enabled("3A", wave=cur),
    )
    degraded = (vram_regime == "degraded_offload") and has_w1 and (norm != "0-GPU")
    spec = get_tier_profile(norm)
    has_gpu = (spec.max_slots > 0) and not degraded
    if check_allowed_fn is not None:
        can_draft = bool(check_allowed_fn("draft.bounded", tier=norm, wave=cur, vram_regime=vram_regime)[0])
        can_mf = bool(check_allowed_fn("read.multi_file_gpu", tier=norm, wave=cur, vram_regime=vram_regime)[0])
    else:
        can_draft = is_wave_enabled("3B", wave=cur) and has_gpu and (norm in {"M", "L"})
        can_mf = has_w3a and has_gpu and (norm in {"M", "L"})
    has_w4_l = is_wave_enabled("4", wave=cur) and has_gpu and spec.allow_deep
    eff_modes = [m for m in active_read_modes(cur, "0-GPU" if degraded else norm) if not (degraded and m == "answer")]
    if has_w2:
        if has_w4_l:
            rd_args = "(task,mode,files,repo,include_git_diff,tasks,async_job,deep)"
        elif has_w3a and has_gpu and spec.max_slots >= 2:
            rd_args = "(task,mode,files,repo,include_git_diff,tasks,async_job)"
        else:
            rd_args = "(task,mode,files,repo,async_job)"
        rd_sig = f"mode={'|'.join(eff_modes)}; default=auto; args={rd_args}"
        rv_focus = "''|'gpu'|'tests:<a.py b.py>'|'validators:<a,b>'" if has_gpu else "''|'tests:<a.py b.py>'|'validators:<a,b>'"
        rv_sig = f"args=(repo,files,include_git_diff,focus={rv_focus},async_job{',deep' if has_w4_l else ''})"
        tier_rule = (
            f"Wave {cur} (degraded offload — 0-GPU): GPU paused; use mode='extract'|'outline'|'sieve'|'auto' & review CPU/tests; run runtime(action='calibrate') after freeing VRAM."
            if degraded else get_tier_strategy(norm).build_contract_rule(wave=cur)
        )
        r3_draft = " & passing draft.validation.smoke" if can_draft else ""
        r3_scope = "heavy/multi-file GPU" if can_mf else "heavy GPU calls"
        rules = [
            "Call contract.tools w/ repo=<abs_path> (skip SKILL.md/.json/ls/stat). Task/prompt <=25w; <4KB native, >=4KB/unknown mode='auto'.",
            tier_rule,
            f"Never double-call one file (outline/extract+auto). Trust blocks{r3_draft}; overlap {r3_scope} via async_job=True & collect on ready_jobs.",
        ] if has_w3a else [
            "Pass repo=<abs_path>; call tools directly from contract.tools (skip .json schema reads). Read known <4KB natively; never ls/stat/wc—auto returns <=4KB verbatim (1ms).",
            tier_rule,
            "Async: set async_job=True ONLY when overlapping other work (extract/edits/async tests) before runtime(action='collect'); NEVER solo async + immediate collect.",
            "Never re-read returned verbatim hunks/blocks/slices/sieves or pre-read apprentice_draft context_files. Lifecycle (start|load|unload|stop) requires user_confirmed=True.",
        ]
    else:
        rd_sig = f"mode={'|'.join(eff_modes)}" + ("; default=auto" if has_w1 else "") + "; args=(task,mode,files,repo)"
        rv_sig = "args=(repo,files,include_git_diff,focus=''|'tests:<a.py b.py>'|'validators:<a,b>')"
        rules = (
            [
                "Pass repo=<abs_path> (never '.'). Read known <4KB single files natively with read_file; NEVER run ls/stat/wc just to check file size — use Wave 0 for >=4KB or unknown-size files/logs/batches.",
                "extract OR-matches ALL query terms & files=[...] in 1 single call with verbatim Lstart-Lend blocks; NEVER pair outline+extract on the same file.",
                "Never re-read returned verbatim blocks/slices/sieves natively. Use apprentice_review(repo, include_git_diff=False, focus='tests:a.py b.py') for 1-call AST/secrets+tests.",
            ]
            if not has_w1
            else [
                "Pass repo=<abs_path> (never '.'). Read known <4KB single files natively with read_file; NEVER run ls/stat/wc just to check file size — if size is unknown, call apprentice_read(mode='auto') directly (<=4KB returns verbatim in 1ms on 0-GPU).",
                (
                    "Wave 1 (degraded offload — 0-GPU): GPU paused; use mode='extract'|'outline'|'sieve'|'auto' (falls back to 0-GPU); run runtime(action='calibrate') after freeing VRAM."
                    if degraded
                    else "Wave 1 GPU (mode='auto'|'answer') is strictly 1-file sync (Tier S <=1 chunk; offline/unloaded/degraded auto falls back to 0-GPU extract). Batch multi-file reads via mode='extract' (0-GPU); NEVER pair outline+extract on the same file."
                ),
                "Never re-read returned verbatim hunks/blocks/slices/sieves natively. Use apprentice_review(repo, include_git_diff=False, focus='tests:a.py b.py') for 1-call AST/secrets+tests.",
            ]
        )
    tools_map: dict[str, str] = {"apprentice_read": rd_sig}
    if can_draft:
        draft_lim = "<=130L" if has_w4_l else "<=80L"
        tools_map["apprentice_draft"] = f"args=(target_file,prompt,context_files,repo,smoke_cmd,async_job,apply_on_ok); reads context_files internally (never pre-read); {draft_lim} new"
    tools_map["apprentice_review"] = rv_sig
    rt_sfx = "; lifecycle:user_confirmed=True" if has_w2 else ""
    tools_map["apprentice_runtime"] = f"action={'|'.join(active_runtime_actions(cur))}{rt_sfx}"
    contract: dict[str, Any] = {
        "gpu_calls": has_w1 and has_gpu,
        "tools": tools_map,
        "rules": rules,
    }
    if validators:
        contract["registered_validators"] = list(validators)
    return contract
