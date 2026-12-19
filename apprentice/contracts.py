"""Plane-1 inline cloud-host contract & 1-line hook tier routing hint builders.

Extracted from `capabilities.py` so compact wire-budgeted contract rendering
stays cleanly separated from capability matrix policy and MCP tool schemas.
"""
from __future__ import annotations

from typing import Any

from .mcp_schemas import active_read_modes, active_runtime_actions
from .tiers import get_tier_profile, get_tier_strategy, normalize_tier


def build_tier_routing_hint(
    *, tier: str, kb: int, eff_slots: int, vram_regime: str = "full_vram",
) -> str:
    """Single source of truth for Hook PreInvocation/UserPromptSubmit 1-line tier routing hints."""
    norm = normalize_tier(tier)
    if norm == "0-GPU":
        return get_tier_strategy("0-GPU").build_routing_hint(kb=kb, eff_slots=eff_slots)
    if vram_regime == "degraded_offload":
        return "[APPRENTICE DEGRADED OFFLOAD — 0-GPU PREFERRED] Slow offload detected; use 0-GPU `apprentice_read` & `apprentice_review` CPU receipts."
    return get_tier_strategy(norm).build_routing_hint(kb=kb, eff_slots=eff_slots)


def build_inline_contract(
    tier: str = "0-GPU",
    *,
    validators: list[str] | None = None,
    vram_regime: str = "full_vram",
    check_allowed_fn: Any = None,
) -> dict[str, Any]:
    """Return compact, tier-specialized Cloud-Host contract (Plane 1) driven from active TierStrategy."""
    norm = normalize_tier(tier)
    degraded = (vram_regime == "degraded_offload") and (norm != "0-GPU")
    spec = get_tier_profile(norm)
    has_gpu = (spec.max_slots > 0) and not degraded
    if check_allowed_fn is not None:
        can_draft = bool(check_allowed_fn("draft.bounded", tier=norm, vram_regime=vram_regime)[0])
        can_mf = bool(check_allowed_fn("read.multi_file_gpu", tier=norm, vram_regime=vram_regime)[0])
    else:
        can_draft = has_gpu and (norm in {"M", "L"})
        can_mf = has_gpu and (norm in {"M", "L"})
    has_deep = has_gpu and spec.allow_deep
    eff_modes = [m for m in active_read_modes("0-GPU" if degraded else norm) if not (degraded and m == "answer")]

    if has_deep:
        rd_args = "(task,mode,files,repo,include_git_diff,tasks,async_job,deep)"
    elif has_gpu and spec.max_slots >= 2:
        rd_args = "(task,mode,files,repo,include_git_diff,tasks,async_job)"
    else:
        rd_args = "(task,mode,files,repo,async_job)"
    rd_sig = f"mode={'|'.join(eff_modes)}; default=auto; args={rd_args}"
    rv_focus = "''|'gpu'|'tests:<a.py b.py>'|'validators:<a,b>'" if has_gpu else "''|'tests:<a.py b.py>'|'validators:<a,b>'"
    rv_sig = f"args=(repo,files,include_git_diff,focus={rv_focus},async_job{',deep' if has_deep else ''})"
    tier_rule = (
        "0-GPU (degraded offload): GPU paused; use mode='extract'|'outline'|'sieve'|'auto' & review CPU/tests; run runtime(action='calibrate') after freeing VRAM."
        if degraded else get_tier_strategy(norm).build_contract_rule()
    )
    r3_draft = " & passing draft.validation.smoke" if can_draft else ""
    r3_scope = "heavy/multi-file GPU" if can_mf else "heavy GPU calls"
    rules = [
        "Call contract.tools w/ repo=<abs_path> (skip SKILL.md/.json/ls/stat). Task/prompt <=25w; <4KB native, >=4KB/unknown mode='auto'.",
        tier_rule,
        f"Never double-call one file (outline/extract+auto). Trust blocks{r3_draft}; overlap {r3_scope} via async_job=True & collect on ready_jobs.",
    ]

    tools_map: dict[str, str] = {"apprentice_read": rd_sig}
    if can_draft:
        draft_lim = "<=130L" if has_deep else "<=80L"
        tools_map["apprentice_draft"] = f"args=(target_file,prompt,context_files,repo,smoke_cmd,async_job,apply_on_ok); reads context_files internally (never pre-read); {draft_lim} new"
    tools_map["apprentice_review"] = rv_sig
    tools_map["apprentice_runtime"] = f"action={'|'.join(active_runtime_actions())}; lifecycle:user_confirmed=True"
    contract: dict[str, Any] = {
        "gpu_calls": has_gpu,
        "tools": tools_map,
        "rules": rules,
    }
    if validators:
        contract["registered_validators"] = list(validators)
    return contract
