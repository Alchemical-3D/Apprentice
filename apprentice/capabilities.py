"""Public capability, inline-contract, and MCP schema facade over `tiers.py`.

Pure Layer-1 module (`[.tiers]` only, strictly acyclic). Consolidates tier policy
re-exports, Plane-1 inline host contracts, 1-line routing hints, and the unified
4-tool / <=26-parameter MCP JSON-schema definitions.
"""
from __future__ import annotations

from typing import Any

from . import __version__
from .tiers import (
    ALL_TIERS,
    CAPABILITY_MATRIX,
    GPU_TIERS,
    LARGE_ONLY_TIERS,
    MEDIUM_PLUS_TIERS,
    MIN_READ_FLOOR_BYTES,
    TIER_PROFILES,
    build_arch_c_system,
    build_draft_system,
    build_review_1file_system,
    check_allowed,
    get_tier_profile,
    get_tier_strategy,
    normalize_tier,
    zero_gpu_profile_dict,
)


def active_read_modes(tier: str | None = "0-GPU") -> list[str]:
    del tier  # Uniform single-runtime read modes across all tiers.
    return ["auto", "answer", "outline", "extract", "sieve", "slice"]


def active_runtime_actions() -> list[str]:
    return [
        "status", "on", "off", "0gpu", "calibrate",
        "collect", "jobs", "start", "load", "unload", "stop",
    ]


def active_tool_definitions(tier: str | None = None) -> list[dict[str, Any]]:
    """Build unified MCP tool schemas (4 tools, <= 26 params; tier specifics flow via inline contract)."""
    norm = None if tier is None else normalize_tier(tier)
    r_modes, rt_actions = active_read_modes(norm), active_runtime_actions()
    allow_deep = norm is None or get_tier_profile(norm).allow_deep

    rd_props: dict[str, Any] = {
        "task": {"type": "string", "description": "ALL targets/keywords in ONE string (OR-matched in 1 call: symbols, BOM/table terms, keys, or TBD/CONFLICT markers)."},
        "mode": {
            "type": "string",
            "default": "auto",
            "enum": r_modes,
            "description": (
                "auto (default; <=4KB/#L->slice, .log->sieve, empty->outline, >=4KB/diff->GPU w/ 0-GPU fallback), "
                "answer (GPU), extract, outline, sieve, slice."
            ),
        },
        "files": {"type": "array", "items": {"type": "string"}, "description": "Paths or `path#Lstart-Lend` slices (batch in 1 call)."},
        "repo": {"type": "string", "description": "Absolute path to repository root (never '.')."},
        "include_git_diff": {"type": "boolean", "default": False},
        "async_job": {
            "type": "boolean",
            "default": False,
            "description": "Background GPU read/tasks; overlap before runtime(action='collect'), never solo async+collect.",
        },
        "tasks": {
            "type": "array",
            "description": "Parallel sub-tasks (tier limits via runtime on).",
            "items": {
                "type": "object",
                "properties": {
                    "task": {"type": "string"},
                    "mode": {"type": "string", "enum": r_modes},
                    "files": {"type": "array", "items": {"type": "string"}},
                    "repo": {"type": "string"},
                    "include_git_diff": {"type": "boolean"},
                },
            },
        },
    }
    if allow_deep:
        rd_props["deep"] = {"type": "boolean", "default": False, "description": "Tier L exclusive high-reasoning mode (requires async_job=True)."}

    rv_props: dict[str, Any] = {
        "repo": {"type": "string", "description": "Absolute path to repository root (never '.')."},
        "files": {"type": "array", "items": {"type": "string"}, "description": "Optional paths (defaults to git-changed files)."},
        "include_git_diff": {"type": "boolean", "default": True, "description": "Include git diff (pass False if only syntax/secrets/tests needed)."},
        "focus": {
            "type": "string",
            "default": "",
            "description": "'' (AST+secrets+diff), 'tests[:a.py b.py]', 'validators[:a,b]', 'gpu[:constraint]' (code diff critic), or '+'-joined compound (e.g. 'gpu+tests:a.py+validators:v1').",
        },
        "async_job": {
            "type": "boolean",
            "default": False,
            "description": "Run CPU checks/tests/validators (0 GPU slots) or GPU critic in background; collect via runtime(action='collect').",
        },
    }
    if allow_deep:
        rv_props["deep"] = {"type": "boolean", "default": False, "description": "Tier L exclusive high-reasoning diff critic (requires async_job=True)."}

    rt_props: dict[str, Any] = {
        "action": {"type": "string", "default": "status", "enum": rt_actions},
        "user_confirmed": {"type": "boolean", "default": False},
        "job_ids": {"type": "array", "items": {"type": "string"}, "description": "Optional job IDs for action='collect'."},
        "wait_seconds": {"type": "number", "default": 50.0, "description": "Max seconds to wait on action='collect' (clamped 0..50s)."},
        "profile": {"type": "string", "default": "", "description": "Optional profile name for opt-in lifecycle commands (user_confirmed=True)."},
    }

    return [
        {
            "name": "apprentice_read",
            "description": "0-GPU deterministic extractor + grounded local GPU span-locator reader.",
            "inputSchema": {"type": "object", "properties": rd_props},
        },
        {
            "name": "apprentice_draft",
            "description": "Stage & validate bounded file-grounded tests/fixtures/templates/tools (`apply_on_ok=True` writes brand-new target).",
            "inputSchema": {
                "type": "object",
                "required": ["target_file", "prompt"],
                "properties": {
                    "target_file": {"type": "string"},
                    "prompt": {"type": "string"},
                    "context_files": {"type": "array", "items": {"type": "string"}},
                    "repo": {"type": "string"},
                    "smoke_cmd": {"type": "array", "items": {"type": "string"}},
                    "async_job": {"type": "boolean", "default": False},
                    "apply_on_ok": {"type": "boolean", "default": True},
                },
            },
        },
        {
            "name": "apprentice_review",
            "description": "0-GPU checks/tests/validators (0-GPU async) + opt-in code diff GPU critic (focus='gpu').",
            "inputSchema": {"type": "object", "required": ["repo"], "properties": rv_props},
        },
        {
            "name": "apprentice_runtime",
            "description": "Toggle session on/off, collect/list async jobs, calibrate, or run user-confirmed lifecycle.",
            "inputSchema": {"type": "object", "properties": rt_props},
        },
    ]


def server_instructions() -> str:
    ver = f"r{__version__}"
    return (
        f"Apprentice {ver} (0-GPU Python ALWAYS ON Turn 1 for all models; local GPU defaults AUTO on Mid-Deep hosts for "
        "Tier M/L multi-slot reads/reviews/drafts + Tier L exclusive async deep=True reasoning, wide <=12f review & <=130L brand-new drafts)."
    )


def build_tier_routing_hint(
    *, tier: str, kb: int, eff_slots: int, vram_regime: str = "full_vram",
) -> str:
    """Single source of truth for Hook SessionStart/PreInvocation/UserPromptSubmit 1-line tier routing hints."""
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
) -> dict[str, Any]:
    """Return compact, tier-specialized Cloud-Host contract (Plane 1) driven from active TierStrategy."""
    norm = normalize_tier(tier)
    degraded = (vram_regime == "degraded_offload") and (norm != "0-GPU")
    spec = get_tier_profile(norm)
    has_gpu = (spec.max_slots > 0) and not degraded
    can_draft = bool(check_allowed("draft.bounded", tier=norm, vram_regime=vram_regime)[0])
    can_mf = bool(check_allowed("read.multi_file_gpu", tier=norm, vram_regime=vram_regime)[0])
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


__all__ = [
    "ALL_TIERS",
    "CAPABILITY_MATRIX",
    "GPU_TIERS",
    "LARGE_ONLY_TIERS",
    "MEDIUM_PLUS_TIERS",
    "MIN_READ_FLOOR_BYTES",
    "TIER_PROFILES",
    "active_read_modes",
    "active_runtime_actions",
    "active_tool_definitions",
    "build_arch_c_system",
    "build_draft_system",
    "build_inline_contract",
    "build_review_1file_system",
    "build_tier_routing_hint",
    "check_allowed",
    "get_tier_profile",
    "get_tier_strategy",
    "normalize_tier",
    "server_instructions",
    "zero_gpu_profile_dict",
]
