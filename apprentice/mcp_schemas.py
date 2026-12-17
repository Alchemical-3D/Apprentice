"""Wave-filtered MCP tool definitions and server instructions (<=4 tools, <=26 params).

Extracted from `capabilities.py` so MCP JSON-schema generation stays isolated from
the capability policy matrix and inline host contract builder.
"""
from __future__ import annotations

from typing import Any

from . import __version__
from ._wave import get_active_wave, is_wave_enabled, normalize_wave
from .tiers import get_tier_profile, normalize_tier


def active_read_modes(wave: int | str | None = None, tier: str | None = "0-GPU") -> list[str]:
    cur = get_active_wave() if wave is None else normalize_wave(wave)
    modes = ["outline", "extract", "sieve", "slice"]
    if is_wave_enabled("1", wave=cur):
        modes = ["auto", "answer", *modes]
    return modes


def active_runtime_actions(wave: int | str | None = None) -> list[str]:
    cur = get_active_wave() if wave is None else normalize_wave(wave)
    actions = ["status", "on", "off"]
    if is_wave_enabled("1", wave=cur):
        actions.extend(["0gpu", "calibrate"])
    if is_wave_enabled("2", wave=cur):
        actions.extend(["collect", "jobs", "start", "load", "unload", "stop"])
    return actions


def active_tool_definitions(wave: int | str | None = None, tier: str | None = None) -> list[dict[str, Any]]:
    """Build wave-filtered MCP tool schemas (<= 4 tools, <= 26 params; tier specifics flow via inline contract)."""
    cur = get_active_wave() if wave is None else normalize_wave(wave)
    norm = None if tier is None else normalize_tier(tier)
    r_modes, rt_actions = active_read_modes(cur, norm), active_runtime_actions(cur)
    has_w1, has_w2 = is_wave_enabled("1", wave=cur), is_wave_enabled("2", wave=cur)
    has_w3a, has_w3b = is_wave_enabled("3A", wave=cur), is_wave_enabled("3B", wave=cur)
    has_w4_l = is_wave_enabled("4", wave=cur) and (norm is None or get_tier_profile(norm).allow_deep)

    if not has_w1:
        rd_mode_desc = "extract (default; 1-call verbatim blocks, do NOT pair with outline), outline (AST/heading map >=4KB), sieve (logs >=4KB), slice (#L ranges)."
    elif not has_w3a:
        rd_mode_desc = (
            "auto (default; <=4KB/#L->slice, .log->sieve, empty task->outline, >=4KB 1-file->grounded GPU answer w/ 0-GPU fallback), "
            "answer (1-file GPU), extract (0-GPU multi-file/fast), outline (0-GPU module/architecture map), sieve, slice."
        )
    else:
        rd_mode_desc = (
            "auto (default; <=4KB/#L->slice, .log->sieve, empty->outline, >=4KB/diff->GPU w/ 0-GPU fallback), "
            "answer (GPU), extract, outline, sieve, slice."
        )
    rd_files_desc = (
        "1 path for auto/answer (GPU), or 1+ paths for 0-GPU extract/outline/sieve/slice (`path#Lstart-Lend` supported)."
        if (has_w1 and not has_w3a)
        else "Paths or `path#Lstart-Lend` slices (batch in 1 call)."
    )
    rd_props: dict[str, Any] = {
        "task": {"type": "string", "description": "ALL targets/keywords in ONE string (OR-matched in 1 call: symbols, BOM/table terms, keys, or TBD/CONFLICT markers)."},
        "mode": {"type": "string", "default": "auto" if has_w1 else "extract", "enum": r_modes, "description": rd_mode_desc},
        "files": {"type": "array", "items": {"type": "string"}, "description": rd_files_desc},
        "repo": {"type": "string", "description": "Absolute path to repository root (never '.')."},
    }
    if has_w3a:
        rd_props["include_git_diff"] = {"type": "boolean", "default": False}
    if has_w2:
        rd_props["async_job"] = {
            "type": "boolean", "default": False,
            "description": (
                "Overlap 1-slot async read with other work before runtime(action='collect'); NEVER solo async+collect."
                if not has_w3a
                else "Background GPU read/tasks; overlap before runtime(action='collect'), never solo async+collect."
            ),
        }
    if has_w3a:
        rd_props["tasks"] = {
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
        }
    if has_w4_l:
        rd_props["deep"] = {"type": "boolean", "default": False, "description": "Tier L exclusive high-reasoning mode (requires async_job=True)."}

    rd_desc = (
        "0-GPU deterministic extractor (AST outline, exact symbol/table/BOM/JSON/TOML/marker extract, log sieve, #L slice)."
        if not has_w1
        else (
            "0-GPU deterministic extractor + 1-file grounded local GPU span-locator reader (uniform >=4KB floor; auto falls back to 0-GPU offline)."
            if not has_w3a
            else "0-GPU deterministic extractor + grounded local GPU span-locator reader."
        )
    )
    tools: list[dict[str, Any]] = [{
        "name": "apprentice_read",
        "description": rd_desc,
        "inputSchema": {"type": "object", "properties": rd_props},
    }]

    if has_w3b:
        tools.append({
            "name": "apprentice_draft",
            "description": "Stage & validate bounded file-grounded tests/fixtures/templates/tools (`apply_on_ok=True` writes brand-new target).",
            "inputSchema": {
                "type": "object", "required": ["target_file", "prompt"],
                "properties": {
                    "target_file": {"type": "string"}, "prompt": {"type": "string"},
                    "context_files": {"type": "array", "items": {"type": "string"}}, "repo": {"type": "string"},
                    "smoke_cmd": {"type": "array", "items": {"type": "string"}},
                    "async_job": {"type": "boolean", "default": False}, "apply_on_ok": {"type": "boolean", "default": True},
                },
            },
        })

    rv_focus_desc = (
        "'' (AST+secrets+diff), 'tests[:a.py b.py]', 'validators[:a,b]', or '+'-joined compound (e.g. 'tests:a.py+validators:v1')."
        if not has_w2
        else (
            "'' (AST+secrets+diff), 'tests[:a.py b.py]', 'validators[:a,b]', 'gpu[:constraint]' (1-file diff critic; S<=80L/8KB, M<=160KB, L<=320KB), or '+'-joined compound (e.g. 'gpu+tests:a.py')."
            if not has_w3a
            else "'' (AST+secrets+diff), 'tests[:a.py b.py]', 'validators[:a,b]', 'gpu[:constraint]' (code diff critic), or '+'-joined compound (e.g. 'gpu+tests:a.py+validators:v1')."
        )
    )
    rv_props: dict[str, Any] = {
        "repo": {"type": "string", "description": "Absolute path to repository root (never '.')."},
        "files": {
            "type": "array", "items": {"type": "string"},
            "description": (
                "Optional paths (pass 1 file for Wave-2 focus='gpu'; defaults to git-changed files for CPU checks)."
                if not has_w3a
                else "Optional paths (defaults to git-changed files)."
            ),
        },
        "include_git_diff": {"type": "boolean", "default": True, "description": "Include git diff (pass False if only syntax/secrets/tests needed)."},
        "focus": {"type": "string", "default": "", "description": rv_focus_desc},
    }
    if has_w2:
        rv_props["async_job"] = {
            "type": "boolean", "default": False,
            "description": (
                "Run CPU checks/tests/validators (0 GPU slots) or 1-file GPU critic in background; collect via runtime(action='collect')."
                if not has_w3a
                else "Run CPU checks/tests/validators (0 GPU slots) or GPU critic in background; collect via runtime(action='collect')."
            ),
        }
    if has_w4_l:
        rv_props["deep"] = {"type": "boolean", "default": False, "description": "Tier L exclusive high-reasoning diff critic (requires async_job=True)."}
    tools.append({
        "name": "apprentice_review",
        "description": (
            "0-GPU checks (<250ms AST, secrets, real-line diff), distilled unittest/pytest (focus='tests'), or user-owned validators (focus='validators:<name>')."
            if not has_w2
            else (
                "0-GPU checks/tests/validators (0-GPU async supported) + opt-in 1-file code diff GPU critic (focus='gpu')."
                if not has_w3a
                else "0-GPU checks/tests/validators (0-GPU async) + opt-in code diff GPU critic (focus='gpu')."
            )
        ),
        "inputSchema": {"type": "object", "required": ["repo"], "properties": rv_props},
    })

    rt_props: dict[str, Any] = {"action": {"type": "string", "default": "status", "enum": rt_actions}, "user_confirmed": {"type": "boolean", "default": False}}
    if has_w2:
        rt_props["job_ids"] = {"type": "array", "items": {"type": "string"}, "description": "Optional job IDs for action='collect'."}
        rt_props["wait_seconds"] = {"type": "number", "default": 50.0, "description": "Max seconds to wait on action='collect' (clamped 0..50s)."}
        rt_props["profile"] = {"type": "string", "default": "", "description": "Optional profile name for opt-in lifecycle commands (user_confirmed=True)."}
    rt_desc = (
        "Toggle session on/off (returns compact active Wave-0 contract inline) or query status."
        if not has_w1
        else (
            "Toggle session on/off, query status, or calibrate local backend."
            if not has_w2
            else "Toggle session on/off, collect/list async jobs, calibrate, or run user-confirmed lifecycle."
        )
    )
    tools.append({
        "name": "apprentice_runtime",
        "description": rt_desc,
        "inputSchema": {"type": "object", "properties": rt_props},
    })
    return tools


def server_instructions(wave: int | str | None = None) -> str:
    cur = get_active_wave() if wave is None else normalize_wave(wave)
    ver = f"r{__version__}"
    if cur == "0":
        return (
            f"Apprentice {ver} Wave 0 (0-GPU Deterministic Python ALWAYS ON Turn 1 for all models): "
            "apprentice_read(outline|extract|sieve|slice) and apprentice_review(AST/secrets/diff, focus='tests'|'validators:<name>')."
        )
    if cur == "1":
        return (
            f"Apprentice {ver} Wave 1 (0-GPU Python ALWAYS ON Turn 1 for all models; local GPU defaults AUTO—ON Turn 1 on Mid-Deep hosts, 0-GPU on fast hosts; override via apprentice_runtime): "
            "apprentice_read(auto|answer|outline|extract|sieve|slice), apprentice_review(AST/secrets/diff/tests/validators), "
            "apprentice_runtime(on|0gpu|off|status|calibrate)."
        )
    if cur == "2":
        return (
            f"Apprentice {ver} Wave 2 (0-GPU Python ALWAYS ON Turn 1 for all models; local GPU defaults AUTO—ON Turn 1 on Mid-Deep hosts, 0-GPU on fast hosts; override via apprentice_runtime for 1-file grounded GPU reads, 1-slot async/CPU pool, opt-in lifecycle & 1-file diff critic)."
        )
    if cur == "3A":
        return (
            f"Apprentice {ver} Wave 3A (0-GPU Python ALWAYS ON Turn 1 for all models; local GPU defaults AUTO—ON Turn 1 on Mid-Deep hosts, 0-GPU on fast hosts for Tier M/L 2-slot parallel tasks=, multi-file GPU reads, include_git_diff, async/CPU pool & multi-file code diff critic)."
        )
    if cur == "3B":
        return (
            f"Apprentice {ver} Wave 3B (0-GPU Python ALWAYS ON Turn 1 for all models; local GPU defaults AUTO—ON Turn 1 on Mid-Deep hosts, 0-GPU on fast hosts for Tier M/L 2-slot reads/reviews, include_git_diff, async pool & bounded 30-80L apprentice_draft)."
        )
    return (
        f"Apprentice {ver} Wave 4 (0-GPU Python ALWAYS ON Turn 1 for all models; local GPU defaults AUTO on Mid-Deep hosts for "
        "Tier M/L multi-slot reads/reviews/drafts + Tier L exclusive async deep=True reasoning, wide <=12f review & <=130L brand-new drafts)."
    )
