"""Unified MCP tool definitions and server instructions (<=4 tools, <=26 params).

Extracted from `capabilities.py` so MCP JSON-schema generation stays isolated from
the capability policy matrix and inline host contract builder.
"""
from __future__ import annotations

from typing import Any

from . import __version__
from .tiers import get_tier_profile, normalize_tier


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
