"""Lightweight, backend-agnostic Antigravity lifecycle hook for Apprentice v3.0.

Handles:
  - `SessionStart`: Marks Turn-1 notice pending (zero pre-prompt noise).
  - `PreInvocation`: Fast (<150ms) auto-discovery across LM Studio / Ollama /
    llama.cpp; injects concise Turn-1 / state-transition guidance with live
    model, discovered Tier S/M/L, and goal metrics (Calls, Saved tokens, Median s).
  - `PreToolUse` (`run_command`): Blocks ONLY raw loopback inference HTTP calls
    (e.g., `curl http://127.0.0.1:1234/v1/chat/completions`) so Apprentice safety
    firewalls apply — never false-blocking normal Python/git developer commands.
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .backends import discover_backend, resolve_cache_dir
from .sprint import format_ledger_status_line, summarize_goal_metrics

IDLE_RENOTIFY_S = 900.0
RAW_LOOPBACK_INFERENCE_RE = re.compile(
    r"\b(?:curl|wget|http|xh)\b[^\n]*(?:127\.0\.0\.1|localhost|\[::1\]):(?:1234|11434|8080)",
    re.IGNORECASE,
)


def _hook_state_path(conv_id: str) -> Path:
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", conv_id or "default")[:64] or "default"
    d = resolve_cache_dir() / "hook_state"
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{safe}.json"


def _load_state(conv_id: str) -> dict[str, Any]:
    p = _hook_state_path(conv_id)
    if not p.is_file():
        return {}
    try:
        obj = json.loads(p.read_text(encoding="utf-8"))
        return obj if isinstance(obj, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _save_state(conv_id: str, data: dict[str, Any]) -> None:
    p = _hook_state_path(conv_id)
    try:
        p.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        os.chmod(p, 0o600)
    except OSError:
        pass


def _build_routing_hint(tier: str, max_slots: int) -> str:
    if tier == "S":
        return (
            "[APPRENTICE TIER S — COMPACT] Map locally (>=4KB files, logs, diffs) via fast STANDARD "
            "`apprentice_read` / `apprentice_draft` (1 slot); keep deep cross-file reasoning native on cloud."
        )
    return (
        f"[APPRENTICE TIER {tier} — AGILE SPRINT ({max_slots} slots)] "
        "Map locally, zoom natively: offload unfamiliar >=4KB files/logs/diffs (`apprentice_read`, "
        "or parallel `tasks=[...]`), isolated scripts/tests (`apprentice_draft`), and background "
        "Second-Eyes (`apprentice_review`, fast STANDARD default). Keep core edits & architecture native."
    )


def evaluate_hook_event(payload: dict[str, Any], *, api_url: str | None = None) -> dict[str, Any]:
    """Evaluate SessionStart, PreInvocation, or PreToolUse cleanly."""
    event = str(payload.get("hookEventName") or "")

    if event == "PreToolUse":
        tc = payload.get("toolCall") or {}
        if str(tc.get("name") or "") != "run_command":
            return {"decision": "allow"}
        cmd = str(((tc.get("args") or {}).get("CommandLine")) or "")
        if RAW_LOOPBACK_INFERENCE_RE.search(cmd):
            return {
                "decision": "deny",
                "reason": (
                    "[APPRENTICE_REQUIRED] Direct HTTP calls to local inference ports (:1234/:11434/:8080) "
                    "bypass safety firewalls. Route via `apprentice_read`, `apprentice_draft`, "
                    "`apprentice_review`, or `apprentice_runtime`."
                ),
            }
        return {"decision": "allow"}

    conv_id = str(payload.get("conversationId") or "default")
    prev = _load_state(conv_id)
    now = time.time()

    if event == "SessionStart":
        _save_state(conv_id, {**prev, "pending_notice": True, "updated_at": now})
        return {}

    # PreInvocation: fast loopback auto-discovery
    prof = discover_backend(api_url=api_url, timeout_s=0.12)
    metrics = summarize_goal_metrics()
    ledger_line = format_ledger_status_line(asdict(prof), metrics)

    prev_state = prev.get("state")
    pending = bool(prev.get("pending_notice"))
    idle_due = (
        prev.get("updated_at") is not None
        and prof.state != "ONLINE_READY"
        and (now - float(prev["updated_at"])) >= IDLE_RENOTIFY_S
    )

    steps: list[dict[str, Any]] = []
    if not prev or pending or prev_state != prof.state or idle_due:
        if prof.state == "ONLINE_READY":
            hint = _build_routing_hint(prof.tier, prof.max_slots)
            msg = (
                f"APPRENTICE={ledger_line}. {hint} "
                "Surface this line inside `### ▪ Project State Ledger` (`**Apprentice**` field) when opened or called."
            )
        else:
            msg = (
                f"APPRENTICE={prof.state} ({prof.backend} at {prof.api_url}). "
                "Surface inside `### ▪ Project State Ledger` (`**Apprentice**` field) — "
                "start/load your local model or ask user confirmation before `apprentice_runtime(user_confirmed=True)`."
            )
        steps.append({"systemMessage": {"systemMessage": msg}})

    _save_state(
        conv_id,
        {
            "state": prof.state,
            "model_id": prof.model_id,
            "tier": prof.tier,
            "pending_notice": False,
            "updated_at": now,
        },
    )
    return {"injectSteps": steps} if steps else {}


def run_hook_cli() -> int:
    """Read hook JSON from stdin and emit minimal compliant JSON to stdout."""
    raw = sys.stdin.read().strip()
    try:
        payload = json.loads(raw) if raw else {}
    except json.JSONDecodeError:
        payload = {}
    out = evaluate_hook_event(payload if isinstance(payload, dict) else {})
    sys.stdout.write(json.dumps(out) + "\n")
    sys.stdout.flush()
    return 0
