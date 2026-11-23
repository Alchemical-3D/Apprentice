"""Portable, user-engaged lifecycle hook adapter for Apprentice v4.0.

Supports Antigravity (`SessionStart`, `PreInvocation`, `PreToolUse`) and
Claude Code (`SessionStart`, `UserPromptSubmit`, `PreToolUse`) uniformly:
  - Per-conversation `OFF` by default (`0` GPU probes/nudges until engaged).
  - Hybrid Mid-Deep model bar (`Neon`, `Carbon`, `Argon`, `Opus`, `Fable`;
    excludes `Hydrogen`, `Haiku`, `Sonnet`, `Flash`, `Mini`, `Nano`, `Orchestrator`)
    with Turn-2 `"auto"` transcript resolution & mid-session downgrade auto-pause.
  - Unconditional `PreToolUse` raw loopback HTTP firewall (`:1234/:11434/:8080`).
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

from .backends import ModelProfile, atomic_write_json, discover_backend, get_effective_slots, resolve_cache_dir
from .planner import LOG_EXTENSIONS, compute_context_budgets, compute_effective_chunk_cap
from .safety import load_apprentice_config, strip_dot_slash
from .sprint import format_conversation_ledger, get_session_control, read_live_active_jobs, summarize_goal_metrics

IDLE_RENOTIFY_S = 900.0
STEP_CADENCE = 80
MAX_TAIL_SCAN_BYTES = 512 * 1024
CPU_FAST_FLOOR_BYTES = 4096
GPU_SINGLE_FILE_FLOOR_BYTES = 10240
COMPACTION_TYPES = frozenset({"CHECKPOINT", "compact_boundary"})
READ_TOOLS = frozenset({"read_file", "Read", "view_file"})
WRITE_TOOLS = frozenset({"write_file", "Write"})
EDIT_TOOLS = frozenset({"edit_file", "Edit", "write_file", "Write"})
APPRENTICE_TOOLS = frozenset({"apprentice_read", "apprentice_draft", "apprentice_review"})
RAW_LOOPBACK_INFERENCE_RE = re.compile(
    r"\b(?:curl|wget|http|xh)\s+[^\n]*(?:127\.0\.0\.1|localhost|\[::1\]):(?:(?:1234|11434)\b|8080/(?:v1/|api/|completion\b|props\b|slots\b|tokenize\b|embedding\b|infill\b))",
    re.IGNORECASE,
)
_MCP_JSON_HDR_RE = re.compile(r'^\{\s*"(?:session_id"\s*:\s*"(SES-[A-Za-z0-9_-]{4,32})"|status"\s*:)')
_SES_ID_RE = re.compile(r'"(SES-[A-Za-z0-9_-]{4,32})"')
_SPR_ID_RE = re.compile(r'"(SPR-[0-9a-f]{8})"')
READ_EXEMPT_SEGS = ("/.system_generated/", "/.cache/apprentice/", "/apprentice_staging/")
CODE_EXEMPT_SEGS = (
    "/scratch/", "/memory/", "/.cache/", "/.system_generated/",
    "/.gemini/", "/.claude/", "/.cursor/", "/.agents/", "/brain/", "/artifacts/",
)
CODE_REPO_EXTENSIONS = frozenset({
    ".py", ".js", ".ts", ".tsx", ".jsx", ".mjs", ".cjs", ".go", ".rs",
    ".c", ".cc", ".cpp", ".h", ".hpp", ".java", ".sh", ".ps1", ".json", ".yaml", ".yml", ".toml", ".sql",
})
_DEFAULT_MID_DEEP_TOKENS = ("neon", "carbon", "argon", "opus", "fable")
_DEFAULT_LIGHT_TOKENS = ("hydrogen", "haiku", "sonnet", "flash", "mini", "nano", "spark", "lite")
_OFFER_WORK_RE = re.compile(
    r"\b(?:audit|refactor|review|debug|implement|test|tests|suite|log|logs|trace|diff|schema|codebase|multi[- ]?file|entire|all files|files?)\b",
    re.IGNORECASE,
)


def _token_boundary_re(tokens: list[str]) -> re.Pattern[str] | None:
    clean = [re.escape(t.strip().lower()) for t in tokens if t and t.strip()]
    return re.compile(rf"(?<![a-z0-9])(?:{'|'.join(clean)})(?![a-z0-9])", re.IGNORECASE) if clean else None


def classify_host_model(raw_model: str | None, *, cfg: dict[str, Any] | None = None) -> tuple[str, str]:
    """Classify host model into ('mid_deep' | 'light' | 'orchestrator' | 'unknown', clean_model)."""
    clean = str(raw_model or "").strip()
    low = clean.lower()
    if not low or low == "auto":
        return "unknown", clean

    conf = cfg if cfg is not None else load_apprentice_config()
    extra_deny = [str(x) for x in (conf.get("model_denylist") or []) if isinstance(x, str)] + [
        t for t in os.environ.get("APPRENTICE_MODEL_DENYLIST", "").split(",") if t.strip()
    ]
    extra_allow = [str(x) for x in (conf.get("model_allowlist") or []) if isinstance(x, str)] + [
        t for t in os.environ.get("APPRENTICE_MODEL_ALLOWLIST", "").split(",") if t.strip()
    ]
    if "orchestrator" in low:
        return "orchestrator", clean
    deny_re = _token_boundary_re([*_DEFAULT_LIGHT_TOKENS, *extra_deny])
    if deny_re and deny_re.search(low):
        return "light", clean
    allow_re = _token_boundary_re([*_DEFAULT_MID_DEEP_TOKENS, *extra_allow])
    if allow_re and allow_re.search(low):
        return "mid_deep", clean
    return "unknown", clean


def _hook_state_path(conv_id: str) -> Path:
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", conv_id or "default")[:64] or "default"
    d = resolve_cache_dir() / "hook_state"
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{safe}.json"


def _load_state(conv_id: str) -> dict[str, Any]:
    try:
        p = _hook_state_path(conv_id)
        obj = json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}
        return obj if isinstance(obj, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _save_state(conv_id: str, data: dict[str, Any]) -> None:
    atomic_write_json(_hook_state_path(conv_id), data, indent=2)


def _other_conv_session_ids(conv_id: str, now: float) -> set[str]:
    own = f"{re.sub(r'[^A-Za-z0-9_.-]+', '_', conv_id or 'default')[:64] or 'default'}.json"
    out: set[str] = set()
    try:
        paths = list((resolve_cache_dir() / "hook_state").glob("*.json"))
    except OSError:
        return out
    for p in paths:
        if p.name == own:
            continue
        try:
            obj = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(obj, dict) and (now - float(obj.get("updated_at") or 0.0)) <= 86400.0:
                out.update(s for s in (obj.get("session_ids") or []) if isinstance(s, str))
        except (OSError, json.JSONDecodeError, ValueError, TypeError):
            continue
    return out


def _extract_mcp_identities(content: Any) -> tuple[list[str], list[str]]:
    txt = "\n".join(str(b.get("text") or b.get("content") or "") for b in content if isinstance(b, dict)) if isinstance(content, list) else str(content or "")
    if not txt or "Command exited with code " in txt[:180] or "Showing lines " in txt[:180]:
        return [], []
    for ln in reversed(txt.splitlines()):
        m = _MCP_JSON_HDR_RE.match(ln.strip())
        if m:
            sid = m.group(1) or (sm.group(1) if (sm := _SES_ID_RE.search(ln)) else None)
            return ([sid] if sid else []), _SPR_ID_RE.findall(ln)
    return [], []


def _clean_arg(val: Any) -> str:
    s = str(val or "").strip()
    return s[1:-1] if len(s) >= 2 and s[0] == '"' and s[-1] == '"' else s


def _int_arg(val: Any) -> int | None:
    try:
        s = _clean_arg(val)
        return int(s) if s else None
    except ValueError:
        return None


def _is_code_repo_path(fp: str) -> bool:
    norm = fp.replace("\\", "/")
    if not norm or any(k in norm for k in CODE_EXEMPT_SEGS):
        return False
    return Path(norm).suffix.lower() in CODE_REPO_EXTENSIONS


def _is_exempt_read(fp: str) -> bool:
    norm = fp.replace("\\", "/")
    return (
        any(s in norm for s in READ_EXEMPT_SEGS) or norm.endswith(("/SKILL.md", "/AGENTS.md", "/CLAUDE.md"))
        or (norm.endswith((".md", ".mdc")) and any(k in norm for k in ("/rules/", "/.gemini/", "/.claude/", "/.cursor/")))
        or ("/memory/" in norm and norm.endswith(".md") and "/Archive/" not in norm and "/Version_Logs/" not in norm)
    )


def _file_line_count(fp: str) -> int:
    try:
        if os.path.getsize(fp) > 65536:
            return 9999
        data = Path(fp).read_bytes()
        return data.count(b"\n") + (0 if not data or data.endswith(b"\n") else 1)
    except OSError:
        return 0


def _extract_mapped_files(args: dict[str, Any]) -> list[str]:
    raw = args.get("Arguments")
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError:
            raw = {}
    pl = raw if isinstance(raw, dict) else args
    repo = _clean_arg(pl.get("repo")).replace("\\", "/").rstrip("/")
    specs = [(repo, str(f)) for f in (pl.get("files") or [])]
    for sub in pl.get("tasks") or []:
        if isinstance(sub, dict):
            sr = _clean_arg(sub.get("repo")).replace("\\", "/").rstrip("/") or repo
            specs.extend((sr, str(f)) for f in (sub.get("files") or []))
    out: list[str] = []
    for r, s in specs:
        base = s.split("#", 1)[0].strip().replace("\\", "/")
        if base:
            is_abs = base.startswith("/") or bool(re.match(r"^[A-Za-z]:/", base))
            out.append(base if (is_abs or not r) else f"{r}/{strip_dot_slash(base)}")
    return out


def _is_substantial_draft(fp: str, args: dict[str, Any]) -> bool:
    norm = fp.replace("\\", "/")
    if "/memory/" in norm:
        return False
    draft_path = (
        (bool(re.search(r"(?:^|/)(?:scratch|tools)/", norm)) and norm.endswith((".py", ".sh", ".json", ".yaml", ".yml")))
        or (bool(re.search(r"(?:^|/)(?:tests/|test_)", norm)) and norm.endswith(".py"))
        or (bool(re.search(r"(?:^|/)(?:fixtures|templates)/", norm)) and norm.endswith((".py", ".json", ".yaml", ".yml", ".md")))
    )
    if not draft_path:
        return False
    txt = args.get("Content") if "Content" in args else args.get("content")
    if isinstance(txt, str) and txt:
        return len(txt) >= 2000 or len(txt.splitlines()) >= 60
    return os.path.exists(fp) and (os.path.getsize(fp) >= 2000 or _file_line_count(fp) >= 60)


def _iter_transcript_tool_calls(obj: dict[str, Any]) -> tuple[str | None, list[tuple[str, dict[str, Any]]]]:
    """Extract (model_id, [(tool_name, tool_args)]) from Antigravity or Claude Code JSONL rows."""
    tp = str(obj.get("type") or "")
    if tp == "PLANNER_RESPONSE":
        calls = [
            (str(tc.get("name") or ""), tc.get("args") if isinstance(tc.get("args"), dict) else {})
            for tc in (obj.get("tool_calls") or []) if isinstance(tc, dict)
        ]
        m = str(obj.get("model") or "").strip() or None
        return m, calls
    if tp == "assistant" and isinstance(obj.get("message"), dict):
        msg = obj["message"]
        calls = [
            (str(blk.get("name") or ""), blk.get("input") if isinstance(blk.get("input"), dict) else {})
            for blk in (msg.get("content") or []) if isinstance(blk, dict) and blk.get("type") == "tool_use"
        ]
        m = str(msg.get("model") or "").strip() or None
        return m, calls
    return None, []


def scan_transcript_delta(transcript_path: str | Path | None, prev_offset: int) -> dict[str, Any]:
    """Incremental JSONL scan (<0.3ms) across Antigravity & Claude Code transcripts."""
    out: dict[str, Any] = {
        "compacted": False, "new_offset": prev_offset, "wide_read_paths": [], "mapped_files": [], "scratch_drafts": 0,
        "code_edits": [], "precommit_seen": False, "committed": False, "apprentice_used": False, "review_used": False,
        "session_ids": [], "owned_job_ids": [], "latest_host_model": None,
    }
    if not transcript_path:
        return out
    p = Path(transcript_path)
    try:
        size = p.stat().st_size
    except OSError:
        return out
    if size < prev_offset:
        return {**out, "compacted": True, "new_offset": size}
    if size == prev_offset:
        return out

    start_off = prev_offset if (size - prev_offset) <= MAX_TAIL_SCAN_BYTES else max(0, size - MAX_TAIL_SCAN_BYTES)
    new_offset = start_off
    try:
        with p.open("rb") as fh:
            fh.seek(start_off)
            if start_off > prev_offset:
                fh.readline()
                new_offset = fh.tell()
            while True:
                line_start = fh.tell()
                raw = fh.readline()
                if not raw:
                    break
                if not raw.endswith(b"\n"):
                    new_offset = line_start
                    break
                new_offset = fh.tell()
                is_comp = (b"CHECKPOINT" in raw) or (b"compact_boundary" in raw)
                is_pr = (b'"PLANNER_RESPONSE"' in raw) or (b'"assistant"' in raw)
                is_mcp = (b"SES-" in raw) or (b"SPR-" in raw)
                if not (is_comp or is_pr or is_mcp):
                    continue
                try:
                    obj = json.loads(raw.decode("utf-8", errors="replace"))
                except json.JSONDecodeError:
                    continue
                if not isinstance(obj, dict):
                    continue
                tp = obj.get("type")
                if tp in COMPACTION_TYPES or obj.get("subtype") == "compact_boundary":
                    out["compacted"] = True
                if is_mcp and tp not in {"USER_INPUT", "PLANNER_RESPONSE", "SYSTEM_MESSAGE", "CHECKPOINT", "compact_boundary"}:
                    src = (obj.get("message") or {}).get("content") if tp == "user" and isinstance(obj.get("message"), dict) else obj.get("content")
                    s_found, j_found = _extract_mcp_identities(src)
                    out["session_ids"].extend(s_found)
                    out["owned_job_ids"].extend(j_found)
                host_m, calls = _iter_transcript_tool_calls(obj)
                if host_m and host_m.lower() != "auto":
                    out["latest_host_model"] = host_m
                for name, args in calls:
                    tname = _clean_arg(args.get("ToolName")) if name == "call_mcp_tool" else name
                    if tname in APPRENTICE_TOOLS or "apprentice_" in tname:
                        out["apprentice_used"] = True
                        if "read" in tname:
                            out["mapped_files"].extend(_extract_mapped_files(args))
                        if "review" in tname:
                            out["review_used"] = True
                    elif name in READ_TOOLS:
                        fp = _clean_arg(args.get("Path") or args.get("file_path"))
                        if "pre-commit-gate" in fp:
                            out["precommit_seen"] = True
                        if fp and not _is_exempt_read(fp) and os.path.exists(fp):
                            fsize = os.path.getsize(fp)
                            floor = CPU_FAST_FLOOR_BYTES if Path(fp).suffix.lower() in LOG_EXTENSIONS else GPU_SINGLE_FILE_FLOOR_BYTES
                            if fsize >= floor:
                                sl = _int_arg(args.get("StartLine") or args.get("offset"))
                                el = _int_arg(args.get("EndLine"))
                                span = (el - sl + 1) if (sl is not None and el is not None) else _file_line_count(fp)
                                if span > 90:
                                    out["wide_read_paths"].append(fp)
                    elif name in EDIT_TOOLS:
                        fp = _clean_arg(args.get("Path") or args.get("file_path"))
                        if name in WRITE_TOOLS and _is_substantial_draft(fp, args):
                            out["scratch_drafts"] += 1
                        if _is_code_repo_path(fp):
                            out["code_edits"].append(fp)
                    elif name in {"run_command", "Bash"}:
                        cmd = _clean_arg(args.get("CommandLine") or args.get("command"))
                        if re.search(r"\bgit\b.*\bcommit\b", cmd):
                            out["committed"] = True
                        elif re.search(r"\bgit\b.*\badd\b", cmd):
                            out["precommit_seen"] = True
    except OSError:
        return out
    out["new_offset"] = new_offset
    return out


def _single_chunk_hint_kb(prof: ModelProfile) -> int:
    """Compute live single-chunk sync file-size hint (KB) from active ctx, slots, speed, and bpt."""
    _max_out, in_budget, _margin = compute_context_budgets(prof, deep=False)
    payload_b = max(768, in_budget - 128)
    eff_slots = max(1, get_effective_slots(prof, deep=False))
    cap_tok = compute_effective_chunk_cap(prof, input_budget=payload_b, deep=False, multi_slot=(eff_slots > 1))
    bpt = max(2.2, min(4.5, float(getattr(prof, "bytes_per_token", 2.8) or 2.8)))
    return max(4, min(128, int((cap_tok * bpt * 0.85) / 1024.0)))


def _build_routing_hint(prof: ModelProfile) -> str:
    kb = _single_chunk_hint_kb(prof)
    eff_slots = max(1, get_effective_slots(prof, deep=False))
    if prof.tier == "S":
        return (
            f"[APPRENTICE TIER S — COMPACT (1 slot)] Offload >=4KB logs/outlines (0-GPU) & >=10KB files via `apprentice_read(mode='auto')` "
            f"(1-file sync <~{kb}KB, else `async_job=True`) & >=60L drafts (`apprentice_draft`); keep core edits native."
        )
    fast = float(getattr(prof, "tg_tok_s", 0.0) or 0.0) >= 35.0
    sync_s = "prefer sync (async_job=False) when blocked; async_job=True only to overlap parallel work" if fast else "else `async_job=True`"
    return (
        f"[APPRENTICE TIER {prof.tier} — AGILE SPRINT ({eff_slots} slots)] "
        f"Offload >=4KB logs/outlines (0-GPU) & >=10KB single files or multi-file batches via `apprentice_read(mode='auto')` "
        f"(`deep=False`; `tasks=[<= {eff_slots} sync]` <~{kb}KB; {sync_s}); "
        ">=60L file-grounded tests/fixtures/templates/tools (`apprentice_draft` -> polish via `edit_file`; write cloud-synthesized reports natively), "
        "wrap-up `apprentice_review`. Keep core edits native."
    )


def _normalize_hook_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Normalize Antigravity (camelCase) & Claude Code (snake_case) hook payloads."""
    is_claude = ("hook_event_name" in payload or "tool_name" in payload or "tool_input" in payload) and ("hookEventName" not in payload)
    raw_ev = str(payload.get("hookEventName") or payload.get("hook_event_name") or "")
    ev = "PrePrompt" if raw_ev in {"PreInvocation", "UserPromptSubmit"} else raw_ev
    tc = payload.get("toolCall") if isinstance(payload.get("toolCall"), dict) else {}
    ti = payload.get("tool_input") if isinstance(payload.get("tool_input"), dict) else {}
    tool_name = str(tc.get("name") or payload.get("tool_name") or "")
    tool_cmd = str(((tc.get("args") or {}).get("CommandLine")) or ti.get("command") or "")
    return {
        "dialect": "claude" if is_claude else "agy",
        "event": ev,
        "conv_id": str(payload.get("conversationId") or payload.get("session_id") or "default"),
        "tr_path": payload.get("transcriptPath") or payload.get("transcript_path"),
        "cur_step": payload.get("initialNumSteps"),
        "model_raw": str(payload.get("modelName") or payload.get("model") or payload.get("model_name") or "").strip(),
        "prompt": str(payload.get("lastUserInput") or payload.get("prompt") or ""),
        "tool_name": tool_name,
        "tool_cmd": tool_cmd,
    }


def _format_hook_output(dialect: str, *, msg: str | None = None, deny_reason: str | None = None) -> dict[str, Any]:
    if deny_reason is not None:
        if dialect == "claude":
            return {"hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": "deny"}, "systemMessage": deny_reason}
        return {"decision": "deny", "reason": deny_reason}
    if not msg:
        return {}
    return {"systemMessage": msg} if dialect == "claude" else {"injectSteps": [{"systemMessage": {"systemMessage": msg}}]}


def _sync_session_control(prev: dict[str, Any], bound_sids: list[str]) -> tuple[bool, bool, bool, float]:
    enabled = bool(prev.get("enabled", False))
    forced = bool(prev.get("forced", False))
    declined = bool(prev.get("declined", False))
    ctrl_ts = float(prev.get("control_updated_at") or 0.0)
    for sid in bound_sids:
        sc = get_session_control(sid)
        sc_ts = float(sc.get("updated_at") or 0.0)
        if sc and sc_ts > ctrl_ts:
            ctrl_ts = sc_ts
            if "enabled" in sc:
                enabled = bool(sc["enabled"])
            if "forced" in sc:
                forced = bool(sc["forced"])
            if "declined" in sc:
                declined = bool(sc["declined"])
    return enabled, forced, declined, ctrl_ts


def _should_offer_apprentice(prompt: str, delta: dict[str, Any]) -> bool:
    if delta["wide_read_paths"] or delta["scratch_drafts"] or len(delta["code_edits"]) >= 2:
        return True
    p = (prompt or "").strip()
    return len(p) >= 120 or bool(_OFFER_WORK_RE.search(p))


def evaluate_hook_event(
    payload: dict[str, Any],
    *,
    api_url: str | None = None,
    now_override: float | None = None,
) -> dict[str, Any]:
    """Evaluate SessionStart, PreInvocation/UserPromptSubmit, or PreToolUse cleanly."""
    norm = _normalize_hook_payload(payload)
    dialect, event, conv_id = norm["dialect"], norm["event"], norm["conv_id"]
    if event == "PreToolUse":
        if norm["tool_name"] not in {"run_command", "Bash"}:
            return {} if dialect == "claude" else {"decision": "allow"}
        if RAW_LOOPBACK_INFERENCE_RE.search(norm["tool_cmd"]):
            return _format_hook_output(
                dialect,
                deny_reason=(
                    "[APPRENTICE_REQUIRED] Direct HTTP calls to local inference ports (:1234/:11434/:8080) "
                    "bypass safety firewalls. Route via `apprentice_read`, `apprentice_draft`, `apprentice_review`, or `apprentice_runtime`."
                ),
            )
        return {} if dialect == "claude" else {"decision": "allow"}

    prev = _load_state(conv_id)
    now = now_override if now_override is not None else time.time()

    if event == "SessionStart":
        started_at = float(prev.get("session_started_at") or now)
        is_comp = "session_started_at" in prev
        _save_state(conv_id, {
            **prev, "session_started_at": started_at, "pending_notice": True,
            "pending_compaction": is_comp or bool(prev.get("pending_compaction")), "updated_at": now,
        })
        return {}

    started_at = float(prev.get("session_started_at") or now)
    last_reported_ts = float(prev.get("last_reported_ts") or 0.0)
    tr_path = norm["tr_path"]
    delta = scan_transcript_delta(tr_path, int(prev.get("transcript_offset") or 0))
    bound_sids = sorted(set(prev.get("session_ids") or []) | set(delta["session_ids"]))[-8:]
    owned_jids = sorted(set(prev.get("owned_job_ids") or []) | set(delta["owned_job_ids"]))[-64:]

    raw_model = norm["model_raw"] if (norm["model_raw"] and norm["model_raw"].lower() != "auto") else (
        delta["latest_host_model"] or str(prev.get("host_model") or "") or os.environ.get("APPRENTICE_HOST_MODEL", "").strip()
    )
    host_tier, host_model = classify_host_model(raw_model)
    enabled, forced, declined, ctrl_ts = _sync_session_control(prev, bound_sids)
    offered = bool(prev.get("offered", False))
    compacted = delta["compacted"] or bool(prev.get("pending_compaction"))

    def _base_state(**extra: Any) -> dict[str, Any]:
        return {
            **prev, "session_started_at": started_at, "last_reported_ts": last_reported_ts,
            "enabled": enabled, "forced": forced, "declined": declined, "offered": offered,
            "control_updated_at": ctrl_ts, "host_model": host_model, "host_tier": host_tier,
            "pending_compaction": False, "session_ids": bound_sids, "owned_job_ids": owned_jids,
            "transcript_offset": delta["new_offset"], "updated_at": now, **extra,
        }

    # OFF by default -> zero GPU probes, zero nudges; 1-shot offer ONLY on qualifying Mid-Deep work
    if not enabled:
        msg: str | None = None
        if host_tier == "mid_deep" and not offered and not declined and _should_offer_apprentice(norm["prompt"], delta):
            offered = True
            msg = (
                f"[APPRENTICE OFF] Mid-Deep host ({host_model}) detected. Ask the user once if they want to turn on Apprentice "
                "for this session (saves quota/context on Neon/Carbon/Opus/Fable; slower than native on fast models). "
                "If yes, call `apprentice_runtime(action='on')`."
            )
        _save_state(conv_id, _base_state(offered=offered, state=None, pending_notice=True))
        return _format_hook_output(dialect, msg=msg)

    # Active ON but session downgraded mid-chat to a light/Orchestrator model without forced override -> auto-pause
    if not forced and host_tier in {"light", "orchestrator"}:
        enabled = False
        pause_msg = (
            f"[APPRENTICE PAUSED] Host switched to {host_tier} model ({host_model}). "
            "Apprentice auto-paused for speed/efficiency (call `apprentice_runtime(action='on', user_confirmed=True)` to override)."
        )
        _save_state(conv_id, _base_state(enabled=False, forced=False, pending_notice=True))
        return _format_hook_output(dialect, msg=pause_msg)

    prof = discover_backend(api_url=api_url, timeout_s=0.25)
    sid_kw = {"session_ids": set(bound_sids)} if bound_sids else {"exclude_session_ids": _other_conv_session_ids(conv_id, now)}
    sess = summarize_goal_metrics(since_ts=started_at, now=now, **sid_kw)
    delta_metrics = summarize_goal_metrics(after_ts=last_reported_ts, now=now, **sid_kw) if last_reported_ts > 0.0 else None
    all_live_jobs = read_live_active_jobs(now=now)
    live_jobs = read_live_active_jobs(now=now, session_ids=set(bound_sids) if bound_sids else None, job_ids=set(owned_jids) if tr_path else None)
    ledger_line = format_conversation_ledger(asdict(prof), sess, delta_metrics)

    mapped_files = set(prev.get("mapped_files") or []) | set(delta["mapped_files"])
    new_wide = sum(1 for fp in delta["wide_read_paths"] if not any(fp.replace("\\", "/") == m or fp.replace("\\", "/").endswith("/" + m.lstrip("/")) for m in mapped_files))
    missed_reads = 0 if delta["apprentice_used"] else int(prev.get("missed_reads") or 0) + new_wide
    missed_drafts = 0 if delta["apprentice_used"] else int(prev.get("missed_drafts") or 0) + delta["scratch_drafts"]
    ignored_nudges = 0 if delta["apprentice_used"] else int(prev.get("ignored_nudges") or 0)
    code_files = (set() if (delta["review_used"] or delta["committed"]) else set(prev.get("unreviewed_code_files") or [])) | set(delta["code_edits"])

    live_ids = {j.get("job_id") for j in live_jobs if j.get("job_id")}
    announced_done = {jid for jid in (prev.get("announced_done_jobs") or []) if jid in live_ids}
    newly_done = [j for j in live_jobs if j.get("status") in {"done", "error"} and j.get("job_id") not in announced_done]

    first_or_pending = (not prev.get("state")) or bool(prev.get("pending_notice"))
    cap_changed = bool(prev.get("state")) and (
        (prev.get("state"), prev.get("model_id"), prev.get("tier"), prev.get("ctx")) != (prof.state, prof.model_id, prof.tier, prof.context_length)
        or (prev.get("slots") is not None and int(prev.get("slots")) != int(prof.max_slots))
    )

    cur_step, last_step = norm["cur_step"], prev.get("last_notified_step")
    last_notified_at = float(prev.get("last_notified_at") or 0.0)
    inv_since = int(prev.get("invocations_since_notice") or 0) + 1
    inv_nudge = 999 if prev.get("invocations_since_nudge") is None else int(prev["invocations_since_nudge"]) + 1
    step_due = cur_step is not None and last_step is not None and (int(cur_step) - int(last_step)) >= STEP_CADENCE
    has_new_activity = bool((delta_metrics or {}).get("calls", 0) > 0) or delta["apprentice_used"]
    time_due = (last_notified_at > 0.0) and ((now - last_notified_at) >= IDLE_RENOTIFY_S) and has_new_activity
    drift_due = (step_due or ((cur_step is None) and inv_since >= 25) or time_due) if prof.state == "ONLINE_READY" else False

    gpu_busy = any(j.get("status") in {"queued", "running"} for j in all_live_jobs) or bool(sess.get("recent_failure"))
    cooldown_inv = 20 * (2 ** min(ignored_nudges, 2))
    second_eyes_due = prof.tier in {"M", "L"} and (len(code_files) >= 5 or (delta["precommit_seen"] and len(code_files) >= 1))
    nudge_due = prof.state == "ONLINE_READY" and not gpu_busy and ((inv_nudge >= cooldown_inv and (missed_reads >= 3 or missed_drafts >= 2 or second_eyes_due)) or (delta["precommit_seen"] and second_eyes_due))

    out_msg: str | None = None
    if first_or_pending or cap_changed or compacted or newly_done or drift_due or nudge_due:
        job_sfx = (" | Uncollected sprint jobs: " + ", ".join(f"{j['job_id']} ({j['kind']}:{j['status']})" for j in live_jobs[:4])) if live_jobs else ""
        emitted_notice = emitted_conv_ledger = False
        if prof.state != "ONLINE_READY":
            out_msg = f"APPRENTICE={prof.state} ({prof.backend} at {prof.api_url}). Start/load your local model or ask user confirmation before `apprentice_runtime(user_confirmed=True)`."
            emitted_notice = True
        elif compacted:
            out_msg = f"APPRENTICE={ledger_line}{job_sfx}\n[COMPACTION RE-SYNC] {_build_routing_hint(prof)}"
            emitted_notice = emitted_conv_ledger = True
        elif first_or_pending or cap_changed:
            out_msg = f"APPRENTICE={ledger_line}{job_sfx}\n{_build_routing_hint(prof)}"
            emitted_notice = emitted_conv_ledger = True
        elif newly_done:
            done_txt = ", ".join(f"{j['job_id']} ({j['kind']}:{j['status']})" for j in newly_done[:4])
            prefix = f"APPRENTICE={ledger_line}\n" if drift_due else ""
            emitted_notice = emitted_conv_ledger = drift_due
            out_msg = f"{prefix}[APPRENTICE READY] Uncollected sprint job(s) finished: {done_txt}. Call `apprentice_runtime(action='collect')` to retrieve."
            if second_eyes_due and delta["precommit_seen"] and not gpu_busy:
                out_msg += f" [APPRENTICE SECOND-EYES] {len(code_files)} modified code file(s) unreviewed — launch `apprentice_review(repo=...)` before committing."
                code_files.clear()
        elif nudge_due and not drift_due:
            if second_eyes_due:
                out_msg = f"[APPRENTICE SECOND-EYES] {len(code_files)} modified code file(s) with 0 reviews (Tier {prof.tier} idle). Launch `apprentice_review(repo=...)` before committing."
                code_files.clear()
            else:
                r_hint = "offload via `apprentice_read(mode='auto')`" if prof.tier == "S" else f"batch <= {prof.max_slots} files via `apprentice_read(mode='auto')` (`async_job=True` for more)"
                hints = ([r_hint] if missed_reads >= 3 else []) + (["offload >=60L tests/fixtures/scripts via `apprentice_draft(async_job=True)`"] if missed_drafts >= 2 else [])
                parts = ([f"{missed_reads} wide (>=10KB / >=4KB log, >90L) native reads"] if missed_reads >= 3 else []) + ([f"{missed_drafts} native >=60L standalone drafts"] if missed_drafts >= 2 else [])
                out_msg = f"[APPRENTICE NUDGE] {' & '.join(parts)} while ONLINE_READY (Tier {prof.tier}): {' and '.join(hints)}."
                missed_reads = missed_drafts = 0
            ignored_nudges += 1
            inv_nudge = 0
        else:
            out_msg = f"APPRENTICE={ledger_line}{job_sfx}\nKeep >=4KB logs/outlines & >=10KB GPU reads / >=60L drafts offloaded."
            emitted_notice = emitted_conv_ledger = True
        if prof.state == "ONLINE_READY" and newly_done:
            announced_done.update(j["job_id"] for j in newly_done if j.get("job_id"))
        if emitted_notice:
            last_notified_at, inv_since = now, 0
            if cur_step is not None:
                last_step = int(cur_step)
        if emitted_conv_ledger:
            last_reported_ts = now

    _save_state(conv_id, _base_state(
        state=prof.state, model_id=prof.model_id, tier=prof.tier, ctx=prof.context_length, slots=prof.max_slots,
        pending_notice=False, last_notified_at=last_notified_at, last_notified_step=last_step,
        invocations_since_notice=inv_since, invocations_since_nudge=inv_nudge,
        missed_reads=missed_reads, missed_drafts=missed_drafts, ignored_nudges=ignored_nudges,
        unreviewed_code_files=sorted(code_files)[-32:], mapped_files=sorted(mapped_files)[-32:],
        announced_done_jobs=sorted(announced_done)[-32:],
    ))
    return _format_hook_output(dialect, msg=out_msg)


def run_hook_cli() -> int:
    """Read hook JSON from stdin and emit minimal compliant JSON to stdout."""
    try:
        raw = sys.stdin.read().strip()
        payload = json.loads(raw) if raw else {}
    except json.JSONDecodeError:
        payload = {}
    sys.stdout.write(json.dumps(evaluate_hook_event(payload if isinstance(payload, dict) else {})) + "\n")
    sys.stdout.flush()
    return 0
