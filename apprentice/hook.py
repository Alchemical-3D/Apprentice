"""Lightweight, backend-agnostic lifecycle hook for Apprentice v3.0.

Handles:
  - `SessionStart`: Sticky `session_started_at` + Turn-1 / compaction re-sync trigger.
  - `PreInvocation`: Fast (<150ms) auto-discovery across LM Studio / Ollama / llama.cpp;
    session-only Ledger surface; model/tier swap re-sync; spoof-proof incremental JSONL
    compaction & zero-spawn offload/Second-Eyes nudge detection with GPU-busy suppression
    and exponential backoff.
  - `PreToolUse` (`run_command`): Blocks ONLY raw loopback inference HTTP calls.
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
from .safety import strip_dot_slash
from .sprint import format_ledger_status_line, read_live_active_jobs, summarize_goal_metrics

IDLE_RENOTIFY_S = 900.0
STEP_CADENCE = 80
MAX_TAIL_SCAN_BYTES = 512 * 1024
COMPACTION_TYPES = frozenset({"CHECKPOINT", "compact_boundary"})
READ_TOOLS = frozenset({"read_file", "Read", "view_file"})
WRITE_TOOLS = frozenset({"write_file", "Write"})
EDIT_TOOLS = frozenset({"edit_file", "Edit", "write_file", "Write"})
APPRENTICE_TOOLS = frozenset({"apprentice_read", "apprentice_draft", "apprentice_review"})
RAW_LOOPBACK_INFERENCE_RE = re.compile(
    r"\b(?:curl|wget|http|xh)\s+[^\n]*(?:127\.0\.0\.1|localhost|\[::1\]):(?:(?:1234|11434)\b|8080/(?:v1/|api/|completion\b|props\b|slots\b|tokenize\b|embedding\b|infill\b))",
    re.IGNORECASE,
)


def _hook_state_path(conv_id: str) -> Path:
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", conv_id or "default")[:64] or "default"
    d = resolve_cache_dir() / "hook_state"
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{safe}.json"


def _load_state(conv_id: str) -> dict[str, Any]:
    p = _hook_state_path(conv_id)
    try:
        obj = json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}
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


def _clean_arg(val: Any) -> str:
    s = str(val or "").strip()
    return s[1:-1] if len(s) >= 2 and s[0] == '"' and s[-1] == '"' else s


def _int_arg(val: Any) -> int | None:
    try:
        s = _clean_arg(val)
        return int(s) if s else None
    except ValueError:
        return None


READ_EXEMPT_SEGS = ("/.system_generated/", "/.cache/apprentice/", "/apprentice_staging/")


def _is_code_repo_path(fp: str) -> bool:
    norm = fp.replace("\\", "/")
    return bool(norm) and not any(k in norm for k in ("/scratch/", "/memory/", "/.cache/", "/.system_generated/"))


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
            out.append(base if (base.startswith("/") or not r) else f"{r}/{strip_dot_slash(base)}")
    return out


def _is_substantial_draft(fp: str, args: dict[str, Any]) -> bool:
    norm = fp.replace("\\", "/")
    if not (("/scratch/" in norm and norm.endswith((".py", ".sh", ".json"))) or (("/tests/" in norm or "/test_" in norm) and norm.endswith(".py"))):
        return False
    txt = args.get("Content") if "Content" in args else args.get("content")
    if isinstance(txt, str) and txt:
        return len(txt) >= 2500 or (txt.count("\n") + 1) >= 80
    return os.path.exists(fp) and (os.path.getsize(fp) >= 2500 or _file_line_count(fp) >= 80)


def scan_transcript_delta(transcript_path: str | Path | None, prev_offset: int) -> dict[str, Any]:
    """Incremental JSONL scan (<0.3ms) for compaction, wide native reads, scratch drafts, & repo edits."""
    out: dict[str, Any] = {
        "compacted": False, "new_offset": prev_offset, "wide_read_paths": [], "mapped_files": [], "scratch_drafts": 0,
        "code_edits": [], "precommit_seen": False, "committed": False, "apprentice_used": False, "review_used": False,
        "prompt_tok_before_comp": 0, "prompt_steps_before_comp": 0,
        "prompt_tok_after_comp": 0, "prompt_steps_after_comp": 0,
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
                is_pr = b'"PLANNER_RESPONSE"' in raw
                if not (is_comp or is_pr):
                    continue
                try:
                    obj = json.loads(raw.decode("utf-8", errors="replace"))
                except json.JSONDecodeError:
                    continue
                if not isinstance(obj, dict):
                    continue
                tp = obj.get("type")
                if tp in COMPACTION_TYPES:
                    out["compacted"] = True
                if tp != "PLANNER_RESPONSE":
                    continue
                usage = obj.get("usage") if isinstance(obj.get("usage"), dict) else {}
                inp = obj.get("input_tokens") if "input_tokens" in obj else usage.get("input_tokens")
                cac = obj.get("cache_read_tokens") if "cache_read_tokens" in obj else usage.get("cache_read_input_tokens")
                if isinstance(inp, (int, float)) or isinstance(cac, (int, float)):
                    step_tok = max(0, int(inp or 0)) + max(0, int(cac or 0))
                    if step_tok > 0:
                        if out["compacted"]:
                            out["prompt_tok_after_comp"] += step_tok
                            out["prompt_steps_after_comp"] += 1
                        else:
                            out["prompt_tok_before_comp"] += step_tok
                            out["prompt_steps_before_comp"] += 1
                for tc in obj.get("tool_calls") or []:
                    name = str(tc.get("name") or "")
                    args = tc.get("args") or {}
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
                        if fp and not _is_exempt_read(fp) and os.path.exists(fp) and os.path.getsize(fp) >= 4096:
                            sl, el = _int_arg(args.get("StartLine") or args.get("offset")), _int_arg(args.get("EndLine"))
                            span = (el - sl + 1) if (sl is not None and el is not None) else _file_line_count(fp)
                            if span > 90:
                                out["wide_read_paths"].append(fp)
                    elif name in EDIT_TOOLS:
                        fp = _clean_arg(args.get("Path") or args.get("file_path"))
                        if name in WRITE_TOOLS and _is_substantial_draft(fp, args):
                            out["scratch_drafts"] += 1
                        if _is_code_repo_path(fp):
                            out["code_edits"].append(fp)
                    elif name == "run_command":
                        cmd = _clean_arg(args.get("CommandLine"))
                        if "git " in cmd and " commit " in cmd:
                            out["committed"] = True
                        elif "git " in cmd and " add " in cmd:
                            out["precommit_seen"] = True
    except OSError:
        return out
    out["new_offset"] = new_offset
    return out


def _build_routing_hint(tier: str, max_slots: int) -> str:
    if tier == "S":
        return (
            "[APPRENTICE TIER S — COMPACT] Map locally (>=4KB files/logs/diffs) via fast STANDARD "
            "`apprentice_read` (1 file) / `apprentice_draft` (1 slot); keep deep reasoning & core edits native."
        )
    return (
        f"[APPRENTICE TIER {tier} — AGILE SPRINT ({max_slots} slots)] "
        f"Map locally (>=4KB), zoom natively: `tasks=[<= {max_slots} sync]` only when blocked + single-chunk (<25KB), "
        "else `async_job=True`; paired >=80L drafts (`apprentice_draft`), wrap-up Second-Eyes (`apprentice_review`, "
        "fast STANDARD default). Keep core edits & architecture native."
    )


def evaluate_hook_event(
    payload: dict[str, Any],
    *,
    api_url: str | None = None,
    now_override: float | None = None,
) -> dict[str, Any]:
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
                    "bypass safety firewalls. Route via `apprentice_read`, `apprentice_draft`, `apprentice_review`, "
                    "or `apprentice_runtime`."
                ),
            }
        return {"decision": "allow"}

    conv_id = str(payload.get("conversationId") or "default")
    prev = _load_state(conv_id)
    now = now_override if now_override is not None else time.time()

    if event == "SessionStart":
        # Preserve sticky session_started_at across compaction SessionStart re-fires!
        started_at = float(prev.get("session_started_at") or now)
        is_comp = "session_started_at" in prev
        _save_state(conv_id, {**prev, "session_started_at": started_at, "pending_notice": True, "pending_compaction": is_comp or bool(prev.get("pending_compaction")), "updated_at": now})
        return {}

    started_at = float(prev.get("session_started_at") or now)
    window_started_at = float(prev.get("window_started_at") or started_at)
    tr_path = payload.get("transcriptPath") or payload.get("transcript_path")
    delta = scan_transcript_delta(tr_path, int(prev.get("transcript_offset") or 0))
    prof = discover_backend(api_url=api_url, timeout_s=0.25)
    sess = summarize_goal_metrics(since_ts=started_at, now=now)
    live_jobs = read_live_active_jobs(now=now)
    compacted = delta["compacted"] or bool(prev.get("pending_compaction"))

    win_saved = (
        sess["cloud_tokens_saved_est"]
        if abs(window_started_at - started_at) < 1e-6
        else summarize_goal_metrics(since_ts=window_started_at, now=now)["cloud_tokens_saved_est"]
    )
    cum_prompt_tok = int(prev.get("cum_prompt_tok") or 0) + int(delta["prompt_tok_before_comp"])
    cum_avoided_prompt_tok = int(prev.get("cum_avoided_prompt_tok") or 0) + (
        win_saved * int(delta["prompt_steps_before_comp"])
    )
    if compacted:
        window_started_at = now
        cum_prompt_tok += int(delta["prompt_tok_after_comp"])
    conv_ctx_saved_pct = (
        round(100.0 * cum_avoided_prompt_tok / (cum_prompt_tok + cum_avoided_prompt_tok), 1)
        if (cum_prompt_tok > 0 and cum_avoided_prompt_tok > 0)
        else None
    )
    ledger_line = format_ledger_status_line(
        asdict(prof), sess, session_only=True, conv_ctx_saved_pct=conv_ctx_saved_pct
    )

    mapped_files = set(prev.get("mapped_files") or []) | set(delta["mapped_files"])
    new_wide = sum(1 for fp in delta["wide_read_paths"] if not any(fp.replace("\\", "/") == m or fp.replace("\\", "/").endswith("/" + m.lstrip("/")) for m in mapped_files))
    missed_reads = 0 if delta["apprentice_used"] else int(prev.get("missed_reads") or 0) + new_wide
    missed_drafts = 0 if delta["apprentice_used"] else int(prev.get("missed_drafts") or 0) + delta["scratch_drafts"]
    ignored_nudges = 0 if delta["apprentice_used"] else int(prev.get("ignored_nudges") or 0)
    code_files = (set() if (delta["review_used"] or delta["committed"]) else set(prev.get("unreviewed_code_files") or [])) | set(delta["code_edits"])

    live_ids = {j.get("job_id") for j in live_jobs if j.get("job_id")}
    announced_done = {jid for jid in (prev.get("announced_done_jobs") or []) if jid in live_ids}
    newly_done = [j for j in live_jobs if j.get("status") in {"done", "error"} and j.get("job_id") not in announced_done]

    first_or_pending = (not prev) or bool(prev.get("pending_notice"))
    cap_changed = bool(prev) and (prev.get("state"), prev.get("model_id"), prev.get("tier"), prev.get("ctx")) != (prof.state, prof.model_id, prof.tier, prof.context_length)

    cur_step, last_step = payload.get("initialNumSteps"), prev.get("last_notified_step")
    last_notified_at = float(prev.get("last_notified_at") or 0.0)
    inv_since = int(prev.get("invocations_since_notice") or 0) + 1
    inv_nudge = 999 if prev.get("invocations_since_nudge") is None else int(prev["invocations_since_nudge"]) + 1
    step_due = cur_step is not None and last_step is not None and (int(cur_step) - int(last_step)) >= STEP_CADENCE
    time_due = (last_notified_at > 0.0) and ((now - last_notified_at) >= IDLE_RENOTIFY_S)
    drift_due = (step_due or ((cur_step is None) and inv_since >= 25) or time_due) if prof.state == "ONLINE_READY" else time_due

    gpu_busy = any(j.get("status") in {"queued", "running"} for j in live_jobs) or bool(sess.get("recent_failure"))
    cooldown_inv = 20 * (2 ** min(ignored_nudges, 2))
    second_eyes_due = prof.tier in {"M", "L"} and (len(code_files) >= 5 or (delta["precommit_seen"] and len(code_files) >= 1))
    nudge_due = prof.state == "ONLINE_READY" and not gpu_busy and ((inv_nudge >= cooldown_inv and (missed_reads >= 3 or missed_drafts >= 2 or second_eyes_due)) or (delta["precommit_seen"] and second_eyes_due))

    steps: list[dict[str, Any]] = []
    if first_or_pending or cap_changed or compacted or newly_done or drift_due or nudge_due:
        job_sfx = (
            " | Uncollected sprint jobs: "
            + ", ".join(f"{j['job_id']} ({j['kind']}:{j['status']})" for j in live_jobs[:4])
            if live_jobs
            else ""
        )
        emitted_ledger = False
        if prof.state != "ONLINE_READY":
            msg = (
                f"APPRENTICE={prof.state} ({prof.backend} at {prof.api_url}). "
                "Surface inside `### ▪ Project State Ledger` (`**Apprentice**` field) — "
                "start/load your local model or ask user confirmation before `apprentice_runtime(user_confirmed=True)`."
            )
            emitted_ledger = True
        elif compacted:
            bt = sess.get("by_tool") or {}
            msg = (
                f"APPRENTICE={ledger_line} [read:{bt.get('read', 0)} draft:{bt.get('draft', 0)} review:{bt.get('review', 0)}]{job_sfx}. "
                f"[COMPACTION RE-SYNC] {_build_routing_hint(prof.tier, prof.max_slots)} "
                "Always report these exact Session counts in `### ▪ Project State Ledger` (`**Apprentice**`)."
            )
            emitted_ledger = True
        elif first_or_pending or cap_changed:
            msg = (
                f"APPRENTICE={ledger_line}{job_sfx}. {_build_routing_hint(prof.tier, prof.max_slots)} "
                "Always include `**Apprentice**` inside `### ▪ Project State Ledger` from this Session line."
            )
            emitted_ledger = True
        elif newly_done:
            done_txt = ", ".join(f"{j['job_id']} ({j['kind']}:{j['status']})" for j in newly_done[:4])
            prefix = f"APPRENTICE={ledger_line}. " if drift_due else ""
            emitted_ledger = drift_due
            msg = f"{prefix}[APPRENTICE READY] Uncollected sprint job(s) finished: {done_txt}. Call `apprentice_runtime(action='collect')` to retrieve."
            if second_eyes_due and delta["precommit_seen"] and not gpu_busy:
                msg += (
                    f" [APPRENTICE SECOND-EYES] {len(code_files)} modified code file(s) unreviewed — "
                    "launch `apprentice_review(repo=..., async_job=True)` before committing."
                )
                code_files.clear()
        elif nudge_due and not drift_due:
            if second_eyes_due:
                msg = (
                    f"[APPRENTICE SECOND-EYES] {len(code_files)} modified code file(s) with 0 reviews "
                    f"(Tier {prof.tier} idle). Launch `apprentice_review(repo=..., async_job=True)` before committing."
                )
                code_files.clear()
            else:
                r_hint = (
                    "offload 1 file via `apprentice_read`"
                    if prof.tier == "S"
                    else f"batch <= {prof.max_slots} files via `apprentice_read` (`async_job=True` for more)"
                )
                hints = ([r_hint] if missed_reads >= 3 else []) + (
                    ["offload >=80L standalone scripts/tests via `apprentice_draft(async_job=True)`"]
                    if missed_drafts >= 2
                    else []
                )
                parts = ([f"{missed_reads} wide (>=4KB, >90L) native reads"] if missed_reads >= 3 else []) + (
                    [f"{missed_drafts} native >=80L standalone drafts"] if missed_drafts >= 2 else []
                )
                msg = f"[APPRENTICE NUDGE] {' & '.join(parts)} while ONLINE_READY (Tier {prof.tier}): {' and '.join(hints)}."
                missed_reads = missed_drafts = 0
            ignored_nudges += 1
            inv_nudge = 0
        else:
            msg = f"APPRENTICE={ledger_line}{job_sfx}. Keep >=4KB reads/drafts offloaded & surface Session counts in Ledger."
            emitted_ledger = True
        if prof.state == "ONLINE_READY" and newly_done:
            announced_done.update(j["job_id"] for j in newly_done if j.get("job_id"))
        steps.append({"systemMessage": {"systemMessage": msg}})
        if emitted_ledger:
            last_notified_at, inv_since = now, 0
            if cur_step is not None:
                last_step = int(cur_step)

    _save_state(conv_id, {
        "session_started_at": started_at, "window_started_at": window_started_at,
        "cum_prompt_tok": cum_prompt_tok, "cum_avoided_prompt_tok": cum_avoided_prompt_tok,
        "state": prof.state, "model_id": prof.model_id,
        "tier": prof.tier, "ctx": prof.context_length, "pending_notice": False, "pending_compaction": False,
        "last_notified_at": last_notified_at, "last_notified_step": last_step,
        "invocations_since_notice": inv_since, "invocations_since_nudge": inv_nudge,
        "missed_reads": missed_reads, "missed_drafts": missed_drafts, "ignored_nudges": ignored_nudges,
        "unreviewed_code_files": sorted(code_files)[-32:], "mapped_files": sorted(mapped_files)[-32:],
        "announced_done_jobs": sorted(announced_done)[-32:], "transcript_offset": delta["new_offset"], "updated_at": now,
    })
    return {"injectSteps": steps} if steps else {}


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
