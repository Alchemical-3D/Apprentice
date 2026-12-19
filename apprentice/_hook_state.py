"""Layer-0 zero-heavy-import hook protocol, shared thresholds & fast-path primitives.

Imports ONLY `json`, `re`, and `sys` at module load so both `hook_fastpath.py`
and `hook.py` share one canonical implementation with ZERO import cycles and
ZERO heavy transitive imports.
"""
from __future__ import annotations

import json
import re
import sys

MAX_HOOK_STDIN_BYTES = 4 * 1024 * 1024

RAW_LOOPBACK_INFERENCE_RE = re.compile(
    r"\b(?:curl|wget|http|xh|invoke-webrequest|invoke-restmethod|iwr|irm)\s+[^\n]*"
    r"(?:127\.0\.0\.1|localhost|\[::1\]):(?:(?:1234|11434)\b"
    r"|8080/(?:v1/|api/|completion\b|props\b|slots\b|tokenize\b|embedding\b|infill\b))",
    re.IGNORECASE,
)
_PREWARM_URL_RE = re.compile(r"https?://\S+", re.IGNORECASE)
_PREWARM_FILE_REF_RE = re.compile(
    r"(?<![A-Za-z0-9_@.-])"
    r"((?:[A-Za-z0-9_.-]+[/\\])*[A-Za-z0-9_.-]+\.(?:py|ts|tsx|js|jsx|mjs|cjs|rs|go|c|cc|cpp|h|hpp|java|json|toml|ini|cfg|conf|yaml|yml|sh|md))"
    r"(?![A-Za-z0-9_.-])",
    re.IGNORECASE,
)
_PREWARM_DIFF_INTENT_RE = re.compile(
    r"\b(?:git\s+diff|uncommitted|working\s+tree|dirty\s+(?:diff|files|tree)|review\b[^\n]{0,40}\bdiff|changed\s+files)\b",
    re.IGNORECASE,
)


def has_turn0_prewarm_signal(prompt: str) -> bool:
    """Sub-0.2 ms zero-heavy-import check so Turn-0 hooks skip turn0_prewarm when no file/diff ref exists."""
    if not prompt or len(prompt) < 4:
        return False
    cleaned = _PREWARM_URL_RE.sub(" ", prompt)
    return bool(_PREWARM_FILE_REF_RE.search(cleaned) or _PREWARM_DIFF_INTENT_RE.search(cleaned))

LOOPBACK_DENY_REASON = (
    "[APPRENTICE_REQUIRED] Direct HTTP calls to local inference ports "
    "(:1234/:11434/:8080) bypass safety firewalls. Route via Apprentice MCP tools."
)

CORE_HOOK_EVENTS = frozenset({"PreToolUse", "SessionStart", "PreInvocation", "UserPromptSubmit"})
IDLE_RENOTIFY_S = 900.0
STEP_CADENCE = 80
COMPACT_COMMIT_CTX_FLOOR = 180_000
COMPACT_CEILING_CTX_FLOOR = 300_000
COMPACT_COMMIT_MIN_DELTA = 20_000
COMPACT_CEILING_MIN_DELTA = 120_000

# Pending extension state flags in hook_state that MUST force a full hook.py pass.
POST_TOOL_STATE_KEYS = ("pending_post_tool",)

# Lazy fast-path extension registry (handler signature: (payload) -> dict | None)
_FAST_EVENT_HANDLERS: dict[str, object] = {}


def register_fast_event_handler(event_name: str, handler: object | None) -> None:
    """Register (or clear when handler is None) a zero-heavy-import handler for a hook event."""
    key = str(event_name or "").strip()
    if not key:
        return
    if handler is None:
        _FAST_EVENT_HANDLERS.pop(key, None)
    else:
        _FAST_EVENT_HANDLERS[key] = handler


def safe_step_int(val: object) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, float) and (val != val or val in (float("inf"), float("-inf"))):
        return None
    try:
        return int(val)  # type: ignore[arg-type]
    except (ValueError, TypeError, OverflowError):
        return None


def safe_invocation_num(payload: dict[str, object]) -> int | None:
    raw = payload.get("invocationNum") if "invocationNum" in payload else payload.get("invocation_num")
    val = safe_step_int(raw)
    return val if (val is not None and val >= 0) else None


def normalize_hook_payload(payload: dict[str, object]) -> dict[str, object]:
    """Normalize Antigravity and Claude Code hook payloads into one canonical dict."""
    is_claude = (
        "hook_event_name" in payload or "tool_name" in payload or "tool_input" in payload
    ) and ("hookEventName" not in payload)
    raw_ev = str(payload.get("hookEventName") or payload.get("hook_event_name") or "")
    tc = payload.get("toolCall") if isinstance(payload.get("toolCall"), dict) else {}
    tc_args = tc.get("args") if isinstance(tc.get("args"), dict) else {}
    ti = payload.get("tool_input") if isinstance(payload.get("tool_input"), dict) else {}
    raw_tr = payload.get("transcriptPath") or payload.get("transcript_path")
    return {
        "dialect": "claude" if is_claude else "agy",
        "event": "PrePrompt" if raw_ev in {"PreInvocation", "UserPromptSubmit"} else raw_ev,
        "conv_id": str(payload.get("conversationId") or payload.get("session_id") or "default"),
        "tr_path": raw_tr if isinstance(raw_tr, str) else None,
        "cur_step": safe_step_int(payload.get("initialNumSteps")),
        "inv_num": safe_invocation_num(payload),
        "model_raw": str(payload.get("modelName") or payload.get("model") or payload.get("model_name") or "").strip(),
        "prompt": str(payload.get("lastUserInput") or payload.get("prompt") or ""),
        "tool_name": str(tc.get("name") or payload.get("tool_name") or ""),
        "tool_cmd": str(tc_args.get("CommandLine") or ti.get("command") or ""),
    }


def allow_tool(dialect: str) -> dict[str, object]:
    return {} if dialect == "claude" else {"decision": "allow"}


def format_hook_output(
    dialect: str,
    *,
    msg: str | None = None,
    user_markdown: str | None = None,
    deny_reason: str | None = None,
) -> dict[str, object]:
    if deny_reason is not None:
        if dialect == "claude":
            return {
                "hookSpecificOutput": {
                    "hookEventName": "PreToolUse",
                    "permissionDecision": "deny",
                },
                "systemMessage": deny_reason,
            }
        return {"decision": "deny", "reason": deny_reason}
    if not msg and not user_markdown:
        return {}
    if dialect == "claude":
        combined = "\n".join(p for p in (user_markdown, msg) if p)
        return {"systemMessage": combined} if combined else {}
    step: dict[str, object] = {"systemMessage": msg or ""}
    if user_markdown:
        step["metadata"] = {"user_markdown": user_markdown}
    return {"injectSteps": [{"systemMessage": step}]}


def safe_conv_id(conv_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", conv_id or "default")[:64] or "default"


def build_session_start_state(prev: dict[str, object], *, now: float) -> dict[str, object]:
    """Build canonical SessionStart hook state update shared by fastpath and full hook."""
    raw_started = prev.get("session_started_at")
    try:
        prev_started = float(raw_started) if (raw_started is not None and not isinstance(raw_started, bool)) else 0.0
    except (TypeError, ValueError):
        prev_started = 0.0
    if prev_started != prev_started or prev_started in (float("inf"), float("-inf")):
        prev_started = 0.0
    return {
        **prev,
        "session_started_at": prev_started if prev_started > 0.0 else now,
        "pending_notice": True,
        "pending_compaction": ("session_started_at" in prev) or bool(prev.get("pending_compaction")),
        "updated_at": now,
    }


def try_fast_pretooluse(payload: dict[str, object]) -> dict[str, object] | None:
    """Evaluate PreToolUse with only `json`, `re`, and `sys` imported."""
    raw_ev = str(payload.get("hookEventName") or payload.get("hook_event_name") or "")
    if raw_ev != "PreToolUse":
        return None
    norm = normalize_hook_payload(payload)
    dialect = str(norm["dialect"])
    if norm["tool_name"] not in {"run_command", "Bash"}:
        return allow_tool(dialect)
    if RAW_LOOPBACK_INFERENCE_RE.search(str(norm["tool_cmd"])):
        return format_hook_output(dialect, deny_reason=LOOPBACK_DENY_REASON)
    return allow_tool(dialect)


def try_fast_posttooluse(payload: dict[str, object]) -> dict[str, object] | None:
    """Route PostToolUse directly onto zero-heavy-import shell/read sieves & shadow critic."""
    raw_ev = str(payload.get("hookEventName") or payload.get("hook_event_name") or "").strip()
    if raw_ev != "PostToolUse":
        return None
    norm = normalize_hook_payload(payload)
    tool_name = str(norm["tool_name"])
    dialect = str(norm["dialect"])
    if tool_name in {"run_command", "Bash"}:
        from .post_tool_sieve import evaluate_post_tool_use

        return evaluate_post_tool_use(payload, dialect=dialect)
    if tool_name in {"edit_file", "write_file", "Edit", "Write"}:
        import os

        if os.environ.get("APPRENTICE_SHADOW_CRITIC", "on").strip().lower() not in {"0", "false", "off", "no"}:
            from .shadow_critic import enqueue_shadow_critic

            return enqueue_shadow_critic(payload)
    if tool_name in {"read_file", "view_file"} and dialect == "agy":
        import os

        if os.environ.get("APPRENTICE_POST_TOOL_READ_SIEVE", "on").strip().lower() not in {"0", "false", "off", "no"}:
            tc = payload.get("toolCall") if isinstance(payload.get("toolCall"), dict) else {}
            tc_args = tc.get("args") if isinstance(tc.get("args"), dict) else {}
            if (
                tc_args.get("StartLine") is not None
                or tc_args.get("EndLine") is not None
                or tc_args.get("start_line") is not None
                or tc_args.get("end_line") is not None
                or (safe_step_int(tc_args.get("ByteOffset")) or 0) > 0
                or (safe_step_int(tc_args.get("byte_offset")) or 0) > 0
            ):
                return {}
            raw_p = str(tc_args.get("Path") or tc_args.get("path") or tc_args.get("AbsolutePath") or "").strip()
            if len(raw_p) >= 2 and raw_p[0] in {'"', "'"} and raw_p[-1] == raw_p[0]:
                raw_p = raw_p[1:-1].strip()
            if not raw_p.lower().endswith((".log", ".jsonl", ".out", ".txt")):
                return {}
            from .post_tool_sieve import evaluate_post_tool_read_sieve

            return evaluate_post_tool_read_sieve(payload, dialect=dialect)
    return {}


def try_fast_extension_or_unknown(payload: dict[str, object]) -> dict[str, object] | None:
    """Route PostToolUse, Stop, registered extensions, and unknown events without eager imports."""
    raw_ev = str(payload.get("hookEventName") or payload.get("hook_event_name") or "").strip()
    if not raw_ev:
        return None
    handler = _FAST_EVENT_HANDLERS.get(raw_ev)
    if callable(handler):
        res = handler(payload)
        if isinstance(res, dict):
            return res
        return None
    if raw_ev == "PostToolUse":
        return try_fast_posttooluse(payload)
    if raw_ev == "Stop":
        import os

        if (
            os.environ.get("APPRENTICE_SHADOW_CRITIC", "on").strip().lower() not in {"0", "false", "off", "no"}
            and os.environ.get("APPRENTICE_SHADOW_CRITIC_STOP", "").strip().lower() in {"1", "true", "on", "yes"}
        ):
            from .shadow_critic import evaluate_shadow_critic_stop

            return evaluate_shadow_critic_stop(payload)
        return {}
    if raw_ev in CORE_HOOK_EVENTS:
        return None
    return {}


def read_hook_stdin() -> dict[str, object]:
    """Fail-closed bounded stdin JSON reader (handles BOM, >4MiB cap, bad UTF-8, RecursionError)."""
    payload: object = {}
    try:
        buf = getattr(sys.stdin, "buffer", None)
        if buf is not None:
            raw_chunk = buf.read(MAX_HOOK_STDIN_BYTES + 1)
            if isinstance(raw_chunk, (bytes, bytearray)):
                if len(raw_chunk) <= MAX_HOOK_STDIN_BYTES:
                    raw = raw_chunk.decode("utf-8", errors="replace").lstrip("\ufeff").strip()
                    payload = json.loads(raw) if raw else {}
            else:
                raw_str = str(raw_chunk)
                if len(raw_str) <= MAX_HOOK_STDIN_BYTES:
                    raw = raw_str.lstrip("\ufeff").strip()
                    payload = json.loads(raw) if raw else {}
        else:
            raw_str = sys.stdin.read(MAX_HOOK_STDIN_BYTES + 1)
            if len(raw_str) <= MAX_HOOK_STDIN_BYTES:
                raw = raw_str.lstrip("\ufeff").strip()
                payload = json.loads(raw) if raw else {}
    except (json.JSONDecodeError, UnicodeDecodeError, RecursionError, ValueError, OSError):
        payload = {}
    return payload if isinstance(payload, dict) else {}


def write_hook_stdout(result: dict[str, object]) -> int:
    """Serialize hook JSON response to stdout, ignoring BrokenPipeError cleanly."""
    out = json.dumps(result) + "\n"
    try:
        sys.stdout.write(out)
        sys.stdout.flush()
    except OSError:
        return 0
    return 0
