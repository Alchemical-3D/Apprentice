"""Ultra-lean fast-path hook dispatcher for Apprentice (`python3 -m apprentice hook`).

Imports ONLY `json`, `re`, and `sys` at module load so `PreToolUse`, `PostToolUse`
(shell auto-sieve or no-op), and unknown host events run near the bare Python startup
floor, while `SessionStart` and quiet mid-turn `PreInvocation` no-ops bypass `hook.py`,
`backends.py`, `planner.py`, `sprint.py`, and `capabilities.py` under strict fail-closed
invariants.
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

LOOPBACK_DENY_REASON = (
    "[APPRENTICE_REQUIRED] Direct HTTP calls to local inference ports "
    "(:1234/:11434/:8080) bypass safety firewalls. Route via Apprentice MCP tools."
)

_CORE_HOOK_EVENTS = frozenset({"PreToolUse", "SessionStart", "PreInvocation", "UserPromptSubmit"})
_IDLE_RENOTIFY_S = 900.0
_STEP_CADENCE = 80
_COMPACT_CEILING_CTX_FLOOR = 300_000
_COMPACT_CEILING_MIN_DELTA = 120_000

_WORKSPACE_LIST_KEYS = (
    "workspaceRoots",
    "workspace_roots",
    "workspacePaths",
    "workspace_paths",
    "workspaceFolders",
    "workspace_folders",
)
_WORKSPACE_STR_KEYS = ("workspacePath", "workspace_path", "workspaceDir", "workspace_dir", "cwd")


def extract_workspace_candidates(payload: dict[str, object]) -> list[str]:
    """Extract ordered workspace/cwd path candidates across Antigravity, Claude Code & VSCode payloads."""
    out: list[str] = []
    seen: set[str] = set()

    def _add(val: object) -> None:
        if isinstance(val, str):
            s = val.strip()
            if s and s not in seen:
                seen.add(s)
                out.append(s)
        elif isinstance(val, dict):
            for k in ("path", "fsPath", "uri"):
                v = val.get(k)
                if isinstance(v, str) and v.strip():
                    _add(v)
                    break

    for list_key in _WORKSPACE_LIST_KEYS:
        raw_list = payload.get(list_key)
        if isinstance(raw_list, list):
            for item in raw_list[:8]:
                _add(item)
        elif isinstance(raw_list, (str, dict)):
            _add(raw_list)

    for str_key in _WORKSPACE_STR_KEYS:
        _add(payload.get(str_key))

    return out

# Pending extension state flags in hook_state that MUST force a full hook.py pass.
_POST_TOOL_STATE_KEYS = ("pending_post_tool",)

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


def _safe_step_int(val: object) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, float) and (val != val or val in (float("inf"), float("-inf"))):
        return None
    try:
        return int(val)  # type: ignore[arg-type]
    except (ValueError, TypeError, OverflowError):
        return None


def _safe_invocation_num(payload: dict[str, object]) -> int | None:
    raw = payload.get("invocationNum") if "invocationNum" in payload else payload.get("invocation_num")
    if isinstance(raw, bool) or raw is None:
        return None
    if isinstance(raw, float) and (raw != raw or raw in (float("inf"), float("-inf"))):
        return None
    try:
        val = int(raw)  # type: ignore[arg-type]
        return val if val >= 0 else None
    except (ValueError, TypeError, OverflowError):
        return None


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
        "cur_step": _safe_step_int(payload.get("initialNumSteps")),
        "inv_num": _safe_invocation_num(payload),
        "model_raw": str(payload.get("modelName") or payload.get("model") or payload.get("model_name") or "").strip(),
        "prompt": str(payload.get("lastUserInput") or payload.get("prompt") or ""),
        "tool_name": str(tc.get("name") or payload.get("tool_name") or ""),
        "tool_cmd": str(tc_args.get("CommandLine") or ti.get("command") or ""),
    }


def allow_tool(dialect: str) -> dict[str, object]:
    return {} if dialect == "claude" else {"decision": "allow"}


def format_hook_output(
    dialect: str, *, msg: str | None = None, deny_reason: str | None = None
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
    if not msg:
        return {}
    if dialect == "claude":
        return {"systemMessage": msg}
    return {"injectSteps": [{"systemMessage": {"systemMessage": msg}}]}


def safe_conv_id(conv_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", conv_id or "default")[:64] or "default"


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
    """Route PostToolUse directly onto zero-heavy-import shell auto-sieve handler."""
    raw_ev = str(payload.get("hookEventName") or payload.get("hook_event_name") or "").strip()
    if raw_ev != "PostToolUse":
        return None
    norm = normalize_hook_payload(payload)
    tool_name = str(norm["tool_name"])
    dialect = str(norm["dialect"])
    if tool_name in {"run_command", "Bash"}:
        from .post_tool_sieve import evaluate_post_tool_use

        return evaluate_post_tool_use(payload, dialect=dialect)
    return {}


def try_fast_extension_or_unknown(payload: dict[str, object]) -> dict[str, object] | None:
    """Route PostToolUse, registered extensions, and unknown events without eager imports.

    Returns a dict when handled (including `{}` fast no-op for unregistered PostToolUse
    and unknown future host events), or `None` for core events (`PreToolUse`,
    `SessionStart`, `PreInvocation`, `UserPromptSubmit`) or handlers requesting fallback.
    """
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
    if raw_ev in _CORE_HOOK_EVENTS:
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


def try_fast_session_start(
    payload: dict[str, object], *, now_override: float | None = None, cache_dir: object | None = None
) -> dict[str, object] | None:
    """Handle SessionStart directly without importing hook.py or heavier modules."""
    raw_ev = str(payload.get("hookEventName") or payload.get("hook_event_name") or "")
    if raw_ev != "SessionStart":
        return None
    import time
    from ._fs_io import atomic_write_json, is_symlink_or_junction, read_json_dict, resolve_cache_dir, safe_float

    conv_id = str(payload.get("conversationId") or payload.get("session_id") or "default")
    try:
        cdir = cache_dir if cache_dir is not None else resolve_cache_dir()
        if is_symlink_or_junction(cdir):  # type: ignore[arg-type]
            return {}
        state_dir = cdir / "hook_state"  # type: ignore[operator]
        if is_symlink_or_junction(state_dir):
            return {}
        state_dir.mkdir(parents=True, exist_ok=True)
        p = state_dir / f"{safe_conv_id(conv_id)}.json"
        if is_symlink_or_junction(p):
            return {}
        prev = read_json_dict(p)
        now = now_override if now_override is not None else time.time()
        prev_started = safe_float(prev.get("session_started_at"), 0.0)
        updated = {
            **prev,
            "session_started_at": prev_started if prev_started > 0.0 else now,
            "pending_notice": True,
            "pending_compaction": ("session_started_at" in prev) or bool(prev.get("pending_compaction")),
            "updated_at": now,
        }
        atomic_write_json(p, updated, indent=2)
    except OSError:
        return {}
    return {}


def try_fast_midturn_noop(
    payload: dict[str, object], *, now_override: float | None = None, cache_dir: object | None = None
) -> dict[str, object] | None:
    """Fail-closed fast path for quiet mid-turn PreInvocation calls (no hook.py import).

    Returns `{}` ONLY when every state-change guard is verified clean:
      - existing enabled mid-deep GPU-active conversation with no pending notice/compaction
      - zero transcript byte delta (no new tool calls, edits, reads, commits, or compaction)
      - no external session-control update (`0gpu`/`off`/`on`) and no `.apprentice.json` override
      - zero active sprint job files in `active_jobs/` via live `os.scandir` (never misses `ready_jobs`)
      - no pending extension flags in `hook_state`
      - no drift/nudge/compact hint thresholds crossed
      - fresh TTL + `profiles.json`-validated backend cache matching saved capabilities
    Otherwise returns `None` to fall back to full `apprentice.hook.evaluate_hook_event`.
    """
    raw_ev = str(payload.get("hookEventName") or payload.get("hook_event_name") or "")
    if raw_ev not in {"PreInvocation", "UserPromptSubmit"}:
        return None

    import os
    import time
    from ._fs_io import atomic_write_json, is_symlink_or_junction, read_json_dict, resolve_cache_dir, safe_float, safe_int
    from ._session_store import get_session_control, has_any_active_job_files, resolve_gpu_gate, set_host_tier_gate
    from ._wave import get_active_wave
    from .hook_cache import load_backend_probe_cache

    if os.environ.get("APPRENTICE_MODEL_DENYLIST") or os.environ.get("APPRENTICE_MODEL_ALLOWLIST"):
        return None
    try:
        if os.path.lexists(".apprentice.json"):
            return None
        for ws_cand in extract_workspace_candidates(payload)[:2]:
            ws_p = os.path.expanduser(ws_cand)
            if os.path.lexists(os.path.join(ws_p, ".apprentice.json")):
                return None
    except OSError:
        pass

    wave = get_active_wave()
    if wave == "0":
        return None
    if resolve_gpu_gate() != "auto":
        return None

    norm = normalize_hook_payload(payload)
    conv_id = str(norm["conv_id"])
    cdir = cache_dir if cache_dir is not None else resolve_cache_dir()
    if is_symlink_or_junction(cdir):  # type: ignore[arg-type]
        return None
    state_dir = cdir / "hook_state"  # type: ignore[operator]
    if is_symlink_or_junction(state_dir):
        return None
    state_path = state_dir / f"{safe_conv_id(conv_id)}.json"
    prev = read_json_dict(state_path)
    if not prev:
        return None
    if (
        prev.get("enabled") is not True
        or prev.get("gpu_enabled") is not True
        or prev.get("pending_notice") is not False
        or prev.get("pending_compaction") is not False
        or prev.get("state") not in {"ONLINE_READY", "OFFLINE", "UNLOADED"}
        or prev.get("host_tier") != "mid_deep"
    ):
        return None

    # Never swallow pending extension markers (e.g. future PostToolUse flags).
    for key in _POST_TOOL_STATE_KEYS:
        if prev.get(key):
            return None

    # Verify host model has not switched.
    model_raw = str(norm["model_raw"])
    prev_model = str(prev.get("host_model") or "")
    eff_model = (
        model_raw
        if (model_raw and model_raw.lower() != "auto")
        else (prev_model or os.environ.get("APPRENTICE_HOST_MODEL", "").strip())
    )
    if not eff_model or eff_model != prev_model:
        return None

    # Verify transcript has zero new bytes (and was not truncated/compacted).
    raw_off = prev.get("transcript_offset")
    if raw_off is not None and (isinstance(raw_off, bool) or not isinstance(raw_off, int)):
        return None
    prev_off = int(raw_off or 0)
    tr_path = norm["tr_path"]
    if isinstance(tr_path, str) and tr_path:
        try:
            if os.stat(tr_path).st_size != prev_off:
                return None
        except OSError:
            if prev_off != 0:
                return None

    # Verify no external session control update (e.g. `0gpu` / `off` / `on`), including same-tick races.
    ctrl_ts = safe_float(prev.get("control_updated_at"), 0.0)
    bound_sids = prev.get("session_ids")
    if isinstance(bound_sids, list):
        for sid in bound_sids:
            if isinstance(sid, str) and sid:
                sc = get_session_control(sid, cache_dir=cdir)  # type: ignore[arg-type]
                if sc and (
                    safe_float(sc.get("updated_at"), 0.0) > ctrl_ts
                    or sc.get("enabled") is False
                    or sc.get("gpu_enabled") is False
                ):
                    return None
    if not (isinstance(tr_path, str) and tr_path):
        sessions_dir = cdir / "sessions"  # type: ignore[operator]
        ref_ts = max(ctrl_ts, safe_float(prev.get("updated_at"), 0.0))
        if not is_symlink_or_junction(sessions_dir):
            try:
                with os.scandir(sessions_dir) as it:
                    for ent in it:
                        if ent.name != "_host_gate.json" and ent.name.endswith(".json") and ent.is_file(follow_symlinks=False):
                            if ent.stat(follow_symlinks=False).st_mtime >= ref_ts:
                                return None
            except OSError:
                pass

    # Live os.scandir check: never miss ready_jobs or running sprint jobs (even 1 ms old).
    if has_any_active_job_files(cdir):  # type: ignore[arg-type]
        return None

    now = now_override if now_override is not None else time.time()
    cur_step, last_step = norm["cur_step"], prev.get("last_notified_step")
    last_notified_at = safe_float(prev.get("last_notified_at"), 0.0)
    inv_since = safe_int(prev.get("invocations_since_notice"), 0) + 1
    if cur_step is not None and last_step is not None:
        last_step_i = _safe_step_int(last_step)
        if last_step_i is None or (int(cur_step) - last_step_i) >= _STEP_CADENCE:  # type: ignore[arg-type]
            return None
    if cur_step is None and inv_since >= 25:
        return None
    if last_notified_at > 0.0 and (now - last_notified_at) >= _IDLE_RENOTIFY_S:
        return None

    # Fall back whenever any nudge or compact hint threshold could fire.
    if safe_int(prev.get("missed_reads"), 0) >= 3 or safe_int(prev.get("missed_tests"), 0) >= 2:
        return None
    unrev = prev.get("unreviewed_code_files")
    if isinstance(unrev, list) and len(unrev) >= 2:
        nudged = min(safe_int(prev.get("second_eyes_nudged_count"), 0), len(unrev))
        new_unrev = max(0, len(unrev) - nudged)
        if new_unrev >= 2 or (len(unrev) > 8 and new_unrev >= 1):
            return None
    last_ctx = safe_int(prev.get("last_ctx_tokens"), 0)
    prev_adv = safe_int(prev.get("compact_advised_at_ctx"), 0)
    if last_ctx >= _COMPACT_CEILING_CTX_FLOOR and last_ctx >= (prev_adv + _COMPACT_CEILING_MIN_DELTA):
        return None

    # Require a fresh, schema-valid intra-turn backend cache hit matching saved capabilities.
    prof = load_backend_probe_cache(cache_dir=cdir, api_url=None, now=now)  # type: ignore[arg-type]
    if prof is None:
        return None
    prev_slots = prev.get("slots")
    if prev_slots is not None:
        slots_i = _safe_step_int(prev_slots)
        if slots_i is None or slots_i != int(prof.max_slots):
            return None
    if (
        (prev.get("state"), prev.get("model_id"), prev.get("tier"), prev.get("ctx"))
        != (prof.state, prof.model_id, prof.tier, prof.context_length)
        or ((prev.get("vram_regime") or "full_vram") != prof.vram_regime)
    ):
        return None

    # Keep host tier gate marker fresh & persist exact counter updates atomically.
    set_host_tier_gate("mid_deep", gpu_allowed=True, now=now, cache_dir=cdir)  # type: ignore[arg-type]
    inv_nudge = (
        999
        if prev.get("invocations_since_nudge") is None
        else safe_int(prev.get("invocations_since_nudge"), 0) + 1
    )
    par_inv = (
        999
        if prev.get("invocations_since_parallel_hint") is None
        else safe_int(prev.get("invocations_since_parallel_hint"), 0) + 1
    )
    updated = {
        **prev,
        "pending_compaction": False,
        "pending_notice": False,
        "invocations_since_notice": inv_since,
        "invocations_since_nudge": inv_nudge,
        "invocations_since_parallel_hint": par_inv,
        "announced_done_jobs": [],
        "updated_at": now,
    }
    atomic_write_json(state_path, updated, indent=2)
    return {}


def run_hook_cli_fast() -> int:
    """Fast-path CLI runner invoked by `python3 -m apprentice hook`."""
    payload = read_hook_stdin()
    if not payload:
        return write_hook_stdout({})

    fast_ptu = try_fast_pretooluse(payload)
    if fast_ptu is not None:
        return write_hook_stdout(fast_ptu)

    fast_ext = try_fast_extension_or_unknown(payload)
    if fast_ext is not None:
        return write_hook_stdout(fast_ext)

    fast_ss = try_fast_session_start(payload)
    if fast_ss is not None:
        return write_hook_stdout(fast_ss)

    fast_mid = try_fast_midturn_noop(payload)
    if fast_mid is not None:
        return write_hook_stdout(fast_mid)

    from .hook import evaluate_hook_event

    return write_hook_stdout(evaluate_hook_event(payload))
