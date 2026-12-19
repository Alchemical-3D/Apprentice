"""Lean, 100% portable, host-agnostic lifecycle hook handler for Apprentice.

Zero heavy eager imports: `PreToolUse` and `PostToolUse` execute with stdlib
(`json`, `os`, `re`, `sys`) only. `SessionStart` / `PreInvocation` /
`UserPromptSubmit` lazy-load `foundation`, `session_store`, and `telemetry` to
emit compact tier banners, enforce Fast/Light vs Mid-Deep GPU auto-gating,
report finished Apprentice async jobs, and append compact telemetry summaries.
"""
from __future__ import annotations

import json
import os
import re
import sys

MAX_HOOK_STDIN_BYTES = 64 * 1024
IDLE_RENOTIFY_S = 1800.0
RAW_LOOPBACK_INFERENCE_RE = re.compile(
    r"\b(?:curl|wget|http|xh|invoke-webrequest|invoke-restmethod|iwr|irm)\s+[^\n]*"
    r"(?:127\.0\.0\.1|localhost|\[::1\]):(?:(?:1234|11434)\b"
    r"|8080/(?:v1/|api/|completion\b|props\b|slots\b|tokenize\b|embedding\b|infill\b))",
    re.IGNORECASE,
)
LOOPBACK_DENY_REASON = (
    "[APPRENTICE_REQUIRED] Direct HTTP calls to local inference ports (:1234/:11434/:8080) "
    "bypass Apprentice safety gates; use `apprentice_runtime(action='status')` or Apprentice tools instead."
)
_SHELL_TOOLS = frozenset({"run_command", "Bash", "bash", "shell", "terminal", "execute_command"})
_PROMPT_EVENTS = frozenset({"SessionStart", "PreInvocation", "UserPromptSubmit"})
_MID_DEEP_TOKENS = ("neon", "carbon", "argon", "opus", "fable")
_LIGHT_TOKENS = ("helium", "hydrogen", "haiku", "sonnet", "flash", "mini", "nano", "spark", "lite")
_ZERO_GPU_DICT: dict[str, object] = {
    "state": "0GPU_READY", "tier": "0-GPU", "model_id": "0-gpu-python",
    "context_length": 0, "vram_regime": "full_vram", "max_slots": 0,
}


def safe_conv_id(conv_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", str(conv_id or "default"))[:80] or "default"


def read_hook_stdin() -> dict[str, object]:
    """Read bounded JSON hook payload from stdin fail-open (BOM-safe, never raises)."""
    try:
        buf = getattr(sys.stdin, "buffer", None)
        raw = buf.read(MAX_HOOK_STDIN_BYTES + 1) if buf is not None else sys.stdin.read(MAX_HOOK_STDIN_BYTES + 1)
        if not raw or len(raw) > MAX_HOOK_STDIN_BYTES:
            return {}
        text = raw.decode("utf-8-sig") if isinstance(raw, (bytes, bytearray)) else raw.lstrip("\ufeff")
        data = json.loads(text)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def write_hook_stdout(result: dict[str, object]) -> int:
    """Write portable JSON hook response to stdout fail-open and return 0."""
    try:
        sys.stdout.write(json.dumps(result if isinstance(result, dict) else {}, ensure_ascii=False) + "\n")
        sys.stdout.flush()
    except (BrokenPipeError, OSError):
        pass
    return 0

def normalize_hook_payload(payload: dict[str, object]) -> dict[str, str]:
    """Normalize standard cross-host JSON hook payloads into one portable dict + wire schema."""
    tc = payload.get("toolCall") if isinstance(payload.get("toolCall"), dict) else {}
    tc_args = tc.get("args") if isinstance(tc.get("args"), dict) else {}
    ti = payload.get("tool_input") if isinstance(payload.get("tool_input"), dict) else {}
    if "hookEventName" in payload or "conversationId" in payload or "toolCall" in payload:
        wire_schema = "protojson"
    elif "hook_event_name" in payload:
        wire_schema = "claude_json"
    else:
        wire_schema = "generic"
    return {
        "wire_schema": wire_schema,
        "event": str(payload.get("event") or payload.get("hook_event_name") or payload.get("hookEventName") or "").strip(),
        "session_id": str(payload.get("session_id") or payload.get("conversation_id") or payload.get("conversationId") or "default").strip() or "default",
        "model": str(payload.get("model") or payload.get("model_id") or payload.get("model_name") or payload.get("modelName") or "").strip(),
        "tool_name": str(payload.get("tool_name") or payload.get("toolName") or tc.get("name") or "").strip(),
        "tool_cmd": str(ti.get("command") or ti.get("CommandLine") or tc_args.get("CommandLine") or tc_args.get("command") or "").strip(),
    }

def format_hook_output(*, msg: str | None = None, permission_decision: str | None = None, deny_reason: str | None = None, wire_schema: str = "generic") -> dict[str, object]:
    """Serialize portable hook result to the caller's documented JSON wire schema."""
    if wire_schema == "protojson":
        if deny_reason is not None:
            return {"decision": "deny", "reason": deny_reason}
        if permission_decision is not None:
            return {"decision": permission_decision}
        return {"injectSteps": [{"systemMessage": {"systemMessage": msg}}]} if msg else {}
    if wire_schema == "claude_json":
        if deny_reason is not None:
            return {"hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": "deny"}, "systemMessage": deny_reason}
        return {"systemMessage": msg} if msg else {}
    if deny_reason is not None:
        return {"permissionDecision": "deny", "systemMessage": deny_reason}
    out: dict[str, object] = {}
    if permission_decision is not None:
        out["permissionDecision"] = permission_decision
    if msg:
        out["systemMessage"] = msg
    return out


def _token_re(tokens: list[str]) -> re.Pattern[str] | None:
    clean = [re.escape(t.strip().lower()) for t in tokens if t and t.strip()]
    return re.compile(rf"(?<![a-z0-9])(?:{'|'.join(clean)})(?![a-z0-9])", re.IGNORECASE) if clean else None


def classify_host_model(raw_model: str | None, *, cfg: dict[str, object] | None = None) -> tuple[str, str]:
    """Classify host model into ('mid_deep' | 'light' | 'orchestrator' | 'unknown', clean_model)."""
    clean = str(raw_model or "").strip()
    low = clean.lower()
    if not low or low == "auto":
        return "unknown", clean
    if cfg is None:
        from .foundation import load_apprentice_config
        conf = load_apprentice_config()
    else:
        conf = cfg
    deny_cfg, allow_cfg = conf.get("model_denylist"), conf.get("model_allowlist")
    extra_deny = [str(x) for x in (deny_cfg if isinstance(deny_cfg, list) else []) if isinstance(x, str)] + [t for t in os.environ.get("APPRENTICE_MODEL_DENYLIST", "").split(",") if t.strip()]
    extra_allow = [str(x) for x in (allow_cfg if isinstance(allow_cfg, list) else []) if isinstance(x, str)] + [t for t in os.environ.get("APPRENTICE_MODEL_ALLOWLIST", "").split(",") if t.strip()]
    if "orchestrator" in low:
        return "orchestrator", clean
    if (dr := _token_re([*_LIGHT_TOKENS, *extra_deny])) and dr.search(low):
        return "light", clean
    if (ar := _token_re([*_MID_DEEP_TOKENS, *extra_allow])) and ar.search(low):
        return "mid_deep", clean
    return "unknown", clean


def _default_discover_backend(*args: object, **kwargs: object) -> object:
    from .backends import discover_backend as _real
    return _real(*args, **kwargs)


discover_backend = _default_discover_backend


def read_live_active_jobs(*, now: float | None = None, ttl_s: float = 600.0, session_ids: set[str] | None = None, job_ids: set[str] | None = None) -> list[dict[str, object]]:
    from .foundation import resolve_cache_dir
    from .session_store import is_pid_alive, read_live_active_jobs as _io
    return _io(now=now, ttl_s=ttl_s, session_ids=session_ids, job_ids=job_ids, cache_dir=resolve_cache_dir(), pid_alive_fn=is_pid_alive)

def get_session_control(session_id: str) -> dict[str, object]:
    from .foundation import resolve_cache_dir
    from .session_store import get_session_control as _io
    return _io(session_id, cache_dir=resolve_cache_dir())

def set_session_control(session_id: str, *, enabled: bool | None = None, gpu_enabled: bool | None = None, forced: bool | None = None, declined: bool | None = None, pid: int | None = None) -> dict[str, object]:
    from .foundation import resolve_cache_dir
    from .session_store import set_session_control as _io
    return _io(session_id, enabled=enabled, gpu_enabled=gpu_enabled, forced=forced, declined=declined, pid=pid, cache_dir=resolve_cache_dir())

def set_host_tier_gate(host_tier: str, *, gpu_allowed: bool, now: float | None = None) -> dict[str, object]:
    from .foundation import resolve_cache_dir
    from .session_store import set_host_tier_gate as _io
    return _io(host_tier, gpu_allowed=gpu_allowed, now=now, cache_dir=resolve_cache_dir())


def _single_chunk_hint_kb(prof: object) -> int:
    from .backends import get_effective_slots
    from .planner import compute_context_budgets, compute_effective_chunk_cap
    _mo, in_b, _mg = compute_context_budgets(prof, deep=False)  # type: ignore[arg-type]
    eff_s = max(1, get_effective_slots(prof, deep=False))  # type: ignore[arg-type]
    cap_tok = compute_effective_chunk_cap(prof, input_budget=max(768, in_b - 128), deep=False, multi_slot=(eff_s > 1))  # type: ignore[arg-type]
    return max(4, min(128, int((cap_tok * max(2.2, min(4.5, float(getattr(prof, "bytes_per_token", 2.8) or 2.8))) * 0.85) / 1024.0)))


def _build_routing_hint(prof: object | None) -> str:
    from .capabilities import build_tier_routing_hint
    if prof is None:
        return build_tier_routing_hint(tier="0-GPU", kb=0, eff_slots=0)
    from .backends import get_effective_slots
    return build_tier_routing_hint(tier=str(getattr(prof, "tier", "0-GPU")), kb=_single_chunk_hint_kb(prof), eff_slots=max(1, get_effective_slots(prof, deep=False)), vram_regime=str(getattr(prof, "vram_regime", "full_vram")))  # type: ignore[arg-type]


def _probe_backend(*, cache_dir: object, api_url: str | None, now: float, force_live: bool) -> tuple[object | None, dict[str, object]]:
    from .telemetry import CachedBackendProfile, load_backend_probe_cache, save_backend_probe_cache
    patched = discover_backend is not _default_discover_backend
    prof = None if (patched or force_live) else load_backend_probe_cache(cache_dir=cache_dir, api_url=api_url, now=now)  # type: ignore[arg-type]
    if prof is None:
        prof = discover_backend(api_url=api_url, timeout_s=0.25)
        if not patched and prof is not None:
            save_backend_probe_cache(cache_dir=cache_dir, api_url=api_url, now=now, prof=prof)  # type: ignore[arg-type]
    if prof is None:
        return None, dict(_ZERO_GPU_DICT)
    if isinstance(prof, CachedBackendProfile):
        return prof, prof.to_dict()
    from dataclasses import asdict
    return prof, asdict(prof)  # type: ignore[call-overload]


def _hook_state_io(cache_dir: object, conv_id: str, data: dict[str, object] | None = None) -> dict[str, object]:
    from .foundation import atomic_write_json, is_symlink_or_junction, read_json_dict
    if is_symlink_or_junction(cache_dir) or is_symlink_or_junction(cache_dir / "hook_state"):  # type: ignore[arg-type,operator]
        return {}
    sdir = cache_dir / "hook_state"  # type: ignore[operator]
    path = sdir / f"{safe_conv_id(conv_id)}.json"
    if data is None:
        return read_json_dict(path)
    try:
        sdir.mkdir(parents=True, exist_ok=True)
        atomic_write_json(path, data, indent=2)
    except OSError:
        pass
    return data


def _build_banner_msg(*, prof: object | None, gpu_enabled: bool, host_tier: str, host_model: str, forced: bool, gpu_gate: str) -> str:
    if not gpu_enabled:
        if host_tier in {"light", "orchestrator"} and not forced:
            return f"[APPRENTICE 0-GPU ONLY] Host is {host_tier} ({host_model}): local GPU paused (do not call `apprentice_draft`, `mode='answer'`, or `focus='gpu'`); 0-GPU `apprentice_read` & `apprentice_review` remain active."
        if gpu_gate == "ask" and host_tier == "mid_deep":
            return f"[APPRENTICE 0-GPU ACTIVE | GPU ASK] Mid-Deep host ({host_model}): 0-GPU `apprentice_read`/`apprentice_review` active now; call `apprentice_runtime(action='on')` after user confirmation for local GPU."
        return _build_routing_hint(None)
    if prof is not None and getattr(prof, "state", "") != "ONLINE_READY":
        return f"APPRENTICE={getattr(prof, 'state', 'OFFLINE')} ({getattr(prof, 'backend', '')} at {getattr(prof, 'api_url', '')}). 0-GPU tools remain active; start/load model for local GPU."
    return _build_routing_hint(prof)


def evaluate_hook_event(payload: dict[str, object], *, api_url: str | None = None, now_override: float | None = None) -> dict[str, object]:
    """Evaluate portable SessionStart, PreInvocation/UserPromptSubmit, PreToolUse, or PostToolUse."""
    if not isinstance(payload, dict) or not payload:
        return {}
    norm = normalize_hook_payload(payload)
    ev, ws = norm["event"], norm["wire_schema"]
    if ev == "PreToolUse":
        if norm["tool_name"] in _SHELL_TOOLS and RAW_LOOPBACK_INFERENCE_RE.search(norm["tool_cmd"]):
            return format_hook_output(deny_reason=LOOPBACK_DENY_REASON, wire_schema=ws)
        return format_hook_output(permission_decision="allow", wire_schema=ws)
    if ev == "PostToolUse" or ev not in _PROMPT_EVENTS:
        return {}

    import time
    from .foundation import resolve_cache_dir, safe_float, safe_int
    cdir, conv_id = resolve_cache_dir(), norm["session_id"]
    now = now_override if now_override is not None else time.time()
    prev = _hook_state_io(cdir, conv_id)
    is_start = ev == "SessionStart"
    raw_model = norm["model"] if (norm["model"] and norm["model"].lower() != "auto") else (("" if is_start else str(prev.get("host_model") or "")) or os.environ.get("APPRENTICE_HOST_MODEL", "").strip())
    if is_start and not raw_model:
        _hook_state_io(cdir, conv_id, {**prev, "session_started_at": now, "last_reported_ts": 0.0, "last_notified_at": 0.0, "state": None, "pending_notice": True, "announced_done_jobs": [], "updated_at": now})
        return {}

    from .session_store import resolve_gpu_gate
    from .telemetry import format_conv_summary_clause, summarize_goal_metrics_cached
    gpu_gate, (host_tier, host_model) = resolve_gpu_gate(), classify_host_model(raw_model)
    started_at = now if (is_start or safe_float(prev.get("session_started_at"), 0.0) <= 0.0) else safe_float(prev.get("session_started_at"), 0.0)
    last_rep, last_not = (0.0, 0.0) if is_start else (safe_float(prev.get("last_reported_ts"), 0.0), safe_float(prev.get("last_notified_at"), 0.0))
    enabled, gpu_enabled = bool(prev.get("enabled", True)), bool(prev.get("gpu_enabled", gpu_gate == "auto")) if "gpu_enabled" in prev else (gpu_gate == "auto")
    forced, declined, ctrl_ts = bool(prev.get("forced", False)), bool(prev.get("declined", False)), safe_float(prev.get("control_updated_at"), 0.0)
    if (sc := get_session_control(conv_id)) and safe_float(sc.get("updated_at"), 0.0) > ctrl_ts:
        ctrl_ts = safe_float(sc.get("updated_at"), 0.0)
        enabled, gpu_enabled = bool(sc.get("enabled", enabled)), bool(sc.get("gpu_enabled", sc.get("enabled", gpu_enabled)))
        forced, declined = bool(sc.get("forced", forced)), bool(sc.get("declined", declined))
    if not enabled:
        _hook_state_io(cdir, conv_id, {**prev, "session_started_at": started_at, "enabled": False, "gpu_enabled": False, "host_model": host_model, "host_tier": host_tier, "control_updated_at": ctrl_ts, "state": None, "pending_notice": True, "updated_at": now})
        return {}

    prev_gpu, prev_ht = bool(prev.get("gpu_enabled", False)), str(prev.get("host_tier") or "")
    if gpu_gate == "off":
        gpu_enabled = False
    elif host_tier in {"light", "orchestrator"} and not forced:
        set_host_tier_gate(host_tier, gpu_allowed=False, now=now); gpu_enabled = False
    elif host_tier == "unknown" and gpu_gate == "auto" and not forced and not prev_gpu and ctrl_ts <= 0.0:
        set_host_tier_gate("unknown", gpu_allowed=False, now=now); gpu_enabled = False
    elif host_tier == "mid_deep":
        set_host_tier_gate("mid_deep", gpu_allowed=True, now=now)
        if gpu_gate == "auto" and not declined and not (sc and sc.get("gpu_enabled") is False):
            gpu_enabled = True

    live_jobs = read_live_active_jobs(now=now)
    live_ids = {j.get("job_id") for j in live_jobs if j.get("job_id")}
    announced = set() if is_start else {jid for jid in (prev.get("announced_done_jobs") if isinstance(prev.get("announced_done_jobs"), list) else []) if isinstance(jid, str) and jid in live_ids}
    newly_done = [j for j in live_jobs if j.get("status") in {"done", "error"} and j.get("job_id") not in announced]
    first_or_pend = is_start or (not prev.get("state")) or bool(prev.get("pending_notice"))
    tier_flipped = bool(prev.get("state")) and ((prev_ht != host_tier) or (prev_gpu != gpu_enabled))
    idle_due = (not is_start) and (last_not > 0.0) and ((now - last_not) >= IDLE_RENOTIFY_S)
    prof, p_dict = _probe_backend(cache_dir=cdir, api_url=api_url, now=now, force_live=(first_or_pend or tier_flipped or idle_due)) if gpu_enabled else (None, dict(_ZERO_GPU_DICT))
    eff_vram, eff_slots = str(p_dict.get("vram_regime") or "full_vram"), safe_int(p_dict.get("max_slots"), 0)
    cap_changed = bool(prev.get("state")) and ((prev.get("state"), prev.get("model_id"), prev.get("tier"), safe_int(prev.get("ctx"), 0), safe_int(prev.get("slots"), 0), str(prev.get("vram_regime") or "full_vram")) != (p_dict.get("state"), p_dict.get("model_id"), p_dict.get("tier"), safe_int(p_dict.get("context_length"), 0), eff_slots, eff_vram))

    msg: str | None = None
    if newly_done:
        done_txt = ", ".join(f"{j['job_id']} ({j['kind']}:{j['status']})" for j in newly_done[:4])
        msg = f"[APPRENTICE READY] Uncollected sprint job(s) finished: {done_txt}. Call `apprentice_runtime(action='collect')` to retrieve."
        announced.update(str(j["job_id"]) for j in newly_done if j.get("job_id"))
    elif first_or_pend or tier_flipped or cap_changed:
        msg = _build_banner_msg(prof=prof, gpu_enabled=gpu_enabled, host_tier=host_tier, host_model=host_model, forced=forced, gpu_gate=gpu_gate)
        sess_m, _ = summarize_goal_metrics_cached(started_at=started_at, last_reported_ts=0.0, now=now, cache_dir=cdir)
        if safe_int(sess_m.get("calls"), 0) > 0:
            msg, last_rep = f"{msg} | {format_conv_summary_clause(sess_m)}", now
        last_not = now
    elif idle_due:
        sess_m, delta_m = summarize_goal_metrics_cached(started_at=started_at, last_reported_ts=last_rep, now=now, cache_dir=cdir)
        if safe_int((delta_m or {}).get("calls"), 0) > 0:
            tier_lbl = f"Tier {p_dict.get('tier')}" if p_dict.get("tier") != "0-GPU" else "0-GPU"
            msg, last_not, last_rep = f"[APPRENTICE {tier_lbl}] {format_conv_summary_clause(sess_m)}", now, now

    if msg is not None or is_start or first_or_pend or tier_flipped or cap_changed:
        _hook_state_io(cdir, conv_id, {
            "session_started_at": started_at, "last_reported_ts": last_rep, "last_notified_at": last_not,
            "enabled": enabled, "gpu_enabled": gpu_enabled, "forced": forced, "declined": declined, "control_updated_at": ctrl_ts,
            "host_model": host_model, "host_tier": host_tier, "state": p_dict.get("state"), "model_id": p_dict.get("model_id"),
            "tier": p_dict.get("tier"), "ctx": safe_int(p_dict.get("context_length"), 0), "slots": eff_slots, "vram_regime": eff_vram,
            "pending_notice": False, "announced_done_jobs": sorted(announced)[-32:], "updated_at": now,
        })
    return format_hook_output(msg=msg, wire_schema=ws)

def run_hook_cli() -> int:
    return write_hook_stdout(evaluate_hook_event(read_hook_stdin()))
