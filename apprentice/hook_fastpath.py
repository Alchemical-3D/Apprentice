"""Ultra-lean fast-path hook dispatcher for Apprentice (`python3 -m apprentice hook`).

Delegates shared protocol/threshold primitives to `_hook_state.py` (strictly
`json`, `re`, `sys` at module load) and lazily falls back to `hook.py` only when
state changes require full evaluation — zero import cycles and zero heavy eager imports.
"""
from __future__ import annotations

from ._hook_state import (
    COMPACT_CEILING_CTX_FLOOR as _COMPACT_CEILING_CTX_FLOOR,
    COMPACT_CEILING_MIN_DELTA as _COMPACT_CEILING_MIN_DELTA,
    CORE_HOOK_EVENTS as _CORE_HOOK_EVENTS,
    IDLE_RENOTIFY_S as _IDLE_RENOTIFY_S,
    LOOPBACK_DENY_REASON,
    MAX_HOOK_STDIN_BYTES,
    POST_TOOL_STATE_KEYS as _POST_TOOL_STATE_KEYS,
    RAW_LOOPBACK_INFERENCE_RE,
    STEP_CADENCE as _STEP_CADENCE,
    allow_tool,
    build_session_start_state,
    format_hook_output,
    has_turn0_prewarm_signal,
    normalize_hook_payload,
    read_hook_stdin,
    safe_conv_id,
    safe_invocation_num as _safe_invocation_num,
    safe_step_int as _safe_step_int,
    try_fast_extension_or_unknown,
    try_fast_posttooluse,
    try_fast_pretooluse,
    write_hook_stdout,
)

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


def try_fast_session_start(
    payload: dict[str, object], *, now_override: float | None = None, cache_dir: object | None = None
) -> dict[str, object] | None:
    """Handle SessionStart directly without importing hook.py or heavier modules."""
    raw_ev = str(payload.get("hookEventName") or payload.get("hook_event_name") or "")
    if raw_ev != "SessionStart":
        return None
    import time
    from ._fs_io import atomic_write_json, is_symlink_or_junction, read_json_dict, resolve_cache_dir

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
        updated = build_session_start_state(prev, now=now)
        atomic_write_json(p, updated, indent=2)
    except OSError:
        return {}
    return {}


def try_fast_midturn_noop(
    payload: dict[str, object], *, now_override: float | None = None, cache_dir: object | None = None
) -> dict[str, object] | None:
    """Fail-closed fast path for quiet mid-turn PreInvocation calls (no hook.py import)."""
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

    for key in _POST_TOOL_STATE_KEYS:
        if prev.get(key):
            return None

    model_raw = str(norm["model_raw"])
    prev_model = str(prev.get("host_model") or "")
    eff_model = (
        model_raw
        if (model_raw and model_raw.lower() != "auto")
        else (prev_model or os.environ.get("APPRENTICE_HOST_MODEL", "").strip())
    )
    if not eff_model or eff_model != prev_model:
        return None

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

    if has_any_active_job_files(cdir):  # type: ignore[arg-type]
        return None
    if os.path.exists(os.path.join(str(cdir), "shadow_critic", f"{safe_conv_id(conv_id)}.alert.json")):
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

    if safe_int(prev.get("missed_reads"), 0) >= 3 or safe_int(prev.get("missed_tests"), 0) >= 2:
        return None
    if norm.get("inv_num") == 0 and safe_int(prev.get("turn_read_calls"), 0) > 0:
        return None
    if (norm.get("inv_num") == 0 or norm.get("dialect") == "claude") and os.environ.get("APPRENTICE_TURN0_PREWARM", "on").strip().lower() not in {"0", "false", "off", "no"}:
        if has_turn0_prewarm_signal(str(norm.get("prompt") or "")):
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

    # Keep host tier gate marker fresh (throttled to 60s cadence to avoid redundant atomic writes)
    last_gate_ts = safe_float(prev.get("host_gate_stamped_at"), 0.0)
    if (now - last_gate_ts) >= 60.0 or last_gate_ts <= 0.0:
        set_host_tier_gate("mid_deep", gpu_allowed=True, now=now, cache_dir=cdir)  # type: ignore[arg-type]
        last_gate_ts = now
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
        "host_gate_stamped_at": last_gate_ts,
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
