"""Portable, user-engaged, wave-aware lifecycle hook adapter for Apprentice."""
from __future__ import annotations

import os
import re
import time
from pathlib import Path
from typing import Any

from ._fs_io import (
    atomic_write_json,
    is_symlink_or_junction,
    load_apprentice_config,
    read_json_dict,
    resolve_cache_dir,
    safe_float as _safe_float,
    safe_int as _safe_int,
)
from ._hook_state import (
    COMPACT_CEILING_CTX_FLOOR,
    COMPACT_CEILING_MIN_DELTA,
    COMPACT_COMMIT_CTX_FLOOR,
    COMPACT_COMMIT_MIN_DELTA,
    IDLE_RENOTIFY_S,
    MAX_HOOK_STDIN_BYTES as _MAX_HOOK_STDIN_BYTES,
    RAW_LOOPBACK_INFERENCE_RE,
    STEP_CADENCE,
    build_session_start_state,
    format_hook_output as _format_hook_output,
    normalize_hook_payload as _normalize_hook_payload,
    read_hook_stdin,
    safe_conv_id as _safe_conv_id,
    try_fast_extension_or_unknown,
    try_fast_pretooluse,
    write_hook_stdout,
)
from ._hook_transcript import (
    CODE_EXEMPT_SEGS,
    CODE_REPO_EXTENSIONS,
    COMPACTION_TYPES,
    CPU_FAST_FLOOR_BYTES,
    DRAFT_MAX_LINES,
    DRAFT_MIN_BYTES,
    DRAFT_MIN_LINES,
    EDIT_TOOLS,
    MAX_TAIL_SCAN_BYTES,
    MEDIA_EXEMPT_EXTS,
    MEMORY_BULK_INDEX_BYTES,
    MEMORY_BULK_SEGS,
    READ_EXEMPT_SEGS,
    READ_TOOLS,
    STEP_OUTPUT_SIEVE_BYTES,
    WRITE_TOOLS,
    ZERO_GPU_READ_MODES as _ZERO_GPU_READ_MODES,
    clean_arg as _clean_arg,
    extract_mapped_files as _extract_mapped_files,
    is_exempt_read as _is_exempt_read,
    is_native_test_cmd as _is_native_test_cmd,
    is_spilled_mcp_tool_output as _is_spilled_mcp_tool_output,
    is_substantial_draft as _is_substantial_draft,
    matches_path_ref as _matches_path_ref,
    parse_json_args as _parse_json_args,
    scan_transcript_delta,
)
from ._session_store import (
    get_session_control as _io_get_session_control,
    is_pid_alive,
    read_live_active_jobs as _io_read_live_active_jobs,
    resolve_gpu_gate,
    set_host_tier_gate as _io_set_host_tier_gate,
    set_session_control as _io_set_session_control,
)
from ._telemetry_core import format_conversation_ledger as _format_conversation_ledger
from ._wave import get_active_wave, is_wave_enabled, wave0_profile_dict
from .hook_cache import (
    CachedBackendProfile,
    load_backend_probe_cache,
    save_backend_probe_cache,
    summarize_goal_metrics_cached,
)

NUDGE_BASE_COOLDOWN = 10
SECOND_EYES_IMMEDIATE_FILES = 4
SECOND_EYES_MAX_BATCH_FILES = 8
NATIVE_TEST_NUDGE_THRESHOLD = 2
PAGINATION_BREAKER_THRESHOLD = 3

_DEFAULT_MID_DEEP_TOKENS = ("neon", "carbon", "argon", "opus", "fable")
_DEFAULT_LIGHT_TOKENS = ("helium", "hydrogen", "haiku", "sonnet", "flash", "mini", "nano", "spark", "lite")
_OFFER_WORK_RE = re.compile(r"\b(?:audit|refactor|review|debug|implement|test|tests|suite|log|logs|trace|diff|schema|codebase|multi[- ]?file|entire|all files|files?)\b", re.IGNORECASE)
_OFFER_CODE_FILE_RE = re.compile(r"\b[A-Za-z0-9_.-]+\.(?:py|ts|tsx|js|rs|go|c|cpp|h|json|toml|cfg|ini|log|jsonl|sh)\b", re.IGNORECASE)
_OFFER_CODE_VERB_RE = re.compile(r"\b(?:fix|bug|summarize|architecture|benchmark|extract|inspect|check|verify|outline|triage)\b", re.IGNORECASE)
_OFFER_PATH_RE = re.compile(r"(?:[A-Za-z]:\\|/)[^\s\"'`,;:)]+")
_QUICK_LOOKUP_RE = re.compile(r"\bquick\s+lookup\b", re.IGNORECASE)
_EXHAUSTIVE_AUDIT_RE = re.compile(
    r"\b(?:exhaustive(?:ly)?|(?:list|trace|audit|map|document)\s+(?:every|all)\s+(?:cap|constant|limit|line|function|endpoint|rule|invariant|field|symbol)s?|(?:every|all)\s+(?:cap|constant|limit|invariant)(?:/[a-z]+)?s?)\b",
    re.IGNORECASE,
)


def _merge_recent_ids(prev_ids: list[str] | None, new_ids: list[str] | None, limit: int) -> list[str]:
    """Preserve chronological recency (LRU) so active session/job IDs are never evicted lexicographically."""
    seen: dict[str, None] = {}
    for item in prev_ids or []:
        if item:
            seen[str(item)] = None
    for item in new_ids or []:
        if item:
            s = str(item)
            seen.pop(s, None)
            seen[s] = None
    return list(seen.keys())[-limit:]


def _default_discover_backend(*args: Any, **kwargs: Any) -> Any:
    from .backends import discover_backend as _real_discover_backend
    return _real_discover_backend(*args, **kwargs)


discover_backend = _default_discover_backend


def read_live_active_jobs(
    *, now: float | None = None, ttl_s: float = 600.0,
    session_ids: set[str] | None = None, job_ids: set[str] | None = None,
) -> list[dict[str, Any]]:
    return _io_read_live_active_jobs(
        now=now, ttl_s=ttl_s, session_ids=session_ids, job_ids=job_ids,
        cache_dir=resolve_cache_dir(), pid_alive_fn=is_pid_alive,
    )


def get_session_control(session_id: str) -> dict[str, Any]:
    return _io_get_session_control(session_id, cache_dir=resolve_cache_dir())


def set_session_control(
    session_id: str, *, enabled: bool | None = None, gpu_enabled: bool | None = None,
    forced: bool | None = None, declined: bool | None = None, pid: int | None = None,
) -> dict[str, Any]:
    return _io_set_session_control(
        session_id, enabled=enabled, gpu_enabled=gpu_enabled, forced=forced,
        declined=declined, pid=pid, cache_dir=resolve_cache_dir(),
    )


def set_host_tier_gate(host_tier: str, *, gpu_allowed: bool, now: float | None = None) -> dict[str, Any]:
    return _io_set_host_tier_gate(host_tier, gpu_allowed=gpu_allowed, now=now, cache_dir=resolve_cache_dir())


def _is_exhaustive_multifile_audit(prompt: str) -> bool:
    if not isinstance(prompt, str) or not prompt.strip():
        return False
    if not _EXHAUSTIVE_AUDIT_RE.search(prompt):
        return False
    files_named = {f.lower() for f in _OFFER_CODE_FILE_RE.findall(prompt.replace("\\", "/"))}
    return len(files_named) >= 3


def _format_work_nudge(*, wave: str, zero_gpu_only: bool, reads_due: bool, draft_due: bool, tests_due: bool) -> str:
    if tests_due and not reads_due and not draft_due:
        return "[APPRENTICE NUDGE] Native test runs detected: offload via 0-GPU `apprentice_review(repo=..., focus='tests:<path>')`."
    r_hint = (
        "offload via 0-GPU `apprentice_read(mode='extract'|'outline'|'sieve')`"
        if zero_gpu_only
        else ("offload via Wave 0 `apprentice_read(mode='outline'|'extract'|'sieve')`" if wave == "0" else "offload via `apprentice_read`")
    )
    hints = (
        ([r_hint] if reads_due else [])
        + (["offload bounded drafts via `apprentice_draft`"] if draft_due else [])
        + (["offload test runs via 0-GPU `apprentice_review(focus='tests:<path>')`"] if tests_due else [])
    )
    kinds = [k for k, on in (("reads", reads_due), ("drafts", draft_due), ("tests", tests_due)) if on]
    return f"[APPRENTICE NUDGE] Wide native {'/'.join(kinds)} detected: {' and '.join(hints)}."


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
    extra_deny = [str(x) for x in (conf.get("model_denylist") or []) if isinstance(x, str)] + [t for t in os.environ.get("APPRENTICE_MODEL_DENYLIST", "").split(",") if t.strip()]
    extra_allow = [str(x) for x in (conf.get("model_allowlist") or []) if isinstance(x, str)] + [t for t in os.environ.get("APPRENTICE_MODEL_ALLOWLIST", "").split(",") if t.strip()]
    if "orchestrator" in low:
        return "orchestrator", clean
    if (deny_re := _token_boundary_re([*_DEFAULT_LIGHT_TOKENS, *extra_deny])) and deny_re.search(low):
        return "light", clean
    if (allow_re := _token_boundary_re([*_DEFAULT_MID_DEEP_TOKENS, *extra_allow])) and allow_re.search(low):
        return "mid_deep", clean
    return "unknown", clean


def _hook_state_path(conv_id: str) -> Path:
    base = resolve_cache_dir()
    d = base / "hook_state"
    if not is_symlink_or_junction(base) and not is_symlink_or_junction(d):
        d.mkdir(parents=True, exist_ok=True)
    return d / f"{_safe_conv_id(conv_id)}.json"


def _load_state(conv_id: str) -> dict[str, Any]:
    try:
        return read_json_dict(_hook_state_path(conv_id))
    except OSError:
        return {}


def _save_state(conv_id: str, data: dict[str, Any]) -> None:
    try:
        atomic_write_json(_hook_state_path(conv_id), data, indent=2)
    except OSError:
        pass


def _other_conv_session_ids(conv_id: str, now: float) -> set[str]:
    own = f"{_safe_conv_id(conv_id)}.json"
    out: set[str] = set()
    state_dir = resolve_cache_dir() / "hook_state"
    if is_symlink_or_junction(state_dir):
        return out
    try:
        with os.scandir(state_dir) as it:
            entries = [e for e in it if e.name != own and e.name.endswith(".json") and e.is_file(follow_symlinks=False)]
    except OSError:
        return out
    for e in entries:
        try:
            # Skip opening stale files (allow clock skew / synthetic now_override by also reading if mtime > now)
            st_mtime = e.stat(follow_symlinks=False).st_mtime
            if (now - st_mtime) > 86400.0 and st_mtime <= now:
                continue
        except OSError:
            continue
        obj = read_json_dict(Path(e.path))
        if obj and (now - _safe_float(obj.get("updated_at"), 0.0)) <= 86400.0:
            out.update(s for s in (obj.get("session_ids") or []) if isinstance(s, str))
    return out


def _compact_hint_msg(eff_ctx: int, *, committed: bool, prev_advised: int) -> tuple[str | None, int]:
    if eff_ctx <= 0:
        return None, prev_advised
    k_tok = eff_ctx // 1000
    if committed and eff_ctx >= COMPACT_COMMIT_CTX_FLOOR and eff_ctx >= (prev_advised + COMPACT_COMMIT_MIN_DELTA):
        return (
            f"[APPRENTICE COMPACT HINT] Context at ~{k_tok}K tok after commit — run `/compact` before pausing to avoid a ~{k_tok}K cold-cache re-ingest.",
            eff_ctx,
        )
    if eff_ctx >= COMPACT_CEILING_CTX_FLOOR and eff_ctx >= (prev_advised + COMPACT_CEILING_MIN_DELTA):
        return (
            f"[APPRENTICE COMPACT HINT] Context at ~{k_tok}K tok — consider `/compact` at the next milestone to avoid a ~{k_tok}K cold-cache re-ingest.",
            eff_ctx,
        )
    return None, prev_advised


def _single_chunk_hint_kb(prof: Any) -> int:
    from .backends import get_effective_slots
    from .planner import compute_context_budgets, compute_effective_chunk_cap

    _max_out, in_budget, _margin = compute_context_budgets(prof, deep=False)
    eff_slots = max(1, get_effective_slots(prof, deep=False))
    cap_tok = compute_effective_chunk_cap(prof, input_budget=max(768, in_budget - 128), deep=False, multi_slot=(eff_slots > 1))
    bpt = max(2.2, min(4.5, float(getattr(prof, "bytes_per_token", 2.8) or 2.8)))
    return max(4, min(128, int((cap_tok * bpt * 0.85) / 1024.0)))


def _build_routing_hint(prof: Any | None, *, wave: str | None = None) -> str:
    from .capabilities import build_tier_routing_hint

    cur = get_active_wave() if wave is None else wave
    if cur == "0" or prof is None:
        return build_tier_routing_hint(wave=cur, tier="0-GPU", kb=0, eff_slots=0)
    from .backends import get_effective_slots

    kb, eff_slots = _single_chunk_hint_kb(prof), max(1, get_effective_slots(prof, deep=False))
    return build_tier_routing_hint(wave=cur, tier=prof.tier, kb=kb, eff_slots=eff_slots, vram_regime=prof.vram_regime)


def _build_compaction_recap(prof: Any | None, *, wave: str) -> str:
    base = _build_routing_hint(prof, wave=wave)
    if wave == "0" or prof is None or prof.state != "ONLINE_READY" or prof.vram_regime == "degraded_offload":
        return base
    from .capabilities import build_inline_contract

    tools = build_inline_contract(wave=wave, tier=prof.tier, vram_regime=prof.vram_regime).get("tools") or {}
    sigs = " | ".join(f"{k}: {v}" for k, v in tools.items() if k != "apprentice_runtime")
    return f"{base}\n[CONTRACT RECAP] {sigs} | collect: apprentice_runtime(action='collect')"


def _sync_session_control(prev: dict[str, Any], bound_sids: list[str], *, gpu_gate: str) -> tuple[bool, bool, bool, bool, float]:
    enabled = bool(prev.get("enabled", True))
    default_gpu = (gpu_gate == "auto")
    gpu_enabled = bool(prev.get("gpu_enabled", default_gpu)) if "gpu_enabled" in prev else (bool(prev.get("enabled")) if "enabled" in prev else default_gpu)
    forced, declined, ctrl_ts = bool(prev.get("forced", False)), bool(prev.get("declined", False)), _safe_float(prev.get("control_updated_at"), 0.0)
    for sid in bound_sids:
        sc = get_session_control(sid)
        sc_ts = _safe_float(sc.get("updated_at"), 0.0)
        if sc and sc_ts > ctrl_ts:
            ctrl_ts = sc_ts
            if "enabled" in sc:
                enabled = bool(sc["enabled"])
            if "gpu_enabled" in sc:
                gpu_enabled = bool(sc["gpu_enabled"])
            elif "enabled" in sc:
                gpu_enabled = bool(sc["enabled"])
            if "forced" in sc:
                forced = bool(sc["forced"])
            if "declined" in sc:
                declined = bool(sc["declined"])
    if gpu_gate == "off":
        gpu_enabled = False
    return enabled, gpu_enabled, forced, declined, ctrl_ts


def _should_offer_apprentice(prompt: str, delta: dict[str, Any]) -> bool:
    if delta["wide_read_paths"] or delta["scratch_drafts"] or len(delta["code_edits"]) >= 2:
        return True
    p = (prompt or "").strip()
    if _QUICK_LOOKUP_RE.search(p):
        return False
    if _OFFER_WORK_RE.search(p) or (_OFFER_CODE_FILE_RE.search(p) and _OFFER_CODE_VERB_RE.search(p)):
        return True
    return len(_OFFER_PATH_RE.sub("", p).strip()) >= 140


def _filter_owned_jobs(
    jobs: list[dict[str, Any]], *, session_ids: set[str] | None, job_ids: set[str] | None,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for j in jobs:
        sid = j.get("session_id")
        if sid and (job_ids is not None or session_ids is not None):
            if (job_ids is not None and j.get("job_id") not in job_ids) or (job_ids is None and (not session_ids or sid not in session_ids)):
                continue
        out.append(j)
    return out


def _update_read_tracking(prev: dict[str, Any], delta: dict[str, Any]) -> tuple[set[str], int, int, int]:
    prev_mapped = prev.get("mapped_files") if isinstance(prev.get("mapped_files"), list) else []
    mapped_files = {str(x) for x in prev_mapped if isinstance(x, str)} | set(delta["mapped_files"])
    new_wide = sum(1 for fp in delta["wide_read_paths"] if not any(fp.replace("\\", "/") == m or fp.replace("\\", "/").endswith("/" + m.lstrip("/")) for m in mapped_files))
    missed_reads = 0 if delta["apprentice_used"] else _safe_int(prev.get("missed_reads"), 0) + new_wide
    ignored_nudges = 0 if delta["apprentice_used"] else _safe_int(prev.get("ignored_nudges"), 0)
    inv_nudge = 999 if prev.get("invocations_since_nudge") is None else _safe_int(prev.get("invocations_since_nudge"), 0) + 1
    return mapped_files, missed_reads, ignored_nudges, inv_nudge


def _partition_done_jobs(prev: dict[str, Any], live_jobs: list[dict[str, Any]]) -> tuple[set[str], list[dict[str, Any]]]:
    live_ids = {j.get("job_id") for j in live_jobs if j.get("job_id")}
    prev_ann = prev.get("announced_done_jobs") if isinstance(prev.get("announced_done_jobs"), list) else []
    announced_done = {jid for jid in prev_ann if isinstance(jid, str) and jid in live_ids}
    newly_done = [j for j in live_jobs if j.get("status") in {"done", "error"} and j.get("job_id") not in announced_done]
    return announced_done, newly_done


def _ctx_window_state(prev: dict[str, Any], delta: dict[str, Any], *, compacted: bool) -> tuple[int, int]:
    if compacted:
        return 0, 0
    return (delta["latest_ctx_tokens"] or _safe_int(prev.get("last_ctx_tokens"), 0)), _safe_int(prev.get("compact_advised_at_ctx"), 0)


def _merge_cloud_usage(prev: dict[str, Any], delta: dict[str, Any]) -> dict[str, Any]:
    """Accumulate conversation-wide cloud token usage from transcript deltas (never wiped on compaction)."""
    p = prev.get("cloud_usage") if isinstance(prev.get("cloud_usage"), dict) else {}
    d = delta.get("cloud_usage") if isinstance(delta.get("cloud_usage"), dict) else {}
    p_think = p.get("thinking_tokens")
    d_think = d.get("thinking_tokens")
    has_p = isinstance(p_think, int) and not isinstance(p_think, bool)
    has_d = isinstance(d_think, int) and not isinstance(d_think, bool)
    merged_think = ((int(p_think) if has_p else 0) + (int(d_think) if has_d else 0)) if (has_p or has_d) else None
    return {
        "turns": max(0, _safe_int(p.get("turns"), 0)) + max(0, _safe_int(d.get("turns"), 0)),
        "input_tokens": max(0, _safe_int(p.get("input_tokens"), 0)) + max(0, _safe_int(d.get("input_tokens"), 0)),
        "cache_read_tokens": max(0, _safe_int(p.get("cache_read_tokens"), 0)) + max(0, _safe_int(d.get("cache_read_tokens"), 0)),
        "output_tokens": max(0, _safe_int(p.get("output_tokens"), 0)) + max(0, _safe_int(d.get("output_tokens"), 0)),
        "thinking_tokens": merged_think,
    }


def _update_pagination_state(
    prev: dict[str, Any], delta: dict[str, Any], *, inv_num: int | None
) -> tuple[int, int, bool]:
    """Track per-turn sequential `apprentice_read` counts; reset on new user turn."""
    d_calls = max(0, _safe_int(delta.get("apprentice_read_calls"), 0))
    d_rounds = max(0, _safe_int(delta.get("apprentice_read_rounds"), 0))
    if inv_num == 0 or bool(delta.get("user_input_seen")):
        return d_calls, d_rounds, False
    return (
        max(0, _safe_int(prev.get("turn_read_calls"), 0)) + d_calls,
        max(0, _safe_int(prev.get("turn_read_rounds"), 0)) + d_rounds,
        bool(prev.get("pagination_breaker_fired", False)),
    )


def _format_pagination_breaker(read_calls: int, *, zero_gpu: bool) -> str:
    if zero_gpu:
        return (
            f"[APPRENTICE PAGINATION BREAKER] {read_calls} sequential `apprentice_read` calls in one turn: "
            "STOP micro-paginating. Batch remaining symbols/paths into ONE `apprentice_read(files=[...], task='a b c')` call or use native `read_file` directly."
        )
    return (
        f"[APPRENTICE PAGINATION BREAKER] {read_calls} sequential `apprentice_read` calls in one turn: "
        "STOP paginating. Pack remaining reads into ONE `apprentice_read(tasks=[...])` or `files=[...]` call, or use native `read_file` directly."
    )


def _apply_host_tier_policy(
    *, host_tier: str, host_model: str, gpu_gate: str, gpu_enabled: bool,
    forced: bool, declined: bool, prev_gpu_enabled: bool, ctrl_ts: float,
    bound_sids: list[str], prev: dict[str, Any],
) -> tuple[bool, bool, float, dict[str, Any] | None, str | None]:
    """Apply host-tier GPU gating; returns (gpu_enabled, forced, ctrl_ts, early_state_extra, early_msg)."""
    if host_tier in {"light", "orchestrator"} and not forced:
        set_host_tier_gate(host_tier, gpu_allowed=False)
        if gpu_enabled:
            for sid in bound_sids:
                sc_w = set_session_control(sid, enabled=True, gpu_enabled=False, forced=False)
                ctrl_ts = max(ctrl_ts, float(sc_w.get("updated_at") or 0.0))
            if prev_gpu_enabled or bool(bound_sids):
                msg_p = (
                    f"[APPRENTICE GPU PAUSED — 0-GPU ACTIVE] Host switched to {host_tier} model ({host_model}). "
                    "Local GPU paused: do NOT call `apprentice_draft`, `mode='answer'`, or `focus='gpu'` (write new files natively); "
                    "0-GPU `extract`|`outline`|`sieve`|`slice` & CPU review (`focus=''`|`tests:<path>`) remain active "
                    "(call `apprentice_runtime(action='on', user_confirmed=True)` to override)."
                )
                return False, False, ctrl_ts, {"gpu_enabled": False, "forced": False, "offered": False, "state": None, "pending_notice": True}, msg_p
            if gpu_gate == "auto" and not prev.get("auto_light_warned"):
                msg_a = (
                    f"[APPRENTICE 0-GPU ONLY] Host is {host_tier} ({host_model}) under APPRENTICE_GPU_GATE=auto: "
                    "GPU tools disabled — do NOT call `apprentice_draft`, `mode='answer'`, or `focus='gpu'` (write new files natively); "
                    "use 0-GPU `apprentice_read(mode='extract'|'outline'|'sieve'|'slice')` and `apprentice_review(focus=''|'tests:<path>')`."
                )
                return False, False, ctrl_ts, {"gpu_enabled": False, "forced": False, "auto_light_warned": True, "state": None, "pending_notice": True}, msg_a
            return False, False, ctrl_ts, {"gpu_enabled": False, "forced": False, "state": None, "pending_notice": True}, None
    elif host_tier == "unknown" and gpu_gate == "auto" and not forced and not prev_gpu_enabled and ctrl_ts <= 0.0:
        set_host_tier_gate("unknown", gpu_allowed=False)
        gpu_enabled = False
    elif host_tier == "mid_deep" and gpu_gate != "off":
        set_host_tier_gate("mid_deep", gpu_allowed=True)
        if gpu_gate == "auto" and not gpu_enabled and not declined:
            gpu_enabled = True
            if bound_sids:
                sc_r = set_session_control(bound_sids[-1], enabled=True, gpu_enabled=True, forced=False)
                ctrl_ts = max(ctrl_ts, float(sc_r.get("updated_at") or 0.0))
    return gpu_enabled, forced, ctrl_ts, None, None


def _check_ask_gpu_rebind(
    *, prev: dict[str, Any], bound_sids: list[str], ctrl_ts: float, forced: bool,
) -> tuple[str | None, str | None]:
    """Detect MCP server restart after user GPU approval under gpu_gate=='ask'."""
    active_sid = bound_sids[-1]
    active_sc = get_session_control(active_sid)
    active_live_gpu = bool(active_sc.get("gpu_enabled", active_sc.get("enabled", False))) and (
        not isinstance(active_sc.get("pid"), int) or active_sc["pid"] <= 0 or is_pid_alive(int(active_sc["pid"]))
    )
    gpu_ctrls = [sc for sid in bound_sids if (sc := get_session_control(sid)) and bool(sc.get("gpu_enabled", sc.get("enabled", False)))]
    all_dead = bool(gpu_ctrls) and all(isinstance(sc.get("pid"), int) and sc["pid"] > 0 and not is_pid_alive(int(sc["pid"])) for sc in gpu_ctrls)
    if (not active_live_gpu) and (all_dead or not active_sc):
        rb_key = f"{active_sid}:{ctrl_ts}"
        rebind_msg = None
        if str(prev.get("rebind_notified_key") or "") != rb_key:
            args_s = '{"action":"on","user_confirmed":true}' if forced else '{"action":"on"}'
            rebind_msg = f'[APPRENTICE GPU REBIND] MCP server restarted after user GPU approval. Call `call_mcp_tool(ServerName="apprentice_sidecar", ToolName="apprentice_runtime", Arguments={args_s})` once to restore GPU (0 ask-first).'
        return rb_key, rebind_msg
    return None, None


def _evaluate_zero_gpu_turn(
    *, conv_id: str, dialect: str, prev: dict[str, Any], delta: dict[str, Any],
    norm: dict[str, Any], bound_sids: list[str], owned_jids: list[str],
    tr_path: str, host_tier: str, host_model: str, gpu_gate: str,
    offered: bool, declined: bool, compacted: bool, wave: str, now: float,
    turn_read_calls: int = 0, pagination_breaker_fired: bool = False,
    prewarm_msg: str | None = None, prewarmed_files: dict[str, int] | None = None,
    base_fn: Any,
) -> dict[str, Any]:
    mapped_files, missed_reads, ignored_nudges, inv_nudge = _update_read_tracking(prev, delta)
    used_any = bool(prev.get("used_any", False)) or bool(delta["apprentice_used"]) or bool(mapped_files)
    live_jobs = read_live_active_jobs(now=now, session_ids=set(bound_sids) if bound_sids else None, job_ids=set(owned_jids) if tr_path else None) if is_wave_enabled("2", wave=wave) else []
    announced_done, newly_done = _partition_done_jobs(prev, live_jobs)
    msg = None
    if compacted and used_any:
        msg = f"[COMPACTION RE-SYNC] {_build_routing_hint(None, wave='0')}"
    elif newly_done:
        done_txt = ", ".join(f"{j['job_id']} ({j['kind']}:{j['status']})" for j in newly_done[:4])
        msg = f"[APPRENTICE READY] Uncollected sprint job(s) finished: {done_txt}. Call `apprentice_runtime(action='collect')` to retrieve."
        announced_done.update(j["job_id"] for j in newly_done if j.get("job_id"))
    elif not pagination_breaker_fired and turn_read_calls >= PAGINATION_BREAKER_THRESHOLD:
        msg = _format_pagination_breaker(turn_read_calls, zero_gpu=True)
        pagination_breaker_fired = True
    elif host_tier == "mid_deep" and not offered and not declined and wave != "0" and gpu_gate == "ask" and _should_offer_apprentice(norm["prompt"], delta):
        offered = True
        msg = (
            f'[APPRENTICE 0-GPU ACTIVE | GPU OFF] Mid-Deep host ({host_model}): 0-GPU `apprentice_read`/`apprentice_review` are LIVE now (0 ask-first). '
            'Stay 0-GPU/native for <4KB files & exact lookups; ask once `"Engage local GPU?"` only for multi-file >=4KB conceptual synthesis, '
            'large code-diff critic (`focus="gpu"`), or >=4KB-grounded `apprentice_draft`, then call '
            '`call_mcp_tool(ServerName="apprentice_sidecar", ToolName="apprentice_runtime", Arguments={"action":"on"})` directly (skip SKILL.md/*.json).'
        )
    eff_ctx_0, prev_adv_0 = _ctx_window_state(prev, delta, compacted=compacted)
    new_adv_0 = prev_adv_0
    missed_tests_0 = 0 if delta["test_review_used"] else _safe_int(prev.get("missed_tests"), 0) + int(delta.get("native_test_runs") or 0)
    tests_due_0 = missed_tests_0 >= NATIVE_TEST_NUDGE_THRESHOLD
    if msg is None:
        if inv_nudge >= NUDGE_BASE_COOLDOWN * (2 ** min(ignored_nudges, 2)) and (missed_reads >= 3 or tests_due_0):
            msg = _format_work_nudge(wave=wave, zero_gpu_only=True, reads_due=(missed_reads >= 3), draft_due=False, tests_due=tests_due_0)
            missed_reads = missed_tests_0 = 0
            ignored_nudges += 1
            inv_nudge = 0
        else:
            c_msg, new_adv_0 = _compact_hint_msg(eff_ctx_0, committed=bool(delta["committed"]), prev_advised=prev_adv_0)
            if c_msg:
                msg = c_msg
    _save_state(
        conv_id,
        base_fn(
            offered=offered, used_any=used_any, state=None, pending_notice=True,
            missed_reads=missed_reads, missed_tests=missed_tests_0, ignored_nudges=ignored_nudges,
            invocations_since_nudge=inv_nudge, last_ctx_tokens=eff_ctx_0, compact_advised_at_ctx=new_adv_0,
            pagination_breaker_fired=pagination_breaker_fired,
            prewarmed_files=prewarmed_files,
            mapped_files=sorted(mapped_files)[-32:], announced_done_jobs=sorted(announced_done)[-32:],
        ),
    )
    if prewarm_msg:
        msg = f"{msg}\n{prewarm_msg}" if msg else prewarm_msg
    sh_msg, sh_umd = _pop_shadow_alert_if_any(conv_id, now=now)
    if sh_msg:
        msg = f"{msg}\n{sh_msg}" if msg else sh_msg
    return _format_hook_output(dialect, msg=msg, user_markdown=sh_umd)


def _probe_active_backend(
    *, wave: str, api_url: str | None, now: float,
    first_or_pending: bool, compacted: bool, newly_done: list[dict[str, Any]],
    runtime_used: bool, step_due: bool, cur_step: int | None, inv_since: int,
    idle_elapsed: bool,
) -> tuple[Any | None, dict[str, Any]]:
    """Probe or retrieve cached backend profile for Wave 1+ hook notices."""
    prof: Any | None = None
    if wave != "0":
        cache_dir = resolve_cache_dir()
        discover_is_patched = (discover_backend is not _default_discover_backend)
        can_use_backend_cache = (
            not discover_is_patched
            and not first_or_pending
            and not compacted
            and not newly_done
            and not runtime_used
            and not step_due
            and not ((cur_step is None) and inv_since >= 25)
            and not idle_elapsed
        )
        if can_use_backend_cache:
            prof = load_backend_probe_cache(cache_dir=cache_dir, api_url=api_url, now=now)
        if prof is None:
            prof = discover_backend(api_url=api_url, timeout_s=0.25)
            if not discover_is_patched and prof is not None:
                save_backend_probe_cache(cache_dir=cache_dir, api_url=api_url, now=now, prof=prof)
    if prof is None:
        return None, wave0_profile_dict("0")
    if isinstance(prof, CachedBackendProfile):
        return prof, prof.to_dict(wave=wave)
    from dataclasses import asdict
    return prof, {**asdict(prof), "wave": wave}


def _pop_shadow_alert_if_any(conv_id: str, *, now: float) -> tuple[str | None, str | None]:
    cdir = resolve_cache_dir()
    if not os.path.exists(os.path.join(str(cdir), "shadow_critic", f"{_safe_conv_id(conv_id)}.alert.json")):
        return None, None
    from .shadow_critic import pop_shadow_critic_alert

    return pop_shadow_critic_alert(conv_id, cache_dir=cdir, now=now)


def _filter_shadow_clean_code_files(conv_id: str, code_files: set[str]) -> set[str]:
    if not code_files:
        return code_files
    cdir = resolve_cache_dir()
    if not os.path.exists(os.path.join(str(cdir), "shadow_critic", f"{_safe_conv_id(conv_id)}.state.json")):
        return code_files
    from .shadow_critic import get_shadow_clean_paths

    clean = get_shadow_clean_paths(conv_id, cache_dir=cdir)
    if not clean:
        return code_files
    return {fp for fp in code_files if fp not in clean and fp.replace("\\", "/") not in clean}


def _maybe_build_turn0_prewarm(
    payload: dict[str, Any], norm: dict[str, Any], prev: dict[str, Any], delta: dict[str, Any], *, compacted: bool, host_tier: str = "unknown",
) -> tuple[str | None, dict[str, int]]:
    prev_pw = {} if compacted else (prev.get("prewarmed_files") if isinstance(prev.get("prewarmed_files"), dict) else {})
    is_turn0 = (norm.get("inv_num") == 0) or (norm.get("dialect") == "claude" and norm.get("event") == "PrePrompt")
    if not is_turn0 or os.environ.get("APPRENTICE_TURN0_PREWARM", "on").strip().lower() in {"0", "false", "off", "no"}:
        return None, dict(prev_pw)
    prompt = str(norm.get("prompt") or "")
    from ._hook_state import has_turn0_prewarm_signal

    if not has_turn0_prewarm_signal(prompt) or _is_exhaustive_multifile_audit(prompt):
        return None, dict(prev_pw)
    from .hook_fastpath import extract_workspace_candidates
    from .turn0_prewarm import build_turn0_prewarm

    prev_mapped = prev.get("mapped_files") if isinstance(prev.get("mapped_files"), list) else []
    mapped = {str(x) for x in prev_mapped if isinstance(x, str)} | set(delta.get("mapped_files") or [])
    ws_paths = [p for p in extract_workspace_candidates(payload) if p]
    cwd = str(payload.get("cwd") or "").strip()
    pw_msg, updated_pw, _meta = build_turn0_prewarm(
        prompt, workspace_paths=ws_paths, cwd=cwd, prev_prewarmed=prev_pw, mapped_files=mapped, host_tier=host_tier,
    )
    return pw_msg, updated_pw


def _update_unreviewed_code_files(prev: dict[str, Any], delta: dict[str, Any], *, wave: str) -> set[str]:
    raw_prev_cf = prev.get("unreviewed_code_files") if isinstance(prev.get("unreviewed_code_files"), list) else []
    prev_cf = (
        set()
        if (delta["code_review_all"] or delta["committed"] or not is_wave_enabled("3A", wave=wave))
        else {str(x) for x in raw_prev_cf if isinstance(x, str)}
    )
    if delta.get("code_review_file_specs"):
        prev_cf = {fp for fp in prev_cf if not any(_matches_path_ref(fp, rf, repo=rp) for rp, rf in delta["code_review_file_specs"])}
    elif delta["code_review_files"]:
        prev_cf = {fp for fp in prev_cf if not any(_matches_path_ref(fp, rf) for rf in delta["code_review_files"])}
    pending_edits = delta.get("pending_code_edits", delta["code_edits"])
    return prev_cf | (set(pending_edits) if is_wave_enabled("3A", wave=wave) else set())


def evaluate_hook_event(payload: dict[str, Any], *, api_url: str | None = None, now_override: float | None = None) -> dict[str, Any]:
    """Evaluate SessionStart, PreInvocation/UserPromptSubmit, PreToolUse, PostToolUse, or extension events."""
    if not payload:
        return {}
    fast_ptu = try_fast_pretooluse(payload)
    if fast_ptu is not None:
        return fast_ptu
    fast_ext = try_fast_extension_or_unknown(payload)
    if fast_ext is not None:
        return fast_ext
    norm = _normalize_hook_payload(payload)
    dialect, event, conv_id = norm["dialect"], norm["event"], norm["conv_id"]
    if event == "PostToolUse":
        from .post_tool_sieve import evaluate_post_tool_use

        return evaluate_post_tool_use(payload, dialect=dialect)

    prev, now = _load_state(conv_id), (now_override if now_override is not None else time.time())
    if event == "SessionStart":
        _save_state(conv_id, build_session_start_state(prev, now=now))
        return {}

    prev_started = _safe_float(prev.get("session_started_at"), 0.0)
    started_at = prev_started if prev_started > 0.0 else now
    last_reported_ts, tr_path = _safe_float(prev.get("last_reported_ts"), 0.0), norm["tr_path"]
    delta = scan_transcript_delta(tr_path, _safe_int(prev.get("transcript_offset"), 0))
    prev_sids = prev.get("session_ids") if isinstance(prev.get("session_ids"), list) else []
    prev_jids = prev.get("owned_job_ids") if isinstance(prev.get("owned_job_ids"), list) else []
    bound_sids = _merge_recent_ids(prev_sids, delta["session_ids"], 8)
    owned_jids = _merge_recent_ids(prev_jids, delta["owned_job_ids"], 64)
    raw_model = (
        norm["model_raw"]
        if (norm["model_raw"] and norm["model_raw"].lower() != "auto")
        else (delta["latest_host_model"] or str(prev.get("host_model") or "") or os.environ.get("APPRENTICE_HOST_MODEL", "").strip())
    )
    host_tier, host_model = classify_host_model(raw_model)
    gpu_gate = resolve_gpu_gate()
    enabled, gpu_enabled, forced, declined, ctrl_ts = _sync_session_control(prev, bound_sids, gpu_gate=gpu_gate)
    offered, compacted, wave = bool(prev.get("offered", False)), delta["compacted"] or bool(prev.get("pending_compaction")), get_active_wave()
    prev_gpu_enabled = bool(prev.get("gpu_enabled", False))
    cloud_usage = _merge_cloud_usage(prev, delta)
    turn_read_calls, turn_read_rounds, pag_fired = _update_pagination_state(prev, delta, inv_num=norm.get("inv_num"))

    def _base(**extra: Any) -> dict[str, Any]:
        return {
            **prev, "session_started_at": started_at, "last_reported_ts": last_reported_ts,
            "enabled": enabled, "gpu_enabled": gpu_enabled, "forced": forced, "declined": declined,
            "offered": offered, "control_updated_at": ctrl_ts, "host_model": host_model,
            "host_tier": host_tier, "pending_compaction": False, "session_ids": bound_sids,
            "owned_job_ids": owned_jids, "transcript_offset": delta["new_offset"], "updated_at": now,
            "cloud_usage": cloud_usage, "turn_read_calls": turn_read_calls,
            "turn_read_rounds": turn_read_rounds, "pagination_breaker_fired": pag_fired,
            **extra,
        }

    if not enabled:
        _save_state(conv_id, _base(gpu_enabled=False, state=None, pending_notice=True))
        return {}

    prewarm_msg, prewarmed_files = _maybe_build_turn0_prewarm(payload, norm, prev, delta, compacted=compacted, host_tier=host_tier)

    gpu_enabled, forced, ctrl_ts, early_extra, early_msg = _apply_host_tier_policy(
        host_tier=host_tier, host_model=host_model, gpu_gate=gpu_gate, gpu_enabled=gpu_enabled,
        forced=forced, declined=declined, prev_gpu_enabled=prev_gpu_enabled, ctrl_ts=ctrl_ts,
        bound_sids=bound_sids, prev=prev,
    )
    if early_extra is not None:
        _save_state(conv_id, _base(prewarmed_files=prewarmed_files, **early_extra))
        merged_early = f"{early_msg}\n{prewarm_msg}" if (early_msg and prewarm_msg) else (early_msg or prewarm_msg)
        return _format_hook_output(dialect, msg=merged_early) if merged_early else {}

    if gpu_enabled and gpu_gate == "ask" and bound_sids:
        rb_key, rebind_msg = _check_ask_gpu_rebind(prev=prev, bound_sids=bound_sids, ctrl_ts=ctrl_ts, forced=forced)
        if rb_key is not None:
            _save_state(conv_id, _base(state=None, pending_notice=True, rebind_notified_key=rb_key))
            return _format_hook_output(dialect, msg=rebind_msg)

    if not (gpu_enabled or (wave == "0" and ctrl_ts > 0.0 and enabled)):
        return _evaluate_zero_gpu_turn(
            conv_id=conv_id, dialect=dialect, prev=prev, delta=delta, norm=norm,
            bound_sids=bound_sids, owned_jids=owned_jids, tr_path=tr_path,
            host_tier=host_tier, host_model=host_model, gpu_gate=gpu_gate,
            offered=offered, declined=declined, compacted=compacted, wave=wave,
            now=now, turn_read_calls=turn_read_calls, pagination_breaker_fired=pag_fired,
            prewarm_msg=prewarm_msg, prewarmed_files=prewarmed_files,
            base_fn=_base,
        )

    # Always check live sprint jobs first (os.scandir, never TTL-cached) so ready_jobs is never missed.
    all_live_jobs = read_live_active_jobs(now=now) if is_wave_enabled("2", wave=wave) else []
    live_jobs = _filter_owned_jobs(all_live_jobs, session_ids=set(bound_sids) if bound_sids else None, job_ids=set(owned_jids) if tr_path else None)
    announced_done, newly_done = _partition_done_jobs(prev, live_jobs)

    first_or_pending = (not prev.get("state")) or bool(prev.get("pending_notice"))
    cur_step = norm["cur_step"]
    raw_last_step = prev.get("last_notified_step")
    last_step = _safe_int(raw_last_step, -1) if raw_last_step is not None else None
    if last_step == -1 and raw_last_step != -1:
        last_step = None
    last_notified_at = _safe_float(prev.get("last_notified_at"), 0.0)
    inv_since = _safe_int(prev.get("invocations_since_notice"), 0) + 1
    step_due = cur_step is not None and last_step is not None and (int(cur_step) - int(last_step)) >= STEP_CADENCE
    idle_elapsed = (last_notified_at > 0.0) and ((now - last_notified_at) >= IDLE_RENOTIFY_S)

    prof, p_dict = _probe_active_backend(
        wave=wave, api_url=api_url, now=now, first_or_pending=first_or_pending,
        compacted=compacted, newly_done=newly_done, runtime_used=bool(delta.get("runtime_used")),
        step_due=step_due, cur_step=cur_step, inv_since=inv_since, idle_elapsed=idle_elapsed,
    )
    state_ready = (prof is None) or (prof.state == "ONLINE_READY")
    degraded = bool(prof is not None and prof.vram_regime == "degraded_offload")

    metrics_pair: tuple[dict[str, Any], dict[str, Any] | None] | None = None

    def _get_metrics() -> tuple[dict[str, Any], dict[str, Any] | None]:
        nonlocal metrics_pair
        if metrics_pair is None:
            sid_kw = (
                {"session_ids": set(bound_sids)}
                if bound_sids
                else {"exclude_session_ids": _other_conv_session_ids(conv_id, now)}
            )
            metrics_pair = summarize_goal_metrics_cached(
                started_at=started_at, last_reported_ts=last_reported_ts, now=now,
                cache_dir=resolve_cache_dir(), **sid_kw,
            )
        return metrics_pair

    def _get_ledger_line() -> str:
        s_m, d_m = _get_metrics()
        return _format_conversation_ledger(p_dict, s_m, d_m, cloud_usage=cloud_usage)

    mapped_files, missed_reads, ignored_nudges, inv_nudge = _update_read_tracking(prev, delta)
    eff_tier = prof.tier if (prof is not None and prof.state == "ONLINE_READY") else "0-GPU"
    eff_vram = prof.vram_regime if prof is not None else "full_vram"
    prev_missed_drafts = _safe_int(prev.get("missed_drafts"), 0)
    if delta["draft_used"] or (prev_missed_drafts == 0 and delta["scratch_drafts"] == 0):
        missed_drafts = 0
    else:
        from .capabilities import check_allowed

        can_draft = check_allowed("draft.bounded", tier=eff_tier, wave=wave, vram_regime=eff_vram)[0]
        missed_drafts = 0 if not can_draft else prev_missed_drafts + delta["scratch_drafts"]
    missed_tests = 0 if delta["test_review_used"] else _safe_int(prev.get("missed_tests"), 0) + int(delta.get("native_test_runs") or 0)
    code_files = _filter_shadow_clean_code_files(conv_id, _update_unreviewed_code_files(prev, delta, wave=wave))

    prev_slots = prev.get("slots")
    slots_changed = prof is not None and prev_slots is not None and _safe_int(prev_slots, -1) != int(prof.max_slots)
    cap_changed = bool(prev.get("state")) and prev_gpu_enabled and (
        (prev.get("state"), prev.get("model_id"), prev.get("tier"), prev.get("ctx"))
        != (p_dict["state"], p_dict["model_id"], p_dict["tier"], p_dict["context_length"])
        or slots_changed
        or ((prev.get("vram_regime") or "full_vram") != eff_vram)
    )
    just_delivered_on = bool(delta.get("on_contract_seen")) and first_or_pending and state_ready and not compacted and not cap_changed and not newly_done
    time_due = False
    if idle_elapsed:
        if delta["apprentice_used"]:
            time_due = True
        else:
            _, delta_metrics = _get_metrics()
            time_due = bool((delta_metrics or {}).get("calls", 0) > 0)
    drift_due = (step_due or ((cur_step is None) and inv_since >= 25) or time_due) if state_ready else False

    cooldown_inv = NUDGE_BASE_COOLDOWN * (2 ** min(ignored_nudges, 2))
    nudged_count = 0 if not code_files else min(_safe_int(prev.get("second_eyes_nudged_count"), 0), len(code_files))
    new_unreviewed = max(0, len(code_files) - nudged_count)
    se_max_files = SECOND_EYES_MAX_BATCH_FILES
    can_se = False
    if code_files and is_wave_enabled("3A", wave=wave) and not degraded and prof is not None:
        from .capabilities import get_tier_profile

        se_spec = get_tier_profile(prof.tier)
        if se_spec is not None:
            if is_wave_enabled("4", wave=wave) and se_spec.review_max_gpu_files:
                se_max_files = int(se_spec.review_max_gpu_files)
            can_se = bool(se_spec.allow_second_eyes_nudge)
    se_force = can_se and ((bool(delta["precommit_seen"]) and len(code_files) >= 1) or (len(code_files) > se_max_files and new_unreviewed >= 1))
    second_eyes_due = can_se and ((len(code_files) >= 2 and new_unreviewed >= 2) or se_force)
    second_eyes_urgent = se_force or (second_eyes_due and ((dialect != "agy") or not delta["code_edits"]) and new_unreviewed >= SECOND_EYES_IMMEDIATE_FILES)
    draft_due = False  # Disabled: empirical A/B proved 30-80L draft delegation adds cloud round-trips (+47-72% WTok5x).
    tests_due = missed_tests >= NATIVE_TEST_NUDGE_THRESHOLD
    exhaustive_now = bool(first_or_pending and wave != "0" and _is_exhaustive_multifile_audit(norm.get("prompt") or ""))
    exhaustive_audit = exhaustive_now or (bool(prev.get("exhaustive_audit")) and not delta["apprentice_used"])
    reads_nudge_due = (missed_reads >= 3) and (not exhaustive_audit)
    nudge_candidate = state_ready and not degraded and ((inv_nudge >= cooldown_inv and (reads_nudge_due or draft_due or tests_due or second_eyes_due)) or second_eyes_urgent)
    if nudge_candidate:
        gpu_busy = any(j.get("status") in {"queued", "running"} for j in all_live_jobs)
        if not gpu_busy:
            sess_metrics, _ = _get_metrics()
            gpu_busy = bool(sess_metrics.get("recent_failure"))
        nudge_due = not gpu_busy
    else:
        nudge_due = False

    eff_ctx, prev_adv = _ctx_window_state(prev, delta, compacted=compacted)
    new_adv = prev_adv
    compact_msg, cand_adv = (None, prev_adv) if compacted else _compact_hint_msg(eff_ctx, committed=bool(delta["committed"]), prev_advised=prev_adv)
    par_inv = 999 if prev.get("invocations_since_parallel_hint") is None else _safe_int(prev.get("invocations_since_parallel_hint"), 0) + 1
    can_parallel = state_ready and (not degraded) and is_wave_enabled("3A", wave=wave) and (prof is not None and int(prof.max_slots) >= 2)
    parallel_due = can_parallel and int(delta.get("serial_multi_reads") or 0) >= 1 and par_inv >= 10
    research_sub_due = can_parallel and int(delta.get("local_research_subagents") or 0) >= 1 and par_inv >= 10

    pagination_due = (not pag_fired) and (turn_read_rounds >= PAGINATION_BREAKER_THRESHOLD) and (not parallel_due)
    out_msg: str | None = None
    out_user_md: str | None = None
    if just_delivered_on:
        last_notified_at, last_reported_ts, inv_since = now, now, 0
        if cur_step is not None:
            last_step = int(cur_step)
    elif first_or_pending or cap_changed or compacted or newly_done or pagination_due or drift_due or nudge_due:
        job_sfx = (" | Uncollected sprint jobs: " + ", ".join(f"{j['job_id']} ({j['kind']}:{j['status']})" for j in live_jobs[:4])) if live_jobs else ""
        emitted_notice = emitted_conv_ledger = False
        if not state_ready and prof is not None:
            out_msg, emitted_notice = f"APPRENTICE={prof.state} ({prof.backend} at {prof.api_url}). Wave 0 0-GPU tools remain active; start/load model for GPU waves.", True
        elif compacted:
            out_user_md = f"APPRENTICE={_get_ledger_line()}{job_sfx}"
            out_msg, emitted_notice, emitted_conv_ledger = f"[COMPACTION RE-SYNC] {_build_compaction_recap(prof, wave=wave)}{job_sfx}", True, True
        elif first_or_pending or cap_changed:
            ex_sfx = (
                " [EXHAUSTIVE AUDIT: use native `read_file` directly — do not run exploratory `apprentice_read` first.]"
                if exhaustive_now
                else ""
            )
            out_user_md = f"APPRENTICE={_get_ledger_line()}{job_sfx}"
            out_msg, emitted_notice, emitted_conv_ledger = f"{_build_routing_hint(prof, wave=wave)}{ex_sfx}{job_sfx}", True, True
        elif newly_done:
            done_txt = ", ".join(f"{j['job_id']} ({j['kind']}:{j['status']})" for j in newly_done[:4])
            emitted_notice = emitted_conv_ledger = drift_due
            out_user_md = f"APPRENTICE={_get_ledger_line()}" if drift_due else None
            out_msg = f"[APPRENTICE READY] Uncollected sprint job(s) finished: {done_txt}. Call `apprentice_runtime(action='collect')` to retrieve."
        elif pagination_due:
            emitted_notice = emitted_conv_ledger = drift_due
            out_user_md = f"APPRENTICE={_get_ledger_line()}{job_sfx}" if drift_due else None
            out_msg = _format_pagination_breaker(turn_read_calls, zero_gpu=False)
            pag_fired = True
        elif nudge_due and not drift_due:
            if second_eyes_due:
                split_sfx = f" (split into <={se_max_files}-file batches via `files=[...]`)" if len(code_files) > se_max_files else ""
                out_msg = f"[APPRENTICE SECOND-EYES] {len(code_files)} modified code file(s) with 0 reviews. Launch `apprentice_review(repo=..., focus='gpu', async_job=True)` while finishing tests/edits{split_sfx}."
                nudged_count = len(code_files)
                if not second_eyes_urgent:
                    ignored_nudges += 1
                    inv_nudge = 0
            else:
                out_msg = _format_work_nudge(wave=wave, zero_gpu_only=False, reads_due=reads_nudge_due, draft_due=draft_due, tests_due=tests_due)
                missed_reads = missed_drafts = missed_tests = 0
                ignored_nudges += 1
                inv_nudge = 0
        else:
            # Routine drift_due: emit ledger via user_markdown only (0 model tokens unless uncollected jobs exist).
            out_user_md = f"APPRENTICE={_get_ledger_line()}{job_sfx}"
            out_msg = f"[APPRENTICE JOBS]{job_sfx}" if job_sfx else None
            emitted_notice = emitted_conv_ledger = True
        if state_ready and newly_done:
            announced_done.update(j["job_id"] for j in newly_done if j.get("job_id"))
        if emitted_notice:
            last_notified_at, inv_since = now, 0
            if cur_step is not None:
                last_step = int(cur_step)
        if emitted_conv_ledger:
            last_reported_ts = now
    elif compact_msg:
        out_msg = compact_msg
        new_adv = cand_adv
    elif parallel_due:
        eff_slots = max(2, int(prof.max_slots if prof is not None else 2))
        slot_phrase = "both GPU slots" if eff_slots == 2 else f"all {eff_slots} GPU slots"
        out_msg = f"[APPRENTICE PARALLEL HINT] 2+ separate `apprentice_read` calls in one turn serialize on the host MCP client — pack them into one `apprentice_read(tasks=[...])` call (or `async_job=True`) to use {slot_phrase} concurrently."
        par_inv = 0
    elif research_sub_due:
        eff_slots = max(2, int(prof.max_slots if prof is not None else 2))
        tier_lbl = prof.tier if prof is not None else "M/L"
        out_msg = f"[APPRENTICE RESEARCH HINT] Local-codebase `research` subagent detected while {eff_slots}-slot Tier {tier_lbl} GPU is ONLINE_READY — for known local files, pack 2-{min(4, eff_slots + 1)} sub-tasks into `apprentice_read(tasks=[...], async_job=True)` (keep cloud subagents for web search, blind discovery, or >8-file synthesis)."
        par_inv = 0

    if prewarm_msg:
        out_msg = f"{out_msg}\n{prewarm_msg}" if out_msg else prewarm_msg
    _save_state(
        conv_id,
        _base(
            state=p_dict["state"], model_id=p_dict["model_id"], tier=p_dict["tier"], ctx=p_dict["context_length"],
            slots=(prof.max_slots if prof is not None else 0), vram_regime=eff_vram, pending_notice=False,
            last_notified_at=last_notified_at, last_notified_step=last_step, invocations_since_notice=inv_since,
            invocations_since_nudge=inv_nudge, missed_reads=missed_reads, missed_drafts=missed_drafts,
            missed_tests=missed_tests, ignored_nudges=ignored_nudges, last_ctx_tokens=eff_ctx,
            compact_advised_at_ctx=new_adv, invocations_since_parallel_hint=par_inv,
            second_eyes_nudged_count=nudged_count, pagination_breaker_fired=pag_fired, exhaustive_audit=exhaustive_audit,
            prewarmed_files=prewarmed_files,
            unreviewed_code_files=sorted(code_files)[-32:],
            mapped_files=sorted(mapped_files)[-32:], announced_done_jobs=sorted(announced_done)[-32:],
        ),
    )
    sh_msg, sh_umd = _pop_shadow_alert_if_any(conv_id, now=now)
    if sh_msg:
        out_msg = f"{out_msg}\n{sh_msg}" if out_msg else sh_msg
    if sh_umd:
        out_user_md = f"{out_user_md}\n{sh_umd}" if out_user_md else sh_umd
    return _format_hook_output(dialect, msg=out_msg, user_markdown=out_user_md)


def run_hook_cli() -> int:
    payload = read_hook_stdin()
    return write_hook_stdout(evaluate_hook_event(payload))
