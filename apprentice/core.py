"""Wave-gated core orchestration for Apprentice v5.0 (Wave 0: `0-GPU` Deterministic Python Foundation)."""
from __future__ import annotations

import hashlib
import json
import math
import re
import threading
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .backends import calibrate_profile, discover_backend, run_lifecycle_action
from .capabilities import build_inline_contract, check_allowed, get_active_wave, is_wave_enabled
from .extractors import build_code_outline, extract_from_file, scan_markers, sieve_log_text, slice_files
from .grounding import redact_secrets
from .planner import discover_changed_files
from .safety import SafetyFirewallError, env_float, has_untrusted_repo_validators, inspect_path_security, resolve_context_items
from .sprint import (
    format_conversation_ledger, format_ledger_status_line, get_session_control, get_sprint_manager,
    record_telemetry_event, set_session_control, summarize_goal_metrics,
)
from .validators import list_registered_validators, run_builtin_cpu_checks, run_test_distiller, run_user_validators

SYNC_TURN_BUDGET_S = env_float("APPRENTICE_SYNC_BUDGET_S", 65.0, minimum=15.0)
CPU_FAST_FLOOR_BYTES = 4096
GPU_SINGLE_FILE_FLOOR_BYTES = 10240

_READ_MODE_TO_CAP: dict[str, str] = {
    "outline": "read.outline", "extract": "read.extract", "sieve": "read.sieve", "slice": "read.slice",
    "answer": "read.answer", "auto": "read.auto", "map": "read.map",
}
_MARKER_QUERY_RE = re.compile(r"\b(TBD|TODO|FIXME|CONFLICT|XXX)\b", re.I)

_READ_CACHE_LOCK = threading.Lock()
_READ_CACHE: dict[str, dict[str, Any]] = {}
_READ_CACHE_MAX = 64


def clear_read_cache() -> None:
    with _READ_CACHE_LOCK:
        _READ_CACHE.clear()


def _read_cache_key(wave: str, mode: str, task: str, context_items: list[tuple[Path, tuple[int, int] | None]], repo_root: Path | None) -> str | None:
    if not context_items:
        return None
    sig_files = []
    for p, sl in context_items:
        try:
            st = p.stat()
        except OSError:
            return None
        sig_files.append([str(p), st.st_mtime_ns, st.st_size, list(sl) if sl else []])
    return hashlib.sha256(json.dumps([wave, mode, str(repo_root or ""), task.strip(), sorted(sig_files)], separators=(",", ":")).encode("utf-8")).hexdigest()


def _cache_get(key: str | None) -> dict[str, Any] | None:
    if not key:
        return None
    with _READ_CACHE_LOCK:
        if (hit := _READ_CACHE.pop(key, None)) is not None:
            _READ_CACHE[key] = hit
            return json.loads(json.dumps(hit))
    return None


def _cache_put(key: str | None, val: dict[str, Any]) -> None:
    if not key:
        return
    with _READ_CACHE_LOCK:
        _READ_CACHE.pop(key, None)
        _READ_CACHE[key] = json.loads(json.dumps(val))
        while len(_READ_CACHE) > _READ_CACHE_MAX:
            _READ_CACHE.pop(next(iter(_READ_CACHE)))


def _resolve_repo(repo: str | None, files: list[str] | None = None) -> Path | None:
    if not repo or not repo.strip():
        return None
    raw, inferred = repo.strip(), None
    if raw in {".", "./"} and files:
        for f in files:
            fp = Path(str(f).split("#", 1)[0]).expanduser()
            if fp.is_absolute():
                cur = fp.parent.resolve(strict=False)
                inferred = next((a for a in (cur, *cur.parents) if (a / ".git").exists()), cur)
                break
    p = inferred if inferred is not None else Path(raw).expanduser().resolve(strict=False)
    if sec := inspect_path_security(p):
        raise SafetyFirewallError(f"[SAFETY_FIREWALL] {sec}")
    if not p.is_dir():
        raise SafetyFirewallError(f"[MISSING_REPO] Repository directory not found: {p}")
    if inferred is None and raw in {".", "./"} and (p / "plugin.json").is_file() and files:
        if any(not (p / str(f).split("#", 1)[0]).exists() for f in files):
            raise SafetyFirewallError("[MISSING_REPO] repo='.' resolves to Apprentice plugin dir; pass the absolute workspace path.")
    return p


def _compute_wave0_metrics(raw_bytes: int, resp_wire_obj: dict[str, Any]) -> dict[str, Any]:
    native_base = int(raw_bytes / 3.5) + 45 if raw_bytes > 0 else 0
    wire_bytes = len(json.dumps(resp_wire_obj, separators=(",", ":"), ensure_ascii=False).encode("utf-8")) + 240
    net_tok = (native_base - (math.ceil(wire_bytes / 3.4) + 60)) if native_base > 0 else 0
    return {
        "native_baseline_tokens": native_base, "wire_bytes": wire_bytes, "net_tokens_saved": net_tok,
        "weighted_tokens_saved": net_tok, "net_savings_pct": round(100.0 * net_tok / native_base, 1) if native_base > 0 else None,
    }


def _emit_wave0_telemetry(tool: str, *, mode: str, status: str, elapsed_s: float, verified_count: int, quota: dict[str, Any], **extra: Any) -> None:
    record_telemetry_event({
        "tool": tool, "mode": mode, "status": status, "wave": get_active_wave(), "tier": "0-GPU",
        "model_id": "0-gpu-python", "deep": False, "elapsed_s": elapsed_s, "gpu_elapsed_s": 0.0,
        "verified_count": verified_count, "flagged_count": 0,
        "net_tokens_saved": int(quota.get("net_tokens_saved") or 0),
        "weighted_tokens_saved": int(quota.get("weighted_tokens_saved") or 0),
        "native_baseline_tokens": int(quota.get("native_baseline_tokens") or 0),
        **extra,
    })


def _execute_wave0_read(*, eff_mode: str, task: str, context_items: list[tuple[Path, tuple[int, int] | None]], repo_root: Path | None) -> dict[str, Any]:
    t0, wave = time.perf_counter(), get_active_wave()
    if eff_mode == "slice":
        try:
            sl_res = slice_files(context_items, repo_root=repo_root)
        except ValueError as exc:
            if "[FILE_TOO_LARGE]" in str(exc):
                return {"status": "handoff_to_cloud", "reason": str(exc), "wave": wave, "tier": "0-GPU"}
            raise
        elapsed_s, s_list = round(time.perf_counter() - t0, 4), sl_res["slices"]
        single_file = s_list[0]["file"] if len({x["file"] for x in s_list}) == 1 else None
        resp: dict[str, Any] = {
            "status": "ok", "mode": "slice", "wave": wave, "tier": "0-GPU", "provenance": "disk_verbatim",
            "coverage": sl_res["coverage"], "summary": sl_res["summary"], **({"file": single_file} if single_file else {}),
            "slices": s_list, "grounding": {"verified_count": len(s_list), "flagged_count": 0, "verified_pct": 100.0 if s_list else None, "verify_ms": round(elapsed_s * 1000.0, 2)},
        }
        quota = _compute_wave0_metrics(int(sl_res["raw_bytes"]), resp)
        resp["metrics"] = {"elapsed_s": elapsed_s, "gpu_elapsed_s": 0.0, "raw_input_bytes": int(sl_res["raw_bytes"]), "prompt_tokens": 0, "completion_tokens": 0, "mode": "slice", "wave": wave, "tier": "0-GPU", **quota}
        _emit_wave0_telemetry("read", mode="slice", status="ok", elapsed_s=elapsed_s, verified_count=len(s_list), quota=quota)
        return resp

    items_out, blocks_out, summaries, seen_files, total_raw, total_more, any_partial = [], [], [], [], 0, 0, False
    for p, lslice in context_items:
        try:
            if eff_mode == "outline":
                res = build_code_outline(p, repo_root=repo_root, include_doc=(len(context_items) < 3), line_slice=lslice, query=task)
            elif eff_mode == "sieve":
                res = sieve_log_text(p, repo_root=repo_root, query=task)
            else:
                res = extract_from_file(p, repo_root=repo_root, task=task, line_slice=lslice)
        except ValueError as exc:
            if "[FILE_TOO_LARGE]" in str(exc):
                return {"status": "handoff_to_cloud", "reason": str(exc), "wave": wave, "tier": "0-GPU"}
            raise
        total_raw += int(res["raw_bytes"]); total_more += int(res.get("more") or 0)
        any_partial = any_partial or (res.get("coverage") == "partial")
        lbl = str(res["file"]); seen_files.append(lbl)
        summaries.append(redact_secrets(str(res["summary"])))
        raw_items = [redact_secrets(x) for x in res["items"]]
        items_out.extend(raw_items if len(context_items) == 1 else (f"{lbl}#{x}" for x in raw_items))
        if res.get("blocks"):
            blocks_out.extend(res["blocks"])

    markers = scan_markers(context_items, repo_root=repo_root, task=task) if (eff_mode == "extract" and _MARKER_QUERY_RE.search(task or "")) else []
    single_file = seen_files[0] if len(set(seen_files)) == 1 else None
    elapsed_s, ver_cnt = round(time.perf_counter() - t0, 4), len(items_out) + len(blocks_out) + len(markers)
    resp = {
        "status": "ok", "mode": eff_mode, "wave": wave, "tier": "0-GPU",
        "provenance": "disk_verbatim" if (eff_mode in {"extract", "sieve"} or blocks_out) else "structural_ast",
        "coverage": "partial" if (any_partial or total_more > 0) else "complete",
        "summary": " ".join(summaries).strip(), **({"file": single_file} if single_file else {}),
        "items": items_out, **({"blocks": blocks_out} if blocks_out else {}),
        **({"markers": markers} if markers else {}), **({"more": total_more} if total_more > 0 else {}),
        "grounding": {"verified_count": ver_cnt, "flagged_count": 0, "verified_pct": 100.0 if ver_cnt else None, "verify_ms": round(elapsed_s * 1000.0, 2)},
    }
    quota = _compute_wave0_metrics(total_raw, resp)
    resp["metrics"] = {"elapsed_s": elapsed_s, "gpu_elapsed_s": 0.0, "raw_input_bytes": total_raw, "prompt_tokens": 0, "completion_tokens": 0, "mode": eff_mode, "wave": wave, "tier": "0-GPU", **quota}
    _emit_wave0_telemetry("read", mode=eff_mode, status="ok", elapsed_s=elapsed_s, verified_count=ver_cnt, quota=quota)
    return resp


def run_read(
    *, task: str = "", mode: str = "extract", tasks: list[dict[str, Any]] | None = None,
    files: list[str] | None = None, repo: str | None = None, include_git_diff: bool = False,
    deep: bool = False, async_job: bool = False, api_url: str | None = None,
) -> dict[str, Any]:
    """Wave-gated file extractor: Wave 0 executes 0-GPU outline/extract/sieve/slice; rejects Wave 1..4 ops."""
    del api_url
    wave = get_active_wave()
    for flag, op in ((deep, "deep"), (tasks is not None, "read.tasks"), (async_job, "read.async"), (include_git_diff, "read.git_diff")):
        if flag:
            ok, rej = check_allowed(op, tier="0-GPU", wave=wave)
            if not ok:
                return rej  # type: ignore[return-value]

    m_norm = (mode or "extract").strip().lower()
    cap = _READ_MODE_TO_CAP.get(m_norm)
    if cap is None:
        raise ValueError(f"Unknown mode '{mode}'. Use: outline, extract, sieve, slice.")
    ok, rej = check_allowed(cap, tier="0-GPU", wave=wave)
    if not ok:
        return rej  # type: ignore[return-value]
    if m_norm not in {"outline", "extract", "sieve", "slice"}:
        return {"status": "wave_disabled", "capability": cap, "active_wave": wave, "reason": f"GPU read mode '{m_norm}' not yet activated."}

    repo_root = _resolve_repo(repo, files)
    context_items = resolve_context_items(files or [], repo_root=repo_root, require_exists=True)
    if not context_items:
        raise ValueError("apprentice_read requires at least one existing file in `files`.")
    cache_key = _read_cache_key(wave, m_norm, task, context_items, repo_root)
    if (cached := _cache_get(cache_key)) is not None:
        cached["cached"] = True
        if isinstance(cached.get("metrics"), dict):
            cached["metrics"].update({"elapsed_s": 0.0, "gpu_elapsed_s": 0.0, "cached": True})
        return cached
    resp = _execute_wave0_read(eff_mode=m_norm, task=task, context_items=context_items, repo_root=repo_root)
    if resp.get("status") == "ok":
        _cache_put(cache_key, resp)
    return resp


def run_draft(**_kw: Any) -> dict[str, Any]:
    """Wave-gated draft entrypoint — hard-rejected with status='wave_disabled' until Wave 3B."""
    wave = get_active_wave()
    ok, rej = check_allowed("draft.bounded", tier="0-GPU", wave=wave)
    if not ok:
        return rej  # type: ignore[return-value]
    return {"status": "wave_disabled", "capability": "draft.bounded", "active_wave": wave, "required_wave": "3B", "reason": "apprentice_draft is built and activated in Wave 3B."}


def run_review(
    *, repo: str, files: list[str] | None = None, include_git_diff: bool = True, focus: str = "",
    deep: bool = False, async_job: bool = False, api_url: str | None = None,
) -> dict[str, Any]:
    """Wave 0 deterministic CPU verification: AST/JSON/secrets, real-line git diff, tests, and user validators."""
    del api_url
    wave = get_active_wave()
    for flag, op in ((deep, "deep"), (async_job, "read.async")):
        if flag:
            ok, rej = check_allowed(op, tier="0-GPU", wave=wave)
            if not ok:
                return rej  # type: ignore[return-value]
    f_clean = (focus or "").strip()
    f_low = f_clean.lower()
    if f_low in {"gpu", "critic", "second-eyes", "second_eyes"}:
        ok, rej = check_allowed("review.gpu", tier="0-GPU", wave=wave)
        if not ok:
            return rej  # type: ignore[return-value]

    repo_root = _resolve_repo(repo, files)
    if repo_root is None:
        raise SafetyFirewallError("[MISSING_REPO] `repo` is required for apprentice_review.")

    t0 = time.perf_counter()
    alerts = (
        ["[REPO_VALIDATOR_BLOCKED] Ignored untrusted 'validators' in repo .apprentice.json; configure user-owned ~/.config/apprentice/validators.json instead."]
        if has_untrusted_repo_validators(repo_root) else []
    )
    context_items = resolve_context_items(files or [], repo_root=repo_root, require_exists=True)
    target_paths = [p for p, _ in context_items] or discover_changed_files(repo_root)
    is_focused_run = f_low in {"tests", "validators"} or f_low.startswith(("tests:", "validators:"))
    cpu_checks = run_builtin_cpu_checks(repo_root, target_paths, include_git_diff=include_git_diff, include_diff_preview=not is_focused_run)
    tests_res = run_test_distiller(repo_root, focus=f_clean) if (f_low == "tests" or f_low.startswith("tests:")) else None
    val_res = run_user_validators(repo_root, target_paths, focus=f_clean) if (f_low == "validators" or f_low.startswith("validators:")) else None

    all_passed = bool(cpu_checks.get("ok")) and (tests_res is None or bool(tests_res.get("ok"))) and (val_res is None or bool(val_res.get("ok")))
    elapsed_s = round(time.perf_counter() - t0, 4)
    raw_b = sum((p.stat().st_size for p in target_paths if p.is_file()), 0) + int((tests_res or {}).get("raw_output_bytes") or 0) + sum(int(r.get("raw_output_bytes") or 0) for r in ((val_res or {}).get("results") or []))
    resp: dict[str, Any] = {
        "status": "ok", "wave": wave, "tier": "0-GPU", "all_passed": all_passed, "cpu_checks": cpu_checks,
        **({"tests": tests_res} if tests_res is not None else {}),
        **({"validators": val_res} if val_res is not None else {}),
        **({"security_alerts": alerts} if alerts else {}),
    }
    quota = _compute_wave0_metrics(raw_b, resp)
    resp["metrics"] = {"elapsed_s": elapsed_s, "gpu_elapsed_s": 0.0, "raw_input_bytes": raw_b, "wave": wave, "tier": "0-GPU", **quota}
    _emit_wave0_telemetry("review", mode=(f_low.split(":", 1)[0] or "cpu"), status="ok", elapsed_s=elapsed_s, verified_count=1 if all_passed else 0, quota=quota)
    return resp


def run_runtime(
    *, action: str = "status", job_ids: list[str] | None = None, wait_seconds: float = 60.0,
    profile_name: str = "", user_confirmed: bool = False, api_url: str | None = None, session_id: str | None = None,
) -> dict[str, Any]:
    """Engage/disengage session, return inline wave contract, or query status (gates Wave 1..4 actions)."""
    act, mgr = (action or "status").strip().lower(), get_sprint_manager()
    target_sid, wave = (session_id or "").strip() or mgr.session_id, get_active_wave()

    if act in {"collect", "jobs"}:
        ok, rej = check_allowed("runtime.async_pool", tier="0-GPU", wave=wave)
        if not ok:
            return rej  # type: ignore[return-value]
        return {"status": "ok", **mgr.collect(job_ids=job_ids, wait_seconds=wait_seconds)} if act == "collect" else {"status": "ok", "jobs": mgr.list_jobs()}
    if act == "calibrate":
        ok, rej = check_allowed("runtime.calibrate", tier="S", wave=wave)
        if not ok:
            return rej  # type: ignore[return-value]
        return calibrate_profile(discover_backend(api_url=api_url))
    if act in {"start", "load", "unload", "stop"}:
        ok, rej = check_allowed("runtime.lifecycle", tier="0-GPU", wave=wave)
        if not ok:
            return rej  # type: ignore[return-value]
        res = run_lifecycle_action(act, profile_name=profile_name, user_confirmed=user_confirmed)
        return {**res, "profile": asdict(discover_backend(api_url=api_url))}
    if act == "off":
        ctrl = set_session_control(target_sid, enabled=False, forced=False)
        return {"session_id": target_sid, "status": "ok", "wave": wave, "enabled": False, "control": ctrl, "message": "Apprentice disabled for this session. Work natively."}
    if act not in {"on", "status"}:
        return {"status": "error", "error": f"Unknown runtime action '{action}'. Use: status, on, off."}

    reg_vals, val_err = list_registered_validators()
    sess_metrics = summarize_goal_metrics(session_id=target_sid)
    if is_wave_enabled("1", wave=wave):
        prof = discover_backend(api_url=api_url)
        tier_eff = prof.tier if prof.state == "ONLINE_READY" else "0-GPU"
        p_dict: dict[str, Any] = {**asdict(prof), "wave": wave}
    else:
        tier_eff = "0-GPU"
        p_dict = {"state": "WAVE_0_READY", "wave": "0", "tier": "0-GPU", "model_id": "0-gpu-python", "context_length": 0}

    if act == "on":
        ctrl = set_session_control(target_sid, enabled=True, forced=bool(user_confirmed), declined=False)
        return {
            "session_id": target_sid, "status": "ok", "wave": wave, "tier": tier_eff,
            "enabled": True, "forced": bool(ctrl.get("forced")),
            "contract": build_inline_contract(wave, tier_eff, validators=reg_vals),
            **({"profile": p_dict} if is_wave_enabled("1", wave=wave) else {}),
            **({"validator_config_error": val_err} if val_err else {}),
            "ledger": format_conversation_ledger(p_dict, sess_metrics),
        }

    metrics = summarize_goal_metrics()
    return {
        "status": "ok", "wave": wave, "tier": tier_eff, "profile": p_dict, "control": get_session_control(target_sid),
        "registered_validators": reg_vals, **({"validator_config_error": val_err} if val_err else {}),
        "session_metrics": sess_metrics, "goal_metrics": metrics,
        **({"active_jobs": mgr.list_jobs()} if is_wave_enabled("2", wave=wave) else {}),
        "ledger_line": format_ledger_status_line(p_dict, metrics),
        "session_ledger_line": format_ledger_status_line(p_dict, sess_metrics, session_only=True),
        "conversation_ledger": format_conversation_ledger(p_dict, sess_metrics),
    }
