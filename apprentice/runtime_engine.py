"""Session control, calibration, async-job collection, and backend lifecycle engine.

Extracted from `core.py` so `apprentice_runtime` control-plane logic lives in its own
cohesive module while `core.run_runtime` remains the stable public facade.
"""
from __future__ import annotations

import os
from dataclasses import asdict
from typing import Any, Callable

from .backends import (
    calibrate_profile as _default_calibrate_profile,
    discover_backend as _default_discover_backend,
    run_lifecycle_action as _default_run_lifecycle_action,
    validate_lifecycle_request as _default_validate_lifecycle_request,
)
from .capabilities import (
    active_runtime_actions,
    build_inline_contract,
    check_allowed,
    get_active_wave,
    is_wave_enabled,
    wave0_profile_dict,
)
from .sprint import (
    format_conversation_ledger,
    format_ledger_status_line,
    get_session_control,
    get_sprint_manager as _default_get_sprint_manager,
    is_session_gpu_allowed,
    resolve_gpu_gate,
    set_session_control,
    summarize_goal_metrics,
)
from .validators import list_registered_validators


def _handle_lifecycle_action(
    *,
    act: str,
    profile_name: str,
    user_confirmed: bool,
    api_url: str | None,
    wave: str,
    mgr: Any,
    validate_lifecycle_fn: Callable[..., Any],
    run_lifecycle_fn: Callable[..., Any],
    discover_backend_fn: Callable[..., Any],
) -> dict[str, Any]:
    ok, rej = check_allowed("runtime.lifecycle", tier="0-GPU", wave=wave)
    if not ok:
        return rej  # type: ignore[return-value]
    cmd_args, err_res = validate_lifecycle_fn(act, profile_name=profile_name, user_confirmed=user_confirmed)
    if err_res is not None or not cmd_args:
        return {**(err_res or {"status": "error", "ok": False}), "wave": wave}
    if mgr.has_running_gpu_jobs():
        cur_owner = "standard" if mgr.active_slots() > 0 else "running_gpu_job"
        return {
            "status": "busy", "ok": False, "action": act, "wave": wave, "owner": cur_owner,
            "active_jobs": mgr.list_jobs(),
            "reason": f"Local GPU job in-flight ({cur_owner}); collect or wait before '{act}'.",
        }
    acquired, owner = mgr.acquire_gpu_batch(priority=0, is_deep=True, timeout_s=0.1, slots=1, max_slots=1)
    if not acquired:
        return {
            "status": "busy", "ok": False, "action": act, "wave": wave, "owner": owner,
            "active_jobs": mgr.list_jobs(),
            "reason": f"Local GPU gate busy ({owner}); collect or wait for active jobs before '{act}'.",
        }
    try:
        res = run_lifecycle_fn(act, profile_name=profile_name, user_confirmed=user_confirmed, prevalidated_argv=cmd_args)
    finally:
        mgr.release_gpu_batch(slots=1, is_deep=True)
    prof = discover_backend_fn(api_url=api_url)
    eff_t = prof.tier if prof.state == "ONLINE_READY" else "0-GPU"
    return {
        **res, "wave": wave,
        "backend": {
            "state": prof.state, "backend": prof.backend, "model_id": prof.model_id,
            "tier": eff_t, "context_length": prof.context_length, "max_slots": prof.max_slots, "vram_regime": prof.vram_regime,
        },
        **({"contract": build_inline_contract(wave, eff_t, vram_regime=prof.vram_regime)} if act in {"start", "load"} and prof.state == "ONLINE_READY" else {}),
    }


def execute_runtime(
    *,
    action: str = "status",
    job_ids: list[str] | None = None,
    wait_seconds: float = 60.0,
    profile_name: str = "",
    user_confirmed: bool = False,
    api_url: str | None = None,
    session_id: str | None = None,
    discover_backend_fn: Callable[..., Any] = _default_discover_backend,
    calibrate_profile_fn: Callable[..., Any] = _default_calibrate_profile,
    get_sprint_manager_fn: Callable[..., Any] = _default_get_sprint_manager,
    validate_lifecycle_fn: Callable[..., Any] = _default_validate_lifecycle_request,
    run_lifecycle_fn: Callable[..., Any] = _default_run_lifecycle_action,
) -> dict[str, Any]:
    """Engage/disengage session, return inline wave contract, or query status (gates Wave 1..4 actions)."""
    act, mgr = (action or "status").strip().lower(), get_sprint_manager_fn()
    target_sid, wave = (session_id or "").strip() or mgr.session_id, get_active_wave()

    if act in {"collect", "jobs"}:
        ok, rej = check_allowed("runtime.async_pool", tier="0-GPU", wave=wave)
        if not ok:
            return rej  # type: ignore[return-value]
        return {"status": "ok", **mgr.collect(job_ids=job_ids, wait_seconds=wait_seconds)} if act == "collect" else {"status": "ok", "jobs": mgr.list_jobs()}

    if act == "calibrate":
        if not is_wave_enabled("1", wave=wave):
            _, rej = check_allowed("runtime.calibrate", tier="0-GPU", wave=wave)
            return rej  # type: ignore[return-value]
        prof = discover_backend_fn(api_url=api_url)
        eff_t = prof.tier if prof.state == "ONLINE_READY" else "0-GPU"
        ok, rej = check_allowed("runtime.calibrate", tier=eff_t, wave=wave, vram_regime=prof.vram_regime)
        if not ok:
            return {**(rej or {"status": "handoff_to_cloud"}), "backend_state": prof.state}
        return calibrate_profile_fn(prof)

    if act in {"start", "load", "unload", "stop"}:
        return _handle_lifecycle_action(
            act=act, profile_name=profile_name, user_confirmed=user_confirmed,
            api_url=api_url, wave=wave, mgr=mgr,
            validate_lifecycle_fn=validate_lifecycle_fn,
            run_lifecycle_fn=run_lifecycle_fn,
            discover_backend_fn=discover_backend_fn,
        )

    if act == "0gpu":
        if not is_wave_enabled("1", wave=wave):
            return {"status": "error", "error": f"Unknown runtime action '{action}'. Use: {', '.join(active_runtime_actions(wave))}."}
        ctrl = set_session_control(target_sid, enabled=True, gpu_enabled=False, forced=False, declined=True)
        return {
            "session_id": target_sid, "status": "ok", "wave": wave, "tier": "0-GPU",
            "enabled": True, "gpu_enabled": False, "control": ctrl,
            "message": "Local GPU paused for this session; 0-GPU tools remain active.",
        }

    if act == "off":
        ctrl = set_session_control(target_sid, enabled=False, gpu_enabled=False, forced=False, declined=True)
        return {
            "session_id": target_sid, "status": "ok", "wave": wave,
            "enabled": False, "gpu_enabled": False, "control": ctrl,
            "message": "Apprentice disabled for this session. Work natively.",
        }

    if act not in {"on", "status"}:
        return {"status": "error", "error": f"Unknown runtime action '{action}'. Use: {', '.join(active_runtime_actions(wave))}."}

    reg_vals, val_err = list_registered_validators()
    sess_metrics = summarize_goal_metrics(session_id=target_sid)
    gate = resolve_gpu_gate()
    if is_wave_enabled("1", wave=wave) and gate != "off":
        prof = discover_backend_fn(api_url=api_url)
        tier_eff, vram_eff = (prof.tier if prof.state == "ONLINE_READY" else "0-GPU"), prof.vram_regime
        p_dict: dict[str, Any] = {**asdict(prof), "wave": wave}
    else:
        tier_eff, vram_eff = "0-GPU", "full_vram"
        p_dict = wave0_profile_dict(wave)

    if act == "on":
        allow_g = (gate != "off") and is_wave_enabled("1", wave=wave)
        own_pid = os.getpid() if not (session_id or "").strip() else None
        ctrl = set_session_control(target_sid, enabled=True, gpu_enabled=allow_g, forced=bool(user_confirmed) and allow_g, declined=False, pid=own_pid)
        return {
            "session_id": target_sid, "status": "ok", "wave": wave, "tier": tier_eff,
            **({"vram_regime": vram_eff} if vram_eff == "degraded_offload" and tier_eff != "0-GPU" else {}),
            "enabled": True, "gpu_enabled": allow_g, "gpu_gate": gate, "forced": bool(ctrl.get("forced")),
            "contract": build_inline_contract(wave, tier_eff, validators=reg_vals, vram_regime=vram_eff),
            **({"validator_config_error": val_err} if val_err else {}),
            "ledger": format_conversation_ledger(p_dict, sess_metrics),
        }

    metrics = summarize_goal_metrics()
    return {
        "status": "ok", "wave": wave, "tier": tier_eff, "gpu_gate": gate,
        "gpu_enabled": is_session_gpu_allowed(target_sid, via_mcp=True),
        "profile": p_dict, "control": get_session_control(target_sid),
        "registered_validators": reg_vals, **({"validator_config_error": val_err} if val_err else {}),
        "session_metrics": sess_metrics, "goal_metrics": metrics,
        **({"active_jobs": mgr.list_jobs()} if is_wave_enabled("2", wave=wave) else {}),
        "ledger_line": format_ledger_status_line(p_dict, metrics),
        "session_ledger_line": format_ledger_status_line(p_dict, sess_metrics, session_only=True),
        "conversation_ledger": format_conversation_ledger(p_dict, sess_metrics),
    }
