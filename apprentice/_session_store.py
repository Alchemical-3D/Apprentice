"""Layer-0 zero-heavy-import session control, GPU gate & live active-jobs store.

Single source of truth shared by `hook_fastpath`, `hook`, `sprint`, and `mcp_stdio`
without cross-layer `sys.modules` probes or duplicated wrapper chains.
"""
from __future__ import annotations

import contextlib
import os
import time
from pathlib import Path
from typing import Any

from ._fs_io import (
    MAX_JSON_DICT_BYTES,
    atomic_write_json,
    is_symlink_or_junction,
    load_apprentice_config,
    read_bounded_json_file,
    read_json_dict,
    resolve_cache_dir,
    safe_float,
)


def is_pid_alive(pid: int) -> bool:
    """Return False only when `pid` is confirmed dead (cross-OS stdlib; fail-open on permission/unknown)."""
    if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0:
        return True
    if os.name == "posix":
        try:
            os.kill(pid, 0)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
    if os.name == "nt":
        try:
            import ctypes

            h = ctypes.windll.kernel32.OpenProcess(0x1000, False, pid)
            if not h:
                return False
            try:
                code = ctypes.c_ulong()
                ok = ctypes.windll.kernel32.GetExitCodeProcess(h, ctypes.byref(code))
                return (not ok) or (code.value == 259)
            finally:
                ctypes.windll.kernel32.CloseHandle(h)
        except Exception:
            return True
    return True


def safe_session_id(session_id: str) -> str:
    return "".join(ch for ch in (session_id or "") if ch.isalnum() or ch in "._-")[:64]


def resolve_gpu_gate(*, config_fn: Any = None) -> str:
    """Resolve Mode 2 GPU gate policy (`auto` default, `ask`, or `off`; invalid fails closed to `ask`)."""
    raw = (os.environ.get("APPRENTICE_GPU_GATE") or "").strip().lower()
    if not raw:
        cfg = config_fn() if config_fn is not None else load_apprentice_config()
        raw = str((cfg or {}).get("gpu_gate") or "").strip().lower()
    return "auto" if not raw else (raw if raw in {"auto", "ask", "off"} else "ask")


def get_session_control(session_id: str, *, cache_dir: Path | None = None) -> dict[str, Any]:
    """Read atomic per-session On/Off control state (`enabled`, `gpu_enabled`, `forced`, `updated_at`)."""
    safe = safe_session_id(session_id)
    if not safe:
        return {}
    cdir = cache_dir if cache_dir is not None else resolve_cache_dir()
    sdir = cdir / "sessions"
    if is_symlink_or_junction(cdir) or is_symlink_or_junction(sdir):
        return {}
    return read_json_dict(sdir / f"{safe}.json")


def set_session_control(
    session_id: str,
    *,
    enabled: bool | None = None,
    gpu_enabled: bool | None = None,
    forced: bool | None = None,
    declined: bool | None = None,
    pid: int | None = None,
    cache_dir: Path | None = None,
) -> dict[str, Any]:
    """Persist per-session 2-axis (`enabled`, `gpu_enabled`) state atomically (0600, RO-safe)."""
    safe = safe_session_id(session_id)
    if not safe:
        return {}
    cdir = cache_dir if cache_dir is not None else resolve_cache_dir()
    cur = get_session_control(safe, cache_dir=cdir)
    for key, val in (("enabled", enabled), ("gpu_enabled", gpu_enabled), ("forced", forced), ("declined", declined)):
        if val is not None:
            cur[key] = bool(val)
    if pid is not None and not isinstance(pid, bool) and int(pid) > 0:
        cur["pid"] = int(pid)
    cur["session_id"], cur["updated_at"] = safe, round(time.time(), 3)
    sdir = cdir / "sessions"
    if is_symlink_or_junction(cdir) or is_symlink_or_junction(sdir):
        return cur
    p = sdir / f"{safe}.json"
    with contextlib.suppress(OSError):
        sdir.mkdir(parents=True, exist_ok=True)
        atomic_write_json(p, cur)
    return cur


def get_host_tier_gate(*, cache_dir: Path | None = None) -> dict[str, Any]:
    """Read latest hook host-tier GPU gate marker (`host_tier`, `gpu_allowed`, `updated_at`)."""
    cdir = cache_dir if cache_dir is not None else resolve_cache_dir()
    sdir = cdir / "sessions"
    if is_symlink_or_junction(cdir) or is_symlink_or_junction(sdir):
        return {}
    return read_json_dict(sdir / "_host_gate.json")


def set_host_tier_gate(
    host_tier: str,
    *,
    gpu_allowed: bool,
    now: float | None = None,
    cache_dir: Path | None = None,
) -> dict[str, Any]:
    """Persist atomic hook host-tier Turn-1 cutoff marker (`0600`, RO-safe)."""
    cdir = cache_dir if cache_dir is not None else resolve_cache_dir()
    rec: dict[str, Any] = {
        "host_tier": str(host_tier or "unknown"),
        "gpu_allowed": bool(gpu_allowed),
        "updated_at": round(time.time() if now is None else float(now), 3),
    }
    sdir = cdir / "sessions"
    if is_symlink_or_junction(cdir) or is_symlink_or_junction(sdir):
        return rec
    p = sdir / "_host_gate.json"
    with contextlib.suppress(OSError):
        sdir.mkdir(parents=True, exist_ok=True)
        atomic_write_json(p, rec)
    return rec


def is_session_gpu_allowed(
    session_id: str,
    *,
    via_mcp: bool = False,
    cache_dir: Path | None = None,
    gate_fn: Any = None,
    ctrl_fn: Any = None,
    host_gate_fn: Any = None,
) -> bool:
    """Single-source GPU execution gate: `auto` defaults ON for Mid-Deep w/ Light/Fast Turn-1 cutoff; `ask` fails closed on MCP Turn 1."""
    gate = gate_fn() if gate_fn is not None else resolve_gpu_gate()
    if gate == "off":
        return False
    ctrl = ctrl_fn(session_id) if ctrl_fn is not None else get_session_control(session_id, cache_dir=cache_dir)
    if "gpu_enabled" in ctrl:
        return bool(ctrl["gpu_enabled"])
    if "enabled" in ctrl:
        return bool(ctrl["enabled"])
    if via_mcp and gate == "ask":
        return False
    if via_mcp and gate == "auto":
        hg = host_gate_fn() if host_gate_fn is not None else get_host_tier_gate(cache_dir=cache_dir)
        ts = safe_float(hg.get("updated_at"), 0.0)
        if hg and ts > 0.0 and (time.time() - ts) <= 300.0 and not bool(hg.get("gpu_allowed", True)):
            return False
    return True


def filter_owned_jobs(
    jobs: list[dict[str, Any]],
    *,
    session_ids: set[str] | None = None,
    job_ids: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Filter active job dicts by ownership (`job_ids` takes precedence over `session_ids`)."""
    if job_ids is None and session_ids is None:
        return list(jobs)
    out: list[dict[str, Any]] = []
    for j in jobs:
        sid = j.get("session_id")
        if sid:
            if job_ids is not None:
                if j.get("job_id") not in job_ids:
                    continue
            elif not session_ids or sid not in session_ids:
                continue
        out.append(j)
    return out


def has_any_active_job_files(cache_dir: Path) -> bool:
    """Fast O(1)-exit live directory check via os.scandir (never TTL-cached, symlink-safe)."""
    aj_dir = cache_dir / "active_jobs"
    if is_symlink_or_junction(cache_dir) or is_symlink_or_junction(aj_dir):
        return False
    try:
        with os.scandir(aj_dir) as it:
            return any(entry.name.endswith(".json") and entry.is_file(follow_symlinks=False) for entry in it)
    except OSError:
        return False


def read_live_active_jobs(
    *,
    now: float | None = None,
    ttl_s: float = 600.0,
    session_ids: set[str] | None = None,
    job_ids: set[str] | None = None,
    cache_dir: Path | None = None,
    pid_alive_fn: Any = None,
) -> list[dict[str, Any]]:
    """Read uncollected live sprint jobs via os.scandir, pruning dead PIDs (never TTL-cached, symlink-safe)."""
    cdir = cache_dir if cache_dir is not None else resolve_cache_dir()
    aj_dir = cdir / "active_jobs"
    if is_symlink_or_junction(cdir) or is_symlink_or_junction(aj_dir):
        return []
    files: list[Path] = []
    try:
        with os.scandir(aj_dir) as it:
            files = [Path(e.path) for e in it if e.name.endswith(".json") and e.is_file(follow_symlinks=False)]
    except OSError:
        return []
    if not files:
        return []
    files.sort(key=lambda p: p.name)
    ts = now if now is not None else time.time()
    check_pid = pid_alive_fn if pid_alive_fn is not None else is_pid_alive
    live: list[dict[str, Any]] = []
    for fp in files:
        rows, r_err = read_bounded_json_file(fp, max_bytes=MAX_JSON_DICT_BYTES)
        if r_err is not None:
            continue
        file_live = 0
        for j in rows if isinstance(rows, list) else []:
            if not isinstance(j, dict) or j.get("collected"):
                continue
            upd = safe_float(j.get("updated_at"), 0.0)
            if upd > 0.0 and (ts - upd) > ttl_s:
                continue
            pid = j.get("pid")
            if isinstance(pid, int) and not isinstance(pid, bool) and pid > 0 and not check_pid(pid):
                continue
            file_live += 1
            live.append(j)
        if file_live == 0:
            with contextlib.suppress(OSError):
                fp.unlink()
    return filter_owned_jobs(live, session_ids=session_ids, job_ids=job_ids)
