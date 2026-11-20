"""Agile-Sprint parallel job pool & goal-aligned telemetry for Apprentice v3.0.

Replaces single-model clean/corrected vanity metrics with metrics aligned to
Apprentice's 4 Core Goals:
  1. Active Offload Volume (are we actually using the sidecar?)
  2. Estimated Cloud Tokens Saved (raw input + output offloaded - compact summary returned)
  3. Median Latency (target <15s for STANDARD lightwork)
  4. Deterministic First-Pass Verified Rate (accuracy without heavy repair loops)
"""
from __future__ import annotations

import calendar
import json
import os
import statistics
import threading
import time
import uuid
from concurrent.futures import Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from .backends import resolve_cache_dir


@dataclass
class SprintJob:
    """In-process async sprint job handle with persisted status snapshot."""

    job_id: str
    kind: str
    submitted_at: float
    future: Future[dict[str, Any]] | None = None
    result: dict[str, Any] | None = None
    error: str | None = None
    status: str = "running"  # queued | running | done | error
    collected: bool = False


def _active_jobs_path() -> Path:
    return resolve_cache_dir() / "active_jobs.json"


def read_live_active_jobs(*, now: float | None = None, ttl_s: float = 600.0) -> list[dict[str, Any]]:
    """Read uncollected live sprint jobs, pruning dead PIDs and expired crash zombies."""
    path = _active_jobs_path()
    if not path.is_file():
        return []
    ts = now if now is not None else time.time()
    try:
        rows = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    live: list[dict[str, Any]] = []
    for j in rows if isinstance(rows, list) else []:
        if not isinstance(j, dict) or j.get("collected"):
            continue
        upd = float(j.get("updated_at") or 0.0)
        if upd > 0 and (ts - upd) > ttl_s:
            continue
        pid = j.get("pid")
        if isinstance(pid, int) and pid > 0 and os.name == "posix":
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                continue
            except PermissionError:
                pass
        live.append(j)
    return live


class SprintManager:
    """Priority-gated GPU batch scheduler & async sprint pool (1 batch at a time, sync ahead of async)."""

    def __init__(self) -> None:
        self.session_id = f"SES-{uuid.uuid4().hex[:8]}"
        self._lock = threading.Lock()
        self._jobs: dict[str, SprintJob] = {}
        self._pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="apprentice-sprint")
        self._gate_cond = threading.Condition()
        self._gate_owner: str | None = None  # "standard" | "deep" | None
        self._gate_waiters: list[tuple[int, int]] = []
        self._gate_seq = 0
        self._proc_lock_fd: Any = None

    @staticmethod
    def _flock_op(fh: Any, *, unlock: bool = False) -> None:
        if os.name == "nt":
            import msvcrt  # type: ignore[import-not-found]
            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK if unlock else msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN if unlock else (fcntl.LOCK_EX | fcntl.LOCK_NB))

    def _acquire_proc_lock(self, deadline: float) -> bool:
        """Cross-OS advisory file lock serializing GPU batches across sibling MCP processes."""
        try:
            fh = (resolve_cache_dir() / "gpu_gate.lock").open("a+b")
            if fh.tell() == 0:
                fh.write(b"0")
                fh.flush()
        except OSError:
            return True
        while True:
            try:
                self._flock_op(fh, unlock=False)
                self._proc_lock_fd = fh
                return True
            except OSError:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    fh.close()
                    return False
                time.sleep(min(0.05, max(0.005, rem)))

    def _release_proc_lock(self) -> None:
        fh, self._proc_lock_fd = self._proc_lock_fd, None
        if fh is not None:
            try:
                self._flock_op(fh, unlock=True)
            except OSError:
                pass
            finally:
                fh.close()

    def acquire_gpu_batch(self, *, priority: int = 0, is_deep: bool = False, timeout_s: float = 40.0) -> tuple[bool, str | None]:
        """Acquire exclusive batch ownership of the GPU gate (priority 0=sync foreground, 1=async bg)."""
        deadline = time.monotonic() + max(0.05, float(timeout_s))
        with self._gate_cond:
            self._gate_seq += 1
            ticket = (int(priority), self._gate_seq)
            self._gate_waiters.append(ticket)
            self._gate_waiters.sort()
            try:
                while True:
                    if self._gate_owner is None and self._gate_waiters[0] == ticket:
                        self._gate_owner = "deep" if is_deep else "standard"
                        break
                    rem = deadline - time.monotonic()
                    if rem <= 0:
                        return False, self._gate_owner
                    self._gate_cond.wait(timeout=rem)
            finally:
                if ticket in self._gate_waiters:
                    self._gate_waiters.remove(ticket)
        if not self._acquire_proc_lock(deadline):
            with self._gate_cond:
                self._gate_owner = None
                self._gate_cond.notify_all()
            return False, "external_process"
        return True, None

    def release_gpu_batch(self) -> None:
        self._release_proc_lock()
        with self._gate_cond:
            self._gate_owner = None
            self._gate_cond.notify_all()

    def _sync_active_jobs_file(self) -> None:
        path = _active_jobs_path()
        pid = os.getpid()
        now = time.time()
        with self._lock:
            rows = [
                {"job_id": j.job_id, "kind": j.kind, "status": j.status, "pid": pid, "updated_at": now, "collected": j.collected}
                for j in self._jobs.values()
                if not j.collected
            ]
        try:
            if not rows:
                if path.is_file():
                    path.unlink()
                return
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(rows) + "\n", encoding="utf-8")
            os.chmod(tmp, 0o600)
            tmp.replace(path)
        except OSError:
            pass

    def submit(
        self,
        kind: str,
        fn: Callable[[], dict[str, Any]],
        *,
        max_slots: int = 2,
        exclusive: bool = False,
    ) -> dict[str, Any]:
        """Submit a task to the priority-gated background sprint pool."""
        job_id = f"SPR-{uuid.uuid4().hex[:8]}"
        job = SprintJob(job_id=job_id, kind=kind, submitted_at=time.time(), status="queued")

        def _wrapped() -> dict[str, Any]:
            ok, owner = self.acquire_gpu_batch(priority=1, is_deep=exclusive, timeout_s=300.0)
            if not ok:
                job.error = f"GPU gate busy ({owner})"
                job.status = "error"
                self._sync_active_jobs_file()
                return {"status": "busy", "job_id": job.job_id, "error": job.error}
            try:
                job.status = "running"
                self._sync_active_jobs_file()
                return self._run_body(job, fn)
            finally:
                self.release_gpu_batch()
                self._sync_active_jobs_file()

        with self._lock:
            self._jobs[job_id] = job
            job.future = self._pool.submit(_wrapped)
        self._sync_active_jobs_file()

        return {
            "status": "submitted",
            "job_id": job_id,
            "kind": kind,
            "exclusive": exclusive,
            "max_slots": 1 if exclusive else max_slots,
        }

    def _run_body(self, job: SprintJob, fn: Callable[[], dict[str, Any]]) -> dict[str, Any]:
        try:
            res = fn()
            job.result = res
            job.status = "done"
            return res
        except Exception as exc:
            job.error = str(exc)
            job.status = "error"
            return {"status": "error", "job_id": job.job_id, "error": str(exc)}

    def collect(
        self,
        job_ids: list[str] | None = None,
        *,
        wait_seconds: float = 60.0,
    ) -> dict[str, Any]:
        """Barrier-collect one, many, or all active sprint jobs cleanly (wait_seconds=0 polls ready-first)."""
        with self._lock:
            ids = list(job_ids) if job_ids else [jid for jid, jb in self._jobs.items() if not jb.collected]
            targets = [self._jobs[jid] for jid in ids if jid in self._jobs]
            missing = [jid for jid in ids if jid not in self._jobs]

        futures = [j.future for j in targets if j.future is not None and not j.future.done()]
        if futures and wait_seconds > 0:
            wait(futures, timeout=float(wait_seconds))

        completed: dict[str, Any] = {}
        pending: list[str] = []
        for j in targets:
            if j.future is not None and j.future.done():
                completed[j.job_id] = j.result if j.result is not None else {"status": j.status, "error": j.error}
                j.collected = True
            else:
                pending.append(j.job_id)
        self._sync_active_jobs_file()

        return {
            "completed_count": len(completed),
            "pending_count": len(pending),
            "pending_job_ids": pending,
            "missing_job_ids": missing,
            "results": completed,
        }

    def list_jobs(self) -> list[dict[str, Any]]:
        with self._lock:
            return [
                {"job_id": j.job_id, "kind": j.kind, "status": j.status, "collected": j.collected, "age_s": round(time.time() - j.submitted_at, 1)}
                for j in self._jobs.values()
                if not j.collected
            ]


_GLOBAL_SPRINT_MANAGER = SprintManager()


def get_sprint_manager() -> SprintManager:
    return _GLOBAL_SPRINT_MANAGER


def _telemetry_path() -> Path:
    return resolve_cache_dir() / "telemetry.jsonl"


def parse_utc_iso(ts_str: str) -> float | None:
    """DST-safe UTC ISO-8601 timestamp parser."""
    try:
        return float(calendar.timegm(time.strptime(ts_str, "%Y-%m-%dT%H:%M:%SZ")))
    except (ValueError, TypeError):
        return None


def record_telemetry_event(event: dict[str, Any]) -> None:
    """Append one compact goal-aligned telemetry event (0600, pure JSONL)."""
    path = _telemetry_path()
    row = {"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "session_id": _GLOBAL_SPRINT_MANAGER.session_id, **event}
    try:
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, separators=(",", ":")) + "\n")
        os.chmod(path, 0o600)
    except OSError:
        pass


def summarize_goal_metrics(limit: int = 500, *, since_ts: float | None = None, session_id: str | None = None, now: float | None = None) -> dict[str, Any]:
    """Compute goal-aligned summary (lifetime or session-scoped) with honest outcome counts."""
    empty = {
        "calls": 0, "ok_calls": 0, "partial_calls": 0, "error_calls": 0, "standard_calls": 0, "deep_calls": 0,
        "cloud_tokens_saved_est": 0, "median_standard_s": 0.0, "verified_pct": 100.0, "handoffs": 0,
        "by_tool": {"read": 0, "draft": 0, "review": 0}, "recent_failure": False,
    }
    path = _telemetry_path()
    if not path.is_file():
        return empty
    cur_ts = now if now is not None else time.time()
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()[-limit:]
    except OSError:
        return {**empty, "error": "telemetry_read_failed"}

    std_lat: list[float] = []
    ok_cnt = part_cnt = err_cnt = deep_cnt = std_cnt = saved_tok = ver_total = ver_ok = handoffs = 0
    by_tool = {"read": 0, "draft": 0, "review": 0}
    recent_fail = False
    for ln in lines:
        if not ln.strip():
            continue
        try:
            r = json.loads(ln)
        except json.JSONDecodeError:
            continue
        row_ts = parse_utc_iso(str(r.get("ts") or ""))
        if (since_ts is not None and (row_ts is None or row_ts < since_ts)) or (session_id is not None and r.get("session_id") != session_id):
            continue
        st = str(r.get("status") or "ok")
        if st in {"handoff", "handoff_to_cloud"}:
            handoffs += 1
            continue
        tool = str(r.get("tool") or "")
        if tool in by_tool:
            by_tool[tool] += 1
        if st in {"timeout", "error", "busy"}:
            err_cnt += 1
            recent_fail = recent_fail or (row_ts is not None and (cur_ts - row_ts) <= 300.0)
            continue
        if st == "partial":
            part_cnt += 1
        else:
            ok_cnt += 1
        if r.get("deep"):
            deep_cnt += 1
        else:
            std_cnt += 1
            if isinstance(r.get("elapsed_s"), (int, float)) and r["elapsed_s"] > 0:
                std_lat.append(float(r["elapsed_s"]))
        saved_tok += max(0, int(r.get("cloud_tokens_saved_est") or 0))
        vc, fc = int(r.get("verified_count") or 0), int(r.get("flagged_count") or 0)
        ver_ok, ver_total = ver_ok + vc, ver_total + vc + fc
    return {
        "calls": ok_cnt + part_cnt + err_cnt, "ok_calls": ok_cnt, "partial_calls": part_cnt, "error_calls": err_cnt,
        "standard_calls": std_cnt, "deep_calls": deep_cnt, "cloud_tokens_saved_est": saved_tok,
        "median_standard_s": round(statistics.median(std_lat), 2) if std_lat else 0.0,
        "verified_pct": round(100.0 * ver_ok / ver_total, 1) if ver_total > 0 else 100.0,
        "handoffs": handoffs, "by_tool": by_tool, "recent_failure": recent_fail,
    }


def format_ledger_status_line(profile_dict: dict[str, Any], metrics: dict[str, Any], *, session_only: bool = False) -> str:
    """One-line human-readable status for Project State Ledger (Session-only in hooks)."""
    state, model, ctx, tier = profile_dict.get("state", "OFFLINE"), profile_dict.get("model_id", "none"), profile_dict.get("context_length", 0), profile_dict.get("tier", "S")
    saved, err_c = metrics.get("cloud_tokens_saved_est", 0), metrics.get("error_calls", 0)
    if session_only:
        return f"{state} ({model}, Tier {tier}, ctx={ctx}) | Session: {metrics.get('ok_calls', 0)} ok, {metrics.get('partial_calls', 0)} partial, {err_c} err (~{saved:,} tok)"
    err_s = f" ({err_c} err)" if err_c else ""
    return f"{state} ({model}, Tier {tier}, ctx={ctx}) | Calls={metrics.get('calls', 0)}{err_s} · Saved~{saved:,} tok · Med={metrics.get('median_standard_s', 0.0)}s · Verified={metrics.get('verified_pct', 100.0)}%"
