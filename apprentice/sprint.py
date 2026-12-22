"""Agile-Sprint parallel job pool, session control state & goal telemetry for Apprentice."""
from __future__ import annotations

import contextlib, json, os, tempfile, threading, time, uuid
from concurrent.futures import Future, ThreadPoolExecutor, wait
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

if os.name == "nt":
    import msvcrt  # type: ignore[import-not-found]
else:
    import fcntl

from .telemetry import (
    format_conv_summary_clause,
    format_conversation_ledger,
    format_ledger_status_line,
    summarize_goal_metrics as _core_summarize_goal_metrics,
)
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
    zero_gpu_profile_dict,
)
from .foundation import atomic_write_json, current_user_tag, is_symlink_or_junction, load_apprentice_config, resolve_cache_dir
from .safety import redact_extended_secrets
from .session_store import (
    get_host_tier_gate as _io_get_host_tier_gate,
    get_session_control as _io_get_session_control,
    is_pid_alive,
    is_session_gpu_allowed as _io_is_session_gpu_allowed,
    read_live_active_jobs as _io_read_live_active_jobs,
    resolve_gpu_gate as _io_resolve_gpu_gate,
    set_session_control as _io_set_session_control,
)
from .validators import list_registered_validators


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
    notified_inline: bool = False


def _active_jobs_dir() -> Path:
    return resolve_cache_dir() / "active_jobs"


def read_live_active_jobs(
    *, now: float | None = None, ttl_s: float = 600.0,
    session_ids: set[str] | None = None, job_ids: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Read uncollected live sprint jobs across per-session files, pruning dead PIDs & scoping ownership."""
    return _io_read_live_active_jobs(
        now=now,
        ttl_s=ttl_s,
        session_ids=session_ids,
        job_ids=job_ids,
        cache_dir=resolve_cache_dir(),
        pid_alive_fn=is_pid_alive,
    )


class SprintManager:
    """Slot-counting GPU scheduler & async sprint pool (<=eff_slots STANDARD concurrently; deep exclusive)."""

    def __init__(self) -> None:
        self.session_id = f"SES-{uuid.uuid4().hex[:8]}"
        self._lock = threading.Lock()
        self._pool_lock = threading.Lock()
        self._jobs_file_lock = threading.Lock()
        self._jobs: dict[str, SprintJob] = {}
        self._pool_inst: ThreadPoolExecutor | None = None
        self._cpu_pool_inst: ThreadPoolExecutor | None = None
        self._gate_cond = threading.Condition()
        self._gate_owner: str | None = None
        self._active_slots = 0
        self._peak_slots_in_burst = 0
        self._running_gpu_jobs = 0
        self._deep_active = False
        self._proc_lock_acquiring = False
        self._proc_lock_releasing = False
        self._gate_waiters: list[tuple[int, int, int, bool]] = []
        self._gate_seq = 0
        self._proc_lock_fd: Any = None
        self._on_job_done: Callable[[dict[str, Any]], None] | None = None

    def set_on_job_done(self, cb: Callable[[dict[str, Any]], None] | None) -> None:
        """Register an optional callback fired when an async job reaches done/error."""
        with self._lock:
            self._on_job_done = cb

    def _emit_job_done(self, jb: SprintJob) -> None:
        with self._lock:
            cb = self._on_job_done
        if cb is None:
            return
        with contextlib.suppress(Exception):
            cb({
                "job_id": jb.job_id,
                "kind": jb.kind,
                "status": jb.status,
                "elapsed_s": round(max(0.0, time.time() - jb.submitted_at), 3),
            })

    @property
    def _pool(self) -> ThreadPoolExecutor:
        with self._pool_lock:
            if self._pool_inst is None:
                self._pool_inst = ThreadPoolExecutor(max_workers=4, thread_name_prefix="apprentice-sprint")
            return self._pool_inst

    @property
    def _cpu_pool(self) -> ThreadPoolExecutor:
        with self._pool_lock:
            if self._cpu_pool_inst is None:
                self._cpu_pool_inst = ThreadPoolExecutor(max_workers=2, thread_name_prefix="apprentice-cpu")
            return self._cpu_pool_inst

    @staticmethod
    def _flock_op(fh: Any, *, unlock: bool = False) -> None:
        if os.name == "nt":
            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK if unlock else msvcrt.LK_NBLCK, 1)
        else:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN if unlock else (fcntl.LOCK_EX | fcntl.LOCK_NB))

    @staticmethod
    def _open_proc_lock_file() -> Any | None:
        """Open advisory GPU lock file (cache dir first, per-UID temp dir fallback; 0600, O_NOFOLLOW)."""
        candidates: list[Path] = []
        with contextlib.suppress(OSError):
            candidates.append(resolve_cache_dir() / "gpu_gate.lock")
        with contextlib.suppress(OSError):
            candidates.append(Path(tempfile.gettempdir()) / f"apprentice_gpu_gate_{current_user_tag()}.lock")

        flags = os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
        for path in candidates:
            fd: int | None = None
            fh: Any = None
            try:
                fd = os.open(str(path), flags, 0o600)
                st = os.fstat(fd)
                if hasattr(os, "getuid") and st.st_uid != os.getuid():
                    raise PermissionError("Lock file owned by another UID")
                if os.name == "posix":
                    with contextlib.suppress(OSError):
                        os.fchmod(fd, 0o600)
                fh, fd = os.fdopen(fd, "r+b"), None
                if os.name == "nt" and st.st_size == 0:
                    fh.write(b"0")
                    fh.flush()
                return fh
            except OSError:
                with contextlib.suppress(OSError):
                    if fh is not None:
                        fh.close()
                    elif fd is not None:
                        os.close(fd)
        return None

    def _acquire_proc_lock(self, deadline: float) -> bool:
        fh = self._open_proc_lock_file()
        if fh is None:
            return True
        try:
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
        except BaseException:
            if self._proc_lock_fd is not fh:
                with contextlib.suppress(OSError):
                    fh.close()
            raise

    def _release_proc_lock_handle(self, fh: Any) -> None:
        if fh is not None:
            try:
                with contextlib.suppress(OSError):
                    self._flock_op(fh, unlock=True)
            finally:
                fh.close()

    def _release_proc_lock(self) -> None:
        fh, self._proc_lock_fd = self._proc_lock_fd, None
        self._release_proc_lock_handle(fh)

    def _sync_gate_owner(self) -> None:
        self._gate_owner = "deep" if self._deep_active else ("standard" if self._active_slots > 0 else None)

    def peak_active_slots(self) -> int:
        with self._gate_cond:
            return max(1, self._peak_slots_in_burst, self._active_slots)

    def active_slots(self) -> int:
        with self._gate_cond:
            return 1 if self._deep_active else self._active_slots

    def open_slots(self, max_slots: int = 1) -> int:
        """Non-blocking open GPU slot count (<0.01ms): 0 when deep or all slots occupied."""
        cap = max(1, int(max_slots))
        with self._gate_cond:
            return 0 if self._deep_active else max(0, cap - self._active_slots)

    def has_running_gpu_jobs(self) -> bool:
        """True while any sync/async GPU job is in-flight (even between per-chunk gate holds)."""
        with self._gate_cond:
            return self._running_gpu_jobs > 0 or self._active_slots > 0 or self._deep_active

    @contextlib.contextmanager
    def track_gpu_job(self) -> Any:
        """Mark an active GPU job across its full multi-chunk lifecycle (blocks mid-job unload/stop)."""
        with self._gate_cond:
            self._running_gpu_jobs += 1
        try:
            yield
        finally:
            with self._gate_cond:
                self._running_gpu_jobs = max(0, self._running_gpu_jobs - 1)
                self._gate_cond.notify_all()

    @contextlib.contextmanager
    def gpu_slot(
        self, *, priority: int = 0, is_deep: bool = False, timeout_s: float = 40.0, max_slots: int = 1,
    ) -> Any:
        """Inference-unit (per-chunk) GPU slot permit; guarantees leak-free release on exit."""
        acquired, owner = self.acquire_gpu_batch(
            priority=priority, is_deep=is_deep, timeout_s=timeout_s, slots=1, max_slots=max_slots,
        )
        try:
            yield acquired, owner
        finally:
            if acquired:
                self.release_gpu_batch(slots=1, is_deep=is_deep)

    def _can_grant_locked(self, ticket: tuple[int, int, int, bool], max_slots: int) -> bool:
        prio, seq, req_slots, is_deep = ticket
        if self._deep_active or self._proc_lock_acquiring or self._proc_lock_releasing:
            return False
        if is_deep:
            return self._active_slots == 0 and bool(self._gate_waiters) and self._gate_waiters[0] == ticket
        if (self._active_slots + req_slots) > max_slots:
            return False
        for wp, wseq, _ws, wdeep in self._gate_waiters:
            if (wp, wseq) >= (prio, seq):
                break
            if wp < prio or wdeep:
                return False
        return True

    def acquire_gpu_batch(
        self, *, priority: int = 0, is_deep: bool = False, timeout_s: float = 40.0, slots: int = 1, max_slots: int = 1,
    ) -> tuple[bool, str | None]:
        """Acquire GPU slot permit(s): STANDARD shares up to max_slots; deep drains exclusive."""
        deadline = time.monotonic() + max(0.05, float(timeout_s))
        cap = 1 if is_deep else max(1, int(max_slots))
        req = 1 if is_deep else max(1, min(cap, int(slots)))
        need_proc_lock = False
        with self._gate_cond:
            self._gate_seq += 1
            ticket = (int(priority), self._gate_seq, req, bool(is_deep))
            self._gate_waiters.append(ticket)
            self._gate_waiters.sort()
            try:
                while True:
                    if self._can_grant_locked(ticket, cap):
                        need_proc_lock = (self._active_slots == 0 and not self._deep_active)
                        if is_deep:
                            self._deep_active = True
                        else:
                            self._active_slots += req
                            self._peak_slots_in_burst = max(self._peak_slots_in_burst, self._active_slots)
                        if need_proc_lock:
                            self._proc_lock_acquiring = True
                        self._sync_gate_owner()
                        break
                    rem = deadline - time.monotonic()
                    if rem <= 0:
                        return False, self._gate_owner or (
                            "external_process" if (self._proc_lock_acquiring or self._proc_lock_releasing) else "busy"
                        )
                    self._gate_cond.wait(timeout=rem)
            finally:
                if ticket in self._gate_waiters:
                    self._gate_waiters.remove(ticket)

        if need_proc_lock:
            acquired = False
            try:
                acquired = self._acquire_proc_lock(deadline)
            finally:
                with self._gate_cond:
                    self._proc_lock_acquiring = False
                    if not acquired:
                        if is_deep:
                            self._deep_active = False
                        else:
                            self._active_slots = max(0, self._active_slots - req)
                        self._sync_gate_owner()
                    self._gate_cond.notify_all()
            if not acquired:
                return False, "external_process"
        return True, None

    def release_gpu_batch(self, *, slots: int = 1, is_deep: bool = False) -> None:
        fh_to_release: Any = None
        with self._gate_cond:
            if is_deep:
                self._deep_active = False
            else:
                self._active_slots = max(0, self._active_slots - max(1, int(slots)))
                if self._active_slots == 0:
                    self._peak_slots_in_burst = 0
            self._sync_gate_owner()
            if (
                self._active_slots == 0
                and not self._deep_active
                and not self._proc_lock_acquiring
                and not self._proc_lock_releasing
                and self._proc_lock_fd is not None
            ):
                fh_to_release, self._proc_lock_fd = self._proc_lock_fd, None
                self._proc_lock_releasing = True
            else:
                self._gate_cond.notify_all()
        if fh_to_release is not None:
            try:
                self._release_proc_lock_handle(fh_to_release)
            finally:
                with self._gate_cond:
                    self._proc_lock_releasing = False
                    self._gate_cond.notify_all()

    def _sync_active_jobs_file(self) -> None:
        path = _active_jobs_dir() / f"{self.session_id}.json"
        pid = os.getpid()
        with self._jobs_file_lock:
            now = time.time()
            with self._lock:
                rows = [
                    {"job_id": j.job_id, "kind": j.kind, "status": j.status, "pid": pid, "session_id": self.session_id, "updated_at": now, "collected": j.collected}
                    for j in self._jobs.values()
                    if not j.collected
                ]
            if not rows:
                with contextlib.suppress(OSError):
                    if path.is_file():
                        path.unlink()
                return
            with contextlib.suppress(OSError):
                path.parent.mkdir(parents=True, exist_ok=True)
                atomic_write_json(path, rows)

    def _enqueue_job(
        self, kind: str, fn: Callable[[], dict[str, Any]], *, pool: ThreadPoolExecutor, track_gpu: bool = False,
    ) -> tuple[str, int]:
        jid = f"SPR-{uuid.uuid4().hex[:8]}"
        jb = SprintJob(job_id=jid, kind=kind, submitted_at=time.time(), future=Future(), status="queued")
        with self._lock:
            q_depth = sum(1 for j in self._jobs.values() if not j.collected and j.status in {"queued", "running"})
            self._jobs[jid] = jb
        self._sync_active_jobs_file()

        def _worker() -> None:
            ctx = self.track_gpu_job() if track_gpu else contextlib.nullcontext()
            with ctx:
                with self._lock:
                    jb.status = "running"
                self._sync_active_jobs_file()
                res, final_status, final_result, final_error = self._execute_body(jb, fn)
            # Publish result/error & complete Future BEFORE updating jb.status to done/error
            # so pop_ready_notifications() never fires before collect(0) sees future.done() == True.
            with self._lock:
                jb.result = final_result
                jb.error = final_error
            if jb.future is not None and not jb.future.done():
                jb.future.set_result(res)
            with self._lock:
                jb.status = final_status
            self._sync_active_jobs_file()
            self._emit_job_done(jb)

        pool.submit(_worker)
        return jid, q_depth

    def submit_gpu_managed(
        self, kind: str, fn: Callable[[], dict[str, Any]], *, max_slots: int = 1,
    ) -> dict[str, Any]:
        """Submit an async GPU job whose body acquires `gpu_slot()` per chunk while tracked for lifecycle safety."""
        jid, q_depth = self._enqueue_job(kind, fn, pool=self._pool, track_gpu=True)
        cap = max(1, int(max_slots))
        return {
            "status": "submitted", "job_id": jid, "kind": kind, "exclusive": False,
            "max_slots": cap, "queue_depth": q_depth, "open_slots": self.open_slots(cap),
        }

    def submit_cpu(self, kind: str, fn: Callable[[], dict[str, Any]]) -> dict[str, Any]:
        """Submit a 0-GPU CPU background job (tests/validators/checks) with 0 GPU slot contention."""
        jid, _q_depth = self._enqueue_job(kind, fn, pool=self._cpu_pool, track_gpu=False)
        return {"status": "submitted", "job_id": jid, "kind": kind, "exclusive": False, "max_slots": 0, "cpu_async": True}

    def register_instant_job(self, kind: str, result: dict[str, Any]) -> dict[str, Any]:
        jid = f"SPR-{uuid.uuid4().hex[:8]}"
        fut: Future[dict[str, Any]] = Future()
        fut.set_result(result)
        jb = SprintJob(job_id=jid, kind=kind, submitted_at=time.time(), future=fut, result=result, status="done")
        with self._lock:
            self._jobs[jid] = jb
        self._sync_active_jobs_file()
        self._emit_job_done(jb)
        return {"status": "submitted", "job_id": jid, "kind": kind, "exclusive": False, "max_slots": 0, "cpu_instant": True}

    def _execute_body(
        self, job: SprintJob, fn: Callable[[], dict[str, Any]],
    ) -> tuple[dict[str, Any], str, dict[str, Any] | None, str | None]:
        try:
            res = fn()
            return res, "done", res, None
        except Exception as exc:
            safe_err = redact_extended_secrets(str(exc))
            return {"status": "error", "job_id": job.job_id, "error": safe_err}, "error", None, safe_err

    def _run_body(self, job: SprintJob, fn: Callable[[], dict[str, Any]]) -> dict[str, Any]:
        res, final_status, final_result, final_error = self._execute_body(job, fn)
        with self._lock:
            job.result = final_result
            job.error = final_error
            job.status = final_status
        return res

    def collect(self, job_ids: list[str] | None = None, *, wait_seconds: float = 60.0) -> dict[str, Any]:
        with self._lock:
            ids = list(job_ids) if job_ids else [jid for jid, jb in self._jobs.items() if not jb.collected]
            targets = [self._jobs[jid] for jid in ids if jid in self._jobs]
            missing = [jid for jid in ids if jid not in self._jobs]

        futures = [j.future for j in targets if j.future is not None and not j.future.done()]
        if futures and wait_seconds > 0:
            wait(futures, timeout=float(wait_seconds))

        completed: dict[str, Any] = {}
        pending: list[str] = []
        with self._lock:
            for j in targets:
                if j.future is not None and j.future.done():
                    if j.result is not None:
                        completed[j.job_id] = j.result
                    else:
                        st_lbl = "error" if j.error is not None else j.status
                        completed[j.job_id] = {"status": st_lbl, "error": j.error}
                    j.collected = True
                else:
                    pending.append(j.job_id)
            done_ids = [jid for jid, jb in self._jobs.items() if jb.collected]
            if len(done_ids) > 64:
                done_ids.sort(key=lambda jid: self._jobs[jid].submitted_at)
                for old_id in done_ids[:-64]:
                    self._jobs.pop(old_id, None)
        self._sync_active_jobs_file()
        return {"completed_count": len(completed), "pending_count": len(pending), "pending_job_ids": pending, "missing_job_ids": missing, "results": completed}

    def pop_ready_notifications(self, *, exclude_job_id: str | None = None) -> list[dict[str, str]]:
        """1-shot intra-turn completion beacons for newly finished uncollected async jobs (<0.1ms; max 4/call, never drops #5+)."""
        ready: list[dict[str, str]] = []
        with self._lock:
            for jb in self._jobs.values():
                if len(ready) >= 4:
                    break
                if exclude_job_id and jb.job_id == exclude_job_id:
                    continue
                if (not jb.collected) and (not jb.notified_inline) and jb.status in {"done", "error"}:
                    jb.notified_inline = True
                    ready.append({"job_id": jb.job_id, "kind": jb.kind, "status": jb.status})
        return ready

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


def get_session_control(session_id: str) -> dict[str, Any]:
    """Read atomic per-session On/Off control state (`enabled`, `forced`, `updated_at`)."""
    return _io_get_session_control(session_id, cache_dir=resolve_cache_dir())


def resolve_gpu_gate() -> str:
    """Resolve Mode 2 GPU gate policy (`auto` default, `ask`, or `off`; invalid non-empty fails closed to `ask`)."""
    return _io_resolve_gpu_gate(config_fn=load_apprentice_config)


def get_host_tier_gate() -> dict[str, Any]:
    """Read latest hook host-tier GPU gate marker (`host_tier`, `gpu_allowed`, `updated_at`)."""
    return _io_get_host_tier_gate(cache_dir=resolve_cache_dir())


def is_session_gpu_allowed(session_id: str, *, via_mcp: bool = False) -> bool:
    """Single-source GPU execution gate: `auto` defaults ON for Mid-Deep w/ Light/Fast Turn-1 cutoff; `ask` fails closed on MCP Turn 1."""
    return _io_is_session_gpu_allowed(
        session_id,
        via_mcp=via_mcp,
        gate_fn=resolve_gpu_gate,
        ctrl_fn=get_session_control,
        host_gate_fn=get_host_tier_gate,
    )


def set_session_control(
    session_id: str, *, enabled: bool | None = None, gpu_enabled: bool | None = None,
    forced: bool | None = None, declined: bool | None = None, pid: int | None = None,
) -> dict[str, Any]:
    """Persist per-session 2-axis (`enabled`, `gpu_enabled`) state atomically (0600, RO-safe)."""
    return _io_set_session_control(
        session_id,
        enabled=enabled,
        gpu_enabled=gpu_enabled,
        forced=forced,
        declined=declined,
        pid=pid,
        cache_dir=resolve_cache_dir(),
    )


def _telemetry_path() -> Path:
    return resolve_cache_dir() / "telemetry.jsonl"


def record_telemetry_event(event: dict[str, Any]) -> None:
    """Append one compact tier-tagged telemetry event (0600, pure JSONL)."""
    path = _telemetry_path()
    if is_symlink_or_junction(path):
        return
    now_ep = time.time()
    row = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now_ep)),
        "ts_epoch": round(now_ep, 3),
        "session_id": _GLOBAL_SPRINT_MANAGER.session_id,
        "tier": "0-GPU",
        **event,
    }
    line_bytes = (json.dumps(row, separators=(",", ":")) + "\n").encode("utf-8")
    try:
        if os.name == "posix":
            flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_NOFOLLOW", 0)
            fd = os.open(str(path), flags, 0o600)
            try:
                os.write(fd, line_bytes)
            finally:
                os.close(fd)
        else:
            with path.open("a", encoding="utf-8") as fh:
                fh.write(line_bytes.decode("utf-8"))
            if not is_symlink_or_junction(path):
                os.chmod(path, 0o600)
    except OSError:
        pass


def summarize_goal_metrics(
    limit: int = 500,
    *,
    since_ts: float | None = None,
    after_ts: float | None = None,
    session_id: str | None = None,
    session_ids: set[str] | None = None,
    exclude_session_ids: set[str] | None = None,
    now: float | None = None,
) -> dict[str, Any]:
    """Compute honest net/weighted goal summary (lifetime, conversation, or delta window)."""
    return _core_summarize_goal_metrics(
        limit=limit,
        since_ts=since_ts,
        after_ts=after_ts,
        session_id=session_id,
        session_ids=session_ids,
        exclude_session_ids=exclude_session_ids,
        now=now,
        cache_dir=resolve_cache_dir(),
    )


def _handle_lifecycle_action(
    *,
    act: str,
    profile_name: str,
    user_confirmed: bool,
    api_url: str | None,
    mgr: Any,
    validate_lifecycle_fn: Callable[..., Any],
    run_lifecycle_fn: Callable[..., Any],
    discover_backend_fn: Callable[..., Any],
) -> dict[str, Any]:
    cmd_args, err_res = validate_lifecycle_fn(act, profile_name=profile_name, user_confirmed=user_confirmed)
    if err_res is not None or not cmd_args:
        return dict(err_res or {"status": "error", "ok": False})
    if mgr.has_running_gpu_jobs():
        cur_owner = "standard" if mgr.active_slots() > 0 else "running_gpu_job"
        return {
            "status": "busy", "ok": False, "action": act, "owner": cur_owner,
            "active_jobs": mgr.list_jobs(),
            "reason": f"Local GPU job in-flight ({cur_owner}); collect or wait before '{act}'.",
        }
    acquired, owner = mgr.acquire_gpu_batch(priority=0, is_deep=True, timeout_s=0.1, slots=1, max_slots=1)
    if not acquired:
        return {
            "status": "busy", "ok": False, "action": act, "owner": owner,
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
        **res,
        "backend": {
            "state": prof.state, "backend": prof.backend, "model_id": prof.model_id,
            "tier": eff_t, "context_length": prof.context_length, "max_slots": prof.max_slots, "vram_regime": prof.vram_regime,
        },
        **({"contract": build_inline_contract(eff_t, vram_regime=prof.vram_regime)} if act in {"start", "load"} and prof.state == "ONLINE_READY" else {}),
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
    get_sprint_manager_fn: Callable[..., Any] = get_sprint_manager,
    validate_lifecycle_fn: Callable[..., Any] = _default_validate_lifecycle_request,
    run_lifecycle_fn: Callable[..., Any] = _default_run_lifecycle_action,
) -> dict[str, Any]:
    """Engage/disengage session, return inline tier contract, query status, calibrate, or run lifecycle."""
    act, mgr = (action or "status").strip().lower(), get_sprint_manager_fn()
    target_sid = (session_id or "").strip() or mgr.session_id

    if act in {"collect", "jobs"}:
        return {"status": "ok", **mgr.collect(job_ids=job_ids, wait_seconds=wait_seconds)} if act == "collect" else {"status": "ok", "jobs": mgr.list_jobs()}

    if act == "calibrate":
        prof = discover_backend_fn(api_url=api_url)
        eff_t = prof.tier if prof.state == "ONLINE_READY" else "0-GPU"
        ok, rej = check_allowed("runtime.calibrate", tier=eff_t, vram_regime=prof.vram_regime)
        if not ok:
            return {**(rej or {"status": "handoff_to_cloud"}), "backend_state": prof.state}
        return calibrate_profile_fn(prof)

    if act in {"start", "load", "unload", "stop"}:
        return _handle_lifecycle_action(
            act=act, profile_name=profile_name, user_confirmed=user_confirmed,
            api_url=api_url, mgr=mgr,
            validate_lifecycle_fn=validate_lifecycle_fn,
            run_lifecycle_fn=run_lifecycle_fn,
            discover_backend_fn=discover_backend_fn,
        )

    if act == "0gpu":
        ctrl = set_session_control(target_sid, enabled=True, gpu_enabled=False, forced=False, declined=True)
        return {
            "session_id": target_sid, "status": "ok", "tier": "0-GPU",
            "enabled": True, "gpu_enabled": False, "control": ctrl,
            "message": "Local GPU paused for this session; 0-GPU tools remain active.",
        }

    if act == "off":
        ctrl = set_session_control(target_sid, enabled=False, gpu_enabled=False, forced=False, declined=True)
        return {
            "session_id": target_sid, "status": "ok",
            "enabled": False, "gpu_enabled": False, "control": ctrl,
            "message": "Apprentice disabled for this session. Work natively.",
        }

    if act not in {"on", "status"}:
        return {"status": "error", "error": f"Unknown runtime action '{action}'. Use: {', '.join(active_runtime_actions())}."}

    reg_vals, val_err = list_registered_validators()
    sess_metrics = summarize_goal_metrics(session_id=target_sid)
    gate = resolve_gpu_gate()
    if gate != "off":
        prof = discover_backend_fn(api_url=api_url)
        tier_eff, vram_eff = (prof.tier if prof.state == "ONLINE_READY" else "0-GPU"), prof.vram_regime
        p_dict: dict[str, Any] = asdict(prof)
    else:
        tier_eff, vram_eff = "0-GPU", "full_vram"
        p_dict = zero_gpu_profile_dict()

    if act == "on":
        allow_g = gate != "off"
        own_pid = os.getpid() if not (session_id or "").strip() else None
        ctrl = set_session_control(target_sid, enabled=True, gpu_enabled=allow_g, forced=bool(user_confirmed) and allow_g, declined=False, pid=own_pid)
        return {
            "session_id": target_sid, "status": "ok", "tier": tier_eff,
            **({"vram_regime": vram_eff} if vram_eff == "degraded_offload" and tier_eff != "0-GPU" else {}),
            "enabled": True, "gpu_enabled": allow_g, "gpu_gate": gate, "forced": bool(ctrl.get("forced")),
            "contract": build_inline_contract(tier_eff, validators=reg_vals, vram_regime=vram_eff),
            **({"validator_config_error": val_err} if val_err else {}),
            "ledger": format_conversation_ledger(p_dict, sess_metrics),
        }

    metrics = summarize_goal_metrics()
    return {
        "status": "ok", "tier": tier_eff, "gpu_gate": gate,
        "gpu_enabled": is_session_gpu_allowed(target_sid, via_mcp=True),
        "profile": p_dict, "control": get_session_control(target_sid),
        "registered_validators": reg_vals, **({"validator_config_error": val_err} if val_err else {}),
        "session_metrics": sess_metrics, "goal_metrics": metrics,
        "active_jobs": mgr.list_jobs(),
        "ledger_line": format_ledger_status_line(p_dict, metrics),
        "session_ledger_line": format_ledger_status_line(p_dict, sess_metrics, session_only=True),
        "conversation_ledger": format_conversation_ledger(p_dict, sess_metrics),
    }
