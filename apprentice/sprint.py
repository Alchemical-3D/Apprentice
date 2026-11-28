"""Agile-Sprint parallel job pool, session control state & wave-aware goal telemetry for Apprentice v5.0."""
from __future__ import annotations

import calendar, contextlib, json, os, statistics, tempfile, threading, time, uuid
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from .backends import atomic_write_json, resolve_cache_dir
from .capabilities import get_active_wave
from .safety import load_apprentice_config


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


def _active_jobs_dir() -> Path:
    return resolve_cache_dir() / "active_jobs"


def is_pid_alive(pid: int) -> bool:
    """Return False only when `pid` is confirmed dead (cross-OS stdlib; fail-open on permission/unknown)."""
    if not isinstance(pid, int) or pid <= 0:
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


def read_live_active_jobs(
    *, now: float | None = None, ttl_s: float = 600.0,
    session_ids: set[str] | None = None, job_ids: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Read uncollected live sprint jobs across per-session files, pruning dead PIDs & scoping ownership."""
    aj_dir, legacy = _active_jobs_dir(), _active_jobs_path()
    files: list[Path] = []
    with contextlib.suppress(OSError):
        if aj_dir.is_dir():
            files.extend(sorted(aj_dir.glob("*.json")))
    if legacy.is_file():
        files.append(legacy)
    ts, live = (now if now is not None else time.time()), []
    for fp in files:
        try:
            rows = json.loads(fp.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        file_live = 0
        for j in rows if isinstance(rows, list) else []:
            if not isinstance(j, dict) or j.get("collected"):
                continue
            upd = float(j.get("updated_at") or 0.0)
            if upd > 0 and (ts - upd) > ttl_s:
                continue
            pid = j.get("pid")
            if isinstance(pid, int) and pid > 0 and not is_pid_alive(pid):
                continue
            file_live += 1
            sid = j.get("session_id")
            if sid and (job_ids is not None or session_ids is not None):
                if (job_ids is not None and j.get("job_id") not in job_ids) or (job_ids is None and (not session_ids or sid not in session_ids)):
                    continue
            live.append(j)
        if file_live == 0 and fp != legacy:
            with contextlib.suppress(OSError):
                fp.unlink()
    return live


class SprintManager:
    """Slot-counting GPU scheduler & async sprint pool (<=eff_slots STANDARD concurrently; deep exclusive)."""

    def __init__(self) -> None:
        self.session_id = f"SES-{uuid.uuid4().hex[:8]}"
        self._lock = threading.Lock()
        self._jobs_file_lock = threading.Lock()
        self._jobs: dict[str, SprintJob] = {}
        self._pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="apprentice-sprint")
        self._cpu_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="apprentice-cpu")
        self._gate_cond = threading.Condition()
        self._gate_owner: str | None = None
        self._active_slots = 0
        self._running_gpu_jobs = 0
        self._deep_active = False
        self._proc_lock_acquiring = False
        self._gate_waiters: list[tuple[int, int, int, bool]] = []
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

    @staticmethod
    def _open_proc_lock_file() -> Any | None:
        """Open advisory GPU lock file (cache dir first, per-UID temp dir fallback; 0600, O_NOFOLLOW)."""
        candidates: list[Path] = []
        with contextlib.suppress(OSError):
            candidates.append(resolve_cache_dir() / "gpu_gate.lock")
        tag = (
            str(os.getuid())
            if hasattr(os, "getuid")
            else ("".join(ch for ch in (os.environ.get("USERNAME") or os.environ.get("USER") or "user") if ch.isalnum() or ch in "._-") or "user")
        )
        with contextlib.suppress(OSError):
            candidates.append(Path(tempfile.gettempdir()) / f"apprentice_gpu_gate_{tag}.lock")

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

    def _release_proc_lock(self) -> None:
        fh, self._proc_lock_fd = self._proc_lock_fd, None
        if fh is not None:
            try:
                with contextlib.suppress(OSError):
                    self._flock_op(fh, unlock=True)
            finally:
                fh.close()

    def _sync_gate_owner(self) -> None:
        self._gate_owner = "deep" if self._deep_active else ("standard" if self._active_slots > 0 else None)

    def active_slots(self) -> int:
        with self._gate_cond:
            return 1 if self._deep_active else self._active_slots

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
        if self._deep_active or self._proc_lock_acquiring:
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
                        if need_proc_lock:
                            self._proc_lock_acquiring = True
                        self._sync_gate_owner()
                        break
                    rem = deadline - time.monotonic()
                    if rem <= 0:
                        return False, self._gate_owner or ("external_process" if self._proc_lock_acquiring else "busy")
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

    def try_acquire_gpu_slot(self, *, max_slots: int = 1, priority: int = 0) -> bool:
        """Non-blocking extra STANDARD permit while caller already holds >=1 permit."""
        cap = max(1, int(max_slots))
        with self._gate_cond:
            if self._deep_active or self._proc_lock_acquiring or self._active_slots <= 0:
                return False
            if (self._active_slots + 1) > cap:
                return False
            if any(wp < priority or (wdeep and wp <= priority) for wp, _ws, _wr, wdeep in self._gate_waiters):
                return False
            self._active_slots += 1
            self._sync_gate_owner()
            return True

    def release_gpu_batch(self, *, slots: int = 1, is_deep: bool = False) -> None:
        release_proc = False
        with self._gate_cond:
            if is_deep or self._deep_active:
                self._deep_active = False
            else:
                self._active_slots = max(0, self._active_slots - max(1, int(slots)))
            self._sync_gate_owner()
            if self._active_slots == 0 and not self._deep_active and not self._proc_lock_acquiring:
                release_proc = True
            if not release_proc:
                self._gate_cond.notify_all()
        if release_proc:
            self._release_proc_lock()
            with self._gate_cond:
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

    def has_priority_waiter(self, priority: int = 0) -> bool:
        with self._gate_cond:
            return any(p <= priority for p, _s, _r, _d in self._gate_waiters)

    def submit_batch(
        self, items: list[tuple[str, Callable[[int], dict[str, Any]], bool]], *,
        max_slots: int = 2, get_slots: Callable[[bool], int] | None = None, gate_timeout_s: float = 300.0,
    ) -> list[dict[str, Any]]:
        """Submit 1..N tasks into slot-aware pool; STANDARD fans out up to eff_slots; deep drains exclusive."""
        jobs: list[SprintJob] = []
        meta: list[dict[str, Any]] = []
        with self._lock:
            for kind, _fn, excl in items:
                jid = f"SPR-{uuid.uuid4().hex[:8]}"
                jb = SprintJob(job_id=jid, kind=kind, submitted_at=time.time(), future=Future(), status="queued")
                self._jobs[jid] = jb
                jobs.append(jb)
                meta.append({"status": "submitted", "job_id": jid, "kind": kind, "exclusive": excl, "max_slots": 1 if excl else max_slots})
        self._sync_active_jobs_file()

        def _resolve(jb: SprintJob, res: dict[str, Any]) -> None:
            if jb.future is not None and not jb.future.done():
                jb.future.set_result(res)

        def _fail_busy(rem_indices: list[int], owner: str | None) -> None:
            for idx in rem_indices:
                jb = jobs[idx]
                jb.error, jb.status = f"GPU gate busy ({owner})", "error"
                jb.result = {"status": "busy", "job_id": jb.job_id, "error": jb.error, "retry_hint": "Retry when GPU is idle or collect active jobs."}
                record_telemetry_event({"tool": jb.kind.split("[", 1)[0], "status": "busy", "deep": items[idx][2]})
                _resolve(jb, jb.result)
            self._sync_active_jobs_file()

        def _driver() -> None:
            pending = list(range(len(jobs)))
            while pending:
                is_deep = items[pending[0]][2]
                cur_cap = 1 if is_deep else (max(1, get_slots(False)) if get_slots else max(1, max_slots))
                ok, owner = self.acquire_gpu_batch(priority=1, is_deep=is_deep, timeout_s=gate_timeout_s, slots=1, max_slots=cur_cap)
                if not ok:
                    _fail_busy(pending, owner)
                    return

                if is_deep:
                    idx = pending.pop(0)
                    jobs[idx].status = "running"
                    self._sync_active_jobs_file()
                    try:
                        res = self._run_body(jobs[idx], lambda f=items[idx][1]: f(1))
                    finally:
                        self.release_gpu_batch(slots=1, is_deep=True)
                        self._sync_active_jobs_file()
                    _resolve(jobs[idx], res)
                    continue

                base_free = True
                base_held = True
                try:
                    with ThreadPoolExecutor(max_workers=max(1, max_slots)) as wx:
                        in_flight: dict[Future[dict[str, Any]], tuple[int, bool]] = {}

                        def _launch() -> None:
                            nonlocal base_free
                            cur_slots = max(1, get_slots(False)) if get_slots else max(1, max_slots)
                            while pending and not items[pending[0]][2] and len(in_flight) < cur_slots:
                                if in_flight and self.has_priority_waiter(0):
                                    return
                                if base_free:
                                    uses_base, base_free = True, False
                                elif self.try_acquire_gpu_slot(max_slots=cur_slots, priority=1):
                                    uses_base = False
                                else:
                                    return
                                i = pending.pop(0)
                                jobs[i].status = "running"
                                self._sync_active_jobs_file()
                                has_std_sib = bool(in_flight) or bool(pending and not items[pending[0]][2])
                                outer_w = max(self.active_slots(), cur_slots if (cur_slots > 1 and has_std_sib) else 1)
                                fut = wx.submit(self._run_body, jobs[i], lambda f=items[i][1], w=outer_w: f(w))
                                in_flight[fut] = (i, uses_base)

                        _launch()
                        while in_flight:
                            done, _ = wait(list(in_flight.keys()), return_when=FIRST_COMPLETED)
                            to_resolve: list[tuple[SprintJob, dict[str, Any]]] = []
                            for fut in done:
                                idx_done, used_base = in_flight.pop(fut)
                                res = fut.result()
                                if used_base:
                                    base_free = True
                                else:
                                    self.release_gpu_batch(slots=1, is_deep=False)
                                to_resolve.append((jobs[idx_done], res))
                            if pending and not items[pending[0]][2] and not self.has_priority_waiter(0):
                                _launch()
                            if base_free and base_held and (not pending or items[pending[0]][2] or self.has_priority_waiter(0)):
                                base_held = False
                                self.release_gpu_batch(slots=1, is_deep=False)
                            self._sync_active_jobs_file()
                            for jb_r, res_r in to_resolve:
                                _resolve(jb_r, res_r)
                finally:
                    if base_held:
                        self.release_gpu_batch(slots=1, is_deep=False)
                        self._sync_active_jobs_file()

        self._pool.submit(_driver)
        return meta

    def submit(
        self, kind: str, fn: Callable[[], dict[str, Any]], *, max_slots: int = 2, exclusive: bool = False,
    ) -> dict[str, Any]:
        return self.submit_batch([(kind, lambda _w: fn(), exclusive)], max_slots=max_slots)[0]

    def submit_gpu_managed(
        self, kind: str, fn: Callable[[], dict[str, Any]], *, max_slots: int = 1,
    ) -> dict[str, Any]:
        """Submit an async GPU job whose body acquires `gpu_slot()` per chunk while tracked for lifecycle safety."""
        jid = f"SPR-{uuid.uuid4().hex[:8]}"
        jb = SprintJob(job_id=jid, kind=kind, submitted_at=time.time(), future=Future(), status="queued")
        with self._lock:
            self._jobs[jid] = jb
        self._sync_active_jobs_file()

        def _worker() -> None:
            with self.track_gpu_job():
                jb.status = "running"
                self._sync_active_jobs_file()
                res = self._run_body(jb, fn)
                self._sync_active_jobs_file()
            if jb.future is not None and not jb.future.done():
                jb.future.set_result(res)

        self._pool.submit(_worker)
        return {"status": "submitted", "job_id": jid, "kind": kind, "exclusive": False, "max_slots": max(1, int(max_slots))}

    def submit_cpu(self, kind: str, fn: Callable[[], dict[str, Any]]) -> dict[str, Any]:
        """Submit a 0-GPU CPU background job (tests/validators/checks) with 0 GPU slot contention."""
        jid = f"SPR-{uuid.uuid4().hex[:8]}"
        jb = SprintJob(job_id=jid, kind=kind, submitted_at=time.time(), future=Future(), status="queued")
        with self._lock:
            self._jobs[jid] = jb
        self._sync_active_jobs_file()

        def _worker() -> None:
            jb.status = "running"
            self._sync_active_jobs_file()
            res = self._run_body(jb, fn)
            self._sync_active_jobs_file()
            if jb.future is not None and not jb.future.done():
                jb.future.set_result(res)

        self._cpu_pool.submit(_worker)
        return {"status": "submitted", "job_id": jid, "kind": kind, "exclusive": False, "max_slots": 0, "cpu_async": True}

    def register_instant_job(self, kind: str, result: dict[str, Any]) -> dict[str, Any]:
        jid = f"SPR-{uuid.uuid4().hex[:8]}"
        fut: Future[dict[str, Any]] = Future()
        fut.set_result(result)
        jb = SprintJob(job_id=jid, kind=kind, submitted_at=time.time(), future=fut, result=result, status="done")
        with self._lock:
            self._jobs[jid] = jb
        self._sync_active_jobs_file()
        return {"status": "submitted", "job_id": jid, "kind": kind, "exclusive": False, "max_slots": 0, "cpu_instant": True}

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
        for j in targets:
            if j.future is not None and j.future.done():
                completed[j.job_id] = j.result if j.result is not None else {"status": j.status, "error": j.error}
                j.collected = True
            else:
                pending.append(j.job_id)
        self._sync_active_jobs_file()
        return {"completed_count": len(completed), "pending_count": len(pending), "pending_job_ids": pending, "missing_job_ids": missing, "results": completed}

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


def _sessions_dir() -> Path:
    return resolve_cache_dir() / "sessions"


def get_session_control(session_id: str) -> dict[str, Any]:
    """Read atomic per-session On/Off control state (`enabled`, `forced`, `updated_at`)."""
    safe = "".join(ch for ch in (session_id or "") if ch.isalnum() or ch in "._-")[:64]
    if not safe:
        return {}
    p = _sessions_dir() / f"{safe}.json"
    try:
        obj = json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}
        return obj if isinstance(obj, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def resolve_gpu_gate() -> str:
    """Resolve Mode 2 GPU gate policy (`ask` default, `auto`, or `off`) fail-closed."""
    raw = (os.environ.get("APPRENTICE_GPU_GATE") or "").strip().lower()
    if not raw:
        raw = str((load_apprentice_config() or {}).get("gpu_gate") or "").strip().lower()
    return raw if raw in {"ask", "auto", "off"} else "ask"


def is_session_gpu_allowed(session_id: str, *, via_mcp: bool = False) -> bool:
    """Single-source GPU execution gate: fail-closed `False` on MCP Turn 1 under `ask`, `True` for direct Python/CLI unless `off`."""
    gate = resolve_gpu_gate()
    if gate == "off":
        return False
    ctrl = get_session_control(session_id)
    if "gpu_enabled" in ctrl:
        return bool(ctrl["gpu_enabled"])
    if "enabled" in ctrl:
        return bool(ctrl["enabled"])
    return False if (via_mcp and gate == "ask") else True


def set_session_control(
    session_id: str, *, enabled: bool | None = None, gpu_enabled: bool | None = None,
    forced: bool | None = None, declined: bool | None = None, pid: int | None = None,
) -> dict[str, Any]:
    """Persist per-session 2-axis (`enabled`, `gpu_enabled`) state atomically (0600, RO-safe)."""
    safe = "".join(ch for ch in (session_id or "") if ch.isalnum() or ch in "._-")[:64]
    if not safe:
        return {}
    cur = get_session_control(safe)
    if enabled is not None:
        cur["enabled"] = bool(enabled)
    if gpu_enabled is not None:
        cur["gpu_enabled"] = bool(gpu_enabled)
    if forced is not None:
        cur["forced"] = bool(forced)
    if declined is not None:
        cur["declined"] = bool(declined)
    if pid is not None and int(pid) > 0:
        cur["pid"] = int(pid)
    cur["session_id"] = safe
    cur["updated_at"] = round(time.time(), 3)
    p = _sessions_dir() / f"{safe}.json"
    with contextlib.suppress(OSError):
        p.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(p, cur)
    return cur


def _telemetry_path() -> Path:
    return resolve_cache_dir() / "telemetry.jsonl"


def parse_utc_iso(ts_str: str) -> float | None:
    """DST-safe UTC ISO-8601 timestamp parser."""
    try:
        return float(calendar.timegm(time.strptime(ts_str, "%Y-%m-%dT%H:%M:%SZ")))
    except (ValueError, TypeError):
        return None


def record_telemetry_event(event: dict[str, Any]) -> None:
    """Append one compact wave- and tier-tagged telemetry event (0600, pure JSONL)."""
    path = _telemetry_path()
    now_ep = time.time()
    row = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now_ep)),
        "ts_epoch": round(now_ep, 3),
        "session_id": _GLOBAL_SPRINT_MANAGER.session_id,
        "wave": get_active_wave(),
        "tier": "0-GPU",
        **event,
    }
    try:
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, separators=(",", ":")) + "\n")
        os.chmod(path, 0o600)
    except OSError:
        pass


def _read_telemetry_tail_lines(path: Path, limit: int = 500, max_bytes: int = 512 * 1024) -> list[str]:
    size = path.stat().st_size
    with path.open("rb") as fh:
        if size > max_bytes:
            fh.seek(size - max_bytes)
            fh.readline()
        data = fh.read()
    return data.decode("utf-8", errors="replace").splitlines()[-limit:]


def summarize_goal_metrics(
    limit: int = 500,
    *,
    since_ts: float | None = None,
    after_ts: float | None = None,
    until_ts: float | None = None,
    session_id: str | None = None,
    session_ids: set[str] | None = None,
    exclude_session_ids: set[str] | None = None,
    now: float | None = None,
) -> dict[str, Any]:
    """Compute honest net/weighted goal summary (lifetime, conversation, or delta window)."""
    empty = {
        "calls": 0, "ok_calls": 0, "partial_calls": 0, "error_calls": 0, "standard_calls": 0, "deep_calls": 0,
        "net_tokens_saved": 0, "weighted_tokens_saved": 0, "native_baseline_tokens": 0, "net_savings_pct": None,
        "gpu_elapsed_s": 0.0, "median_standard_s": 0.0, "verified_pct": None, "handoffs": 0,
        "by_tool": {"read": 0, "draft": 0, "review": 0}, "by_mode": {}, "by_wave": {}, "recent_failure": False,
    }
    path = _telemetry_path()
    if not path.is_file():
        return empty
    cur_ts = now if now is not None else time.time()
    try:
        lines = _read_telemetry_tail_lines(path, limit=limit)
    except OSError:
        return {**empty, "error": "telemetry_read_failed"}

    std_lat: list[float] = []
    ok_cnt = part_cnt = err_cnt = deep_cnt = std_cnt = 0
    net_tok = w_tok = nat_base = net_with_base = 0
    ver_total = ver_ok = handoffs = 0
    gpu_s = 0.0
    by_tool = {"read": 0, "draft": 0, "review": 0}
    by_mode: dict[str, int] = {}
    by_wave: dict[str, int] = {}
    recent_fail = False
    for ln in lines:
        if not ln.strip():
            continue
        try:
            r = json.loads(ln)
        except json.JSONDecodeError:
            continue
        row_ts = float(r["ts_epoch"]) if isinstance(r.get("ts_epoch"), (int, float)) else parse_utc_iso(str(r.get("ts") or ""))
        if since_ts is not None and (row_ts is None or row_ts < since_ts):
            continue
        if after_ts is not None and (row_ts is None or row_ts <= after_ts):
            continue
        if until_ts is not None and (row_ts is None or row_ts > until_ts):
            continue
        if session_id is not None and r.get("session_id") != session_id:
            continue
        if session_ids is not None and r.get("session_id") not in session_ids:
            continue
        if exclude_session_ids and r.get("session_id") in exclude_session_ids:
            continue
        st = str(r.get("status") or "ok")
        if st in {"handoff", "handoff_to_cloud", "native_cheaper", "wave_disabled"}:
            handoffs += 1
            continue
        tool = str(r.get("tool") or "")
        if tool in by_tool:
            by_tool[tool] += 1
        m_tag = str(r.get("mode") or "")
        if m_tag:
            by_mode[m_tag] = by_mode.get(m_tag, 0) + 1
        w_tag = str(r.get("wave") or "")
        if w_tag:
            by_wave[w_tag] = by_wave.get(w_tag, 0) + 1
        if st in {"timeout", "error", "busy"}:
            err_cnt += 1
            recent_fail = recent_fail or (row_ts is not None and (cur_ts - row_ts) <= 300.0)
            continue
        if st in {"partial", "needs_review"}:
            part_cnt += 1
        else:
            ok_cnt += 1
        if r.get("deep"):
            deep_cnt += 1
        else:
            std_cnt += 1
            if isinstance(r.get("elapsed_s"), (int, float)) and r["elapsed_s"] > 0:
                std_lat.append(float(r["elapsed_s"]))
        if isinstance(r.get("gpu_elapsed_s"), (int, float)):
            gpu_s += float(r["gpu_elapsed_s"])
        r_net = int(r["net_tokens_saved"]) if "net_tokens_saved" in r else max(0, int(r.get("cloud_tokens_saved_est") or 0))
        r_wtok = int(r["weighted_tokens_saved"]) if "weighted_tokens_saved" in r else r_net
        r_nbase = int(r["native_baseline_tokens"]) if "native_baseline_tokens" in r else max(0, int(r.get("cloud_baseline_tokens_est") or 0))
        net_tok += r_net
        w_tok += r_wtok
        if r_nbase > 0:
            nat_base += r_nbase
            net_with_base += r_net
        vc, fc = int(r.get("verified_count") or 0), int(r.get("flagged_count") or 0)
        ver_ok, ver_total = ver_ok + vc, ver_total + vc + fc
    net_pct = round(100.0 * net_with_base / nat_base, 1) if nat_base > 0 else None
    return {
        "calls": ok_cnt + part_cnt + err_cnt, "ok_calls": ok_cnt, "partial_calls": part_cnt, "error_calls": err_cnt,
        "standard_calls": std_cnt, "deep_calls": deep_cnt,
        "net_tokens_saved": net_tok, "weighted_tokens_saved": w_tok, "native_baseline_tokens": nat_base,
        "net_savings_pct": net_pct, "gpu_elapsed_s": round(gpu_s, 1),
        "median_standard_s": round(statistics.median(std_lat), 2) if std_lat else 0.0,
        "verified_pct": round(100.0 * ver_ok / ver_total, 1) if ver_total > 0 else None,
        "handoffs": handoffs, "by_tool": by_tool, "by_mode": by_mode, "by_wave": by_wave, "recent_failure": recent_fail,
    }


def _fmt_tool_counts(by_tool: dict[str, int], *, plus: bool = False) -> str:
    pfx = "+" if plus else ""
    parts = [f"{pfx}{by_tool.get(k, 0)} {k}" for k in ("read", "draft", "review") if by_tool.get(k, 0) > 0]
    return ", ".join(parts) if parts else ("0 calls" if not plus else "no new calls")


def _ledger_head_and_net(profile_dict: dict[str, Any], metrics: dict[str, Any]) -> tuple[str, int, int]:
    if str(profile_dict.get("wave") or "") == "0" or profile_dict.get("tier") == "0-GPU":
        head = "WAVE 0 (0-GPU)"
    else:
        v_sfx = ", degraded_offload" if profile_dict.get("vram_regime") == "degraded_offload" else ""
        head = f"{profile_dict.get('state', 'OFFLINE')} ({profile_dict.get('model_id', 'none')}, Tier {profile_dict.get('tier', 'S')}, ctx={profile_dict.get('context_length', 0)}{v_sfx})"
    net = int(metrics.get("net_tokens_saved", 0) or 0)
    wtok = int(metrics.get("weighted_tokens_saved", net) or 0)
    return head, net, wtok


def format_conv_summary_clause(conv_metrics: dict[str, Any]) -> str:
    """Format the shared 'Conv: X ok, Y partial, Z err (...) · Net +N tok ...' ledger clause."""
    net = int(conv_metrics.get("net_tokens_saved", 0) or 0)
    wtok = int(conv_metrics.get("weighted_tokens_saved", net) or 0)
    vp = conv_metrics.get("verified_pct")
    anc = f" · Anchored {vp}%" if vp is not None else ""
    wt_sfx = f" ({wtok:+,} wtok)" if wtok != net else ""
    tools_s = f" ({_fmt_tool_counts(conv_metrics.get('by_tool') or {})})" if conv_metrics.get("calls", 0) > 0 else ""
    return (
        f"Conv: {conv_metrics.get('ok_calls', 0)} ok, {conv_metrics.get('partial_calls', 0)} partial, "
        f"{conv_metrics.get('error_calls', 0)} err{tools_s} · Net {net:+,} tok{wt_sfx}{anc}"
    )


def format_conversation_ledger(
    profile_dict: dict[str, Any], conv_metrics: dict[str, Any], delta_metrics: dict[str, Any] | None = None,
) -> str:
    """Honest 2-line conversation-wide + since-last-report Ledger summary."""
    head, _net, _wtok = _ledger_head_and_net(profile_dict, conv_metrics)
    line1 = f"{head} | {format_conv_summary_clause(conv_metrics)}"
    if delta_metrics is None:
        return line1
    if delta_metrics.get("calls", 0) == 0:
        return f"{line1}\nSince Last Report: no new Apprentice calls"
    dnet = int(delta_metrics.get("net_tokens_saved", 0) or 0)
    dwt = int(delta_metrics.get("weighted_tokens_saved", dnet) or 0)
    dwt_sfx = f" ({dwt:+,} wtok)" if dwt != dnet else ""
    dgpu = float(delta_metrics.get("gpu_elapsed_s", 0.0) or 0.0)
    return f"{line1}\nSince Last Report: {_fmt_tool_counts(delta_metrics.get('by_tool') or {}, plus=True)} · Net {dnet:+,} tok{dwt_sfx} · {dgpu:.1f}s GPU"


def format_ledger_status_line(
    profile_dict: dict[str, Any], metrics: dict[str, Any], *, session_only: bool = False,
) -> str:
    """One-line human-readable status (honest net savings; session_only emits Session form)."""
    head, net, wtok = _ledger_head_and_net(profile_dict, metrics)
    err_c = metrics.get("error_calls", 0)
    net_pct = metrics.get("net_savings_pct")
    pct_val = f"{net_pct:.1f}% net" if (net_pct is not None and metrics.get("calls", 0) > 0) else ""
    if session_only:
        wt_sfx = f", {wtok:+,} wtok" if wtok != net else ""
        pct_sfx = f", {pct_val}" if pct_val else ""
        return f"{head} | Session: {metrics.get('ok_calls', 0)} ok, {metrics.get('partial_calls', 0)} partial, {err_c} err (Net {net:+,} tok{wt_sfx}{pct_sfx})"
    err_s, pct_s = (f" ({err_c} err)" if err_c else ""), (f" ({pct_val})" if pct_val else "")
    vp = metrics.get("verified_pct")
    return f"{head} | Calls={metrics.get('calls', 0)}{err_s} · Net {net:+,} tok{pct_s} · Med={metrics.get('median_standard_s', 0.0)}s · Anchored={f'{vp}%' if vp is not None else 'n/a'}"
