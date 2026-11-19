"""Agile-Sprint parallel job pool & goal-aligned telemetry for Apprentice v3.0.

Replaces single-model clean/corrected vanity metrics with metrics aligned to
Apprentice's 4 Core Goals:
  1. Active Offload Volume (are we actually using the sidecar?)
  2. Estimated Cloud Tokens Saved (raw input + output offloaded - compact summary returned)
  3. Median Latency (target <15s for STANDARD lightwork)
  4. Deterministic First-Pass Verified Rate (accuracy without heavy repair loops)
"""
from __future__ import annotations

import json
import os
import statistics
import threading
import time
import uuid
from concurrent.futures import Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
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


class SprintManager:
    """Slot-governed async sprint executor supporting 1-turn parallel fan-out."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[str, SprintJob] = {}
        self._pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="apprentice-sprint")
        self._deep_lock = threading.Lock()
        self._slot_semaphores: dict[int, threading.Semaphore] = {}

    def _get_slot_semaphore(self, max_slots: int) -> threading.Semaphore:
        cap = max(1, int(max_slots))
        with self._lock:
            sem = self._slot_semaphores.get(cap)
            if sem is None:
                sem = threading.Semaphore(cap)
                self._slot_semaphores[cap] = sem
            return sem

    def submit(
        self,
        kind: str,
        fn: Callable[[], dict[str, Any]],
        *,
        max_slots: int = 2,
        exclusive: bool = False,
    ) -> dict[str, Any]:
        """Submit a task to the slot-governed background sprint pool."""
        job_id = f"SPR-{uuid.uuid4().hex[:8]}"
        job = SprintJob(job_id=job_id, kind=kind, submitted_at=time.time(), status="queued")

        def _wrapped() -> dict[str, Any]:
            if exclusive:
                with self._deep_lock:
                    job.status = "running"
                    return self._run_body(job, fn)
            sem = self._get_slot_semaphore(max_slots)
            with sem:
                job.status = "running"
                return self._run_body(job, fn)

        with self._lock:
            self._jobs[job_id] = job
            job.future = self._pool.submit(_wrapped)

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
        """Barrier-collect one, many, or all active sprint jobs cleanly."""
        with self._lock:
            ids = list(job_ids) if job_ids else list(self._jobs.keys())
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
            else:
                pending.append(j.job_id)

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
                {
                    "job_id": j.job_id,
                    "kind": j.kind,
                    "status": j.status,
                    "age_s": round(time.time() - j.submitted_at, 1),
                }
                for j in self._jobs.values()
            ]


_GLOBAL_SPRINT_MANAGER = SprintManager()


def get_sprint_manager() -> SprintManager:
    return _GLOBAL_SPRINT_MANAGER


def _telemetry_path() -> Path:
    return resolve_cache_dir() / "telemetry.jsonl"


def record_telemetry_event(event: dict[str, Any]) -> None:
    """Append one compact goal-aligned telemetry event (0600, pure JSONL)."""
    path = _telemetry_path()
    row = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        **event,
    }
    try:
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, separators=(",", ":")) + "\n")
        os.chmod(path, 0o600)
    except OSError:
        pass


def summarize_goal_metrics(limit: int = 500) -> dict[str, Any]:
    """Compute goal-aligned summary: offload volume, tokens saved, median latency, verified %."""
    path = _telemetry_path()
    if not path.is_file():
        return {
            "calls": 0,
            "standard_calls": 0,
            "deep_calls": 0,
            "cloud_tokens_saved_est": 0,
            "median_standard_s": 0.0,
            "verified_pct": 100.0,
            "handoffs": 0,
        }

    rows: list[dict[str, Any]] = []
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()[-limit:]
        for ln in lines:
            if ln.strip():
                rows.append(json.loads(ln))
    except (OSError, json.JSONDecodeError):
        return {"calls": 0, "error": "telemetry_read_failed"}

    std_lat: list[float] = []
    deep_cnt = 0
    std_cnt = 0
    saved_tok = 0
    ver_total = 0
    ver_ok = 0
    handoffs = 0

    for r in rows:
        if r.get("status") == "handoff_to_cloud":
            handoffs += 1
            continue
        if r.get("deep"):
            deep_cnt += 1
        else:
            std_cnt += 1
            if isinstance(r.get("elapsed_s"), (int, float)) and r["elapsed_s"] > 0:
                std_lat.append(float(r["elapsed_s"]))
        saved_tok += max(0, int(r.get("cloud_tokens_saved_est") or 0))
        vc = int(r.get("verified_count") or 0)
        fc = int(r.get("flagged_count") or 0)
        ver_ok += vc
        ver_total += vc + fc

    total_calls = std_cnt + deep_cnt
    return {
        "calls": total_calls,
        "standard_calls": std_cnt,
        "deep_calls": deep_cnt,
        "cloud_tokens_saved_est": saved_tok,
        "median_standard_s": round(statistics.median(std_lat), 2) if std_lat else 0.0,
        "verified_pct": round(100.0 * ver_ok / ver_total, 1) if ver_total > 0 else 100.0,
        "handoffs": handoffs,
    }


def format_ledger_status_line(profile_dict: dict[str, Any], metrics: dict[str, Any]) -> str:
    """One-line human-readable status for Project State Ledger."""
    state = profile_dict.get("state", "OFFLINE")
    model = profile_dict.get("model_id", "none")
    ctx = profile_dict.get("context_length", 0)
    tier = profile_dict.get("tier", "S")
    calls = metrics.get("calls", 0)
    saved = metrics.get("cloud_tokens_saved_est", 0)
    med = metrics.get("median_standard_s", 0.0)
    vpct = metrics.get("verified_pct", 100.0)
    return (
        f"{state} ({model}, Tier {tier}, ctx={ctx}) | "
        f"Calls={calls} · Saved~{saved:,} tok · Med={med}s · Verified={vpct}%"
    )
