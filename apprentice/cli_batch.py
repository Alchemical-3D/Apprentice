"""Headless batch manifest worker for Apprentice (`apprentice batch`).

Pure Python 3.10+ stdlib; lazy-imported by `apprentice.__main__` so the
`apprentice hook` fast-path incurs zero extra import overhead.
"""
from __future__ import annotations

import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

from .cli_headless import (
    EXIT_ERROR,
    EXIT_FINDINGS,
    EXIT_OK,
    GPU_POLICIES,
    classify_exit_code,
    redact_payload,
    resolve_gpu_policy,
    validate_safe_cli_path,
)

ALLOWED_BATCH_COMMANDS = frozenset({"read", "review", "status"})
MAX_BATCH_MANIFEST_BYTES = 256 * 1024  # 256 KiB fail-closed manifest cap
MAX_BATCH_JOBS = 64
MAX_BATCH_WORKERS = 8

_POLICY_RANK = {"off": 0, "auto": 1, "require": 2}
_JOB_ID_RE = re.compile(r"^[A-Za-z0-9._:/-]{1,64}$")


def _parse_manifest_text(raw_text: str) -> tuple[list[dict[str, Any]] | None, str | None, str]:
    """Parse JSON (`{"jobs": [...]}` or `[...]`) or JSONL manifest text fail-closed."""
    if len(raw_text.encode("utf-8")) > MAX_BATCH_MANIFEST_BYTES:
        return None, f"Manifest exceeds {MAX_BATCH_MANIFEST_BYTES} byte cap.", "unknown"
    raw_text = raw_text.lstrip("\ufeff")
    stripped = raw_text.strip()
    if not stripped:
        return None, "Manifest is empty.", "unknown"

    # Try standard JSON first (object with "jobs" or top-level array).
    if stripped.startswith("{") or stripped.startswith("["):
        try:
            parsed = json.loads(stripped)
            if isinstance(parsed, dict):
                jobs = parsed.get("jobs")
                if not isinstance(jobs, list):
                    return None, "JSON manifest object must contain a 'jobs' list.", "json"
                return jobs, None, "json"
            if isinstance(parsed, list):
                return parsed, None, "json"
            return None, "JSON manifest must be an object with 'jobs' or a list of job dicts.", "json"
        except json.JSONDecodeError as exc:
            # If it starts with '{' and has multiple lines, fall through to JSONL parser.
            if "\n" not in stripped:
                return None, f"Invalid JSON manifest: {exc}", "json"

    # JSONL fallback: one JSON object per non-empty, non-comment line.
    jobs_out: list[dict[str, Any]] = []
    for lineno, line in enumerate(raw_text.splitlines(), start=1):
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        try:
            item = json.loads(s)
        except json.JSONDecodeError as exc:
            return None, f"Invalid JSONL at line {lineno}: {exc}", "jsonl"
        if not isinstance(item, dict):
            return None, f"JSONL line {lineno} must be a JSON object.", "jsonl"
        jobs_out.append(item)
    if not jobs_out:
        return None, "Manifest contains no jobs.", "jsonl"
    return jobs_out, None, "jsonl"


def _validate_jobs(
    raw_jobs: list[Any],
    *,
    batch_gpu_policy: str,
    default_repo: str | None = None,
) -> tuple[list[dict[str, Any]] | None, str | None]:
    if not raw_jobs:
        return None, "Manifest contains 0 jobs."
    if len(raw_jobs) > MAX_BATCH_JOBS:
        return None, f"Manifest has {len(raw_jobs)} jobs; maximum allowed is {MAX_BATCH_JOBS}."

    batch_rank = _POLICY_RANK.get(batch_gpu_policy, 1)
    seen_ids: set[str] = set()
    validated: list[dict[str, Any]] = []

    for idx, item in enumerate(raw_jobs):
        if not isinstance(item, dict):
            return None, f"Job #{idx + 1} must be a JSON object."

        cmd = str(item.get("cmd") or "").strip().lower()
        if cmd not in ALLOWED_BATCH_COMMANDS:
            allowed = ", ".join(sorted(ALLOWED_BATCH_COMMANDS))
            return None, f"Job #{idx + 1} has disallowed cmd '{cmd}'. Allowed: {allowed}."

        raw_id = item.get("id")
        job_id = f"job_{idx + 1}" if raw_id is None else str(raw_id).strip()
        if not _JOB_ID_RE.match(job_id):
            return None, f"Job #{idx + 1} has invalid id '{job_id}'."
        if job_id in seen_ids:
            return None, f"Duplicate job id '{job_id}'."
        seen_ids.add(job_id)

        job_pol = str(item.get("gpu_policy") or batch_gpu_policy).strip().lower()
        if job_pol not in GPU_POLICIES:
            return None, f"Job '{job_id}' has invalid gpu_policy '{job_pol}'."
        if _POLICY_RANK[job_pol] > batch_rank:
            return None, (
                f"Job '{job_id}' attempted GPU policy escalation "
                f"('{job_pol}' > batch '{batch_gpu_policy}')."
            )

        job_api_url = item.get("api_url")
        if job_api_url is not None:
            if not isinstance(job_api_url, str) or not job_api_url.strip():
                return None, f"Job '{job_id}' has invalid api_url."
            from .safety import validate_loopback_url

            try:
                job_api_url = validate_loopback_url(job_api_url.strip())
            except ValueError as exc:
                return None, f"Job '{job_id}' rejected non-loopback api_url: {exc}"

        spec: dict[str, Any] = {
            "index": idx,
            "id": job_id,
            "cmd": cmd,
            "gpu_policy": job_pol,
            "repo": item.get("repo") if item.get("repo") is not None else default_repo,
            "api_url": job_api_url,
        }

        if cmd == "read":
            files = item.get("files")
            if files is None:
                files = []
            if not isinstance(files, list) or not all(isinstance(f, str) for f in files):
                return None, f"Job '{job_id}' (read) 'files' must be a list of strings."
            mode = item.get("mode")
            if mode is not None and str(mode) not in {"outline", "extract", "sieve", "slice", "auto", "answer", "map"}:
                return None, f"Job '{job_id}' (read) has invalid mode '{mode}'."
            spec.update({
                "task": str(item.get("task") or ""),
                "mode": None if mode is None else str(mode),
                "files": list(files),
                "include_git_diff": bool(item.get("include_git_diff", False)),
                "deep": bool(item.get("deep", False)),
            })
        elif cmd == "review":
            if not spec["repo"] or not isinstance(spec["repo"], str):
                return None, f"Job '{job_id}' (review) requires a string 'repo'."
            files = item.get("files")
            if files is None:
                files = []
            if not isinstance(files, list) or not all(isinstance(f, str) for f in files):
                return None, f"Job '{job_id}' (review) 'files' must be a list of strings."
            spec.update({
                "files": list(files),
                "include_git_diff": bool(item.get("include_git_diff", True)),
                "focus": str(item.get("focus") or ""),
                "deep": bool(item.get("deep", False)),
            })
        elif cmd == "status":
            spec.update({
                "check": bool(item.get("check", True)),
                "require_gpu": bool(item.get("require_gpu", False)),
            })

        validated.append(spec)
    return validated, None


def load_batch_manifest(
    manifest_path: str,
    *,
    batch_gpu_policy: str = "auto",
    default_repo: str | None = None,
    stdin_text: str | None = None,
) -> tuple[list[dict[str, Any]] | None, str | None, str]:
    """Load and validate a JSON or JSONL batch manifest from path or stdin (`-`)."""
    if batch_gpu_policy not in GPU_POLICIES:
        return None, f"Invalid --gpu-policy '{batch_gpu_policy}'.", "unknown"

    if manifest_path == "-":
        if stdin_text is not None:
            raw_text = stdin_text
        else:
            raw_bytes = sys.stdin.buffer.read(MAX_BATCH_MANIFEST_BYTES + 1)
            if len(raw_bytes) > MAX_BATCH_MANIFEST_BYTES:
                return None, f"Stdin manifest exceeds {MAX_BATCH_MANIFEST_BYTES} byte cap.", "unknown"
            try:
                raw_text = raw_bytes.decode("utf-8")
            except UnicodeDecodeError as exc:
                return None, f"Stdin manifest is not valid UTF-8: {exc}", "unknown"
    else:
        resolved, err = validate_safe_cli_path(manifest_path, must_exist=True, label="Manifest")
        if err or resolved is None:
            return None, err or "Invalid manifest path.", "unknown"
        try:
            with resolved.open("rb") as fh:
                raw_bytes = fh.read(MAX_BATCH_MANIFEST_BYTES + 1)
            if len(raw_bytes) > MAX_BATCH_MANIFEST_BYTES:
                return None, f"Manifest exceeds {MAX_BATCH_MANIFEST_BYTES} byte cap.", "unknown"
            raw_text = raw_bytes.decode("utf-8-sig")
        except (OSError, UnicodeDecodeError) as exc:
            return None, f"Failed reading manifest '{manifest_path}': {exc}", "unknown"

    raw_jobs, parse_err, fmt_detected = _parse_manifest_text(raw_text)
    if parse_err or raw_jobs is None:
        return None, parse_err or "Invalid manifest.", fmt_detected

    jobs, val_err = _validate_jobs(raw_jobs, batch_gpu_policy=batch_gpu_policy, default_repo=default_repo)
    if val_err or jobs is None:
        return None, val_err or "Invalid manifest jobs.", fmt_detected
    return jobs, None, fmt_detected


def _resolve_worker_count(raw_workers: str | int, *, job_count: int, fail_fast: bool, gpu_policy: str) -> tuple[int, str | None]:
    if fail_fast:
        return 1, None
    if isinstance(raw_workers, str) and raw_workers.strip().lower() == "auto":
        cap = 4 if gpu_policy == "off" else 2
        return max(1, min(job_count, cap)), None
    if isinstance(raw_workers, bool):
        return 1, f"Invalid --max-workers '{raw_workers}'. Expected 'auto' or 1..{MAX_BATCH_WORKERS}."
    try:
        n = int(raw_workers)
    except (TypeError, ValueError):
        return 1, f"Invalid --max-workers '{raw_workers}'. Expected 'auto' or 1..{MAX_BATCH_WORKERS}."
    if n < 1 or n > MAX_BATCH_WORKERS:
        return 1, f"--max-workers must be between 1 and {MAX_BATCH_WORKERS} (got {n})."
    return min(job_count, n), None


def _execute_single_job(
    spec: dict[str, Any],
    *,
    default_api_url: str | None,
    prechecked_gpu_ok: bool | None,
) -> dict[str, Any]:
    from .capabilities import is_wave_enabled
    from .core import run_read, run_review, run_runtime

    t0 = time.perf_counter()
    cmd = spec["cmd"]
    api_url = spec.get("api_url") or default_api_url
    job_pol = spec["gpu_policy"]

    if job_pol == "off":
        gpu_ok: bool | None = False
        pol_err: dict[str, Any] | None = None
    elif job_pol == "require" and prechecked_gpu_ok is True and not spec.get("api_url"):
        gpu_ok, pol_err = True, None
    else:
        gpu_ok, pol_err = resolve_gpu_policy(job_pol, api_url=api_url)

    res: dict[str, Any]
    if pol_err is not None:
        res = pol_err
    else:
        try:
            if cmd == "read":
                eff_mode = spec["mode"] if spec["mode"] else ("auto" if is_wave_enabled("1") else "extract")
                res = run_read(
                    task=spec["task"],
                    mode=eff_mode,
                    files=spec["files"],
                    repo=spec["repo"],
                    include_git_diff=spec["include_git_diff"],
                    deep=spec["deep"],
                    async_job=False,
                    api_url=api_url,
                    gpu_allowed=gpu_ok,
                )
            elif cmd == "review":
                res = run_review(
                    repo=spec["repo"],
                    files=spec["files"],
                    include_git_diff=spec["include_git_diff"],
                    focus=spec["focus"],
                    deep=spec["deep"],
                    async_job=False,
                    api_url=api_url,
                    gpu_allowed=gpu_ok,
                )
            elif cmd == "status":
                res = run_runtime(action="status", api_url=api_url)
            else:
                res = {"status": "error", "reason": f"Unsupported batch cmd '{cmd}'."}
        except (ValueError, OSError) as exc:
            res = {"status": "error", "reason": str(exc)}

    rc = classify_exit_code(
        cmd,
        res,
        check_mode=bool(spec.get("check", False)),
        require_gpu=bool(spec.get("require_gpu", False)),
    )
    elapsed_s = round(time.perf_counter() - t0, 4)
    return {
        "index": spec["index"],
        "id": spec["id"],
        "cmd": cmd,
        "status": str(res.get("status") or "error"),
        "exit_code": rc,
        "elapsed_s": elapsed_s,
        "result": redact_payload(res),
    }


def run_batch(
    *,
    manifest_path: str,
    gpu_policy: str = "auto",
    max_workers: str | int = "auto",
    fail_fast: bool = False,
    default_repo: str | None = None,
    api_url: str | None = None,
    stdin_text: str | None = None,
) -> dict[str, Any]:
    """Execute a validated JSON/JSONL batch manifest with bounded concurrency and fail-closed rollup."""
    t0 = time.perf_counter()
    jobs, err, manifest_fmt = load_batch_manifest(
        manifest_path,
        batch_gpu_policy=gpu_policy,
        default_repo=default_repo,
        stdin_text=stdin_text,
    )
    if err or jobs is None:
        return {
            "status": "error",
            "exit_code": EXIT_ERROR,
            "manifest_format": manifest_fmt,
            "reason": err or "Invalid batch manifest.",
            "jobs_total": 0,
            "results": [],
        }

    eff_workers, w_err = _resolve_worker_count(
        max_workers, job_count=len(jobs), fail_fast=fail_fast, gpu_policy=gpu_policy
    )
    if w_err:
        return {
            "status": "error",
            "exit_code": EXIT_ERROR,
            "manifest_format": manifest_fmt,
            "reason": w_err,
            "jobs_total": len(jobs),
            "results": [],
        }

    # Single up-front GPU readiness check when batch requires GPU.
    prechecked_gpu_ok: bool | None = None
    if gpu_policy == "require":
        prechecked_gpu_ok, pol_err = resolve_gpu_policy("require", api_url=api_url)
        if pol_err is not None:
            return {
                **pol_err,
                "exit_code": EXIT_ERROR,
                "manifest_format": manifest_fmt,
                "jobs_total": len(jobs),
                "results": [],
            }

    ordered: list[dict[str, Any] | None] = [None] * len(jobs)
    aborted = False

    if eff_workers == 1:
        for spec in jobs:
            if aborted:
                ordered[spec["index"]] = {
                    "index": spec["index"],
                    "id": spec["id"],
                    "cmd": spec["cmd"],
                    "status": "skipped",
                    "exit_code": EXIT_OK,
                    "elapsed_s": 0.0,
                    "result": {"status": "skipped", "reason": "Skipped due to --fail-fast."},
                }
                continue
            item = _execute_single_job(spec, default_api_url=api_url, prechecked_gpu_ok=prechecked_gpu_ok)
            ordered[spec["index"]] = item
            if fail_fast and item["exit_code"] != EXIT_OK:
                aborted = True
    else:
        with ThreadPoolExecutor(max_workers=eff_workers, thread_name_prefix="apprentice-batch") as pool:
            fut_map = {
                pool.submit(_execute_single_job, spec, default_api_url=api_url, prechecked_gpu_ok=prechecked_gpu_ok): spec
                for spec in jobs
            }
            for fut in as_completed(fut_map):
                spec = fut_map[fut]
                try:
                    ordered[spec["index"]] = fut.result()
                except Exception as exc:  # noqa: BLE001 — isolate unexpected worker exception
                    ordered[spec["index"]] = {
                        "index": spec["index"],
                        "id": spec["id"],
                        "cmd": spec["cmd"],
                        "status": "error",
                        "exit_code": EXIT_ERROR,
                        "elapsed_s": 0.0,
                        "result": {"status": "error", "reason": str(exc)},
                    }

    results = [r for r in ordered if r is not None]
    counts = {
        "ok": sum(1 for r in results if r["status"] != "skipped" and r["exit_code"] == EXIT_OK),
        "findings": sum(1 for r in results if r["exit_code"] == EXIT_FINDINGS),
        "error": sum(1 for r in results if r["exit_code"] == EXIT_ERROR),
        "skipped": sum(1 for r in results if r["status"] == "skipped"),
    }
    agg_rc = max((int(r["exit_code"]) for r in results), default=EXIT_OK)
    agg_status = "ok" if agg_rc == EXIT_OK else ("partial" if agg_rc == EXIT_FINDINGS else "error")

    return {
        "status": agg_status,
        "exit_code": agg_rc,
        "manifest_format": manifest_fmt,
        "gpu_policy": gpu_policy,
        "max_workers": eff_workers,
        "fail_fast": bool(fail_fast),
        "fail_fast_aborted": aborted,
        "jobs_total": len(jobs),
        "counts": counts,
        "metrics": {"elapsed_s": round(time.perf_counter() - t0, 4)},
        "results": results,
    }
