"""Thin evaluation-edge compatibility adapter for legacy continuity bridge packs.

Runs exclusively on the MCP/JSON-RPC evaluation edge (adds 0 tokens to Pi Turn 1).
"""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

from apprentice.core.router import RuntimeState, decide_and_execute
from apprentice.core.safety import ContainmentError, redact_secrets, resolve_contained_path
from apprentice.core.sieve import sieve_text


class EvalCompatBridge:
    """Routes legacy `apprentice_review` / `apprentice_runtime` JSON-RPC calls cleanly."""

    def __init__(self, runtime: RuntimeState) -> None:
        self.runtime = runtime
        self._pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="apprentice-eval")
        self._jobs: dict[str, Future[dict[str, Any]]] = {}
        self._lock = threading.Lock()

    def handle_review(self, args: dict[str, Any]) -> dict[str, Any]:
        if bool(args.get("async_job")):
            job_id = f"job_{uuid.uuid4().hex[:8]}"
            fut = self._pool.submit(self._run_review_sync, dict(args))
            with self._lock:
                self._jobs[job_id] = fut
            return {"ok": True, "status": "submitted", "job_id": job_id, "kind": "review"}
        return self._run_review_sync(args)

    def _run_review_sync(self, args: dict[str, Any]) -> dict[str, Any]:
        repo = Path(str(args.get("repo") or os.getcwd())).resolve()
        focus = str(args.get("focus") or "").strip()
        files = args.get("files") or []
        if isinstance(files, str):
            files = [files]
        include_diff = bool(args.get("include_git_diff", not focus))

        sections: list[str] = []
        tests_ok = True
        for part in [p.strip() for p in focus.split("+") if p.strip()]:
            if part.startswith("tests:"):
                target = part.split(":", 1)[1].strip()
                try:
                    resolved = resolve_contained_path(repo, target)
                except ContainmentError as exc:
                    tests_ok = False
                    sections.append(f"[tests:blocked] {exc}")
                    continue
                cmd = (
                    [sys.executable, "-B", "-m", "unittest", "discover", "-s", str(resolved)]
                    if resolved.is_dir()
                    else [sys.executable, "-B", "-m", "unittest", str(resolved)]
                )
                try:
                    proc = subprocess.run(cmd, cwd=str(repo), capture_output=True, text=True, timeout=30.0, check=False)
                    raw_out, _ = redact_secrets((proc.stdout + "\n" + proc.stderr).strip())
                    sieved, _, _ = sieve_text(raw_out)
                    tests_ok = tests_ok and (proc.returncode == 0)
                    sections.append(f"=== tests:{target} (rc={proc.returncode}) ===\n{sieved}")
                except (OSError, subprocess.SubprocessError) as exc:
                    tests_ok = False
                    sections.append(f"[tests:error] {exc}")

        if include_diff or files:
            res = decide_and_execute(
                {
                    "action": "read",
                    "repo": str(repo),
                    "paths": list(files),
                    "question": f"Review focus: {focus}" if focus else "Review diff for defects",
                    "diff": include_diff,
                },
                self.runtime,
            )
            if res.get("text"):
                sections.append(str(res["text"]))

        text = "\n\n".join(sections) if sections else "[apprentice:review] Clean working tree, 0 findings."
        return {
            "ok": tests_ok,
            "status": "ok" if tests_ok else "failed",
            "text": text,
            "telemetry": {"tool": "apprentice_review", "route": "eval_compat", "mode": focus or "diff"},
        }

    def handle_runtime(self, args: dict[str, Any]) -> dict[str, Any]:
        action = str(args.get("action") or "status").strip().lower()
        if action in ("0gpu", "off"):
            self.runtime.gpu_gate = "off"
            return decide_and_execute({"action": "status"}, self.runtime)
        if action == "on":
            if not args.get("user_confirmed"):
                return {"ok": False, "error": "user_confirmed=True required for lifecycle action 'on'"}
            self.runtime.gpu_gate = "auto"
            return decide_and_execute({"action": "status"}, self.runtime)
        if action == "jobs":
            with self._lock:
                items = {jid: ("done" if f.done() else "running") for jid, f in self._jobs.items()}
            return {"ok": True, "jobs": items}
        if action == "collect":
            try:
                wait_s = max(0.0, min(30.0, float(args.get("wait_seconds") or 5.0)))
            except (TypeError, ValueError):
                wait_s = 5.0
            raw_ids = args.get("job_ids")
            job_ids = [raw_ids] if isinstance(raw_ids, str) else (raw_ids if isinstance(raw_ids, list) else [])
            results: dict[str, Any] = {}
            for jid in job_ids:
                with self._lock:
                    fut = self._jobs.get(str(jid))
                if fut is None:
                    results[str(jid)] = {"ok": False, "error": "unknown_job"}
                    continue
                try:
                    results[str(jid)] = fut.result(timeout=wait_s)
                except Exception as exc:  # noqa: BLE001
                    results[str(jid)] = {"ok": False, "status": "running", "error": str(exc)}
            return {"ok": True, "results": results}
        return decide_and_execute({"action": "status"}, self.runtime)

    def shutdown(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)
