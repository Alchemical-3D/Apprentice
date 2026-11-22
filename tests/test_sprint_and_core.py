"""End-to-end Agile-Sprint, drafting self-heal, review, and goal-telemetry stress tests."""
from __future__ import annotations

import http.server
import json
import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Any

from apprentice.core import run_draft, run_read, run_review, run_runtime
from apprentice.sprint import SprintManager, parse_utc_iso, read_live_active_jobs, summarize_goal_metrics


class _EndToEndMockLLM:
    """Mock OpenAI-compatible server handling read, draft (with 1st-pass syntax fault), and review."""

    def __init__(self, delay_s: float = 0.02) -> None:
        self.delay_s = delay_s
        self.draft_calls = 0
        self.total_calls = 0
        self._lock = threading.Lock()
        parent = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: Any) -> None:
                return

            def _send(self, code: int, obj: dict[str, Any]) -> None:
                raw = json.dumps(obj).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:
                if self.path == "/api/v0/models":
                    self._send(200, {"data": [{"id": "qwen3.6-35b-a3b", "state": "loaded", "loaded_context_length": 49152}]})
                    return
                self._send(404, {})

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                time.sleep(parent.delay_s)
                with parent._lock:
                    parent.total_calls += 1
                    parent.last_usr = body["messages"][1]["content"]
                sys_txt = body["messages"][0]["content"]
                usr_txt = body["messages"][1]["content"]

                if "drafting sidecar" in sys_txt:
                    with parent._lock:
                        parent.draft_calls += 1
                        attempt = parent.draft_calls
                    if attempt == 1:
                        # Inject intentional syntax error on pass 1 to verify self-heal
                        content = "```python\ndef add(a, b:\n    return a + b\n```"
                    else:
                        content = "```python\ndef add(a, b):\n    return a + b\nif __name__ == '__main__':\n    assert add(2, 3) == 5\n    print('OK')\n```"
                elif "Second-Eyes" in sys_txt:
                    content = json.dumps(
                        {
                            "summary": "Reviewed diff cleanly.",
                            "items": [
                                {
                                    "file": "app.py",
                                    "start_line": 2,
                                    "end_line": 2,
                                    "quote": "TIMEOUT = 30",
                                    "finding": "Timeout constant hardcoded at 30s without env override.",
                                    "severity": "warn",
                                }
                            ],
                            "open_questions": [],
                        }
                    )
                else:
                    # Extract target filename from header if present
                    fname = "sample.py"
                    for ln in usr_txt.splitlines():
                        if ln.startswith("=== FILE: "):
                            fname = ln.split("=== FILE: ", 1)[1].split(" (", 1)[0].strip()
                            break
                    content = json.dumps(
                        {
                            "summary": f"Mapped {fname}.",
                            "items": [
                                {
                                    "file": fname,
                                    "start_line": 1,
                                    "end_line": 1,
                                    "quote": "VAL = 123",
                                    "finding": "Found VAL constant.",
                                    "severity": "info",
                                }
                            ],
                            "open_questions": [],
                        }
                    )

                self._send(
                    200,
                    {
                        "choices": [{"message": {"content": content}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": max(350, len(sys_txt + usr_txt) // 3), "completion_tokens": 90},
                    },
                )

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    @property
    def api_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1"

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


class TestSprintAndCore(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self._old_cache = os.environ.get("APPRENTICE_CACHE_DIR")
        os.environ["APPRENTICE_CACHE_DIR"] = str(Path(self._tmp.name) / "cache")
        self.repo = Path(self._tmp.name) / "repo"
        self.repo.mkdir()
        (self.repo / "sample.py").write_text("VAL = 123\n" + "# pad\n" * 200, encoding="utf-8")
        (self.repo / "app.py").write_text("NAME = 'demo'\nTIMEOUT = 30\n", encoding="utf-8")
        self.mock = _EndToEndMockLLM()

    def tearDown(self) -> None:
        self.mock.close()
        if self._old_cache is None:
            os.environ.pop("APPRENTICE_CACHE_DIR", None)
        else:
            os.environ["APPRENTICE_CACHE_DIR"] = self._old_cache
        self._tmp.cleanup()

    def test_parallel_agile_sprint_read_sync_and_async(self) -> None:
        # 1) 1-turn synchronous parallel sprint across 4 sub-tasks
        tasks = [{"task": f"Inspect #{i}", "files": ["sample.py"]} for i in range(4)]
        res = run_read(tasks=tasks, repo=str(self.repo), async_job=False, api_url=self.mock.api_url)
        self.assertEqual(res["status"], "ok")
        self.assertEqual(res["sprint_count"], 4)
        self.assertEqual(res["parallel_slots"], 2)  # Tier M uses 2 slots
        for r in res["results"]:
            self.assertEqual(r["grounding"]["verified_count"], 1)

        # 2) Async fan-out + single barrier collect stress test (6 concurrent jobs)
        sub = run_read(
            tasks=[{"task": f"Async #{i}", "files": ["sample.py"]} for i in range(6)],
            repo=str(self.repo),
            async_job=True,
            api_url=self.mock.api_url,
        )
        self.assertEqual(sub["status"], "sprint_submitted")
        self.assertEqual(len(sub["job_ids"]), 6)
        col = run_runtime(action="collect", job_ids=sub["job_ids"], wait_seconds=10.0)
        self.assertEqual(col["completed_count"], 6)
        self.assertEqual(col["pending_count"], 0)

    def test_draft_self_heal_and_smoke_pass(self) -> None:
        stage_dir = Path(self._tmp.name) / "stage"
        # Default async_job=True returns submitted -> barrier collect yields healed ok result
        sub = run_draft(
            target_file="calc.py",
            prompt="Write add(a, b) with __main__ self-check",
            repo=str(self.repo),
            staging_dir=str(stage_dir),
            smoke_cmd=[],
            api_url=self.mock.api_url,
        )
        self.assertEqual(sub["status"], "submitted")
        col = run_runtime(action="collect", job_ids=[sub["job_id"]], wait_seconds=10.0)
        res = col["results"][sub["job_id"]]
        self.assertEqual(res["status"], "ok")
        self.assertTrue(res["healed"])
        self.assertTrue(res["validation"]["syntax_ok"])
        self.assertTrue(Path(res["staged_path"]).is_file())

        # Explicit async_job=False runs synchronously and surfaces context_truncated on multi-chunk overflow
        big1 = self.repo / "big1.py"
        big2 = self.repo / "big2.py"
        big1.write_text(("x = 1234567890 # " + "a" * 80 + "\n") * 500, encoding="utf-8")
        big2.write_text(("y = 9876543210 # " + "b" * 80 + "\n") * 500, encoding="utf-8")
        res_sync = run_draft(
            target_file="calc2.py",
            prompt="Write add(a, b)",
            context_files=["big1.py", "big2.py"],
            repo=str(self.repo),
            staging_dir=str(stage_dir),
            smoke_cmd=[],
            async_job=False,
            api_url=self.mock.api_url,
        )
        self.assertEqual(res_sync["status"], "ok")
        self.assertTrue(res_sync.get("context_truncated"))
        self.assertTrue(res_sync.get("dropped_slices"))

        # M1 & M2: Self-heal prompt re-attaches ORIGINAL TASK + REFERENCE CONTEXT, and finish_reason='length' sets output_truncated
        from unittest import mock
        import apprentice.core as core_mod
        seen_prompts: list[str] = []

        def _fake_chat(profile, *, system_prompt, user_prompt, max_tokens, deep, timeout_s, workers=1):
            seen_prompts.append(user_prompt)
            if len(seen_prompts) == 1:
                return {"content": "```python\ndef broken(:\n", "finish_reason": "length", "prompt_tokens": 50, "completion_tokens": 12, "elapsed_s": 0.1, "saw_thinking": False}
            return {"content": "```python\ndef ok():\n    return 1\n```", "finish_reason": "length", "prompt_tokens": 50, "completion_tokens": 15, "elapsed_s": 0.1, "saw_thinking": False}

        with mock.patch.object(core_mod, "chat_completion", side_effect=_fake_chat):
            res_m = run_draft(
                target_file="m1m2.py",
                prompt="Implement ok() returning 1",
                context_files=["app.py"],
                repo=str(self.repo),
                staging_dir=str(stage_dir),
                smoke_cmd=[],
                async_job=False,
                api_url=self.mock.api_url,
            )
        self.assertEqual(res_m["status"], "ok")
        self.assertTrue(res_m["healed"])
        self.assertTrue(res_m.get("output_truncated"))
        self.assertEqual(len(seen_prompts), 2)
        self.assertIn("ORIGINAL TASK: Implement ok() returning 1", seen_prompts[1])
        self.assertIn("REFERENCE CONTEXT:", seen_prompts[1])
        self.assertIn("NAME = 'demo'", seen_prompts[1])

    def test_cross_process_gpu_lock_exclusion_timeout_and_crash_recovery(self) -> None:
        import subprocess
        import sys

        repo_root = str(Path(__file__).resolve().parents[1])
        cache_dir = os.environ["APPRENTICE_CACHE_DIR"]
        env = {**os.environ, "PYTHONPATH": repo_root, "APPRENTICE_CACHE_DIR": cache_dir}
        ready_flag = Path(self._tmp.name) / "locked.flag"
        holder = subprocess.Popen(
            [
                sys.executable, "-B", "-c",
                (
                    "import pathlib, time; from apprentice.sprint import SprintManager; "
                    "m = SprintManager(); ok, _ = m.acquire_gpu_batch(timeout_s=2.0); "
                    f"assert ok; pathlib.Path({str(ready_flag)!r}).write_text('1'); time.sleep(5.0)"
                ),
            ],
            env=env,
        )
        try:
            t_wait = time.monotonic() + 3.0
            while not ready_flag.is_file() and time.monotonic() < t_wait:
                time.sleep(0.02)
            self.assertTrue(ready_flag.is_file(), "Holder failed to acquire cross-process lock")

            # Sibling process must fail fast with external_process and NOT deadlock its own local gate
            mgr = SprintManager()
            ok, owner = mgr.acquire_gpu_batch(priority=0, timeout_s=0.15)
            self.assertFalse(ok)
            self.assertEqual(owner, "external_process")
            self.assertIsNone(mgr._gate_owner)

            # SIGKILL holder -> kernel releases advisory lock immediately (zero stale zombie lock)
            holder.kill()
            holder.wait(timeout=3.0)
            ok2, owner2 = mgr.acquire_gpu_batch(priority=0, timeout_s=1.0)
            self.assertTrue(ok2, f"Expected immediate recovery after SIGKILL, got owner={owner2}")
            mgr.release_gpu_batch()
        finally:
            if holder.poll() is None:
                holder.kill()
                holder.wait(timeout=3.0)

    def test_review_fast_standard_default_and_goal_telemetry(self) -> None:
        sub = run_review(repo=str(self.repo), files=["app.py"], include_git_diff=False, async_job=True, api_url=self.mock.api_url)
        self.assertEqual(sub["status"], "submitted")
        col = run_runtime(action="collect", job_ids=[sub["job_id"]], wait_seconds=10.0)
        rev = col["results"][sub["job_id"]]
        self.assertEqual(rev["status"], "ok")
        self.assertFalse(rev["metrics"]["deep"])  # Fast STANDARD default!
        self.assertTrue(rev["cpu_checks"]["ok"])
        self.assertEqual(rev["grounding"]["verified_count"], 1)

        # Goal metrics reflect real call + verified accuracy
        metrics = summarize_goal_metrics()
        self.assertGreaterEqual(metrics["calls"], 1)
        self.assertEqual(metrics["verified_pct"], 100.0)

        # Status surfaces clean ledger line + session_ledger_line
        st = run_runtime(action="status", api_url=self.mock.api_url)
        self.assertIn("ONLINE_READY", st["ledger_line"])
        self.assertIn("Tier M", st["ledger_line"])
        self.assertIn("Session:", st["session_ledger_line"])

    def test_round1_priority_gate_dst_utc_and_zombie_active_jobs(self) -> None:
        # 1) DST-safe UTC parsing (winter vs summer exact 181*86400s)
        t_win = parse_utc_iso("2026-01-15T12:00:00Z")
        t_sum = parse_utc_iso("2026-07-15T12:00:00Z")
        self.assertIsNotNone(t_win)
        self.assertIsNotNone(t_sum)
        assert t_win is not None and t_sum is not None
        self.assertEqual(int(t_sum - t_win), 181 * 86400)

        # 2) Priority gate puts foreground sync (priority=0) ahead of queued async (priority=1)
        mgr = SprintManager()
        order: list[str] = []
        ok, _ = mgr.acquire_gpu_batch(priority=1, is_deep=False, timeout_s=1.0)
        self.assertTrue(ok)

        def _waiter(prio: int, tag: str) -> None:
            got, _ = mgr.acquire_gpu_batch(priority=prio, is_deep=False, timeout_s=2.0)
            if got:
                order.append(tag)
                mgr.release_gpu_batch()

        t_bg = threading.Thread(target=_waiter, args=(1, "async"))
        t_fg = threading.Thread(target=_waiter, args=(0, "sync"))
        t_bg.start()
        time.sleep(0.02)
        t_fg.start()
        time.sleep(0.02)
        mgr.release_gpu_batch()
        t_bg.join(2.0)
        t_fg.join(2.0)
        self.assertEqual(order, ["sync", "async"])

        # 3) Zombie pruning drops collected, expired, and dead-PID jobs
        aj = Path(os.environ["APPRENTICE_CACHE_DIR"]) / "active_jobs.json"
        aj.parent.mkdir(parents=True, exist_ok=True)
        now = 5000.0
        aj.write_text(
            json.dumps(
                [
                    {"job_id": "SPR-live", "kind": "review", "status": "done", "pid": os.getpid(), "updated_at": now - 5, "collected": False},
                    {"job_id": "SPR-done", "kind": "review", "status": "done", "pid": os.getpid(), "updated_at": now - 5, "collected": True},
                    {"job_id": "SPR-old", "kind": "draft", "status": "running", "pid": os.getpid(), "updated_at": now - 900, "collected": False},
                    {"job_id": "SPR-dead", "kind": "read", "status": "running", "pid": 99999999, "updated_at": now - 5, "collected": False},
                ]
            ),
            encoding="utf-8",
        )
        live = read_live_active_jobs(now=now)
        self.assertEqual([j["job_id"] for j in live], ["SPR-live"])

    def test_sprint3_option_a_plus_batch_busy_preemption_and_timeout_workers(self) -> None:
        from unittest import mock
        import apprentice.core as core_mod

        # 1) Background busy sets collect status="busy" AND logs telemetry error_calls/recent_failure
        m1 = SprintManager()
        with mock.patch.object(m1, "acquire_gpu_batch", return_value=(False, "external_process")):
            sub = m1.submit("read[4]", lambda: {"status": "ok"})
            col = m1.collect([sub["job_id"]], wait_seconds=5.0)
        self.assertEqual(col["results"][sub["job_id"]]["status"], "busy")
        gm = summarize_goal_metrics()
        self.assertEqual(gm["error_calls"], 1)
        self.assertTrue(gm["recent_failure"])

        # 2) submit_batch: exception isolation, early partial collect(wait_seconds=0), clean gate release on final collect
        m2 = SprintManager()
        gate_ev = threading.Event()
        subs = m2.submit_batch(
            [
                ("read[1]", lambda _ow: {"status": "ok", "v": 1}, False),
                ("read[2]", lambda _ow: (_ for _ in ()).throw(RuntimeError("boom")), False),
                ("read[3]", lambda _ow: (gate_ev.wait(2.0), {"status": "ok", "v": 3})[1], False),
            ],
            max_slots=2,
        )
        time.sleep(0.08)
        part = m2.collect([s["job_id"] for s in subs], wait_seconds=0.0)
        self.assertEqual(part["completed_count"], 2)
        self.assertEqual(part["pending_count"], 1)
        self.assertEqual(part["results"][subs[1]["job_id"]]["status"], "error")
        gate_ev.set()
        rest = m2.collect([s["job_id"] for s in subs], wait_seconds=5.0)
        self.assertEqual(rest["completed_count"], 3)
        self.assertEqual(rest["pending_count"], 0)
        self.assertIsNone(m2._gate_owner)

        # 3) 2-slot fanout propagates workers=2 to BOTH chat_completion AND record_profile_timeout
        seen_to_workers: list[int] = []
        with mock.patch.object(core_mod, "chat_completion", side_effect=RuntimeError("timed out")), \
             mock.patch.object(core_mod, "record_profile_timeout", side_effect=lambda p, **kw: seen_to_workers.append(int(kw.get("workers", 1)))):
            run_read(
                tasks=[{"task": "a", "files": ["sample.py#L1-50"]}, {"task": "b", "files": ["sample.py#L51-100"]}],
                repo=str(self.repo), async_job=False, api_url=self.mock.api_url,
            )
        self.assertEqual(seen_to_workers, [2, 2])

    def test_sprint3_option_b_soft_proc_lock_hardening(self) -> None:
        import stat
        import subprocess
        import sys
        from unittest import mock

        # 1) Normal cache dir: 0600 mode and 0-byte file on POSIX (no pre-lock write race)
        mgr = SprintManager()
        ok, owner = mgr.acquire_gpu_batch(priority=0, timeout_s=1.0)
        self.assertTrue(ok)
        self.assertIsNone(owner)
        mgr.release_gpu_batch()
        lock_file = Path(os.environ["APPRENTICE_CACHE_DIR"]) / "gpu_gate.lock"
        self.assertTrue(lock_file.is_file())
        if os.name == "posix":
            st = lock_file.stat()
            self.assertEqual(st.st_size, 0)
            self.assertEqual(stat.S_IMODE(st.st_mode), 0o600)

        if os.name != "posix" or (hasattr(os, "geteuid") and os.geteuid() == 0):
            return

        # 2) Unwritable cache dir falls back to per-UID temp lock and STILL serializes cross-process
        ro_cache = Path(self._tmp.name) / "ro_cache"
        ro_cache.mkdir()
        ro_nested = ro_cache / "nested"
        iso_tmp = Path(self._tmp.name) / "iso_tmp"
        iso_tmp.mkdir()
        ro_tmp = Path(self._tmp.name) / "ro_tmp"
        ro_tmp.mkdir()
        ready_flag = Path(self._tmp.name) / "ro_fallback_ready.flag"
        os.chmod(ro_cache, 0o500)
        os.chmod(ro_tmp, 0o500)
        holder = None
        try:
            env = dict(os.environ)
            env["APPRENTICE_CACHE_DIR"] = str(ro_nested)
            env["TMPDIR"] = str(iso_tmp)
            env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1])
            holder = subprocess.Popen(
                [
                    sys.executable,
                    "-c",
                    (
                        "import pathlib, time; from apprentice.sprint import SprintManager; "
                        "m = SprintManager(); ok, _ = m.acquire_gpu_batch(timeout_s=2.0); "
                        f"assert ok and m._proc_lock_fd is not None; pathlib.Path({str(ready_flag)!r}).write_text('1'); time.sleep(5.0)"
                    ),
                ],
                env=env,
            )
            t_wait = time.monotonic() + 3.0
            while not ready_flag.is_file() and time.monotonic() < t_wait:
                time.sleep(0.02)
            self.assertTrue(ready_flag.is_file(), "Fallback holder failed to acquire temp lock")

            with mock.patch.dict(os.environ, {"APPRENTICE_CACHE_DIR": str(ro_nested)}), \
                 mock.patch("apprentice.sprint.tempfile.gettempdir", return_value=str(iso_tmp)):
                mgr2 = SprintManager()
                ok2, owner2 = mgr2.acquire_gpu_batch(priority=0, timeout_s=0.15)
                self.assertFalse(ok2)
                self.assertEqual(owner2, "external_process")
                holder.kill()
                holder.wait(timeout=3.0)
                ok3, owner3 = mgr2.acquire_gpu_batch(priority=0, timeout_s=1.0)
                self.assertTrue(ok3, f"Expected fallback recovery after SIGKILL, got owner={owner3}")
                mgr2.release_gpu_batch()

            fb_lock = iso_tmp / f"apprentice_gpu_gate_{os.getuid()}.lock"
            self.assertTrue(fb_lock.is_file())
            self.assertEqual(stat.S_IMODE(fb_lock.stat().st_mode), 0o600)
            self.assertEqual(fb_lock.stat().st_size, 0)

            # 3) Symlink at cache lock path is refused (O_NOFOLLOW) and falls back cleanly
            sym_cache = Path(self._tmp.name) / "sym_cache"
            sym_cache.mkdir()
            decoy = Path(self._tmp.name) / "decoy.txt"
            decoy.write_text("untouched", encoding="utf-8")
            (sym_cache / "gpu_gate.lock").symlink_to(decoy)
            with mock.patch.dict(os.environ, {"APPRENTICE_CACHE_DIR": str(sym_cache)}), \
                 mock.patch("apprentice.sprint.tempfile.gettempdir", return_value=str(iso_tmp)):
                fh = SprintManager._open_proc_lock_file()
                self.assertIsNotNone(fh)
                assert fh is not None
                try:
                    self.assertNotEqual(os.fstat(fh.fileno()).st_ino, decoy.stat().st_ino)
                finally:
                    fh.close()
            self.assertEqual(decoy.read_text(encoding="utf-8"), "untouched")

            # 4) Both cache dir and temp dir unwritable -> graceful soft fallback to in-process Condition
            with mock.patch.dict(os.environ, {"APPRENTICE_CACHE_DIR": str(ro_cache / "nested")}), \
                 mock.patch("apprentice.sprint.tempfile.gettempdir", return_value=str(ro_tmp)):
                mgr3 = SprintManager()
                ok4, owner4 = mgr3.acquire_gpu_batch(priority=0, timeout_s=0.5)
                self.assertTrue(ok4)
                self.assertIsNone(owner4)
                self.assertIsNone(mgr3._proc_lock_fd)
                mgr3.release_gpu_batch()
        finally:
            if holder is not None and holder.poll() is None:
                holder.kill()
                holder.wait(timeout=3.0)
            os.chmod(ro_cache, 0o700)
            os.chmod(ro_tmp, 0o700)

    def test_sprint3_vector1_margin_cap_and_cli_smoke_cmd_flags(self) -> None:
        from apprentice.__main__ import _normalize_argv, build_parser
        from apprentice.core import _turn_budget_margin

        # 1) Margin scales from 6s floor (fast 100%-VRAM GPUs) to 22s cap (slow/heavy models)
        self.assertEqual(_turn_budget_margin([4.0]), 6.0)
        self.assertEqual(_turn_budget_margin([10.0]), 7.5)
        self.assertEqual(_turn_budget_margin([24.0]), 18.0)
        self.assertEqual(_turn_budget_margin([34.0]), 22.0)
        self.assertEqual(_turn_budget_margin([60.0]), 22.0)

        # 2) CLI `--smoke-cmd --self-test` and `--smoke-cmd "-m unittest"` parse cleanly without argparse collision
        parser = build_parser()
        a1 = parser.parse_args(_normalize_argv(["draft", "--target-file", "x.py", "--prompt", "p", "--smoke-cmd", "--self-test"]))
        self.assertEqual(a1.smoke_cmd, "--self-test")
        a2 = parser.parse_args(_normalize_argv(["draft", "--target-file", "x.py", "--prompt", "p", "--smoke-cmd", "-m unittest"]))
        self.assertEqual(a2.smoke_cmd, "-m unittest")
        a3 = parser.parse_args(_normalize_argv(["draft", "--target-file", "x.py", "--prompt", "p", "--smoke-cmd=--self-test"]))
        self.assertEqual(a3.smoke_cmd, "--self-test")
        # Genuinely missing value followed by another known flag must still fail argparse
        with self.assertRaises(SystemExit) as cm:
            parser.parse_args(_normalize_argv(["draft", "--target-file", "x.py", "--prompt", "p", "--smoke-cmd", "--repo", "/tmp"]))
        self.assertEqual(cm.exception.code, 2)

    def test_sprint3_option_e2_portable_offload_savings_and_legacy_honesty(self) -> None:
        from apprentice.sprint import format_conversation_ledger, format_ledger_status_line, record_telemetry_event

        # 1) Legacy telemetry rows without cloud_baseline_tokens_est must NOT fabricate a percentage
        record_telemetry_event({"tool": "read", "status": "ok", "deep": False, "cloud_tokens_saved_est": 5000})
        gm_leg = summarize_goal_metrics()
        self.assertEqual(gm_leg["cloud_tokens_saved_est"], 5000)
        self.assertEqual(gm_leg["cloud_baseline_tokens_est"], 0)
        self.assertIsNone(gm_leg["offload_savings_pct"])
        line_leg = format_ledger_status_line({"state": "ONLINE_READY", "model_id": "m", "context_length": 32768, "tier": "M"}, gm_leg)
        self.assertNotIn("% net", line_leg)

        # 2) New baseline-bearing rows compute honest net_savings_pct & 2-line Conv + Since Last Report ledger
        record_telemetry_event({
            "tool": "read", "status": "ok", "deep": False, "elapsed_s": 4.2, "gpu_elapsed_s": 4.2,
            "net_tokens_saved": 9000, "weighted_tokens_saved": 9000, "native_baseline_tokens": 10000,
            "cloud_tokens_saved_est": 9000, "cloud_baseline_tokens_est": 10000,
        })
        gm_new = summarize_goal_metrics()
        self.assertEqual(gm_new["cloud_tokens_saved_est"], 14000)
        self.assertEqual(gm_new["cloud_baseline_tokens_est"], 10000)
        self.assertEqual(gm_new["offload_savings_pct"], 90.0)
        self.assertEqual(gm_new["net_savings_pct"], 90.0)
        prof_d = {"state": "ONLINE_READY", "model_id": "m", "context_length": 32768, "tier": "M"}
        line_new = format_ledger_status_line(prof_d, gm_new)
        self.assertIn("Net +14,000 tok (90.0% net)", line_new)
        line_sess = format_ledger_status_line(prof_d, gm_new, session_only=True)
        self.assertIn("Net +14,000 tok, 90.0% net", line_sess)
        conv_2l = format_conversation_ledger(prof_d, gm_new, delta_metrics={"calls": 1, "by_tool": {"read": 1}, "net_tokens_saved": 9000, "weighted_tokens_saved": 9000, "gpu_elapsed_s": 4.2})
        self.assertIn("Conv: 2 ok, 0 partial, 0 err", conv_2l)
        self.assertIn("Since Last Report: +1 read · Net +9,000 tok · 4.2s GPU", conv_2l)

        # 3) Live read emits honest net_tokens_saved, native_baseline_tokens, and wire_bytes
        rd = run_read(task="Map sample.py.", files=["sample.py"], repo=str(self.repo), async_job=False, api_url=self.mock.api_url)
        self.assertGreater(rd["metrics"]["cloud_baseline_tokens_est"], 0)
        self.assertIsNotNone(rd["metrics"]["offload_savings_pct"])
        self.assertIn("net_tokens_saved", rd["metrics"])
        self.assertIn("wire_bytes", rd["metrics"])

    def test_invalid_json_never_masked_as_ok_for_read_and_review(self) -> None:
        import http.server
        import threading as th

        class BadJsonHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: Any) -> None:
                return

            def _send(self, obj: dict[str, Any]) -> None:
                raw = json.dumps(obj).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:
                if self.path == "/api/v0/models":
                    self._send({"data": [{"id": "qwen3.6-35b-a3b", "state": "loaded", "loaded_context_length": 49152}]})
                else:
                    self._send({})

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                usr = body["messages"][1]["content"]
                if "CHUNK: 1/" in usr:
                    txt = json.dumps({"summary": "Chunk 1 ok.", "items": [{"file": "big_read.py", "start_line": 1, "end_line": 1, "quote": "X0 = 0", "finding": "ok", "severity": "info"}], "open_questions": []})
                elif "CHUNK: " in usr:
                    txt = '{"summary": "truncated'
                else:
                    txt = "Unstructured prose instead of valid JSON."
                self._send({"choices": [{"message": {"content": txt}, "finish_reason": "length" if "truncated" in txt else "stop"}], "usage": {"prompt_tokens": max(300, len(usr) // 3), "completion_tokens": 50}})

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), BadJsonHandler)
        th.Thread(target=srv.serve_forever, daemon=True).start()
        bad_url = f"http://127.0.0.1:{srv.server_address[1]}/v1"
        try:
            # 1) Single-chunk non-JSON on read & review -> status="error" (never "ok"), 0 saved tokens, preserves raw_fallback & cpu_checks
            rd_err = run_read(task="Read app.py", files=["app.py"], repo=str(self.repo), async_job=False, api_url=bad_url)
            self.assertEqual(rd_err["status"], "error")
            self.assertEqual(rd_err["stop_reason"], "invalid_json")
            self.assertFalse(rd_err["grounding"]["parsed_json"])
            self.assertIn("Unstructured prose", rd_err["raw_fallback"])
            self.assertEqual(rd_err["metrics"]["cloud_tokens_saved_est"], 0)
            self.assertIn("app.py#L1-L2", rd_err["uncovered_slices"])

            rv_err = run_review(repo=str(self.repo), files=["app.py"], include_git_diff=False, async_job=False, api_url=bad_url)
            self.assertEqual(rv_err["status"], "error")
            self.assertEqual(rv_err["stop_reason"], "invalid_json")
            self.assertFalse(rv_err["grounding"]["parsed_json"])
            self.assertTrue(rv_err["cpu_checks"]["ok"])
            self.assertIn("Unstructured prose", rv_err["raw_fallback"])

            # 2) Multi-chunk read with 1 valid + 1 invalid JSON -> status="partial", preserves valid items AND surfaces uncovered slice + raw_fallback
            big = self.repo / "big_read.py"
            big.write_text("\n".join(f"X{i} = {i}  # payload data" for i in range(900)) + "\n", encoding="utf-8")
            from apprentice.backends import discover_backend
            pr = discover_backend(api_url=bad_url)
            prof_p = Path(os.environ["APPRENTICE_CACHE_DIR"]) / "profiles.json"
            all_p = json.loads(prof_p.read_text(encoding="utf-8")) if prof_p.is_file() else {}
            all_p[pr.cache_key()] = {"safe_chunk_tokens": 7500, "timeout_ceiling": 0, "timeout_ceiling_at": 0.0, "runtime_sig": pr.runtime_sig}
            prof_p.write_text(json.dumps(all_p), encoding="utf-8")

            rd_part = run_read(task="Read big_read.py", files=["big_read.py"], repo=str(self.repo), async_job=False, api_url=bad_url)
            self.assertEqual(rd_part["status"], "partial")
            self.assertFalse(rd_part["grounding"]["parsed_json"])
            self.assertEqual(rd_part["grounding"]["verified_count"], 1)
            self.assertEqual(len(rd_part["items"]), 1)
            self.assertIn("truncated", rd_part["raw_fallback"])
            self.assertTrue(any("big_read.py" in s for s in rd_part["uncovered_slices"]))
        finally:
            srv.shutdown()
            srv.server_close()

    def test_sprint4a_review_missing_repo_untracked_and_ctx_truncation(self) -> None:
        from apprentice.safety import SafetyFirewallError
        import subprocess

        # D-5: Empty repo raises SafetyFirewallError (not bare AssertionError)
        with self.assertRaises(SafetyFirewallError):
            run_review(repo="", async_job=False, api_url=self.mock.api_url)

        # D-7: Untracked new module is included in critic context when files=[] and include_git_diff=True
        subprocess.run(["git", "-C", str(self.repo), "init", "-q"], check=False)
        new_mod = self.repo / "brand_new.py"
        new_mod.write_text("VAL = 123\ndef fresh_helper():\n    return VAL\n", encoding="utf-8")
        rv = run_review(repo=str(self.repo), include_git_diff=True, async_job=False, api_url=self.mock.api_url)
        self.assertEqual(rv["status"], "ok")
        self.assertTrue(rv["cpu_checks"]["ok"])
        self.assertIn("brand_new.py", getattr(self.mock, "last_usr", ""))
        self.assertIn("def fresh_helper", getattr(self.mock, "last_usr", ""))

    def test_sprint4b_hybrid_h2_modes_cache_hunk_draft_and_review_filter(self) -> None:
        from unittest import mock
        import apprentice.core as core_mod

        core_mod.clear_read_cache()
        # 1) V1 adaptive budget tiers (prompt item caps + truncation-safe JSON ceilings)
        self.assertEqual(core_mod._adaptive_read_budget(4500, "map", False, 2048), (3, 896))
        self.assertEqual(core_mod._adaptive_read_budget(10000, "map", False, 2048), (5, 1152))
        self.assertEqual(core_mod._adaptive_read_budget(30000, "map", False, 2048), (7, 1536))
        self.assertEqual(core_mod._adaptive_read_budget(30000, "answer", False, 2048), (2, 768))
        self.assertEqual(core_mod._adaptive_read_budget(30000, "map", True, 4096), (10, 4096))

        # 2) V2 0-GPU CPU outline works even when local LLM is OFFLINE, and auto-triggers on 4-10KB structural prompt
        mid_py = self.repo / "mid_mod.py"
        mid_py.write_text("DEFAULT_PORT = 1234\n\ndef parse_items(raw):\n    \"\"\"Parse items.\"\"\"\n    return raw\n\n" + "# filler comment line for 5KB size\n" * 160, encoding="utf-8")
        out_off = run_read(task="Outline mid_mod.py", mode="outline", files=["mid_mod.py"], repo=str(self.repo), async_job=False, api_url="http://127.0.0.1:1")
        self.assertEqual(out_off["status"], "ok")
        self.assertEqual(out_off["mode"], "outline")
        self.assertEqual(out_off["metrics"]["gpu_elapsed_s"], 0.0)
        self.assertEqual(out_off["metrics"]["prompt_tokens"], 0)
        self.assertEqual(out_off["file"], "mid_mod.py")
        self.assertTrue(any("def parse_items" in it for it in out_off["items"]))
        self.assertGreater(out_off["metrics"]["net_tokens_saved"], 0)

        calls_before = self.mock.total_calls
        out_auto = run_read(task="List functions and classes in mid_mod.py", mode="auto", files=["mid_mod.py"], repo=str(self.repo), async_job=False, api_url=self.mock.api_url)
        self.assertEqual(out_auto["mode"], "outline")
        self.assertEqual(self.mock.total_calls, calls_before)  # 0 LLM calls!

        # 3) V2 0-GPU CPU log sieve auto-triggers on .jsonl/.log
        log_f = self.repo / "run.jsonl"
        log_f.write_text(
            "".join(f'{{"ts":"2026-11-21T12:00:{i%60:02d}Z","status":"ok","ms":{i}}}\n' for i in range(180))
            + '{"ts":"2026-11-21T12:05:00Z","status":"error","msg":"disk full"}\n',
            encoding="utf-8",
        )
        sv = run_read(task="Inspect run.jsonl failures", mode="auto", files=["run.jsonl"], repo=str(self.repo), async_job=False, api_url=self.mock.api_url)
        self.assertEqual(sv["mode"], "sieve")
        self.assertEqual(sv["metrics"]["gpu_elapsed_s"], 0.0)
        self.assertTrue(any("disk full" in it for it in sv["items"]))
        self.assertGreater(sv["metrics"]["net_tokens_saved"], 0)

        # 4) V1+V3+E-2+E-4: Single-file hoisting, compact string items, surgical snippet, context-before-task order, <3KB hint, & LRU cache hit/invalidation
        c0 = self.mock.total_calls
        rd1 = run_read(task="What is VAL in sample.py?", mode="auto", files=["sample.py"], repo=str(self.repo), async_job=False, api_url=self.mock.api_url)
        self.assertEqual(rd1["mode"], "answer")
        self.assertEqual(rd1["file"], "sample.py")
        self.assertEqual(rd1["hint"], "native_cheaper")
        self.assertIsInstance(rd1["items"][0], str)
        self.assertIn("L1:", rd1["items"][0])
        self.assertIn("snippet", rd1)
        self.assertIn("VAL = 123", rd1["snippet"]["text"])
        # E-2: SOURCE CONTEXT appears before TASK
        usr_seen = getattr(self.mock, "last_usr", "")
        self.assertLess(usr_seen.index("SOURCE CONTEXT:"), usr_seen.index("TASK:"))
        self.assertEqual(self.mock.total_calls, c0 + 1)

        # E-4 cache hit -> 0 extra LLM call, cached=True, gpu_elapsed_s=0.0
        rd2 = run_read(task="What is VAL in sample.py?", mode="auto", files=["sample.py"], repo=str(self.repo), async_job=False, api_url=self.mock.api_url)
        self.assertTrue(rd2.get("cached"))
        self.assertEqual(rd2["metrics"]["gpu_elapsed_s"], 0.0)
        self.assertEqual(self.mock.total_calls, c0 + 1)

        # Mutate file -> cache invalidates cleanly
        (self.repo / "sample.py").write_text("VAL = 123\nEXTRA = 456\n" + "# pad\n" * 200, encoding="utf-8")
        rd3 = run_read(task="What is VAL in sample.py?", mode="auto", files=["sample.py"], repo=str(self.repo), async_job=False, api_url=self.mock.api_url)
        self.assertFalse(rd3.get("cached", False))
        self.assertEqual(self.mock.total_calls, c0 + 2)

        # 5) V5 draft returns AST outline + 5x weighted_tokens_saved on ok, and 0/0 on needs_review
        stage_dir = Path(self._tmp.name) / "stage_4b"
        ok_code = "```python\n" + "".join(f"def fn_{i}(x):\n    return x + {i}\n" for i in range(30)) + "```"
        bad_code = "```python\ndef broken(:\n```"
        with mock.patch.object(core_mod, "chat_completion", return_value={"content": ok_code, "finish_reason": "stop", "prompt_tokens": 200, "completion_tokens": 300, "elapsed_s": 0.2, "saw_thinking": False}):
            dr_ok = run_draft(target_file="big_ok.py", prompt="Write 30 functions", repo=str(self.repo), staging_dir=str(stage_dir), smoke_cmd=[], async_job=False, api_url=self.mock.api_url)
        self.assertEqual(dr_ok["status"], "ok")
        self.assertTrue(dr_ok.get("outline"))
        self.assertGreater(dr_ok["metrics"]["weighted_tokens_saved"], dr_ok["metrics"]["net_tokens_saved"])

        with mock.patch.object(core_mod, "chat_completion", return_value={"content": bad_code, "finish_reason": "stop", "prompt_tokens": 200, "completion_tokens": 20, "elapsed_s": 0.1, "saw_thinking": False}):
            dr_bad = run_draft(target_file="broken.py", prompt="Write broken", repo=str(self.repo), staging_dir=str(stage_dir), smoke_cmd=[], async_job=False, api_url=self.mock.api_url)
        self.assertEqual(dr_bad["status"], "needs_review")
        self.assertEqual(dr_bad["metrics"]["net_tokens_saved"], 0)
        self.assertEqual(dr_bad["metrics"]["weighted_tokens_saved"], 0)

        # Rejected smoke_cmd (ran=False) must NOT waste a second LLM self-heal pass!
        heal_calls = 0
        def _count_draft(*a, **kw):
            nonlocal heal_calls
            heal_calls += 1
            return {"content": ok_code, "finish_reason": "stop", "prompt_tokens": 200, "completion_tokens": 120, "elapsed_s": 0.1, "saw_thinking": False}
        with mock.patch.object(core_mod, "chat_completion", side_effect=_count_draft):
            dr_rej = run_draft(target_file="rej_smoke.py", prompt="Write ok", repo=str(self.repo), staging_dir=str(stage_dir), smoke_cmd=["-m", "os"], async_job=False, api_url=self.mock.api_url)
        self.assertEqual(dr_rej["status"], "needs_review")
        self.assertEqual(heal_calls, 1)

        # 6) Q-9 review suppresses info, sorts error before warn, caps at 6, and places CONTEXT & DIFF before REVIEW FOCUS
        mix_payload = json.dumps({
            "summary": "Mixed severities.",
            "items": [
                {"file": "app.py", "start_line": 1, "end_line": 1, "quote": "NAME = 'demo'", "finding": "Style praise info item.", "severity": "info"},
                {"file": "app.py", "start_line": 2, "end_line": 2, "quote": "TIMEOUT = 30", "finding": "Hardcoded timeout warning.", "severity": "warn"},
                {"file": "app.py", "start_line": 1, "end_line": 1, "quote": "NAME = 'demo'", "finding": "Critical contract error.", "severity": "error"},
            ],
            "open_questions": [],
        })
        seen_rev_usr: list[str] = []
        seen_rev_rf: list[object] = []
        def _fake_rev(profile, *, system_prompt, user_prompt, max_tokens, deep, timeout_s, workers=1, response_format=None):
            seen_rev_usr.append(user_prompt)
            seen_rev_rf.append(response_format)
            return {"content": mix_payload, "finish_reason": "stop", "prompt_tokens": 350, "completion_tokens": 80, "elapsed_s": 0.1, "saw_thinking": False}
        with mock.patch.object(core_mod, "chat_completion", side_effect=_fake_rev):
            rv_f = run_review(repo=str(self.repo), files=["app.py"], include_git_diff=False, async_job=False, api_url=self.mock.api_url)
        self.assertEqual(rv_f["suppressed_info_count"], 1)
        self.assertEqual(len(rv_f["findings"]), 2)
        self.assertIn("[error]", rv_f["findings"][0])
        self.assertIn("[warn]", rv_f["findings"][1])
        self.assertLess(seen_rev_usr[0].index("CONTEXT & DIFF:"), seen_rev_usr[0].index("REVIEW FOCUS:"))
        self.assertIsInstance(seen_rev_rf[0], dict)
        self.assertEqual(seen_rev_rf[0]["json_schema"]["schema"]["properties"]["items"]["items"]["properties"]["severity"]["enum"], ["warn", "error"])

        # 7) runtime status exposes conversation_ledger
        st = run_runtime(action="status", api_url=self.mock.api_url)
        self.assertIn("Conv:", st["conversation_ledger"])

        # 8) Visible-Light 4B catches: same-file sliced+unsliced cache key, offline auto->sieve w/ omitted task,
        # non-outline .json falls through to LLM, verify_note preserved, cache hit logs 0 net inflation, >6 review more_findings
        rd_mix = run_read(task="Check sliced+unsliced", files=["sample.py", "sample.py#L1-L5"], repo=str(self.repo), async_job=False, api_url=self.mock.api_url)
        self.assertEqual(rd_mix["status"], "ok")

        sv_off = run_read(task="", mode="auto", files=["run.jsonl"], repo=str(self.repo), async_job=False, api_url="http://127.0.0.1:1")
        self.assertEqual(sv_off["status"], "ok")
        self.assertEqual(sv_off["mode"], "sieve")

        big_json = self.repo / "cfg.json"
        big_json.write_text(json.dumps({f"k{i}": i for i in range(450)}, indent=2), encoding="utf-8")
        self.assertNotEqual(core_mod._resolve_read_mode("auto", "Show structure of cfg.json", [(big_json, None)], False, False), "outline")
        self.assertEqual(core_mod._resolve_read_mode("auto", "What are all 10 routes?", [(mid_py, None)], False, False), "map")

        comp = core_mod._compact_items([{"file": "a.py", "start_line": 99, "end_line": 100, "quote": "q", "finding": "f", "severity": "critical", "verified": False, "verify_note": "OUT_OF_BOUNDS:99-100"}], single_file="a.py")
        self.assertEqual(comp[0]["flag"], "OUT_OF_BOUNDS:99-100")
        self.assertEqual(comp[0]["severity"], "error")

        many_warns = json.dumps({
            "summary": "Eight warnings.",
            "items": [{"file": "app.py", "start_line": 1, "end_line": 1, "quote": "NAME = 'demo'", "finding": f"Warn #{i}", "severity": "warn"} for i in range(8)],
            "open_questions": [],
        })
        with mock.patch.object(core_mod, "chat_completion", return_value={"content": many_warns, "finish_reason": "stop", "prompt_tokens": 350, "completion_tokens": 90, "elapsed_s": 0.1, "saw_thinking": False}):
            rv_many = run_review(repo=str(self.repo), files=["app.py"], include_git_diff=False, async_job=False, api_url=self.mock.api_url)
        self.assertEqual(len(rv_many["findings"]), 6)
        self.assertEqual(rv_many["more_findings"], 2)

        # 9) Fix #1 + Fix #2: truncation-aware silent-truncation heal, multi-file outline doc omission & slice overlap
        trunc_prompts: list[str] = []
        def _silent_trunc(profile, *, system_prompt, user_prompt, max_tokens, deep, timeout_s, workers=1):
            trunc_prompts.append(user_prompt)
            if len(trunc_prompts) == 1:
                return {"content": "```python\ndef part1():\n    return 1\n```", "finish_reason": "length", "prompt_tokens": 50, "completion_tokens": max_tokens, "elapsed_s": 0.1, "saw_thinking": False}
            return {"content": "```python\ndef part1():\n    return 1\ndef part2():\n    return 2\n```", "finish_reason": "stop", "prompt_tokens": 55, "completion_tokens": 40, "elapsed_s": 0.1, "saw_thinking": False}
        with mock.patch.object(core_mod, "chat_completion", side_effect=_silent_trunc):
            dr_tr = run_draft(target_file="trunc_silent.py", prompt="Write part1 and part2", repo=str(self.repo), staging_dir=str(stage_dir), smoke_cmd=[], async_job=False, api_url=self.mock.api_url)
        self.assertEqual(dr_tr["status"], "ok")
        self.assertTrue(dr_tr["healed"])
        self.assertEqual(len(trunc_prompts), 2)
        self.assertIn("was TRUNCATED at", trunc_prompts[1])
        self.assertNotIn("PREVIOUS CODE:", trunc_prompts[1])

        for idx_f in (1, 2, 3):
            (self.repo / f"m{idx_f}.py").write_text(
                f'def main_{idx_f}():\n    """Docstring {idx_f}."""\n    return {idx_f}\n'
                + "".join(f"def helper_item_{i}():\n    return {i}\n" for i in range(1, 7)),
                encoding="utf-8",
            )
        ol_3 = run_read(mode="outline", files=["m1.py", "m2.py", "m3.py"], repo=str(self.repo), async_job=False, api_url="http://127.0.0.1:1")
        self.assertEqual(ol_3["status"], "ok")
        self.assertTrue(any("helper_item_1..6 (6 similar)" in x for x in ol_3["items"]))
        self.assertFalse(any("Docstring 1." in x for x in ol_3["items"]))
        ol_sl = run_read(mode="outline", files=["m1.py#L8-L12"], repo=str(self.repo), async_job=False, api_url="http://127.0.0.1:1")
        self.assertTrue(any("helper_item_1..6 (6 similar)" in x for x in ol_sl["items"]))

    def test_foundational_chunk_file_contract_and_fail_closed_guards(self) -> None:
        """Step 2A: 1-file plans omit redundant `file` & stamp deterministically; multi-file uses per-chunk enum; wrong/ambiguous fail closed."""
        from unittest import mock
        import apprentice.core as core_mod

        (self.repo / "app.py").write_text("NAME = 'demo'\nTIMEOUT = 30\n", encoding="utf-8")

        # 1) Helper invariants: '#L' in dir names, empty slices never emit invalid enum:[], fail-closed closed-world binding
        self.assertEqual(core_mod._extract_chunk_files(["src#L1/app.py#L1-L20", "src#L1/app.py#L21-L40"]), ["src#L1/app.py"])
        rf_empty = core_mod._structured_schema(["info", "warn", "error"], allowed_files=[], omit_file=False)
        self.assertEqual(
            rf_empty["json_schema"]["schema"]["properties"]["items"]["items"]["properties"]["file"],
            {"type": "string"},
        )
        self.assertEqual(core_mod._bind_chunk_file("", ["app.py"]), "app.py")
        self.assertEqual(core_mod._bind_chunk_file("evil_fake.py", ["app.py"]), "evil_fake.py")
        self.assertEqual(core_mod._bind_chunk_file("app.py (lines 1-50 of 50)", ["app.py"]), "app.py")
        mf = ["a/config.py", "b/config.py", "docs/spec (v2).md"]
        self.assertEqual(core_mod._bind_chunk_file("docs/spec (v2).md", mf), "docs/spec (v2).md")
        self.assertEqual(core_mod._bind_chunk_file("docs/spec (v2).md (lines 1-20 of 20)", mf), "docs/spec (v2).md")
        self.assertEqual(core_mod._bind_chunk_file("a/config.py (git diff)", mf), "a/config.py")
        self.assertEqual(core_mod._bind_chunk_file("=== FILE: b/config.py (lines 1-5 of 5) ===", mf), "b/config.py")
        self.assertEqual(core_mod._bind_chunk_file("config.py (lines 1-5 of 5)", mf), "config.py (lines 1-5 of 5)")
        self.assertEqual(core_mod._bind_chunk_file("c/other.py (lines 1-5 of 5)", mf), "c/other.py (lines 1-5 of 5)")

        # 2) Single-file run_read omits `file` from schema & prompt, stamps canonical path deterministically
        seen_single: list[tuple[str, dict]] = []
        omitted_payload = json.dumps({
            "summary": "Found NAME.",
            "items": [{"start_line": 1, "end_line": 1, "quote": "NAME = 'demo'", "finding": "Defines NAME.", "severity": "info"}],
            "open_questions": [],
        })
        def _fake_single(profile, *, system_prompt, user_prompt, max_tokens, deep, timeout_s, workers=1, response_format=None):
            seen_single.append((system_prompt, response_format))
            return {"content": omitted_payload, "finish_reason": "stop", "prompt_tokens": 120, "completion_tokens": 40, "elapsed_s": 0.1, "saw_thinking": False}
        with mock.patch.object(core_mod, "chat_completion", side_effect=_fake_single):
            rd_s = run_read(mode="answer", files=["app.py"], task="Find NAME", repo=str(self.repo), async_job=False, api_url=self.mock.api_url)
        self.assertEqual(rd_s["status"], "ok")
        self.assertEqual(rd_s["grounding"]["verified_count"], 1)
        self.assertEqual(rd_s["grounding"]["flagged_count"], 0)
        self.assertEqual(rd_s.get("file"), "app.py")
        self.assertNotIn('"file":', seen_single[0][0])
        self.assertNotIn("file", seen_single[0][1]["json_schema"]["schema"]["properties"]["items"]["items"]["properties"])

        # 3) Explicit wrong file emitted on a 1-file chunk MUST STILL fail closed as UNKNOWN_FILE
        wrong_payload = json.dumps({
            "summary": "Wrong file.",
            "items": [{"file": "evil_fake.py", "start_line": 1, "end_line": 1, "quote": "NAME = 'demo'", "finding": "Bad.", "severity": "info"}],
            "open_questions": [],
        })
        with mock.patch.object(core_mod, "chat_completion", return_value={"content": wrong_payload, "finish_reason": "stop", "prompt_tokens": 120, "completion_tokens": 40, "elapsed_s": 0.1, "saw_thinking": False}):
            rd_w = run_read(mode="answer", files=["app.py"], task="Wrong file guard", repo=str(self.repo), async_job=False, api_url=self.mock.api_url)
        self.assertEqual(rd_w["grounding"]["verified_count"], 0)
        self.assertEqual(rd_w["grounding"]["flagged_count"], 1)
        self.assertIn("UNKNOWN_FILE:evil_fake.py", str(rd_w["items"][0]))

        # 4) Multi-file plan emits strict per-chunk `enum` including spaces/parens & colliding basenames
        (self.repo / "docs").mkdir(exist_ok=True)
        (self.repo / "a").mkdir(exist_ok=True)
        (self.repo / "b").mkdir(exist_ok=True)
        (self.repo / "docs/spec (v2).md").write_text("# Spec\nMAX_RETRIES = 7\n", encoding="utf-8")
        (self.repo / "a/config.py").write_text("PORT = 9101\n", encoding="utf-8")
        (self.repo / "b/config.py").write_text("PORT = 9202\n", encoding="utf-8")
        seen_multi_rf: list[dict] = []
        multi_payload = json.dumps({
            "summary": "Mapped multi.",
            "items": [
                {"file": "docs/spec (v2).md", "start_line": 2, "end_line": 2, "quote": "MAX_RETRIES = 7", "finding": "Max retries.", "severity": "info"},
                {"file": "a/config.py", "start_line": 1, "end_line": 1, "quote": "PORT = 9101", "finding": "Port A.", "severity": "info"},
            ],
            "open_questions": [],
        })
        def _fake_multi(profile, *, system_prompt, user_prompt, max_tokens, deep, timeout_s, workers=1, response_format=None):
            seen_multi_rf.append(response_format)
            return {"content": multi_payload, "finish_reason": "stop", "prompt_tokens": 200, "completion_tokens": 60, "elapsed_s": 0.1, "saw_thinking": False}
        with mock.patch.object(core_mod, "chat_completion", side_effect=_fake_multi):
            rd_m = run_read(mode="map", files=["docs/spec (v2).md", "a/config.py", "b/config.py"], task="Map ports", repo=str(self.repo), async_job=False, api_url=self.mock.api_url)
        self.assertEqual(rd_m["status"], "ok")
        self.assertEqual(rd_m["grounding"]["verified_count"], 2)
        f_schema_m = seen_multi_rf[0]["json_schema"]["schema"]["properties"]["items"]["items"]["properties"]["file"]
        self.assertEqual(f_schema_m["enum"], ["docs/spec (v2).md", "a/config.py", "b/config.py"])

    def test_step2c_singleline_quote_and_tight_span_prompt_contract(self) -> None:
        """Step 2C: Both read & review prompts (multi- and single-file) enforce 1-line quotes and tight spans."""
        import apprentice.core as core_mod

        for p in (
            core_mod.READ_SYSTEM_PROMPT,
            core_mod._READ_SYSTEM_PROMPT_SINGLE,
            core_mod.REVIEW_SYSTEM_PROMPT,
            core_mod._REVIEW_SYSTEM_PROMPT_SINGLE,
        ):
            self.assertIn("ONE single verbatim line (10-80 chars)", p)
            self.assertIn("NO newlines", p)
            self.assertIn("tight start_line<=end_line", p)
        self.assertIn("never 1..EOF", core_mod.READ_SYSTEM_PROMPT)
        self.assertIn("never 1..EOF", core_mod._READ_SYSTEM_PROMPT_SINGLE)


if __name__ == "__main__":
    unittest.main()
