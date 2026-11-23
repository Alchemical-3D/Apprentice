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

        # Explicit async_job=False runs synchronously and surfaces context_truncated on multi-chunk overflow (>49K ctx)
        big1 = self.repo / "big1.py"
        big2 = self.repo / "big2.py"
        big1.write_text(("x = 1234567890 # " + "a" * 80 + "\n") * 900, encoding="utf-8")
        big2.write_text(("y = 9876543210 # " + "b" * 80 + "\n") * 900, encoding="utf-8")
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
        # 1) V4 adaptive budget tiers (simplified 3-bracket caps + truncation-safe JSON ceilings)
        self.assertEqual(core_mod._adaptive_read_budget(4500, "map", False, 2048), (5, 1152))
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

        big_csv = self.repo / "data.csv"
        big_csv.write_text("\n".join(f"k{i},{i}" for i in range(500)) + "\n", encoding="utf-8")
        self.assertNotEqual(core_mod._resolve_read_mode("auto", "Show structure of data.csv", [(big_csv, None)], False, False), "outline")
        big_json = self.repo / "cfg.json"
        big_json.write_text(json.dumps({f"k{i}": i for i in range(450)}, indent=2), encoding="utf-8")
        self.assertEqual(core_mod._resolve_read_mode("auto", "Show structure of cfg.json", [(big_json, None)], False, False), "outline")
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

    def test_sprint5_wave_a_slot_gate_duality_concurrency_and_queue_fairness(self) -> None:
        """Wave A F-01: Slot-counting concurrency across independent submits, FIFO backpressure, deep exclusivity, and ref-counted OS lock."""
        from unittest import mock
        import apprentice.core as core_mod

        mgr = SprintManager()
        # 1) Two independent submit() calls MUST run concurrently on max_slots=2 (deterministic Barrier(2) proof!)
        bar = threading.Barrier(2, timeout=2.0)
        peak_conc = 0
        cur_conc = 0
        c_lock = threading.Lock()

        def _par_work(tag: str) -> dict[str, Any]:
            nonlocal peak_conc, cur_conc
            with c_lock:
                cur_conc += 1
                peak_conc = max(peak_conc, cur_conc)
            try:
                bar.wait()
                return {"status": "ok", "tag": tag}
            finally:
                with c_lock:
                    cur_conc -= 1

        j1 = mgr.submit("draft", lambda: _par_work("a"), max_slots=2, exclusive=False)
        j2 = mgr.submit("read", lambda: _par_work("b"), max_slots=2, exclusive=False)
        col = mgr.collect([j1["job_id"], j2["job_id"]], wait_seconds=5.0)
        self.assertEqual(col["completed_count"], 2)
        self.assertEqual(peak_conc, 2)
        self.assertIsNone(mgr._gate_owner)

        # 2) Depth duality + anti-starvation + FIFO queue: 2 STANDARD active -> deep waits -> std1 frees FIRST while std2 still holds Slot #2 -> std3 MUST NOT steal Slot #1 ahead of deep!
        s1_ready, s2_ready, release_s1, release_s2 = threading.Event(), threading.Event(), threading.Event(), threading.Event()
        events: list[str] = []

        def _hold(ev_ready: threading.Event, ev_rel: threading.Event, tag: str) -> dict[str, Any]:
            events.append(f"start:{tag}")
            ev_ready.set()
            ev_rel.wait(timeout=3.0)
            events.append(f"end:{tag}")
            return {"status": "ok"}

        def _rec(tag: str) -> dict[str, Any]:
            events.append(f"start:{tag}:slots={mgr.active_slots()}")
            time.sleep(0.03)
            events.append(f"end:{tag}")
            return {"status": "ok"}

        ja = mgr.submit("read", lambda: _hold(s1_ready, release_s1, "std1"), max_slots=2, exclusive=False)
        jb = mgr.submit("read", lambda: _hold(s2_ready, release_s2, "std2"), max_slots=2, exclusive=False)
        self.assertTrue(s1_ready.wait(2.0) and s2_ready.wait(2.0))
        jd = mgr.submit("review", lambda: _rec("deep"), max_slots=2, exclusive=True)
        time.sleep(0.04)  # Ensure deep waiter enters _gate_waiters before std3
        jc = mgr.submit("read", lambda: _rec("std3"), max_slots=2, exclusive=False)
        time.sleep(0.04)
        release_s1.set()  # Free Slot #1 while Slot #2 (std2) is STILL occupied!
        time.sleep(0.06)  # Without anti-starvation, std3 steals Slot #1 right here!
        release_s2.set()
        col2 = mgr.collect([ja["job_id"], jb["job_id"], jd["job_id"], jc["job_id"]], wait_seconds=5.0)
        self.assertEqual(col2["completed_count"], 4)
        self.assertIsNone(mgr._gate_owner)
        # deep MUST start after both std1 & std2 end, run with active_slots==1, and finish before std3 starts
        i_deep_start = events.index("start:deep:slots=1")
        i_deep_end = events.index("end:deep")
        i_std3_start = next(i for i, e in enumerate(events) if e.startswith("start:std3:"))
        self.assertGreater(i_deep_start, events.index("end:std1"))
        self.assertGreater(i_deep_start, events.index("end:std2"))
        self.assertLess(i_deep_end, i_std3_start)

        # 3) Mixed submit_batch([std, std, deep, std], max_slots=2) preserves 2-slot concurrency AND exclusive deep drain
        bar_b = threading.Barrier(2, timeout=2.0)
        b_ev: list[str] = []
        subs = mgr.submit_batch(
            [
                ("read[1]", lambda _w: (bar_b.wait(), b_ev.append("b1"), {"status": "ok"})[2], False),
                ("read[2]", lambda _w: (bar_b.wait(), b_ev.append("b2"), {"status": "ok"})[2], False),
                ("read[3]", lambda _w: (b_ev.append(f"b3_deep:{mgr.active_slots()}"), {"status": "ok"})[1], True),
                ("read[4]", lambda _w: (b_ev.append("b4"), {"status": "ok"})[1], False),
            ],
            max_slots=2,
        )
        col_b = mgr.collect([s["job_id"] for s in subs], wait_seconds=5.0)
        self.assertEqual(col_b["completed_count"], 4)
        self.assertIn("b3_deep:1", b_ev)
        self.assertGreater(b_ev.index("b4"), b_ev.index("b3_deep:1"))
        self.assertIsNone(mgr._gate_owner)

        # 4) Cross-tool concurrency: foreground sync read completes on Slot #2 WHILE background draft holds Slot #1!
        draft_started, draft_release = threading.Event(), threading.Event()
        orig_chat = core_mod.chat_completion

        def _gated_chat(profile, *, system_prompt, user_prompt, max_tokens, deep, timeout_s, workers=1, **kw):
            if "drafting sidecar" in system_prompt:
                draft_started.set()
                draft_release.wait(timeout=3.0)
                return {"content": "```python\ndef ok():\n    return 1\n```", "finish_reason": "stop", "prompt_tokens": 80, "completion_tokens": 30, "elapsed_s": 0.1, "saw_thinking": False}
            return orig_chat(profile, system_prompt=system_prompt, user_prompt=user_prompt, max_tokens=max_tokens, deep=deep, timeout_s=timeout_s, workers=workers, **kw)

        stage_dir = Path(self._tmp.name) / "stage_wa"
        with mock.patch.object(core_mod, "chat_completion", side_effect=_gated_chat):
            d_sub = run_draft(target_file="wa_conc.py", prompt="Write ok()", repo=str(self.repo), staging_dir=str(stage_dir), smoke_cmd=[], async_job=True, api_url=self.mock.api_url)
            self.assertTrue(draft_started.wait(2.0), "Background draft failed to acquire Slot #1")
            fg_rd = run_read(task="Find VAL", mode="answer", files=["sample.py"], repo=str(self.repo), async_job=False, api_url=self.mock.api_url)
            self.assertEqual(fg_rd["status"], "ok")
            draft_release.set()
            d_col = run_runtime(action="collect", job_ids=[d_sub["job_id"]], wait_seconds=5.0)
            self.assertEqual(d_col["results"][d_sub["job_id"]]["status"], "ok")

        # 5) Ref-counted cross-process lock stays held while 2->1 slots active and releases cleanly on 1->0
        ok1, _ = mgr.acquire_gpu_batch(priority=0, is_deep=False, timeout_s=1.0, slots=1, max_slots=2)
        ok2, _ = mgr.acquire_gpu_batch(priority=0, is_deep=False, timeout_s=1.0, slots=1, max_slots=2)
        self.assertTrue(ok1 and ok2 and mgr.active_slots() == 2)
        fd_ref = mgr._proc_lock_fd
        mgr.release_gpu_batch(slots=1, is_deep=False)
        self.assertEqual(mgr.active_slots(), 1)
        self.assertIs(mgr._proc_lock_fd, fd_ref)  # Still held while Slot #2 active!
        mgr.release_gpu_batch(slots=1, is_deep=False)
        self.assertEqual(mgr.active_slots(), 0)
        self.assertIsNone(mgr._proc_lock_fd)
        self.assertIsNone(mgr._gate_owner)

    def test_sprint5_wave_a_deadlines_timeout_floors_cpu_fastpaths_and_cache(self) -> None:
        """Wave A F-06 & F-08: 25s/90s timeout floors, >10KB & multi-file auto->outline, offline CPU tasks=[], sync/async cache sharing."""
        from unittest import mock
        from apprentice.backends import ModelProfile
        import apprentice.core as core_mod

        core_mod.clear_read_cache()
        # 1) F-08: >10KB (18KB) single-file AND multi-file structural queries auto-resolve to 0-GPU outline
        big_py = self.repo / "big_struct.py"
        big_py.write_text("CONST_A = 1\n" + "".join(f"def func_{i}(x):\n    return x + {i}\n\n" for i in range(450)), encoding="utf-8")
        self.assertGreater(big_py.stat().st_size, 14000)
        c0 = self.mock.total_calls
        ol_big = run_read(task="List all classes and functions in big_struct.py", mode="auto", files=["big_struct.py"], repo=str(self.repo), async_job=False, api_url=self.mock.api_url)
        self.assertEqual(ol_big["mode"], "outline")
        self.assertEqual(ol_big["metrics"]["gpu_elapsed_s"], 0.0)
        self.assertEqual(self.mock.total_calls, c0)

        ol_multi = run_read(task="Show structure and signatures across both files", mode="auto", files=["big_struct.py", "sample.py"], repo=str(self.repo), async_job=False, api_url=self.mock.api_url)
        self.assertEqual(ol_multi["mode"], "outline")
        self.assertEqual(self.mock.total_calls, c0)

        # Semantic query on >10KB still goes to GPU map (no false outline swallow!)
        self.assertEqual(core_mod._resolve_read_mode("auto", "Audit security defects in functions", [(big_py, None)], False, False), "map")

        # 2) F-08: Offline tasks=[outline, sieve] runs 0-GPU cleanly without ONLINE_READY
        log_f = self.repo / "offline.log"
        log_f.write_text("2026-11-22T10:00:00Z INFO ok\n" * 40 + "2026-11-22T10:01:00Z ERROR fail_xyz\n", encoding="utf-8")
        off_tasks = run_read(
            tasks=[
                {"mode": "outline", "files": ["big_struct.py"], "repo": str(self.repo), "task": "outline"},
                {"mode": "sieve", "files": ["offline.log"], "repo": str(self.repo), "task": "sieve"},
            ],
            async_job=False, api_url="http://127.0.0.1:1",
        )
        self.assertEqual(off_tasks["status"], "ok")
        self.assertEqual(off_tasks["parallel_slots"], 0)
        self.assertEqual(off_tasks["sprint_count"], 2)
        self.assertTrue(any("fail_xyz" in it for it in off_tasks["results"][1]["items"]))

        # 3) F-08: Async read populates cache hit cleanly by identical sync read (is_async excluded from key)
        c1 = self.mock.total_calls
        sub = run_read(task="Check VAL cache sharing", mode="map", files=["sample.py"], repo=str(self.repo), async_job=True, api_url=self.mock.api_url)
        col = run_runtime(action="collect", job_ids=[sub["job_id"]], wait_seconds=5.0)
        self.assertEqual(col["results"][sub["job_id"]]["status"], "ok")
        self.assertEqual(self.mock.total_calls, c1 + 1)
        sync_hit = run_read(task="Check VAL cache sharing", mode="map", files=["sample.py"], repo=str(self.repo), async_job=False, api_url=self.mock.api_url)
        self.assertTrue(sync_hit.get("cached"))
        self.assertEqual(sync_hit["metrics"]["gpu_elapsed_s"], 0.0)
        self.assertEqual(self.mock.total_calls, c1 + 1)

        # 4) F-06: Physics timeout floors (25s STANDARD / 90s deep on fast VRAM; scales up to 90s on slow MoE) & dynamic cold margin
        self.assertEqual(core_mod._turn_budget_margin([], default_s=8.0), 6.0)
        self.assertEqual(core_mod._turn_budget_margin([], default_s=16.0), 12.0)
        seen_tos: list[float] = []
        p_fast = ModelProfile("lmstudio", self.mock.api_url, "ONLINE_READY", "gemma-4-26b-a4b-it", 49152, "M", True, 3500.0, 75.0, 2, True, effective_slots=2)
        p_slow = ModelProfile("lmstudio", self.mock.api_url, "ONLINE_READY", "qwen3.6-35b-a3b", 49152, "M", True, 400.0, 25.0, 2, True, effective_slots=2)
        from apprentice.planner import ContextChunk, ExecutionPlan
        ch = ContextChunk(1, 1, "1: VAL = 123", 100, 12, ["sample.py#L1-L1"])
        with mock.patch.object(core_mod, "chat_completion", side_effect=lambda *a, **kw: (seen_tos.append(kw["timeout_s"]), {"content": '{"summary":"ok","items":[],"open_questions":[]}', "finish_reason": "stop", "prompt_tokens": 50, "completion_tokens": 20, "elapsed_s": 0.1, "saw_thinking": False})[1]):
            core_mod._run_chunks_bounded(p_fast, ExecutionPlan(True, None, False, "M", 1024, 30000, 100, 3.0, [ch], 12), system_prompt="s", build_user_msg=lambda _: "u", deep=False, workers=1)
            core_mod._run_chunks_bounded(p_slow, ExecutionPlan(True, None, False, "M", 1024, 30000, 100, 45.0, [ch], 12), system_prompt="s", build_user_msg=lambda _: "u", deep=False, workers=1)
            core_mod._run_chunks_bounded(p_fast, ExecutionPlan(True, None, True, "M", 4096, 30000, 100, 20.0, [ch], 12), system_prompt="s", build_user_msg=lambda _: "u", deep=True, workers=1)
        self.assertEqual(seen_tos[0], 25.0)
        self.assertEqual(seen_tos[1], 90.0)
        self.assertEqual(seen_tos[2], 90.0)

        # 5) Shared-vs-exclusive draft check: small context stays exclusive=False; oversized (>kv_slot_cap) upgrades to exclusive=True
        self.assertFalse(core_mod._draft_needs_exclusive(p_fast, "Write small test", ["sample.py"], str(self.repo)))
        huge_ctx = self.repo / "huge_ctx.py"
        huge_ctx.write_text("x = 1234567890 # " + ("a" * 80 + "\n") * 800, encoding="utf-8")
        self.assertTrue(core_mod._draft_needs_exclusive(p_fast, "Write test", ["huge_ctx.py"], str(self.repo)))

    def test_sprint5_wave_c_f07_draft_headroom_unified_kv_read_budget_and_snippets(self) -> None:
        """Wave C F-07: avail_out fix, 0.10*ctx starvation removal, unified-KV draft safety, stdout heal, per-chunk budget, >15KB snippets."""
        from unittest import mock
        from apprentice.backends import ModelProfile
        import apprentice.core as core_mod

        # 1) _compute_draft_max_out across 6/8/12/16/24/32 GB pools: removes 0.10*ctx starvation & enforces unified-KV slot share!
        p_6g = ModelProfile("lmstudio", self.mock.api_url, "ONLINE_READY", "qwen3-4b", 8192, "S", False, 1000.0, 55.0, 1, False, effective_slots=1)
        p_8g = ModelProfile("lmstudio", self.mock.api_url, "ONLINE_READY", "gemma-4-e4b-it", 24576, "S", True, 1000.0, 55.0, 1, False, effective_slots=1)
        p_12g = ModelProfile("lmstudio", self.mock.api_url, "ONLINE_READY", "gemma-4-12b-it-q4", 16384, "M", True, 1600.0, 55.0, 2, True, effective_slots=2, kv_is_unified=True)
        p_12g_o = ModelProfile("ollama", self.mock.api_url, "ONLINE_READY", "qwen3-14b-q4", 16384, "M", True, 1600.0, 55.0, 2, True, effective_slots=2, kv_is_unified=False)
        p_16g = ModelProfile("lmstudio", self.mock.api_url, "ONLINE_READY", "gemma-4-26b-a4b-it", 49152, "M", True, 4000.0, 77.0, 2, True, effective_slots=2, kv_is_unified=True)

        d_6g, _ = core_mod._compute_draft_max_out(p_6g, in_tok=3000, shared_slot=False)
        d_8g, _ = core_mod._compute_draft_max_out(p_8g, in_tok=3000, shared_slot=False)
        d_12g_excl, _ = core_mod._compute_draft_max_out(p_12g, in_tok=5000, shared_slot=False)
        d_12g_sh_small, ctx_12g_sh = core_mod._compute_draft_max_out(p_12g, in_tok=2500, shared_slot=True)
        d_12g_sh_big, _ = core_mod._compute_draft_max_out(p_12g, in_tok=5000, shared_slot=True)
        d_12g_o, _ = core_mod._compute_draft_max_out(p_12g_o, in_tok=5000, shared_slot=True)
        d_16g_sh, _ = core_mod._compute_draft_max_out(p_16g, in_tok=3000, shared_slot=True)

        self.assertEqual(d_6g, 2048)       # 6GB 8K gets full 2048 (not 1474)
        self.assertEqual(d_8g, 3072)       # 8GB 24K Tier S gets 3072 (not 2048)
        self.assertEqual(d_12g_excl, 3584) # 12GB 16K exclusive gets full 3584 (not starved to 1638!)
        self.assertEqual(d_12g_sh_small, 3584)
        self.assertEqual(ctx_12g_sh, 8192)
        # Unified-KV shared slot on 12GB 16K with 5000 in_tok MUST cap output so Slot #1 + Slot #2 NEVER exceed 16384!
        self.assertLessEqual(5000 + d_12g_sh_big + 320, 8192)
        self.assertEqual(d_12g_o, 3584)    # Non-unified Ollama keeps full 3584 even shared!
        self.assertEqual(d_16g_sh, 3584)

        # 2) _draft_needs_exclusive upgrades 12GB 16K medium context (~11KB = ~4400 tok) to exclusive so it gets full 3584 safely!
        med_ctx = self.repo / "med_ctx_12g.py"
        med_ctx.write_text("x = 1234567890 # " + ("z" * 80 + "\n") * 120, encoding="utf-8")
        self.assertTrue(core_mod._draft_needs_exclusive(p_12g, "Write unit tests", ["med_ctx_12g.py"], str(self.repo)))
        self.assertFalse(core_mod._draft_needs_exclusive(p_12g_o, "Write unit tests", ["med_ctx_12g.py"], str(self.repo)))
        self.assertFalse(core_mod._draft_needs_exclusive(p_16g, "Write unit tests", ["med_ctx_12g.py"], str(self.repo)))

        # 3) avail_out uses chunks[0].est_tokens (NOT overflowing plan.est_input_tokens!) & self-heal captures smoke stdout!
        big_a, big_b = self.repo / "ovf_a.py", self.repo / "ovf_b.py"
        big_a.write_text(("a = 1 # " + "x" * 80 + "\n") * 850, encoding="utf-8")
        big_b.write_text(("b = 2 # " + "y" * 80 + "\n") * 850, encoding="utf-8")
        seen_max_toks: list[int] = []
        seen_fix_prompts: list[str] = []

        def _fake_draft_chat(profile, *, system_prompt, user_prompt, max_tokens, deep, timeout_s, workers=1, **kw):
            seen_max_toks.append(max_tokens)
            if len(seen_max_toks) == 1:
                return {"content": "```python\nprint('STDOUT_FAILURE_TOKEN_XYZ')\nraise SystemExit(1)\n```", "finish_reason": "stop", "prompt_tokens": 100, "completion_tokens": 20, "elapsed_s": 0.1, "saw_thinking": False}
            seen_fix_prompts.append(user_prompt)
            return {"content": "```python\nprint('PASS')\n```", "finish_reason": "stop", "prompt_tokens": 100, "completion_tokens": 12, "elapsed_s": 0.1, "saw_thinking": False}

        stg = Path(self._tmp.name) / "stage_f07"
        with mock.patch.object(core_mod, "chat_completion", side_effect=_fake_draft_chat):
            dr = run_draft(
                target_file="heal_stdout.py", prompt="Print PASS", context_files=["ovf_a.py", "ovf_b.py"],
                repo=str(self.repo), staging_dir=str(stg), smoke_cmd=["{file}"], async_job=False, api_url=self.mock.api_url,
            )
        self.assertEqual(dr["status"], "ok")
        self.assertTrue(dr["healed"])
        self.assertTrue(dr.get("context_truncated"))
        # On 49K ctx with dropped chunk 2, chunk 0 still leaves room for >2048 output (not clamped to 2048 by negative avail_out!)
        self.assertGreater(seen_max_toks[0], 2048)
        self.assertTrue(seen_fix_prompts and "STDOUT_FAILURE_TOKEN_XYZ" in seen_fix_prompts[0])

        # 4) _adaptive_read_budget large single-chunk (>36KB) + multi-chunk item compression
        self.assertEqual(core_mod._adaptive_read_budget(48000, "map", False, 2048, total_chunks=1), (8, 2048))
        self.assertEqual(core_mod._adaptive_read_budget(34000, "map", False, 2048, total_chunks=2), (5, 1536))
        self.assertEqual(core_mod._adaptive_read_budget(48000, "map", False, 1024, total_chunks=1), (8, 1024))  # Never exceeds plan_max_out!

        # 5) _extract_top_snippet attaches verbatim <=24L snippet on >15KB (30KB) targeted <=2-item reads, stays None on >=3 items!
        big_tgt = self.repo / "big_30kb.py"
        big_tgt.write_text("TARGET_VAL = 999\n" + ("# filler line 1234567890abcdef\n" * 1000), encoding="utf-8")
        self.assertGreater(big_tgt.stat().st_size, 28000)
        one_item = [{"file": "big_30kb.py", "start_line": 1, "end_line": 1, "quote": "TARGET_VAL = 999", "finding": "const", "verified": True}]
        snip_1 = core_mod._extract_top_snippet(one_item, [(big_tgt, None)], self.repo, eff_mode="map", raw_bytes=big_tgt.stat().st_size)
        self.assertIsNotNone(snip_1)
        assert snip_1 is not None
        self.assertIn("TARGET_VAL = 999", snip_1["text"])
        three_items = one_item * 3
        self.assertIsNone(core_mod._extract_top_snippet(three_items, [(big_tgt, None)], self.repo, eff_mode="map", raw_bytes=big_tgt.stat().st_size))

    def test_sprint5_wt01_atomic_json_concurrency_and_linearized_active_jobs(self) -> None:
        """WT-01 (5 vectors): multi-thread atomic JSON, RO cleanup, concurrent sprint storm, no stale resurrection, concurrent profile persist."""
        from concurrent.futures import ThreadPoolExecutor
        from apprentice.backends import ModelProfile, _load_cached_profiles, _persist_profile, atomic_write_json
        from apprentice.sprint import SprintManager, _active_jobs_path

        cache_dir = Path(os.environ["APPRENTICE_CACHE_DIR"])

        # Vector 1: 8 threads x 40 concurrent writes to one JSON file -> always valid JSON, 0 orphan .tmp, 0600 perms
        target = cache_dir / "race_test.json"
        errs: list[Exception] = []

        def _write_many(tid: int) -> None:
            for step in range(40):
                ok = atomic_write_json(target, {"tid": tid, "step": step, "pad": "x" * 120})
                if not ok:
                    errs.append(RuntimeError("write returned False"))
                try:
                    obj = json.loads(target.read_text(encoding="utf-8"))
                    if "tid" not in obj:
                        errs.append(ValueError("corrupt payload"))
                except Exception as exc:
                    errs.append(exc)

        with ThreadPoolExecutor(max_workers=8) as ex:
            list(ex.map(_write_many, range(8)))
        self.assertEqual(errs, [])
        self.assertEqual(list(cache_dir.glob("*.tmp")), [])
        if os.name == "posix":
            self.assertEqual(os.stat(target).st_mode & 0o777, 0o600)

        # Vector 2: Read-only directory fails gracefully (returns False, no crash, 0 orphan .tmp files)
        if os.name == "posix":
            ro_dir = cache_dir / "ro_atomic"
            ro_dir.mkdir()
            os.chmod(ro_dir, 0o500)
            try:
                self.assertFalse(atomic_write_json(ro_dir / "blocked.json", {"a": 1}))
                self.assertEqual(list(ro_dir.glob("*.tmp")), [])
            finally:
                os.chmod(ro_dir, 0o700)

        # Vector 3: Concurrent SprintManager submit/complete/collect storm -> valid active_jobs.json & clean unlink at end
        mgr = SprintManager()
        subs = [
            mgr.submit(f"read_{i}", lambda idx=i: (time.sleep(0.01), {"status": "ok", "i": idx})[1], max_slots=4)
            for i in range(12)
        ]
        col = mgr.collect([s["job_id"] for s in subs], wait_seconds=5.0)
        self.assertEqual(col["completed_count"], 12)
        self.assertFalse(_active_jobs_path().exists(), "Collected jobs leaked in active_jobs.json")
        self.assertEqual(list(cache_dir.glob("*.tmp")), [])

        # Vector 4: Linearized _jobs_file_lock prevents stale-snapshot resurrection after collect() unlinks active_jobs.json
        j_one = mgr.submit("read", lambda: {"status": "ok"}, max_slots=2)
        self.assertEqual(mgr.collect([j_one["job_id"]], wait_seconds=5.0)["completed_count"], 1)
        with ThreadPoolExecutor(max_workers=4) as ex:
            list(ex.map(lambda _: mgr._sync_active_jobs_file(), range(16)))
        self.assertFalse(_active_jobs_path().exists())

        # Vector 5: Concurrent _persist_profile() across 4 distinct models retains all 4 keys intact with 0 orphan .tmp
        profs = [
            ModelProfile("lmstudio", "http://127.0.0.1:1234/v1", "ONLINE_READY", f"model-{k}b", 16384 * (k + 1), "M", True, 1000.0 + k * 500, 50.0 + k, 2, True, runtime_sig=f"hw=test|slots=2|m={k}")
            for k in range(4)
        ]
        with ThreadPoolExecutor(max_workers=8) as ex:
            list(ex.map(lambda idx: _persist_profile(profs[idx % 4]), range(40)))
        saved = _load_cached_profiles()
        for p in profs:
            self.assertIn(p.cache_key(), saved)
            self.assertEqual(saved[p.cache_key()]["pp_tok_s"], p.pp_tok_s)
        self.assertEqual(list(cache_dir.glob("*.tmp")), [])

    def test_sprint5_wt03_async_cpu_fastpath_offline_and_gpu_bypass(self) -> None:
        """WT-03 (6 vectors): async outline/sieve single & batch offline, zero deep-GPU-gate blocking, firewall fail-closed, mixed fallback."""
        from apprentice.safety import SafetyFirewallError
        from apprentice.sprint import get_sprint_manager

        mod_f = self.repo / "wt03_mod.py"
        mod_f.write_text("CONST_WT3 = 42\n" + "".join(f"def fn_{i}(x): return x + {i}\n" for i in range(200)), encoding="utf-8")
        log_f = self.repo / "wt03.log"
        log_f.write_text("2026-11-22T10:00:00Z INFO ok\n" * 30 + "2026-11-22T10:01:00Z ERROR wt03_boom\n", encoding="utf-8")
        bad_url = "http://127.0.0.1:1"

        # Vector 1: Single auto->outline with async_job=True succeeds OFFLINE & collects with wait_seconds=0
        sub_ol = run_read(task="List all functions in wt03_mod.py", mode="auto", files=["wt03_mod.py"], repo=str(self.repo), async_job=True, api_url=bad_url)
        self.assertEqual(sub_ol["status"], "submitted")
        self.assertTrue(sub_ol.get("cpu_instant"))
        col_ol = run_runtime(action="collect", job_ids=[sub_ol["job_id"]], wait_seconds=0.0)
        res_ol = col_ol["results"][sub_ol["job_id"]]
        self.assertEqual(res_ol["status"], "ok")
        self.assertEqual(res_ol["mode"], "outline")
        self.assertEqual(res_ol["metrics"]["gpu_elapsed_s"], 0.0)

        # Vector 2: Single auto->sieve on .log with async_job=True succeeds OFFLINE
        sub_sv = run_read(task="Check log errors", mode="auto", files=["wt03.log"], repo=str(self.repo), async_job=True, api_url=bad_url)
        self.assertEqual(sub_sv["status"], "submitted")
        res_sv = run_runtime(action="collect", job_ids=[sub_sv["job_id"]], wait_seconds=0.0)["results"][sub_sv["job_id"]]
        self.assertEqual(res_sv["mode"], "sieve")
        self.assertTrue(any("wt03_boom" in it for it in res_sv["items"]))

        # Vector 3: Multi-task async_job=True tasks=[outline, sieve] succeeds OFFLINE & collects both jobs
        sub_b = run_read(
            tasks=[
                {"task": "outline", "mode": "outline", "files": ["wt03_mod.py"], "repo": str(self.repo)},
                {"task": "sieve", "mode": "sieve", "files": ["wt03.log"], "repo": str(self.repo)},
            ],
            async_job=True, api_url=bad_url,
        )
        self.assertEqual(sub_b["status"], "sprint_submitted")
        self.assertEqual(len(sub_b["job_ids"]), 2)
        col_b = run_runtime(action="collect", job_ids=sub_b["job_ids"], wait_seconds=0.0)
        self.assertEqual(col_b["completed_count"], 2)

        # Vector 4: Completely bypasses GPU gate even while an exclusive deep=True job holds the gate!
        mgr = get_sprint_manager()
        ok_d, _ = mgr.acquire_gpu_batch(priority=0, is_deep=True, timeout_s=2.0, slots=1, max_slots=1)
        self.assertTrue(ok_d)
        try:
            t0 = time.perf_counter()
            sub_busy = run_read(task="Show symbols", mode="outline", files=["wt03_mod.py"], repo=str(self.repo), async_job=True, api_url=self.mock.api_url)
            sync_busy = run_read(task="Sieve log", mode="sieve", files=["wt03.log"], repo=str(self.repo), async_job=False, api_url=self.mock.api_url)
            dt = time.perf_counter() - t0
            self.assertLess(dt, 1.0, f"0-GPU CPU read stalled behind deep GPU gate: {dt:.2f}s")
            self.assertEqual(sub_busy["status"], "submitted")
            self.assertEqual(sync_busy["status"], "ok")
            run_runtime(action="collect", job_ids=[sub_busy["job_id"]], wait_seconds=0.0)
        finally:
            mgr.release_gpu_batch(slots=1, is_deep=True)

        # Vector 5: Safety firewall remains strictly fail-closed on async CPU fast-path (.env & .step)
        (self.repo / ".env").write_text("SECRET=1\n", encoding="utf-8")
        (self.repo / "part.step").write_text("ISO-10303-21;\n", encoding="utf-8")
        with self.assertRaises(SafetyFirewallError):
            run_read(task="outline", mode="outline", files=[".env"], repo=str(self.repo), async_job=True, api_url=bad_url)
        with self.assertRaises(SafetyFirewallError):
            run_read(task="outline", mode="outline", files=["part.step"], repo=str(self.repo), async_job=True, api_url=bad_url)

        # Vector 6: Mixed tasks=[outline, map] with async_job=True while OFFLINE falls back cleanly to status='offline'
        mix_off = run_read(
            tasks=[
                {"task": "outline", "mode": "outline", "files": ["wt03_mod.py"], "repo": str(self.repo)},
                {"task": "Find security bugs", "mode": "map", "files": ["wt03_mod.py"], "repo": str(self.repo)},
            ],
            async_job=True, api_url=bad_url,
        )
        self.assertEqual(mix_off["status"], "offline")

    def test_sprint5_deep_validation_concurrency_kv_and_recovery_vectors(self) -> None:
        """Deep validation >=2x edge vectors: atomic cleanup, _plan_kv_safe split, bounded pool guards, SprintManager gate/leak guards."""
        from unittest import mock
        from apprentice.backends import ModelProfile, atomic_write_json
        import apprentice.core as core_mod

        cache_dir = Path(os.environ["APPRENTICE_CACHE_DIR"])

        # 1) atomic_write_json replace-onto-directory OSError proves tmp.unlink() removes created .tmp file cleanly (2 dirs)
        for tag in ("d1", "d2"):
            d_target = cache_dir / f"is_dir_{tag}"
            d_target.mkdir(parents=True, exist_ok=True)
            self.assertFalse(atomic_write_json(d_target, {"k": tag}))
            self.assertEqual(list(cache_dir.glob(f".is_dir_{tag}.*.tmp")), [])

        # 2) _resolve_read_mode stat OSError, _kv_slot_limit None branches, _try_cpu_fast_mode None branches
        ghost1, ghost2 = self.repo / "ghost_1.py", self.repo / "ghost_2.py"
        self.assertEqual(core_mod._resolve_read_mode("auto", "list functions", [(ghost1, None)], False, False), "map")
        self.assertEqual(core_mod._resolve_read_mode("auto", "list outline of functions", [(ghost2, None)], False, False), "map")

        p_s1 = ModelProfile("lmstudio", self.mock.api_url, "ONLINE_READY", "qwen3-4b-q4", 8192, "S", False, 1000.0, 55.0, 1, False, effective_slots=1)
        p_ol = ModelProfile("ollama", self.mock.api_url, "ONLINE_READY", "qwen3-14b-q4", 32768, "M", True, 1600.0, 55.0, 2, True, effective_slots=2, kv_is_unified=False)
        self.assertIsNone(core_mod._kv_slot_limit(p_s1))
        self.assertIsNone(core_mod._kv_slot_limit(p_ol))
        self.assertIsNone(core_mod._try_cpu_fast_mode("outline", "auto", None, str(self.repo), False, False))
        self.assertIsNone(core_mod._try_cpu_fast_mode("outline", "auto", ["sample.py"], str(self.repo), True, False))
        self.assertIsNone(core_mod._try_cpu_fast_mode("outline", "auto", ["sample.py"], str(self.repo), False, True))

        # 3) _plan_kv_safe unified-KV auto-re-split on 12GB 16K 2-slot (both read file & review diff -> >=2 KV-safe chunks!)
        p_12u = ModelProfile("lmstudio", self.mock.api_url, "ONLINE_READY", "gemma-4-12b-it-q4", 16384, "M", True, 1800.0, 60.0, 2, True, effective_slots=2, kv_is_unified=True, bytes_per_token=2.8)
        f_22k = self.repo / "kv_split_22k.py"
        f_22k.write_text("".join(f"def fn_{i:04d}(v): return v + {i}  # unified kv test line\n" for i in range(420)), encoding="utf-8")
        pl_r = core_mod._plan_kv_safe(p_12u, prompt="map", context_items=[(f_22k, None)], repo_root=self.repo, include_git_diff=False, deep=False, precomputed_diff="")
        self.assertTrue(pl_r.allowed and len(pl_r.chunks) >= 2)
        fake_diff = "".join(f"+def diff_fn_{i:04d}(a): return a + {i}  # unified kv diff\n" for i in range(420))
        pl_rv = core_mod._plan_kv_safe(p_12u, prompt="review", context_items=[], repo_root=self.repo, include_git_diff=True, deep=False, precomputed_diff=fake_diff)
        self.assertTrue(pl_rv.allowed and len(pl_rv.chunks) >= 2)
        # Exercise 2nd live _execute_review on git repo for untracked discovery & review coverage
        rv2 = run_review(repo=str(self.repo), include_git_diff=True, deep=False, async_job=False, api_url=self.mock.api_url)
        self.assertIn(rv2["status"], {"ok", "partial", "handoff_to_cloud"})

        # 4) 2nd sync & async pure-CPU tasks=[...] calls (auto->outline + auto->sieve)
        log2 = self.repo / "dv2.log"
        log2.write_text("2026-11-22T10:00:00Z INFO ok\n" * 20 + "2026-11-22T10:01:00Z ERROR dv2_err\n", encoding="utf-8")
        cpu_batch = [
            {"task": "list functions", "mode": "auto", "files": ["kv_split_22k.py"], "repo": str(self.repo)},
            {"task": "check errors", "mode": "auto", "files": ["dv2.log"], "repo": str(self.repo)},
        ]
        sync_c2 = run_read(tasks=cpu_batch, async_job=False, api_url="http://127.0.0.1:1")
        self.assertEqual(sync_c2["status"], "ok")
        async_c2 = run_read(tasks=cpu_batch, async_job=True, api_url="http://127.0.0.1:1")
        self.assertEqual(async_c2["status"], "sprint_submitted")
        run_runtime(action="collect", job_ids=async_c2["job_ids"], wait_seconds=0.0)

        # 5) _draft_needs_exclusive: Tier S False, SafetyFirewallError deferral (.env & .step), and Path.stat OSError skip (2 files)
        self.assertFalse(core_mod._draft_needs_exclusive(p_s1, "Write tests", ["sample.py"], str(self.repo)))
        (self.repo / ".env").write_text("SECRET=1\n", encoding="utf-8")
        (self.repo / "cad.step").write_text("ISO-10303-21;\n", encoding="utf-8")
        self.assertFalse(core_mod._draft_needs_exclusive(p_12u, "Write tests", [".env"], str(self.repo)))
        self.assertFalse(core_mod._draft_needs_exclusive(p_12u, "Write tests", ["cad.step"], str(self.repo)))
        with mock.patch("pathlib.Path.stat", side_effect=OSError("stat failed")):
            self.assertFalse(core_mod._draft_needs_exclusive(p_12u, "Write tests", ["sample.py", "kv_split_22k.py"], str(self.repo)))

        # 6) _run_bounded_pool: turn_budget stop (2x), try_acquire_gpu_slot rejection (2x), on_err fallback (2x), extra_held finally cleanup (2x)
        for _ in range(2):
            res_tb, nxt_tb, reason_tb = core_mod._run_bounded_pool(
                3, 1, lambda i: {"i": i}, deep=False, deadline=time.perf_counter() + 2.0,
                get_lat=lambda _r: 1.0, on_err=lambda _i, _e: None, default_margin_s=10.0,
            )
            self.assertEqual((len(res_tb), nxt_tb, reason_tb), (1, 1, "turn_budget"))

        mgr = SprintManager()
        # Hold 1 slot out of cap=1 so try_acquire_gpu_slot returns False inside _run_bounded_pool (2 runs)
        ok_b, _ = mgr.acquire_gpu_batch(priority=0, is_deep=False, timeout_s=1.0, slots=1, max_slots=1)
        self.assertTrue(ok_b)
        try:
            for _ in range(2):
                r_cap, n_cap, _ = core_mod._run_bounded_pool(
                    2, 2, lambda i: {"ok": i}, deep=False, deadline=None,
                    get_lat=lambda _r: 0.1, on_err=lambda _i, _e: None, slot_mgr=mgr, slot_cap=1, slot_priority=0,
                )
                self.assertEqual((len(r_cap), n_cap), (2, 2))
        finally:
            mgr.release_gpu_batch(slots=1, is_deep=False)

        # on_err fallback dict (2 distinct exceptions)
        r_err, _, _ = core_mod._run_bounded_pool(
            2, 1, lambda i: (_ for _ in ()).throw(TimeoutError("timed out") if i == 0 else ValueError("bad")),
            deep=False, deadline=None, get_lat=lambda _r: 0.1,
            on_err=lambda i, exc: {"idx": i, "err": type(exc).__name__},
        )
        self.assertEqual(r_err[0]["err"], "TimeoutError")
        self.assertEqual(r_err[1]["err"], "ValueError")

        # extra_held finally cleanup when on_err raises while sibling holds Slot #2 (2 runs -> 0 slot leak!)
        for _ in range(2):
            ok_ex, _ = mgr.acquire_gpu_batch(priority=0, is_deep=False, timeout_s=1.0, slots=1, max_slots=2)
            self.assertTrue(ok_ex)
            ev_started, ev_sib = threading.Event(), threading.Event()
            try:
                def _work_ex(i: int) -> dict[str, Any]:
                    if i == 1:
                        ev_started.set()
                        ev_sib.wait(timeout=0.5)
                        return {"i": 1}
                    ev_started.wait(timeout=0.5)
                    raise ValueError("trigger_on_err")
                with self.assertRaises(RuntimeError):
                    core_mod._run_bounded_pool(
                        2, 2, _work_ex, deep=False, deadline=None,
                        get_lat=lambda _r: 0.1,
                        on_err=lambda _i, _e: (_ for _ in ()).throw(RuntimeError("boom")),
                        slot_mgr=mgr, slot_cap=2, slot_priority=0,
                    )
                self.assertEqual(mgr.active_slots(), 1)
            finally:
                ev_sib.set()
                mgr.release_gpu_batch(slots=1, is_deep=False)
            self.assertEqual(mgr.active_slots(), 0)

        # 7) SprintManager gate guards: timeout (std & deep), proc_lock fail on deep (2x), try_acquire_gpu_slot all 3 guards (2x each),
        #    _fail_busy 2-item batch, priority-0 yield in submit_batch._launch (2x), and base_held finally cleanup (2x)
        # 7a) try_acquire_gpu_slot when idle (0 slots) & while deep active
        self.assertFalse(mgr.try_acquire_gpu_slot(max_slots=2, priority=0))
        ok_d, _ = mgr.acquire_gpu_batch(priority=0, is_deep=True, timeout_s=1.0, slots=1, max_slots=1)
        self.assertTrue(ok_d)
        try:
            self.assertFalse(mgr.try_acquire_gpu_slot(max_slots=2, priority=0))
            ok_to1, own1 = mgr.acquire_gpu_batch(priority=1, is_deep=False, timeout_s=0.06, slots=1, max_slots=2)
            self.assertFalse(ok_to1)
            self.assertEqual(own1, "deep")
            # 2-item submit_batch fails busy on both items!
            busy_subs = mgr.submit_batch(
                [("read[1]", lambda _w: {"status": "ok"}, False), ("read[2]", lambda _w: {"status": "ok"}, False)],
                max_slots=2, gate_timeout_s=0.06,
            )
            col_busy = mgr.collect([s["job_id"] for s in busy_subs], wait_seconds=2.0)
            self.assertEqual(col_busy["completed_count"], 2)
            self.assertTrue(all(col_busy["results"][s["job_id"]]["status"] == "busy" for s in busy_subs))
        finally:
            mgr.release_gpu_batch(slots=1, is_deep=True)

        # 7b) acquire_gpu_batch timeout while standard full + try_acquire_gpu_slot cap full (2x) & waiter guard (2x)
        ok_s1, _ = mgr.acquire_gpu_batch(priority=0, is_deep=False, timeout_s=1.0, slots=1, max_slots=1)
        self.assertTrue(ok_s1)
        try:
            ok_to2, own2 = mgr.acquire_gpu_batch(priority=1, is_deep=False, timeout_s=0.06, slots=1, max_slots=1)
            self.assertFalse(ok_to2)
            self.assertEqual(own2, "standard")
            self.assertFalse(mgr.try_acquire_gpu_slot(max_slots=1, priority=0))
            ok_s2, _ = mgr.acquire_gpu_batch(priority=0, is_deep=False, timeout_s=1.0, slots=1, max_slots=2)
            self.assertTrue(ok_s2)
            self.assertFalse(mgr.try_acquire_gpu_slot(max_slots=2, priority=0))
            mgr.release_gpu_batch(slots=1, is_deep=False)
            # Queue prio=0 waiter, then deep waiter -> try_acquire_gpu_slot(priority=1) rejects both!
            with mgr._gate_cond:
                mgr._gate_waiters.append((0, 999991, 1, False))
            self.assertFalse(mgr.try_acquire_gpu_slot(max_slots=2, priority=1))
            with mgr._gate_cond:
                mgr._gate_waiters.remove((0, 999991, 1, False))
                mgr._gate_waiters.append((1, 999992, 1, True))
            self.assertFalse(mgr.try_acquire_gpu_slot(max_slots=2, priority=1))
            with mgr._gate_cond:
                mgr._gate_waiters.remove((1, 999992, 1, True))
        finally:
            mgr.release_gpu_batch(slots=1, is_deep=False)

        # 7c) _acquire_proc_lock failure on is_deep=True resets _deep_active=False cleanly (2x)
        with mock.patch.object(mgr, "_acquire_proc_lock", return_value=False):
            for _ in range(2):
                ok_pf, own_pf = mgr.acquire_gpu_batch(priority=0, is_deep=True, timeout_s=0.1, slots=1, max_slots=1)
                self.assertFalse(ok_pf)
                self.assertEqual(own_pf, "external_process")
                self.assertFalse(mgr._deep_active)
                self.assertIsNone(mgr._gate_owner)

        # 7d) submit_batch._launch priority-0 yield (2x): yields Slot #2 when prio=0 waiter is queued
        for _ in range(2):
            ev_go = threading.Event()
            with mock.patch.object(mgr, "has_priority_waiter", side_effect=[True, False, False, False, False, False]):
                ys = mgr.submit_batch(
                    [
                        ("read[1]", lambda _w: (ev_go.set(), {"status": "ok"})[1], False),
                        ("read[2]", lambda _w: {"status": "ok"}, False),
                    ],
                    max_slots=2,
                )
                col_y = mgr.collect([s["job_id"] for s in ys], wait_seconds=3.0)
                self.assertEqual(col_y["completed_count"], 2)

        # 7e) submit_batch._driver finally base_held cleanup on unexpected get_slots failure (2x -> 0 slot leak!)
        for _ in range(2):
            calls_gs = [0]
            ev_boom = threading.Event()
            def _boom_slots(_d: bool, c=calls_gs, ev=ev_boom) -> int:
                c[0] += 1
                if c[0] >= 2:
                    ev.set()
                    raise RuntimeError("injected get_slots failure")
                return 2
            mgr.submit_batch([("read[1]", lambda _w: {"status": "ok"}, False)], max_slots=2, get_slots=_boom_slots)
            self.assertTrue(ev_boom.wait(2.0), "get_slots fault never triggered")
            deadline_w = time.monotonic() + 2.0
            while mgr.active_slots() > 0 and time.monotonic() < deadline_w:
                time.sleep(0.01)
            self.assertEqual(mgr.active_slots(), 0)
            self.assertIsNone(mgr._gate_owner)

    def test_vram_off01_to_off04_prefilter_snippets_draft_and_routing(self) -> None:
        """OFF-01..OFF-04: 0-GPU chunk prefilter, fast-VRAM budgets + multi-hunk snippets, draft REPO_ROOT hint, tools/reports routing."""
        from apprentice import core as core_mod
        from apprentice.hook import _is_substantial_draft
        from apprentice.planner import ContextChunk, ExecutionPlan

        # OFF-01: _prefilter_plan_chunks drops 0-hit chunks on >=3-chunk targeted reads & keeps fail-safe no-op on <=2 or even spread
        mk = lambda idx, tot, txt: ContextChunk(idx, tot, txt, 100, len(txt), [f"f.py#L{idx}"])
        mk_plan = lambda chs: ExecutionPlan(True, None, False, "M", 1024, 16000, 1000, 1.0, chs, sum(c.raw_bytes for c in chs))
        plan5 = mk_plan([
            mk(1, 5, "def helper_a(): return 1"),
            mk(2, 5, "def quarantine_check(): return quarantine_zone"),
            mk(3, 5, "def helper_c(): return 3"),
            mk(4, 5, "def helper_d(): return 4"),
            mk(5, 5, "def helper_e(): return 5"),
        ])
        pf = core_mod._prefilter_plan_chunks(plan5, "How does quarantine exclusion work?", "answer")
        self.assertEqual(pf, "1/5")
        self.assertEqual(len(plan5.chunks), 1)
        self.assertEqual((plan5.chunks[0].chunk_index, plan5.chunks[0].total_chunks), (1, 1))

        # CLI flag intent boosts add_argument/argparse in multi-chunk scripts
        plan4 = mk_plan([
            mk(1, 4, "def render_box(): pass"),
            mk(2, 4, "def render_arrow(): pass"),
            mk(3, 4, "def render_grid(): pass"),
            mk(4, 4, "parser = argparse.ArgumentParser(); parser.add_argument('--strict'); sys.exit(0)"),
        ])
        self.assertEqual(core_mod._prefilter_plan_chunks(plan4, "Extract CLI flags and exit codes", "map"), "1/4")
        self.assertIn("add_argument", plan4.chunks[0].text)

        # Even spread across all chunks -> fail-safe no-op (returns None, preserves all chunks)
        plan_even = mk_plan([mk(i, 3, "quarantine rule") for i in (1, 2, 3)])
        self.assertIsNone(core_mod._prefilter_plan_chunks(plan_even, "quarantine rule", "map"))
        self.assertEqual(len(plan_even.chunks), 3)

        # OFF-02: fast_vram scales answer/map budgets without altering Tier-S/slow defaults, and _extract_multi_snippets deduplicates overlaps
        self.assertEqual(core_mod._adaptive_read_budget(30000, "answer", False, 2048, fast_vram=False), (2, 768))
        self.assertEqual(core_mod._adaptive_read_budget(30000, "answer", False, 2048, fast_vram=True), (4, 1280))
        self.assertEqual(core_mod._adaptive_read_budget(10000, "map", False, 2048, fast_vram=True), (6, 1408))
        self.assertEqual(core_mod._adaptive_read_budget(40000, "map", False, 2048, total_chunks=2, fast_vram=True), (7, 2048))

        sample = self.repo / "multi_snip.py"
        sample.write_text("\n".join(f"LINE_{i} = {i}" for i in range(1, 121)) + "\n", encoding="utf-8")
        v_items = [
            {"file": "multi_snip.py", "start_line": 10, "end_line": 12, "verified": True},
            {"file": "multi_snip.py", "start_line": 11, "end_line": 13, "verified": True},  # overlaps #1 -> deduped
            {"file": "multi_snip.py", "start_line": 50, "end_line": 52, "verified": True},
            {"file": "multi_snip.py", "start_line": 95, "end_line": 97, "verified": True},
            {"file": "multi_snip.py", "start_line": 115, "end_line": 117, "verified": True},  # 4th capped by max_hunks=3
        ]
        snips = core_mod._extract_multi_snippets(v_items, [(sample, None)], self.repo)
        self.assertEqual(len(snips), 3)
        self.assertIn("LINE_10 = 10", snips[0]["text"])
        self.assertIn("LINE_50 = 50", snips[1]["text"])
        self.assertIn("LINE_95 = 95", snips[2]["text"])

        # OFF-03: DRAFT_SYSTEM_PROMPT instructs APPRENTICE_REPO_ROOT resolution
        self.assertIn("APPRENTICE_REPO_ROOT", core_mod.DRAFT_SYSTEM_PROMPT)

        # OFF-04 + RC-10 (Information-Locality Law): file-grounded tools/templates trigger draft routing; cloud-synthesized reports/ & /memory/ stay native
        code_70 = "x = 1\n" * 70
        self.assertTrue(_is_substantial_draft("tools/cli_inventory.py", {"Content": code_70}))
        self.assertTrue(_is_substantial_draft("templates/checklist.md", {"Content": "# line\n" * 70}))
        self.assertFalse(_is_substantial_draft("reports/v040_audit.md", {"Content": "# line\n" * 70}))
        self.assertFalse(_is_substantial_draft("/repo/memory/Projects/Apprentice/reports/note.md", {"Content": "# line\n" * 70}))

    def test_day_sim_rca_foundational_repairs_down_to_4kb(self) -> None:
        """Verify RC-1..RC-8 foundational repairs preserving >=4KB floor without raising caps."""
        from unittest import mock
        import apprentice.core as core_mod
        import apprentice.mcp_stdio as mcp_stdio
        from apprentice.backends import ModelProfile
        from apprentice.grounding import extract_fenced_code, validate_staged_file
        from apprentice.hook import _build_routing_hint
        from apprentice.planner import build_code_outline, sieve_log_text

        # RC-1a: 0-GPU JSON structural schema outline
        man = self.repo / "manifest.json"
        man.write_text(json.dumps({"version": "1.0", "scripts": {"a.py": {"rel_path": "scripts/a.py", "tests": ["t.py"]}, "b.py": {"rel_path": "scripts/b.py", "tests": []}}, "entries": ["x", "y"]}, indent=2), encoding="utf-8")
        ol_j = build_code_outline(man, repo_root=self.repo)
        self.assertTrue(any('"scripts": object(2 keys' in it and "rel_path" in it for it in ol_j["items"]), ol_j["items"])

        # RC-1b: 0-GPU high-recall log sieve catches FAIL, AssertionError, Traceback context, and [STEP]
        ci_log = self.repo / "ci.log"
        ci_log.write_text(
            "[STEP 01] Suite a PASSED\n" + "ok line\n" * 30 +
            "2026-11-23T01:00:00Z ValueError: invalid port\n" + "ok line\n" * 5 +
            "[STEP 10] Running tests\n  FAIL [10.03] test_cleanroom\n        AssertionError: 'FAIL' != 'PASS'\n"
            "        Traceback (most recent call last):\n          File 't.py', line 86, in test_x\n            assert False\n"
            "        Diagnostic: skipped nested dir\nCI FINAL STATUS: FAILED\n",
            encoding="utf-8",
        )
        sv = sieve_log_text(ci_log, repo_root=self.repo)
        flagged_only = "\n".join(it for it in sv["items"] if not it.startswith("[x"))
        self.assertIn("ValueError: invalid port", flagged_only)
        self.assertIn("FAIL [10.03]", flagged_only)
        self.assertIn("AssertionError", flagged_only)
        self.assertIn("Diagnostic: skipped nested dir", flagged_only)
        self.assertIn("[STEP 01]", flagged_only)

        # RC-1c: Multi-file & exhaustive budgets scale without changing 1-file defaults; round-robin + wide-span snippets; 0-GPU markers
        self.assertGreaterEqual(core_mod._adaptive_read_budget(24000, "answer", False, 2048, fast_vram=True, file_count=4)[0], 12)
        self.assertGreaterEqual(core_mod._adaptive_read_budget(12000, "answer", False, 2048, fast_vram=True, file_count=1, exhaustive=True)[0], 6)
        f1, f2 = self.repo / "bom.md", self.repo / "guide.md"
        f1.write_text("\n".join(f"bom line {i} [TBD: screw_{i}]" if i in (5, 12) else f"bom line {i}" for i in range(1, 50)) + "\n", encoding="utf-8")
        f2.write_text("\n".join(f"guide line {i}" for i in range(1, 90)) + "\n", encoding="utf-8")
        v_multi = [
            {"file": "bom.md", "start_line": 5, "end_line": 6, "verified": True},
            {"file": "bom.md", "start_line": 12, "end_line": 13, "verified": True},
            {"file": "guide.md", "start_line": 20, "end_line": 70, "verified": True},  # wide span >18L -> clamped, not dropped!
        ]
        snips = core_mod._extract_multi_snippets(v_multi, [(f1, None), (f2, None)], self.repo)
        self.assertEqual({s["file"] for s in snips}, {"bom.md", "guide.md"})
        markers = core_mod._scan_query_markers("Extract all [TBD] markers", [(f1, None), (f2, None)], self.repo)
        self.assertEqual(len(markers), 2)
        self.assertIn("bom.md#L5:", markers[0])

        # RC-2: extract_fenced_code preserves nested ``` blocks in Markdown; validate_staged_file flags unclosed MD fence; draft ok has promote hint
        nested_md = "```markdown\n# Report\n\n```text\nRan 7 tests\nOK\n```\n\n## End\nAll clear.\n```"
        extracted = extract_fenced_code(nested_md)
        self.assertIn("Ran 7 tests", extracted)
        self.assertIn("## End", extracted)
        nested_4 = "````markdown\n# Report\n```python\nx = 1\n```\nDone\n````"
        self.assertIn("Done", extract_fenced_code(nested_4))
        bad_md = self.repo / "trunc.md"
        bad_md.write_text("# Report\n```text\nunclosed\n", encoding="utf-8")
        self.assertFalse(validate_staged_file(bad_md)["syntax_ok"])
        dr = run_draft(target_file="reports/out.md", prompt="Write a short report", repo=str(self.repo), async_job=False, api_url=self.mock.api_url)
        if dr.get("status") == "ok":
            self.assertIn("cp '", dr.get("promote", ""))

        # RC-3 & RC-5: MCP wire compaction trims alias keys, attaches inline ledger, review defaults sync, repo="." infers abs file root
        rev_schema = [t for t in mcp_stdio.TOOL_DEFINITIONS if t["name"] == "apprentice_review"][0]
        self.assertFalse(rev_schema["inputSchema"]["properties"]["async_job"]["default"])
        wire_out = mcp_stdio.dispatch_tool_call("apprentice_read", {"task": "Outline manifest schema", "files": ["manifest.json"], "repo": str(self.repo), "mode": "outline"})
        self.assertIn("ledger", wire_out)
        self.assertIn("Conv:", wire_out["ledger"])
        self.assertNotIn("cloud_baseline_tokens_est", wire_out.get("metrics") or {})
        self.assertEqual(core_mod._resolve_repo(".", [str(man)]), self.repo.resolve())

        # RC-4: Fast-VRAM hook hint promotes sync when blocked; slow MoE retains async_job=True guidance
        p_fast = ModelProfile("lmstudio", "http://127.0.0.1:1234/v1", "ONLINE_READY", "gemma-4-26b-a4b-it", 49152, "M", True, 3500.0, 75.0, 2, True, effective_slots=2)
        p_slow = ModelProfile("lmstudio", "http://127.0.0.1:1234/v1", "ONLINE_READY", "qwen3.6-35b-a3b", 49152, "M", True, 180.0, 14.0, 2, True, effective_slots=2)
        self.assertIn("prefer sync (async_job=False)", _build_routing_hint(p_fast))
        self.assertNotIn("prefer sync (async_job=False)", _build_routing_hint(p_slow))

        # RC-2b: apply_on_ok=True writes brand-new target inside repo, NEVER overwrites existing file, and blocks path escape
        w_new, skip_new = core_mod._try_promote_new_target(self.repo, "reports/brand_new.md", "# Hello\n")
        self.assertTrue(w_new and Path(w_new).read_text(encoding="utf-8") == "# Hello\n" and skip_new is None)
        w_dup, skip_dup = core_mod._try_promote_new_target(self.repo, "reports/brand_new.md", "# Overwrite!\n")
        self.assertIsNone(w_dup)
        self.assertEqual(skip_dup, "target_exists")
        self.assertEqual(Path(w_new).read_text(encoding="utf-8"), "# Hello\n")
        w_esc, skip_esc = core_mod._try_promote_new_target(self.repo, "../escape.py", "x = 1\n")
        self.assertIsNone(w_esc)
        self.assertEqual(skip_esc, "unsafe_target_path")

        # RC-5b: >8.5KB multi-task wire payload drops secondary snippets while keeping snippet[0] & items
        big_multi = {"results": [{"items": ["a"], "snippet": {"text": "keep"}, "snippets": [{"text": "X" * 5000}]}, {"items": ["b"], "snippet": {"text": "keep2"}, "snippets": [{"text": "Y" * 5000}]}]}
        slimmed = mcp_stdio._slim_wire_dict(big_multi)
        self.assertNotIn("snippets", slimmed["results"][0])
        self.assertEqual(slimmed["results"][0]["snippet"]["text"], "keep")

        # RC-6: Duplicate findings deduped & [TBD: None] stripped
        dup_json = json.dumps({
            "summary": "Check.",
            "items": [
                {"file": "app.py", "start_line": 1, "end_line": 1, "quote": "NAME = 'demo'", "finding": "Same issue", "severity": "warn"},
                {"file": "app.py", "start_line": 1, "end_line": 1, "quote": "NAME = 'demo'", "finding": "Same issue", "severity": "warn"},
            ],
            "open_questions": ["[TBD: None]", "None"],
        })
        with mock.patch.object(core_mod, "chat_completion", return_value={"content": dup_json, "finish_reason": "stop", "prompt_tokens": 200, "completion_tokens": 80, "elapsed_s": 0.1, "saw_thinking": False}):
            rv_dup = run_review(repo=str(self.repo), files=["app.py"], include_git_diff=False, async_job=False, api_url=self.mock.api_url)
        self.assertEqual(len(rv_dup["findings"]), 1)
        self.assertEqual(rv_dup["open_questions"], [])

        # RC-9a: Staged smoke mirror places drafted tools/ and tests/ at real repo depth so Path(__file__).resolve().parent.parent works without APPRENTICE_REPO_ROOT
        (self.repo / "scripts").mkdir(exist_ok=True)
        (self.repo / "scripts" / "data.json").write_text('{"ok": true}\n', encoding="utf-8")
        stg_dir = Path(self._tmp.name) / "stage_rc9"
        stg_dir.mkdir(exist_ok=True)
        stg_tool = stg_dir / "inv_tool.py"
        stg_tool.write_text(
            "import json\nfrom pathlib import Path\n"
            "REPO = Path(__file__).resolve().parent.parent\n"
            "d = json.loads((REPO / 'scripts' / 'data.json').read_text(encoding='utf-8'))\n"
            "assert d['ok'] is True\n",
            encoding="utf-8",
        )
        v_tool = validate_staged_file(stg_tool, smoke_cmd=["tools/inv_tool.py"], repo_root=self.repo, target_rel="tools/inv_tool.py")
        self.assertTrue(v_tool["syntax_ok"] and v_tool["smoke"]["ok"], v_tool)
        # Promote tool, then smoke a staged unittest in tests/ that imports and executes REPO/tools/inv_tool.py via parent.parent
        (self.repo / "tools").mkdir(exist_ok=True)
        (self.repo / "tools" / "inv_tool.py").write_text(stg_tool.read_text(encoding="utf-8"), encoding="utf-8")
        stg_test = stg_dir / "test_inv_tool.py"
        stg_test.write_text(
            "import subprocess, sys, unittest\nfrom pathlib import Path\n"
            "REPO = Path(__file__).resolve().parent.parent\n"
            "class T(unittest.TestCase):\n"
            "    def test_run(self):\n"
            "        p = subprocess.run([sys.executable, str(REPO / 'tools' / 'inv_tool.py')], capture_output=True, text=True)\n"
            "        self.assertEqual(p.returncode, 0, p.stderr)\n",
            encoding="utf-8",
        )
        v_test = validate_staged_file(stg_test, smoke_cmd=["-m", "unittest", "tests/test_inv_tool.py"], repo_root=self.repo, target_rel="tests/test_inv_tool.py")
        self.assertTrue(v_test["syntax_ok"] and v_test["smoke"]["ok"], v_test)
        self.assertFalse(any(p.name.startswith(".smoke_") for p in stg_dir.iterdir()))

        # RC-9b: needs_review drafts increment partial_calls (NEVER ok_calls) in summarize_goal_metrics
        from apprentice.sprint import record_telemetry_event
        sid_rc9 = "SES-rc9test1"
        record_telemetry_event({"tool": "draft", "status": "needs_review", "session_id": sid_rc9, "elapsed_s": 1.0, "gpu_elapsed_s": 1.0})
        gm_rc9 = summarize_goal_metrics(session_id=sid_rc9)
        self.assertEqual((gm_rc9["ok_calls"], gm_rc9["partial_calls"]), (0, 1))

    def test_v4_split_read_floor_and_runtime_on_off(self) -> None:
        import apprentice.core as core_mod

        core_mod.clear_read_cache()
        # 1) 6 KB file: 0-GPU outline has no native_cheaper hint, while single-file GPU answer < 10 KB returns native_cheaper
        f_6k = self.repo / "mid_6k.py"
        f_6k.write_text("VAL = 123\n" + "# pad line 1234567890\n" * 280, encoding="utf-8")
        out_cpu = run_read(task="Outline mid_6k.py", mode="auto", files=["mid_6k.py"], repo=str(self.repo), async_job=False, api_url=self.mock.api_url)
        self.assertEqual(out_cpu["mode"], "outline")
        self.assertNotIn("hint", out_cpu)

        rd_6k = run_read(task="What is VAL in mid_6k.py?", mode="answer", files=["mid_6k.py"], repo=str(self.repo), async_job=False, api_url=self.mock.api_url)
        self.assertEqual(rd_6k.get("hint"), "native_cheaper")

        # 2) >= 10 KB single-file GPU read has NO native_cheaper hint
        f_11k = self.repo / "big_11k.py"
        f_11k.write_text("VAL = 123\n" + "# pad line 1234567890\n" * 520, encoding="utf-8")
        rd_11k = run_read(task="What is VAL in big_11k.py?", mode="answer", files=["big_11k.py"], repo=str(self.repo), async_job=False, api_url=self.mock.api_url)
        self.assertNotIn("hint", rd_11k)

        # 3) run_runtime(action="on"|"off") persists per-session control state and returns routing on enable
        on_res = run_runtime(action="on", session_id="SES-v4core01", api_url=self.mock.api_url)
        self.assertTrue(on_res["enabled"])
        self.assertFalse(on_res["forced"])
        self.assertIn("routing", on_res)
        st_res = run_runtime(action="status", session_id="SES-v4core01", api_url=self.mock.api_url)
        self.assertTrue(st_res["control"]["enabled"])
        off_res = run_runtime(action="off", session_id="SES-v4core01")
        self.assertFalse(off_res["enabled"])
        st_after = run_runtime(action="status", session_id="SES-v4core01", api_url=self.mock.api_url)
        self.assertFalse(st_after["control"]["enabled"])


if __name__ == "__main__":
    unittest.main()
