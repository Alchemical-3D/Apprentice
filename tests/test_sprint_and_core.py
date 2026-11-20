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
                                    "finding": "Timeout constant confirmed at 30s.",
                                    "severity": "info",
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
                        "usage": {"prompt_tokens": 350, "completion_tokens": 90},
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
        res = run_draft(
            target_file="calc.py",
            prompt="Write add(a, b) with __main__ self-check",
            repo=str(self.repo),
            staging_dir=str(stage_dir),
            smoke_cmd=[],
            api_url=self.mock.api_url,
        )
        self.assertEqual(res["status"], "ok")
        self.assertTrue(res["healed"])
        self.assertTrue(res["validation"]["syntax_ok"])
        self.assertTrue(Path(res["staged_path"]).is_file())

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


if __name__ == "__main__":
    unittest.main()
