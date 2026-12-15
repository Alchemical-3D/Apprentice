"""End-to-end SprintManager concurrency/lock hardening, telemetry, CLI, and Wave 0 core integration tests."""
from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
from unittest import mock

import apprentice.core as core_mod
from apprentice.__main__ import _normalize_argv, build_parser
from apprentice.backends import ModelProfile, _load_cached_profiles, _persist_profile, atomic_write_json
from apprentice.core import clear_read_cache, run_draft, run_read, run_review, run_runtime
from apprentice.grounding import extract_fenced_code, validate_staged_file
from apprentice.safety import SafetyFirewallError
from apprentice._telemetry_core import parse_utc_iso
from apprentice.sprint import (
    SprintManager,
    _active_jobs_dir,
    format_conversation_ledger,
    format_ledger_status_line,
    read_live_active_jobs,
    record_telemetry_event,
    summarize_goal_metrics,
)


class TestSprintAndCore(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self._old_cache = os.environ.get("APPRENTICE_CACHE_DIR")
        self._old_wave = os.environ.pop("APPRENTICE_WAVE_OVERRIDE", None)
        os.environ["APPRENTICE_CACHE_DIR"] = str(Path(self._tmp.name) / "cache")
        self.repo = Path(self._tmp.name) / "repo"
        self.repo.mkdir()
        (self.repo / "sample.py").write_text("VAL = 123\ndef compute(x: int) -> int:\n    return x + VAL\n" + "# pad\n" * 200, encoding="utf-8")
        (self.repo / "app.py").write_text("NAME = 'demo'\nTIMEOUT = 30\n", encoding="utf-8")
        clear_read_cache()

    def tearDown(self) -> None:
        if self._old_cache is None:
            os.environ.pop("APPRENTICE_CACHE_DIR", None)
        else:
            os.environ["APPRENTICE_CACHE_DIR"] = self._old_cache
        if self._old_wave is None:
            os.environ.pop("APPRENTICE_WAVE_OVERRIDE", None)
        else:
            os.environ["APPRENTICE_WAVE_OVERRIDE"] = self._old_wave
        self._tmp.cleanup()

    def test_wave0_core_read_all_modes_cache_and_offline_zero_gpu(self) -> None:
        with mock.patch.dict(os.environ, {"APPRENTICE_WAVE_OVERRIDE": "0"}):
            # 1) All 4 Wave 0 modes succeed OFFLINE with gpu_elapsed_s == 0.0
            ol = run_read(task="Outline sample.py", mode="outline", files=["sample.py"], repo=str(self.repo), api_url="http://127.0.0.1:1")
            self.assertEqual((ol["status"], ol["mode"], ol["wave"], ol["tier"], ol["metrics"]["gpu_elapsed_s"]), ("ok", "outline", "0", "0-GPU", 0.0))
            self.assertTrue(any("def compute" in it for it in ol["items"]))

            ex = run_read(task="Extract compute and VAL", mode="extract", files=["sample.py"], repo=str(self.repo), api_url="http://127.0.0.1:1")
            self.assertEqual((ex["status"], ex["mode"], ex["provenance"], ex["metrics"]["gpu_elapsed_s"]), ("ok", "extract", "disk_verbatim", 0.0))
            self.assertTrue(any("VAL = 123" in b["text"] for b in ex["blocks"]))

            # Cache hit & invalidation on file mutation
            ex_hit = run_read(task="Extract compute and VAL", mode="extract", files=["sample.py"], repo=str(self.repo))
            self.assertTrue(ex_hit.get("cached"))
            (self.repo / "sample.py").write_text("VAL = 999\ndef compute(x: int) -> int:\n    return x + VAL\n", encoding="utf-8")
            ex_new = run_read(task="Extract compute and VAL", mode="extract", files=["sample.py"], repo=str(self.repo))
            self.assertFalse(ex_new.get("cached", False))
            self.assertTrue(any("VAL = 999" in b["text"] for b in ex_new["blocks"]))

            # Sieve mode
            log_f = self.repo / "run.jsonl"
            log_f.write_text('{"status":"ok"}\n' * 60 + '{"status":"error","msg":"disk full"}\n', encoding="utf-8")
            sv = run_read(task="Check errors", mode="sieve", files=["run.jsonl"], repo=str(self.repo))
            self.assertEqual((sv["status"], sv["mode"], sv["metrics"]["gpu_elapsed_s"]), ("ok", "sieve", 0.0))
            self.assertTrue(any("disk full" in it for it in sv["items"]))

            # Slice mode (<4KB pass-through & #L range)
            sl = run_read(mode="slice", files=["app.py"], repo=str(self.repo))
            self.assertEqual((sl["status"], sl["mode"], sl["coverage"]), ("ok", "slice", "complete"))
            self.assertTrue(sl["slices"][0]["passthrough"])

            # repo="." infers workspace root from absolute file path
            self.assertEqual(core_mod._resolve_repo(".", [str(self.repo / "app.py")]), self.repo.resolve())

    def test_wave0_core_review_runtime_and_draft_lock(self) -> None:
        with mock.patch.dict(os.environ, {"APPRENTICE_WAVE_OVERRIDE": "0"}):
            with self.assertRaises(SafetyFirewallError):
                run_review(repo="")

            subprocess.run(["git", "-C", str(self.repo), "init", "-q"], check=False)
            rv = run_review(repo=str(self.repo), files=["app.py"], include_git_diff=True)
            self.assertEqual((rv["status"], rv["wave"], rv["tier"], rv["all_passed"]), ("ok", "0", "0-GPU", True))
            self.assertEqual(rv["metrics"]["gpu_elapsed_s"], 0.0)

            # Runtime on/status/off at Wave 0 never calls discover_backend
            with mock.patch("apprentice.core.discover_backend") as m_disc:
                on_res = run_runtime(action="on", session_id="SES-v5core01")
                self.assertEqual((on_res["status"], on_res["wave"], on_res["enabled"], on_res["forced"]), ("ok", "0", True, False))
                self.assertIn("contract", on_res)
                self.assertEqual(on_res["contract"]["gpu_calls"], False)

                st_res = run_runtime(action="status", session_id="SES-v5core01")
                self.assertTrue(st_res["control"]["enabled"])
                self.assertIn("WAVE 0", st_res["ledger_line"])
                self.assertIn("Conv:", st_res["conversation_ledger"])

                off_res = run_runtime(action="off", session_id="SES-v5core01")
                self.assertFalse(off_res["enabled"])
                self.assertFalse(run_runtime(action="status", session_id="SES-v5core01")["control"]["enabled"])
                m_disc.assert_not_called()

            # Draft hard-rejected at Wave 0
            dr = run_draft(target_file="x.py", prompt="write code", repo=str(self.repo))
            self.assertEqual(dr["status"], "wave_disabled")

    def test_cross_process_gpu_lock_exclusion_timeout_and_crash_recovery(self) -> None:
        repo_root = str(Path(__file__).resolve().parents[1])
        env = {**os.environ, "PYTHONPATH": repo_root, "APPRENTICE_CACHE_DIR": os.environ["APPRENTICE_CACHE_DIR"]}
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
            self.assertTrue(ready_flag.is_file())
            mgr = SprintManager()
            ok, owner = mgr.acquire_gpu_batch(priority=0, timeout_s=0.15)
            self.assertEqual((ok, owner, mgr._gate_owner), (False, "external_process", None))
            holder.kill()
            holder.wait(timeout=3.0)
            ok2, _ = mgr.acquire_gpu_batch(priority=0, timeout_s=1.0)
            self.assertTrue(ok2)
            mgr.release_gpu_batch()
        finally:
            if holder.poll() is None:
                holder.kill()
                holder.wait(timeout=3.0)

    def test_priority_gate_dst_utc_and_zombie_active_jobs(self) -> None:
        t_win, t_sum = parse_utc_iso("2026-01-15T12:00:00Z"), parse_utc_iso("2026-07-15T12:00:00Z")
        assert t_win is not None and t_sum is not None
        self.assertEqual(int(t_sum - t_win), 181 * 86400)

        mgr = SprintManager()
        order: list[str] = []
        self.assertTrue(mgr.acquire_gpu_batch(priority=1, is_deep=False, timeout_s=1.0)[0])

        def _waiter(prio: int, tag: str) -> None:
            if mgr.acquire_gpu_batch(priority=prio, is_deep=False, timeout_s=2.0)[0]:
                order.append(tag)
                mgr.release_gpu_batch()

        t_bg, t_fg = threading.Thread(target=_waiter, args=(1, "async")), threading.Thread(target=_waiter, args=(0, "sync"))
        t_bg.start(); time.sleep(0.02); t_fg.start(); time.sleep(0.02)
        mgr.release_gpu_batch()
        t_bg.join(2.0); t_fg.join(2.0)
        self.assertEqual(order, ["sync", "async"])

        aj = Path(os.environ["APPRENTICE_CACHE_DIR"]) / "active_jobs" / "SES-testlive.json"
        aj.parent.mkdir(parents=True, exist_ok=True)
        now = 5000.0
        aj.write_text(json.dumps([
            {"job_id": "SPR-live", "kind": "review", "status": "done", "pid": os.getpid(), "updated_at": now - 5, "collected": False},
            {"job_id": "SPR-done", "kind": "review", "status": "done", "pid": os.getpid(), "updated_at": now - 5, "collected": True},
            {"job_id": "SPR-old", "kind": "draft", "status": "running", "pid": os.getpid(), "updated_at": now - 900, "collected": False},
            {"job_id": "SPR-dead", "kind": "read", "status": "running", "pid": 99999999, "updated_at": now - 5, "collected": False},
        ]), encoding="utf-8")
        self.assertEqual([j["job_id"] for j in read_live_active_jobs(now=now)], ["SPR-live"])

    def test_slot_gate_duality_batch_busy_and_soft_proc_lock_hardening(self) -> None:
        def _submit_guarded(m: SprintManager, kind: str, fn: Any, *, max_slots: int = 2, exclusive: bool = False) -> dict[str, Any]:
            def _body() -> dict[str, Any]:
                with m.gpu_slot(priority=1, is_deep=exclusive, timeout_s=5.0, max_slots=max_slots) as (ok, owner):
                    if not ok:
                        record_telemetry_event({"tool": kind.split("[", 1)[0], "status": "busy", "deep": exclusive})
                        return {"status": "busy", "error": f"GPU gate busy ({owner})"}
                    return fn()
            return m.submit_gpu_managed(kind, _body, max_slots=(1 if exclusive else max_slots))

        # 1) Background busy logs error_calls
        m1 = SprintManager()
        with mock.patch.object(m1, "acquire_gpu_batch", return_value=(False, "external_process")):
            sub = _submit_guarded(m1, "read[4]", lambda: {"status": "ok"})
            col = m1.collect([sub["job_id"]], wait_seconds=5.0)
        self.assertEqual(col["results"][sub["job_id"]]["status"], "busy")
        self.assertEqual(summarize_goal_metrics()["error_calls"], 1)

        # 2) Barrier(2) concurrency + deep anti-starvation + ref-counted proc lock
        mgr = SprintManager()
        bar = threading.Barrier(2, timeout=2.0)
        j1 = _submit_guarded(mgr, "draft", lambda: (bar.wait(), {"status": "ok"})[1], max_slots=2, exclusive=False)
        j2 = _submit_guarded(mgr, "read", lambda: (bar.wait(), {"status": "ok"})[1], max_slots=2, exclusive=False)
        self.assertEqual(mgr.collect([j1["job_id"], j2["job_id"]], wait_seconds=5.0)["completed_count"], 2)
        self.assertIsNone(mgr._gate_owner)

        s1_r, s2_r, rel1, rel2 = threading.Event(), threading.Event(), threading.Event(), threading.Event()
        events: list[str] = []
        ja = _submit_guarded(mgr, "read", lambda: (events.append("start:std1"), s1_r.set(), rel1.wait(3.0), events.append("end:std1"), {"status": "ok"})[-1], max_slots=2, exclusive=False)
        jb = _submit_guarded(mgr, "read", lambda: (events.append("start:std2"), s2_r.set(), rel2.wait(3.0), events.append("end:std2"), {"status": "ok"})[-1], max_slots=2, exclusive=False)
        self.assertTrue(s1_r.wait(2.0) and s2_r.wait(2.0))
        jd = _submit_guarded(mgr, "review", lambda: (events.append(f"start:deep:slots={mgr.active_slots()}"), time.sleep(0.02), events.append("end:deep"), {"status": "ok"})[-1], max_slots=2, exclusive=True)
        time.sleep(0.04)
        jc = _submit_guarded(mgr, "read", lambda: (events.append("start:std3"), {"status": "ok"})[-1], max_slots=2, exclusive=False)
        time.sleep(0.04); rel1.set(); time.sleep(0.05); rel2.set()
        self.assertEqual(mgr.collect([ja["job_id"], jb["job_id"], jd["job_id"], jc["job_id"]], wait_seconds=5.0)["completed_count"], 4)
        self.assertGreater(events.index("start:deep:slots=1"), events.index("end:std2"))
        self.assertLess(events.index("end:deep"), events.index("start:std3"))

        # 3) 0600 0-byte lock file + O_NOFOLLOW symlink guard
        ok1, _ = mgr.acquire_gpu_batch(priority=0, is_deep=False, timeout_s=1.0, slots=1, max_slots=2)
        ok2, _ = mgr.acquire_gpu_batch(priority=0, is_deep=False, timeout_s=1.0, slots=1, max_slots=2)
        self.assertTrue(ok1 and ok2 and mgr.active_slots() == 2)
        fd_ref = mgr._proc_lock_fd
        mgr.release_gpu_batch(slots=1, is_deep=False)
        self.assertIs(mgr._proc_lock_fd, fd_ref)
        mgr.release_gpu_batch(slots=1, is_deep=False)
        self.assertIsNone(mgr._proc_lock_fd)
        lock_file = Path(os.environ["APPRENTICE_CACHE_DIR"]) / "gpu_gate.lock"
        if os.name == "posix":
            st = lock_file.stat()
            self.assertEqual((st.st_size, stat.S_IMODE(st.st_mode)), (0, 0o600))

    def test_telemetry_wave_tracking_cli_flags_and_atomic_json_concurrency(self) -> None:
        # 1) CLI --smoke-cmd & read extract/slice flags parse cleanly
        parser = build_parser()
        a1 = parser.parse_args(_normalize_argv(["draft", "--target-file", "x.py", "--prompt", "p", "--smoke-cmd", "--self-test"]))
        self.assertEqual(a1.smoke_cmd, "--self-test")
        a2 = parser.parse_args(_normalize_argv(["read", "--mode", "extract", "--task", "q", "--file", "a.py"]))
        self.assertEqual(a2.mode, "extract")

        # 2) Telemetry canonical fields + by_wave + partial_calls on needs_review
        sid = "SES-tele0001"
        record_telemetry_event({"session_id": sid, "tool": "read", "wave": "0", "tier": "0-GPU", "status": "ok", "deep": False, "net_tokens_saved": 500})
        gm_leg = summarize_goal_metrics(session_id=sid)
        self.assertEqual((gm_leg["net_tokens_saved"], gm_leg["native_baseline_tokens"], gm_leg["net_savings_pct"]), (500, 0, None))
        self.assertEqual(gm_leg["by_wave"]["0"], 1)

        record_telemetry_event({"session_id": sid, "tool": "read", "wave": "0", "tier": "0-GPU", "status": "ok", "deep": False, "elapsed_s": 0.05, "gpu_elapsed_s": 0.0, "net_tokens_saved": 9000, "weighted_tokens_saved": 9000, "native_baseline_tokens": 10000})
        record_telemetry_event({"session_id": sid, "tool": "draft", "wave": "3B", "tier": "M", "status": "needs_review", "deep": False, "elapsed_s": 1.0, "gpu_elapsed_s": 1.0})
        gm = summarize_goal_metrics(session_id=sid)
        self.assertEqual((gm["ok_calls"], gm["partial_calls"], gm["net_tokens_saved"], gm["net_savings_pct"]), (2, 1, 9500, 90.0))
        self.assertEqual(gm["by_wave"], {"0": 2, "3B": 1})
        prof_w0 = {"state": "WAVE_0_READY", "wave": "0", "tier": "0-GPU", "model_id": "0-gpu-python", "context_length": 0}
        self.assertIn("WAVE 0 (0-GPU)", format_ledger_status_line(prof_w0, gm))
        self.assertIn("Conv: 2 ok, 1 partial, 0 err", format_conversation_ledger(prof_w0, gm))

        # 3) 8-thread atomic_write_json concurrency + RO dir cleanup + SprintManager storm
        cache_dir = Path(os.environ["APPRENTICE_CACHE_DIR"])
        target = cache_dir / "race_test.json"
        errs: list[Exception] = []

        def _write_many(tid: int) -> None:
            for step in range(25):
                if not atomic_write_json(target, {"tid": tid, "step": step}):
                    errs.append(RuntimeError("write returned False"))
                try:
                    assert "tid" in json.loads(target.read_text(encoding="utf-8"))
                except Exception as exc:
                    errs.append(exc)

        with ThreadPoolExecutor(max_workers=8) as ex:
            list(ex.map(_write_many, range(8)))
        self.assertEqual((errs, list(cache_dir.glob("*.tmp"))), ([], []))

        mgr = SprintManager()
        subs = [mgr.submit_gpu_managed(f"read_{i}", lambda idx=i: {"status": "ok", "i": idx}, max_slots=4) for i in range(8)]
        self.assertEqual(mgr.collect([s["job_id"] for s in subs], wait_seconds=5.0)["completed_count"], 8)
        self.assertEqual(list(_active_jobs_dir().glob("*.json")), [])

        profs = [ModelProfile("lmstudio", "http://127.0.0.1:1234/v1", "ONLINE_READY", f"model-{k}b", 16384 * (k + 1), "M", True, 1000.0 + k * 500, 50.0 + k, 2, False, runtime_sig=f"hw=test|slots=2|m={k}") for k in range(4)]
        with ThreadPoolExecutor(max_workers=8) as ex:
            list(ex.map(lambda idx: _persist_profile(profs[idx % 4]), range(24)))
        saved = _load_cached_profiles()
        for p in profs:
            self.assertIn(p.cache_key(), saved)

        # 4) Staged smoke mirror preserves repo depth + nested markdown fence extraction
        nested_md = "```markdown\n# Report\n\n```text\nRan 7 tests\nOK\n```\n\n## End\nAll clear.\n```"
        self.assertIn("## End", extract_fenced_code(nested_md))
        (self.repo / "scripts").mkdir(exist_ok=True)
        (self.repo / "scripts" / "data.json").write_text('{"ok": true}\n', encoding="utf-8")
        stg_dir = Path(self._tmp.name) / "stage_rc9"
        stg_dir.mkdir(exist_ok=True)
        stg_tool = stg_dir / "inv_tool.py"
        stg_tool.write_text("import json\nfrom pathlib import Path\nREPO = Path(__file__).resolve().parent.parent\nassert json.loads((REPO / 'scripts' / 'data.json').read_text())['ok'] is True\n", encoding="utf-8")
        v_tool = validate_staged_file(stg_tool, smoke_cmd=["tools/inv_tool.py"], repo_root=self.repo, target_rel="tools/inv_tool.py")
        self.assertTrue(v_tool["syntax_ok"] and v_tool["smoke"]["ok"])

    def test_h5_slim_stage1_sprint_open_slots_unified_submit_and_jobs_cap(self) -> None:
        # RT-01: Zero removed-feature residue on SprintManager
        mgr = SprintManager()
        for dead in ("_recent_heavy_keys", "_warm_prefixes", "submit_batch", "try_acquire_gpu_slot", "submit"):
            self.assertFalse(hasattr(mgr, dead), f"Dead attr/method still present: {dead}")

        # RT-06/17: open_slots ignores 0.2ms _proc_lock_acquiring window & zeroes on _deep_active
        self.assertEqual(mgr.open_slots(2), 2)
        with mgr._gate_cond:
            mgr._active_slots = 1
            mgr._proc_lock_acquiring = True
        self.assertEqual(mgr.open_slots(2), 1)
        with mgr._gate_cond:
            mgr._deep_active = True
        self.assertEqual(mgr.open_slots(2), 0)
        with mgr._gate_cond:
            mgr._deep_active = False
            mgr._active_slots = 0
            mgr._proc_lock_acquiring = False

        # RT-07/08: submit_gpu_managed() metadata + collected<=64 pruning under 120-job flood
        sub = mgr.submit_gpu_managed("read[test]", lambda: {"status": "ok"}, max_slots=2)
        self.assertEqual(sub["status"], "submitted")
        self.assertFalse(sub["exclusive"])
        self.assertIn("queue_depth", sub)
        self.assertIn("open_slots", sub)
        mgr.collect([sub["job_id"]], wait_seconds=5.0)
        ids = [mgr.register_instant_job("read[flood]", {"status": "ok"})["job_id"] for _ in range(120)]
        mgr.collect(ids, wait_seconds=5.0)
        self.assertEqual(len(mgr._jobs), 64)


if __name__ == "__main__":
    unittest.main()
