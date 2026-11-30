"""Wave 2 Brick 2A tests: read.async, runtime.async_pool, 1-slot FIFO non-deadlock GPU gate,
0-GPU/offline/cache instant jobs, cross-session wakeup, and strict Wave 3A..4 aperture locks."""
from __future__ import annotations

import json
import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import apprentice.capabilities as capabilities
import apprentice.hook as hook
import apprentice.mcp_stdio as mcp_stdio
from apprentice.backends import ModelProfile
from apprentice.core import clear_read_cache, run_draft, run_read, run_runtime
from apprentice.sprint import SprintManager, get_sprint_manager, read_live_active_jobs, set_session_control


def _prof(
    *, tier: str = "M", state: str = "ONLINE_READY", ctx: int = 49152,
    vram_regime: str = "full_vram", max_slots: int = 2,
) -> ModelProfile:
    return ModelProfile(
        backend="lmstudio", api_url="http://127.0.0.1:1234/v1", state=state,
        model_id="qwen3-4b" if tier == "S" else "gemma-4-26b-a4b-it",
        context_length=ctx, tier=tier, is_thinking_model=False,
        pp_tok_s=1000.0 if tier == "S" else 3500.0, tg_tok_s=55.0 if tier == "S" else 75.0,
        max_slots=max_slots, allow_deep=(tier == "L"),
        effective_slots=1 if vram_regime == "degraded_offload" else max_slots,
        vram_regime=vram_regime,
    )


class TestWave2Brick2AAsync(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self._old_cache = os.environ.get("APPRENTICE_CACHE_DIR")
        self._old_wave = os.environ.pop("APPRENTICE_WAVE_OVERRIDE", None)
        os.environ["APPRENTICE_CACHE_DIR"] = str(Path(self._tmp.name) / "cache")
        clear_read_cache()
        self.repo = Path(self._tmp.name) / "repo"
        self.repo.mkdir()
        self.fa = self.repo / "engine.py"
        self.fa.write_text(
            'LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})\n'
            "def validate_loopback_url(url: str) -> bool:\n"
            "    return any(h in url for h in LOOPBACK_HOSTS)\n\n"
            + "".join(f"def step_{i:03d}(x: int) -> int: return x + {i}\n" for i in range(180)),
            encoding="utf-8",
        )
        self.fb = self.repo / "other.py"
        self.fb.write_text("".join(f"def other_{i:03d}(x: int) -> int: return x + {i}\n" for i in range(180)), encoding="utf-8")
        self.small = self.repo / "tiny.py"
        self.small.write_text("VAL = 42\n", encoding="utf-8")
        self.logf = self.repo / "run.log"
        self.logf.write_text("INFO ok step pipeline line\n" * 250 + "ERROR boom at line 9\n", encoding="utf-8")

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

    def test_wave2_async_gpu_read_no_deadlock_collect_and_mcp_wire_slimming(self) -> None:
        pm = _prof(tier="M")
        started, release = threading.Event(), threading.Event()
        mgr = SprintManager()

        def _fake_chat(_prof, **_kw):
            started.set()
            release.wait(timeout=3.0)
            return {
                "content": json.dumps({
                    "summary": "Found loopback validator.",
                    "items": [{"start_line": 1, "end_line": 3, "quote": "def validate_loopback_url(url: str) -> bool:", "finding": "Loopback validator"}],
                }),
                "finish_reason": "stop", "prompt_tokens": 900, "completion_tokens": 50, "elapsed_s": 0.25,
                "saw_thinking": False, "context_truncated_by_server": False,
            }

        with mock.patch.dict(os.environ, {"APPRENTICE_WAVE_OVERRIDE": "2", "APPRENTICE_GPU_GATE": "ask"}), \
             mock.patch("apprentice.core.get_sprint_manager", return_value=mgr), \
             mock.patch("apprentice.mcp_stdio.get_sprint_manager", return_value=mgr), \
             mock.patch("apprentice.core.discover_backend", return_value=pm), \
             mock.patch("apprentice.core.chat_completion", side_effect=_fake_chat):
            # Mode 2: before action="on", MCP async mode="auto" routes to instant 0-GPU (0 GPU slots)
            pre_sub = mcp_stdio.dispatch_tool_call("apprentice_read", {
                "task": "Find validate_loopback_url", "mode": "auto", "files": ["engine.py"], "repo": str(self.repo), "async_job": True,
            })
            self.assertEqual((pre_sub["status"], pre_sub["cpu_instant"], pre_sub["mode"]), ("submitted", True, "extract"))
            mcp_stdio.dispatch_tool_call("apprentice_runtime", {"action": "collect", "job_ids": [pre_sub["job_id"]]})
            # Engage GPU via action="on" -> MCP async dispatch now runs on local GPU without deadlock!
            mcp_stdio.dispatch_tool_call("apprentice_runtime", {"action": "on"})
            sub = mcp_stdio.dispatch_tool_call("apprentice_read", {
                "task": "Find validate_loopback_url", "mode": "auto", "files": ["engine.py"], "repo": str(self.repo), "async_job": True,
            })
            self.assertEqual((sub["status"], sub["wave"], sub["mode"], sub["max_slots"]), ("submitted", "2", "answer", 1))
            jid = sub["job_id"]
            self.assertTrue(jid.startswith("SPR-"))
            self.assertNotIn("ledger", sub)
            self.assertTrue(started.wait(timeout=2.0), "Background GPU worker did not start")

            # Non-blocking collect(wait_seconds=0) & jobs list observe running job cleanly
            jobs_r = mcp_stdio.dispatch_tool_call("apprentice_runtime", {"action": "jobs"})
            self.assertEqual([j["job_id"] for j in jobs_r["jobs"]], [jid])
            poll0 = mcp_stdio.dispatch_tool_call("apprentice_runtime", {"action": "collect", "job_ids": [jid], "wait_seconds": 0})
            self.assertEqual((poll0["completed_count"], poll0["pending_count"], poll0["pending_job_ids"]), (0, 1, [jid]))

            # Release worker and collect -> verified verbatim blocks, wire-slimmed, inline ledger attached!
            release.set()
            col = mcp_stdio.dispatch_tool_call("apprentice_runtime", {"action": "collect", "job_ids": [jid], "wait_seconds": None})
            self.assertEqual((col["status"], col["completed_count"], col["pending_count"]), ("ok", 1, 0))
            self.assertIn("ledger", col)
            res = col["results"][jid]
            self.assertEqual((res["status"], res["mode"], res["wave"], res["tier"], res["file"]), ("ok", "answer", "2", "M", "engine.py"))
            self.assertEqual(res["grounding"]["verified_count"], 1)
            self.assertEqual(len(res["blocks"]), 1)
            self.assertIn("validate_loopback_url", res["blocks"][0]["text"])
            self.assertEqual(mgr.active_slots(), 0)
            self.assertEqual(mgr.list_jobs(), [])

            # Second identical async call hits read cache -> instant cpu_instant=True job (0 extra GPU calls!)
            sub_hit = run_read(task="Find validate_loopback_url", mode="auto", files=["engine.py"], repo=str(self.repo), async_job=True)
            self.assertTrue(sub_hit["cpu_instant"] and sub_hit["cached"])
            col_hit = run_runtime(action="collect", job_ids=[sub_hit["job_id"]], wait_seconds=2.0)
            self.assertTrue(col_hit["results"][sub_hit["job_id"]]["cached"])

    def test_wave2_async_0gpu_offline_degraded_and_tier_s_preflight_guards(self) -> None:
        mgr = SprintManager()
        with mock.patch.dict(os.environ, {"APPRENTICE_WAVE_OVERRIDE": "2", "APPRENTICE_GPU_GATE": "ask"}), \
             mock.patch("apprentice.core.get_sprint_manager", return_value=mgr):
            # 1) 0-GPU modes (extract, <=4KB auto, .log auto) return instant cpu_instant jobs with 0 backend probes
            with mock.patch("apprentice.core.discover_backend") as m_disc:
                s_ex = run_read(task="validate_loopback_url", mode="extract", files=["engine.py"], repo=str(self.repo), async_job=True)
                s_sm = run_read(task="check VAL", mode="auto", files=["tiny.py"], repo=str(self.repo), async_job=True)
                s_lg = run_read(task="errors", mode="auto", files=["run.log"], repo=str(self.repo), async_job=True)
                m_disc.assert_not_called()
            for s in (s_ex, s_sm, s_lg):
                self.assertEqual((s["status"], s["cpu_instant"], s["max_slots"]), ("submitted", True, 0))
            col = run_runtime(action="collect", job_ids=[s_ex["job_id"], s_sm["job_id"], s_lg["job_id"]], wait_seconds=2.0)
            self.assertEqual(col["completed_count"], 3)
            self.assertEqual(col["results"][s_ex["job_id"]]["mode"], "extract")
            self.assertEqual(col["results"][s_sm["job_id"]]["mode"], "slice")
            self.assertEqual(col["results"][s_lg["job_id"]]["mode"], "sieve")

            # 2) OFFLINE & degraded_offload: auto falls back to instant 0-GPU extract; explicit answer hands off immediately!
            for bad_prof, exp_reason in (
                (_prof(state="OFFLINE", tier="S", max_slots=1), "fallback_backend_offline"),
                (_prof(state="ONLINE_READY", tier="M", vram_regime="degraded_offload"), "fallback_degraded_offload"),
            ):
                clear_read_cache()
                with mock.patch("apprentice.core.discover_backend", return_value=bad_prof):
                    s_auto = run_read(task="validate_loopback_url", mode="auto", files=["engine.py"], repo=str(self.repo), async_job=True)
                    self.assertEqual((s_auto["status"], s_auto["cpu_instant"], s_auto["fallback_from"]), ("submitted", True, "answer"))
                    c_auto = run_runtime(action="collect", job_ids=[s_auto["job_id"]], wait_seconds=2.0)["results"][s_auto["job_id"]]
                    self.assertEqual((c_auto["status"], c_auto["mode"], c_auto["route_reason"]), ("ok", "extract", exp_reason))

                    r_exp = run_read(task="validate_loopback_url", mode="answer", files=["engine.py"], repo=str(self.repo), async_job=True)
                    self.assertEqual(r_exp["status"], "handoff_to_cloud")

            # 3) Tier S >1-chunk async read rejects pre-GPU (never submits a doomed background job!)
            huge = self.repo / "huge_s.py"
            huge.write_text("".join(f"def fn_{i:04d}(x): return x + {i}\n" for i in range(2400)), encoding="utf-8")
            ps = _prof(tier="S", ctx=8192, max_slots=1)
            with mock.patch("apprentice.core.discover_backend", return_value=ps), \
                 mock.patch("apprentice.core.chat_completion") as m_chat:
                r_big = run_read(task="find all", mode="answer", files=["huge_s.py"], repo=str(self.repo), async_job=True)
                self.assertEqual((r_big["status"], r_big["tier"], r_big["max_chunks"]), ("handoff_to_cloud", "S", 1))
                self.assertEqual(mgr.list_jobs(), [])
                m_chat.assert_not_called()

            # 4) Capability matrix blocks read.async & review.gpu_1file on degraded_offload
            for op in ("read.async", "review.gpu_1file"):
                ok, rej = capabilities.check_allowed(op, tier="M", wave="2", vram_regime="degraded_offload")
                self.assertFalse(ok, f"{op} should fail closed on degraded_offload")
                self.assertEqual((rej or {}).get("status"), "handoff_to_cloud")

    def test_wave2_1slot_serialization_sync_preemption_and_hook_ready_wakeup(self) -> None:
        pm = _prof(tier="M", max_slots=2)
        mgr = SprintManager()
        order: list[str] = []
        a1_started, a1_release = threading.Event(), threading.Event()
        concurrent_peak = {"cur": 0, "max": 0}
        c_lock = threading.Lock()

        def _fake_chat(_prof, *, user_prompt, **_kw):
            with c_lock:
                concurrent_peak["cur"] += 1
                concurrent_peak["max"] = max(concurrent_peak["max"], concurrent_peak["cur"])
            try:
                if "JOB_A1" in user_prompt:
                    order.append("A1_start")
                    a1_started.set()
                    a1_release.wait(timeout=3.0)
                    order.append("A1_end")
                elif "JOB_A2" in user_prompt:
                    order.append("A2")
                elif "JOB_SYNC" in user_prompt:
                    order.append("SYNC")
                return {
                    "content": json.dumps({"summary": "ok", "items": [{"start_line": 2, "end_line": 3, "quote": "def validate_loopback_url(url: str) -> bool:", "finding": "v"}]}),
                    "finish_reason": "stop", "prompt_tokens": 600, "completion_tokens": 40, "elapsed_s": 0.1,
                    "saw_thinking": False, "context_truncated_by_server": False,
                }
            finally:
                with c_lock:
                    concurrent_peak["cur"] -= 1

        with mock.patch.dict(os.environ, {"APPRENTICE_WAVE_OVERRIDE": "2", "APPRENTICE_GPU_GATE": "ask"}), \
             mock.patch("apprentice.core.get_sprint_manager", return_value=mgr), \
             mock.patch("apprentice.core.discover_backend", return_value=pm), \
             mock.patch("apprentice.core.chat_completion", side_effect=_fake_chat):
            j1 = run_read(task="JOB_A1 check validate_loopback_url", mode="answer", files=["engine.py"], repo=str(self.repo), async_job=True)
            self.assertTrue(a1_started.wait(timeout=2.0))
            j2 = run_read(task="JOB_A2 check validate_loopback_url", mode="answer", files=["engine.py"], repo=str(self.repo), async_job=True)
            time.sleep(0.05)

            # Foreground sync read queues at priority=0 and preempts waiting async A2 once A1 finishes!
            sync_res: dict[str, object] = {}
            t_sync = threading.Thread(target=lambda: sync_res.update(run_read(task="JOB_SYNC check validate_loopback_url", mode="answer", files=["engine.py"], repo=str(self.repo), async_job=False)))
            t_sync.start()
            time.sleep(0.05)
            a1_release.set()
            t_sync.join(timeout=3.0)
            col = run_runtime(action="collect", job_ids=[j1["job_id"], j2["job_id"]], wait_seconds=3.0)
            self.assertEqual((sync_res.get("status"), col["completed_count"]), ("ok", 2))
            self.assertEqual(concurrent_peak["max"], 1, "Wave 2 MUST stay strictly 1-slot serialized!")
            self.assertEqual(order, ["A1_start", "A1_end", "SYNC", "A2"])

            # Cross-session hook [APPRENTICE READY] one-shot wakeup at Wave 2
            j_done = run_read(task="check VAL", mode="auto", files=["tiny.py"], repo=str(self.repo), async_job=True)
            tr = Path(self._tmp.name) / "tr_w2.jsonl"
            set_session_control(mgr.session_id, enabled=True)
            tr.write_text(
                json.dumps({"step_index": 0, "type": "GENERIC", "content": json.dumps({"session_id": mgr.session_id, "status": "ok", "enabled": True, "wave": "2", "contract": {"gpu_calls": True}})}) + "\n"
                + json.dumps({"step_index": 1, "type": "GENERIC", "content": json.dumps({"session_id": mgr.session_id, **j_done})}) + "\n",
                encoding="utf-8",
            )
            with mock.patch("apprentice.hook.discover_backend", return_value=pm):
                h1 = hook.evaluate_hook_event({"hookEventName": "PreInvocation", "conversationId": "c_w2", "modelName": "gemini-4-neon-high", "initialNumSteps": 2, "transcriptPath": str(tr)}, now_override=time.time() + 1.0)
                msg = h1["injectSteps"][0]["systemMessage"]["systemMessage"]
                self.assertIn(j_done["job_id"], msg)
                # Next turn does not spam [APPRENTICE READY] twice
                h2 = hook.evaluate_hook_event({"hookEventName": "PreInvocation", "conversationId": "c_w2", "modelName": "gemini-4-neon-high", "initialNumSteps": 3, "transcriptPath": str(tr)}, now_override=time.time() + 2.0)
                self.assertEqual(h2, {})
            run_runtime(action="collect", job_ids=[j_done["job_id"]], wait_seconds=1.0)
            self.assertEqual(read_live_active_jobs(session_ids={mgr.session_id}), [])

    def test_wave2_live_cutover_locks_wave3a_to_4(self) -> None:
        self.assertEqual(capabilities.ENABLED_WAVE, "3B")
        with mock.patch.dict(os.environ, {"APPRENTICE_WAVE_OVERRIDE": "2"}), mock.patch("apprentice.core.discover_backend") as m_disc:
            self.assertEqual(capabilities.get_active_wave(), "2")
            locked = [
                run_read(task="cmp", mode="auto", files=["engine.py", "other.py"], repo=str(self.repo), async_job=True),
                run_read(task="cmp", mode="answer", files=["engine.py", "other.py"], repo=str(self.repo), async_job=True),
                run_read(tasks=[{"task": "q", "files": ["engine.py"]}], repo=str(self.repo)),
                run_read(task="diff", mode="auto", files=["engine.py"], repo=str(self.repo), include_git_diff=True),
                run_read(task="deep", mode="answer", files=["engine.py"], repo=str(self.repo), deep=True),
                run_read(task="map", mode="map", files=["engine.py"], repo=str(self.repo)),
                run_draft(target_file="x.py", prompt="write", repo=str(self.repo)),
            ]
            for idx, r in enumerate(locked):
                self.assertEqual(r.get("status"), "wave_disabled", f"Wave 3A..4 case #{idx} escaped Wave 2: {r}")
            m_disc.assert_not_called()

    def test_h5_slim_stage3_rt18_rt19_rt20_inline_ready_jobs_beacons(self) -> None:
        import apprentice.mcp_stdio as mcp_stdio
        from apprentice.sprint import SprintManager, get_sprint_manager

        # RT-19: >4 simultaneously finished jobs page cleanly 4+2=6/6 without dropping #5+
        local_mgr = SprintManager()
        burst_ids = [local_mgr.register_instant_job(f"read[b{i}]", {"status": "ok"})["job_id"] for i in range(6)]
        b1 = local_mgr.pop_ready_notifications()
        b2 = local_mgr.pop_ready_notifications()
        b3 = local_mgr.pop_ready_notifications()
        self.assertEqual((len(b1), len(b2), len(b3)), (4, 2, 0))
        self.assertEqual({x["job_id"] for x in b1 + b2}, set(burst_ids))

        # RT-18: Instant async job never self-notifies; next MCP call gets 1-shot beacon; 3rd call has 0 duplicates
        (self.repo / "tiny_rt18.py").write_text("x = 1\ny = 2\n", encoding="utf-8")
        gmgr = get_sprint_manager()
        while gmgr.pop_ready_notifications():
            pass
        r_sub = mcp_stdio.dispatch_tool_call("apprentice_read", {"repo": str(self.repo), "files": ["tiny_rt18.py"], "mode": "slice", "async_job": True})
        self.assertNotIn("ready_jobs", r_sub)
        jid = r_sub["job_id"]
        r_next = mcp_stdio.dispatch_tool_call("apprentice_read", {"repo": str(self.repo), "files": ["tiny_rt18.py"], "mode": "slice"})
        self.assertTrue(any(rj["job_id"] == jid for rj in (r_next.get("ready_jobs") or [])))
        r_dup = mcp_stdio.dispatch_tool_call("apprentice_read", {"repo": str(self.repo), "files": ["tiny_rt18.py"], "mode": "slice"})
        self.assertFalse(any(rj["job_id"] == jid for rj in (r_dup.get("ready_jobs") or [])))
        mcp_stdio.dispatch_tool_call("apprentice_runtime", {"action": "collect", "job_ids": [jid], "wait_seconds": 2.0})

        # RT-20: Partial collect([j1]) immediately surfaces finished j2 with 0 duplicate on j1
        j1 = gmgr.register_instant_job("read[p1]", {"status": "ok"})["job_id"]
        j2 = gmgr.register_instant_job("read[p2]", {"status": "ok"})["job_id"]
        r_part = mcp_stdio.dispatch_tool_call("apprentice_runtime", {"action": "collect", "job_ids": [j1], "wait_seconds": 2.0})
        rj_ids = [x["job_id"] for x in (r_part.get("ready_jobs") or [])]
        self.assertNotIn(j1, rj_ids)
        self.assertIn(j2, rj_ids)
        r_full = mcp_stdio.dispatch_tool_call("apprentice_runtime", {"action": "collect", "job_ids": [j2], "wait_seconds": 2.0})
        self.assertFalse(r_full.get("ready_jobs"))


if __name__ == "__main__":
    unittest.main()
