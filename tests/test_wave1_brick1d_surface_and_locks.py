"""Wave 1 Brick 1D tests: dynamic surface (V5), SKILL.md <=2300B accuracy, and full negative Wave 2..4 locks
across MCP tools/list, JSON-RPC tools/call, CLI subprocess, direct calls, and lifecycle hook."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import apprentice.capabilities as capabilities
import apprentice.hook as hook
import apprentice.mcp_stdio as mcp_stdio
from apprentice.backends import ModelProfile
from apprentice.core import run_draft, run_read, run_review, run_runtime
from apprentice.sprint import set_session_control

REPO_ROOT = Path(__file__).resolve().parent.parent


def _prof(tier: str = "M", state: str = "ONLINE_READY", ctx: int = 49152, max_slots: int = 2) -> ModelProfile:
    return ModelProfile(
        backend="lmstudio", api_url="http://127.0.0.1:1234/v1", state=state,
        model_id="qwen3-4b" if tier == "S" else "gemma-4-26b-a4b-it",
        context_length=ctx, tier=tier, is_thinking_model=False,
        pp_tok_s=1000.0 if tier == "S" else 3500.0, tg_tok_s=55.0 if tier == "S" else 75.0,
        max_slots=max_slots, allow_deep=(tier == "L"), effective_slots=max_slots,
    )


class TestWave1Brick1DSurfaceAndLocks(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self._old_cache = os.environ.get("APPRENTICE_CACHE_DIR")
        self._old_wave = os.environ.pop("APPRENTICE_WAVE_OVERRIDE", None)
        os.environ["APPRENTICE_CACHE_DIR"] = str(Path(self._tmp.name) / "cache")
        self.repo = Path(self._tmp.name) / "repo"
        self.repo.mkdir()
        self.fa = self.repo / "alpha.py"
        self.fb = self.repo / "beta.py"
        self.fa.write_text("".join(f"def alpha_{i}(): return {i}\n" for i in range(240)), encoding="utf-8")
        self.fb.write_text("".join(f"def beta_{i}(): return {i}\n" for i in range(240)), encoding="utf-8")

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

    def test_wave1_dynamic_surface_v5_initialize_tools_list_and_inline_contract(self) -> None:
        # 1) Live subprocess MCP handshake + tools/list under Wave-1 rollback (APPRENTICE_WAVE_OVERRIDE=1)
        reqs = "\n".join([
            json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}),
            json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}),
        ]) + "\n"
        env = {**os.environ, "APPRENTICE_WAVE_OVERRIDE": "1", "PYTHONPATH": str(REPO_ROOT)}
        proc = subprocess.run([sys.executable, "-B", "-m", "apprentice", "mcp"], input=reqs, capture_output=True, text=True, env=env, timeout=10, check=False)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        replies = [json.loads(ln) for ln in proc.stdout.strip().splitlines() if ln.strip()]

        # initialize instructions accurately reflect Wave 1 (and zero Wave 2..4 leaks)
        instr = replies[0]["result"]["instructions"]
        self.assertIn("Wave 1", instr)
        self.assertIn("auto|answer|outline|extract|sieve|slice", instr)
        self.assertIn("calibrate", instr)
        for leaked in ("apprentice_draft", "collect", "lifecycle", "tasks"):
            self.assertNotIn(leaked, instr.lower())

        # tools/list strictly 3 tools / 10 params (0 new params vs Wave 0!) + V5 accurate Wave-1 descriptions
        tools = replies[1]["result"]["tools"]
        self.assertEqual([t["name"] for t in tools], ["apprentice_read", "apprentice_review", "apprentice_runtime"])
        self.assertEqual(sum(len(t["inputSchema"]["properties"]) for t in tools), 10)
        by_n = {t["name"]: t for t in tools}

        rd_props = by_n["apprentice_read"]["inputSchema"]["properties"]
        self.assertEqual(rd_props["mode"]["default"], "auto")
        self.assertEqual(rd_props["mode"]["enum"], ["auto", "answer", "outline", "extract", "sieve", "slice"])
        self.assertTrue(rd_props["mode"]["description"].startswith("auto (default"))
        self.assertNotIn("extract (default", rd_props["mode"]["description"])
        self.assertIn("1 path for auto/answer", rd_props["files"]["description"])
        self.assertIn("1-file", by_n["apprentice_read"]["description"])
        for hidden in ("include_git_diff", "async_job", "tasks", "deep"):
            self.assertNotIn(hidden, rd_props)

        rv_props = by_n["apprentice_review"]["inputSchema"]["properties"]
        for hidden in ("async_job", "deep"):
            self.assertNotIn(hidden, rv_props)

        rt_props = by_n["apprentice_runtime"]["inputSchema"]["properties"]
        self.assertEqual(rt_props["action"]["enum"], ["status", "on", "off", "0gpu", "calibrate"])
        for hidden in ("job_ids", "wait_seconds", "profile"):
            self.assertNotIn(hidden, rt_props)

        # 2) Wave-1 action="on" inline contract matches live backend tier (online vs offline) & omits 24-field profile bloat
        with mock.patch.dict(os.environ, {"APPRENTICE_WAVE_OVERRIDE": "1"}):
            with mock.patch("apprentice.core.discover_backend", return_value=_prof(tier="M")):
                on_m = mcp_stdio.dispatch_tool_call("apprentice_runtime", {"action": "on"})
                self.assertTrue(on_m["enabled"])
                self.assertEqual((on_m["wave"], on_m["tier"]), ("1", "M"))
                self.assertTrue(on_m["contract"]["gpu_calls"])
                self.assertIn("default=auto", on_m["contract"]["tools"]["apprentice_read"])
                self.assertIn("calibrate", on_m["contract"]["tools"]["apprentice_runtime"])
                rules_txt = " ".join(on_m["contract"]["rules"])
                self.assertIn("1-file sync", rules_txt)
                self.assertIn("NEVER run ls/stat/wc", rules_txt)
                self.assertIn("ledger", on_m)
                self.assertNotIn("conversation_ledger", on_m)
                self.assertNotIn("profile", on_m)

            with mock.patch("apprentice.core.discover_backend", return_value=_prof(tier="S", state="OFFLINE", ctx=8192, max_slots=1)):
                on_off = mcp_stdio.dispatch_tool_call("apprentice_runtime", {"action": "on"})
                self.assertEqual((on_off["wave"], on_off["tier"]), ("1", "0-GPU"))
                self.assertFalse(on_off["contract"]["gpu_calls"])

            bad_act = run_runtime(action="bogus")
            self.assertEqual(bad_act["status"], "error")
            self.assertIn("calibrate", bad_act["error"])

        # Wave 0 rollback unknown action does NOT advertise calibrate
        with mock.patch.dict(os.environ, {"APPRENTICE_WAVE_OVERRIDE": "0"}):
            bad_w0 = run_runtime(action="bogus")
            self.assertNotIn("calibrate", bad_w0["error"])

    def test_negative_wave2_to_4_locks_under_wave1_direct_rpc_and_cli(self) -> None:
        with mock.patch.dict(os.environ, {"APPRENTICE_WAVE_OVERRIDE": "1"}), \
             mock.patch("apprentice.core.discover_backend") as m_disc:
            # 1) Direct Python API: ALL Wave 2..4 ops rejected fail-closed with 0 backend probes
            direct_cases = [
                run_draft(target_file="new.py", prompt="write helper", repo=str(self.repo)),
                run_read(task="map all", mode="map", files=["alpha.py"], repo=str(self.repo)),
                run_read(tasks=[{"task": "q", "files": ["alpha.py"]}], repo=str(self.repo)),
                run_read(task="compare", mode="auto", files=["alpha.py", "beta.py"], repo=str(self.repo)),
                run_read(task="compare", mode="answer", files=["alpha.py", "beta.py"], repo=str(self.repo)),
                run_read(task="diff", mode="auto", files=["alpha.py"], repo=str(self.repo), include_git_diff=True),
                run_read(task="q", mode="auto", files=["alpha.py"], repo=str(self.repo), async_job=True),
                run_read(task="q", mode="answer", files=["alpha.py"], repo=str(self.repo), deep=True),
                run_review(repo=str(self.repo), focus="gpu"),
                run_review(repo=str(self.repo), focus="second-eyes"),
                run_review(repo=str(self.repo), async_job=True),
                run_review(repo=str(self.repo), deep=True),
                run_runtime(action="collect"),
                run_runtime(action="jobs"),
                run_runtime(action="start", user_confirmed=True),
                run_runtime(action="load", user_confirmed=True),
                run_runtime(action="unload", user_confirmed=True),
                run_runtime(action="stop", user_confirmed=True),
            ]
            for idx, res in enumerate(direct_cases):
                self.assertEqual(res.get("status"), "wave_disabled", f"Direct case #{idx} escaped Wave 1: {res}")

            # 2) MCP JSON-RPC tools/call: ALL Wave 2..4 ops rejected fail-closed
            rpc_cases = [
                ("apprentice_draft", {"target_file": "new.py", "prompt": "hi"}),
                ("apprentice_read", {"mode": "map", "files": ["alpha.py"], "repo": str(self.repo)}),
                ("apprentice_read", {"tasks": [{"files": ["alpha.py"]}], "repo": str(self.repo)}),
                ("apprentice_read", {"task": "compare", "mode": "auto", "files": ["alpha.py", "beta.py"], "repo": str(self.repo)}),
                ("apprentice_read", {"task": "diff", "mode": "auto", "files": ["alpha.py"], "repo": str(self.repo), "include_git_diff": True}),
                ("apprentice_read", {"task": "q", "mode": "auto", "files": ["alpha.py"], "repo": str(self.repo), "async_job": True}),
                ("apprentice_read", {"task": "q", "mode": "answer", "files": ["alpha.py"], "repo": str(self.repo), "deep": True}),
                ("apprentice_review", {"repo": str(self.repo), "focus": "gpu"}),
                ("apprentice_review", {"repo": str(self.repo), "async_job": True}),
                ("apprentice_review", {"repo": str(self.repo), "deep": True}),
                ("apprentice_runtime", {"action": "collect"}),
                ("apprentice_runtime", {"action": "jobs"}),
                ("apprentice_runtime", {"action": "start", "user_confirmed": True}),
                ("apprentice_runtime", {"action": "stop", "user_confirmed": True}),
            ]
            for tname, targs in rpc_cases:
                rep = mcp_stdio.handle_jsonrpc_message({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": tname, "arguments": targs}})
                assert rep is not None
                body = json.loads(rep["result"]["content"][0]["text"])
                self.assertEqual(body.get("status"), "wave_disabled", f"RPC {tname}({targs}) escaped Wave 1: {body}")
            m_disc.assert_not_called()

        # 3) Live CLI subprocess under APPRENTICE_WAVE_OVERRIDE=1
        env = {**os.environ, "PYTHONPATH": str(REPO_ROOT), "APPRENTICE_WAVE_OVERRIDE": "1"}
        cli_cases = [
            ["draft", "--target-file", "new.py", "--prompt", "hi", "--repo", str(self.repo)],
            ["read", "--mode", "map", "--file", "alpha.py", "--repo", str(self.repo)],
            ["read", "--task", "compare", "--file", "alpha.py", "--file", "beta.py", "--repo", str(self.repo)],
            ["read", "--task", "diff", "--include-git-diff", "--file", "alpha.py", "--repo", str(self.repo)],
            ["read", "--task", "q", "--deep", "--file", "alpha.py", "--repo", str(self.repo)],
            ["review", "--repo", str(self.repo), "--deep"],
            ["review", "--repo", str(self.repo), "--focus", "second-eyes"],
        ]
        for argv in cli_cases:
            p = subprocess.run([sys.executable, "-B", "-m", "apprentice", *argv], capture_output=True, text=True, env=env, timeout=10, check=False)
            self.assertEqual(p.returncode, 0, p.stderr)
            body = json.loads(p.stdout)
            self.assertEqual(body.get("status"), "wave_disabled", f"CLI {argv} escaped Wave 1: {body}")

    def test_negative_wave1_hook_silence_no_wave2_to_4_nudges_and_tier_hints(self) -> None:
        # 1) Tier S vs Tier M Wave-1 routing hints
        ps = _prof(tier="S", ctx=8192, max_slots=1)
        pm = _prof(tier="M", ctx=49152, max_slots=2)
        h_s = hook._build_routing_hint(ps, wave="1")
        h_m = hook._build_routing_hint(pm, wave="1")
        self.assertIn("1-file <=1 chunk", h_s)
        self.assertIn("extract multi-file 0-GPU", h_s)
        self.assertNotIn("tasks=[", h_s)
        self.assertIn("1-file sync", h_m)
        self.assertNotIn("2 slots", h_m)
        self.assertNotIn("apprentice_draft", h_m)

        # 2) Wave 1 hook NEVER emits [APPRENTICE READY], apprentice_draft nudge, or [APPRENTICE SECOND-EYES]
        tr = Path(self._tmp.name) / "tr_w1.jsonl"
        sid = "SES-wave1lock1"
        set_session_control(sid, enabled=True)
        on_payload = {"session_id": sid, "status": "ok", "enabled": True, "wave": "1", "contract": {"gpu_calls": True}}
        tr.write_text(json.dumps({"step_index": 0, "type": "GENERIC", "content": json.dumps(on_payload)}) + "\n", encoding="utf-8")

        # Plant a fake finished background job in active_jobs/
        aj = Path(os.environ["APPRENTICE_CACHE_DIR"]) / "active_jobs" / f"{sid}.json"
        aj.parent.mkdir(parents=True, exist_ok=True)
        aj.write_text(json.dumps([{"job_id": "SPR-w1leak01", "kind": "draft", "status": "done", "pid": os.getpid(), "updated_at": 1005.0, "collected": False}]), encoding="utf-8")

        with mock.patch.dict(os.environ, {"APPRENTICE_WAVE_OVERRIDE": "1"}), \
             mock.patch("apprentice.hook.discover_backend", return_value=pm):
            # Turn-1 dedup: action="on" already delivered Wave-1 contract inline -> silent!
            r0 = hook.evaluate_hook_event({"hookEventName": "PreInvocation", "conversationId": "c_w1", "modelName": "gemini-4-neon-high", "initialNumSteps": 1, "transcriptPath": str(tr)}, now_override=1000.0)
            self.assertEqual(r0, {})

            # 2 substantial drafts + 5 code edits + pre-commit-gate -> ZERO Wave 2..4 nudges!
            big_code = "def fn():\n    return 1\n" * 45
            with tr.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({
                    "step_index": 2, "type": "PLANNER_RESPONSE",
                    "tool_calls": [
                        {"name": "write_file", "args": {"Path": "/repo/tests/test_x.py", "Content": big_code}},
                        {"name": "write_file", "args": {"Path": "/repo/tests/test_y.py", "Content": big_code}},
                        *[{"name": "edit_file", "args": {"Path": f"/repo/apprentice/m{i}.py"}} for i in range(5)],
                        {"name": "read_file", "args": {"Path": "/repo/skills/pre-commit-gate/SKILL.md"}},
                    ],
                }) + "\n")
            r1 = hook.evaluate_hook_event({"hookEventName": "PreInvocation", "conversationId": "c_w1", "modelName": "gemini-4-neon-high", "initialNumSteps": 3, "transcriptPath": str(tr)}, now_override=1010.0)
            self.assertEqual(r1, {}, f"Wave 1 hook leaked Wave 2..4 nudge: {r1}")

            # 3 wide >=4KB reads -> emits clean read-only nudge (NEVER mentions drafts!)
            with tr.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({
                    "step_index": 4, "type": "PLANNER_RESPONSE",
                    "tool_calls": [{"name": "read_file", "args": {"Path": str(self.fa)}}] * 3,
                }) + "\n")
            r2 = hook.evaluate_hook_event({"hookEventName": "PreInvocation", "conversationId": "c_w1", "modelName": "gemini-4-neon-high", "initialNumSteps": 5, "transcriptPath": str(tr)}, now_override=1020.0)
            msg2 = r2["injectSteps"][0]["systemMessage"]["systemMessage"]
            self.assertIn("[APPRENTICE NUDGE]", msg2)
            self.assertIn("Wide native reads detected", msg2)
            self.assertNotIn("draft", msg2.lower())

            # Real CHECKPOINT re-syncs cleanly with Wave 1 Tier M hint
            with tr.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"step_index": 6, "type": "CHECKPOINT", "content": "# Compacted"}) + "\n")
            r3 = hook.evaluate_hook_event({"hookEventName": "PreInvocation", "conversationId": "c_w1", "modelName": "gemini-4-neon-high", "initialNumSteps": 7, "transcriptPath": str(tr)}, now_override=1030.0)
            msg3 = r3["injectSteps"][0]["systemMessage"]["systemMessage"]
            self.assertIn("[COMPACTION RE-SYNC]", msg3)
            self.assertIn("Wave 1 Tier M (1-file sync", msg3)

    def test_skill_md_wave0_2_accuracy_ceilings_and_wave2_pinned(self) -> None:
        self.assertEqual(capabilities.ENABLED_WAVE, "4")
        self.assertEqual(capabilities.get_active_wave(), "4")
        agents_p = REPO_ROOT / "plugin" / "rules" / "AGENTS.md"
        skill_p = REPO_ROOT / "plugin" / "skills" / "apprentice" / "SKILL.md"
        self.assertLessEqual(agents_p.stat().st_size, 3500)
        self.assertLessEqual(skill_p.stat().st_size, 3500)
        txt = skill_p.read_text(encoding="utf-8")
        for req in ("Wave 0–4", "`auto`", "`answer`", "`extract`", "`calibrate`", "`collect`", "async_job", "<4KB", "Tier S", "1-file", "S<=80L/8KB", "apprentice_draft", "tasks=", "deep=True"):
            self.assertIn(req, txt, f"SKILL.md missing {req!r}")
        for forbidden in ('mode="map"', "mode='map'"):
            self.assertNotIn(forbidden, txt.lower(), f"SKILL.md leaked deferred map mode {forbidden!r}")

    def test_ll16_chunk_prefilter_and_empty_chunk_summary_isolation(self) -> None:
        from types import SimpleNamespace
        from apprentice.read_pipeline import _prefilter_chunks_for_targets

        ch1 = SimpleNamespace(text="=== FILE: big.py#L1-L50 ===\n1: # Nav map: def enforce_seal (#L120)\n2: # Note: ensure_fresh (#L220)", slices=["big.py#L1-L50"])
        ch2 = SimpleNamespace(text="=== FILE: big.py#L100-L150 ===\n120: def enforce_seal(x):\n121:     return x", slices=["big.py#L100-L150"])
        ch3 = SimpleNamespace(text="=== FILE: big.py#L200-L250 ===\n220: def ensure_fresh(y):\n221:     return y", slices=["big.py#L200-L250"])
        ch4 = SimpleNamespace(text="=== FILE: big.py#L300-L350 ===\n310: res = ensure_fresh(1)", slices=["big.py#L300-L350"])

        # Targeted non-callsite query skips comment-only nav map (ch1) and caller-only chunk (ch4)!
        kept, skipped = _prefilter_chunks_for_targets([ch1, ch2, ch3, ch4], "Where are enforce_seal and ensure_fresh defined?", ["big.py"])
        self.assertEqual((len(kept), skipped), (2, 2))
        self.assertEqual([c.slices[0] for c in kept], ["big.py#L100-L150", "big.py#L200-L250"])

        # Callsite query keeps caller chunk (ch4) too while still skipping comment-only nav map (ch1)
        kept_cs, skipped_cs = _prefilter_chunks_for_targets([ch1, ch2, ch3, ch4], "Find all callers of ensure_fresh", ["big.py"])
        self.assertEqual((len(kept_cs), skipped_cs), (2, 2))
        self.assertEqual([c.slices[0] for c in kept_cs], ["big.py#L200-L250", "big.py#L300-L350"])

        # Missing target falls back cleanly to all chunks (0 recall loss)
        kept_fb, skipped_fb = _prefilter_chunks_for_targets([ch1, ch2, ch3, ch4], "Find missing_symbol_xyz", ["big.py"])
        self.assertEqual((len(kept_fb), skipped_fb), (4, 0))

        # Multi-chunk empty summary NEVER poisons summary when another chunk returned verified items!
        big = self.repo / "multi_sum.py"
        big.write_text(
            "# Header comment\n"
            + "".join(f"def filler_{i:04d}(v): return v + {i}\n" for i in range(600))
            + "def target_real(v):\n    return v * 99\n",
            encoding="utf-8",
        )
        pm_small = _prof(tier="M", ctx=8192)
        call_i = {"n": 0}
        def _fake_chat(_prof, *, user_prompt, **_kw):
            call_i["n"] += 1
            if "def target_real" in user_prompt:
                return {
                    "content": json.dumps({"summary": "Found real target_real.", "items": [{"start_line": 602, "end_line": 603, "quote": "def target_real(v):", "finding": "Real target"}]}),
                    "finish_reason": "stop", "prompt_tokens": 1000, "completion_tokens": 50, "elapsed_s": 0.3,
                    "saw_thinking": False, "context_truncated_by_server": False,
                }
            return {
                "content": json.dumps({"summary": "NOT PRESENT in this segment.", "items": []}),
                "finish_reason": "stop", "prompt_tokens": 1000, "completion_tokens": 25, "elapsed_s": 0.2,
                "saw_thinking": False, "context_truncated_by_server": False,
            }
        with mock.patch.dict(os.environ, {"APPRENTICE_WAVE_OVERRIDE": "1"}), \
             mock.patch("apprentice.core.discover_backend", return_value=pm_small), \
             mock.patch("apprentice.core.chat_completion", side_effect=_fake_chat):
            r = run_read(task="Summarize what this file calculates", mode="answer", files=["multi_sum.py"], repo=str(self.repo))
            self.assertEqual(r["status"], "ok")
            self.assertIn("verified span", r["summary"])
            self.assertIn("multi_sum.py", r["summary"])
            self.assertNotIn("NOT PRESENT", r["summary"])
            self.assertTrue(any("def target_real" in b["text"] for b in r["blocks"]))


if __name__ == "__main__":
    unittest.main()
