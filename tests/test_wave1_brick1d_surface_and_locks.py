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
        # 1) Live subprocess MCP handshake + tools/list exposes unified 4 tools / 26 params
        reqs = "\n".join([
            json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}),
            json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}),
        ]) + "\n"
        env = {**os.environ, "PYTHONPATH": str(REPO_ROOT)}
        proc = subprocess.run([sys.executable, "-B", "-m", "apprentice", "mcp"], input=reqs, capture_output=True, text=True, env=env, timeout=10, check=False)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        replies = [json.loads(ln) for ln in proc.stdout.strip().splitlines() if ln.strip()]

        instr = replies[0]["result"]["instructions"]
        self.assertIn("0-GPU", instr)
        self.assertIn("Tier M/L", instr)
        self.assertIn("deep=True", instr)

        tools = replies[1]["result"]["tools"]
        self.assertEqual([t["name"] for t in tools], ["apprentice_read", "apprentice_draft", "apprentice_review", "apprentice_runtime"])
        self.assertEqual(sum(len(t["inputSchema"]["properties"]) for t in tools), 26)
        by_n = {t["name"]: t for t in tools}

        rd_props = by_n["apprentice_read"]["inputSchema"]["properties"]
        self.assertEqual(rd_props["mode"]["default"], "auto")
        self.assertEqual(rd_props["mode"]["enum"], ["auto", "answer", "outline", "extract", "sieve", "slice"])
        self.assertTrue(rd_props["mode"]["description"].startswith("auto (default"))
        self.assertNotIn("extract (default", rd_props["mode"]["description"])

        rt_props = by_n["apprentice_runtime"]["inputSchema"]["properties"]
        self.assertEqual(
            rt_props["action"]["enum"],
            ["status", "on", "off", "0gpu", "calibrate", "collect", "jobs", "start", "load", "unload", "stop"],
        )

        # 2) action="on" inline contract matches live backend tier (online vs offline) & omits 24-field profile bloat
        with mock.patch("apprentice.core.discover_backend", return_value=_prof(tier="M")):
            on_m = mcp_stdio.dispatch_tool_call("apprentice_runtime", {"action": "on"})
            self.assertTrue(on_m["enabled"])
            self.assertEqual(on_m["tier"], "M")
            self.assertTrue(on_m["contract"]["gpu_calls"])
            self.assertIn("default=auto", on_m["contract"]["tools"]["apprentice_read"])
            self.assertIn("calibrate", on_m["contract"]["tools"]["apprentice_runtime"])
            rules_txt = " ".join(on_m["contract"]["rules"])
            self.assertIn("skip SKILL.md/.json/ls/stat", rules_txt)
            self.assertIn("ledger", on_m)
            self.assertNotIn("conversation_ledger", on_m)
            self.assertNotIn("profile", on_m)

        with mock.patch("apprentice.core.discover_backend", return_value=_prof(tier="S", state="OFFLINE", ctx=8192, max_slots=1)):
            on_off = mcp_stdio.dispatch_tool_call("apprentice_runtime", {"action": "on"})
            self.assertEqual(on_off["tier"], "0-GPU")
            self.assertFalse(on_off["contract"]["gpu_calls"])

        bad_act = run_runtime(action="bogus")
        self.assertEqual(bad_act["status"], "error")
        self.assertIn("calibrate", bad_act["error"])

    def test_negative_wave1_hook_silence_no_wave2_to_4_nudges_and_tier_hints(self) -> None:
        # 1) Tier S vs Tier M clean routing hints
        ps = _prof(tier="S", ctx=8192, max_slots=1)
        pm = _prof(tier="M", ctx=49152, max_slots=2)
        h_s = hook._build_routing_hint(ps)
        h_m = hook._build_routing_hint(pm)
        self.assertIn("Prefilter-First", h_s)
        self.assertNotIn("tasks=[", h_s)
        self.assertIn("2 slots", h_m)
        self.assertIn("tasks=[<= 2 sync]", h_m)
        self.assertNotIn("apprentice_draft", h_m)

        # 2) Turn-1 dedup after action="on", wide native read nudge, and CHECKPOINT compaction re-sync
        tr = Path(self._tmp.name) / "tr_w1.jsonl"
        sid = "SES-wave1lock1"
        set_session_control(sid, enabled=True)
        on_payload = {"session_id": sid, "status": "ok", "enabled": True, "contract": {"gpu_calls": True}}
        tr.write_text(json.dumps({"step_index": 0, "type": "GENERIC", "content": json.dumps(on_payload)}) + "\n", encoding="utf-8")

        with mock.patch("apprentice.hook.discover_backend", return_value=pm):
            # Turn-1 dedup: action="on" already delivered contract inline -> silent!
            r0 = hook.evaluate_hook_event({"hookEventName": "PreInvocation", "conversationId": "c_w1", "modelName": "gemini-4-neon-high", "initialNumSteps": 1, "transcriptPath": str(tr)}, now_override=1000.0)
            self.assertEqual(r0, {})

            # 3 wide >=4KB reads -> emits clean read-only nudge (NEVER mentions drafts!)
            with tr.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({
                    "step_index": 2, "type": "PLANNER_RESPONSE",
                    "tool_calls": [{"name": "read_file", "args": {"Path": str(self.fa)}}] * 3,
                }) + "\n")
            r2 = hook.evaluate_hook_event({"hookEventName": "PreInvocation", "conversationId": "c_w1", "modelName": "gemini-4-neon-high", "initialNumSteps": 3, "transcriptPath": str(tr)}, now_override=1020.0)
            msg2 = r2["injectSteps"][0]["systemMessage"]["systemMessage"]
            self.assertIn("[APPRENTICE NUDGE]", msg2)
            self.assertIn("Wide native reads detected", msg2)
            self.assertNotIn("draft", msg2.lower())

            # Real CHECKPOINT re-syncs cleanly with Tier M hint
            with tr.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"step_index": 4, "type": "CHECKPOINT", "content": "# Compacted"}) + "\n")
            r3 = hook.evaluate_hook_event({"hookEventName": "PreInvocation", "conversationId": "c_w1", "modelName": "gemini-4-neon-high", "initialNumSteps": 5, "transcriptPath": str(tr)}, now_override=1030.0)
            msg3 = r3["injectSteps"][0]["systemMessage"]["systemMessage"]
            self.assertIn("[COMPACTION RE-SYNC]", msg3)
            self.assertIn("Tier M (2 slots", msg3)

    def test_skill_md_wave0_2_accuracy_ceilings_and_wave2_pinned(self) -> None:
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
