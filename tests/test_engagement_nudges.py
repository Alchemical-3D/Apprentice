"""Front-to-back and red-team tests for Apprentice engagement nudges (hook.py)."""
from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import apprentice.hook as hook
from apprentice.backends import ModelProfile


def _mk_prof(tier: str = "M", *, slots: int = 2, state: str = "ONLINE_READY", vram: str = "full_vram") -> ModelProfile:
    return ModelProfile(
        backend="llama_cpp", api_url="http://127.0.0.1:8080/v1", state=state,
        model_id=f"mock-{tier}", context_length=(8192 if tier == "S" else 49152),
        tier=tier, is_thinking_model=False, pp_tok_s=1500.0, tg_tok_s=68.0,
        max_slots=slots, allow_deep=(tier == "L"), effective_slots=slots, vram_regime=vram,
    )


def _extract_msg(res: dict) -> str:
    steps = res.get("injectSteps") or []
    if steps:
        return steps[0]["systemMessage"]["systemMessage"]
    return str(res.get("systemMessage") or "")


class TestEngagementNudges(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.cache = self.tmp / "cache"
        self.cache.mkdir()
        self._old_cache = os.environ.get("APPRENTICE_CACHE_DIR")
        os.environ["APPRENTICE_CACHE_DIR"] = str(self.cache)
        self._patch_cache = mock.patch.object(hook, "resolve_cache_dir", return_value=self.cache)
        self._patch_cache.start()

    def tearDown(self) -> None:
        self._patch_cache.stop()
        if self._old_cache is None:
            os.environ.pop("APPRENTICE_CACHE_DIR", None)
        else:
            os.environ["APPRENTICE_CACHE_DIR"] = self._old_cache
        self._tmp.cleanup()

    def _init_conv(self, cid: str, *, tier: str = "M", slots: int = 2, vram: str = "full_vram", wave: str = "3B") -> Path:
        tr = self.tmp / f"{cid}.jsonl"
        tr.write_text(json.dumps({"step_index": 0, "type": "USER_INPUT"}) + "\n", encoding="utf-8")
        with mock.patch.dict(os.environ, {"APPRENTICE_WAVE_OVERRIDE": wave, "APPRENTICE_GPU_GATE": "auto"}), \
             mock.patch.object(hook, "discover_backend", return_value=_mk_prof(tier, slots=slots, vram=vram)), \
             mock.patch.object(hook, "read_live_active_jobs", return_value=[]):
            hook.evaluate_hook_event({"hookEventName": "SessionStart", "conversationId": cid}, now_override=1000.0)
            hook.evaluate_hook_event(
                {"hookEventName": "PreInvocation", "conversationId": cid, "model": "gemini-4-neon-high",
                 "initialNumSteps": 1, "transcriptPath": str(tr)},
                now_override=1001.0,
            )
        return tr

    def _step(
        self, tr: Path, cid: str, rows: list[dict], step: int, *,
        tier: str = "M", slots: int = 2, vram: str = "full_vram", wave: str = "3B",
        gpu_gate: str = "auto", live_jobs: list[dict] | None = None, now: float = 1020.0,
    ) -> str:
        if rows:
            with tr.open("a", encoding="utf-8") as fh:
                for row in rows:
                    fh.write(json.dumps(row) + "\n")
        with mock.patch.dict(os.environ, {"APPRENTICE_WAVE_OVERRIDE": wave, "APPRENTICE_GPU_GATE": gpu_gate}), \
             mock.patch.object(hook, "discover_backend", return_value=_mk_prof(tier, slots=slots, vram=vram)), \
             mock.patch.object(hook, "read_live_active_jobs", return_value=list(live_jobs or [])):
            res = hook.evaluate_hook_event(
                {"hookEventName": "PreInvocation", "conversationId": cid, "model": "gemini-4-neon-high",
                 "initialNumSteps": step, "transcriptPath": str(tr)},
                now_override=now,
            )
        return _extract_msg(res)

    def test_item1_1_nudge_base_cooldown_10_20_40_gpu_and_0gpu(self) -> None:
        self.assertEqual(hook.NUDGE_BASE_COOLDOWN, 10)
        big = self.tmp / "big_mod.py"
        big.write_text("# line\n" * 1200, encoding="utf-8")
        three_reads = [{
            "step_index": 2, "type": "PLANNER_RESPONSE", "model": "gemini-4-neon-high",
            "tool_calls": [{"name": "read_file", "args": {"Path": str(big)}} for _ in range(3)],
        }]

        # GPU mode: first nudge fires immediately, then backoff is 20 (ignored=1), or 10 after apprentice_used
        tr = self._init_conv("c_cool_gpu")
        m0 = self._step(tr, "c_cool_gpu", three_reads, step=3, now=1010.0)
        self.assertIn("[APPRENTICE NUDGE]", m0)

        # Still ignored (ignored_nudges=1 -> cooldown 20): 19 invocations stay silent, 20th fires
        self._step(tr, "c_cool_gpu", three_reads, step=4, now=1015.0)
        for i in range(18):
            self.assertEqual(self._step(tr, "c_cool_gpu", [], step=5 + i, now=1020.0 + i), "")
        m20 = self._step(tr, "c_cool_gpu", [], step=25, now=1050.0)
        self.assertIn("[APPRENTICE NUDGE]", m20)

        # Reset ignored_nudges via apprentice_read -> next base cooldown is 10 (not 20)
        used = [{"step_index": 26, "type": "PLANNER_RESPONSE", "model": "gemini-4-neon-high",
                 "tool_calls": [{"name": "call_mcp_tool", "args": {"ToolName": "apprentice_read", "Arguments": "{}"}}]}]
        self._step(tr, "c_cool_gpu", used, step=27, now=1060.0)
        self._step(tr, "c_cool_gpu", three_reads, step=28, now=1065.0)
        for i in range(7):
            self.assertEqual(self._step(tr, "c_cool_gpu", [], step=29 + i, now=1070.0 + i), "")
        m10 = self._step(tr, "c_cool_gpu", [], step=38, now=1085.0)
        self.assertIn("[APPRENTICE NUDGE]", m10)

        # 0-GPU mode uses the same 10-invocation base cooldown
        tr0 = self._init_conv("c_cool_0gpu")
        m0_first = self._step(tr0, "c_cool_0gpu", three_reads, step=3, gpu_gate="off", now=1010.0)
        self.assertIn("[APPRENTICE NUDGE]", m0_first)
        self._step(tr0, "c_cool_0gpu", used, step=4, gpu_gate="off", now=1012.0)
        self._step(tr0, "c_cool_0gpu", three_reads, step=5, gpu_gate="off", now=1014.0)
        for i in range(7):
            self.assertEqual(self._step(tr0, "c_cool_0gpu", [], step=6 + i, gpu_gate="off", now=1016.0 + i), "")
        m0_10 = self._step(tr0, "c_cool_0gpu", [], step=15, gpu_gate="off", now=1030.0)
        self.assertIn("[APPRENTICE NUDGE]", m0_10)

    def test_item1_1_second_eyes_immediate_at_4_files_with_redteam_gates(self) -> None:
        self.assertEqual(hook.SECOND_EYES_IMMEDIATE_FILES, 4)
        tr = self._init_conv("c_se4")
        # Burn initial inv_nudge=999 with 2-file Second-Eyes so we are deep inside cooldown (inv_nudge=0)
        two_edits = [{"step_index": 2, "type": "PLANNER_RESPONSE", "model": "gemini-4-neon-high",
                      "tool_calls": [{"name": "edit_file", "args": {"Path": "/repo/a.py"}},
                                     {"name": "edit_file", "args": {"Path": "/repo/b.py"}}]}]
        self.assertIn("[APPRENTICE SECOND-EYES]", self._step(tr, "c_se4", two_edits, step=3, now=1010.0))

        # 3 files inside cooldown -> silent
        three_edits = [{"step_index": 4, "type": "PLANNER_RESPONSE", "model": "gemini-4-neon-high",
                        "tool_calls": [{"name": "edit_file", "args": {"Path": f"/repo/f{i}.py"}} for i in range(3)]}]
        self.assertEqual(self._step(tr, "c_se4", three_edits, step=5, now=1015.0), "")

        # 4th new file while still actively editing (agy) defers until quiescence; fires immediately once editing pauses
        fourth = [{"step_index": 6, "type": "PLANNER_RESPONSE", "model": "gemini-4-neon-high",
                   "tool_calls": [{"name": "edit_file", "args": {"Path": "/repo/f3.py"}}]}]
        self.assertEqual(self._step(tr, "c_se4", fourth, step=7, now=1020.0), "")
        ignored_before = int(hook._load_state("c_se4").get("ignored_nudges") or 0)
        # Quiescent turn (no code_edits) -> fires immediately with full unreviewed count (6) and does NOT bump ignored_nudges
        m_se = self._step(tr, "c_se4", [], step=8, now=1022.0)
        self.assertIn("[APPRENTICE SECOND-EYES]", m_se)
        self.assertIn("6 modified code file(s)", m_se)
        self.assertEqual(int(hook._load_state("c_se4").get("ignored_nudges") or 0), ignored_before)
        # Watermark prevents spam on next single edit
        fifth = [{"step_index": 9, "type": "PLANNER_RESPONSE", "model": "gemini-4-neon-high",
                  "tool_calls": [{"name": "edit_file", "args": {"Path": "/repo/f4.py"}}]}]
        self.assertEqual(self._step(tr, "c_se4", fifth, step=10, now=1025.0), "")

        # Red-team negative gates: Tier S, Wave 2, degraded_offload, and gpu_busy MUST stay silent on >=4 files
        four_edits = [{"step_index": 2, "type": "PLANNER_RESPONSE", "model": "gemini-4-neon-high",
                       "tool_calls": [{"name": "edit_file", "args": {"Path": f"/repo/g{i}.py"}} for i in range(4)]}]
        for label, kw in (
            ("tier_s", {"tier": "S", "slots": 1}),
            ("wave_2", {"wave": "2"}),
            ("degraded", {"vram": "degraded_offload"}),
            ("gpu_busy", {"live_jobs": [{"job_id": "SPR-11112222", "status": "running", "kind": "read"}]}),
        ):
            cid = f"c_rt_{label}"
            tr_n = self._init_conv(cid, tier=kw.get("tier", "M"), slots=kw.get("slots", 2),
                                   vram=kw.get("vram", "full_vram"), wave=kw.get("wave", "3B"))
            msg = self._step(tr_n, cid, four_edits, step=3, **kw)
            self.assertNotIn("[APPRENTICE SECOND-EYES]", msg, f"Leaked Second-Eyes under {label}")

    def test_item1_2_second_eyes_over_8_files_split_guidance_and_parity(self) -> None:
        from apprentice import review_critic
        self.assertEqual(hook.SECOND_EYES_MAX_BATCH_FILES, review_critic.MAX_REVIEW_GPU_FILES)

        # Boundary: exactly 8 files -> no split suffix
        tr8 = self._init_conv("c_se8")
        eight_edits = [{"step_index": 2, "type": "PLANNER_RESPONSE", "model": "gemini-4-neon-high",
                        "tool_calls": [{"name": "edit_file", "args": {"Path": f"/repo/m{i}.py"}} for i in range(8)]}]
        m8 = self._step(tr8, "c_se8", eight_edits, step=3, now=1010.0)
        self.assertIn("[APPRENTICE SECOND-EYES]", m8)
        self.assertIn("8 modified code file(s)", m8)
        self.assertNotIn("split into <=", m8)

        # Over cap: 9 files -> includes explicit <=8-file batch-split guidance
        tr9 = self._init_conv("c_se9")
        nine_edits = [{"step_index": 2, "type": "PLANNER_RESPONSE", "model": "gemini-4-neon-high",
                       "tool_calls": [{"name": "edit_file", "args": {"Path": f"/repo/n{i}.py"}} for i in range(9)]}]
        m9 = self._step(tr9, "c_se9", nine_edits, step=3, now=1010.0)
        self.assertIn("[APPRENTICE SECOND-EYES]", m9)
        self.assertIn("9 modified code file(s)", m9)
        self.assertIn("split into <=8-file batches via `files=[...]`", m9)

    def test_item1_3_native_unittest_pytest_nudge_and_redteam_exclusions(self) -> None:
        # Positive command detection
        for cmd in (
            "python3 -m unittest discover -s tests",
            "python -m unittest tests/test_hook.py",
            "cd /repo && pytest -q tests/",
            "python3.12 -m pytest tests/test_foo.py",
        ):
            self.assertTrue(hook._is_native_test_cmd(cmd), f"Missed native test cmd: {cmd}")

        # Red-team exclusions: sandbox, bwrap, benchmark_suite, git commit, rg/echo MUST NOT trigger
        for cmd in (
            "python3 /path/sandbox_runner.py --cmd \"python3 -m unittest discover -s tests\"",
            "bwrap --ro-bind / / python3 -m unittest",
            "python3 benchmarks/benchmark_suite.py verify-seal && python3 -m unittest",
            "git commit -m 'fix unittest regression'",
            "rg -n unittest tests/",
            "echo pytest",
        ):
            self.assertFalse(hook._is_native_test_cmd(cmd), f"False-triggered on exempt cmd: {cmd}")

        # Active GPU mode: 1 native test run -> silent; 2nd -> nudges focus='tests:<path>'
        tr = self._init_conv("c_ut_gpu")
        one_ut = [{"step_index": 2, "type": "PLANNER_RESPONSE", "model": "gemini-4-neon-high",
                   "tool_calls": [{"name": "run_command", "args": {"CommandLine": "python3 -m unittest tests/test_a.py"}}]}]
        self.assertEqual(self._step(tr, "c_ut_gpu", one_ut, step=3, now=1010.0), "")
        m_ut = self._step(tr, "c_ut_gpu", one_ut, step=4, now=1015.0)
        self.assertIn("[APPRENTICE NUDGE]", m_ut)
        self.assertIn("focus='tests:<path>'", m_ut)

        # apprentice_review(focus='tests:...') resets missed_tests (0-GPU mode verified too)
        tr0 = self._init_conv("c_ut_0gpu")
        self.assertEqual(self._step(tr0, "c_ut_0gpu", one_ut, step=3, gpu_gate="off", now=1010.0), "")
        rev = [{"step_index": 4, "type": "PLANNER_RESPONSE", "model": "gemini-4-neon-high",
                "tool_calls": [{"name": "call_mcp_tool", "args": {"ToolName": "apprentice_review", "Arguments": json.dumps({"focus": "tests:tests/test_a.py"})}}]}]
        self.assertEqual(self._step(tr0, "c_ut_0gpu", rev, step=5, gpu_gate="off", now=1012.0), "")
        # After reset, 1 more native test run stays silent; 2nd fires in 0-GPU mode
        self.assertEqual(self._step(tr0, "c_ut_0gpu", one_ut, step=6, gpu_gate="off", now=1014.0), "")
        m_ut0 = self._step(tr0, "c_ut_0gpu", one_ut, step=7, gpu_gate="off", now=1016.0)
        self.assertIn("focus='tests:<path>'", m_ut0)

    def test_item1_4_substantial_draft_30_to_95_floor_and_boundaries(self) -> None:
        mk_lines = lambda n: "\n".join(f"x_{i} = {i}" for i in range(n))
        # Boundary checks: 29L (<1200B) False, 30L True, 45L (<1200B) True, 95L True, 96L False
        self.assertFalse(hook._is_substantial_draft("/repo/tests/test_short.py", {"Content": mk_lines(29)}))
        self.assertTrue(hook._is_substantial_draft("/repo/tests/test_min.py", {"Content": mk_lines(30)}))
        self.assertTrue(hook._is_substantial_draft("/repo/scripts/helper.py", {"Content": mk_lines(45)}))
        self.assertTrue(hook._is_substantial_draft("/repo/tests/test_max.py", {"Content": mk_lines(95)}))
        self.assertFalse(hook._is_substantial_draft("/repo/tests/test_over.py", {"Content": mk_lines(96)}))
        # Red-team exclusions: /brain/, /memory/, and non-draft production paths stay False
        self.assertFalse(hook._is_substantial_draft("/tmp/work/.gemini/brain/id/scratch/v.py", {"Content": mk_lines(45)}))
        self.assertFalse(hook._is_substantial_draft("/repo/memory/scripts/v.py", {"Content": mk_lines(45)}))
        self.assertFalse(hook._is_substantial_draft("/repo/apprentice/core.py", {"Content": mk_lines(45)}))

        # End-to-end: 2x 40L (<1200B) native scratch writes DO NOT fire draft nudge (disabled for cloud quota efficiency)
        tr = self._init_conv("c_dr40")
        body40 = mk_lines(40)
        self.assertLess(len(body40), 1200)
        two_drafts = [{"step_index": 2, "type": "PLANNER_RESPONSE", "model": "gemini-4-neon-high",
                       "tool_calls": [{"name": "write_file", "args": {"Path": "/repo/scratch/d1.py", "Content": body40}},
                                      {"name": "write_file", "args": {"Path": "/repo/scratch/d2.py", "Content": body40}}]}]
        m_dr = self._step(tr, "c_dr40", two_drafts, step=3, now=1010.0)
        self.assertEqual(m_dr, "")

    def test_item1_5_parallel_hint_skips_0gpu_modes_and_keeps_gpu_modes(self) -> None:
        def _rd(mode: str | None) -> dict:
            arg = {"files": ["a.py"], "repo": "/repo", "task": "q"}
            if mode is not None:
                arg["mode"] = mode
            return {"name": "call_mcp_tool", "args": {"ToolName": "apprentice_read", "Arguments": json.dumps(arg)}}

        # 2+ 0-GPU calls (slice/extract/outline/sieve, mixed case) MUST NOT fire GPU parallel hint
        tr0 = self._init_conv("c_par_0gpu")
        zero_gpu_turn = [{"step_index": 2, "type": "PLANNER_RESPONSE", "model": "gemini-4-neon-high",
                          "tool_calls": [_rd("slice"), _rd("EXTRACT"), _rd("outline"), _rd("sieve")]}]
        self.assertEqual(self._step(tr0, "c_par_0gpu", zero_gpu_turn, step=3, now=1010.0), "")

        # 1 auto + 1 slice in one turn -> only 1 GPU-eligible read -> silent
        mixed_turn = [{"step_index": 4, "type": "PLANNER_RESPONSE", "model": "gemini-4-neon-high",
                       "tool_calls": [_rd("auto"), _rd("slice")]}]
        self.assertEqual(self._step(tr0, "c_par_0gpu", mixed_turn, step=5, now=1015.0), "")

        # 2 sync GPU-eligible calls (omitted mode / 'answer') -> fires [APPRENTICE PARALLEL HINT]
        gpu_turn = [{"step_index": 6, "type": "PLANNER_RESPONSE", "model": "gemini-4-neon-high",
                     "tool_calls": [_rd(None), _rd("answer")]}]
        self.assertIn("[APPRENTICE PARALLEL HINT]", self._step(tr0, "c_par_0gpu", gpu_turn, step=7, now=1020.0))

    def test_item2_agents_md_and_routing_hint_triggers(self) -> None:
        agents_p = Path(__file__).resolve().parents[1] / "plugin" / "rules" / "AGENTS.md"
        self.assertLessEqual(agents_p.stat().st_size, 800)
        agents_txt = agents_p.read_text(encoding="utf-8")
        for req in ('sync post-edit `focus:"gpu"` `<=8f`', "no `slice` pagination", "`user_confirmed:true` overrides"):
            self.assertIn(req, agents_txt)
        self.assertNotIn("apprentice_draft", agents_txt)

        # Tier M/L Wave 3A/3B routing hints expose focus='tests:<path>' | 'gpu' <=8f without advertising apprentice_draft
        hm = hook._build_routing_hint(_mk_prof("M", slots=2), wave="3B")
        self.assertIn("tasks=[<= 2 sync]", hm)
        self.assertIn("focus='tests:<path>' | 'gpu' <=8f", hm)
        self.assertIn("full-file audits/edits -> `read_file`", hm)
        self.assertNotIn("apprentice_draft", hm)
        hs = hook._build_routing_hint(_mk_prof("S", slots=1), wave="3B")
        self.assertNotIn("tasks=[", hs)

    def test_item_a2_review_focus_split_and_file_scoped_clear(self) -> None:
        def _rev(focus: str, files: list[str] | None = None) -> dict:
            arg: dict = {"repo": "/repo", "focus": focus}
            if files is not None:
                arg["files"] = files
            return {"name": "call_mcp_tool", "args": {"ToolName": "apprentice_review", "Arguments": json.dumps(arg)}}

        # 1. focus='tests:...' and focus='validators:...' MUST NOT wipe unreviewed_code_files
        tr = self._init_conv("c_a2_split")
        edit1 = [{"step_index": 2, "type": "PLANNER_RESPONSE", "model": "gemini-4-neon-high",
                  "tool_calls": [{"name": "edit_file", "args": {"Path": "/repo/apprentice/f1.py"}}]}]
        self.assertEqual(self._step(tr, "c_a2_split", edit1, step=3, now=1005.0), "")
        tests_and_vals = [{"step_index": 4, "type": "PLANNER_RESPONSE", "model": "gemini-4-neon-high",
                           "tool_calls": [_rev("tests:tests/test_x.py"), _rev("validators:lint")]}]
        self.assertEqual(self._step(tr, "c_a2_split", tests_and_vals, step=5, now=1010.0), "")
        self.assertEqual(hook._load_state("c_a2_split").get("unreviewed_code_files"), ["/repo/apprentice/f1.py"])
        # Adding 3 more files must still see all 4 files (1 prior + 3 new) and fire urgent Second-Eyes
        edits3 = [{"step_index": 6, "type": "PLANNER_RESPONSE", "model": "gemini-4-neon-high",
                   "tool_calls": [{"name": "edit_file", "args": {"Path": f"/repo/apprentice/f{i}.py"}} for i in range(2, 5)]}]
        m4 = self._step(tr, "c_a2_split", edits3, step=7, now=1015.0)
        self.assertIn("[APPRENTICE SECOND-EYES] 4 modified code file(s)", m4)

        # 2. File-scoped GPU review clears ONLY matched files (supports relative & backslash paths, no suffix collision)
        tr2 = self._init_conv("c_a2_scoped")
        # Burn initial cooldown via a 3-read nudge so subsequent 3-file setup stays inside cooldown
        big_a2 = self.tmp / "a2_big.py"
        big_a2.write_text("# line\n" * 1200, encoding="utf-8")
        burn = [{"step_index": 2, "type": "PLANNER_RESPONSE", "model": "gemini-4-neon-high",
                 "tool_calls": [{"name": "read_file", "args": {"Path": str(big_a2)}} for _ in range(3)]}]
        self.assertIn("[APPRENTICE NUDGE]", self._step(tr2, "c_a2_scoped", burn, step=3, now=1002.0))
        edits_mix = [{"step_index": 4, "type": "PLANNER_RESPONSE", "model": "gemini-4-neon-high",
                      "tool_calls": [{"name": "edit_file", "args": {"Path": "/repo/apprentice/a.py"}},
                                     {"name": "edit_file", "args": {"Path": "/repo/apprentice/ba.py"}},
                                     {"name": "edit_file", "args": {"Path": "/repo/apprentice/c.py"}}]}]
        self.assertEqual(self._step(tr2, "c_a2_scoped", edits_mix, step=5, now=1005.0), "")
        rev_scoped = [{"step_index": 6, "type": "PLANNER_RESPONSE", "model": "gemini-4-neon-high",
                       "tool_calls": [_rev("gpu", files=["apprentice\\a.py"])]}]
        self.assertEqual(self._step(tr2, "c_a2_scoped", rev_scoped, step=7, now=1010.0), "")
        st = hook._load_state("c_a2_scoped")
        self.assertEqual(st.get("unreviewed_code_files"), ["/repo/apprentice/ba.py", "/repo/apprentice/c.py"])

        # 3. Whole-repo GPU review (no files arg) clears all tracked code files
        rev_all = [{"step_index": 8, "type": "PLANNER_RESPONSE", "model": "gemini-4-neon-high",
                    "tool_calls": [_rev("gpu")]}]
        self.assertEqual(self._step(tr2, "c_a2_scoped", rev_all, step=9, now=1015.0), "")
        self.assertEqual(hook._load_state("c_a2_scoped").get("unreviewed_code_files"), [])

        # 4. Path ref helper negative check
        self.assertTrue(hook._matches_path_ref("C:\\repo\\apprentice\\a.py", "apprentice/a.py"))
        self.assertFalse(hook._matches_path_ref("/repo/apprentice/ba.py", "a.py"))

    def test_item_b3_quiescence_sequential_split8_and_claude_portability(self) -> None:
        # 1. Sequential 9-file refactor on agy: stays silent mid-edit through 8 files, fires split_8 at file #9
        tr = self._init_conv("c_b3_seq9")
        # Burn initial cooldown via a 3-read nudge so inv_nudge=0
        big = self.tmp / "b3_big.py"
        big.write_text("# line\n" * 1200, encoding="utf-8")
        burn = [{"step_index": 2, "type": "PLANNER_RESPONSE", "model": "gemini-4-neon-high",
                 "tool_calls": [{"name": "read_file", "args": {"Path": str(big)}} for _ in range(3)]}]
        self.assertIn("[APPRENTICE NUDGE]", self._step(tr, "c_b3_seq9", burn, step=3, now=1002.0))
        # Sequential edits: 4 files then 4 files -> silent while actively editing
        batch1 = [{"step_index": 4, "type": "PLANNER_RESPONSE", "model": "gemini-4-neon-high",
                   "tool_calls": [{"name": "edit_file", "args": {"Path": f"/repo/s{i}.py"}} for i in range(1, 5)]}]
        self.assertEqual(self._step(tr, "c_b3_seq9", batch1, step=5, now=1005.0), "")
        batch2 = [{"step_index": 6, "type": "PLANNER_RESPONSE", "model": "gemini-4-neon-high",
                   "tool_calls": [{"name": "edit_file", "args": {"Path": f"/repo/s{i}.py"}} for i in range(5, 9)]}]
        self.assertEqual(self._step(tr, "c_b3_seq9", batch2, step=7, now=1008.0), "")
        # File #9 crosses SECOND_EYES_MAX_BATCH_FILES (8) -> fires immediately WITH split_8 guidance
        file9 = [{"step_index": 8, "type": "PLANNER_RESPONSE", "model": "gemini-4-neon-high",
                  "tool_calls": [{"name": "edit_file", "args": {"Path": "/repo/s9.py"}}]}]
        m9 = self._step(tr, "c_b3_seq9", file9, step=9, now=1011.0)
        self.assertIn("[APPRENTICE SECOND-EYES] 9 modified code file(s)", m9)
        self.assertIn("(split into <=8-file batches via `files=[...]`)", m9)

        # 2. Pre-commit safety gate still fires immediately even when watermark == len(code_files)
        stage = [{"step_index": 10, "type": "PLANNER_RESPONSE", "model": "gemini-4-neon-high",
                  "tool_calls": [{"name": "run_command", "args": {"CommandLine": "git add apprentice/"}}]}]
        self.assertIn("[APPRENTICE SECOND-EYES] 9 modified code file(s)", self._step(tr, "c_b3_seq9", stage, step=11, now=1014.0))

        # 3. Claude Code dialect (UserPromptSubmit) is always quiescent -> 4 new files fire immediately without waiting
        tr_cl = self.tmp / "c_b3_claude.jsonl"
        tr_cl.write_text("", encoding="utf-8")
        with mock.patch.dict(os.environ, {"APPRENTICE_WAVE_OVERRIDE": "3B", "APPRENTICE_GPU_GATE": "auto"}), \
             mock.patch.object(hook, "discover_backend", return_value=_mk_prof("M", slots=2)), \
             mock.patch.object(hook, "read_live_active_jobs", return_value=[]):
            hook.evaluate_hook_event({"hook_event_name": "SessionStart", "session_id": "c_b3_claude", "transcript_path": str(tr_cl)}, now_override=1000.0)
            hook.evaluate_hook_event({"hook_event_name": "UserPromptSubmit", "session_id": "c_b3_claude", "model": "claude-opus-4-6", "transcript_path": str(tr_cl)}, now_override=1001.0)
            # Burn initial cooldown
            with tr_cl.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"type": "assistant", "message": {"model": "claude-opus-4-6", "content": [
                    {"type": "tool_use", "name": "Read", "input": {"file_path": str(big)}} for _ in range(3)
                ]}}) + "\n")
            hook.evaluate_hook_event({"hook_event_name": "UserPromptSubmit", "session_id": "c_b3_claude", "model": "claude-opus-4-6", "transcript_path": str(tr_cl)}, now_override=1002.0)
            with tr_cl.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"type": "assistant", "message": {"model": "claude-opus-4-6", "content": [
                    {"type": "tool_use", "name": "Edit", "input": {"file_path": f"/repo/cl{i}.py"}} for i in range(4)
                ]}}) + "\n")
            res_cl = hook.evaluate_hook_event({"hook_event_name": "UserPromptSubmit", "session_id": "c_b3_claude", "model": "claude-opus-4-6", "transcript_path": str(tr_cl)}, now_override=1005.0)
        self.assertIn("[APPRENTICE SECOND-EYES] 4 modified code file(s)", _extract_msg(res_cl))

    def test_item_c1_cross_os_native_test_cmd_detection(self) -> None:
        for pos in (
            "python3 -B -m unittest discover -s tests",
            "PYTHONPATH=. python3 -B -u -m pytest tests/",
            "py -3 -m pytest tests/test_a.py",
            ".venv/bin/python -m pytest -q",
            ".venv\\Scripts\\python.exe -m unittest tests/test_a.py",
            ".venv\\Scripts\\pytest.exe tests/",
            "C:\\venv\\Scripts\\python.exe -m unittest tests/test_a.py",
            "D:\\proj\\.venv\\Scripts\\pytest.exe tests/",
            "\"C:\\Program Files\\Python312\\python.exe\" -m unittest discover -s tests",
            "'C:\\My Projects\\App\\.venv\\Scripts\\python.exe' -m pytest -q",
            "& \"C:\\Program Files\\Python312\\python.exe\" -B -m unittest tests/test_a.py",
            "\"C:\\My Projects\\App\\.venv\\Scripts\\pytest.exe\" tests/",
            "\"/opt/My Projects/My Repo/.venv/bin/python3\" -m pytest",
            "py -3.12 -m unittest discover -s tests",
            "  python3 -B -m unittest discover -s tests",
            "cd /repo && python3 -B -m unittest",
            "cd \"C:\\My Repo\" && \"C:\\Program Files\\Python312\\python.exe\" -m pytest",
        ):
            self.assertTrue(hook._is_native_test_cmd(pos), f"Missed cross-OS test cmd: {pos}")
        for neg in (
            "mypy tests/",
            "scrapy crawl spider",
            "python3 sandbox_runner.py --cmd \"python3 -B -m unittest\"",
            "bwrap --ro-bind / / python3 -B -m pytest",
            "git commit -m \"run pytest.exe\"",
            "git commit -m '\"C:\\Program Files\\Python312\\python.exe\" -m unittest'",
            "echo \"py -3 -m unittest\"",
            "python3 -c \"print('unittest')\"",
        ):
            self.assertFalse(hook._is_native_test_cmd(neg), f"False-positive test cmd: {neg}")


if __name__ == "__main__":
    unittest.main()
