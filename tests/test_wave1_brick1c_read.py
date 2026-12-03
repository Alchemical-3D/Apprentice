"""Wave 1 Brick 1C tests: Strict Wave-1 aperture (V1-V7), Arch-B routing (D1), uniform 4KB floor (D2),
closed-loop prompt/grounding alignment (D3), and GPU gate/timeout/Tier-S/fallback guards (D4)."""
from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import apprentice.capabilities as capabilities
import apprentice.core as core
import apprentice.hook as hook
import apprentice.mcp_stdio as mcp_stdio
from apprentice.backends import ModelProfile
from apprentice.core import clear_read_cache, run_read, run_runtime
from apprentice.grounding import audit_task_term_recall
from apprentice.read_pipeline import _chunk_required_targets
from apprentice.sprint import get_sprint_manager, summarize_goal_metrics
from apprentice.tiers import get_tier_strategy


def _make_prof(
    *, state: str = "ONLINE_READY", tier: str = "M", model_id: str = "gemma-4-26b-a4b-it",
    ctx: int = 49152, vram_regime: str = "full_vram", max_slots: int = 2,
) -> ModelProfile:
    return ModelProfile(
        backend="lmstudio", api_url="http://127.0.0.1:1234/v1", state=state, model_id=model_id,
        context_length=ctx, tier=tier, is_thinking_model=False, pp_tok_s=1600.0, tg_tok_s=90.0,
        max_slots=max_slots, allow_deep=(tier == "L"), effective_slots=1 if vram_regime == "degraded_offload" else max_slots,
        vram_regime=vram_regime,
    )


class TestWave1Brick1CRead(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self._old_cache = os.environ.get("APPRENTICE_CACHE_DIR")
        self._old_wave = os.environ.pop("APPRENTICE_WAVE_OVERRIDE", None)
        os.environ["APPRENTICE_CACHE_DIR"] = str(Path(self._tmp.name) / "cache")
        self.repo = Path(self._tmp.name) / "repo"
        self.repo.mkdir()
        clear_read_cache()

        # Real-shape Python module (~6.0 KB) with referenced constants + functions
        self.mod_py = self.repo / "engine.py"
        lines = [
            'LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})',
            'FORBIDDEN_CAD_EXTENSIONS = frozenset({".step", ".stl", ".3mf"})',
            "",
            "def validate_loopback_url(url: str) -> bool:",
            "    return any(h in url for h in LOOPBACK_HOSTS)",
            "",
            "def is_blocked_cad(ext: str) -> bool:",
            "    return ext.lower() in FORBIDDEN_CAD_EXTENSIONS",
            "",
        ]
        for i in range(130):
            lines.append(f"def helper_step_{i:03d}(x: int) -> int: return x + {i}")
        self.mod_py.write_text("\n".join(lines) + "\n", encoding="utf-8")

        self.small_md = self.repo / "small.md"
        self.small_md.write_text("# Small\nABS or ASA only; never PLA.\n", encoding="utf-8")

        self.other_py = self.repo / "other.py"
        self.other_py.write_text("OTHER = 1\n" + "".join(f"def p_{i}(): return {i}\n" for i in range(220)), encoding="utf-8")

        self.big_log = self.repo / "run.log"
        self.big_log.write_text("INFO ok step\n" * 350 + "ERROR AssertionError: boom at line 99\n", encoding="utf-8")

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

    def test_v1_to_v7_strict_wave1_aperture_and_surface_locks(self) -> None:
        # V1: uniform 4KB floor; legacy dynamic_roi_floor_bytes removed; Wave 3B cutover live (Wave 1 rollback intact)
        self.assertEqual(capabilities.ENABLED_WAVE, "3B")
        self.assertEqual(capabilities.MIN_READ_FLOOR_BYTES, 4096)
        self.assertFalse(hasattr(capabilities, "dynamic_roi_floor_bytes"))

        # V2/V3/V4: Wave 1 advertises strictly 3 tools / 10 params (0 new params vs Wave 0!)
        w1_defs = capabilities.active_tool_definitions("1", "M")
        self.assertEqual([t["name"] for t in w1_defs], ["apprentice_read", "apprentice_review", "apprentice_runtime"])
        self.assertEqual(sum(len(t["inputSchema"]["properties"]) for t in w1_defs), 10)
        by_n = {t["name"]: t for t in w1_defs}
        self.assertNotIn("include_git_diff", by_n["apprentice_read"]["inputSchema"]["properties"])
        self.assertNotIn("profile", by_n["apprentice_runtime"]["inputSchema"]["properties"])
        self.assertEqual(by_n["apprentice_runtime"]["inputSchema"]["properties"]["action"]["enum"], ["status", "on", "off", "0gpu", "calibrate"])
        self.assertNotIn("collect", by_n["apprentice_runtime"]["description"].lower())
        self.assertNotIn("lifecycle", by_n["apprentice_runtime"]["description"].lower())

        # All 12 future Wave 2..4 capabilities hard-locked wave_disabled under Wave 1!
        for op in (
            "read.multi_file_gpu", "read.git_diff", "runtime.lifecycle", "read.async", "review.gpu_1file",
            "runtime.async_pool", "read.tasks", "review.gpu", "draft.bounded", "read.map", "draft.large", "deep",
        ):
            ok, rej = capabilities.check_allowed(op, tier="L", wave="1")
            self.assertFalse(ok, f"{op} leaked into Wave 1")
            self.assertEqual((rej or {}).get("status"), "wave_disabled")

        # V7: Wave 1 hook advertises 1-file sync (NOT 2 slots); Wave 3A advertises 2 slots
        pm = _make_prof(tier="M", max_slots=2)
        self.assertIn("1-file sync", hook._build_routing_hint(pm, wave="1"))
        self.assertNotIn("2 slots", hook._build_routing_hint(pm, wave="1"))
        self.assertIn("2 slots", hook._build_routing_hint(pm, wave="3A"))

        # V6: runtime(calibrate) checks real backend state at Wave 1 (OFFLINE -> handoff_to_cloud)
        with mock.patch.dict(os.environ, {"APPRENTICE_WAVE_OVERRIDE": "1"}):
            with mock.patch("apprentice.core.discover_backend", return_value=_make_prof(state="OFFLINE", tier="S")):
                cal_off = run_runtime(action="calibrate")
                self.assertEqual((cal_off["status"], cal_off["backend_state"]), ("handoff_to_cloud", "OFFLINE"))
            with mock.patch("apprentice.core.discover_backend", return_value=pm), \
                 mock.patch("apprentice.core.calibrate_profile", return_value={"ok": True, "elapsed_s": 0.4}) as m_cal:
                cal_on = run_runtime(action="calibrate")
                self.assertTrue(cal_on["ok"])
                m_cal.assert_called_once()

    def test_d1_arch_b_strict_routing_non_hijack_and_wave1_single_file_lock(self) -> None:
        pm = _make_prof(tier="M")
        fake_llm = {
            "content": json.dumps({
                "summary": "Found loopback hosts and validation.",
                "items": [{"start_line": 1, "end_line": 5, "quote": "def validate_loopback_url(url: str) -> bool:", "finding": "Loopback host set and validator"}],
            }),
            "finish_reason": "stop", "prompt_tokens": 900, "completion_tokens": 60, "elapsed_s": 0.45,
            "saw_thinking": False, "context_truncated_by_server": False,
        }

        with mock.patch.dict(os.environ, {"APPRENTICE_WAVE_OVERRIDE": "1"}):
            # 1) Exact <=4096 B boundary -> 0-GPU slice (0 backend probes!); 4097 B -> Arch-C GPU!
            f4096 = self.repo / "exact_4096.txt"
            f4096.write_bytes(b"A" * 4096)
            f4097 = self.repo / "exact_4097.txt"
            f4097.write_bytes(b"def validate_loopback_url(): pass\n" + b"B" * (4097 - 34))
            with mock.patch("apprentice.core.discover_backend") as m_disc:
                r_4k = run_read(task="Summarize contents", mode="auto", files=["exact_4096.txt"], repo=str(self.repo))
                self.assertEqual((r_4k["status"], r_4k["mode"], r_4k["routed_from"], r_4k["route_reason"]), ("ok", "slice", "auto", "in:<=4kb_pass"))
                m_disc.assert_not_called()

            # 2) All .log unsliced -> 0-GPU sieve; empty task (>4KB) -> 0-GPU outline; small #L -> 0-GPU slice
            with mock.patch("apprentice.core.discover_backend") as m_disc:
                r_log = run_read(task="Triage errors", mode="auto", files=["run.log"], repo=str(self.repo))
                self.assertEqual((r_log["mode"], r_log["route_reason"]), ("sieve", "in:log_ext"))
                r_emp = run_read(task="", mode="auto", files=["engine.py"], repo=str(self.repo))
                self.assertEqual((r_emp["mode"], r_emp["route_reason"]), ("outline", "in:empty_task"))
                r_sl = run_read(task="Read header", mode="auto", files=["engine.py#L1-L8"], repo=str(self.repo))
                self.assertEqual((r_sl["mode"], r_sl["route_reason"]), ("slice", "in:slice_small"))
                r_log_sl = run_read(task="", mode="auto", files=["run.log#L1-L5"], repo=str(self.repo))
                self.assertEqual(r_log_sl["mode"], "slice")
                m_disc.assert_not_called()

            # 3) Adversarial anti-hijack prompts NEVER hijack to outline/extract!
            with mock.patch("apprentice.core.discover_backend", return_value=pm), \
                 mock.patch("apprentice.core.chat_completion", return_value=fake_llm) as m_chat:
                for trap in (
                    "Outline the error-handling flow of validate_loopback_url",
                    "What functions perform loopback validation and CAD checks?",
                    "Extract validate_loopback_url and list any TODO markers",
                ):
                    r = run_read(task=trap, mode="auto", files=["engine.py"], repo=str(self.repo))
                    self.assertEqual((r["status"], r["mode"], r["routed_from"], r["route_reason"]), ("ok", "answer", "auto", "in:arch_c_gpu"))
                self.assertEqual(m_chat.call_count, 3)

            # 4) Explicit modes are honored verbatim (no routed_from)
            with mock.patch("apprentice.core.discover_backend") as m_disc:
                r_ex = run_read(task="validate_loopback_url", mode="extract", files=["engine.py"], repo=str(self.repo))
                self.assertEqual(r_ex["mode"], "extract")
                self.assertNotIn("routed_from", r_ex)
                m_disc.assert_not_called()

            # 5) Multi-file GPU in Wave 1 is hard-locked wave_disabled with 0 backend probes!
            with mock.patch("apprentice.core.discover_backend") as m_disc:
                r_mf = run_read(task="Compare both files", mode="auto", files=["engine.py", "other.py"], repo=str(self.repo))
                self.assertEqual((r_mf["status"], r_mf["capability"], r_mf["required_wave"]), ("wave_disabled", "read.multi_file_gpu", "3A"))
                r_mf_exp = run_read(task="Compare both files", mode="answer", files=["engine.py", "other.py"], repo=str(self.repo))
                self.assertEqual((r_mf_exp["status"], r_mf_exp["capability"]), ("wave_disabled", "read.multi_file_gpu"))
                m_disc.assert_not_called()

            # 6) Wave 1 blocks include_git_diff=True, async_job=True, tasks=[...], deep=True, runtime lifecycle
            self.assertEqual(run_read(task="q", mode="auto", files=["engine.py"], repo=str(self.repo), include_git_diff=True)["status"], "wave_disabled")
            self.assertEqual(run_read(task="q", mode="auto", files=["engine.py"], repo=str(self.repo), async_job=True)["status"], "wave_disabled")
            self.assertEqual(run_read(tasks=[{"task": "q", "files": ["engine.py"]}], repo=str(self.repo))["status"], "wave_disabled")
            self.assertEqual(run_read(task="q", mode="answer", files=["engine.py"], repo=str(self.repo), deep=True)["status"], "wave_disabled")
            self.assertEqual(run_runtime(action="start", user_confirmed=True)["status"], "wave_disabled")

            # 7) Binary .py slice fails closed without crashing
            bad_py = self.repo / "corrupt.py"
            bad_py.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00\xff" * 2500)
            r_bin = run_read(task="read", mode="auto", files=["corrupt.py#L1-L5"], repo=str(self.repo))
            self.assertEqual(r_bin["status"], "handoff_to_cloud")
            self.assertIn("[BINARY_FILE]", r_bin["reason"])

    def test_d3_closed_loop_prompt_schema_compact_budget_and_recall_fixes(self) -> None:
        # 1) Tier M Arch-C system prompt enforces all 4 closed-loop rules
        arch_c_sys = get_tier_strategy("M").build_arch_c_system()
        self.assertIn("Required target", arch_c_sys)
        self.assertIn("module constants/enums", arch_c_sys)
        self.assertIn("# [in: ...]", arch_c_sys)
        self.assertIn("items: []", arch_c_sys)

        # 2) 1-file schema omits `file`; multi-file uses per-chunk enum
        strat_m = get_tier_strategy("M")
        s1 = strat_m.build_arch_c_schema(["engine.py"])["json_schema"]["schema"]["properties"]["items"]["items"]
        self.assertNotIn("file", s1["properties"])
        s2 = strat_m.build_arch_c_schema(["a.py", "b.py"])["json_schema"]["schema"]["properties"]["items"]["items"]
        self.assertEqual(s2["properties"]["file"]["enum"], ["a.py", "b.py"])

        # 3) _chunk_required_targets filters strictly to explicit terms present in chunk
        req = _chunk_required_targets(
            "Check validate_loopback_url, CAD, and missing_sym_xyz in engine.py",
            "1: FORBIDDEN_CAD_EXTENSIONS = {'.step'}\n4: def validate_loopback_url(url): pass",
            ["engine.py"],
        )
        self.assertIn("validate_loopback_url", req)
        self.assertIn("CAD", req)
        self.assertNotIn("missing_sym_xyz", req)
        self.assertNotIn("engine.py", req)

        # 4) Singular/plural O-rings & ALL-CAPS CAD acronym inside FORBIDDEN_CAD_EXTENSIONS -> 0 false misses
        missed_cad = audit_task_term_recall(
            "Check CAD extensions and O-rings",
            [{"file": "spec.txt", "start_line": 1, "end_line": 2}],
            indexed_files={"spec.txt": ["FORBIDDEN_CAD_EXTENSIONS = {'.step'}", "O-Ring 9x2 seal", "Note about CAD and O-rings"]},
        )
        self.assertEqual(missed_cad, [])

        # 5) End-to-end Wave 1 answer: stamps file, sends Required targets, uses compact 4-8KB budget, preserves GPU grounding on wire!
        pm = _make_prof(tier="M")
        captured: dict[str, str] = {}

        def _fake_chat(_prof, *, system_prompt, user_prompt, max_tokens, response_format, **_kw):
            captured["sys"] = system_prompt
            captured["user"] = user_prompt
            captured["max_tokens"] = str(max_tokens)
            captured["schema_name"] = response_format["json_schema"]["name"]
            return {
                "content": json.dumps({
                    "summary": "Located loopback and CAD guards.",
                    "items": [
                        {"start_line": 1, "end_line": 2, "quote": 'LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})', "finding": "Allowed hosts and blocked CAD constants"},
                        {"start_line": 4, "end_line": 8, "quote": "def validate_loopback_url(url: str) -> bool:", "finding": "Loopback and CAD validators"},
                    ],
                }),
                "finish_reason": "stop", "prompt_tokens": 1100, "completion_tokens": 90, "elapsed_s": 0.6,
                "saw_thinking": False, "context_truncated_by_server": False,
            }

        with mock.patch.dict(os.environ, {"APPRENTICE_WAVE_OVERRIDE": "1"}), \
             mock.patch("apprentice.core.discover_backend", return_value=pm), \
             mock.patch("apprentice.core.chat_completion", side_effect=_fake_chat):
            res = run_read(task="Summarize validate_loopback_url and CAD extensions", mode="answer", files=["engine.py"], repo=str(self.repo))
            self.assertEqual((res["status"], res["mode"], res["coverage"], res["file"]), ("ok", "answer", "complete", "engine.py"))
            self.assertEqual((res["grounding"]["verified_count"], res["grounding"]["flagged_count"]), (2, 0))
            self.assertIn("Cover ALL topics/questions in Task present in this chunk (including:", captured["user"])
            self.assertIn("validate_loopback_url", captured["user"])
            self.assertEqual(captured["schema_name"], "arch_c_spans_1file")
            self.assertEqual(captured["max_tokens"], "1536")
            # Wire slimming preserves GPU grounding & verbatim blocks
            slim = mcp_stdio._slim_wire_dict(res)
            self.assertIn("grounding", slim)
            self.assertEqual(len(slim["blocks"]), 1)  # L1-2 and L4-8 merged (gap <= 4L)!

            # Repeat call hits cache (0 extra chat_completion calls)
            res2 = run_read(task="Summarize validate_loopback_url and CAD extensions", mode="answer", files=["engine.py"], repo=str(self.repo))
            self.assertTrue(res2.get("cached"))

    def test_d4_offline_unloaded_degraded_and_cache_isolation(self) -> None:
        pm = _make_prof(tier="M")
        fake_llm = {
            "content": json.dumps({
                "summary": "GPU verified.",
                "items": [{"start_line": 4, "end_line": 5, "quote": "def validate_loopback_url(url: str) -> bool:", "finding": "Validator"}],
            }),
            "finish_reason": "stop", "prompt_tokens": 800, "completion_tokens": 50, "elapsed_s": 0.4,
            "saw_thinking": False, "context_truncated_by_server": False,
        }
        with mock.patch.dict(os.environ, {"APPRENTICE_WAVE_OVERRIDE": "1"}):
            # 1) OFFLINE: mode='auto' falls back loudly to 0-GPU extract; explicit mode='answer' returns handoff_to_cloud
            off_prof = _make_prof(state="OFFLINE", tier="S")
            with mock.patch("apprentice.core.discover_backend", return_value=off_prof):
                r_auto_off = run_read(task="Summarize validate_loopback_url", mode="auto", files=["engine.py"], repo=str(self.repo))
                self.assertEqual((r_auto_off["status"], r_auto_off["mode"], r_auto_off["routed_from"], r_auto_off["fallback_from"]), ("ok", "extract", "auto", "answer"))
                self.assertEqual((r_auto_off["route_reason"], r_auto_off["backend_state"]), ("fallback_backend_offline", "OFFLINE"))

                r_ans_off = run_read(task="Summarize validate_loopback_url", mode="answer", files=["engine.py"], repo=str(self.repo))
                self.assertEqual((r_ans_off["status"], r_ans_off["backend_state"]), ("handoff_to_cloud", "OFFLINE"))

            # 2) Coming ONLINE_READY must NOT hit the stale OFFLINE fallback cache!
            with mock.patch("apprentice.core.discover_backend", return_value=pm), \
                 mock.patch("apprentice.core.chat_completion", return_value=fake_llm) as m_chat:
                r_online = run_read(task="Summarize validate_loopback_url", mode="auto", files=["engine.py"], repo=str(self.repo))
                self.assertEqual((r_online["status"], r_online["mode"]), ("ok", "answer"))
                self.assertFalse(r_online.get("cached", False))
                self.assertEqual(m_chat.call_count, 1)

            # 3) degraded_offload: mode='auto' auto-demotes to 0-GPU extract; explicit mode='answer' returns handoff_to_cloud
            deg_prof = _make_prof(state="ONLINE_READY", tier="M", vram_regime="degraded_offload")
            with mock.patch("apprentice.core.discover_backend", return_value=deg_prof):
                r_auto_deg = run_read(task="Summarize is_blocked_cad", mode="auto", files=["engine.py"], repo=str(self.repo))
                self.assertEqual((r_auto_deg["mode"], r_auto_deg["route_reason"], r_auto_deg["vram_regime"]), ("extract", "fallback_degraded_offload", "degraded_offload"))
                r_ans_deg = run_read(task="Summarize is_blocked_cad", mode="answer", files=["engine.py"], repo=str(self.repo))
                self.assertEqual((r_ans_deg["status"], r_ans_deg["vram_regime"]), ("handoff_to_cloud", "degraded_offload"))

    def test_d4_tier_s_1chunk_cap_gpu_gate_busy_and_exception_release(self) -> None:
        ps = _make_prof(tier="S", model_id="qwen3-4b", ctx=8192, max_slots=1)
        huge_py = self.repo / "huge.py"
        huge_py.write_text("".join(f"def fn_{i:04d}(x: int) -> int:\n    return x + {i}\n\n" for i in range(1800)), encoding="utf-8")

        with mock.patch.dict(os.environ, {"APPRENTICE_WAVE_OVERRIDE": "1"}):
            # 1a) Tier S untargeted >2-chunk explicit answer returns handoff_to_cloud BEFORE any GPU call!
            with mock.patch("apprentice.core.discover_backend", return_value=ps), \
                 mock.patch("apprentice.core.chat_completion") as m_chat:
                r_big = run_read(task="Summarize the overall architecture", mode="answer", files=["huge.py"], repo=str(self.repo))
                self.assertEqual((r_big["status"], r_big["tier"], r_big["max_chunks"]), ("handoff_to_cloud", "S", 2))
                self.assertGreater(r_big["chunks_needed"], 2)
                m_chat.assert_not_called()

            # 1b) Tier S targeted >3 post-prefilter chunks returns handoff_to_cloud (cap=3) BEFORE any GPU call!
            with mock.patch("apprentice.core.discover_backend", return_value=ps), \
                 mock.patch("apprentice.core.chat_completion") as m_chat:
                r_big3 = run_read(task="Summarize fn_0001, fn_0450, fn_0900, and fn_1799", mode="answer", files=["huge.py"], repo=str(self.repo))
                self.assertEqual((r_big3["status"], r_big3["tier"], r_big3["max_chunks"]), ("handoff_to_cloud", "S", 3))
                self.assertGreater(r_big3["chunks_needed"], 3)
                m_chat.assert_not_called()

            # 2) Contended GPU gate returns busy + records error telemetry
            mgr = get_sprint_manager()
            with mock.patch("apprentice.core.discover_backend", return_value=ps), \
                 mock.patch.object(mgr, "acquire_gpu_batch", return_value=(False, "external_process")):
                r_busy = run_read(task="Check validate_loopback_url", mode="answer", files=["engine.py"], repo=str(self.repo))
                self.assertEqual((r_busy["status"], r_busy["owner"]), ("busy", "external_process"))
                self.assertGreaterEqual(summarize_goal_metrics()["error_calls"], 1)

            # 3) Unexpected exception inside chat_completion releases gpu_gate.lock cleanly!
            with mock.patch("apprentice.core.discover_backend", return_value=ps), \
                 mock.patch("apprentice.core.chat_completion", side_effect=ZeroDivisionError("boom")):
                with self.assertRaises(ZeroDivisionError):
                    run_read(task="Check validate_loopback_url", mode="answer", files=["engine.py"], repo=str(self.repo))
                self.assertEqual(mgr.active_slots(), 0)

    def test_d4_timeout_backoff_server_trunc_and_partial_no_cache(self) -> None:
        pm = _make_prof(tier="M", ctx=8192)  # Forces multi-chunk on huge_py
        huge_py = self.repo / "multi.py"
        huge_py.write_text(
            "def first_target(x: int) -> int:\n    return x * 2\n\n"
            + "".join(f"def pad_fn_{i:04d}(v: int) -> int:\n    return v + {i}\n\n" for i in range(900)),
            encoding="utf-8",
        )
        call_n = {"n": 0}

        def _chunk1_ok_chunk2_timeout(_prof, **_kw):
            call_n["n"] += 1
            if call_n["n"] == 1:
                return {
                    "content": json.dumps({"summary": "Chunk 1 hit", "items": [{"start_line": 1, "end_line": 2, "quote": "def first_target(x: int) -> int:", "finding": "First target"}]}),
                    "finish_reason": "stop", "prompt_tokens": 3000, "completion_tokens": 50, "elapsed_s": 1.2,
                    "saw_thinking": False, "context_truncated_by_server": False,
                }
            raise RuntimeError("Connection failed: timed out")

        with mock.patch.dict(os.environ, {"APPRENTICE_WAVE_OVERRIDE": "1"}):
            # 1) Chunk 2 timeout on whole-file multi-chunk read calls record_profile_timeout(), preserves chunk 1 as partial, and does NOT cache!
            with mock.patch("apprentice.core.discover_backend", return_value=pm), \
                 mock.patch("apprentice.core.chat_completion", side_effect=_chunk1_ok_chunk2_timeout), \
                 mock.patch("apprentice.core.record_profile_timeout") as m_to:
                r_part = run_read(task="Summarize all helper functions in this file", mode="answer", files=["multi.py"], repo=str(self.repo))
                self.assertEqual((r_part["status"], r_part["coverage"]), ("partial", "partial"))
                self.assertIn("chunks_failed", r_part["partial_reasons"])
                self.assertEqual(len(r_part["blocks"]), 1)
                self.assertGreaterEqual(m_to.call_count, 1)

            # Retry MUST NOT return cached partial fault
            with mock.patch("apprentice.core.discover_backend", return_value=pm), \
                 mock.patch("apprentice.core.chat_completion", side_effect=RuntimeError("timed out")) as m_fail:
                r_to = run_read(task="Summarize all helper functions in this file", mode="answer", files=["multi.py"], repo=str(self.repo))
                self.assertEqual(r_to["status"], "timeout")
                self.assertGreaterEqual(m_fail.call_count, 1)

            # 2) Server silent context truncation forces partial & no-cache!
            trunc_llm = {
                "content": json.dumps({"summary": "Truncated", "items": [{"start_line": 4, "end_line": 5, "quote": "def validate_loopback_url(url: str) -> bool:", "finding": "Validator"}]}),
                "finish_reason": "stop", "prompt_tokens": 500, "completion_tokens": 40, "elapsed_s": 0.4,
                "saw_thinking": False, "context_truncated_by_server": True,
            }
            with mock.patch("apprentice.core.discover_backend", return_value=_make_prof(tier="M")), \
                 mock.patch("apprentice.core.chat_completion", return_value=trunc_llm):
                r_tr = run_read(task="Check validate_loopback_url", mode="answer", files=["engine.py"], repo=str(self.repo))
                self.assertEqual((r_tr["status"], r_tr["coverage"]), ("partial", "partial"))
                self.assertIn("chunks_failed", r_tr["partial_reasons"])

            # 3) Truncated JSON output salvages valid items while staying fail-closed partial!
            cut_llm = {
                "content": '{"summary":"Cut","items":[{"start_line":4,"end_line":5,"quote":"def validate_loopback_url(url: str) -> bool:","finding":"Validator"},{"start_line":7,"quote":"broken',
                "finish_reason": "length", "prompt_tokens": 800, "completion_tokens": 1536, "elapsed_s": 1.5,
                "saw_thinking": False, "context_truncated_by_server": False,
            }
            with mock.patch("apprentice.core.discover_backend", return_value=_make_prof(tier="M")), \
                 mock.patch("apprentice.core.chat_completion", return_value=cut_llm):
                r_cut = run_read(task="Check validate_loopback_url", mode="answer", files=["engine.py"], repo=str(self.repo))
                self.assertEqual((r_cut["status"], r_cut["coverage"]), ("partial", "partial"))
                self.assertIn("unparsed_model_output", r_cut["partial_reasons"])
                self.assertEqual(len(r_cut["blocks"]), 1)


if __name__ == "__main__":
    unittest.main()
