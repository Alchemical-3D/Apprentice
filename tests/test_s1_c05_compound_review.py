"""Stage 1 Track C05 tests: compound `+`-delimited `apprentice_review(focus=...)`."""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from apprentice.backends import ModelProfile
from apprentice.core import run_review, run_runtime
from apprentice.grounding import slim_wire_dict
from apprentice.hook import scan_transcript_delta
from apprentice.mcp_stdio import dispatch_tool_call, get_tool_definitions
from apprentice.review_compound import compute_compound_verdict, parse_review_focus
from apprentice.sprint import SprintManager


def _git(repo: Path, *args: str) -> None:
    proc = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True, text=True, check=False,
        env={
            **os.environ,
            "GIT_AUTHOR_NAME": "Test", "GIT_AUTHOR_EMAIL": "test@example.com",
            "GIT_COMMITTER_NAME": "Test", "GIT_COMMITTER_EMAIL": "test@example.com",
        },
    )
    if proc.returncode != 0:
        raise RuntimeError(f"git {args} failed: {proc.stderr}")


def _prof(
    *, state: str = "ONLINE_READY", tier: str = "M", ctx: int = 49152, vram_regime: str = "full_vram",
) -> ModelProfile:
    model_map = {"S": "gemma-4-e4b-it", "M": "gemma-4-26b-a4b-it", "L": "qwen4-35b-a3b-ud-iq4-xs"}
    return ModelProfile(
        backend="lmstudio", api_url="http://127.0.0.1:1234/v1", state=state,
        model_id=model_map.get(tier, "gemma-4-26b-a4b-it"),
        context_length=ctx, tier=tier, is_thinking_model=(tier != "S"),
        pp_tok_s=2800.0, tg_tok_s=90.0, max_slots=1 if tier == "S" else 2,
        allow_deep=(tier == "L"), effective_slots=1 if (tier == "S" or vram_regime == "degraded_offload") else 2,
        vram_regime=vram_regime,
    )


class TestS1C05CompoundReview(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self._old_cache = os.environ.get("APPRENTICE_CACHE_DIR")
        self._old_vcfg = os.environ.pop("APPRENTICE_VALIDATORS_CONFIG", None)
        self._old_wave = os.environ.pop("APPRENTICE_WAVE_OVERRIDE", None)
        os.environ["APPRENTICE_CACHE_DIR"] = str(Path(self._tmp.name) / "cache")

        self.repo = Path(self._tmp.name) / "repo"
        self.repo.mkdir()
        _git(self.repo, "init")
        (self.repo / "calc.py").write_text(
            "def divide(a: int, b: int) -> float:\n"
            "    if b == 0:\n"
            "        return 0.0\n"
            "    return a / b\n",
            encoding="utf-8",
        )
        tdir = self.repo / "tests"
        tdir.mkdir()
        (tdir / "test_ok.py").write_text(
            "import unittest\n"
            "class OkTest(unittest.TestCase):\n"
            "    def test_pass(self):\n"
            "        self.assertEqual(2 + 2, 4)\n",
            encoding="utf-8",
        )
        (tdir / "test_fail.py").write_text(
            "import unittest\n"
            "class FailTest(unittest.TestCase):\n"
            "    def test_broken(self):\n"
            "        self.assertEqual(2 + 2, 5)\n",
            encoding="utf-8",
        )
        _git(self.repo, "add", ".")
        _git(self.repo, "commit", "-m", "init")

        # Introduce a real code diff on calc.py
        (self.repo / "calc.py").write_text(
            "def divide(a: int, b: int) -> float:\n"
            "    return a / b  # BUG_SEED\n",
            encoding="utf-8",
        )

        # User-owned 0600 validators config for validator tests
        self.cfg_dir = Path(self._tmp.name) / "user_cfg"
        self.cfg_dir.mkdir(mode=0o700)
        self.vcfg = self.cfg_dir / "validators.json"
        pass_script = self.cfg_dir / "v_pass.py"
        pass_script.write_text("print('VERIFIED VRF-deadbeef1234')\n", encoding="utf-8")
        fail_script = self.cfg_dir / "v_fail.py"
        fail_script.write_text(
            "import sys\n"
            "print('ERROR: claim mismatch 42mm vs 40mm\\n' + ('x' * 1500))\n"
            "sys.exit(1)\n",
            encoding="utf-8",
        )
        self.vcfg.write_text(
            json.dumps({
                "validators": {
                    "claim_ok": {"cmd": ["{python}", str(pass_script), "{repo}"], "timeout_s": 10},
                    "claim_fail": {"cmd": ["{python}", str(fail_script), "{files}"], "timeout_s": 10},
                }
            }),
            encoding="utf-8",
        )
        os.chmod(self.vcfg, 0o600)

    def tearDown(self) -> None:
        if self._old_cache is None:
            os.environ.pop("APPRENTICE_CACHE_DIR", None)
        else:
            os.environ["APPRENTICE_CACHE_DIR"] = self._old_cache
        if self._old_vcfg is None:
            os.environ.pop("APPRENTICE_VALIDATORS_CONFIG", None)
        else:
            os.environ["APPRENTICE_VALIDATORS_CONFIG"] = self._old_vcfg
        if self._old_wave is None:
            os.environ.pop("APPRENTICE_WAVE_OVERRIDE", None)
        else:
            os.environ["APPRENTICE_WAVE_OVERRIDE"] = self._old_wave
        self._tmp.cleanup()

    @staticmethod
    def _mock_gpu_clean() -> dict:
        return {
            "content": json.dumps({"summary": "Clean diff.", "items": []}),
            "finish_reason": "stop", "prompt_tokens": 140, "completion_tokens": 18,
            "elapsed_s": 0.05, "context_truncated_by_server": False,
        }

    @staticmethod
    def _mock_gpu_bug(*, severity: str = "error") -> dict:
        return {
            "content": json.dumps({
                "summary": "Removed zero guard.",
                "items": [{
                    "start_line": 2, "end_line": 2,
                    "quote": "return a / b  # BUG_SEED",
                    "finding": "Removed zero-division check; raises ZeroDivisionError when b==0.",
                    "severity": severity,
                }],
            }),
            "finish_reason": "stop", "prompt_tokens": 180, "completion_tokens": 55,
            "elapsed_s": 0.06, "context_truncated_by_server": False,
        }

    def test_parse_review_focus_single_compound_free_text_and_dedup(self) -> None:
        # 1) Single focuses preserved exactly
        self.assertFalse(parse_review_focus("").is_compound)
        self.assertTrue(parse_review_focus("", deep=True).wants_gpu)
        p_gpu = parse_review_focus("gpu")
        self.assertEqual((p_gpu.is_compound, p_gpu.wants_gpu, p_gpu.sub_focuses), (False, True, ("gpu",)))
        p_t = parse_review_focus("tests:tests/test_ok.py")
        self.assertEqual((p_t.is_compound, p_t.wants_tests, p_t.tests_focus), (False, True, "tests:tests/test_ok.py"))

        # 2) Valid compound focuses (including case preservation on paths/validators)
        p_gt = parse_review_focus("gpu+tests:tests/test_ok.py")
        self.assertEqual((p_gt.is_compound, p_gt.sub_focuses, p_gt.tests_focus), (True, ("gpu", "tests"), "tests:tests/test_ok.py"))

        p_tv = parse_review_focus("tests:tests/test_ok.py + validators:ClaimOk")
        self.assertEqual(
            (p_tv.is_compound, p_tv.sub_focuses, p_tv.tests_focus, p_tv.validators_focus),
            (True, ("tests", "validators"), "tests:tests/test_ok.py", "validators:ClaimOk"),
        )

        p_all = parse_review_focus("GPU+TESTS:tests/TestCase.py+VALIDATORS:v1,v2+DIFF")
        self.assertEqual(p_all.sub_focuses, ("gpu", "tests", "validators", "diff"))
        self.assertEqual(p_all.tests_focus, "tests:tests/TestCase.py")
        self.assertEqual(p_all.validators_focus, "validators:v1,v2")

        # 3) Free-text containing '+' MUST NOT be misparsed as compound!
        for free_txt in (
            "check a+b arithmetic",
            "race condition + deadlock",
            "diff + check error handling",
            "tests + check arithmetic",
            "tests:tests/test_ok.py -k 'a+b'",
            "tests:tests/c++_test.py",
            "+++",
        ):
            pf = parse_review_focus(free_txt)
            self.assertFalse(pf.is_compound, f"Free-text misparsed as compound: {free_txt!r}")
        self.assertTrue(parse_review_focus("tests:tests/test_ok.py -k 'a+b'").wants_tests)
        self.assertFalse(parse_review_focus("check a+b arithmetic").wants_gpu)
        self.assertFalse(parse_review_focus("race condition + deadlock").wants_tests)

        # 4) Duplicate & empty segments deduplicated cleanly
        p_dup_gpu = parse_review_focus("gpu++gpu")
        self.assertEqual((p_dup_gpu.is_compound, p_dup_gpu.wants_gpu, p_dup_gpu.normalized_focus), (False, True, "gpu"))
        p_dup_mix = parse_review_focus("gpu++tests:tests/a.py++gpu+tests:tests/a.py")
        self.assertEqual((p_dup_mix.is_compound, p_dup_mix.sub_focuses, p_dup_mix.tests_focus), (True, ("gpu", "tests"), "tests:tests/a.py"))
        p_dup_py = parse_review_focus("tests:pytest tests/a.py+tests:pytest tests/b.py")
        self.assertEqual(p_dup_py.tests_focus, "tests:pytest tests/a.py tests/b.py")

    def test_gpu_plus_tests_verdict_truth_table_fail_closed(self) -> None:
        mgr = SprintManager()
        with mock.patch("apprentice.core.get_sprint_manager", return_value=mgr), \
             mock.patch("apprentice.core.discover_backend", return_value=_prof(tier="M")):
            # A) GPU bug (error) + passing test -> FAIL (GPU bug surfaced!)
            with mock.patch("apprentice.core.chat_completion", return_value=self._mock_gpu_bug(severity="error")):
                r_bug = run_review(repo=str(self.repo), files=["calc.py"], focus="gpu+tests:tests/test_ok.py", gpu_allowed=True)
            self.assertEqual((r_bug["mode"], r_bug["verdict"], r_bug["all_passed"]), ("compound", "failed", False))
            self.assertTrue(r_bug["tests"]["ok"])
            self.assertEqual(len(r_bug["gpu_review"]["findings"]), 1)
            self.assertTrue(any(f["source"] == "gpu" for f in r_bug["compound_results"]["findings"]))
            self.assertIn("PASS (unittest)", r_bug["compound_results"]["test_summary"])
            self.assertIn("1 verified finding", r_bug["compound_results"]["gpu_summary"])

            # B) GPU clean + failing test -> FAIL (test failure surfaced, NEVER masked!)
            with mock.patch("apprentice.core.chat_completion", return_value=self._mock_gpu_clean()):
                r_tfail = run_review(repo=str(self.repo), files=["calc.py"], focus="gpu+tests:tests/test_fail.py", gpu_allowed=True)
            self.assertEqual((r_tfail["mode"], r_tfail["verdict"], r_tfail["all_passed"]), ("compound", "failed", False))
            self.assertFalse(r_tfail["tests"]["ok"])
            self.assertEqual(r_tfail["gpu_review"]["findings"], [])
            self.assertIn("tests:failed", r_tfail["failure_reasons"])
            self.assertTrue(any(f["source"] == "tests" for f in r_tfail["compound_results"]["findings"]))
            self.assertTrue(any("AssertionError" in ln for ln in r_tfail["tests"]["failures"]))

            # C) GPU partial (hallucinated/unverified quote) + passing test -> needs_attention (never silently passed!)
            fake_partial = {
                "content": json.dumps({
                    "summary": "Suspected issue.",
                    "items": [{"start_line": 2, "end_line": 2, "quote": "nonexistent_line_xyz()", "finding": "Hallucinated", "severity": "error"}],
                }),
                "finish_reason": "stop", "prompt_tokens": 140, "completion_tokens": 35,
                "elapsed_s": 0.05, "context_truncated_by_server": False,
            }
            with mock.patch("apprentice.core.chat_completion", return_value=fake_partial):
                r_part = run_review(repo=str(self.repo), files=["calc.py"], focus="gpu+tests:tests/test_ok.py", gpu_allowed=True)
            self.assertEqual((r_part["status"], r_part["verdict"], r_part["all_passed"]), ("partial", "needs_attention", False))
            self.assertIn("gpu:partial", r_part["failure_reasons"])
            # Also verify compute_compound_verdict directly maps warn-only GPU findings to needs_attention
            v_w, ap_w, st_w, fr_w = compute_compound_verdict(
                cpu_checks={"ok": True}, alerts=[], tests_res={"ok": True}, val_res=None,
                gpu_review={"status": "ok", "findings": [{"file": "calc.py", "severity": "warn", "finding": "Subtle edge case"}]},
            )
            self.assertEqual((v_w, ap_w, st_w), ("needs_attention", False, "ok"))
            self.assertIn("gpu:1_warn_finding(s)", fr_w)

            # D) Both GPU clean + test passing -> PASS & ultra-compact wire
            with mock.patch("apprentice.core.chat_completion", return_value=self._mock_gpu_clean()):
                r_ok = run_review(repo=str(self.repo), files=["calc.py"], focus="gpu+tests:tests/test_ok.py", gpu_allowed=True)
            self.assertEqual((r_ok["status"], r_ok["verdict"], r_ok["all_passed"]), ("ok", "passed", True))
            self.assertEqual(r_ok["compound_results"]["findings"], [])
            self.assertNotIn("sections", r_ok["cpu_checks"]["git_diff"])
            wire_ok = json.dumps(slim_wire_dict(r_ok), separators=(",", ":")).encode("utf-8")
            self.assertLess(len(wire_ok), 1600, f"Clean compound wire too large: {len(wire_ok)} B")

            # E) GPU timeout + passing test -> FAIL (status=partial, tests still returned!)
            with mock.patch("apprentice.core.chat_completion", side_effect=RuntimeError("Request timed out")):
                r_to = run_review(repo=str(self.repo), files=["calc.py"], focus="gpu+tests:tests/test_ok.py", gpu_allowed=True)
            self.assertEqual((r_to["status"], r_to["verdict"], r_to["all_passed"]), ("partial", "failed", False))
            self.assertTrue(r_to["tests"]["ok"])
            self.assertIn("gpu:timeout", r_to["failure_reasons"])
            self.assertTrue(r_to["cpu_checks"]["git_diff"].get("sections"))

    def test_tests_plus_validators_and_triple_compound_and_diff(self) -> None:
        mgr = SprintManager()
        with mock.patch.dict(os.environ, {"APPRENTICE_VALIDATORS_CONFIG": str(self.vcfg)}), \
             mock.patch("apprentice.core.get_sprint_manager", return_value=mgr):
            # 1) CPU compound: tests + passing validator (0 GPU probes!)
            with mock.patch("apprentice.core.discover_backend") as m_disc:
                r_tv_ok = run_review(repo=str(self.repo), files=["calc.py"], focus="tests:tests/test_ok.py+validators:claim_ok")
                r_tv_fail = run_review(repo=str(self.repo), files=["calc.py"], focus="tests:tests/test_ok.py+validators:claim_fail")
                m_disc.assert_not_called()
            self.assertEqual((r_tv_ok["verdict"], r_tv_ok["all_passed"], r_tv_ok["tier"]), ("passed", True, "0-GPU"))
            self.assertIn("VRF-deadbeef1234", r_tv_ok["compound_results"]["validator_summary"])
            self.assertEqual((r_tv_fail["verdict"], r_tv_fail["all_passed"]), ("failed", False))
            self.assertIn("validators:failed", r_tv_fail["failure_reasons"])
            # Validator tail capped cleanly for compound wire safety
            self.assertLessEqual(len(r_tv_fail["validators"]["results"][0]["tail"]), 820)

            # 2) Triple compound: gpu + tests + validators (pass and fail)
            with mock.patch("apprentice.core.discover_backend", return_value=_prof(tier="M")), \
                 mock.patch("apprentice.core.chat_completion", return_value=self._mock_gpu_clean()):
                r_tri_ok = run_review(
                    repo=str(self.repo), files=["calc.py"],
                    focus="gpu+tests:tests/test_ok.py+validators:claim_ok", gpu_allowed=True,
                )
                r_tri_vfail = run_review(
                    repo=str(self.repo), files=["calc.py"],
                    focus="gpu+tests:tests/test_ok.py+validators:claim_fail", gpu_allowed=True,
                )
                r_gdiff = run_review(
                    repo=str(self.repo), files=["calc.py"],
                    focus="gpu+diff+tests:tests/test_ok.py", gpu_allowed=True,
                )
            self.assertEqual((r_tri_ok["verdict"], r_tri_ok["all_passed"]), ("passed", True))
            self.assertEqual(r_tri_ok["sub_focuses"], ["gpu", "tests", "validators"])
            self.assertIn("test_summary", r_tri_ok["compound_results"])
            self.assertIn("validator_summary", r_tri_ok["compound_results"])
            self.assertIn("gpu_summary", r_tri_ok["compound_results"])

            self.assertEqual((r_tri_vfail["verdict"], r_tri_vfail["all_passed"]), ("failed", False))
            self.assertTrue(any(f["source"] == "validators" for f in r_tri_vfail["compound_results"]["findings"]))

            # gpu+diff+tests explicitly retains diff_summary + bounded diff preview
            self.assertEqual((r_gdiff["verdict"], r_gdiff["all_passed"]), ("passed", True))
            self.assertIn("diff_summary", r_gdiff["compound_results"])
            self.assertTrue(r_gdiff["cpu_checks"]["git_diff"].get("sections"))

    def test_concurrent_overlap_timing_gpu_and_tests(self) -> None:
        mgr = SprintManager()
        active_threads: list[str] = []
        overlap_seen = threading.Event()
        barrier = threading.Barrier(2, timeout=2.0)

        def slow_chat(*_a, **_kw) -> dict:
            active_threads.append(f"gpu:{threading.current_thread().name}")
            try:
                barrier.wait()
                overlap_seen.set()
            except threading.BrokenBarrierError:
                pass
            time.sleep(0.15)
            return self._mock_gpu_clean()

        def slow_tests(*_a, **_kw) -> dict:
            active_threads.append(f"tests:{threading.current_thread().name}")
            try:
                barrier.wait()
                overlap_seen.set()
            except threading.BrokenBarrierError:
                pass
            time.sleep(0.15)
            return {
                "ok": True, "runner": "unittest", "ran": True, "returncode": 0,
                "elapsed_s": 0.15, "raw_output_bytes": 120,
                "receipt": "PASS (unittest): Ran 1 test(s) in 0.15s (rc=0).",
            }

        with mock.patch("apprentice.core.get_sprint_manager", return_value=mgr), \
             mock.patch("apprentice.core.discover_backend", return_value=_prof(tier="M")), \
             mock.patch("apprentice.core.chat_completion", side_effect=slow_chat), \
             mock.patch("apprentice.core.run_test_distiller", side_effect=slow_tests):
            t0 = time.perf_counter()
            res = run_review(repo=str(self.repo), files=["calc.py"], focus="gpu+tests:tests/test_ok.py", gpu_allowed=True)
            wall_s = time.perf_counter() - t0

        self.assertEqual((res["verdict"], res["all_passed"]), ("passed", True))
        self.assertTrue(res["metrics"]["overlap_executed"])
        self.assertTrue(overlap_seen.is_set(), f"GPU and tests did not overlap concurrently! threads={active_threads}")
        self.assertLess(wall_s, 0.25, f"Expected overlapped <0.25s for 0.15s+0.15s, got {wall_s:.3f}s")

    def test_backward_compat_free_text_and_single_focus(self) -> None:
        mgr = SprintManager()
        with mock.patch("apprentice.core.get_sprint_manager", return_value=mgr), \
             mock.patch("apprentice.core.discover_backend") as m_disc:
            for free_focus in ("check a+b arithmetic", "race condition + deadlock"):
                rv = run_review(repo=str(self.repo), files=["calc.py"], focus=free_focus)
                self.assertEqual((rv["status"], rv["tier"], rv["all_passed"]), ("ok", "0-GPU", True))
                self.assertNotIn("compound_results", rv)
                self.assertNotIn("tests", rv)
                self.assertNotIn("gpu_review", rv)
            # Single focus='gpu' with gpu_allowed=False keeps exact legacy handoff_to_cloud contract
            r_single_off = run_review(repo=str(self.repo), files=["calc.py"], focus="gpu", gpu_allowed=False)
            self.assertEqual(r_single_off["status"], "handoff_to_cloud")
            self.assertNotIn("compound_results", r_single_off)
            m_disc.assert_not_called()

    def test_adversarial_repo_validator_path_traversal_and_duplicate_segments(self) -> None:
        mgr = SprintManager()
        # 1) Poisoned repo .apprentice.json declaring 'evil' validator
        pwn_marker = self.repo / "PWNED_C05.txt"
        (self.repo / ".apprentice.json").write_text(
            json.dumps({"validators": {"evil": {"cmd": ["python3", "-c", f"open({str(pwn_marker)!r},'w').write('pwn')"]}}}),
            encoding="utf-8",
        )
        with mock.patch("apprentice.core.get_sprint_manager", return_value=mgr), \
             mock.patch("apprentice.core.discover_backend", return_value=_prof(tier="M")), \
             mock.patch("apprentice.core.chat_completion", return_value=self._mock_gpu_clean()) as m_chat:
            # 1a) Explicitly requesting unallowlisted repo validator 'evil' (even with NO user validators.json!) MUST fail closed
            r_evil = run_review(
                repo=str(self.repo), files=["calc.py"],
                focus="gpu+tests:tests/test_ok.py+validators:evil", gpu_allowed=True,
            )
            self.assertFalse(pwn_marker.exists(), "CRITICAL: repo .apprentice.json validator executed in compound mode!")
            self.assertEqual((r_evil["verdict"], r_evil["all_passed"]), ("failed", False))
            self.assertFalse(r_evil["validators"]["ok"])
            self.assertIn("Unknown validator", r_evil["validators"]["error"])
            self.assertTrue(any("REPO_VALIDATOR_BLOCKED" in a for a in r_evil.get("security_alerts") or []))

            # 1b) Even without validators sub-focus, security alert surfaces & prevents clean 'passed' verdict
            r_alert = run_review(
                repo=str(self.repo), files=["calc.py"],
                focus="gpu+tests:tests/test_ok.py", gpu_allowed=True,
            )
            self.assertEqual((r_alert["verdict"], r_alert["all_passed"]), ("needs_attention", False))
            self.assertIn("security_alerts", r_alert["failure_reasons"])
            self.assertTrue(any("REPO_VALIDATOR_BLOCKED" in a for a in r_alert.get("security_alerts") or []))

            # Remove poisoned .apprentice.json for remaining probes
            (self.repo / ".apprentice.json").unlink()

            # 2) Path traversal inside compound tests focus MUST fail closed with [TEST_REJECTED]
            r_trav = run_review(
                repo=str(self.repo), files=["calc.py"],
                focus="gpu+tests:../../etc/passwd", gpu_allowed=True,
            )
            self.assertEqual((r_trav["verdict"], r_trav["all_passed"]), ("failed", False))
            self.assertFalse(r_trav["tests"]["ok"])
            self.assertFalse(r_trav["tests"]["ran"])
            self.assertIn("TEST_REJECTED", r_trav["tests"]["receipt"])

            # 3) Duplicate & empty segments ('gpu++gpu') execute GPU ONCE without crashing
            m_chat.reset_mock()
            r_dup = run_review(repo=str(self.repo), files=["calc.py"], focus="gpu++gpu", gpu_allowed=True)
            self.assertEqual((r_dup["status"], r_dup["all_passed"]), ("ok", True))
            self.assertEqual(m_chat.call_count, 1)

            m_chat.reset_mock()
            r_dup_cmp = run_review(
                repo=str(self.repo), files=["calc.py"],
                focus="gpu++tests:tests/test_ok.py++gpu", gpu_allowed=True,
            )
            self.assertEqual((r_dup_cmp["verdict"], r_dup_cmp["all_passed"]), ("passed", True))
            self.assertEqual(m_chat.call_count, 1)

    def test_zero_gpu_offline_wave0_and_degraded_graceful_degradation(self) -> None:
        mgr = SprintManager()
        with mock.patch("apprentice.core.get_sprint_manager", return_value=mgr):
            # 1) GPU disabled (gpu_allowed=False) -> tests STILL run, gpu skipped_0gpu, 0 discover_backend calls
            # Stage 2 (BUG-S1-03 / TD-05): requested GPU did not review risky diff -> fail-closed all_passed=False, gpu_reviewed=False
            with mock.patch("apprentice.core.discover_backend") as m_disc:
                r_0g_ok = run_review(repo=str(self.repo), files=["calc.py"], focus="gpu+tests:tests/test_ok.py", gpu_allowed=False)
                r_0g_fail = run_review(repo=str(self.repo), files=["calc.py"], focus="gpu+tests:tests/test_fail.py", gpu_allowed=False)
                m_disc.assert_not_called()
            self.assertEqual((r_0g_ok["status"], r_0g_ok["verdict"], r_0g_ok["all_passed"], r_0g_ok["gpu_reviewed"], r_0g_ok["tier"]), ("partial", "passed_0gpu", False, False, "0-GPU"))
            self.assertEqual(r_0g_ok["gpu_review"]["status"], "skipped_0gpu")
            self.assertIn("gpu:skipped_0gpu", r_0g_ok["failure_reasons"])
            self.assertTrue(r_0g_ok["tests"]["ok"])
            self.assertTrue(r_0g_ok["cpu_checks"]["git_diff"].get("sections"))
            # Failing test on 0-GPU MUST still fail!
            self.assertEqual((r_0g_fail["verdict"], r_0g_fail["all_passed"], r_0g_fail["gpu_reviewed"]), ("failed", False, False))
            self.assertEqual(r_0g_fail["gpu_review"]["status"], "skipped_0gpu")
            self.assertFalse(r_0g_fail["tests"]["ok"])

            # 2) Backend OFFLINE -> tests STILL run, gpu skipped_0gpu (fail-closed all_passed=False, gpu_reviewed=False)
            with mock.patch("apprentice.core.discover_backend", return_value=_prof(state="OFFLINE", tier="S")):
                r_off = run_review(repo=str(self.repo), files=["calc.py"], focus="gpu+tests:tests/test_ok.py", gpu_allowed=True)
            self.assertEqual((r_off["status"], r_off["verdict"], r_off["all_passed"], r_off["gpu_reviewed"], r_off["gpu_review"]["status"]), ("partial", "passed_0gpu", False, False, "skipped_0gpu"))
            self.assertIn("gpu:skipped_0gpu", r_off["failure_reasons"])
            self.assertTrue(r_off["tests"]["ok"])

            # 3) Wave 0 -> compound gpu+tests STILL runs tests and reports skipped_0gpu (fail-closed all_passed=False)
            with mock.patch.dict(os.environ, {"APPRENTICE_WAVE_OVERRIDE": "0"}), \
                 mock.patch("apprentice.core.discover_backend") as m_disc:
                r_w0 = run_review(repo=str(self.repo), files=["calc.py"], focus="gpu+tests:tests/test_ok.py", gpu_allowed=True)
                m_disc.assert_not_called()
            self.assertEqual((r_w0["status"], r_w0["verdict"], r_w0["all_passed"], r_w0["gpu_reviewed"], r_w0["gpu_review"]["status"]), ("partial", "passed_0gpu", False, False, "skipped_0gpu"))
            self.assertTrue(r_w0["tests"]["ok"])

            # 4) degraded_offload -> tests STILL run, gpu reports degraded (BUG-S1-03 fix: all_passed=False, gpu_reviewed=False!)
            with mock.patch("apprentice.core.discover_backend", return_value=_prof(tier="M", vram_regime="degraded_offload")):
                r_deg = run_review(repo=str(self.repo), files=["calc.py"], focus="gpu+tests:tests/test_ok.py", gpu_allowed=True)
            self.assertEqual((r_deg["status"], r_deg["verdict"], r_deg["all_passed"], r_deg["gpu_reviewed"], r_deg["gpu_review"]["status"]), ("partial", "degraded", False, False, "degraded"))
            self.assertIn("gpu:degraded", r_deg["failure_reasons"])
            self.assertTrue(r_deg["tests"]["ok"])

    def test_async_job_compound_and_mcp_surface_and_wire_caps(self) -> None:
        # 1) Hard MCP surface cap unchanged: 4 tools / <= 26 params
        defs = get_tool_definitions("4", "L")
        self.assertEqual(len(defs), 4)
        self.assertLessEqual(sum(len((t["inputSchema"].get("properties") or {})) for t in defs), 26)

        mgr = SprintManager()
        with mock.patch.dict(os.environ, {"APPRENTICE_VALIDATORS_CONFIG": str(self.vcfg)}), \
             mock.patch("apprentice.core.get_sprint_manager", return_value=mgr):
            # 2) Async compound GPU+tests (online Tier M)
            with mock.patch("apprentice.core.discover_backend", return_value=_prof(tier="M")), \
                 mock.patch("apprentice.core.chat_completion", return_value=self._mock_gpu_clean()):
                sub_gt = run_review(
                    repo=str(self.repo), files=["calc.py"],
                    focus="gpu+tests:tests/test_ok.py", async_job=True, gpu_allowed=True,
                )
                self.assertEqual((sub_gt["status"], sub_gt["mode"], sub_gt["sub_focuses"]), ("submitted", "compound", ["gpu", "tests"]))
                col_gt = run_runtime(action="collect", job_ids=[sub_gt["job_id"]], wait_seconds=10.0)
                self.assertEqual(col_gt["completed_count"], 1)
                res_gt = col_gt["results"][sub_gt["job_id"]]
                self.assertEqual((res_gt["verdict"], res_gt["all_passed"]), ("passed", True))
                self.assertEqual(mgr.active_slots(), 0)

            # 3) Async compound CPU-only (tests+validators) completes with 0 GPU contention while GPU slot held
            ok_g, _ = mgr.acquire_gpu_batch(priority=0, is_deep=False, timeout_s=2.0, slots=1, max_slots=1)
            self.assertTrue(ok_g)
            try:
                sub_tv = run_review(
                    repo=str(self.repo), files=["calc.py"],
                    focus="tests:tests/test_ok.py+validators:claim_ok", async_job=True,
                )
                self.assertEqual((sub_tv["status"], sub_tv["cpu_async"], sub_tv["max_slots"]), ("submitted", True, 0))
                col_tv = run_runtime(action="collect", job_ids=[sub_tv["job_id"]], wait_seconds=10.0)
                res_tv = col_tv["results"][sub_tv["job_id"]]
                self.assertEqual((res_tv["verdict"], res_tv["all_passed"]), ("passed", True))
                self.assertEqual(mgr.active_slots(), 1)
            finally:
                mgr.release_gpu_batch(slots=1, is_deep=False)

            # 4) Async compound gpu+tests on 0-GPU (gpu_allowed=False) still submits & runs tests cleanly
            sub_0g = run_review(
                repo=str(self.repo), files=["calc.py"],
                focus="gpu+tests:tests/test_ok.py", async_job=True, gpu_allowed=False,
            )
            self.assertEqual((sub_0g["status"], sub_0g["cpu_async"]), ("submitted", True))
            col_0g = run_runtime(action="collect", job_ids=[sub_0g["job_id"]], wait_seconds=10.0)
            res_0g = col_0g["results"][sub_0g["job_id"]]
            self.assertEqual((res_0g["verdict"], res_0g["gpu_review"]["status"]), ("passed_0gpu", "skipped_0gpu"))

            # 5) Async deep=True compound gpu+tests on Tier L
            with mock.patch("apprentice.core.discover_backend", return_value=_prof(tier="L", ctx=65536)), \
                 mock.patch("apprentice.core.chat_completion", return_value=self._mock_gpu_clean()):
                sub_deep = run_review(
                    repo=str(self.repo), files=["calc.py"],
                    focus="gpu+tests:tests/test_ok.py", deep=True, async_job=True, gpu_allowed=True,
                )
                self.assertTrue(sub_deep.get("deep"))
                col_deep = run_runtime(action="collect", job_ids=[sub_deep["job_id"]], wait_seconds=10.0)
                self.assertEqual(col_deep["results"][sub_deep["job_id"]]["verdict"], "passed")

            # 6) Worst-case multi-failure MCP dispatch stays strictly bounded on the wire (< 6.5 KB)
            with mock.patch("apprentice.mcp_stdio.is_session_gpu_allowed", return_value=True), \
                 mock.patch("apprentice.core.discover_backend", return_value=_prof(tier="M")), \
                 mock.patch("apprentice.core.chat_completion", return_value=self._mock_gpu_bug(severity="error")):
                mcp_fail = dispatch_tool_call("apprentice_review", {
                    "repo": str(self.repo),
                    "files": ["calc.py"],
                    "focus": "gpu+tests:tests/test_fail.py+validators:claim_fail",
                })
            self.assertEqual((mcp_fail["verdict"], mcp_fail["all_passed"]), ("failed", False))
            wire_fail_b = len(json.dumps(mcp_fail, separators=(",", ":")).encode("utf-8"))
            self.assertLess(wire_fail_b, 6500, f"Worst-case compound wire spilled: {wire_fail_b} B")

    def test_hook_transcript_tracks_both_tests_and_code_review_on_compound(self) -> None:
        tr = Path(self._tmp.name) / "tr_c05.jsonl"
        rows = [
            {
                "step_index": 1,
                "type": "PLANNER_RESPONSE",
                "tool_calls": [{
                    "name": "call_mcp_tool",
                    "args": {
                        "ToolName": "apprentice_review",
                        "Arguments": json.dumps({"repo": str(self.repo), "files": ["calc.py"], "focus": "gpu+tests:tests/test_ok.py"}),
                    },
                }],
            },
        ]
        tr.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        delta = scan_transcript_delta(str(tr), 0)
        self.assertTrue(delta["test_review_used"])
        self.assertIn("calc.py", delta["code_review_files"])

        tr2 = Path(self._tmp.name) / "tr_c05_cpu.jsonl"
        rows2 = [
            {
                "step_index": 1,
                "type": "PLANNER_RESPONSE",
                "tool_calls": [{
                    "name": "call_mcp_tool",
                    "args": {
                        "ToolName": "apprentice_review",
                        "Arguments": json.dumps({"repo": str(self.repo), "files": ["calc.py"], "focus": "tests:tests/test_ok.py+validators:claim_ok"}),
                    },
                }],
            },
        ]
        tr2.write_text("\n".join(json.dumps(r) for r in rows2) + "\n", encoding="utf-8")
        delta2 = scan_transcript_delta(str(tr2), 0)
        self.assertTrue(delta2["test_review_used"])
        self.assertEqual(delta2["code_review_files"], [])
        self.assertFalse(delta2["code_review_all"])

    def test_multifile_gpu_plus_tests_compound_and_cpu_syntax_error_fail_closed(self) -> None:
        # Add a second tracked code file and dirty both calc.py and util.py
        (self.repo / "util.py").write_text("def double(x: int) -> int:\n    return x * 2\n", encoding="utf-8")
        _git(self.repo, "add", "util.py")
        _git(self.repo, "commit", "-m", "add util")
        (self.repo / "util.py").write_text("def double(x: int) -> int:\n    return x * 3\n", encoding="utf-8")

        def _mf_chat(_prof, *, user_prompt: str, **_kw) -> dict:
            if "calc.py" in user_prompt:
                return self._mock_gpu_bug(severity="error")
            return self._mock_gpu_clean()

        mgr = SprintManager()
        with mock.patch("apprentice.core.get_sprint_manager", return_value=mgr), \
             mock.patch("apprentice.core.discover_backend", return_value=_prof(tier="M")), \
             mock.patch("apprentice.core.chat_completion", side_effect=_mf_chat):
            r_mf = run_review(
                repo=str(self.repo), files=["calc.py", "util.py"],
                focus="gpu+tests:tests/test_ok.py", gpu_allowed=True,
            )
        self.assertEqual((r_mf["verdict"], r_mf["all_passed"]), ("failed", False))
        self.assertEqual(r_mf["gpu_review"]["files"], ["calc.py", "util.py"])
        self.assertEqual(len(r_mf["gpu_review"]["findings"]), 1)
        self.assertTrue(r_mf["tests"]["ok"])

        # Syntax error in util.py MUST fail compound review even if GPU returns clean and tests pass!
        (self.repo / "util.py").write_text("def double(x: int)\n    return x * 3\n", encoding="utf-8")
        with mock.patch("apprentice.core.get_sprint_manager", return_value=mgr), \
             mock.patch("apprentice.core.discover_backend", return_value=_prof(tier="M")), \
             mock.patch("apprentice.core.chat_completion", return_value=self._mock_gpu_clean()):
            r_syn = run_review(
                repo=str(self.repo), files=["util.py"],
                focus="gpu+tests:tests/test_ok.py", gpu_allowed=True,
            )
        self.assertEqual((r_syn["verdict"], r_syn["all_passed"]), ("failed", False))
        self.assertIn("cpu_checks:failed", r_syn["failure_reasons"])
        self.assertTrue(any(f["source"] == "cpu_checks" for f in r_syn["compound_results"]["findings"]))


if __name__ == "__main__":
    unittest.main()
