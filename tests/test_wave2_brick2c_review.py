"""Wave 2 Brick 2C tests: hardened review.gpu_1file (RV-F), Stage-1 0-GPU Risk-Triage,
+-3L Hunk-Proximity Filter, zero-turn-loss inline cpu_checks, and submit_cpu() 0-GPU async pool.
"""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from apprentice.backends import ModelProfile
from apprentice.core import run_review, run_runtime
from apprentice.sprint import SprintManager
from apprentice.validators import classify_diff_risk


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


def _prof(*, state: str = "ONLINE_READY", tier: str = "M", ctx: int = 49152, vram_regime: str = "full_vram") -> ModelProfile:
    return ModelProfile(
        backend="lmstudio", api_url="http://127.0.0.1:1234/v1", state=state,
        model_id="gemma-4-e4b-it" if tier == "S" else "gemma-4-26b-a4b-it",
        context_length=ctx, tier=tier, is_thinking_model=(tier != "S"),
        pp_tok_s=2800.0, tg_tok_s=90.0, max_slots=1 if tier == "S" else 2,
        allow_deep=(tier == "L"), effective_slots=1 if (tier == "S" or vram_regime == "degraded_offload") else 2,
        vram_regime=vram_regime,
    )


class TestWave2Brick2CReview(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self._old_cache = os.environ.get("APPRENTICE_CACHE_DIR")
        os.environ["APPRENTICE_CACHE_DIR"] = str(Path(self._tmp.name) / "cache")
        self.repo = Path(self._tmp.name) / "repo"
        self.repo.mkdir()
        _git(self.repo, "init")
        lines = [f"def helper_{i:02d}(x: int) -> int:\n    return x + {i}\n\n" for i in range(1, 22)]
        (self.repo / "buggy.py").write_text("".join(lines), encoding="utf-8")
        (self.repo / "other.py").write_text("def untouched(v: int) -> int:\n    return v * 2\n", encoding="utf-8")
        (self.repo / "NOTES.md").write_text("# Notes\n\nInitial doc line.\n", encoding="utf-8")
        (self.repo / "tests").mkdir()
        (self.repo / "tests" / "test_ok.py").write_text(
            "import unittest\n\nclass T(unittest.TestCase):\n    def test_one(self):\n        self.assertEqual(1 + 1, 2)\n",
            encoding="utf-8",
        )
        _git(self.repo, "add", ".")
        _git(self.repo, "commit", "-m", "init")

    def tearDown(self) -> None:
        if self._old_cache is None:
            os.environ.pop("APPRENTICE_CACHE_DIR", None)
        else:
            os.environ["APPRENTICE_CACHE_DIR"] = self._old_cache
        self._tmp.cleanup()

    def _edit_buggy_and_other(self) -> None:
        # Edit line 5 of buggy.py (leaving lines 40+ untouched!) and also dirty other.py
        txt = (self.repo / "buggy.py").read_text(encoding="utf-8")
        txt = txt.replace("return x + 2", "return x / 0  # BUG_SEED", 1)
        (self.repo / "buggy.py").write_text(txt, encoding="utf-8")
        (self.repo / "other.py").write_text("def untouched(v: int) -> int:\n    return v * 3\n", encoding="utf-8")

    def test_stage1_risk_triage_skips_non_code_diffs_with_zero_gpu_probes(self) -> None:
        # 1) Direct unit checks for classify_diff_risk
        self.assertEqual(classify_diff_risk("README.md", ["=== FILE: README.md ===", "3: +hello"])[:2], (False, "doc_only"))
        self.assertEqual(classify_diff_risk("a.py", ["=== FILE: a.py ===", "4: +# only comment"])[:2], (False, "comment_only"))
        self.assertEqual(classify_diff_risk("a.js", ["=== FILE: a.js ===", "4: +// js comment"])[:2], (False, "comment_only"))
        self.assertEqual(classify_diff_risk("a.py", ["=== FILE: a.py ===", "4: +   "])[:2], (False, "whitespace_only"))
        risky, reason, cnt, lns = classify_diff_risk("a.py", ["=== FILE: a.py ===", "# @@ -3,1 +3,1 @@", "-: -return 1", "3: +return 0"])
        self.assertEqual((risky, reason, cnt, lns), (True, "code_or_config", 2, {3}))

        # 2) End-to-end doc-only & comment-only diffs skip GPU with 0 discover_backend calls!
        (self.repo / "NOTES.md").write_text("# Notes\n\nUpdated markdown prose.\n", encoding="utf-8")
        (self.repo / "other.py").write_text("# just a comment\ndef untouched(v: int) -> int:\n    return v * 2\n", encoding="utf-8")
        with mock.patch.dict(os.environ, {"APPRENTICE_WAVE_OVERRIDE": "2"}), \
             mock.patch("apprentice.core.discover_backend") as m_disc, \
             mock.patch("apprentice.core.get_sprint_manager", return_value=SprintManager()):
            r_doc = run_review(repo=str(self.repo), files=["NOTES.md"], focus="gpu")
            self.assertEqual((r_doc["status"], r_doc["all_passed"], r_doc["gpu_review"]["status"]), ("ok", True, "skipped"))
            self.assertEqual(r_doc["gpu_review"]["reason"], "non_code_diff:doc_only")

            r_cmt = run_review(repo=str(self.repo), files=["other.py"], focus="gpu")
            self.assertEqual((r_cmt["status"], r_cmt["gpu_review"]["reason"]), ("ok", "non_code_diff:comment_only"))

            # Async on doc-only registers instant job (0 GPU slots)
            s_doc = run_review(repo=str(self.repo), files=["NOTES.md"], focus="gpu", async_job=True)
            self.assertEqual((s_doc["status"], s_doc["cpu_instant"]), ("submitted", True))
            m_disc.assert_not_called()

    def test_target_file_scoping_hunk_proximity_filter_and_multi_file_wave2_lock(self) -> None:
        self._edit_buggy_and_other()
        mgr = SprintManager()
        # Mock critic emits: 1 valid bug on changed line 5, 1 verified quote on UNTOUCHED line 52 (must drop!), 1 hallucinated quote!
        fake_critic = {
            "content": json.dumps({
                "summary": "Found zero-division regression.",
                "items": [
                    {"start_line": 5, "end_line": 5, "quote": "return x / 0  # BUG_SEED", "finding": "Unconditional ZeroDivisionError", "severity": "error"},
                    {"start_line": 52, "end_line": 53, "quote": "def helper_18(x: int) -> int:", "finding": "Untouched line nitpick", "severity": "warn"},
                    {"start_line": 5, "end_line": 5, "quote": "this line does not exist on disk", "finding": "Hallucinated defect", "severity": "error"},
                ],
            }),
            "finish_reason": "stop", "prompt_tokens": 220, "completion_tokens": 95, "elapsed_s": 0.42, "context_truncated_by_server": False,
        }
        with mock.patch.dict(os.environ, {"APPRENTICE_WAVE_OVERRIDE": "2"}), \
             mock.patch("apprentice.core.get_sprint_manager", return_value=mgr), \
             mock.patch("apprentice.core.discover_backend", return_value=_prof(tier="M")), \
             mock.patch("apprentice.core.chat_completion", return_value=fake_critic) as m_chat:
            # 1) Multi-file dirty tree (buggy.py + other.py): explicit files=["buggy.py"] scopes cleanly and passes!
            r_1f = run_review(repo=str(self.repo), files=["buggy.py"], focus="gpu")
            self.assertEqual((r_1f["status"], r_1f["tier"], r_1f["all_passed"]), ("ok", "M", False))
            self.assertEqual(r_1f["cpu_checks"]["git_diff"]["files"], ["buggy.py"])
            self.assertEqual(len(r_1f["gpu_review"]["findings"]), 1)
            self.assertEqual(r_1f["gpu_review"]["findings"][0]["start_line"], 5)
            self.assertEqual(r_1f["gpu_review"]["dropped_out_of_hunk"], 1)
            self.assertEqual((r_1f["grounding"]["verified_count"], r_1f["grounding"]["flagged_count"]), (2, 1))
            self.assertEqual(m_chat.call_count, 1)

            # 2) Passing 2 files OR omitting files on 2-file dirty tree fails closed wave_disabled WITH inline cpu_checks!
            r_2f = run_review(repo=str(self.repo), files=["buggy.py", "other.py"], focus="gpu")
            self.assertEqual((r_2f["status"], r_2f["required_wave"]), ("wave_disabled", "3A"))
            self.assertIn("cpu_checks", r_2f)
            self.assertTrue(r_2f["cpu_checks"]["ok"])

            r_all = run_review(repo=str(self.repo), focus="gpu")
            self.assertEqual((r_all["status"], r_all["required_wave"]), ("wave_disabled", "3A"))
            self.assertIn("cpu_checks", r_all)
            self.assertEqual(m_chat.call_count, 1)

    def test_zero_turn_loss_inline_cpu_checks_on_tier_s_overflow_offline_degraded_and_scoped_pass(self) -> None:
        self._edit_buggy_and_other()
        mgr = SprintManager()
        with mock.patch.dict(os.environ, {"APPRENTICE_WAVE_OVERRIDE": "2"}), \
             mock.patch("apprentice.core.get_sprint_manager", return_value=mgr):
            # OFFLINE and degraded_offload ALWAYS return handoff_to_cloud WITH inline cpu_checks + diff!
            for bad_prof in (
                _prof(state="OFFLINE", tier="S", ctx=8192),
                _prof(tier="M", vram_regime="degraded_offload"),
            ):
                with mock.patch("apprentice.core.discover_backend", return_value=bad_prof), \
                     mock.patch("apprentice.core.chat_completion") as m_chat:
                    r = run_review(repo=str(self.repo), files=["buggy.py"], focus="gpu")
                    self.assertEqual(r["status"], "handoff_to_cloud")
                    self.assertTrue(r["cpu_checks"]["ok"])
                    self.assertEqual(r["cpu_checks"]["git_diff"]["files"], ["buggy.py"])
                    self.assertTrue(r["cpu_checks"]["git_diff"]["sections"])
                    r_a = run_review(repo=str(self.repo), files=["buggy.py"], focus="gpu", async_job=True)
                    self.assertEqual(r_a["status"], "handoff_to_cloud")
                    self.assertEqual(mgr.list_jobs(), [])
                    m_chat.assert_not_called()

            # Brick 2E (D-1): Tier S review.gpu_1file PASSES within <=80L/<=8KB, and fails closed WITH inline cpu_checks above scope!
            fake_s = {
                "content": json.dumps({
                    "summary": "1 error, 1 warn.",
                    "items": [
                        {"start_line": 5, "end_line": 5, "quote": "return x / 0  # BUG_SEED", "finding": "ZeroDivisionError", "severity": "error"},
                        {"start_line": 5, "end_line": 5, "quote": "return x / 0  # BUG_SEED", "finding": "Minor warn", "severity": "warn"},
                    ],
                }),
                "finish_reason": "stop", "prompt_tokens": 180, "completion_tokens": 60, "elapsed_s": 0.25, "context_truncated_by_server": False,
            }
            with mock.patch("apprentice.core.discover_backend", return_value=_prof(tier="S", ctx=8192)), \
                 mock.patch("apprentice.core.chat_completion", return_value=fake_s):
                r_sb = run_review(repo=str(self.repo), files=["buggy.py"], focus="gpu")
                self.assertEqual((r_sb["status"], r_sb["tier"], len(r_sb["gpu_review"]["findings"])), ("ok", "S", 1))
                self.assertEqual(r_sb["gpu_review"]["dropped_severity"], 1)
            with mock.patch("apprentice.core.discover_backend", return_value=_prof(tier="M", ctx=49152)), \
                 mock.patch("apprentice.core.chat_completion", return_value=fake_s):
                r_me = run_review(repo=str(self.repo), files=["buggy.py"], focus="gpu")
                self.assertEqual((r_me["status"], r_me["tier"], len(r_me["gpu_review"]["findings"])), ("ok", "M", 1))
                self.assertEqual(r_me["gpu_review"]["dropped_severity"], 1)

            # Tier S diff >80 changed lines fails closed with zero-turn-loss inline cpu_checks + 0 GPU calls!
            (self.repo / "buggy.py").write_text("".join(f"def f_{i}(x): return x + {i}\n" for i in range(95)), encoding="utf-8")
            with mock.patch("apprentice.core.discover_backend", return_value=_prof(tier="S", ctx=8192)), \
                 mock.patch("apprentice.core.chat_completion") as m_chat:
                r_big = run_review(repo=str(self.repo), files=["buggy.py"], focus="gpu")
                self.assertEqual(r_big["status"], "handoff_to_cloud")
                self.assertTrue(r_big["cpu_checks"]["ok"])
                self.assertGreater(r_big["changed_lines"], 80)
                m_chat.assert_not_called()

    def test_p4_submit_cpu_runs_tests_concurrently_while_gpu_slot_held_and_async_gpu_critic(self) -> None:
        self._edit_buggy_and_other()
        mgr = SprintManager()
        with mock.patch.dict(os.environ, {"APPRENTICE_WAVE_OVERRIDE": "2"}), \
             mock.patch("apprentice.core.get_sprint_manager", return_value=mgr):
            # 1) Hold the ONLY GPU slot; submit_cpu async review(tests) MUST complete with 0 GPU contention!
            ok_g, _ = mgr.acquire_gpu_batch(priority=0, is_deep=False, timeout_s=2.0, slots=1, max_slots=1)
            self.assertTrue(ok_g)
            try:
                sub_cpu = run_review(repo=str(self.repo), include_git_diff=False, focus="tests:tests/test_ok.py", async_job=True)
                self.assertEqual((sub_cpu["status"], sub_cpu["cpu_async"], sub_cpu["max_slots"]), ("submitted", True, 0))
                col_cpu = run_runtime(action="collect", job_ids=[sub_cpu["job_id"]], wait_seconds=10.0)
                self.assertEqual(col_cpu["completed_count"], 1)
                res_cpu = col_cpu["results"][sub_cpu["job_id"]]
                self.assertEqual((res_cpu["status"], res_cpu["all_passed"], res_cpu["tests"]["ok"]), ("ok", True, True))
                self.assertEqual(mgr.active_slots(), 1)  # GPU slot still undisturbed!
            finally:
                mgr.release_gpu_batch(slots=1, is_deep=False)

            # 2) Async 1-file GPU critic runs non-deadlock via 1-slot FIFO pool and collects cleanly
            fake_clean = {"content": json.dumps({"summary": "Clean.", "items": []}), "finish_reason": "stop", "prompt_tokens": 150, "completion_tokens": 20, "elapsed_s": 0.12, "context_truncated_by_server": False}
            with mock.patch("apprentice.core.discover_backend", return_value=_prof(tier="M")), \
                 mock.patch("apprentice.core.chat_completion", return_value=fake_clean):
                sub_gpu = run_review(repo=str(self.repo), files=["buggy.py"], focus="gpu", async_job=True)
                self.assertEqual((sub_gpu["status"], sub_gpu["max_slots"], sub_gpu["file"]), ("submitted", 1, "buggy.py"))
                col_gpu = run_runtime(action="collect", job_ids=[sub_gpu["job_id"]], wait_seconds=5.0)
                self.assertEqual(col_gpu["completed_count"], 1)
                res_gpu = col_gpu["results"][sub_gpu["job_id"]]
                self.assertEqual((res_gpu["status"], res_gpu["all_passed"], res_gpu["gpu_review"]["findings"]), ("ok", True, []))
                self.assertEqual(mgr.active_slots(), 0)

            # 3) Truncated diff fails closed handoff_to_cloud WITH inline cpu_checks (0 GPU calls!)
            with mock.patch("apprentice.core.capture_git_diff", return_value="diff --git a/buggy.py b/buggy.py\n... [diff truncated at 120000 bytes]"), \
                 mock.patch("apprentice.core.discover_backend") as m_disc:
                r_tr = run_review(repo=str(self.repo), files=["buggy.py"], focus="gpu")
                self.assertEqual(r_tr["status"], "handoff_to_cloud")
                self.assertIn("cpu_checks", r_tr)
                m_disc.assert_not_called()

            # 4) Timeout inside GPU critic releases GPU gate and preserves inline cpu_checks!
            with mock.patch("apprentice.core.discover_backend", return_value=_prof(tier="M")), \
                 mock.patch("apprentice.core.chat_completion", side_effect=RuntimeError("Connection failed: timed out")):
                r_to = run_review(repo=str(self.repo), files=["buggy.py"], focus="gpu")
                self.assertEqual(r_to["status"], "timeout")
                self.assertIn("cpu_checks", r_to)
                self.assertEqual(mgr.active_slots(), 0)

    def test_c2_exact_post_discovery_tier_diff_ceilings_64k_160k_320k(self) -> None:
        from apprentice.review_critic import check_tier_diff_ceiling

        self.assertEqual(check_tier_diff_ceiling("S", 65_536), (True, 65_536))
        self.assertEqual(check_tier_diff_ceiling("S", 65_537), (False, 65_536))
        self.assertEqual(check_tier_diff_ceiling("M", 140_000), (True, 163_840))
        self.assertEqual(check_tier_diff_ceiling("M", 180_000), (False, 163_840))
        self.assertEqual(check_tier_diff_ceiling("L", 250_000), (True, 327_680))
        self.assertEqual(check_tier_diff_ceiling("L", 327_681), (False, 327_680))

        # End-to-end: 180 KB diff hands off on Tier M (>160 KB) WITH inline cpu_checks & 0 GPU calls!
        self._edit_buggy_and_other()
        big_diff = (
            "diff --git a/buggy.py b/buggy.py\n"
            "@@ -1,2 +1,2 @@\n"
            "-def helper_01(x: int) -> int:\n"
            "+def helper_01(x: int) -> int:\n"
            + ("+x = 'a' * 100\n" * 12_500)
        )
        with mock.patch.dict(os.environ, {"APPRENTICE_WAVE_OVERRIDE": "2"}), \
             mock.patch("apprentice.core.capture_git_diff", return_value=big_diff), \
             mock.patch("apprentice.core.discover_backend", return_value=_prof(tier="M", ctx=131072)), \
             mock.patch("apprentice.core.chat_completion") as m_chat:
            r_m = run_review(repo=str(self.repo), files=["buggy.py"], focus="gpu")
            self.assertEqual((r_m["status"], r_m["tier"], r_m["tier_diff_cap"]), ("handoff_to_cloud", "M", 163_840))
            self.assertIn("cpu_checks", r_m)
            m_chat.assert_not_called()

    def test_diff_removed_line_grounding_and_end_line_shrink_clamp(self) -> None:
        # Verifies E4B-exposed root cause: quoting a real removed `-:` diff line + <=4L shrink overshoot grounds deterministically,
        # while a hallucinated quote STILL fails closed!
        self._edit_buggy_and_other()
        fake_rem = {
            "content": json.dumps({
                "summary": "Removed safe return.",
                "items": [
                    {"start_line": 4, "end_line": 5, "quote": "-    return x + 2", "finding": "Removed valid addition", "severity": "error"},
                    {"start_line": 4, "end_line": 5, "quote": "-    never_existed_in_diff()", "finding": "Hallucinated removal", "severity": "error"},
                ],
            }),
            "finish_reason": "stop", "prompt_tokens": 180, "completion_tokens": 70, "elapsed_s": 0.2, "context_truncated_by_server": False,
        }
        with mock.patch.dict(os.environ, {"APPRENTICE_WAVE_OVERRIDE": "2"}), \
             mock.patch("apprentice.core.get_sprint_manager", return_value=SprintManager()), \
             mock.patch("apprentice.core.discover_backend", return_value=_prof(tier="M")), \
             mock.patch("apprentice.core.chat_completion", return_value=fake_rem):
            r = run_review(repo=str(self.repo), files=["buggy.py"], focus="gpu")
            self.assertEqual((r["status"], r["all_passed"]), ("ok", False))
            self.assertEqual(len(r["gpu_review"]["findings"]), 1)
            self.assertEqual(r["gpu_review"]["findings"][0]["verify_note"], "EXACT_DIFF_REMOVED_QUOTE")
            self.assertEqual((r["grounding"]["verified_count"], r["grounding"]["flagged_count"]), (1, 1))


if __name__ == "__main__":
    unittest.main()
