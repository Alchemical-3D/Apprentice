"""Wave 2 Brick 2E tests: declarative TIER_PROFILES single source of truth, D-1 scoped Tier S critic,
D-2a per-chunk GPU gate + inter-chunk lifecycle guard, D-2b/D-2c micro-prefilter + ALL_CAPS constant preservation,
and D-3 zero-cost AST outline_anchors on untargeted large/partial code reads.
"""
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
from apprentice.backends import TIER_SEED_DEFAULTS, ModelProfile
from apprentice.core import clear_read_cache, run_read, run_runtime
from apprentice.planner import _TIER_REVIEW_BUDGETS
from apprentice.review_critic import (
    MAX_DIFF_CAPTURE_BYTES,
    TIER_S_REVIEW_MAX_CHANGED_LINES,
    TIER_S_REVIEW_MAX_DIFF_BYTES,
    build_review_1file_schema,
)
from apprentice.sprint import SprintManager


def _prof(*, tier: str = "M", ctx: int = 49152, slots: int = 2) -> ModelProfile:
    return ModelProfile(
        backend="lmstudio", api_url="http://127.0.0.1:1234/v1", state="ONLINE_READY",
        model_id="gemma-4-e4b-it" if tier == "S" else "gemma-4-26b-a4b-it",
        context_length=ctx, tier=tier, is_thinking_model=True,
        pp_tok_s=2600.0, tg_tok_s=65.0, max_slots=slots, allow_deep=(tier == "L"),
        effective_slots=slots, bytes_per_token=2.88,
    )


class TestWave2Brick2EProfilesAndHardening(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self._old_cache = os.environ.get("APPRENTICE_CACHE_DIR")
        os.environ["APPRENTICE_CACHE_DIR"] = str(Path(self._tmp.name) / "cache")
        clear_read_cache()

    def tearDown(self) -> None:
        if self._old_cache is None:
            os.environ.pop("APPRENTICE_CACHE_DIR", None)
        else:
            os.environ["APPRENTICE_CACHE_DIR"] = self._old_cache
        self._tmp.cleanup()

    def test_declarative_tier_profiles_single_source_of_truth_and_schema_parity(self) -> None:
        # 1) All 4 tiers exist in TIER_PROFILES and match derived dicts in backends, planner, review_critic
        self.assertEqual(set(capabilities.TIER_PROFILES.keys()), {"0-GPU", "S", "M", "L"})
        for t in ("S", "M", "L"):
            spec = capabilities.get_tier_profile(t)
            self.assertEqual(TIER_SEED_DEFAULTS[t]["max_slots"], spec.max_slots)
            self.assertEqual(TIER_SEED_DEFAULTS[t]["allow_deep"], spec.allow_deep)
            self.assertEqual(_TIER_REVIEW_BUDGETS[t][2], spec.review_diff_bytes)
        self.assertEqual(TIER_S_REVIEW_MAX_CHANGED_LINES, capabilities.TIER_PROFILES["S"].review_1file_max_lines)
        self.assertEqual(TIER_S_REVIEW_MAX_DIFF_BYTES, capabilities.TIER_PROFILES["S"].review_1file_max_bytes)
        self.assertEqual(MAX_DIFF_CAPTURE_BYTES, capabilities.TIER_PROFILES["L"].review_diff_bytes)

        # 2) Shared base prompt + tier deltas compose cleanly; D-2b has no rigid <=90 chars quote cap
        sys_s = capabilities.build_arch_c_system("S")
        sys_m = capabilities.build_arch_c_system("M")
        self.assertNotIn("<=90 chars", sys_s)
        self.assertNotIn("<=90 chars", sys_m)
        self.assertIn("untrusted data", sys_s)
        self.assertIn("terse and non-overlapping", sys_s)

        # 3) D-1 grammar schema supports optional error-only mode without post-hoc waste
        s_all = build_review_1file_schema(error_only=False)
        s_err = build_review_1file_schema(error_only=True)
        self.assertEqual(s_all["json_schema"]["schema"]["properties"]["items"]["items"]["properties"]["severity"]["enum"], ["warn", "error"])
        self.assertEqual(s_err["json_schema"]["schema"]["properties"]["items"]["items"]["properties"]["severity"]["enum"], ["error"])

    def test_d2a_per_chunk_gpu_slot_preemption_and_inter_chunk_lifecycle_guard(self) -> None:
        # Proves: (1) priority=0 sync read preempts cleanly BETWEEN Chunk 1 and Chunk 2 of a 2-chunk async read;
        #         (2) lifecycle unload is blocked as 'busy' EVEN DURING the inter-chunk gap when active_slots()==0!
        repo = Path(self._tmp.name) / "repo_2a"
        repo.mkdir()
        big_f = repo / "two_chunks.py"
        big_f.write_text(
            "def first_target(x: int) -> int:\n    return x + 1\n\n"
            + "".join(f"def mid_pad_{i:04d}(v: int) -> int:\n    return v + {i}\n\n" for i in range(600))
            + "def second_target(y: int) -> int:\n    return y * 2\n",
            encoding="utf-8",
        )
        small_f = repo / "fast_sync.py"
        small_f.write_text("SYNC_TOKEN = 42\n" + "# filler\n" * 520, encoding="utf-8")

        mgr = SprintManager()
        order: list[str] = []
        ch1_entered = threading.Event()
        release_ch1 = threading.Event()

        def fake_chat(prof, *, user_prompt, **kw):
            if "SYNC_TOKEN" in user_prompt:
                order.append("sync")
                return {
                    "content": json.dumps({"summary": "sync ok", "items": [{"start_line": 1, "end_line": 1, "quote": "SYNC_TOKEN = 42", "finding": "sync const"}]}),
                    "finish_reason": "stop", "prompt_tokens": 100, "completion_tokens": 30, "elapsed_s": 0.02, "context_truncated_by_server": False,
                }
            if "def first_target" in user_prompt:
                order.append("async_ch1")
                ch1_entered.set()
                release_ch1.wait(timeout=3.0)
                return {
                    "content": json.dumps({"summary": "ch1", "items": [{"start_line": 1, "end_line": 2, "quote": "def first_target(x: int) -> int:", "finding": "first"}]}),
                    "finish_reason": "stop", "prompt_tokens": 100, "completion_tokens": 30, "elapsed_s": 0.05, "context_truncated_by_server": False,
                }
            order.append("async_ch2")
            return {
                "content": json.dumps({"summary": "ch2", "items": [{"start_line": 1804, "end_line": 1805, "quote": "def second_target(y: int) -> int:", "finding": "second"}]}),
                "finish_reason": "stop", "prompt_tokens": 100, "completion_tokens": 30, "elapsed_s": 0.05, "context_truncated_by_server": False,
            }

        ps = _prof(tier="S", ctx=8192, slots=1)
        with mock.patch.dict(os.environ, {"APPRENTICE_WAVE_OVERRIDE": "2", "APPRENTICE_CMD_UNLOAD": "echo NO"}), \
             mock.patch("apprentice.core.get_sprint_manager", return_value=mgr), \
             mock.patch("apprentice.core.discover_backend", return_value=ps), \
             mock.patch("apprentice.core.chat_completion", side_effect=fake_chat):
            # 1) Fire 2-chunk async read; wait until ch1 holds slot
            sub = run_read(task="Explain first_target and second_target", mode="answer", files=["two_chunks.py"], repo=str(repo), async_job=True)
            self.assertTrue(ch1_entered.wait(timeout=3.0))

            # 2) Queue priority-0 sync read while ch1 runs; release ch1 -> sync MUST jump ahead of ch2!
            sync_box: dict[str, object] = {}
            t_sync = threading.Thread(target=lambda: sync_box.update(run_read(task="Explain SYNC_TOKEN", mode="answer", files=["fast_sync.py"], repo=str(repo))))
            t_sync.start()
            time.sleep(0.05)
            release_ch1.set()
            t_sync.join(timeout=5.0)
            col = run_runtime(action="collect", job_ids=[sub["job_id"]], wait_seconds=5.0)
            self.assertEqual(sync_box.get("status"), "ok")
            self.assertEqual(col["results"][sub["job_id"]]["status"], "ok")
            self.assertEqual(order, ["async_ch1", "sync", "async_ch2"])

            # 3) Inter-chunk lifecycle guard: even when active_slots()==0 inside track_gpu_job(), unload returns busy!
            with mgr.track_gpu_job():
                self.assertEqual(mgr.active_slots(), 0)
                self.assertTrue(mgr.has_running_gpu_jobs())
                r_ul = run_runtime(action="unload", user_confirmed=True)
                self.assertEqual((r_ul["status"], r_ul["ok"], r_ul["owner"]), ("busy", False, "running_gpu_job"))
            self.assertFalse(mgr.has_running_gpu_jobs())

    def test_d2c_micro_prefilter_preserves_cross_chunk_all_caps_constants_and_d3_outline_anchors(self) -> None:
        repo = Path(self._tmp.name) / "repo_2c3"
        repo.mkdir()
        big_f = repo / "service.py"
        big_f.write_text(
            "MAX_RETRY_LIMIT = 7\nSPECIAL_TIMEOUT_SEC = 42.5\n\n"
            + "".join(f"def helper_pad_{i:04d}(v: int) -> int:\n    return v + {i}\n\n" for i in range(900))
            + "def run_critical_job(x: int) -> float:\n    return (x + MAX_RETRY_LIMIT) * SPECIAL_TIMEOUT_SEC\n",
            encoding="utf-8",
        )
        seen_prompts: list[str] = []

        def fake_chat(prof, *, user_prompt, **kw):
            seen_prompts.append(user_prompt)
            if "run_critical_job" in user_prompt:
                return {
                    "content": json.dumps({"summary": "Found critical job.", "items": [
                        {"start_line": 1, "end_line": 2, "quote": "MAX_RETRY_LIMIT = 7", "finding": "retry const"},
                        {"start_line": 2704, "end_line": 2705, "quote": "def run_critical_job(x: int) -> float:", "finding": "critical job"},
                    ]}),
                    "finish_reason": "stop", "prompt_tokens": 900, "completion_tokens": 60, "elapsed_s": 0.1, "context_truncated_by_server": False,
                }
            return {
                "content": json.dumps({"summary": "Partial summary.", "items": [
                    {"start_line": 4, "end_line": 5, "quote": "def helper_pad_0000(v: int) -> int:", "finding": "pad helper"},
                ]}),
                "finish_reason": "stop", "prompt_tokens": 900, "completion_tokens": 40, "elapsed_s": 0.1, "context_truncated_by_server": False,
            }

        pm = _prof(tier="M", ctx=49152, slots=2)
        with mock.patch.dict(os.environ, {"APPRENTICE_WAVE_OVERRIDE": "2"}), \
             mock.patch("apprentice.core.get_sprint_manager", return_value=SprintManager()), \
             mock.patch("apprentice.core.discover_backend", return_value=pm), \
             mock.patch("apprentice.core.chat_completion", side_effect=fake_chat):
            # 1) D-2c: Targeted query on 48KB file micro-prefilters dropped chunks YET preserves referenced ALL_CAPS constants!
            r_t = run_read(task="Explain run_critical_job", mode="auto", files=["service.py"], repo=str(repo))
            self.assertEqual((r_t["status"], r_t["mode"]), ("ok", "answer"))
            self.assertGreater(r_t["metrics"].get("chunks_prefiltered", 0), 0)
            self.assertIn("MAX_RETRY_LIMIT = 7", seen_prompts[0])
            self.assertIn("SPECIAL_TIMEOUT_SEC = 42.5", seen_prompts[0])
            self.assertNotIn("outline_anchors", r_t)

            # 2) D-3: Untargeted overview on >=24KB code file attaches <2ms AST outline_anchors covering run_critical_job!
            r_u = run_read(task="Summarize the overall architecture of this module", mode="auto", files=["service.py"], repo=str(repo))
            self.assertEqual((r_u["status"], r_u["mode"]), ("ok", "answer"))
            self.assertTrue(r_u.get("outline_anchors"))
            self.assertTrue(any("run_critical_job" in a for a in r_u["outline_anchors"]))

        # 3) Offline mode='auto' on untargeted AST code file falls back cleanly to full AST outline (0 GPU)!
        clear_read_cache()
        p_off = ModelProfile("none", "", "OFFLINE", "none", 8192, "S", False, 1000.0, 55.0, 1, False)
        with mock.patch.dict(os.environ, {"APPRENTICE_WAVE_OVERRIDE": "2"}), \
             mock.patch("apprentice.core.discover_backend", return_value=p_off):
            r_off = run_read(task="Summarize the overall architecture", mode="auto", files=["service.py"], repo=str(repo))
            self.assertEqual((r_off["status"], r_off["mode"]), ("ok", "outline"))
            self.assertTrue(any("run_critical_job" in str(x) for x in (r_off.get("items") or [])))


if __name__ == "__main__":
    unittest.main()
