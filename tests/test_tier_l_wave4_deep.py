"""Milestone 1 regression, sandbox & concurrency stress tests for Wave 4 Tier L split-mode deep=True."""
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

from apprentice import backends, core
from apprentice.sprint import SprintManager
from apprentice.tiers import get_tier_profile


def _make_profile(tier: str = "L", *, ctx: int = 65536, vram_regime: str = "full_vram", state: str = "ONLINE_READY") -> backends.ModelProfile:
    spec = get_tier_profile(tier)
    return backends.ModelProfile(
        backend="llamacpp",
        api_url="http://127.0.0.1:8080/v1",
        state=state,
        model_id=("qwen4-35b-a3b-ud-iq4-xs" if tier == "L" else f"mock-{tier.lower()}"),
        context_length=ctx,
        tier=tier,
        is_thinking_model=(tier == "L"),
        pp_tok_s=spec.pp_seed,
        tg_tok_s=spec.tg_seed,
        max_slots=min(2, max(1, spec.max_slots)) if tier != "0-GPU" else 0,
        allow_deep=spec.allow_deep,
        vram_regime=vram_regime,
        reasoning_off_value="none",
        kv_is_unified=True,
    )


def _init_git_repo(root: Path, files: dict[str, str]) -> Path:
    for rel, content in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    subprocess.run(["git", "config", "user.email", "t@local"], cwd=root, check=True)
    subprocess.run(["git", "config", "user.name", "t"], cwd=root, check=True)
    subprocess.run(["git", "add", "."], cwd=root, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=root, check=True)
    return root


class TestWave4DeepMode(unittest.TestCase):
    def setUp(self) -> None:
        self._cache_td = tempfile.TemporaryDirectory()
        self._old_cache = os.environ.get("APPRENTICE_CACHE_DIR")
        os.environ["APPRENTICE_CACHE_DIR"] = self._cache_td.name
        core.clear_read_cache()

    def tearDown(self) -> None:
        if self._old_cache is None:
            os.environ.pop("APPRENTICE_CACHE_DIR", None)
        else:
            os.environ["APPRENTICE_CACHE_DIR"] = self._old_cache
        self._cache_td.cleanup()

    def test_01_wave_and_sync_fail_closed_gates(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            f = repo / "mod.py"
            f.write_text("def foo():\n    return 1\n", encoding="utf-8")

            # Before Wave 4 -> wave_disabled with 0 probes
            with mock.patch.dict(os.environ, {"APPRENTICE_WAVE_OVERRIDE": "3B"}):
                with mock.patch.object(core, "discover_backend", side_effect=AssertionError("should not probe")):
                    r_rd = core.run_read(task="check foo", mode="auto", files=["mod.py"], repo=str(repo), deep=True, async_job=True, gpu_allowed=True)
                    r_rv = core.run_review(repo=str(repo), files=["mod.py"], focus="gpu", deep=True, async_job=True, gpu_allowed=True)
            self.assertEqual(r_rd["status"], "wave_disabled")
            self.assertEqual(r_rv["status"], "wave_disabled")

            # Wave 4 sync deep=True -> hard async_required fail-closed (Option 2A), 0 probes
            with mock.patch.dict(os.environ, {"APPRENTICE_WAVE_OVERRIDE": "4"}):
                with mock.patch.object(core, "discover_backend", side_effect=AssertionError("should not probe")):
                    r_rd_sync = core.run_read(task="check foo", mode="auto", files=["mod.py"], repo=str(repo), deep=True, async_job=False, gpu_allowed=True)
                    r_rv_sync = core.run_review(repo=str(repo), files=["mod.py"], focus="gpu", deep=True, async_job=False, gpu_allowed=True)
                    r_rd_tasks = core.run_read(tasks=[{"task": "x", "files": ["mod.py"]}], repo=str(repo), deep=True, async_job=True, gpu_allowed=True)
                    r_rd_0gpu = core.run_read(task="foo", mode="extract", files=["mod.py"], repo=str(repo), deep=True, async_job=True, gpu_allowed=True)
                    r_rv_cpu = core.run_review(repo=str(repo), files=["mod.py"], focus="tests:mod.py", deep=True, async_job=True, gpu_allowed=True)
            self.assertEqual(r_rd_sync["status"], "async_required")
            self.assertEqual(r_rv_sync["status"], "async_required")
            self.assertEqual(r_rd_tasks["status"], "invalid_request")
            self.assertEqual(r_rd_0gpu["status"], "invalid_request")
            self.assertEqual(r_rv_cpu["status"], "invalid_request")

    def test_02_non_tier_l_and_degraded_rejected_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = _init_git_repo(Path(td), {"mod.py": "def f(x):\n    return x\n" * 60})
            (repo / "mod.py").write_text("def f(x):\n    return x + 1\n" * 60, encoding="utf-8")

            with mock.patch.dict(os.environ, {"APPRENTICE_WAVE_OVERRIDE": "4"}):
                for tier, vram in (("S", "full_vram"), ("M", "full_vram"), ("L", "degraded_offload")):
                    prof = _make_profile(tier, ctx=(16384 if tier == "S" else 32768 if tier == "M" else 65536), vram_regime=vram)
                    with mock.patch.object(core, "discover_backend", return_value=prof):
                        r_rd = core.run_read(task="trace f", mode="auto", files=["mod.py"], repo=str(repo), deep=True, async_job=True, gpu_allowed=True)
                        r_rv = core.run_review(repo=str(repo), files=["mod.py"], focus="gpu", deep=True, async_job=True, gpu_allowed=True)
                    self.assertEqual(r_rd["status"], "handoff_to_cloud", f"read failed for {tier}/{vram}: {r_rd}")
                    self.assertEqual(r_rd.get("capability"), "deep")
                    self.assertEqual(r_rv["status"], "handoff_to_cloud", f"review failed for {tier}/{vram}: {r_rv}")
                    self.assertEqual(r_rv.get("capability"), "deep")

                # gpu_allowed=False (0gpu / fast host) must also report capability='deep' on both read and review
                with mock.patch.object(core, "discover_backend", side_effect=AssertionError("should not probe when gpu_allowed=False")):
                    r_rd_off = core.run_read(task="trace f", mode="auto", files=["mod.py"], repo=str(repo), deep=True, async_job=True, gpu_allowed=False)
                    r_rv_off = core.run_review(repo=str(repo), files=["mod.py"], focus="gpu", deep=True, async_job=True, gpu_allowed=False)
                self.assertEqual((r_rd_off["status"], r_rd_off.get("capability")), ("handoff_to_cloud", "deep"))
                self.assertEqual((r_rv_off["status"], r_rv_off.get("capability")), ("handoff_to_cloud", "deep"))

    def test_03_deep_read_and_review_end_to_end_and_cache_isolation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            src_orig = "def acquire_lock(lk, busy):\n    lk.acquire()\n    lk.release()\n    return True\n"
            src_bug = "def acquire_lock(lk, busy):\n    lk.acquire()\n    if busy:\n        return False\n    lk.release()\n    return True\n"
            repo = _init_git_repo(Path(td), {"lock_mod.py": src_orig})
            (repo / "lock_mod.py").write_text(src_bug, encoding="utf-8")

            prof_l = _make_profile("L", ctx=65536)
            captured_calls: list[dict] = []

            def fake_chat(profile, *, system_prompt, user_prompt, max_tokens, deep=False, temperature=0.1, timeout_s=120.0, workers=1, workers_fn=None, response_format=None):
                captured_calls.append({
                    "deep": deep, "max_tokens": max_tokens, "timeout_s": timeout_s,
                    "workers": workers, "has_schema": response_format is not None,
                })
                if "single-file git diff" in user_prompt:
                    payload = {"items": [{"start_line": 4, "end_line": 4, "quote": "        return False", "finding": "Returns without releasing lock", "severity": "error"}]}
                else:
                    payload = {"items": [{"start_line": 1, "end_line": 6, "quote": "def acquire_lock(lk, busy):", "finding": "Lock leak on busy branch" if deep else "acquire_lock function"}]}
                return {
                    "content": json.dumps(payload), "finish_reason": "stop", "prompt_tokens": 220,
                    "completion_tokens": 90, "elapsed_s": 0.05, "saw_thinking": deep,
                    "context_truncated_by_server": False, "obs_pp_direct": 1200.0, "obs_tg_direct": 95.0,
                }

            with mock.patch.dict(os.environ, {"APPRENTICE_WAVE_OVERRIDE": "4"}):
                with mock.patch.object(core, "discover_backend", return_value=prof_l), \
                     mock.patch.object(core, "chat_completion", side_effect=fake_chat):
                    # 1. Deep async read (even on small <4KB file!)
                    sub_rd = core.run_read(task="find lock leak in acquire_lock", mode="auto", files=["lock_mod.py"], repo=str(repo), deep=True, async_job=True, gpu_allowed=True)
                    self.assertEqual(sub_rd["status"], "submitted")
                    self.assertTrue(sub_rd.get("deep"))
                    col_rd = core.run_runtime(action="collect", job_ids=[sub_rd["job_id"]], wait_seconds=10.0)
                    res_rd = col_rd["results"][sub_rd["job_id"]]
                    self.assertEqual(res_rd["status"], "ok")
                    self.assertTrue(res_rd["metrics"].get("deep"))

                    # 2. Fast read on same file/task must NOT receive deep cache hit
                    res_fast = core.run_read(task="find lock leak in acquire_lock", mode="answer", files=["lock_mod.py"], repo=str(repo), deep=False, async_job=False, gpu_allowed=True)
                    self.assertEqual(res_fast["status"], "ok")
                    self.assertFalse(res_fast["metrics"].get("deep", False))

                    # 3. Deep async review (auto-promotes focus="" to GPU critic)
                    sub_rv = core.run_review(repo=str(repo), files=["lock_mod.py"], focus="", deep=True, async_job=True, gpu_allowed=True)
                    self.assertEqual(sub_rv["status"], "submitted")
                    self.assertTrue(sub_rv.get("deep"))
                    col_rv = core.run_runtime(action="collect", job_ids=[sub_rv["job_id"]], wait_seconds=10.0)
                    res_rv = col_rv["results"][sub_rv["job_id"]]
                    self.assertEqual(res_rv["status"], "ok")
                    self.assertTrue(res_rv["metrics"].get("deep"))
                    self.assertEqual(len(res_rv["gpu_review"]["findings"]), 1)

            # Verify exact parameters passed to chat_completion
            deep_read_call = captured_calls[0]
            fast_read_call = captured_calls[1]
            deep_rev_call = captured_calls[2]
            self.assertEqual((deep_read_call["deep"], deep_read_call["max_tokens"], deep_read_call["workers"], deep_read_call["has_schema"]), (True, 6144, 1, True))
            self.assertGreaterEqual(deep_read_call["timeout_s"], 120.0)
            self.assertEqual((fast_read_call["deep"], fast_read_call["max_tokens"]), (False, 2048))
            self.assertEqual((deep_rev_call["deep"], deep_rev_call["max_tokens"], deep_rev_call["workers"], deep_rev_call["has_schema"]), (True, 4096, 1, True))
            self.assertEqual(deep_rev_call["timeout_s"], 180.0)

    def test_04_rt5_input_ceiling_fail_closed_guard(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            # ~58 KB prose/code (~29K-35K tokens): fits 65K single-shot ctx, exceeds 28K RT-5 ceiling
            big_body = "".join(f"def compute_metric_{i}(alpha, beta):\n    return alpha + beta + {i}\n" for i in range(1100))
            repo = _init_git_repo(Path(td), {"huge.py": "x = 1\n"})
            (repo / "huge.py").write_text(big_body, encoding="utf-8")
            prof_l = _make_profile("L", ctx=65536)

            with mock.patch.dict(os.environ, {"APPRENTICE_WAVE_OVERRIDE": "4"}):
                with mock.patch.object(core, "discover_backend", return_value=prof_l):
                    r_rd = core.run_read(task="audit all functions", mode="answer", files=["huge.py"], repo=str(repo), deep=True, async_job=True, gpu_allowed=True)
                    r_rv = core.run_review(repo=str(repo), files=["huge.py"], focus="gpu", deep=True, async_job=True, gpu_allowed=True)
            self.assertEqual(r_rd["status"], "handoff_to_cloud")
            self.assertEqual(r_rd.get("capability"), "deep")
            self.assertEqual(r_rd.get("max_input_tokens"), 28000)
            self.assertEqual(r_rv["status"], "handoff_to_cloud")
            self.assertEqual(r_rv.get("capability"), "deep")
            self.assertEqual(r_rv.get("max_input_tokens"), 28000)

    def test_05_chat_completion_deep_keeps_schema_and_falls_back_on_http400(self) -> None:
        prof_l = _make_profile("L", ctx=65536)
        sent_bodies: list[dict] = []

        def fake_http(url, *, payload=None, timeout_s=120.0):
            sent_bodies.append(dict(payload or {}))
            if len(sent_bodies) == 1:
                raise RuntimeError("HTTP 400: unsupported combination of grammar and reasoning")
            return {
                "choices": [{"message": {"content": '{"items": []}', "reasoning_content": "thought"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 50},
            }

        with mock.patch.object(backends, "http_json", side_effect=fake_http):
            res = backends.chat_completion(
                prof_l, system_prompt="sys", user_prompt="usr", max_tokens=4096,
                deep=True, response_format={"type": "json_schema", "json_schema": {"name": "t", "schema": {}}},
            )
        self.assertEqual(len(sent_bodies), 2)
        self.assertIn("response_format", sent_bodies[0])
        self.assertEqual(sent_bodies[0].get("reasoning_effort"), "high")
        # Fallback stripped response_format while PRESERVING reasoning_effort='high'
        self.assertNotIn("response_format", sent_bodies[1])
        self.assertEqual(sent_bodies[1].get("reasoning_effort"), "high")
        self.assertTrue(res["saw_thinking"])

    def test_06_sprint_manager_deep_exclusive_drain_stress(self) -> None:
        """Stress test: 12 rounds of concurrent standard (2-slot) + deep exclusive slot contention."""
        mgr = SprintManager()
        violations: list[str] = []
        state_lock = threading.Lock()
        running_std = 0
        running_deep = 0

        def std_worker(round_idx: int) -> None:
            nonlocal running_std
            with mgr.gpu_slot(priority=0, is_deep=False, timeout_s=5.0, max_slots=2) as (acq, _):
                if not acq:
                    violations.append(f"std failed acquire r{round_idx}")
                    return
                with state_lock:
                    running_std += 1
                    if running_deep > 0:
                        violations.append(f"MUTEX BROKEN: std ran during deep r{round_idx}")
                    if running_std > 2:
                        violations.append(f"SLOT CAP BROKEN: std={running_std} r{round_idx}")
                time.sleep(0.015)
                with state_lock:
                    running_std -= 1

        def deep_worker(round_idx: int) -> None:
            nonlocal running_deep
            with mgr.gpu_slot(priority=1, is_deep=True, timeout_s=5.0, max_slots=1) as (acq, _):
                if not acq:
                    violations.append(f"deep failed acquire r{round_idx}")
                    return
                with state_lock:
                    running_deep += 1
                    if running_std > 0 or running_deep > 1:
                        violations.append(f"MUTEX BROKEN: deep={running_deep}, std={running_std} r{round_idx}")
                time.sleep(0.02)
                with state_lock:
                    running_deep -= 1

        for r in range(12):
            threads = [
                threading.Thread(target=std_worker, args=(r,)),
                threading.Thread(target=std_worker, args=(r,)),
                threading.Thread(target=deep_worker, args=(r,)),
                threading.Thread(target=std_worker, args=(r,)),
            ]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=10.0)
                self.assertFalse(t.is_alive(), f"Deadlock in round {r}")

        self.assertEqual(violations, [])
        self.assertEqual(mgr.active_slots(), 0)
        self.assertFalse(mgr._deep_active)


if __name__ == "__main__":
    unittest.main()
