"""Wave 3A (Tier M Focus) unit & adversarial tests:
  - 2-slot parallel `read.tasks` (mixed 0-GPU + GPU, sync slot cap, async fan-out, adversarial guards)
  - Multi-file `read.multi_file_gpu` (micro-prefilter, per-file ALL_CAPS isolation, 2-slot parallel chunks, Tier S fallback)
  - Combined `read.git_diff` (diff-scoped capture, cache invalidation on edit, `-:` removed-line grounding)
  - Multi-file `review.gpu` (Stage-1 0-GPU triage across files, 2-slot parallel per-file critic, caps, Tier S fail-closed)
  - Wave 3A MCP dynamic surface (3 tools / 17 params), Tier M inline contract, Wave 3B/4 negative locks, live ENABLED_WAVE=2 seal.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

import apprentice.capabilities as capabilities
import apprentice.hook as hook
import apprentice.mcp_stdio as mcp_stdio
from apprentice.backends import ModelProfile
from apprentice.core import clear_read_cache, run_draft, run_read, run_review, run_runtime
from apprentice.safety import SafetyFirewallError
from apprentice.sprint import SprintManager, set_session_control

REPO_ROOT = Path(__file__).resolve().parent.parent


def _prof(*, tier: str = "M", state: str = "ONLINE_READY", ctx: int = 49152, max_slots: int = 2, vram_regime: str = "full_vram") -> ModelProfile:
    return ModelProfile(
        backend="lmstudio", api_url="http://127.0.0.1:1234/v1", state=state,
        model_id="gemma-4-e4b-it" if tier == "S" else "gemma-4-26b-a4b-it",
        context_length=ctx, tier=tier, is_thinking_model=True,
        pp_tok_s=2800.0, tg_tok_s=90.0, max_slots=max_slots, allow_deep=(tier == "L"),
        effective_slots=1 if (tier == "S" or vram_regime == "degraded_offload") else max_slots,
        bytes_per_token=2.8, kv_is_unified=True, vram_regime=vram_regime,
    )


def _git(repo: Path, *args: str) -> None:
    env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "Test", "GIT_AUTHOR_EMAIL": "test@local",
        "GIT_COMMITTER_NAME": "Test", "GIT_COMMITTER_EMAIL": "test@local",
    }
    p = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, env=env, check=False)
    assert p.returncode == 0, p.stderr


class TestWave3ATierMMultiSlotAndReview(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self._old_cache = os.environ.get("APPRENTICE_CACHE_DIR")
        self._old_wave = os.environ.pop("APPRENTICE_WAVE_OVERRIDE", None)
        os.environ["APPRENTICE_CACHE_DIR"] = str(self.root / "cache")
        clear_read_cache()
        self.repo = self.root / "repo"
        self.repo.mkdir()
        self.fa = self.repo / "alpha.py"
        self.fb = self.repo / "beta.py"
        self.fa.write_text(
            "ALPHA_CONST = 42\n"
            + "".join(f"def pad_a_{i:03d}(x): return x + {i}\n" for i in range(420))
            + "def alpha_entry(v: int) -> int:\n    return v + ALPHA_CONST\n",
            encoding="utf-8",
        )
        self.fb.write_text(
            "BETA_CONST = 99\n"
            + "".join(f"def pad_b_{i:03d}(x): return x * {i}\n" for i in range(420))
            + "def beta_entry(v: int) -> int:\n    return v + BETA_CONST\n",
            encoding="utf-8",
        )
        (self.repo / "tiny.py").write_text("TINY_VAL = 7\ndef tiny_fn(): return TINY_VAL\n", encoding="utf-8")

    def tearDown(self) -> None:
        clear_read_cache()
        if self._old_cache is None:
            os.environ.pop("APPRENTICE_CACHE_DIR", None)
        else:
            os.environ["APPRENTICE_CACHE_DIR"] = self._old_cache
        if self._old_wave is None:
            os.environ.pop("APPRENTICE_WAVE_OVERRIDE", None)
        else:
            os.environ["APPRENTICE_WAVE_OVERRIDE"] = self._old_wave
        self._tmp.cleanup()

    def test_wave3a_dynamic_surface_inline_contract_and_wave3b_4_locks(self) -> None:
        # 1) Live default remains sealed at Wave 2; Wave 3A ops stay wave_disabled without override
        self.assertEqual(capabilities.ENABLED_WAVE, 2)
        self.assertEqual(capabilities.get_active_wave(), "2")

        # 2) Wave 3A MCP tools/list exposes strictly 3 tools / 17 params (omits apprentice_draft, deep, mode='map')
        w3a_defs = mcp_stdio.get_tool_definitions("3A", "M")
        self.assertEqual([t["name"] for t in w3a_defs], ["apprentice_read", "apprentice_review", "apprentice_runtime"])
        by_n = {t["name"]: t["inputSchema"]["properties"] for t in w3a_defs}
        self.assertEqual(sum(len(p) for p in by_n.values()), 17)
        self.assertIn("tasks", by_n["apprentice_read"])
        self.assertIn("include_git_diff", by_n["apprentice_read"])
        self.assertNotIn("deep", by_n["apprentice_read"])
        self.assertNotIn("map", by_n["apprentice_read"]["mode"]["enum"])
        self.assertNotIn("deep", by_n["apprentice_review"])
        self.assertIn("Wave 3A", capabilities.server_instructions("3A"))
        self.assertNotIn("apprentice_draft", capabilities.server_instructions("3A"))

        # 3) Tier-M Wave-3A inline contract stays <=1450B; Tier S remains frozen & unaffected
        cm = capabilities.build_inline_contract("3A", "M")
        cs = capabilities.build_inline_contract("3A", "S")
        self.assertLessEqual(len(json.dumps(cm)), 1450)
        self.assertIn("tasks", cm["tools"]["apprentice_read"])
        self.assertIn("include_git_diff", cm["tools"]["apprentice_read"])
        self.assertTrue(any("2-slot parallel tasks=" in r for r in cm["rules"]))
        self.assertNotIn("tasks", cs["tools"]["apprentice_read"])
        self.assertIn("1-15 lines", capabilities.build_arch_c_system("S"))

        # 4) Under Wave 3A, Wave 3B & Wave 4 ops remain hard-locked wave_disabled with 0 backend probes!
        with mock.patch.dict(os.environ, {"APPRENTICE_WAVE_OVERRIDE": "3A"}), \
             mock.patch("apprentice.core.discover_backend") as m_disc:
            for res in (
                run_draft(target_file="new.py", prompt="write", repo=str(self.repo)),
                run_read(task="map all", mode="map", files=["alpha.py"], repo=str(self.repo)),
                run_read(task="deep", mode="answer", files=["alpha.py"], repo=str(self.repo), deep=True),
                run_review(repo=str(self.repo), deep=True),
            ):
                self.assertEqual(res.get("status"), "wave_disabled", res)
            m_disc.assert_not_called()

    def test_wave3a_multi_file_gpu_read_parallel_chunks_and_tier_s_fallback(self) -> None:
        pm = _prof(tier="M", max_slots=2)
        ps = _prof(tier="S", ctx=8192, max_slots=1)
        barrier = threading.Barrier(2, timeout=5.0)
        seen_prompts: list[str] = []
        seen_lock = threading.Lock()

        def _fake_chat(_prof, *, user_prompt: str, workers: int = 1, **_kw):
            with seen_lock:
                seen_prompts.append(user_prompt)
            barrier.wait()  # Proves 2 file chunks execute concurrently on Tier M 2 slots!
            if "def alpha_entry" in user_prompt:
                assert "ALPHA_CONST = 42" in user_prompt, "Per-file ALL_CAPS constant missing for alpha.py!"
                assert "BETA_CONST" not in user_prompt, "beta.py constant leaked into alpha.py chunk!"
                items = [
                    {"start_line": 1, "end_line": 1, "quote": "ALPHA_CONST = 42", "finding": "alpha const"},
                    {"start_line": 422, "end_line": 423, "quote": "def alpha_entry(v: int) -> int:", "finding": "alpha_entry"},
                ]
            else:
                assert "BETA_CONST = 99" in user_prompt, "Per-file ALL_CAPS constant missing for beta.py!"
                assert "ALPHA_CONST" not in user_prompt, "alpha.py constant leaked into beta.py chunk!"
                items = [
                    {"start_line": 1, "end_line": 1, "quote": "BETA_CONST = 99", "finding": "beta const"},
                    {"start_line": 422, "end_line": 423, "quote": "def beta_entry(v: int) -> int:", "finding": "beta_entry"},
                ]
            return {
                "content": json.dumps({"items": items}),
                "finish_reason": "stop", "prompt_tokens": 1800, "completion_tokens": 90,
                "elapsed_s": 0.2, "context_truncated_by_server": False,
            }

        with mock.patch.dict(os.environ, {"APPRENTICE_WAVE_OVERRIDE": "3A"}), \
             mock.patch("apprentice.core.get_sprint_manager", return_value=SprintManager()):
            with mock.patch("apprentice.core.discover_backend", return_value=pm), \
                 mock.patch("apprentice.core.chat_completion", side_effect=_fake_chat):
                r = run_read(task="Explain alpha_entry and beta_entry", mode="auto", files=["alpha.py", "beta.py"], repo=str(self.repo))
            self.assertEqual((r["status"], r["mode"], r["tier"]), ("ok", "answer", "M"))
            self.assertEqual(r["files"], ["alpha.py", "beta.py"])
            self.assertEqual(r["metrics"]["slots_used"], 2)
            self.assertEqual(r["grounding"]["verified_pct"], 100.0)
            self.assertEqual(r["grounding"]["verified_count"], 4)
            txt = "\n".join(b["text"] for b in r["blocks"])
            self.assertIn("def alpha_entry", txt)
            self.assertIn("def beta_entry", txt)
            self.assertEqual(len(seen_prompts), 2)

            # Tier S multi-file: mode='auto' degrades cleanly to 0-GPU extract; mode='answer' hands off to cloud!
            clear_read_cache()
            with mock.patch("apprentice.core.discover_backend", return_value=ps), \
                 mock.patch("apprentice.core.chat_completion") as m_chat:
                r_s_auto = run_read(task="Explain alpha_entry and beta_entry", mode="auto", files=["alpha.py", "beta.py"], repo=str(self.repo))
                self.assertEqual((r_s_auto["status"], r_s_auto["mode"], r_s_auto["route_reason"]), ("ok", "extract", "fallback_tier_s_multi_file"))
                r_s_ans = run_read(task="Explain alpha_entry and beta_entry", mode="answer", files=["alpha.py", "beta.py"], repo=str(self.repo))
                self.assertEqual(r_s_ans["status"], "handoff_to_cloud")
                m_chat.assert_not_called()

    def test_wave3a_read_git_diff_cache_invalidation_and_removed_line_grounding(self) -> None:
        grepo = self.root / "grepo"
        grepo.mkdir()
        _git(grepo, "init")
        f = grepo / "calc.py"
        f.write_text("def safe_div(a, b):\n    if b == 0:\n        return 0\n    return a / b\n", encoding="utf-8")
        _git(grepo, "add", "-A")
        _git(grepo, "commit", "-m", "init")
        f.write_text("def safe_div(a, b):\n    return a / b\n", encoding="utf-8")

        pm = _prof(tier="M", max_slots=2)
        ps = _prof(tier="S", ctx=8192, max_slots=1)
        calls = {"n": 0}

        def _fake_chat(_prof, *, user_prompt: str, **_kw):
            calls["n"] += 1
            assert "-: -    if b == 0:" in user_prompt, f"Diff missing from prompt:\n{user_prompt}"
            return {
                "content": json.dumps({"items": [{"start_line": 2, "end_line": 2, "quote": "if b == 0:", "finding": "Zero check deleted"}]}),
                "finish_reason": "stop", "prompt_tokens": 300, "completion_tokens": 40,
                "elapsed_s": 0.1, "context_truncated_by_server": False,
            }

        with mock.patch.dict(os.environ, {"APPRENTICE_WAVE_OVERRIDE": "3A"}), \
             mock.patch("apprentice.core.get_sprint_manager", return_value=SprintManager()):
            with mock.patch("apprentice.core.discover_backend", return_value=pm), \
                 mock.patch("apprentice.core.chat_completion", side_effect=_fake_chat):
                r1 = run_read(task="What safety check was deleted?", mode="auto", files=["calc.py"], repo=str(grepo), include_git_diff=True)
                self.assertEqual((r1["status"], r1["mode"], r1["route_reason"]), ("ok", "answer", "in:arch_c_git_diff"))
                self.assertEqual((r1["grounding"]["verified_count"], r1["grounding"]["flagged_count"]), (1, 0))
                self.assertEqual(calls["n"], 1)

                # Repeat call hits cache cleanly
                r2 = run_read(task="What safety check was deleted?", mode="auto", files=["calc.py"], repo=str(grepo), include_git_diff=True)
                self.assertTrue(r2.get("cached"))
                self.assertEqual(calls["n"], 1)

                # Modifying diff invalidates diff_sha cache immediately!
                f.write_text("def safe_div(a, b):\n    # edited\n    return a / b\n", encoding="utf-8")
                r3 = run_read(task="What safety check was deleted?", mode="auto", files=["calc.py"], repo=str(grepo), include_git_diff=True)
                self.assertFalse(r3.get("cached", False))
                self.assertEqual(calls["n"], 2)

            # Tier S rejected fail-closed on read.git_diff
            with mock.patch("apprentice.core.discover_backend", return_value=ps), \
                 mock.patch("apprentice.core.chat_completion") as m_chat:
                rs = run_read(task="Check diff", mode="auto", files=["calc.py"], repo=str(grepo), include_git_diff=True)
                self.assertEqual(rs["status"], "handoff_to_cloud")
                m_chat.assert_not_called()

    def test_wave3a_tasks_fanout_2slot_parallel_mixed_cpu_gpu_async_and_guards(self) -> None:
        pm = _prof(tier="M", max_slots=2)
        ps = _prof(tier="S", ctx=8192, max_slots=1)
        barrier = threading.Barrier(2, timeout=5.0)

        def _fake_chat(_prof, *, user_prompt: str, workers: int = 1, **_kw):
            if workers >= 2:
                barrier.wait()  # Proves 2 GPU tasks run concurrently across 2 slots!
            if "alpha_entry" in user_prompt:
                return {"content": json.dumps({"items": [{"start_line": 422, "end_line": 423, "quote": "def alpha_entry(v: int) -> int:", "finding": "alpha"}]}), "finish_reason": "stop", "prompt_tokens": 800, "completion_tokens": 50, "elapsed_s": 0.15, "context_truncated_by_server": False}
            return {"content": json.dumps({"items": [{"start_line": 422, "end_line": 423, "quote": "def beta_entry(v: int) -> int:", "finding": "beta"}]}), "finish_reason": "stop", "prompt_tokens": 800, "completion_tokens": 50, "elapsed_s": 0.15, "context_truncated_by_server": False}

        mgr = SprintManager()
        with mock.patch.dict(os.environ, {"APPRENTICE_WAVE_OVERRIDE": "3A"}), \
             mock.patch("apprentice.core.get_sprint_manager", return_value=mgr):
            # 1) Mixed batch: [0-GPU tiny slice, GPU alpha, GPU beta] -> 0-GPU uses 0 slots, 2 GPU tasks run in parallel!
            with mock.patch("apprentice.core.discover_backend", return_value=pm), \
                 mock.patch("apprentice.core.chat_completion", side_effect=_fake_chat):
                r = run_read(
                    repo=str(self.repo),
                    tasks=[
                        {"task": "TINY_VAL", "mode": "auto", "files": ["tiny.py"]},
                        {"task": "Explain alpha_entry", "mode": "auto", "files": ["alpha.py"]},
                        {"task": "Explain beta_entry", "mode": "auto", "files": ["beta.py"]},
                    ],
                )
            self.assertEqual((r["status"], r["mode"], r["task_count"], r["ok_count"]), ("ok", "tasks", 3, 3))
            self.assertEqual(r["metrics"]["slots_used"], 2)
            self.assertEqual([x["mode"] for x in r["results"]], ["slice", "answer", "answer"])
            self.assertEqual(r["results"][1]["file"], "alpha.py")
            self.assertEqual(r["results"][2]["file"], "beta.py")

            # 2) Sync 3 GPU tasks on 2-slot Tier M fails closed handoff_to_cloud with 0 GPU calls!
            with mock.patch("apprentice.core.discover_backend", return_value=pm), \
                 mock.patch("apprentice.core.chat_completion") as m_chat:
                r_over = run_read(
                    repo=str(self.repo),
                    tasks=[
                        {"task": "Explain alpha_entry", "mode": "answer", "files": ["alpha.py"]},
                        {"task": "Explain beta_entry", "mode": "answer", "files": ["beta.py"]},
                        {"task": "Explain alpha_entry", "mode": "answer", "files": ["alpha.py"]},
                    ],
                )
                self.assertEqual((r_over["status"], r_over["max_sync_slots"]), ("handoff_to_cloud", 2))
                m_chat.assert_not_called()

            # 3) Async 3 GPU tasks succeeds via submit_gpu_managed + collect!
            clear_read_cache()
            def _simple_chat(_prof, *, user_prompt: str, **_kw):
                sym = "alpha_entry" if "alpha_entry" in user_prompt else "beta_entry"
                return {"content": json.dumps({"items": [{"start_line": 422, "end_line": 423, "quote": f"def {sym}(v: int) -> int:", "finding": sym}]}), "finish_reason": "stop", "prompt_tokens": 800, "completion_tokens": 50, "elapsed_s": 0.05, "context_truncated_by_server": False}
            with mock.patch("apprentice.core.discover_backend", return_value=pm), \
                 mock.patch("apprentice.core.chat_completion", side_effect=_simple_chat):
                sub = run_read(
                    repo=str(self.repo), async_job=True,
                    tasks=[
                        {"task": "Explain alpha_entry", "mode": "answer", "files": ["alpha.py"]},
                        {"task": "Explain beta_entry", "mode": "answer", "files": ["beta.py"]},
                        {"task": "Explain alpha_entry", "mode": "answer", "files": ["alpha.py"]},
                    ],
                )
                self.assertEqual((sub["status"], sub["mode"], sub["task_count"]), ("submitted", "tasks", 3))
                col = run_runtime(action="collect", job_ids=[sub["job_id"]], wait_seconds=5.0)["results"][sub["job_id"]]
                self.assertEqual((col["status"], col["ok_count"]), ("ok", 3))

            # 4) Adversarial guards: Tier S blocked, degraded blocked, nested tasks, empty, >8, secret file, deep/map sub-task
            with mock.patch("apprentice.core.discover_backend", return_value=ps), \
                 mock.patch("apprentice.core.chat_completion") as m_chat:
                self.assertEqual(run_read(repo=str(self.repo), tasks=[{"task": "q", "files": ["alpha.py"]}])["status"], "handoff_to_cloud")
                m_chat.assert_not_called()
            with mock.patch("apprentice.core.discover_backend", return_value=_prof(tier="M", vram_regime="degraded_offload")):
                self.assertEqual(run_read(repo=str(self.repo), tasks=[{"task": "q", "files": ["alpha.py"]}])["status"], "handoff_to_cloud")
            with self.assertRaises(ValueError):
                run_read(repo=str(self.repo), tasks=[])
            with self.assertRaises(ValueError):
                run_read(repo=str(self.repo), tasks=[{"tasks": [{"files": ["alpha.py"]}]}])
            with self.assertRaises(ValueError):
                run_read(repo=str(self.repo), tasks=[{"files": ["tiny.py"]}] * 9)
            (self.repo / ".env").write_text("API_KEY=secret\n", encoding="utf-8")
            with self.assertRaises(SafetyFirewallError):
                run_read(repo=str(self.repo), tasks=[{"task": "read", "files": [".env"]}])
            self.assertEqual(run_read(repo=str(self.repo), tasks=[{"task": "q", "mode": "map", "files": ["alpha.py"]}])["status"], "wave_disabled")
            self.assertEqual(run_read(repo=str(self.repo), tasks=[{"task": "q", "deep": True, "files": ["alpha.py"]}])["status"], "wave_disabled")

    def test_wave3a_multifile_gpu_review_triage_2slot_parallel_async_and_caps(self) -> None:
        grepo = self.root / "rev_repo"
        grepo.mkdir()
        _git(grepo, "init")
        (grepo / "bug1.py").write_text("def auth(u):\n    if u == 'admin':\n        return True\n    return False\n", encoding="utf-8")
        (grepo / "bug2.py").write_text("def ratio(a, b):\n    if b == 0:\n        return 0\n    return a / b\n", encoding="utf-8")
        (grepo / "docs.md").write_text("# Readme\nHello\n", encoding="utf-8")
        (grepo / "cmt.py").write_text("def noop(x):\n    return x\n", encoding="utf-8")
        _git(grepo, "add", "-A")
        _git(grepo, "commit", "-m", "base")

        # Mutate 2 code bugs + 1 doc + 1 comment-only file
        (grepo / "bug1.py").write_text("def auth(u):\n    if 'admin' in u:\n        return True\n    return False\n", encoding="utf-8")
        (grepo / "bug2.py").write_text("def ratio(a, b):\n    return a / b\n", encoding="utf-8")
        (grepo / "docs.md").write_text("# Readme\nUpdated docs only\n", encoding="utf-8")
        (grepo / "cmt.py").write_text("def noop(x):\n    # harmless comment\n    return x\n", encoding="utf-8")

        pm = _prof(tier="M", max_slots=2)
        ps = _prof(tier="S", ctx=8192, max_slots=1)
        barrier = threading.Barrier(2, timeout=5.0)

        def _fake_critic(_prof, *, user_prompt: str, workers: int = 1, **_kw):
            if workers >= 2:
                barrier.wait()  # Proves bug1.py & bug2.py run concurrently across 2 slots!
            if "bug1.py" in user_prompt:
                return {"content": json.dumps({"items": [{"start_line": 2, "end_line": 2, "quote": "if 'admin' in u:", "finding": "Substring auth bypass", "severity": "error"}]}), "finish_reason": "stop", "prompt_tokens": 250, "completion_tokens": 55, "elapsed_s": 0.15, "context_truncated_by_server": False}
            return {"content": json.dumps({"items": [{"start_line": 2, "end_line": 2, "quote": "return a / b", "finding": "ZeroDivisionError after guard removal", "severity": "error"}]}), "finish_reason": "stop", "prompt_tokens": 250, "completion_tokens": 55, "elapsed_s": 0.15, "context_truncated_by_server": False}

        mgr = SprintManager()
        with mock.patch.dict(os.environ, {"APPRENTICE_WAVE_OVERRIDE": "3A"}), \
             mock.patch("apprentice.core.get_sprint_manager", return_value=mgr):
            # 1) Dirty tree with 4 files -> Stage-1 auto-skips docs.md & cmt.py; runs bug1.py & bug2.py in parallel!
            with mock.patch("apprentice.core.discover_backend", return_value=pm), \
                 mock.patch("apprentice.core.chat_completion", side_effect=_fake_critic):
                rv = run_review(repo=str(grepo), focus="gpu")
            self.assertEqual((rv["status"], rv["all_passed"], rv["tier"]), ("ok", False, "M"))
            self.assertEqual(rv["metrics"]["slots_used"], 2)
            self.assertEqual(rv["metrics"]["files_reviewed"], 2)
            self.assertEqual(rv["metrics"]["files_skipped"], 2)
            self.assertEqual(rv["grounding"]["verified_pct"], 100.0)
            self.assertEqual(len(rv["gpu_review"]["findings"]), 2)
            self.assertEqual({f["file"] for f in rv["gpu_review"]["findings"]}, {"bug1.py", "bug2.py"})
            self.assertEqual({s["file"] for s in rv["gpu_review"]["skipped_files"]}, {"docs.md", "cmt.py"})

            # 2) Async multi-file review works cleanly
            with mock.patch("apprentice.core.discover_backend", return_value=pm), \
                 mock.patch("apprentice.core.chat_completion", side_effect=_fake_critic):
                sub = run_review(repo=str(grepo), focus="gpu", async_job=True)
                self.assertEqual((sub["status"], sub["focus"]), ("submitted", "gpu"))
                col = run_runtime(action="collect", job_ids=[sub["job_id"]], wait_seconds=5.0)["results"][sub["job_id"]]
                self.assertEqual((col["status"], len(col["gpu_review"]["findings"])), ("ok", 2))

            # 3) All-non-code explicit files -> skipped with 0 backend probes!
            with mock.patch("apprentice.core.discover_backend") as m_disc:
                r_nc = run_review(repo=str(grepo), files=["docs.md", "cmt.py"], focus="gpu")
                self.assertEqual((r_nc["status"], r_nc["gpu_review"]["status"]), ("ok", "skipped"))
                self.assertEqual(len(r_nc["gpu_review"]["skipped_files"]), 2)
                m_disc.assert_not_called()

            # 4) Tier S multi-file -> fail-closed handoff_to_cloud WITH inline cpu_checks & 0 GPU calls!
            with mock.patch("apprentice.core.discover_backend", return_value=ps), \
                 mock.patch("apprentice.core.chat_completion") as m_chat:
                r_s = run_review(repo=str(grepo), files=["bug1.py", "bug2.py"], focus="gpu")
                self.assertEqual(r_s["status"], "handoff_to_cloud")
                self.assertTrue(r_s["cpu_checks"]["ok"])
                m_chat.assert_not_called()

            # 5) >MAX_REVIEW_GPU_FILES (9 dirty .py files) -> fail-closed handoff_to_cloud with inline cpu_checks!
            for i in range(9):
                (grepo / f"extra_{i}.py").write_text(f"X_{i} = {i}\n", encoding="utf-8")
            _git(grepo, "add", "-A")
            _git(grepo, "commit", "-m", "add extras")
            for i in range(9):
                (grepo / f"extra_{i}.py").write_text(f"X_{i} = {i + 100}\n", encoding="utf-8")
            with mock.patch("apprentice.core.discover_backend", return_value=pm), \
                 mock.patch("apprentice.core.chat_completion") as m_chat:
                r_cap = run_review(repo=str(grepo), focus="gpu")
                self.assertEqual((r_cap["status"], r_cap["max_files"]), ("handoff_to_cloud", 8))
                self.assertTrue(r_cap["cpu_checks"]["ok"])
                m_chat.assert_not_called()

        # 6) Hook Wave-3A Second-Eyes fires on Tier M and stays silent on frozen Tier S!
        tr_m = self.root / "tr_3a_m.jsonl"
        tr_s = self.root / "tr_3a_s.jsonl"
        sid_m, sid_s = "SES-w3ahookM", "SES-w3ahookS"
        set_session_control(sid_m, enabled=True)
        set_session_control(sid_s, enabled=True)
        tr_m.write_text(json.dumps({"step_index": 0, "type": "GENERIC", "content": json.dumps({"session_id": sid_m, "status": "ok", "enabled": True, "wave": "3A", "contract": {"gpu_calls": True}})}) + "\n", encoding="utf-8")
        tr_s.write_text(json.dumps({"step_index": 0, "type": "GENERIC", "content": json.dumps({"session_id": sid_s, "status": "ok", "enabled": True, "wave": "3A", "contract": {"gpu_calls": True}})}) + "\n", encoding="utf-8")
        step_edit = json.dumps({"step_index": 1, "type": "PLANNER_RESPONSE", "tool_calls": [{"name": "edit_file", "args": {"Path": "/repo/apprentice/core.py"}}, {"name": "read_file", "args": {"Path": "/repo/skills/pre-commit-gate/SKILL.md"}}]}) + "\n"
        with mock.patch.dict(os.environ, {"APPRENTICE_WAVE_OVERRIDE": "3A"}):
            with mock.patch("apprentice.hook.discover_backend", return_value=pm):
                self.assertEqual(hook.evaluate_hook_event({"hookEventName": "PreInvocation", "conversationId": "c3a_m", "modelName": "gemini-4-neon-high", "initialNumSteps": 1, "transcriptPath": str(tr_m)}, now_override=1000.0), {})
                with tr_m.open("a", encoding="utf-8") as fh:
                    fh.write(step_edit)
                hm = hook.evaluate_hook_event({"hookEventName": "PreInvocation", "conversationId": "c3a_m", "modelName": "gemini-4-neon-high", "initialNumSteps": 2, "transcriptPath": str(tr_m)}, now_override=1010.0)
                self.assertIn("[APPRENTICE SECOND-EYES]", hm["injectSteps"][0]["systemMessage"]["systemMessage"])
            with mock.patch("apprentice.hook.discover_backend", return_value=ps):
                self.assertEqual(hook.evaluate_hook_event({"hookEventName": "PreInvocation", "conversationId": "c3a_s", "modelName": "gemini-4-neon-high", "initialNumSteps": 1, "transcriptPath": str(tr_s)}, now_override=1000.0), {})
                with tr_s.open("a", encoding="utf-8") as fh:
                    fh.write(step_edit)
                hs = hook.evaluate_hook_event({"hookEventName": "PreInvocation", "conversationId": "c3a_s", "modelName": "gemini-4-neon-high", "initialNumSteps": 2, "transcriptPath": str(tr_s)}, now_override=1010.0)
                self.assertEqual(hs, {})

    def test_df02_git_diff_removed_line_oob_prefix_file_isolation_and_diff_blocks(self) -> None:
        """DF-02 regression: shrunk-file OUT_OF_BOUNDS + leading `-` removed diff quote verifies 100%, stays file-isolated, and returns verbatim diff_blocks."""
        from apprentice.review_critic import _ground_diff_removed_fallbacks
        from apprentice.grounding import verify_grounded_items

        grepo = self.root / "df02_repo"
        grepo.mkdir()
        _git(grepo, "init")
        (grepo / "math_mod.py").write_text(
            "def safe_ratio(num: float, den: float) -> float:\n"
            "    if den == 0:\n"
            "        return 0.0\n"
            "    return num / den\n",
            encoding="utf-8",
        )
        (grepo / "other_mod.py").write_text("X = 1\nY = 2\n", encoding="utf-8")
        _git(grepo, "add", "-A")
        _git(grepo, "commit", "-m", "init")
        # Shrink math_mod.py from 4 lines -> 2 lines (old L2-L3 deleted!)
        (grepo / "math_mod.py").write_text(
            "def safe_ratio(num: float, den: float) -> float:\n"
            "    return num / den\n",
            encoding="utf-8",
        )
        (grepo / "other_mod.py").write_text("X = 1\nY = 3\n", encoding="utf-8")

        # 1) Direct unit check: OOB removed quote with `-` prefix in math_mod.py verifies, while same quote attributed to other_mod.py stays flagged!
        diff_lines = [
            "=== FILE: math_mod.py (git diff) ===",
            "# @@ -1,4 +1,2 @@",
            "1:  def safe_ratio(num: float, den: float) -> float:",
            "-: -    if den == 0:",
            "-: -        return 0.0",
            "2:      return num / den",
            "=== FILE: other_mod.py (git diff) ===",
            "# @@ -1,2 +1,2 @@",
            "1:  X = 1",
            "-: -Y = 2",
            "2: +Y = 3",
        ]
        v0 = verify_grounded_items(
            [
                {"file": "math_mod.py", "start_line": 2, "end_line": 3, "quote": "-    if den == 0:", "finding": "removed check"},
                {"file": "other_mod.py", "start_line": 2, "end_line": 2, "quote": "-    if den == 0:", "finding": "cross-file spoof"},
            ],
            source_paths=[grepo / "math_mod.py", grepo / "other_mod.py"],
            repo_root=grepo,
        )
        v1 = _ground_diff_removed_fallbacks(v0, diff_lines)
        self.assertTrue(v1["items"][0]["verified"])
        self.assertEqual(v1["items"][0]["verify_note"], "EXACT_DIFF_REMOVED_QUOTE")
        self.assertEqual((v1["items"][0]["start_line"], v1["items"][0]["end_line"]), (2, 2))
        self.assertFalse(v1["items"][1]["verified"])  # Cross-file isolation held!

        # 2) End-to-end run_read(include_git_diff=True) -> 100% VRF + verbatim diff_blocks returned!
        pm = _prof(tier="M", max_slots=2)
        mgr = SprintManager()

        def _fake_chat(_prof, **_kw):
            return {
                "content": json.dumps({
                    "items": [
                        {"file": "math_mod.py", "start_line": 1, "end_line": 1, "quote": "def safe_ratio(num: float, den: float) -> float:", "finding": "signature"},
                        {"file": "math_mod.py", "start_line": 2, "end_line": 3, "quote": "-    if den == 0:", "finding": "deleted zero check"},
                    ]
                }),
                "elapsed_s": 0.05, "prompt_tokens": 120, "completion_tokens": 45, "context_truncated_by_server": False,
            }

        with mock.patch.dict(os.environ, {"APPRENTICE_WAVE_OVERRIDE": "3A"}), \
             mock.patch("apprentice.core.discover_backend", return_value=pm), \
             mock.patch("apprentice.core.chat_completion", side_effect=_fake_chat), \
             mock.patch("apprentice.core.get_sprint_manager", return_value=mgr):
            r = run_read(task="What safety check changed in math_mod.py?", mode="auto", files=["math_mod.py"], repo=str(grepo), include_git_diff=True)
        self.assertEqual((r["status"], r["coverage"]), ("ok", "complete"))
        self.assertEqual(r["grounding"]["verified_pct"], 100.0)
        self.assertEqual(r["grounding"]["verified_count"], 2)
        self.assertTrue(r.get("diff_blocks"))
        self.assertIn("if den == 0:", r["diff_blocks"][0]["text"])


if __name__ == "__main__":
    unittest.main()
