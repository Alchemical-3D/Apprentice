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
        # 1) Live default cutover is Wave 4; Wave 3A rollback stays verifiable via APPRENTICE_WAVE_OVERRIDE=3A
        self.assertEqual(capabilities.ENABLED_WAVE, "4")
        self.assertEqual(capabilities.get_active_wave(), "4")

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

    def test_decision1_foundational_fixes_pr07_pr01_pr02_pr03(self) -> None:
        """Decision 1 (1A-1D) multi-angle regression suite: PR-07 slot recovery/race, PR-01 fail-closed degraded, PR-02 schema/hook parity, PR-03 overlap & async priority."""
        import time as _time
        import apprentice.backends as backends

        # --- 1A (PR-07): Stale effective_slots=1 + slot_stepdown_at=0.0 auto-heals, mismatched slots= sig never poisons, concurrent EMA+timeout stays thread-safe ---
        p_m = _prof(tier="M", max_slots=2)
        p_m.runtime_sig = "hw=test|slots=2|sslots=2"
        # Poison disk cache directly with stale effective_slots=1 & slot_stepdown_at=0.0
        backends._save_cached_profiles({
            p_m.cache_key(): {
                "backend": "lmstudio", "model_id": p_m.model_id, "context_length": 49152, "tier": "M",
                "runtime_sig": p_m.runtime_sig, "pp_tok_s": 2600.0, "tg_tok_s": 88.0, "samples": 4,
                "effective_slots": 1, "slot_stepdown_at": 0.0, "vram_regime": "full_vram",
            }
        })
        # Stale in-memory effective_slots=1 with slot_stepdown_at=0.0 heals immediately in get_effective_slots()
        p_stale = backends.ModelProfile(**{**p_m.__dict__, "effective_slots": 1, "slot_stepdown_at": 0.0})
        self.assertEqual(backends.get_effective_slots(p_stale, deep=False), 2)
        # Active timeout stepdown (<900s) IS still respected, and expires cleanly after 900s!
        now_t = _time.time()
        p_step = backends.ModelProfile(**{**p_m.__dict__, "effective_slots": 1, "slot_stepdown_at": now_t - 60.0})
        self.assertEqual(backends.get_effective_slots(p_step, deep=False, now=now_t), 1)
        self.assertEqual(backends.get_effective_slots(p_step, deep=False, now=now_t + 900.0), 2)
        # Narrowed clone (max_slots=1 carrying old slots=2 runtime_sig) writes to slots=1 key, NEVER overwriting slots=2!
        p_clone1 = backends.ModelProfile(**{**p_m.__dict__, "max_slots": 1, "effective_slots": 1})
        backends._persist_profile(p_clone1)
        cached_all = backends._load_cached_profiles()
        self.assertIn(f"{p_m.base_cache_key()}|hw=test|slots=1|sslots=2", cached_all)
        self.assertEqual(cached_all[p_m.cache_key()]["effective_slots"], 1)  # untouched by clone1
        # discover_backend() heals stale effective_slots=1 on reload when vram_regime=full_vram & stepdown=0.0!
        fake_probe = {"reachable": True, "loaded": [(p_m.model_id, 49152)], "meta": {p_m.model_id: {"kv_is_unified": True, "server_slots": 2}}, "api_url": p_m.api_url, "error": None}
        with mock.patch("apprentice.backends._probe_single_endpoint", return_value=fake_probe), \
             mock.patch("apprentice.backends._detect_hw_fingerprint", return_value="test"):
            p_disc = backends.discover_backend()
        self.assertEqual((p_disc.max_slots, p_disc.effective_slots, p_disc.vram_regime), (2, 2, "full_vram"))
        # Concurrent 2-slot EMA + timeout race under _PROFILE_CACHE_LOCK never crashes or corrupts profiles.json
        errs_race: list[Exception] = []
        p_race = backends.ModelProfile(**{**p_m.__dict__})

        def _w_ema():
            try:
                for _ in range(10):
                    backends.update_profile_ema(p_race, prompt_tokens=6000, completion_tokens=150, elapsed_s=2.5, workers=2)
            except Exception as exc:
                errs_race.append(exc)

        def _w_to():
            try:
                for _ in range(5):
                    backends.record_profile_timeout(p_race, prompt_tokens=4000, elapsed_s=50.0, workers=2)
            except Exception as exc:
                errs_race.append(exc)

        t1, t2 = threading.Thread(target=_w_ema), threading.Thread(target=_w_to)
        t1.start(); t2.start(); t1.join(5.0); t2.join(5.0)
        self.assertEqual(errs_race, [])
        self.assertIsInstance(backends._load_cached_profiles(), dict)

        # --- 1B (PR-01): Fail-closed default for ALL GPU ops under degraded_offload except explicit allow_degraded ---
        for op, meta in capabilities.CAPABILITY_MATRIX.items():
            if not meta["gpu"]:
                continue
            tier_t = "L" if ("L" in meta["tiers"] and "M" not in meta["tiers"]) else "M"
            ok_d, _ = capabilities.check_allowed(op, tier=tier_t, wave=str(meta["min_wave"]), vram_regime="degraded_offload")
            if op in {"read.auto", "runtime.calibrate"}:
                self.assertTrue(ok_d, f"{op} should remain allow_degraded=True")
            else:
                self.assertFalse(ok_d, f"{op} MUST fail closed under degraded_offload!")

        # --- 1C (PR-02 + hook.py#L463 + Wave-gated tools/list): Wave 3A schema complete, Wave 2 byte-parity, hook Second-Eyes includes focus='gpu' ---
        w3a_defs = {d["name"]: d for d in mcp_stdio.get_tool_definitions("3A")}
        tasks_item_props = w3a_defs["apprentice_read"]["inputSchema"]["properties"]["tasks"]["items"]["properties"]
        self.assertIn("include_git_diff", tasks_item_props)
        self.assertNotIn("1-file", w3a_defs["apprentice_review"]["description"])
        self.assertNotIn("Wave-2", w3a_defs["apprentice_review"]["inputSchema"]["properties"]["files"]["description"])
        # Wave 4 default get_tool_definitions("4") (tier=None) advertises deep (map deferred per GPU-L Charter Option 3) without probing GPU!
        w4_defs = {d["name"]: d for d in mcp_stdio.get_tool_definitions("4")}
        self.assertNotIn("map", w4_defs["apprentice_read"]["inputSchema"]["properties"]["mode"]["enum"])
        self.assertIn("deep", w4_defs["apprentice_read"]["inputSchema"]["properties"])
        self.assertIn("deep", w4_defs["apprentice_review"]["inputSchema"]["properties"])
        # Hook Second-Eyes message explicitly instructs focus='gpu'
        tr_se = self.root / "tr_d1_se.jsonl"
        sid_se = "SES-d1second"
        set_session_control(sid_se, enabled=True)
        tr_se.write_text(json.dumps({"step_index": 0, "type": "GENERIC", "content": json.dumps({"session_id": sid_se, "status": "ok", "enabled": True, "wave": "3A", "contract": {"gpu_calls": True}})}) + "\n", encoding="utf-8")
        step_e = json.dumps({"step_index": 1, "type": "PLANNER_RESPONSE", "tool_calls": [{"name": "edit_file", "args": {"Path": "/repo/apprentice/core.py"}}, {"name": "read_file", "args": {"Path": "/repo/skills/pre-commit-gate/SKILL.md"}}]}) + "\n"
        with mock.patch.dict(os.environ, {"APPRENTICE_WAVE_OVERRIDE": "3A"}), mock.patch("apprentice.hook.discover_backend", return_value=p_m):
            hook.evaluate_hook_event({"hookEventName": "PreInvocation", "conversationId": "c_d1_se", "modelName": "gemini-4-neon-high", "initialNumSteps": 1, "transcriptPath": str(tr_se)}, now_override=3000.0)
            with tr_se.open("a", encoding="utf-8") as fh:
                fh.write(step_e)
            h_se = hook.evaluate_hook_event({"hookEventName": "PreInvocation", "conversationId": "c_d1_se", "modelName": "gemini-4-neon-high", "initialNumSteps": 2, "transcriptPath": str(tr_se)}, now_override=3010.0)
        self.assertIn("focus='gpu'", h_se["injectSteps"][0]["systemMessage"]["systemMessage"])

        # --- 1D (PR-03 + core.py#L969): Mixed tasks=[] truly overlaps CPU & GPU, bills pure GPU time, and async tasks=[] uses priority=1 & 300s/180s async budgets ---
        big_py = self.repo / "d1_big.py"
        big_py.write_text("\n".join(f"def fn_{i}(x: int) -> int:\n    return x + {i}" for i in range(250)) + "\n", encoding="utf-8")
        mgr = SprintManager()
        seen_slot_args: list[dict] = []
        orig_gpu_slot = mgr.gpu_slot

        def _spy_slot(**kw):
            seen_slot_args.append(dict(kw))
            return orig_gpu_slot(**kw)

        mgr.gpu_slot = _spy_slot  # type: ignore[method-assign]
        orig_w0 = __import__("apprentice.core", fromlist=["_execute_wave0_read"])._execute_wave0_read

        def _sleep_cpu(**kw):
            _time.sleep(0.20)
            return orig_w0(**kw)

        def _sleep_chat(_prof, **_kw):
            _time.sleep(0.20)
            return {"content": json.dumps({"items": [{"file": "d1_big.py", "start_line": 1, "end_line": 2, "quote": "def fn_0(x: int) -> int:", "finding": "fn_0"}]}), "elapsed_s": 0.20, "prompt_tokens": 200, "completion_tokens": 30, "context_truncated_by_server": False}

        clear_read_cache()
        with mock.patch.dict(os.environ, {"APPRENTICE_WAVE_OVERRIDE": "3A"}), \
             mock.patch("apprentice.core.discover_backend", return_value=p_m), \
             mock.patch("apprentice.core.get_sprint_manager", return_value=mgr), \
             mock.patch("apprentice.core._execute_wave0_read", side_effect=_sleep_cpu), \
             mock.patch("apprentice.core.chat_completion", side_effect=_sleep_chat):
            t0 = _time.perf_counter()
            r_mix = run_read(repo=str(self.repo), tasks=[
                {"task": "fn_0", "mode": "extract", "files": ["d1_big.py"]},
                {"task": "Explain fn_0", "mode": "auto", "files": ["d1_big.py"]},
            ])
            wall_mix = _time.perf_counter() - t0
            self.assertEqual(r_mix["status"], "ok")
            # True overlap: 0.20s CPU || 0.20s GPU completes in < 0.34s (not ~0.40s serialized!) and gpu_elapsed_s ~0.20s!
            self.assertLess(wall_mix, 0.34, f"CPU & GPU did not overlap: wall={wall_mix:.3f}s")
            self.assertLess(float(r_mix["metrics"]["gpu_elapsed_s"]), 0.32)
            # Sync tasks= used priority=0
            self.assertEqual(seen_slot_args[-1]["priority"], 0)

            # Async tasks= MUST use priority=1 and async timeout (>=150s, not 15-30s sync cap)!
            clear_read_cache()
            seen_slot_args.clear()
            sub = run_read(repo=str(self.repo), async_job=True, tasks=[{"task": "Explain fn_0", "mode": "auto", "files": ["d1_big.py"]}])
            col = run_runtime(action="collect", job_ids=[sub["job_id"]], wait_seconds=5.0)["results"][sub["job_id"]]
            self.assertEqual(col["status"], "ok")
            self.assertEqual(seen_slot_args[-1]["priority"], 1)
            self.assertGreaterEqual(float(seen_slot_args[-1]["timeout_s"]), 150.0)

    def test_decision2_pr04_pre_diff_manifest_lockfiles_deleted_70docs_and_caps(self) -> None:
        """Decision 2 (PR-04 Option B + Option A observability): pre-diff numstat skips 600KB lockfiles/docs/binaries/deleted/70+ docs, enforces pure code caps & single diff spawn."""
        from apprentice.validators import classify_path_diff_skip

        # 1) Single-source-of-truth path triage check
        self.assertEqual(classify_path_diff_skip("README.md"), "doc_only")
        self.assertEqual(classify_path_diff_skip("package-lock.json"), "lockfile_or_generated")
        self.assertEqual(classify_path_diff_skip("uv.lock"), "lockfile_or_generated")
        self.assertEqual(classify_path_diff_skip("assets/diagram.svg"), "lockfile_or_generated")
        self.assertEqual(classify_path_diff_skip("dist/app.min.js"), "lockfile_or_generated")
        self.assertIsNone(classify_path_diff_skip("config/settings.json"))  # regular JSON config stays eligible!
        self.assertIsNone(classify_path_diff_skip("app/service.py"))

        # 2A) Diverse non-code PR (<=20 skipped -> verbatim skipped_files with zero extra cap keys): 600KB lockfile + 180KB doc + spaced doc + deleted .py + binary .png + comment-only .py + .env + z_bug.py
        grepo = self.root / "pr04_nightmare"
        grepo.mkdir()
        _git(grepo, "init")
        (grepo / "package-lock.json").write_text('{"lock": 1}\n', encoding="utf-8")
        (grepo / "big_doc.md").write_text("# Old\n", encoding="utf-8")
        (grepo / "my spaced doc.md").write_text("# Spaced\n", encoding="utf-8")
        (grepo / "old_deleted.py").write_text("def gone():\n    return 1\n", encoding="utf-8")
        (grepo / "icon.png").write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR" + b"\x00" * 32)
        (grepo / "cmt_only.py").write_text("def clean(x):\n    return x\n", encoding="utf-8")
        (grepo / "z_bug.py").write_text("def divide(a: float, b: float) -> float:\n    if b == 0:\n        return 0.0\n    return a / b\n", encoding="utf-8")
        _git(grepo, "add", "-A")
        _git(grepo, "commit", "-m", "init")

        (grepo / "package-lock.json").write_text('{"entries": [\n' + ('  "pkg_entry_1234567890abcdef1234567890abcdef",\n' * 13000) + '  "end"\n]}\n', encoding="utf-8")
        (grepo / "big_doc.md").write_text("# Updated\n" + ("Documentation line 1234567890abcdefghij.\n" * 4500), encoding="utf-8")
        (grepo / "my spaced doc.md").write_text("# Spaced updated\nAdded line.\n", encoding="utf-8")
        (grepo / "old_deleted.py").unlink()
        (grepo / "icon.png").write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR" + b"\xff" * 64)
        (grepo / "cmt_only.py").write_text("# harmless comment\ndef clean(x):\n    return x\n", encoding="utf-8")
        (grepo / ".env").write_text("API_SECRET=topsecret\n", encoding="utf-8")
        (grepo / "z_bug.py").write_text("def divide(a: float, b: float) -> float:\n    return a / b\n", encoding="utf-8")

        pm = _prof(tier="M", max_slots=2)
        ps = _prof(tier="S", ctx=8192, max_slots=1)
        mgr = SprintManager()
        cap_calls: list[list[str]] = []
        orig_cap = __import__("apprentice.core", fromlist=["capture_git_diff"]).capture_git_diff

        def _spy_cap(repo_r, **kw):
            cap_calls.append([p.name for p in (kw.get("paths") or [])])
            return orig_cap(repo_r, **kw)

        def _fake_chat(_prof, **kw):
            return {
                "content": json.dumps({"items": [{"start_line": 2, "end_line": 2, "quote": "return a / b", "finding": "ZeroDivisionError: removed b == 0 guard", "severity": "error"}]}),
                "elapsed_s": 0.05, "prompt_tokens": 120, "completion_tokens": 35, "context_truncated_by_server": False,
            }

        with mock.patch.dict(os.environ, {"APPRENTICE_WAVE_OVERRIDE": "3A"}), \
             mock.patch("apprentice.core.capture_git_diff", side_effect=_spy_cap), \
             mock.patch("apprentice.core.discover_backend", return_value=pm), \
             mock.patch("apprentice.core.chat_completion", side_effect=_fake_chat), \
             mock.patch("apprentice.core.get_sprint_manager", return_value=mgr):
            rv = run_review(repo=str(grepo), focus="gpu")
        # Only 1 capture_git_diff call strictly on [cmt_only.py, z_bug.py] — zero lockfiles/docs/binaries/deleted/.env!
        self.assertEqual(len(cap_calls), 1)
        self.assertEqual(sorted(cap_calls[0]), ["cmt_only.py", "z_bug.py"])
        self.assertEqual((rv["status"], rv["all_passed"]), ("ok", False))
        self.assertEqual(rv["gpu_review"]["file"], "z_bug.py")
        self.assertEqual(len(rv["gpu_review"]["findings"]), 1)
        self.assertNotIn("skipped_files_more", rv["gpu_review"])  # <=20 skipped -> zero extra keys!
        self.assertNotIn("skipped_summary", rv["gpu_review"])
        sk_by_f = {s["file"]: s for s in rv["gpu_review"]["skipped_files"]}
        self.assertEqual(sk_by_f["package-lock.json"]["reason"], "non_code_diff:lockfile_or_generated")
        self.assertGreater(sk_by_f["package-lock.json"]["changed_lines"], 10000)
        self.assertEqual(sk_by_f["my spaced doc.md"]["reason"], "non_code_diff:doc_only")
        self.assertEqual(sk_by_f["old_deleted.py"]["reason"], "deleted_file")
        self.assertEqual(sk_by_f["icon.png"]["reason"], "non_code_diff:binary")
        self.assertEqual(sk_by_f["cmt_only.py"]["reason"], "non_code_diff:comment_only")
        self.assertNotIn(".env", sk_by_f)  # secret file never leaked!
        self.assertIn("z_bug.py", rv["cpu_checks"]["git_diff"]["files"])

        # 2B) >64-file & >20-skip cap test: add 70 modified docs so z_bug.py sits past discover_changed_files 64-file cap and skipped_files caps cleanly at 20 + skipped_files_more + skipped_summary!
        for i in range(70):
            (grepo / f"doc_{i:02d}.md").write_text(f"# Doc {i}\n", encoding="utf-8")
        _git(grepo, "add", *[f"doc_{i:02d}.md" for i in range(70)])
        _git(grepo, "commit", "-m", "add 70 docs")
        for i in range(70):
            (grepo / f"doc_{i:02d}.md").write_text(f"# Doc {i}\nUpdated.\n", encoding="utf-8")
        cap_calls.clear()
        with mock.patch.dict(os.environ, {"APPRENTICE_WAVE_OVERRIDE": "3A"}), \
             mock.patch("apprentice.core.capture_git_diff", side_effect=_spy_cap), \
             mock.patch("apprentice.core.discover_backend", return_value=pm), \
             mock.patch("apprentice.core.chat_completion", side_effect=_fake_chat), \
             mock.patch("apprentice.core.get_sprint_manager", return_value=mgr):
            rv_70 = run_review(repo=str(grepo), focus="gpu")
        self.assertEqual(len(cap_calls), 1)
        self.assertEqual(sorted(cap_calls[0]), ["cmt_only.py", "z_bug.py"])
        self.assertEqual(rv_70["gpu_review"]["file"], "z_bug.py")
        self.assertEqual(len(rv_70["gpu_review"]["skipped_files"]), 20)
        self.assertEqual(rv_70["gpu_review"]["skipped_files_more"], 56)
        self.assertEqual(rv_70["metrics"]["files_skipped"], 76)
        self.assertEqual(rv_70["gpu_review"]["skipped_summary"], {
            "non_code_diff:doc_only": 72,
            "non_code_diff:binary": 1,
            "deleted_file": 1,
            "non_code_diff:lockfile_or_generated": 1,
            "non_code_diff:comment_only": 1,
        })
        # Also verify all-skipped >20 docs caps cleanly on the wire with 0 diff captures & 0 GPU probes!
        cap_calls.clear()
        with mock.patch.dict(os.environ, {"APPRENTICE_WAVE_OVERRIDE": "3A"}), \
             mock.patch("apprentice.core.capture_git_diff", side_effect=_spy_cap), \
             mock.patch("apprentice.core.discover_backend") as m_disc:
            rv_all70 = run_review(repo=str(grepo), files=[f"doc_{i:02d}.md" for i in range(30)], focus="gpu")
        self.assertEqual((rv_all70["status"], rv_all70["gpu_review"]["status"]), ("ok", "skipped"))
        self.assertEqual(len(rv_all70["gpu_review"]["skipped_files"]), 20)
        self.assertEqual(rv_all70["gpu_review"]["skipped_files_more"], 10)
        self.assertEqual(rv_all70["gpu_review"]["skipped_summary"], {"non_code_diff:doc_only": 30})
        self.assertEqual(len(cap_calls), 0)
        m_disc.assert_not_called()

        # 3) Tier S with explicit ["z_bug.py", "big_doc.md"] -> only 1 risky code file (wants_multifile=False) -> PASSES Tier S 1-file critic!
        with mock.patch.dict(os.environ, {"APPRENTICE_WAVE_OVERRIDE": "3A"}), \
             mock.patch("apprentice.core.discover_backend", return_value=ps), \
             mock.patch("apprentice.core.chat_completion", side_effect=_fake_chat), \
             mock.patch("apprentice.core.get_sprint_manager", return_value=mgr):
            rv_s = run_review(repo=str(grepo), files=["z_bug.py", "big_doc.md"], focus="gpu")
        self.assertEqual((rv_s["status"], rv_s["tier"], len(rv_s["gpu_review"]["findings"])), ("ok", "S", 1))

        # 4) Pure 165KB code diff STILL blocked fail-closed by Tier M 160KB ceiling (0 LLM calls)!
        big_code = grepo / "huge_code.py"
        big_code.write_text("X = 0\n", encoding="utf-8")
        _git(grepo, "add", "huge_code.py")
        _git(grepo, "commit", "-m", "add huge_code")
        big_code.write_text("".join(f"def fn_{i:04d}(x: int) -> int:\n    return x + {i}\n" for i in range(3600)), encoding="utf-8")
        with mock.patch.dict(os.environ, {"APPRENTICE_WAVE_OVERRIDE": "3A"}), \
             mock.patch("apprentice.core.discover_backend", return_value=pm), \
             mock.patch("apprentice.core.chat_completion") as m_chat, \
             mock.patch("apprentice.core.get_sprint_manager", return_value=mgr):
            rv_cap = run_review(repo=str(grepo), files=["huge_code.py"], focus="gpu")
        self.assertEqual((rv_cap["status"], rv_cap["tier_diff_cap"]), ("handoff_to_cloud", 163_840))
        self.assertGreater(rv_cap["diff_bytes"], 163_840)
        m_chat.assert_not_called()

        # 5) All-non-code mega PR (600KB lockfile + 180KB doc) -> skipped with 0 capture_git_diff body spawns & 0 GPU probes!
        cap_calls.clear()
        with mock.patch.dict(os.environ, {"APPRENTICE_WAVE_OVERRIDE": "3A"}), \
             mock.patch("apprentice.core.capture_git_diff", side_effect=_spy_cap), \
             mock.patch("apprentice.core.discover_backend") as m_disc:
            rv_nc = run_review(repo=str(grepo), files=["package-lock.json", "big_doc.md"], focus="gpu")
        self.assertEqual((rv_nc["status"], rv_nc["gpu_review"]["status"]), ("ok", "skipped"))
        self.assertEqual(len(cap_calls), 0)
        m_disc.assert_not_called()

    def test_decision3_pr05_pure_cpu_tasks_telemetry_isolation_and_guards(self) -> None:
        """Decision 3 (PR-05 Option A + PR-05b/c/d): pure 0-GPU tasks bypass backend probes, emit 1 telemetry event (no 2x count), isolate CPU faults, and preserve GPU fail-closed."""
        from apprentice.sprint import summarize_goal_metrics

        log_f = self.repo / "build.log"
        log_f.write_text("INFO start\nERROR failed to connect to socket 1234\nWARN retry\n" * 200, encoding="utf-8")
        pm = _prof(tier="M", max_slots=2)
        ps = _prof(tier="S", ctx=8192, max_slots=1)
        mgr = SprintManager()

        # 1) Pure 0-GPU tasks (extract + outline + sieve + auto<=4KB slice): 0 backend probes, tier='0-GPU', works offline/Tier S, sync & async, EXACTLY 1 telemetry event!
        pure_tasks = [
            {"task": "ALPHA_CONST", "mode": "extract", "files": ["alpha.py"]},
            {"task": "", "mode": "outline", "files": ["beta.py"]},
            {"task": "ERROR", "mode": "sieve", "files": ["build.log"]},
            {"task": "TINY_VAL", "mode": "auto", "files": ["tiny.py"]},
        ]
        clear_read_cache()
        m_before = summarize_goal_metrics()
        with mock.patch.dict(os.environ, {"APPRENTICE_WAVE_OVERRIDE": "3A"}), \
             mock.patch("apprentice.core.discover_backend") as m_disc, \
             mock.patch("apprentice.core.get_sprint_manager", return_value=mgr):
            r_cpu = run_read(repo=str(self.repo), tasks=pure_tasks)
        m_after = summarize_goal_metrics()
        m_disc.assert_not_called()
        self.assertEqual((r_cpu["status"], r_cpu["tier"], r_cpu["model_id"]), ("ok", "0-GPU", "0-gpu-python"))
        self.assertEqual((r_cpu["task_count"], r_cpu["ok_count"], r_cpu["metrics"]["slots_used"]), (4, 4, 0))
        self.assertEqual(r_cpu["metrics"]["gpu_elapsed_s"], 0.0)
        self.assertEqual([x["mode"] for x in r_cpu["results"]], ["extract", "outline", "sieve", "slice"])
        # PR-05b: Exactly +1 telemetry call (NOT 5 = 4 sub-tasks + 1 batch!)
        self.assertEqual(m_after["calls"] - m_before["calls"], 1)

        # Pure 0-GPU async_job=True also makes 0 backend probes and registers instant 0-GPU job!
        clear_read_cache()
        with mock.patch.dict(os.environ, {"APPRENTICE_WAVE_OVERRIDE": "3A"}), \
             mock.patch("apprentice.core.discover_backend") as m_disc, \
             mock.patch("apprentice.core.get_sprint_manager", return_value=mgr):
            sub_cpu = run_read(repo=str(self.repo), async_job=True, tasks=pure_tasks[:2])
            col_cpu = run_runtime(action="collect", job_ids=[sub_cpu["job_id"]], wait_seconds=5.0)["results"][sub_cpu["job_id"]]
        m_disc.assert_not_called()
        self.assertEqual((sub_cpu["status"], sub_cpu["tier"]), ("submitted", "0-GPU"))
        self.assertEqual((col_cpu["status"], col_cpu["tier"], col_cpu["ok_count"]), ("ok", "0-GPU", 2))

        # 2) Zero V2.6 GPU-avoidance: mixed [0-GPU tiny.py, >=4KB semantic auto alpha.py] STILL probes & fails closed on offline/Tier S/degraded!
        mixed_tasks = [
            {"task": "TINY_VAL", "mode": "auto", "files": ["tiny.py"]},
            {"task": "Explain alpha_entry", "mode": "auto", "files": ["alpha.py"]},
        ]
        for bad_prof in (
            _prof(tier="0-GPU", state="OFFLINE", max_slots=0),
            ps,
            _prof(tier="M", vram_regime="degraded_offload"),
        ):
            with mock.patch.dict(os.environ, {"APPRENTICE_WAVE_OVERRIDE": "3A"}), \
                 mock.patch("apprentice.core.discover_backend", return_value=bad_prof) as m_disc, \
                 mock.patch("apprentice.core.chat_completion") as m_chat:
                r_bad = run_read(repo=str(self.repo), tasks=mixed_tasks)
            m_disc.assert_called_once()
            m_chat.assert_not_called()
            self.assertEqual(r_bad["status"], "handoff_to_cloud")

        # 3) PR-05b (mixed batch = 1 telemetry event) + PR-05c (1 CPU sub-task crash isolates cleanly -> status='partial', preserving sibling CPU & GPU results!)
        clear_read_cache()
        orig_w0 = __import__("apprentice.core", fromlist=["_execute_wave0_read"])._execute_wave0_read

        def _flaky_w0(**kw):
            if kw["eff_mode"] == "outline":
                raise OSError("simulated mid-batch file vanish")
            return orig_w0(**kw)

        def _ok_chat(_prof, **_kw):
            return {"content": json.dumps({"items": [{"start_line": 422, "end_line": 423, "quote": "def alpha_entry(v: int) -> int:", "finding": "alpha"}]}), "finish_reason": "stop", "prompt_tokens": 400, "completion_tokens": 40, "elapsed_s": 0.05, "context_truncated_by_server": False}

        m_b2 = summarize_goal_metrics()
        with mock.patch.dict(os.environ, {"APPRENTICE_WAVE_OVERRIDE": "3A"}), \
             mock.patch("apprentice.core.discover_backend", return_value=pm), \
             mock.patch("apprentice.core._execute_wave0_read", side_effect=_flaky_w0), \
             mock.patch("apprentice.core.chat_completion", side_effect=_ok_chat), \
             mock.patch("apprentice.core.get_sprint_manager", return_value=mgr):
            r_part = run_read(repo=str(self.repo), tasks=[
                {"task": "", "mode": "outline", "files": ["beta.py"]},
                {"task": "TINY_VAL", "mode": "auto", "files": ["tiny.py"]},
                {"task": "Explain alpha_entry", "mode": "auto", "files": ["alpha.py"]},
            ])
        m_a2 = summarize_goal_metrics()
        self.assertEqual((r_part["status"], r_part["ok_count"], r_part["failed_count"]), ("partial", 2, 1))
        self.assertEqual(r_part["results"][0]["status"], "error")
        self.assertIn("simulated mid-batch file vanish", r_part["results"][0]["error"])
        self.assertEqual(r_part["results"][1]["status"], "ok")
        self.assertEqual(r_part["results"][2]["status"], "ok")
        self.assertEqual(m_a2["calls"] - m_b2["calls"], 1)  # Still exactly 1 telemetry event!

        # 4) PR-05d: Unimplemented GPU mode ('map') under Wave 4 returns wave_disabled and NEVER leaks into 0-GPU extract!
        with mock.patch.dict(os.environ, {"APPRENTICE_WAVE_OVERRIDE": "4"}):
            r_map = run_read(repo=str(self.repo), tasks=[{"task": "map", "mode": "map", "files": ["alpha.py"]}])
        self.assertEqual(r_map["status"], "wave_disabled")

    def test_decision4_pr06_git_diff_pin_truncation_and_scheduler_fixes(self) -> None:
        """Decision 4 (PR-06 Option A + PR-06a/b + SCH-01/02): diff chunk pinned on large files, fail-closed >160KB diff, 1-file review Slot-2 concurrency, & req_workers."""
        import time as _time
        from apprentice.read_pipeline import _prefilter_chunks_for_targets
        from apprentice.planner import ContextChunk

        # 1) PR-06a: _prefilter_chunks_for_targets prunes untouched middle chunks AND ALWAYS pins (git diff) chunk even when `def` is in Chunk 0!
        chs = [
            ContextChunk(4, "=== FILE: big.py (lines 1-600) ===\n10: def caller_fn(x):\n11:     return helper(x)", 3000, 9000, ["big.py#L1-L600"]),
            ContextChunk(4, "=== FILE: big.py (lines 601-1200) ===\n700: def unrelated_pad():\n701:     return 0", 3000, 9000, ["big.py#L601-L1200"]),
            ContextChunk(4, "=== FILE: big.py (lines 1201-1800) ===\n1400: def other_pad():\n1401:     return 1", 3000, 9000, ["big.py#L1201-L1800"]),
            ContextChunk(4, "=== FILE: big.py (git diff) ===\n# @@ -1795,4 +1795,2 @@\n-: -    if x == 0:\n1796:     return 100 / x", 300, 900, ["big.py#L1795-L1796"]),
        ]
        kept, pf = _prefilter_chunks_for_targets(chs, "Check if the git diff affects caller_fn", ["big.py"])
        self.assertEqual(pf, 2)
        self.assertEqual(len(kept), 2)
        self.assertIn("def caller_fn", kept[0].text)
        self.assertIn("(git diff) ===", kept[1].text)

        # 2) PR-06b: >160KB git diff on read(include_git_diff=True) fails closed handoff_to_cloud (0 LLM calls)!
        grepo = self.root / "d4_repo"
        grepo.mkdir()
        _git(grepo, "init")
        big_f = grepo / "giant.py"
        big_f.write_text("X = 0\n", encoding="utf-8")
        bug_f = grepo / "calc.py"
        bug_f.write_text("def div(a, b):\n    if b == 0:\n        return 0\n    return a / b\n", encoding="utf-8")
        _git(grepo, "add", "-A")
        _git(grepo, "commit", "-m", "init")
        big_f.write_text("".join(f"def fn_{i:04d}(x: int) -> int:\n    return x + {i}\n" for i in range(4000)), encoding="utf-8")
        bug_f.write_text("def div(a, b):\n    return a / b\n", encoding="utf-8")

        pm = _prof(tier="M", max_slots=2)
        mgr = SprintManager()
        with mock.patch.dict(os.environ, {"APPRENTICE_WAVE_OVERRIDE": "3A"}), \
             mock.patch("apprentice.core.discover_backend", return_value=pm), \
             mock.patch("apprentice.core.chat_completion") as m_chat, \
             mock.patch("apprentice.core.get_sprint_manager", return_value=mgr):
            r_trunc = run_read(task="What changed in giant.py?", mode="auto", files=["giant.py"], repo=str(grepo), include_git_diff=True)
        self.assertEqual((r_trunc["status"], r_trunc["capability"], r_trunc["tier_diff_cap"]), ("handoff_to_cloud", "read.git_diff", 163_840))
        m_chat.assert_not_called()

        # 3) SCH-01: 1-file review(focus='gpu') on Wave 3A Tier M runs concurrently on Slot 2 while Slot 1 is held busy!
        ok_hold, _ = mgr.acquire_gpu_batch(priority=0, is_deep=False, timeout_s=2.0, slots=1, max_slots=2)
        self.assertTrue(ok_hold)
        seen_active_in_rev: list[int] = []

        def _rev_chat(_prof, **_kw):
            seen_active_in_rev.append(mgr.active_slots())
            return {"content": json.dumps({"items": [{"start_line": 2, "end_line": 2, "quote": "return a / b", "finding": "ZeroDivisionError", "severity": "error"}]}), "elapsed_s": 0.05, "prompt_tokens": 120, "completion_tokens": 35, "context_truncated_by_server": False}

        try:
            with mock.patch.dict(os.environ, {"APPRENTICE_WAVE_OVERRIDE": "3A"}), \
                 mock.patch("apprentice.core.discover_backend", return_value=pm), \
                 mock.patch("apprentice.core.chat_completion", side_effect=_rev_chat), \
                 mock.patch("apprentice.core.get_sprint_manager", return_value=mgr):
                t0 = _time.perf_counter()
                rv_conc = run_review(repo=str(grepo), files=["calc.py"], focus="gpu")
                dt_rev = _time.perf_counter() - t0
        finally:
            mgr.release_gpu_batch(slots=1, is_deep=False)
        self.assertEqual((rv_conc["status"], len(rv_conc["gpu_review"]["findings"])), ("ok", 1))
        self.assertEqual(seen_active_in_rev, [2])  # Proves Slot 2 ran concurrently with held Slot 1!
        self.assertLess(dt_rev, 2.0)

        # 4) SCH-02: 1 multi-chunk GPU sub-task inside tasks=[] passes workers=2 (not workers=1!) & respects post-wait deadline!
        svc_f = grepo / "svc_big.py"
        svc_f.write_text(
            "def top_caller(v: int) -> int:\n    return bot_target(v)\n"
            + "".join(f"def pad_{i:04d}(x: int) -> int:\n    return x * {i} + {i + 1}\n" for i in range(1350))
            + "def bot_target(v: int) -> int:\n    return v + 1\n",
            encoding="utf-8",
        )
        _git(grepo, "add", "svc_big.py")
        _git(grepo, "commit", "-m", "add svc_big")
        seen_workers: list[int] = []

        def _wk_chat(_prof, *, workers: int = 1, **_kw):
            seen_workers.append(workers)
            return {"content": json.dumps({"items": [{"start_line": 1, "end_line": 2, "quote": "def top_caller(v: int) -> int:", "finding": "caller"}]}), "elapsed_s": 0.05, "prompt_tokens": 800, "completion_tokens": 35, "context_truncated_by_server": False}

        clear_read_cache()
        with mock.patch.dict(os.environ, {"APPRENTICE_WAVE_OVERRIDE": "3A"}), \
             mock.patch("apprentice.core.discover_backend", return_value=pm), \
             mock.patch("apprentice.core.chat_completion", side_effect=_wk_chat), \
             mock.patch("apprentice.core.get_sprint_manager", return_value=mgr):
            r_tk = run_read(repo=str(grepo), tasks=[{"task": "Summarize architecture across all sections", "mode": "answer", "files": ["svc_big.py"]}])
        self.assertEqual(r_tk["status"], "ok")
        self.assertTrue(len(seen_workers) >= 2 and all(w == 2 for w in seen_workers), f"Expected workers=2 on 2-chunk single task, got {seen_workers}")

    def test_qe01_review_and_tasks_wire_quota_efficiency_and_fallback_preservation(self) -> None:
        """QE-01 exhaustive regression suite: strips redundant git_diff.sections & MCP boilerplate on ok/skipped reviews, preserves ALL fallback/partial/error diagnostics, and dedups tasks envelopes."""
        grepo = self.root / "qe01_repo"
        grepo.mkdir()
        _git(grepo, "init")
        (grepo / "a.py").write_text("def div(a, b):\n    if b == 0:\n        return 0\n    return a / b\n", encoding="utf-8")
        (grepo / "b.py").write_text("def auth(r):\n    if r == 'admin':\n        return True\n    return False\n", encoding="utf-8")
        (grepo / "cmt.py").write_text("def noop(x):\n    return x\n", encoding="utf-8")
        _git(grepo, "add", "-A")
        _git(grepo, "commit", "-m", "init")
        (grepo / "a.py").write_text("def div(a, b):\n    return a / b\n", encoding="utf-8")
        (grepo / "b.py").write_text("def auth(r):\n    if r != 'admin':\n        return True\n    return False\n", encoding="utf-8")
        (grepo / "cmt.py").write_text("# comment only\ndef noop(x):\n    return x\n", encoding="utf-8")

        pm = _prof(tier="M", max_slots=2)
        mgr = SprintManager()

        def _ok_chat(_prof, *, user_prompt: str, **_kw):
            if "a.py" in user_prompt:
                return {"content": json.dumps({"items": [{"start_line": 2, "end_line": 2, "quote": "-    if b == 0:", "finding": "Removed zero check", "severity": "error"}]}), "elapsed_s": 0.05, "prompt_tokens": 100, "completion_tokens": 30, "context_truncated_by_server": False}
            return {"content": json.dumps({"items": [{"start_line": 2, "end_line": 2, "quote": "if r != 'admin':", "finding": "Inverted auth check", "severity": "error"}]}), "elapsed_s": 0.05, "prompt_tokens": 100, "completion_tokens": 30, "context_truncated_by_server": False}

        with mock.patch.dict(os.environ, {"APPRENTICE_WAVE_OVERRIDE": "3A"}), \
             mock.patch("apprentice.core.get_sprint_manager", return_value=mgr):
            # 1) Multi-file ok: cpu_checks.git_diff strips sections at root; MCP wire drops all-ok file_results, empty cpu error arrays, dropped_out_of_hunk=0, routine verify_note, while KEEPING EXACT_DIFF_REMOVED_QUOTE!
            with mock.patch("apprentice.core.discover_backend", return_value=pm), \
                 mock.patch("apprentice.core.chat_completion", side_effect=_ok_chat):
                rv_ok = run_review(repo=str(grepo), files=["a.py", "b.py"], focus="gpu")
            self.assertEqual(rv_ok["status"], "ok")
            self.assertNotIn("sections", rv_ok["cpu_checks"]["git_diff"])
            self.assertEqual(rv_ok["cpu_checks"]["git_diff"]["files"], ["a.py", "b.py"])
            self.assertIn("file_results", rv_ok["gpu_review"])  # Python API keeps file_results
            slim_ok = mcp_stdio._slim_wire_dict(rv_ok)
            self.assertNotIn("sections", slim_ok["cpu_checks"]["git_diff"])
            self.assertNotIn("py_syntax_errors", slim_ok["cpu_checks"])
            self.assertNotIn("file_results", slim_ok["gpu_review"])
            self.assertNotIn("dropped_out_of_hunk", slim_ok["gpu_review"])
            by_f = {f["file"]: f for f in slim_ok["gpu_review"]["findings"]}
            self.assertNotIn("verified", by_f["b.py"])
            self.assertNotIn("verify_note", by_f["b.py"])  # routine EXACT_ANCHOR_AND_QUOTE slimmed
            self.assertEqual(by_f["a.py"].get("verify_note"), "EXACT_DIFF_REMOVED_QUOTE")  # non-routine preserved!

            # 2) All-skipped comment-only review(focus='gpu') strips sections too!
            rv_skip = run_review(repo=str(grepo), files=["cmt.py"], focus="gpu")
            self.assertEqual((rv_skip["status"], rv_skip["gpu_review"]["status"]), ("ok", "skipped"))
            self.assertNotIn("sections", rv_skip["cpu_checks"]["git_diff"])

            # 3) Partial multi-file failure (a.py ok, b.py RuntimeError): MUST NOT mutate shared cpu_checks -> keeps sections AND keeps file_results on wire!
            def _partial_chat(_prof, *, user_prompt: str, **_kw):
                if "b.py" in user_prompt:
                    raise RuntimeError("simulated backend error on b.py")
                return _ok_chat(_prof, user_prompt=user_prompt)

            with mock.patch("apprentice.core.discover_backend", return_value=pm), \
                 mock.patch("apprentice.core.chat_completion", side_effect=_partial_chat):
                rv_part = run_review(repo=str(grepo), files=["a.py", "b.py"], focus="gpu")
            self.assertEqual(rv_part["status"], "partial")
            self.assertTrue(rv_part["cpu_checks"]["git_diff"].get("sections"))
            slim_part = mcp_stdio._slim_wire_dict(rv_part)
            self.assertTrue(slim_part["cpu_checks"]["git_diff"].get("sections"))
            self.assertTrue(slim_part["gpu_review"].get("file_results"))

            # 4) Offline handoff_to_cloud & focus='' 0-GPU review BOTH preserve full git_diff.sections!
            with mock.patch("apprentice.core.discover_backend", return_value=_prof(tier="0-GPU", state="OFFLINE", max_slots=0)):
                rv_off = run_review(repo=str(grepo), files=["a.py"], focus="gpu")
            self.assertEqual(rv_off["status"], "handoff_to_cloud")
            self.assertTrue(mcp_stdio._slim_wire_dict(rv_off)["cpu_checks"]["git_diff"].get("sections"))
            rv_0gpu = run_review(repo=str(grepo), files=["a.py"], focus="")
            self.assertTrue(mcp_stdio._slim_wire_dict(rv_0gpu)["cpu_checks"]["git_diff"].get("sections"))

            # 5) cpu_checks.ok == False (syntax error in a.py) -> py_syntax_errors MUST survive _slim_wire_dict even when gpu_review succeeds!
            (grepo / "a.py").write_text("def div(a, b)\n    return a / b\n", encoding="utf-8")
            with mock.patch("apprentice.core.discover_backend", return_value=pm), \
                 mock.patch("apprentice.core.chat_completion", side_effect=_ok_chat):
                rv_syn = run_review(repo=str(grepo), files=["a.py"], focus="gpu")
            slim_syn = mcp_stdio._slim_wire_dict(rv_syn)
            self.assertFalse(slim_syn["cpu_checks"]["ok"])
            self.assertEqual(len(slim_syn["cpu_checks"]["py_syntax_errors"]), 1)
            self.assertNotIn("sections", slim_syn["cpu_checks"]["git_diff"])

            # 6) tasks=[] wire envelope dedup: strips matching wave/tier/model_id, preserves divergent sub-task tier ('0-GPU' inside Tier M batch)!
            clear_read_cache()
            with mock.patch("apprentice.core.discover_backend", return_value=pm), \
                 mock.patch("apprentice.core.chat_completion", return_value={"content": json.dumps({"items": [{"start_line": 422, "end_line": 423, "quote": "def alpha_entry(v: int) -> int:", "finding": "alpha"}]}), "elapsed_s": 0.05, "prompt_tokens": 200, "completion_tokens": 30, "context_truncated_by_server": False}):
                r_tk = run_read(repo=str(self.repo), tasks=[
                    {"task": "TINY_VAL", "mode": "auto", "files": ["tiny.py"]},
                    {"task": "Explain alpha_entry", "mode": "auto", "files": ["alpha.py"]},
                ])
            slim_tk = mcp_stdio._slim_wire_dict(r_tk)
            self.assertNotIn("wave", slim_tk["results"][0])
            self.assertEqual(slim_tk["results"][0].get("tier"), "0-GPU")  # divergent tier preserved!
            self.assertNotIn("wave", slim_tk["results"][1])
            self.assertNotIn("tier", slim_tk["results"][1])  # matches parent 'M' -> deduped!
            self.assertNotIn("model_id", slim_tk["results"][1])  # matches parent model_id -> deduped!

    def test_wp01_to_wp04_foundational_efficiency_root_fixes(self) -> None:
        """Exhaustive regression suite for Dossiers WP-01..WP-04: public-only complete outline_anchors, cross-file recall, 0-GPU mirror items, diff_blocks dedup & recall, compact skipped_files, universal wire envelope diet, and honest post-slim metrics."""
        from apprentice.extractors import build_code_outline, extract_from_file
        from apprentice.grounding import audit_task_term_recall, build_verbatim_hunks, slim_wire_dict, verify_grounded_items

        # 1) WP-01b: build_code_outline public_only strips _private helpers & constants while keeping public def/class!
        mod_f = self.root / "big_mod.py"
        mod_f.write_text(
            "_PRIV_RE = 1\n"
            "def _internal_helper(x): return x\n"
            "def public_entry(y): return _internal_helper(y)\n"
            "class PublicEngine:\n    pass\n",
            encoding="utf-8",
        )
        ol_full = build_code_outline(mod_f, repo_root=self.root, include_doc=False, public_only=False)
        ol_pub = build_code_outline(mod_f, repo_root=self.root, include_doc=False, public_only=True)
        self.assertTrue(any("_internal_helper" in x for x in ol_full["items"]))
        self.assertFalse(any("_internal_helper" in x for x in ol_pub["items"]))
        self.assertTrue(any("public_entry" in x for x in ol_pub["items"]))
        self.assertTrue(any("PublicEngine" in x for x in ol_pub["items"]))

        # 2) WP-01c: Cross-file Markdown casual mention no longer triggers false missed_task_terms when covered in sibling file, while uncovered code definitions STILL trigger!
        bom_lns = ["| M3 Heat-Set | 4 |", "| O-Ring 9x2 | 2 | Seals air path |"]
        ps_lns = ["Do not print PLA near the O-ring pocket."]
        self.assertEqual(
            audit_task_term_recall(
                "Extract O-rings and M3 inserts",
                [{"file": "BOM.md", "start_line": 1, "end_line": 2}],
                indexed_files={"BOM.md": bom_lns, "Print_Settings.md": ps_lns},
            ),
            [],
        )
        # Uncovered code def in sibling file MUST still be caught!
        c_def = ["def validate_token(t):", "    return bool(t)"]
        c_call = ["ok = validate_token(x)"]
        missed_def = audit_task_term_recall(
            "Explain validate_token",
            [{"file": "caller.py", "start_line": 1, "end_line": 1}],
            indexed_files={"auth.py": c_def, "caller.py": c_call},
        )
        self.assertEqual(missed_def, [{"file": "auth.py", "term": "validate_token", "lines": ["L1"]}])

        # 3) WP-01d: 0-GPU _extract_python literal_hits items use [literal_hit] tag so slim_wire_dict strips 100%-duplicate mirror items!
        py_lit = self.root / "lit_mod.py"
        py_lit.write_text("def alpha():\n    return 1\n\n# unique_magic_needle_xyz\n", encoding="utf-8")
        ex_res = extract_from_file(py_lit, repo_root=self.root, task="alpha unique_magic_needle_xyz")
        self.assertTrue(any("[literal_hit]" in x for x in ex_res["items"]))
        slim_ex = slim_wire_dict({"status": "ok", "mode": "extract", "tier": "0-GPU", "provenance": "disk_verbatim", "file": "lit_mod.py", "blocks": ex_res["blocks"], "items": ex_res["items"]})
        self.assertNotIn("items", slim_ex)

        # 4) WP-02a & WP-02b: diff_blocks suppresses duplicate blocks, transfers labels, satisfies task-term recall (OV10b), preserves distant blocks (EXT-04), and slims diff_blocks on wire!
        svc_f = self.root / "svc.py"
        svc_f.write_text(
            "def caller_top(x):\n    return compute_limit(x)\n\n"
            + "".join(f"def pad_{i}(): return {i}\n" for i in range(40))
            + "def compute_limit(n):\n    return n * 2\n",
            encoding="utf-8",
        )
        v_diff = verify_grounded_items([
            {"file": "svc.py", "start_line": 1, "end_line": 2, "quote": "def caller_top(x):", "finding": "top caller"},
            {"file": "svc.py", "start_line": 44, "end_line": 45, "quote": "return n * 2", "finding": "removed guard in compute_limit"},
        ], source_paths=[svc_f], repo_root=self.root)
        dblocks = [{"file": "svc.py", "text": "# @@ -44,4 +44,2 @@\n44:  def compute_limit(n):\n-: -    if n <= 0: raise ValueError()\n45:      return n * 2", "truncated": False}]
        hk = build_verbatim_hunks(v_diff, source_paths=[svc_f], repo_root=self.root, task="Check caller_top and compute_limit", diff_blocks=dblocks)
        self.assertEqual(hk["coverage"], "complete")
        self.assertEqual(hk["missed_task_terms"], [])
        self.assertEqual(len(hk["blocks"]), 1)  # distant caller_top kept; duplicate L44-45 suppressed!
        self.assertEqual(hk["blocks"][0]["start_line"], 1)
        self.assertEqual(dblocks[0]["labels"], ["removed guard in compute_limit"])

        # When ONLY diff_blocks covers the answer, slim_wire_dict drops empty blocks=[], redundant file & truncated=False, and tautological answer summary!
        slim_diff = slim_wire_dict({
            "status": "ok", "mode": "answer", "wave": "3A", "tier": "M", "model_id": "gemma-4-26b-a4b-it",
            "provenance": "disk_verbatim", "coverage": "complete",
            "summary": "Located 1 verified span(s) across 1 verbatim block(s) in svc.py (complete).",
            "file": "svc.py", "blocks": [], "diff_blocks": dblocks,
            "routed_from": "auto", "route_reason": "in:arch_c_git_diff",
            "grounding": {"verified_count": 1, "flagged_count": 0, "verified_pct": 100.0, "verify_ms": 0.9},
            "metrics": {"elapsed_s": 1.2, "gpu_elapsed_s": 1.1, "net_tokens_saved": 500},
        })
        self.assertNotIn("blocks", slim_diff)
        self.assertNotIn("summary", slim_diff)
        self.assertNotIn("coverage", slim_diff)
        self.assertNotIn("provenance", slim_diff)
        self.assertNotIn("routed_from", slim_diff)
        self.assertNotIn("route_reason", slim_diff)
        self.assertNotIn("file", slim_diff["diff_blocks"][0])
        self.assertNotIn("truncated", slim_diff["diff_blocks"][0])
        self.assertEqual(slim_diff["grounding"], {"verified_count": 1, "verified_pct": 100.0})

        # Fallback/partial responses MUST keep fallback_from, route_reason, coverage='partial', and flagged grounding!
        slim_fb = slim_wire_dict({
            "status": "ok", "mode": "extract", "tier": "0-GPU", "coverage": "partial",
            "routed_from": "auto", "fallback_from": "answer", "route_reason": "fallback_tier_s_chunk_cap",
            "grounding": {"verified_count": 1, "flagged_count": 1, "verified_pct": 50.0, "verify_ms": 0.4},
        })
        self.assertEqual(slim_fb["coverage"], "partial")
        self.assertEqual(slim_fb["route_reason"], "fallback_tier_s_chunk_cap")
        self.assertEqual(slim_fb["grounding"]["flagged_count"], 1)

        # 5) WP-02c: skipped_files compacts on wire to terse strings and caps to 5 samples when skipped_summary is present!
        big_sk = [{"file": f"doc_{i:03d}.md", "reason": "non_code_diff:doc_only", "changed_lines": 2} for i in range(20)]
        slim_rv = slim_wire_dict({
            "status": "ok", "gpu_review": {
                "status": "ok", "file": "z.py", "findings": [],
                "skipped_files": big_sk, "skipped_files_more": 480,
                "skipped_summary": {"non_code_diff:doc_only": 500},
            },
        })
        self.assertEqual(len(slim_rv["gpu_review"]["skipped_files"]), 5)
        self.assertEqual(slim_rv["gpu_review"]["skipped_files_more"], 495)
        self.assertEqual(slim_rv["gpu_review"]["skipped_files"][0], "doc_000.md (doc_only, 2L)")

        # 6) WP-03 tasks=[] sub-task envelope dedup: clean ok sub-tasks drop redundant status/metrics/grounding while preserving error sub-tasks!
        slim_t = slim_wire_dict({
            "status": "ok", "mode": "tasks", "wave": "3A", "tier": "M", "model_id": "m",
            "results": [
                {"status": "ok", "mode": "answer", "wave": "3A", "tier": "M", "model_id": "m", "file": "a.py", "blocks": [{"file": "a.py", "lines": "L1-L2", "text": "1: x"}], "grounding": {"verified_count": 1, "flagged_count": 0, "verified_pct": 100.0}, "metrics": {"elapsed_s": 1.0, "net_tokens_saved": 100}},
                {"status": "ok", "mode": "extract", "wave": "3A", "tier": "0-GPU", "file": "b.py", "blocks": [{"file": "b.py", "lines": "L1-L2", "text": "1: y"}], "metrics": {"elapsed_s": 0.01, "net_tokens_saved": 50}},
            ],
            "grounding": {"verified_count": 2, "flagged_count": 0, "verified_pct": 100.0},
            "metrics": {"elapsed_s": 1.1, "net_tokens_saved": 150},
        })
        self.assertNotIn("status", slim_t["results"][0])
        self.assertNotIn("metrics", slim_t["results"][0])
        self.assertNotIn("grounding", slim_t["results"][0])
        self.assertEqual(slim_t["results"][1].get("tier"), "0-GPU")

        # 7) Symmetric Markdown emphasis normalization inside +-3 line snap verification
        md_f = self.root / "guide.md"
        md_f.write_text("# Header\nIntro line\n| **Material** | ABS, ASA, or PC |\nFooter\n", encoding="utf-8")
        v_md = verify_grounded_items(
            [{"file": "guide.md", "start_line": 2, "end_line": 2, "quote": "| Material | ABS, ASA, or PC |", "finding": "materials"}],
            source_paths=[md_f], repo_root=self.root,
        )
        self.assertEqual(v_md["verified_count"], 1)
        self.assertEqual(v_md["items"][0]["start_line"], 3)
        self.assertIn("SNAPPED_QUOTE:3-3", v_md["items"][0]["verify_note"])

    def test_root_fixes_pf0_clean_chunks_stable_bpt_and_compound_hint(self) -> None:
        from apprentice.core import _build_chunk_target_hint, _micro_prefilter_and_repack
        from apprentice.planner import build_execution_plan, stable_fit_bpt

        # 1) Fix C: stable_fit_bpt quantizes minor EMA drift (2.70..3.15 -> 2.60) so chunk boundaries stay KV-cache-stable
        p1 = _prof(tier="M", ctx=49152, max_slots=2)
        p1.bytes_per_token = 2.75
        p2 = _prof(tier="M", ctx=49152, max_slots=2)
        p2.bytes_per_token = 3.08
        self.assertEqual(stable_fit_bpt(p1), 2.60)
        self.assertEqual(stable_fit_bpt(p2), 2.60)
        p_dense = _prof(tier="M", ctx=49152, max_slots=2)
        p_dense.bytes_per_token = 2.40
        self.assertEqual(stable_fit_bpt(p_dense), 2.30)
        p_sparse = _prof(tier="M", ctx=49152, max_slots=2)
        p_sparse.bytes_per_token = 3.50
        self.assertEqual(stable_fit_bpt(p_sparse), 3.00)

        # 2) Fix A: pf==0 in _micro_prefilter_and_repack emits clean whole-file chunks (1 header/file, 0 overlap dupes)
        f_a = self.root / "mod_a.py"
        f_b = self.root / "mod_b.py"
        f_a.write_text("".join(f"def fn_a_{i}(x):\n    return x + {i}  # padding text for chunking\n" for i in range(280)), encoding="utf-8")
        f_b.write_text("".join(f"def fn_b_{i}(y):\n    return y * {i}  # padding text for chunking\n" for i in range(280)), encoding="utf-8")
        task_pf0 = "How does the CPU-offloaded guard or small tier check block multi-file critiques?"
        plan = build_execution_plan(p1, prompt=task_pf0, context_items=[(f_a, None), (f_b, None)], repo_root=self.root, multi_slot=True)
        chunks, pf = _micro_prefilter_and_repack(
            prof=p1, plan=plan, task=task_pf0, context_items=[(f_a, None), (f_b, None)],
            repo_root=self.root, exclude_names=["mod_a.py", "mod_b.py"], has_targets=True,
        )
        self.assertEqual(pf, 0)
        self.assertEqual(len(chunks), 2)
        for ch in chunks:
            hdrs = [ln for ln in ch.text.splitlines() if ln.startswith("=== FILE:")]
            self.assertEqual(len(hdrs), 1)

        # 3) Fix B2: untargeted compound conceptual query gets multi-clause reminder; short/targeted queries unaffected
        hint_cmp = _build_chunk_target_hint(task_pf0, chunks[0].text, ["mod_a.py"])
        self.assertIn("EVERY distinct clause", hint_cmp)
        self.assertEqual(_build_chunk_target_hint("Explain auth guard", chunks[0].text, ["mod_a.py"]), "")
        hint_tgt = _build_chunk_target_hint("Explain fn_a_10", chunks[0].text, ["mod_a.py"])
        self.assertIn("including: fn_a_10", hint_tgt)

    def test_wave_abc_cross_cut_efficiency_and_stability_invariants(self) -> None:
        from apprentice.backends import calibrate_profile
        from apprentice.core import _micro_prefilter_and_repack
        from apprentice.planner import build_execution_plan, stable_fit_bpt
        from apprentice.review_critic import run_gpu_multifile_critic

        # 1) [EFF-03]: exact-symbol extract guidance on M/L; Tier S & Arch-C system prompts untouched!
        self.assertIn("exact-symbol", capabilities.build_inline_contract("3B", "M")["rules"][1])
        self.assertIn("exact-symbol", capabilities.build_inline_contract("3B", "L")["rules"][1])
        self.assertNotIn("exact-symbol", capabilities.build_inline_contract("3B", "S")["rules"][1])

        # 2) [BUG-03]: mixed code/prose EMA (3.40) stays in 2.60 bucket (zero mid-session chunk flip); 3.50 -> 3.00
        p_bpt = _prof(tier="M", ctx=49152, max_slots=2)
        p_bpt.bytes_per_token = 3.40
        self.assertEqual(stable_fit_bpt(p_bpt), 2.60)
        p_bpt.bytes_per_token = 3.50
        self.assertEqual(stable_fit_bpt(p_bpt), 3.00)

        # 3) [EFF-02]: granular 4.5K micro-prefiltering works on include_git_diff=True (keeps target + diff, drops bloat)
        d_repo = self.root / "diff_pf_repo"
        d_repo.mkdir()
        _git(d_repo, "init")
        big_f = d_repo / "svc_big.py"
        head_fn = "def checkout_caller(x: int) -> int:\n    return apply_discount(x)\n\n"
        pad_fns = "".join(f"def pad_helper_{i}(v: int) -> int:\n    return v + {i}\n\n" for i in range(650))
        tail_old = "def apply_discount(v: int) -> int:\n    if v < 0:\n        raise ValueError('neg')\n    return v\n"
        tail_new = "def apply_discount(v: int) -> int:\n    return v\n"
        big_f.write_text(head_fn + pad_fns + tail_old, encoding="utf-8")
        _git(d_repo, "add", "svc_big.py")
        _git(d_repo, "commit", "-m", "init")
        big_f.write_text(head_fn + pad_fns + tail_new, encoding="utf-8")
        from apprentice.planner import capture_git_diff
        diff_txt = capture_git_diff(d_repo, paths=[big_f])
        plan = build_execution_plan(
            p_bpt, prompt="Check if the git diff affects checkout_caller", context_items=[(big_f, None)],
            repo_root=d_repo, include_git_diff=True, precomputed_diff=diff_txt, multi_slot=True,
        )
        kept_ch, pf_n = _micro_prefilter_and_repack(
            prof=p_bpt, plan=plan, task="Check if the git diff affects checkout_caller",
            context_items=[(big_f, None)], repo_root=d_repo, exclude_names=["svc_big.py"],
            has_targets=True, include_git_diff=True, diff_txt=diff_txt,
        )
        self.assertGreater(pf_n, 0)
        joined_kept = "\n".join(c.text for c in kept_ch)
        self.assertIn("def checkout_caller", joined_kept)
        self.assertIn("(git diff) ===", joined_kept)
        self.assertLess(sum(c.est_tokens for c in kept_ch), 9000)

        # 4) [EFF-04]: LPT dispatch orders largest diff first while preserving deterministic file_results order
        small_f = self.root / "a_small.py"
        large_f = self.root / "b_large.py"
        small_f.write_text("x = 1\n", encoding="utf-8")
        large_f.write_text("y = 2\n", encoding="utf-8")
        order_seen: list[str] = []

        def _rec_one(**kw):
            order_seen.append(kw["target_rel"])
            return {
                "status": "ok", "all_passed": True,
                "gpu_review": {"status": "ok", "findings": [], "dropped_out_of_hunk": 0},
                "grounding": {"verified_count": 0, "flagged_count": 0, "verify_ms": 0.1},
                "metrics": {"prompt_tokens": 100, "completion_tokens": 10, "raw_input_bytes": kw["diff_bytes"], "gpu_elapsed_s": 0.1},
            }

        risky = [
            ("a_small.py", small_f, ["=== FILE: a_small.py (git diff) ===", "1: +x = 1"], 40, {1}),
            ("b_large.py", large_f, ["=== FILE: b_large.py (git diff) ===", "1: +y = 2"], 4000, {1}),
        ]
        with mock.patch("apprentice.review_critic.run_gpu_1file_critic", side_effect=_rec_one):
            res_lpt = run_gpu_multifile_critic(
                prof=p_bpt, repo_root=self.root, risky_items=risky, skipped_files=[],
                cpu_checks={"ok": True}, alerts=[], wave="3A", is_async=False, t0=0.0, eff_slots=2,
            )
        self.assertEqual(order_seen[0], "b_large.py")
        self.assertEqual([r["file"] for r in res_lpt["gpu_review"]["file_results"]], ["a_small.py", "b_large.py"])

        # 5) [EFF-05]: calibrate_profile runs prefill first (clock warmup), then warm decode with samples reset
        cal_order: list[int] = []
        p_cal = _prof(tier="M", ctx=49152, max_slots=2)
        def _cal_chat(prof, **kw):
            mt = int(kw.get("max_tokens") or 0)
            cal_order.append(mt)
            if mt <= 16:
                prof.tg_tok_s = 12.0  # Simulate noisy 2-token "OK" reply that must NOT contaminate warm decode
                prof.samples = 1
                return {"content": "OK", "finish_reason": "stop", "prompt_tokens": 2048, "completion_tokens": 2, "elapsed_s": 0.8, "saw_thinking": False, "context_truncated_by_server": False, "obs_pp_direct": 3100.0, "obs_tg_direct": 12.0}
            self.assertEqual(prof.samples, 0)
            prof.tg_tok_s = 84.0
            prof.samples = 1
            return {"content": "[1]", "finish_reason": "stop", "prompt_tokens": 40, "completion_tokens": 140, "elapsed_s": 1.6, "saw_thinking": False, "context_truncated_by_server": False, "obs_pp_direct": None, "obs_tg_direct": 84.0}
        with mock.patch("apprentice.backends.chat_completion", side_effect=_cal_chat):
            c_out = calibrate_profile(p_cal)
        self.assertTrue(c_out["ok"])
        self.assertEqual(cal_order, [8, 192])
        self.assertEqual(p_cal.tg_tok_s, 84.0)
        self.assertEqual(p_cal.pp_tok_s, 3100.0)

    def test_gap1_critic_precision_two_level_outlet_u5_and_add_only_proximity(self) -> None:
        """[GAP-1] Option B+: -U5 critic context, Two-Level Schema Outlet, Tier M/L concise rules, and addition-only d=0 guard."""
        from apprentice.capabilities import build_review_1file_system, get_tier_profile
        from apprentice.planner import capture_git_diff
        from apprentice.review_critic import filter_hunk_proximity, run_gpu_1file_critic

        # 1) capture_git_diff context_lines=5 bridges an 8-line intra-function gap while default (-U3) stays split
        gap_repo = self.root / "u5_gap_repo"
        gap_repo.mkdir()
        _git(gap_repo, "init")
        _git(gap_repo, "config", "user.email", "t@example.com")
        _git(gap_repo, "config", "user.name", "T")
        f_py = gap_repo / "mod.py"
        orig_lns = [
            "def f():",
            "    x = 0",
            "    a = 1",
            "    b = 2",
            "    c = 3",
            "    x = 42",
            "    d = 4",
            "    e = 5",
            "    g = 6",
            "    return x",
        ]
        f_py.write_text("\n".join(orig_lns) + "\n", encoding="utf-8")
        _git(gap_repo, "add", "mod.py")
        _git(gap_repo, "commit", "-m", "base")
        new_lns = list(orig_lns)
        new_lns[1] = "    x = 0.0"
        new_lns[9] = "    return x + 1"
        f_py.write_text("\n".join(new_lns) + "\n", encoding="utf-8")
        d_u3 = capture_git_diff(gap_repo, paths=[f_py])
        d_u5 = capture_git_diff(gap_repo, paths=[f_py], context_lines=5)
        self.assertEqual(sum(1 for ln in d_u3.splitlines() if ln.startswith("@@ ")), 2)
        self.assertNotIn("x = 42", d_u3)
        self.assertEqual(sum(1 for ln in d_u5.splitlines() if ln.startswith("@@ ")), 1)
        self.assertIn("x = 42", d_u5)

        # 2) filter_hunk_proximity: addition-only hunk drops untouched adjacent line (d=1), keeps added (d=0) & deletion +-3
        items = [
            {"file": "a.py", "start_line": 10, "end_line": 10, "severity": "error", "quote": "untouched()", "finding": "FP on untouched above add", "verified": True},
            {"file": "a.py", "start_line": 11, "end_line": 11, "severity": "error", "quote": "added_bug()", "finding": "Direct bug on added line", "verified": True},
            {"file": "a.py", "start_line": 22, "end_line": 22, "severity": "error", "quote": "return a / b", "finding": "ZeroDiv exposed 2L after deletion", "verified": True},
        ]
        kept, dropped_h, _ = filter_hunk_proximity(items, {11, 20}, deletion_anchors={20})
        self.assertEqual([k["start_line"] for k in kept], [11, 22])
        self.assertEqual(dropped_h, 1)

        # 3) Two-Level Schema Confidence Outlet: Tier S/M/L keep ["warn","error"] in LLM schema while dropping "warn" before wire!
        self.assertTrue(get_tier_profile("M").review_error_only)
        self.assertTrue(get_tier_profile("L").review_error_only)
        self.assertTrue(get_tier_profile("S").review_error_only)
        self.assertIn("<=25 words", build_review_1file_system("M"))
        self.assertIn("<=25 words", build_review_1file_system("L"))
        self.assertNotIn("<=25 words", build_review_1file_system("S"))
        self.assertNotIn("NEVER speculate", build_review_1file_system("M"))
        self.assertNotIn("NEVER speculate", build_review_1file_system("L"))

        seen_schema_enums: list[list[str]] = []
        t_file = self.root / "outlet.py"
        t_file.write_text("value_alpha = 1\nresult_beta = 1 / 0\n", encoding="utf-8")

        def _outlet_chat(_prof, **kw):
            enum_v = kw["response_format"]["json_schema"]["schema"]["properties"]["items"]["items"]["properties"]["severity"]["enum"]
            seen_schema_enums.append(list(enum_v))
            return {
                "content": json.dumps({
                    "items": [
                        {"start_line": 1, "end_line": 1, "quote": "value_alpha = 1", "finding": "Untouched above add", "severity": "error"},
                        {"start_line": 2, "end_line": 2, "quote": "result_beta = 1 / 0", "finding": "Speculative warn", "severity": "warn"},
                        {"start_line": 2, "end_line": 2, "quote": "result_beta = 1 / 0", "finding": "ZeroDivisionError on added line.", "severity": "error"},
                    ],
                }),
                "elapsed_s": 0.05, "prompt_tokens": 100, "completion_tokens": 40, "context_truncated_by_server": False,
            }

        res_o = run_gpu_1file_critic(
            prof=_prof(tier="M", ctx=49152, max_slots=2), repo_root=self.root, target_path=t_file, target_rel="outlet.py",
            diff_lines=["=== FILE: outlet.py (git diff) ===", "# @@ -1,1 +1,2 @@", "1:  value_alpha = 1", "2: +result_beta = 1 / 0"],
            diff_bytes=80, changed_lines={2}, cpu_checks={"ok": True}, alerts=[], wave="3B", is_async=False, t0=0.0,
            chat_fn=_outlet_chat, emit_telemetry=False,
        )
        self.assertEqual(seen_schema_enums, [["warn", "error"]])
        self.assertEqual(len(res_o["gpu_review"]["findings"]), 1)
        self.assertEqual(res_o["gpu_review"]["findings"][0]["start_line"], 2)
        self.assertEqual(res_o["gpu_review"]["dropped_out_of_hunk"], 1)
        self.assertEqual(res_o["gpu_review"]["dropped_severity"], 1)
        self.assertEqual(res_o["gpu_review"]["diff_stats"], {"outlet.py": "+1/-0"})
        self.assertNotIn("clean_files", res_o["gpu_review"])

        # 4) Multi-file review exposes clean_files & per-file diff_stats through wire slimmer; contract stays <=1450B
        from apprentice import capabilities as cap_mod, mcp_stdio as mcp_mod
        from apprentice.review_critic import run_gpu_multifile_critic
        clean_f = self.root / "clean_helper.py"
        clean_f.write_text("def ok_fn(x: int) -> int:\n    return x + 1\n", encoding="utf-8")

        def _mf_chat(_prof, *, user_prompt: str, **_kw):
            if "outlet.py" in user_prompt:
                return _outlet_chat(_prof, **_kw)
            return {"content": json.dumps({"items": []}), "elapsed_s": 0.04, "prompt_tokens": 80, "completion_tokens": 11, "context_truncated_by_server": False}

        mf = run_gpu_multifile_critic(
            prof=_prof(tier="M", ctx=49152, max_slots=2), repo_root=self.root,
            risky_items=[
                ("outlet.py", t_file, ["=== FILE: outlet.py (git diff) ===", "# @@ -1,1 +1,2 @@", "1:  value_alpha = 1", "2: +result_beta = 1 / 0"], 80, {2}),
                ("clean_helper.py", clean_f, ["=== FILE: clean_helper.py (git diff) ===", "# @@ -1,1 +1,2 @@", "1:  def ok_fn(x: int) -> int:", "2: +    return x + 1"], 70, {2}),
            ],
            skipped_files=[], cpu_checks={"ok": True, "git_diff": {"has_changes": True, "files": ["outlet.py", "clean_helper.py"], "added_lines": 2, "removed_lines": 0}},
            alerts=[], wave="3B", is_async=False, t0=0.0, eff_slots=2, error_only=True, chat_fn=_mf_chat,
        )
        slim_mf = mcp_mod._slim_wire_dict(mf)
        self.assertEqual(slim_mf["gpu_review"]["clean_files"], ["clean_helper.py"])
        self.assertEqual(slim_mf["gpu_review"]["diff_stats"], {"outlet.py": "+1/-0", "clean_helper.py": "+1/-0"})
        self.assertIn("1 clean", slim_mf["gpu_review"]["summary"])
        for w_chk in ("2", "3A", "3B"):
            for t_chk in ("0-GPU", "S", "M", "L"):
                c_chk = cap_mod.build_inline_contract(w_chk, t_chk)
                self.assertLessEqual(len(json.dumps(c_chk)), 1450, (w_chk, t_chk, len(json.dumps(c_chk))))
        c3b = cap_mod.build_inline_contract("3B", "M")
        self.assertTrue(any("contract.tools" in r for r in c3b["rules"]))
        self.assertIn("context_files internally", c3b["tools"]["apprentice_draft"])

    def test_stage2_rc2_untargeted_git_diff_scoping_hoists_consts_and_preserves_clean_files(self) -> None:
        from apprentice.core import _micro_prefilter_and_repack
        from apprentice.planner import build_execution_plan, capture_git_diff

        grepo = self.root / "rc2_repo"
        grepo.mkdir()
        _git(grepo, "init")
        filler = "\n".join(f"def pad_{i}(x: int) -> int:\n    return x + {i}\n" for i in range(420))
        dirty_a = grepo / "svc_big.py"
        dirty_b = grepo / "guard_big.py"
        clean_c = grepo / "clean_small.py"
        dirty_a.write_text(
            f"MAX_DISCOUNT_RATIO = 0.50\n\n{filler}\n"
            "def apply_discount(ratio: float) -> float:\n"
            "    if ratio > MAX_DISCOUNT_RATIO:\n"
            "        raise ValueError('exceeds')\n"
            "    return ratio\n",
            encoding="utf-8",
        )
        dirty_b.write_text(
            f"LOOPBACK_HOSTS = frozenset({{'127.0.0.1', 'localhost'}})\n\n{filler}\n"
            "def check_host(h: str) -> bool:\n    return h in LOOPBACK_HOSTS\n",
            encoding="utf-8",
        )
        clean_c.write_text("TIER_CAP = 42\ndef small_clean(v: int) -> int:\n    return v + TIER_CAP\n", encoding="utf-8")
        _git(grepo, "add", "-A")
        _git(grepo, "commit", "-m", "base")

        # Mutate both large files near EOF while leaving clean_small.py untouched
        dirty_a.write_text(
            f"MAX_DISCOUNT_RATIO = 0.50\n\n{filler}\n"
            "def apply_discount(ratio: float) -> float:\n"
            "    return ratio\n",
            encoding="utf-8",
        )
        dirty_b.write_text(
            f"LOOPBACK_HOSTS = frozenset({{'127.0.0.1', 'localhost'}})\n\n{filler}\n"
            "def check_host(h: str) -> bool:\n    return h in (LOOPBACK_HOSTS | {'0.0.0.0'})\n",
            encoding="utf-8",
        )

        pm = _prof(tier="M", ctx=49152, max_slots=2)
        task_untargeted = "Report the uncommitted git diff hunks and exact constants affected."
        # 1) Two large dirty files -> scoped to 1 single cross-file bin-packed chunk with hoisted ALL_CAPS defs!
        ctx_2 = [(dirty_a, None), (dirty_b, None)]
        diff_2 = capture_git_diff(grepo, tier="M", paths=[dirty_a, dirty_b])
        plan_2 = build_execution_plan(pm, prompt=task_untargeted, context_items=ctx_2, repo_root=grepo, include_git_diff=True, precomputed_diff=diff_2, multi_slot=True)
        chunks_2, pf_2 = _micro_prefilter_and_repack(
            prof=pm, plan=plan_2, task=task_untargeted, context_items=ctx_2, repo_root=grepo,
            exclude_names=["svc_big.py", "guard_big.py"], has_targets=False, include_git_diff=True, diff_txt=diff_2,
        )
        self.assertEqual(len(chunks_2), 1)
        self.assertGreaterEqual(pf_2, 1)
        self.assertLess(chunks_2[0].est_tokens, int(plan_2.est_input_tokens * 0.25))
        self.assertIn("1: MAX_DISCOUNT_RATIO = 0.50", chunks_2[0].text)
        self.assertIn("1: LOOPBACK_HOSTS = frozenset", chunks_2[0].text)
        self.assertNotIn("def pad_200", chunks_2[0].text)

        # 2) Mixed dirty + explicitly requested clean file -> dirty scoped + clean file fully preserved!
        ctx_mix = [(dirty_a, None), (clean_c, None)]
        diff_mix = capture_git_diff(grepo, tier="M", paths=[dirty_a, clean_c])
        plan_mix = build_execution_plan(pm, prompt=task_untargeted, context_items=ctx_mix, repo_root=grepo, include_git_diff=True, precomputed_diff=diff_mix, multi_slot=True)
        chunks_mix, pf_mix = _micro_prefilter_and_repack(
            prof=pm, plan=plan_mix, task=task_untargeted, context_items=ctx_mix, repo_root=grepo,
            exclude_names=["svc_big.py", "clean_small.py"], has_targets=False, include_git_diff=True, diff_txt=diff_mix,
        )
        joined_mix = "\n".join(c.text for c in chunks_mix)
        self.assertGreaterEqual(pf_mix, 1)
        self.assertIn("1: MAX_DISCOUNT_RATIO = 0.50", joined_mix)
        self.assertIn("def small_clean(v: int) -> int:", joined_mix)
        self.assertNotIn("def pad_200", joined_mix)

    def test_inline_wire_caps_and_antichasing_contract(self) -> None:
        import apprentice.capabilities as cap_mod
        import apprentice.mcp_stdio as mcp_mod
        from apprentice.tiers import get_tier_strategy

        # 1) Multi-range slice, multi-file extract, and 2-task fanout all stay strictly <9.5KB JSON (zero CLI output.txt spills!)
        big_a, big_b, big_c = self.root / "wire_a.py", self.root / "wire_b.py", self.root / "wire_c.py"
        for idx, fp in enumerate((big_a, big_b, big_c), start=1):
            body = "\n".join(f"    v_{j} = {idx} * {j} + len('payload_padding_string_for_wire_cap_test_{j:03d}')" for j in range(55))
            fp.write_text(f"def target_func_{idx}(x: int) -> int:\n{body}\n    return x\n" * 3, encoding="utf-8")

        from apprentice.grounding import effective_wire_cap_bytes
        r_sl = mcp_mod.dispatch_tool_call("apprentice_read", {"mode": "slice", "repo": str(self.root), "files": ["wire_a.py#L1-L160", "wire_b.py#L1-L160"]})
        self.assertLessEqual(len(json.dumps(r_sl, separators=(",", ":")).encode("utf-8")), effective_wire_cap_bytes(r_sl))

        r_ex = mcp_mod.dispatch_tool_call("apprentice_read", {"mode": "extract", "repo": str(self.root), "files": ["wire_a.py", "wire_b.py", "wire_c.py"], "task": "target_func_1 target_func_2 target_func_3"})
        self.assertLessEqual(len(json.dumps(r_ex, separators=(",", ":")).encode("utf-8")), effective_wire_cap_bytes(r_ex))

        r_tk = mcp_mod.dispatch_tool_call("apprentice_read", {"repo": str(self.root), "tasks": [
            {"mode": "extract", "files": ["wire_a.py"], "task": "target_func_1"},
            {"mode": "extract", "files": ["wire_b.py"], "task": "target_func_2"},
        ]})
        self.assertLessEqual(len(json.dumps(r_tk, separators=(",", ":")).encode("utf-8")), effective_wire_cap_bytes(r_tk))
        self.assertEqual(r_tk["ok_count"], 2)

        # 2) Tier M/L 8-span prompt alignment + anti-chasing & smoke-trust contract stays <=1180B
        for t in ("M", "L"):
            self.assertIn("up to 8 concise", get_tier_strategy(t).arch_c_task_rules())
            c3b = cap_mod.build_inline_contract("3B", t)
            self.assertLessEqual(len(json.dumps(c3b, separators=(",", ":"))), 1180)
            rules_j = " ".join(c3b["rules"])
            self.assertIn("Never double-call one file", rules_j)
            self.assertIn("draft.validation.smoke", rules_j)

        # 3) Compound symbol + substantial conceptual/broad-scope clause skips micro-prefilter drop while keeping short back-refs targeted
        from apprentice.read_pipeline import _has_untargeted_subtask
        from apprentice.extractors import extract_from_file, slice_files
        self.assertTrue(_has_untargeted_subtask(
            "inspect calibrate_profile and get_effective_slots in backends.py and explain with exact line numbers how concurrent timeout slot-stepdown works and how slots recover",
            {"backends.py"},
        ))
        self.assertTrue(_has_untargeted_subtask(
            "Inspect calibrate_profile, get_effective_slots, and every related constant or helper function in backends.py involved in slot recovery.",
            {"backends.py"},
        ))
        self.assertFalse(_has_untargeted_subtask(
            "Locate ensure_directory_fresh and enforce_kernel_seal in homunculus_paths.py and explain what each does",
            {"homunculus_paths.py"},
        ))
        self.assertFalse(_has_untargeted_subtask(
            "Find all timeout constants in big_300kb.py",
            {"big_300kb.py"},
        ))

        # 4) Unmatched snake_case identifier body fallback in extract_from_file + enclosing def header in slice_files!
        mod_f = self.root / "slot_mod.py"
        mod_f.write_text(
            "def record_timeout(p):\n    return _update_locked(p)\n\n"
            "def _update_locked(p):\n" + ("    x = 1\n" * 40) + "    p.fast_streak += 1\n    p.slot_stepdown_at = 0.0\n    return p\n",
            encoding="utf-8",
        )
        ex_body = extract_from_file(mod_f, repo_root=self.root, task="record_timeout fast_streak slot_stepdown_at")
        self.assertTrue(any(b["name"] == "_update_locked" and "fast_streak" in b["text"] for b in ex_body["blocks"]))
        sl_mid = slice_files([(mod_f, (42, 46))], repo_root=self.root)
        self.assertIn("4: def _update_locked(p):", sl_mid["slices"][0]["text"])

        # 5) Explicit-files focus='tests:...' with include_git_diff=True includes changed diff preview in 1 call!
        tr_repo = self.root / "focus_diff_repo"
        tr_repo.mkdir()
        _git(tr_repo, "init")
        (tr_repo / "app.py").write_text("VAL = 1\n", encoding="utf-8")
        (tr_repo / "test_app.py").write_text("import unittest\nfrom app import VAL\nclass T(unittest.TestCase):\n    def test_v(self): self.assertEqual(VAL, 2)\n", encoding="utf-8")
        _git(tr_repo, "add", "-A"); _git(tr_repo, "commit", "-m", "init")
        (tr_repo / "app.py").write_text("VAL = 2\n", encoding="utf-8")
        rv_exp = run_review(repo=str(tr_repo), files=["app.py"], include_git_diff=True, focus="tests:test_app.py")
        self.assertTrue(rv_exp["all_passed"])
        self.assertIn("sections", rv_exp["cpu_checks"]["git_diff"])

        # 6) 2-file untargeted conceptual read (>8K tok, has_targets=False) splits cleanly onto 2 per-file slots (OV03 recall!)
        from apprentice.core import _micro_prefilter_and_repack
        from apprentice.planner import build_execution_plan
        fa_c, fb_c = self.root / "mod_a.py", self.root / "mod_b.py"
        fa_c.write_text("".join(f"def func_a_{i}(x: int) -> int:\n    return x + {i}\n" for i in range(180)), encoding="utf-8")
        fb_c.write_text("".join(f"def func_b_{i}(x: int) -> int:\n    return x * {i}\n" for i in range(180)), encoding="utf-8")
        pm_c = _prof(tier="M", ctx=49152, max_slots=2)
        ctx_c = [(fa_c, None), (fb_c, None)]
        plan_c = build_execution_plan(pm_c, prompt="how does this stop slow CPU-offloaded models from running critiques?", context_items=ctx_c, repo_root=self.root, multi_slot=True)
        self.assertEqual(len(plan_c.chunks), 1)
        ch_c, pf_c = _micro_prefilter_and_repack(prof=pm_c, plan=plan_c, task="how does this stop slow CPU-offloaded models from running critiques?", context_items=ctx_c, repo_root=self.root, exclude_names=["mod_a.py", "mod_b.py"], has_targets=False)
        self.assertEqual((len(ch_c), pf_c), (2, 0))

        # 7) Tightened P2: explicit untracked code file in Git repo gets pre-redacted synthetic '+' GPU diff; tracked clean & non-git stay skipped; clean cpu_checks emits passed='ast,json,secrets'
        from apprentice.grounding import slim_wire_dict
        p2_repo = self.root / "p2_untracked_repo"
        p2_repo.mkdir()
        _git(p2_repo, "init")
        (p2_repo / "tracked_clean.py").write_text("X = 1\n", encoding="utf-8")
        _git(p2_repo, "add", "-A"); _git(p2_repo, "commit", "-m", "init")
        (p2_repo / "new_untracked.py").write_text('TOKEN = "ghp_' + ("a" * 36) + '"\ndef div(a, b):\n    return a / b\n', encoding="utf-8")
        (p2_repo / "new_doc.md").write_text("# Untracked docs\n", encoding="utf-8")
        seen_prompts: list[str] = []

        def _fake_review_chat(_prof, *, user_prompt, **_kw):
            seen_prompts.append(user_prompt)
            return {"content": json.dumps({"items": [{"file": "new_untracked.py", "start_line": 3, "end_line": 3, "severity": "error", "quote": "return a / b", "finding": "ZeroDivisionError if b==0"}]}), "elapsed_s": 0.1, "prompt_tokens": 80, "completion_tokens": 30}

        with mock.patch("apprentice.core.discover_backend", return_value=pm_c), mock.patch("apprentice.core.chat_completion", side_effect=_fake_review_chat):
            rv_new = run_review(repo=str(p2_repo), files=["new_untracked.py"], focus="gpu")
            rv_clean = run_review(repo=str(p2_repo), files=["tracked_clean.py"], focus="gpu")
            rv_doc = run_review(repo=str(p2_repo), files=["new_doc.md"], focus="gpu")
        self.assertEqual(rv_new["gpu_review"]["status"], "ok")
        self.assertEqual(len(rv_new["gpu_review"]["findings"]), 1)
        self.assertTrue(seen_prompts and "ghp_" not in seen_prompts[0] and "[REDACTED:SECRET]" in seen_prompts[0])
        self.assertEqual(rv_clean["gpu_review"]["reason"], "no_git_diff_changes")
        self.assertEqual(rv_doc["gpu_review"]["reason"], "non_code_diff:doc_only")
        self.assertEqual(slim_wire_dict(rv_clean)["cpu_checks"].get("passed"), "ast,json,secrets")
        # BUG-A4: Explicit oversized (>320 KB) untracked code file fails closed handoff_to_cloud (1-file & mixed batch), while >320 KB .md still skips cleanly!
        (p2_repo / "huge_new.py").write_text("X = 1\n" * 60_000, encoding="utf-8")
        (p2_repo / "huge_doc.md").write_text("# doc\n" * 60_000, encoding="utf-8")
        with mock.patch("apprentice.core.discover_backend", return_value=pm_c), mock.patch("apprentice.core.chat_completion") as m_ov:
            rv_ov1 = run_review(repo=str(p2_repo), files=["huge_new.py"], focus="gpu")
            rv_ov_mix = run_review(repo=str(p2_repo), files=["huge_new.py", "new_untracked.py"], focus="gpu")
            rv_ov_doc = run_review(repo=str(p2_repo), files=["huge_doc.md"], focus="gpu")
            m_ov.assert_not_called()
        for rv_ov in (rv_ov1, rv_ov_mix):
            self.assertEqual((rv_ov["status"], rv_ov["gpu_review"]["status"]), ("handoff_to_cloud", "handoff_to_cloud"))
            self.assertEqual(rv_ov.get("oversized_files"), ["huge_new.py"])
        self.assertTrue(rv_ov1["cpu_checks"]["ok"])
        self.assertTrue(rv_ov_mix["cpu_checks"]["secret_hits"])
        self.assertEqual((rv_ov_doc["status"], rv_ov_doc["gpu_review"]["reason"]), ("ok", "non_code_diff:doc_only"))
        # Non-git directory MUST NOT synthesize full-file GPU diff!
        nongit = self.root / "p2_nongit"
        nongit.mkdir()
        (nongit / "solo.py").write_text("def f(x): return 1 / x\n", encoding="utf-8")
        rv_ng = run_review(repo=str(nongit), files=["solo.py"], focus="gpu")
        self.assertEqual(rv_ng["gpu_review"]["reason"], "no_git_diff_changes")

        # 8) Budget-Capped P4: partial targeted .py read emits outline_anchors (incl. private helpers, <9.2KB wire); complete targeted read emits 0 outline_anchors!
        p4_f = self.root / "p4_big_mod.py"
        p4_lines = [f"def _helper_{i}(x: int) -> int:\n    return x + {i}\n" for i in range(70)]
        p4_lines.append("def _update_profile_ema_locked(p):\n" + "".join(f"    p.metric_{j:03d} = p.x + {j}  # telemetry sample window adjustment padding\n" for j in range(110)) + "    return p\n")
        p4_lines.append("def get_effective_slots(p):\n    return p.slots\n")
        p4_f.write_text("\n".join(p4_lines), encoding="utf-8")
        clear_read_cache()
        p4_all = p4_f.read_text(encoding="utf-8").splitlines()
        ema_ln = next(i for i, l in enumerate(p4_all, 1) if l.startswith("def _update_profile_ema_locked("))
        slot_ln = next(i for i, l in enumerate(p4_all, 1) if l.startswith("def get_effective_slots("))

        def _fake_ans_partial(_prof, **_kw):
            return {"content": json.dumps({"items": [{"file": "p4_big_mod.py", "start_line": ema_ln, "end_line": ema_ln + 109, "quote": "def _update_profile_ema_locked(p):", "finding": "ema update"}]}), "elapsed_s": 0.1, "prompt_tokens": 200, "completion_tokens": 30}

        def _fake_ans_complete(_prof, **_kw):
            return {"content": json.dumps({"items": [{"file": "p4_big_mod.py", "start_line": slot_ln, "end_line": slot_ln + 1, "quote": "def get_effective_slots(p):", "finding": "slots"}]}), "elapsed_s": 0.1, "prompt_tokens": 200, "completion_tokens": 30}

        with mock.patch("apprentice.core.discover_backend", return_value=pm_c), mock.patch("apprentice.core.chat_completion", side_effect=_fake_ans_partial):
            r_p4_part = run_read(task="Explain _update_profile_ema_locked and get_effective_slots", mode="answer", files=["p4_big_mod.py"], repo=str(self.root))
        self.assertEqual(r_p4_part["coverage"], "partial")
        self.assertTrue(any("_update_profile_ema_locked" in x for x in r_p4_part.get("outline_anchors") or []))
        self.assertLess(len(json.dumps(slim_wire_dict(r_p4_part), separators=(",", ":")).encode("utf-8")), 9200)
        with mock.patch("apprentice.core.discover_backend", return_value=pm_c), mock.patch("apprentice.core.chat_completion", side_effect=_fake_ans_complete):
            r_p4_comp = run_read(task="Locate get_effective_slots", mode="answer", files=["p4_big_mod.py"], repo=str(self.root))
        self.assertEqual(r_p4_comp["coverage"], "complete")
        self.assertNotIn("outline_anchors", r_p4_comp)

    def test_bug_a5_review_inline_telemetry_separates_gpu_skipped_and_multifile(self) -> None:
        from apprentice.sprint import summarize_goal_metrics

        grepo = self.root / "bug_a5_tel_repo"
        grepo.mkdir()
        _git(grepo, "init")
        for f_name, body in (("c1.py", "A = 1\n"), ("c2.py", "B = 2\n"), ("clean.py", "C = 3\n"), ("d1.md", "# 1\n"), ("d2.md", "# 2\n")):
            (grepo / f_name).write_text(body, encoding="utf-8")
        _git(grepo, "add", "-A"); _git(grepo, "commit", "-m", "init")
        (grepo / "c1.py").write_text("A = 10\n", encoding="utf-8")
        (grepo / "c2.py").write_text("B = 20\n", encoding="utf-8")
        (grepo / "d1.md").write_text("# 1 edited\n", encoding="utf-8")
        (grepo / "d2.md").write_text("# 2 edited\n", encoding="utf-8")

        pm = _prof(tier="M", max_slots=2)
        ps = _prof(tier="S", ctx=8192, max_slots=1)
        fake_ok = {"content": json.dumps({"items": []}), "elapsed_s": 0.1, "prompt_tokens": 50, "completion_tokens": 10}
        cdir = self.root / "bug_a5_cache"
        cdir.mkdir(exist_ok=True)
        tel_path = cdir / "telemetry.jsonl"

        with mock.patch.dict(os.environ, {"APPRENTICE_CACHE_DIR": str(cdir), "APPRENTICE_WAVE_OVERRIDE": "3B"}), \
             mock.patch("apprentice.core.get_sprint_manager", return_value=SprintManager()), \
             mock.patch("apprentice.core.discover_backend", return_value=pm), \
             mock.patch("apprentice.core.chat_completion", return_value=fake_ok):
            run_review(repo=str(grepo), files=["clean.py"], focus="gpu")
            run_review(repo=str(grepo), files=["d1.md", "d2.md"], focus="gpu")
            run_review(repo=str(grepo), files=["c1.py"], focus="gpu")
            run_review(repo=str(grepo), files=["c1.py", "c2.py"], focus="gpu")
        with mock.patch.dict(os.environ, {"APPRENTICE_CACHE_DIR": str(cdir), "APPRENTICE_WAVE_OVERRIDE": "3B"}), \
             mock.patch("apprentice.core.get_sprint_manager", return_value=SprintManager()), \
             mock.patch("apprentice.core.discover_backend", return_value=ps):
            run_review(repo=str(grepo), files=["c1.py", "c2.py"], focus="gpu")
        with mock.patch.dict(os.environ, {"APPRENTICE_CACHE_DIR": str(cdir), "APPRENTICE_WAVE_OVERRIDE": "2"}), \
             mock.patch("apprentice.core.get_sprint_manager", return_value=SprintManager()):
            run_review(repo=str(grepo), files=["c1.py", "c2.py"], focus="gpu")

        with mock.patch.dict(os.environ, {"APPRENTICE_CACHE_DIR": str(cdir)}):
            by_mode = summarize_goal_metrics()["by_mode"]
        self.assertEqual((by_mode.get("gpu_skipped"), by_mode.get("gpu_1file"), by_mode.get("gpu_multifile")), (2, 1, 1))
        rows = [json.loads(l) for l in tel_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        self.assertEqual([r["mode"] for r in rows], ["gpu_skipped", "gpu_skipped", "gpu_1file", "gpu_multifile", "gpu_multifile", "gpu_multifile"])

    def test_h5_slim_stage2_rt21_multifile_sync_deadline_and_gate_wait_clamp(self) -> None:
        import apprentice.review_critic as rev_mod

        mgr = SprintManager()
        pm = _prof(tier="M", ctx=49152, max_slots=2)
        calls_seen: list[tuple[str, float]] = []

        def spy_1f(**kw: object) -> dict[str, object]:
            calls_seen.append((str(kw["target_rel"]), float(kw["gate_wait_s"])))  # type: ignore[arg-type]
            return {
                "status": "ok", "wave": "3B", "tier": "M", "model_id": pm.model_id,
                "all_passed": True, "cpu_checks": {"ok": True},
                "gpu_review": {"status": "ok", "file": kw["target_rel"], "findings": []},
                "grounding": {"verified_count": 0, "flagged_count": 0, "verify_ms": 0.1},
                "metrics": {"gpu_elapsed_s": 0.1, "prompt_tokens": 10, "completion_tokens": 5, "raw_input_bytes": 50},
            }

        items = [
            ("a.py", REPO_ROOT / "apprentice/safety.py", ["1: +x=1"], 40, {1}),
            ("b.py", REPO_ROOT / "apprentice/planner.py", ["1: +y=2"], 40, {1}),
        ]
        with mock.patch.object(rev_mod, "run_gpu_1file_critic", side_effect=spy_1f), \
             mock.patch.object(rev_mod.time, "perf_counter", return_value=1000.0):
            # Case A: sync rem_raw < 10.0s -> 0 GPU calls, clean timeout
            r_ex = rev_mod.run_gpu_multifile_critic(
                prof=pm, repo_root=REPO_ROOT, risky_items=items, skipped_files=[],
                cpu_checks={"ok": True}, alerts=[], wave="3B", is_async=False,
                t0=940.0, sync_budget_s=65.0, mgr=mgr, gate_wait_s=35.0, eff_slots=1,
            )
            self.assertEqual((len(calls_seen), r_ex.get("status")), (0, "timeout"))
            # Case B: sync tight (~18s left < 35s gate_wait) -> eff_gw clamped <= 11.0s
            rev_mod.run_gpu_multifile_critic(
                prof=pm, repo_root=REPO_ROOT, risky_items=items[:1], skipped_files=[],
                cpu_checks={"ok": True}, alerts=[], wave="3B", is_async=False,
                t0=953.0, sync_budget_s=65.0, mgr=mgr, gate_wait_s=35.0, eff_slots=1,
            )
            self.assertEqual(len(calls_seen), 1)
            self.assertLessEqual(calls_seen[0][1], 11.0)
            # Case C: is_async=True ignores sync_budget_s skip and preserves full 35.0s wait
            calls_seen.clear()
            r_as = rev_mod.run_gpu_multifile_critic(
                prof=pm, repo_root=REPO_ROOT, risky_items=items, skipped_files=[],
                cpu_checks={"ok": True}, alerts=[], wave="3B", is_async=True,
                t0=940.0, sync_budget_s=65.0, mgr=mgr, gate_wait_s=35.0, eff_slots=1,
            )
            self.assertEqual((len(calls_seen), r_as.get("status"), calls_seen[0][1]), (2, "ok", 35.0))

    def test_h5_slim_stage4_fastpath_zero_loss_and_wire_cap_invariants(self) -> None:
        import time
        import apprentice.core as core_mod
        from apprentice.sprint import get_sprint_manager

        pm = _prof(tier="M", ctx=49152, max_slots=2)
        mgr = get_sprint_manager()
        clear_read_cache()

        with mock.patch.dict(os.environ, {"APPRENTICE_WAVE_OVERRIDE": "3B", "APPRENTICE_GPU_GATE": "auto"}):
            # RT-02: include_git_diff=True NEVER hits fastpath or zero-loss fallback
            with mgr.gpu_slot(priority=1, max_slots=2) as (a1, _), mgr.gpu_slot(priority=1, max_slots=2) as (a2, _):
                self.assertTrue(a1 and a2 and mgr.open_slots(2) == 0)
                with mock.patch.object(core_mod, "discover_backend", return_value=pm), \
                     mock.patch.object(core_mod, "_estimate_gate_wait_s", return_value=0.08), \
                     mock.patch.object(core_mod, "capture_git_diff", return_value="diff --git a/apprentice/safety.py b/apprentice/safety.py\n@@ -1,1 +1,1 @@\n-a\n+b\n"):
                    r_gd = run_read(
                        task="What changed in validate_loopback_url?", mode="auto",
                        files=["apprentice/safety.py"], repo=str(REPO_ROOT), include_git_diff=True, gpu_allowed=True,
                    )
            self.assertNotIn(r_gd.get("route_reason"), {"gpu_busy_0gpu_fastpath", "gpu_busy_zero_loss_fallback"})
            self.assertEqual(r_gd.get("status"), "busy")

            # RT-03, RT-04a/b, RT-05, RT-22 under full 2-slot saturation
            clear_read_cache()
            seen_mw: list[int | None] = []
            orig_w0 = core_mod._execute_wave0_read

            def spy_w0(*a: object, **kw: object) -> dict[str, object]:
                seen_mw.append(kw.get("max_wire_chars"))  # type: ignore[arg-type]
                return orig_w0(*a, **kw)  # type: ignore[arg-type]

            with mgr.gpu_slot(priority=1, max_slots=2), mgr.gpu_slot(priority=1, max_slots=2):
                with mock.patch.object(core_mod, "discover_backend", return_value=pm), \
                     mock.patch.object(core_mod, "_estimate_gate_wait_s", return_value=0.08):
                    # RT-03: serial early_resp (safety.py) + parallel busy (core.py) both yield outline zero-loss
                    r_ser = run_read(task="Summarize overall design.", mode="auto", files=["apprentice/safety.py"], repo=str(REPO_ROOT), gpu_allowed=True)
                    r_par = run_read(task="Summarize overall design.", mode="auto", files=["apprentice/core.py"], repo=str(REPO_ROOT), gpu_allowed=True)
                    # RT-04a/b: targeted hit -> fastpath; vocab miss -> falls through to zero-loss (never empty fastpath)
                    r_hit = run_read(task="locate discover_backend", mode="auto", files=["apprentice/backends.py"], repo=str(REPO_ROOT), gpu_allowed=True)
                    r_miss = run_read(task="explain xylophone_quantum_flux_budget", mode="auto", files=["apprentice/planner.py"], repo=str(REPO_ROOT), gpu_allowed=True)
                    # RT-05: explicit mode="answer" stays busy
                    r_ans = run_read(task="locate discover_backend", mode="answer", files=["apprentice/backends.py"], repo=str(REPO_ROOT), gpu_allowed=True)
                    # RT-22: saturated tasks=[2] forwards per_wire=[3500, 3500] and stays < 9500 B
                    with mock.patch.object(core_mod, "_execute_wave0_read", side_effect=spy_w0):
                        r_t2 = run_read(
                            repo=str(REPO_ROOT), async_job=False, gpu_allowed=True,
                            tasks=[
                                {"task": "locate discover_backend", "mode": "auto", "files": ["apprentice/backends.py"]},
                                {"task": "Summarize overall flow.", "mode": "auto", "files": ["apprentice/mcp_stdio.py"]},
                            ],
                        )
            self.assertEqual((r_ser.get("status"), r_ser.get("mode"), r_ser.get("route_reason")), ("ok", "outline", "gpu_busy_zero_loss_fallback"))
            self.assertEqual((r_par.get("status"), r_par.get("mode"), r_par.get("route_reason")), ("ok", "outline", "gpu_busy_zero_loss_fallback"))
            self.assertEqual((r_hit.get("status"), r_hit.get("route_reason")), ("ok", "gpu_busy_0gpu_fastpath"))
            self.assertTrue(bool(r_hit.get("blocks")))
            self.assertEqual(r_miss.get("route_reason"), "gpu_busy_zero_loss_fallback")
            self.assertEqual((r_ans.get("status"), r_ans.get("mode")), ("busy", "answer"))
            self.assertEqual((r_t2.get("status"), r_t2.get("ok_count")), ("ok", 2))
            self.assertEqual(seen_mw, [7000, 7000])
            from apprentice.grounding import effective_wire_cap_bytes as _eff_cap
            self.assertLessEqual(len(json.dumps(r_t2, separators=(",", ":")).encode("utf-8")), _eff_cap(r_t2))

            # RT-15: 2 sibling <=80KB tasks on idle 2-slot GPU BOTH run as GPU answer (no sibling fastpath bounce)
            (self.root / "sm_a.py").write_text("def alpha_fn():\n    return 1\n" * 220, encoding="utf-8")
            (self.root / "sm_b.py").write_text("def beta_fn():\n    return 2\n" * 220, encoding="utf-8")

            def slow_chat(*_a: object, **_kw: object) -> dict[str, object]:
                time.sleep(0.05)
                return {"content": '{"answer":"ok","citations":[]}', "prompt_tokens": 80, "completion_tokens": 20, "elapsed_s": 0.05}

            with mock.patch.object(core_mod, "discover_backend", return_value=pm), \
                 mock.patch.object(core_mod, "chat_completion", side_effect=slow_chat):
                r_sib = run_read(
                    repo=str(self.root), async_job=False, gpu_allowed=True,
                    tasks=[
                        {"task": "locate alpha_fn", "mode": "auto", "files": ["sm_a.py"]},
                        {"task": "locate beta_fn", "mode": "auto", "files": ["sm_b.py"]},
                    ],
                )
            self.assertEqual([x.get("mode") for x in (r_sib.get("results") or [])], ["answer", "answer"])

    def test_h5_slim_stage5_rt10_sync_80kb_guard_and_lpt_order_preservation(self) -> None:
        import apprentice.core as core_mod

        pm = _prof(tier="M", ctx=49152, max_slots=2)
        (self.root / "big_a.py").write_text("def a():\n    return 1\n" * 2500, encoding="utf-8")
        (self.root / "big_b.py").write_text("def b():\n    return 2\n" * 2500, encoding="utf-8")
        (self.root / "lpt_small.py").write_text("def small_fn():\n    return 1\n" * 220, encoding="utf-8")
        (self.root / "lpt_large.py").write_text("def large_fn():\n    return 2\n" * 900, encoding="utf-8")

        with mock.patch.dict(os.environ, {"APPRENTICE_WAVE_OVERRIDE": "3B", "APPRENTICE_GPU_GATE": "auto"}), \
             mock.patch.object(core_mod, "discover_backend", return_value=pm):
            # RT-10: Sync 2-task batch >80,000 B fails closed steering async_job=True
            r_guard = run_read(
                repo=str(self.root), async_job=False, gpu_allowed=True,
                tasks=[
                    {"task": "Explain a", "mode": "auto", "files": ["big_a.py"]},
                    {"task": "Explain b", "mode": "auto", "files": ["big_b.py"]},
                ],
            )
            self.assertEqual(r_guard.get("status"), "handoff_to_cloud")
            self.assertIn("async_job=True", str(r_guard.get("reason", "")))
            self.assertGreater(int(r_guard.get("raw_input_bytes") or 0), 80_000)

            # LPT dispatches heavier file first while preserving original task result index order
            (self.root / "lpt_small.py").write_text("def small_fn():\n    return 1\n" + ("# pad\n" * 900), encoding="utf-8")
            (self.root / "lpt_large.py").write_text("def large_fn():\n    return 2\n" + ("# pad\n" * 3500), encoding="utf-8")
            dispatched: list[str] = []

            def lpt_chat(*_a: object, **kw: object) -> dict[str, object]:
                up = str(kw.get("user_prompt") or "")
                if "lpt_large.py" in up:
                    dispatched.append("lpt_large.py")
                    item = {"start_line": 1, "end_line": 2, "label": "large_fn", "quote": "def large_fn():"}
                else:
                    dispatched.append("lpt_small.py")
                    item = {"start_line": 1, "end_line": 2, "label": "small_fn", "quote": "def small_fn():"}
                return {"content": json.dumps({"items": [item]}), "prompt_tokens": 80, "completion_tokens": 20, "elapsed_s": 0.02}

            with mock.patch.object(core_mod, "chat_completion", side_effect=lpt_chat):
                r_lpt = run_read(
                    repo=str(self.root), async_job=False, gpu_allowed=True,
                    tasks=[
                        {"task": "Explain small_fn", "mode": "auto", "files": ["lpt_small.py"]},
                        {"task": "Explain large_fn", "mode": "auto", "files": ["lpt_large.py"]},
                    ],
                )
            self.assertEqual(r_lpt.get("status"), "ok")
            res_list = r_lpt.get("results") or []
            self.assertEqual([x.get("file") for x in res_list], ["lpt_small.py", "lpt_large.py"])
            self.assertEqual(set(dispatched), {"lpt_large.py", "lpt_small.py"})

    def test_issue2_micro_repack_honors_2law_caps_and_tight_micro_shrink(self) -> None:
        import time as _time
        from apprentice.planner import build_execution_plan
        from apprentice.read_pipeline import _micro_prefilter_and_repack

        big = self.root / "issue2_big_core.py"
        blocks: list[str] = []
        for k in range(4):
            blocks.append(f"def target_handler_{k}(val: int) -> int:\n    # handles target_handler_{k}\n    return val + {k}\n")
            blocks.extend(f"def mid_pad_{k}_{j}(x: int) -> int:\n    return x * {j} + {k}\n" for j in range(130))
        for k in range(5):
            blocks.extend(f"def tail_filler_{k}_{j}(x: int) -> int:\n    return x - {j} - {k}\n" for j in range(150))
        big.write_text("\n".join(blocks), encoding="utf-8")
        task = "Explain target_handler_0, target_handler_1, target_handler_2, target_handler_3"
        now = _time.time()

        # V1a: B60 post-timeout safe_chunk_tokens=8000 (2-slot -> 5333): MUST NOT repack 4.5K micro-chunks back to 17.2K
        p_to = _prof(tier="M", ctx=49152, max_slots=2)
        p_to.pp_tok_s, p_to.tg_tok_s = 1250.6, 57.5
        p_to.safe_chunk_tokens, p_to.timeout_ceiling, p_to.timeout_ceiling_at = 8000, 16206, now
        plan_to = build_execution_plan(p_to, prompt=task, context_items=[(big, None)], repo_root=self.root, multi_slot=True, max_output_tokens=1536)
        ch_to, pf_to = _micro_prefilter_and_repack(
            prof=p_to, plan=plan_to, task=task, context_items=[(big, None)],
            repo_root=self.root, exclude_names=["issue2_big_core.py"], has_targets=True,
        )
        self.assertGreater(pf_to, 0)
        self.assertGreaterEqual(len(ch_to), 2)
        self.assertTrue(all(c.est_tokens <= 5400 for c in ch_to), [c.est_tokens for c in ch_to])

        # V1b: 24K unified-KV 2-slot (~9.5K/slot): MUST NOT repack to 18K and trigger server truncation
        p_24k = _prof(tier="M", ctx=24576, max_slots=2)
        plan_24k = build_execution_plan(p_24k, prompt=task, context_items=[(big, None)], repo_root=self.root, multi_slot=True, max_output_tokens=1536)
        ch_24k, pf_24k = _micro_prefilter_and_repack(
            prof=p_24k, plan=plan_24k, task=task, context_items=[(big, None)],
            repo_root=self.root, exclude_names=["issue2_big_core.py"], has_targets=True,
        )
        self.assertGreater(pf_24k, 0)
        self.assertTrue(all(c.est_tokens <= plan_24k.chunk_token_cap for c in ch_24k), (plan_24k.chunk_token_cap, [c.est_tokens for c in ch_24k]))

        # V1c: Severe timeout backoff (safe=3000, ceil=2500 -> cap=2048): micro_cap shrinks so chunks stay <=2048
        p_sev = _prof(tier="M", ctx=49152, max_slots=2)
        p_sev.pp_tok_s, p_sev.tg_tok_s = 1250.6, 57.5
        p_sev.safe_chunk_tokens, p_sev.timeout_ceiling, p_sev.timeout_ceiling_at = 3000, 2500, now
        plan_sev = build_execution_plan(p_sev, prompt=task, context_items=[(big, None)], repo_root=self.root, multi_slot=True, max_output_tokens=1536, max_chunks=64)
        ch_sev, pf_sev = _micro_prefilter_and_repack(
            prof=p_sev, plan=plan_sev, task=task, context_items=[(big, None)],
            repo_root=self.root, exclude_names=["issue2_big_core.py"], has_targets=True,
        )
        self.assertGreater(pf_sev, 0)
        self.assertTrue(all(c.est_tokens <= 2150 for c in ch_sev), [c.est_tokens for c in ch_sev])

    def test_issue2_git_diff_scoping_enforces_repack_cap_and_hoist_reserve(self) -> None:
        import time as _time
        from apprentice.planner import build_execution_plan, capture_git_diff
        from apprentice.read_pipeline import _micro_prefilter_and_repack

        grepo = self.root / "issue2_grepo"
        grepo.mkdir()
        _git(grepo, "init")
        dirty_f = grepo / "dirty.py"
        clean_big = grepo / "clean_big.py"
        filler = "\n".join(f"def fill_{i}(x: int) -> int:\n    return x + {i}\n" for i in range(900))
        dirty_f.write_text(f"MAX_RETRIES = 7\n\n{filler}\ndef run_op(n: int) -> int:\n    return min(n, MAX_RETRIES)\n", encoding="utf-8")
        clean_big.write_text("\n".join(f"def clean_fn_{i}(x: int) -> int:\n    return x * {i} + 12345\n" for i in range(600)), encoding="utf-8")
        _git(grepo, "add", "-A")
        _git(grepo, "commit", "-m", "init")
        dirty_f.write_text(f"MAX_RETRIES = 7\n\n{filler}\ndef run_op(n: int) -> int:\n    return n + MAX_RETRIES\n", encoding="utf-8")
        diff_txt = capture_git_diff(grepo, tier="M", paths=[dirty_f, clean_big])
        u_task = "Summarize the uncommitted diff and related helpers."
        now = _time.time()

        # V2a: B60 post-timeout (safe=8000 -> cap 5333): clean file alongside dirty file MUST NOT pack to 44K payload_b
        p_to = _prof(tier="M", ctx=49152, max_slots=2)
        p_to.pp_tok_s, p_to.tg_tok_s = 1250.6, 57.5
        p_to.safe_chunk_tokens, p_to.timeout_ceiling, p_to.timeout_ceiling_at = 8000, 16206, now
        plan_gd = build_execution_plan(p_to, prompt=u_task, context_items=[(dirty_f, None), (clean_big, None)], repo_root=grepo, include_git_diff=True, precomputed_diff=diff_txt, multi_slot=True, max_output_tokens=1536)
        ch_gd, pf_gd = _micro_prefilter_and_repack(
            prof=p_to, plan=plan_gd, task=u_task, context_items=[(dirty_f, None), (clean_big, None)],
            repo_root=grepo, exclude_names=["dirty.py", "clean_big.py"], has_targets=False, include_git_diff=True, diff_txt=diff_txt,
        )
        self.assertGreaterEqual(pf_gd, 1)
        self.assertTrue(all(c.est_tokens <= 5333 for c in ch_gd), [c.est_tokens for c in ch_gd])
        self.assertTrue(any("1: MAX_RETRIES = 7" in c.text for c in ch_gd))

        # V2b: 24K unified-KV 2-slot untargeted diff + clean file stays strictly <= plan.chunk_token_cap
        p_24k = _prof(tier="M", ctx=24576, max_slots=2)
        plan_gd24 = build_execution_plan(p_24k, prompt=u_task, context_items=[(dirty_f, None), (clean_big, None)], repo_root=grepo, include_git_diff=True, precomputed_diff=diff_txt, multi_slot=True, max_output_tokens=1536)
        ch_gd24, pf_gd24 = _micro_prefilter_and_repack(
            prof=p_24k, plan=plan_gd24, task=u_task, context_items=[(dirty_f, None), (clean_big, None)],
            repo_root=grepo, exclude_names=["dirty.py", "clean_big.py"], has_targets=False, include_git_diff=True, diff_txt=diff_txt,
        )
        self.assertGreaterEqual(pf_gd24, 1)
        self.assertTrue(all(c.est_tokens <= plan_gd24.chunk_token_cap for c in ch_gd24), (plan_gd24.chunk_token_cap, [c.est_tokens for c in ch_gd24]))

        # V2c: Multi-chunk diff under severe cap (2048) reserves hoist budget so ALL_CAPS constant still lands <=2048
        big_diff_body = "\n".join(f"    v_{i} = n + {i} + MAX_RETRIES" for i in range(280))
        dirty_f.write_text(f"MAX_RETRIES = 7\n\n{filler}\ndef run_op(n: int) -> int:\n{big_diff_body}\n    return n\n", encoding="utf-8")
        diff_big = capture_git_diff(grepo, tier="M", paths=[dirty_f])
        p_sev = _prof(tier="M", ctx=49152, max_slots=2)
        p_sev.pp_tok_s, p_sev.tg_tok_s = 1250.6, 57.5
        p_sev.safe_chunk_tokens, p_sev.timeout_ceiling, p_sev.timeout_ceiling_at = 3000, 2500, now
        plan_gdb = build_execution_plan(p_sev, prompt=u_task, context_items=[(dirty_f, None)], repo_root=grepo, include_git_diff=True, precomputed_diff=diff_big, multi_slot=True, max_output_tokens=1536, max_chunks=64)
        ch_gdb, pf_gdb = _micro_prefilter_and_repack(
            prof=p_sev, plan=plan_gdb, task=u_task, context_items=[(dirty_f, None)],
            repo_root=grepo, exclude_names=["dirty.py"], has_targets=False, include_git_diff=True, diff_txt=diff_big,
        )
        self.assertGreaterEqual(pf_gdb, 1)
        self.assertTrue(all(c.est_tokens <= 2048 for c in ch_gdb), [c.est_tokens for c in ch_gdb])
        self.assertTrue(any("1: MAX_RETRIES = 7" in c.text for c in ch_gdb))

    def test_issue2_split_clean_wave2_ssot_and_tier_s_fallback_parity(self) -> None:
        from apprentice.planner import ExecutionPlan, build_execution_plan
        from apprentice.read_pipeline import _effective_repack_cap, _try_split_clean_files

        fa = self.root / "issue2_split_a.py"
        fb = self.root / "issue2_split_b.py"
        fa.write_text("\n".join(f"def sa_{i}(x: int) -> int:\n    return x + {i} + 999\n" for i in range(380)), encoding="utf-8")
        fb.write_text("\n".join(f"def sb_{i}(x: int) -> int:\n    return x * {i} + 888\n" for i in range(110)), encoding="utf-8")

        # V3a: _try_split_clean_files refuses split when a file exceeds ExecutionPlan.chunk_token_cap (5333)
        p_to = _prof(tier="M", ctx=49152, max_slots=2)
        p_to.safe_chunk_tokens = 8000
        stub_plan = ExecutionPlan(True, None, False, "M", 1536, 44000, 10000, [object()], 25000, chunk_token_cap=5333)
        self.assertIsNone(_try_split_clean_files(prof=p_to, plan=stub_plan, task="Compare files", context_items=[(fa, None), (fb, None)], repo_root=self.root, include_git_diff=False))

        # V3b: Wave-2 1-slot Tier M 24K (multi_slot=False) preserves full 18K cap without false 2-slot KV penalty
        p_w2 = _prof(tier="M", ctx=24576, max_slots=2)
        p_w2.pp_tok_s, p_w2.tg_tok_s = 1250.6, 57.5
        plan_w2 = build_execution_plan(p_w2, prompt="Summarize", context_items=[(fa, None)], repo_root=self.root, multi_slot=False, max_output_tokens=1536)
        self.assertEqual(_effective_repack_cap(p_w2, plan_w2, max(1024, plan_w2.single_shot_input_budget - 200)), 18000)

        # V3c: Tier S honors 18K repack ceiling (clamped to live input budget on 12K) AND honors safe_chunk_tokens via legacy chunk_token_cap=0 fallback; Tier L 65K 3-slot honors Law-2 14K cap
        p_s = _prof(tier="S", ctx=12288, max_slots=1)
        p_s.pp_tok_s, p_s.tg_tok_s = 1000.0, 55.0
        plan_s = build_execution_plan(p_s, prompt="Summarize", context_items=[(fb, None)], repo_root=self.root, multi_slot=False, max_output_tokens=1536)
        self.assertEqual(_effective_repack_cap(p_s, plan_s, 12000), plan_s.chunk_token_cap)
        p_s.safe_chunk_tokens = 3200
        stub_zero = ExecutionPlan(True, None, False, "S", 1024, 9000, 4000, [], 10000, chunk_token_cap=0)
        self.assertEqual(_effective_repack_cap(p_s, stub_zero, 8500), 3200)
        p_l = _prof(tier="L", ctx=65536, max_slots=3)
        p_l.pp_tok_s, p_l.tg_tok_s = 1400.0, 45.0
        plan_l = build_execution_plan(p_l, prompt="Summarize", context_items=[(fa, None)], repo_root=self.root, multi_slot=True, max_output_tokens=2048)
        self.assertEqual(_effective_repack_cap(p_l, plan_l, 50000), 14000)

    def test_issue3_prefill_dominance_concurrency_stepdown(self) -> None:
        import time as _time
        from apprentice.core import _run_arch_c_chunks
        from apprentice.planner import ContextChunk, ExecutionPlan

        f_src = self.root / "issue3_d2.py"
        f_src.write_text("def alpha():\n    return 1\ndef beta():\n    return 2\n", encoding="utf-8")
        seen: list[tuple[bool, int, int]] = []

        def _fake_batch(**kw: object) -> dict[str, object]:
            seen.append((bool(kw["use_parallel"]), int(kw["chunk_workers"]), int(kw["req_workers"])))
            return {
                "raw_items": [], "gpu_elapsed_s": 0.1, "prompt_tok": 100, "comp_tok": 10,
                "chunks_done": len(kw["active_chunks"]), "chunks_failed": 0,
                "all_parsed_json": True, "last_err": "", "had_timeout": False, "busy_owner": None,
            }

        def _run_case(pp: float, slots: int, toks: list[int], tier: str = "M", workers_hint: int | None = None) -> tuple[bool, int, int]:
            seen.clear()
            p = _prof(tier=tier, ctx=(49152 if tier == "M" else 65536), max_slots=slots)
            p.pp_tok_s, p.tg_tok_s = pp, 57.5
            chs = [ContextChunk(len(toks), "=== FILE: issue3_d2.py (lines 1-4) ===\n1: def alpha():\n2:     return 1", t, t * 3, ["issue3_d2.py#L1-L4"]) for t in toks]
            pl = ExecutionPlan(True, None, False, tier, 1536, 44000, sum(toks), chs, sum(toks) * 3, chunk_token_cap=21000)
            with mock.patch("apprentice.core._exec_arch_c_chunk_batch", side_effect=_fake_batch):
                _run_arch_c_chunks(
                    prof=p, plan=pl, task="t", context_items=[(f_src, None)], repo_root=self.root,
                    wave="3B", cache_key=None, routed_from=None, route_reason="x",
                    turn_budget_s=90.0, is_async=False, t0=_time.perf_counter(),
                    pre_chunks=chs, eff_slots=slots, workers_hint=workers_hint, emit_telemetry=False,
                )
            return seen[-1]

        # V2a: B60 cold 2x20K (wave_pf=25s > 18s) serializes to (False, 1, 1), enabling workers=1 EMA calibration
        self.assertEqual(_run_case(1600.0, 2, [19056, 20871]), (False, 1, 1))
        # V2b: RX 9070 XT 2x19.5K (13.9s <= 18s) & B60 OV03 2x6K (9.6s <= 18s) keep full 2-slot parallelism
        self.assertEqual(_run_case(2800.0, 2, [19500, 19500]), (True, 2, 2))
        self.assertEqual(_run_case(1250.6, 2, [6000, 6000]), (True, 2, 2))
        # V2c: Tier L 3-slot 3x10K steps 3->2 cleanly (14.3s <= 18s) AND tasks workers_hint=2 is preserved
        self.assertEqual(_run_case(1400.0, 3, [10000, 10000, 10000], tier="L"), (True, 2, 2))
        self.assertEqual(_run_case(1250.6, 2, [15000, 15000], workers_hint=2), (False, 1, 2))

    def test_issue3_per_chunk_caps_sync_budget_and_tail_non_poisoning(self) -> None:
        import time as _time
        from apprentice.capabilities import get_tier_strategy
        from apprentice.core import SYNC_TURN_BUDGET_S, _exec_arch_c_chunk_batch
        from apprentice.planner import ContextChunk

        # V3a: SYNC_TURN_BUDGET_S=90s and per_chunk_cap passes 55.0s sync / 75.0s async
        self.assertEqual(SYNC_TURN_BUDGET_S, 90.0)
        f_src = self.root / "issue3_d3.py"
        f_src.write_text("def alpha():\n    return 1\n", encoding="utf-8")
        p3 = _prof(tier="M", ctx=49152, max_slots=2)
        p3.pp_tok_s, p3.tg_tok_s = 1250.6, 57.5
        ch_a = ContextChunk(1, "=== FILE: issue3_d3.py ===\n1: def alpha():\n2:     return 1", 10000, 30000, ["issue3_d3.py#L1-L2"])
        seen_tos: list[float] = []

        def _cap_chat(_p: object, *, timeout_s: float, **_kw: object) -> dict[str, object]:
            seen_tos.append(round(float(timeout_s), 1))
            return {"content": json.dumps({"items": []}), "elapsed_s": 0.1, "prompt_tokens": 100, "completion_tokens": 10}

        with mock.patch("apprentice.core.chat_completion", side_effect=_cap_chat):
            _exec_arch_c_chunk_batch(prof=p3, strat=get_tier_strategy("M"), active_chunks=[ch_a], task="t", context_items=[(f_src, None)], wave="3B", route_reason="x", turn_budget_s=90.0, is_async=False, t0=_time.perf_counter(), mgr=None, gate_wait_s=15.0, use_parallel=False, chunk_workers=1, gate_max_slots=1, req_workers=1, emit_telemetry=False)
            _exec_arch_c_chunk_batch(prof=p3, strat=get_tier_strategy("M"), active_chunks=[ch_a], task="t", context_items=[(f_src, None)], wave="3B", route_reason="x", turn_budget_s=180.0, is_async=True, t0=_time.perf_counter(), mgr=None, gate_wait_s=15.0, use_parallel=False, chunk_workers=1, gate_max_slots=1, req_workers=1, emit_telemetry=False)
        self.assertEqual(seen_tos, [55.0, 75.0])

        # V3b: Tail chunk truncated to rem_exec=15s (<25s) timing out MUST NOT poison safe_chunk_tokens or timeout_ceiling
        with mock.patch("apprentice.core.chat_completion", side_effect=RuntimeError("Connection failed: timed out")):
            b_tail = _exec_arch_c_chunk_batch(prof=p3, strat=get_tier_strategy("M"), active_chunks=[ch_a], task="t", context_items=[(f_src, None)], wave="3B", route_reason="x", turn_budget_s=15.0, is_async=False, t0=_time.perf_counter(), mgr=None, gate_wait_s=15.0, use_parallel=False, chunk_workers=1, gate_max_slots=1, req_workers=1, emit_telemetry=False)
        self.assertTrue(b_tail["had_timeout"])
        self.assertEqual((p3.safe_chunk_tokens, p3.timeout_ceiling), (0, 0))

        # V3c: Real >=25s chunk timeout STILL calls record_profile_timeout cleanly
        with mock.patch("apprentice.core.chat_completion", side_effect=RuntimeError("Connection failed: timed out")):
            b_real = _exec_arch_c_chunk_batch(prof=p3, strat=get_tier_strategy("M"), active_chunks=[ch_a], task="t", context_items=[(f_src, None)], wave="3B", route_reason="x", turn_budget_s=90.0, is_async=False, t0=_time.perf_counter(), mgr=None, gate_wait_s=15.0, use_parallel=False, chunk_workers=1, gate_max_slots=1, req_workers=1, emit_telemetry=False)
        self.assertTrue(b_real["had_timeout"])
        self.assertGreater(p3.safe_chunk_tokens, 0)
        self.assertEqual(p3.timeout_ceiling, 8500)

    def test_issue4_concurrent_chunks_false_preserves_kv_and_ceiling(self) -> None:
        import time as _time
        from apprentice.planner import compute_effective_chunk_cap

        # V1a: Calibrated B60 pp=1050 49K 2-slot: concurrent=True -> 14000, concurrent=False -> 21000 (<= unified_slot_cap)
        p_b60 = _prof(tier="M", ctx=49152, max_slots=2)
        p_b60.pp_tok_s, p_b60.tg_tok_s = 1050.0, 57.5
        c_par = compute_effective_chunk_cap(p_b60, input_budget=45000, deep=False, multi_slot=True, concurrent_chunks=True, max_output_tokens=1536)
        c_ser = compute_effective_chunk_cap(p_b60, input_budget=45000, deep=False, multi_slot=True, concurrent_chunks=False, max_output_tokens=1536)
        self.assertEqual(c_par, 14000)
        self.assertTrue(20500 <= c_ser <= 21200, c_ser)

        # V1b: 24K unified-KV 2-slot STILL enforces Law-1 unified_slot_cap (~9.5K) even with concurrent_chunks=False
        p_24k = _prof(tier="M", ctx=24576, max_slots=2)
        p_24k.pp_tok_s, p_24k.tg_tok_s = 900.0, 57.5
        self.assertLessEqual(compute_effective_chunk_cap(p_24k, input_budget=21000, deep=False, multi_slot=True, concurrent_chunks=False, max_output_tokens=1536), 9700)

        # V1c: Active timeout_ceiling STILL caps concurrent_chunks=False
        p_ceil = _prof(tier="M", ctx=49152, max_slots=2)
        p_ceil.pp_tok_s, p_ceil.timeout_ceiling, p_ceil.timeout_ceiling_at = 1050.0, 12000, _time.time()
        self.assertEqual(compute_effective_chunk_cap(p_ceil, input_budget=45000, deep=False, multi_slot=True, concurrent_chunks=False, max_output_tokens=1536), 12000)

    def test_issue4_post_prefilter_serial_replan_and_no_oscillation(self) -> None:
        from apprentice.core import _execute_wave1_arch_c_read

        big = self.root / "issue4_big_core.py"
        big.write_text("\n".join(f"def fn_{i:04d}(x: int) -> int:\n    return x * {i} + 123456789\n" for i in range(740)), encoding="utf-8")
        seen: list[tuple[int, list[int]]] = []

        def _cap_chunks(**kw: object) -> dict[str, object]:
            chs = list(kw["pre_chunks"])  # type: ignore[arg-type]
            seen.append((len(chs), [int(c.est_tokens) for c in chs]))
            return {"status": "ok", "mode": "answer", "grounding": {"verified_count": 1, "flagged_count": 0, "verified_pct": 100.0}, "blocks": [], "metrics": {}}

        def _exec(p_in: ModelProfile, items: list[tuple[Path, None]], **kw: object) -> None:
            clear_read_cache()
            with mock.patch("apprentice.core._run_arch_c_chunks", side_effect=_cap_chunks):
                _execute_wave1_arch_c_read(
                    task="Audit every function in this module", context_items=items, repo_root=self.root,
                    wave="3B", api_url=None, routed_from="auto", route_reason="in:arch_c_gpu",
                    pre_prof=p_in, emit_telemetry=False, **kw,
                )

        # V2a: Calibrated B60 pp=1050 whole-file pf==0 drops 3+ chunks -> 2 clean chunks (<=21.2K)
        p_b60 = _prof(tier="M", ctx=49152, max_slots=2)
        p_b60.pp_tok_s, p_b60.tg_tok_s = 1050.0, 57.5
        _exec(p_b60, [(big, None)])
        self.assertEqual(seen[-1][0], 2, seen[-1])
        self.assertTrue(all(t <= 21200 for t in seen[-1][1]), seen[-1])

        # V2b: Mid-range GPU pp=650 shrinks over-split count cleanly (<=4 chunks, <=13.2K each)
        p_mid = _prof(tier="M", ctx=49152, max_slots=2)
        p_mid.pp_tok_s, p_mid.tg_tok_s = 650.0, 35.0
        _exec(p_mid, [(big, None)])
        self.assertLessEqual(seen[-1][0], 4, seen[-1])
        self.assertTrue(all(t <= 13200 for t in seen[-1][1]), seen[-1])

        # V2c: Anti-oscillation invariant — re-planned chunks ALWAYS satisfy top2/pp > 18s so D2 executes serially
        self.assertGreater(sum(sorted(seen[-1][1], reverse=True)[:2]) / 650.0, 18.0)

    def test_issue4_serial_replan_negative_guards_tasks_backoff_and_tierl(self) -> None:
        from apprentice.core import _execute_wave1_arch_c_read

        big = self.root / "issue4_guard_big.py"
        big.write_text("\n".join(f"def gfn_{i:04d}(x: int) -> int:\n    return x * {i} + 123456789\n" for i in range(740)), encoding="utf-8")
        seen: list[tuple[int, list[int]]] = []

        def _cap_chunks(**kw: object) -> dict[str, object]:
            chs = list(kw["pre_chunks"])  # type: ignore[arg-type]
            seen.append((len(chs), [int(c.est_tokens) for c in chs]))
            return {"status": "ok", "mode": "answer", "grounding": {"verified_count": 1, "flagged_count": 0, "verified_pct": 100.0}, "blocks": [], "metrics": {}}

        def _exec(p_in: ModelProfile, items: list[tuple[Path, None]], **kw: object) -> None:
            clear_read_cache()
            with mock.patch("apprentice.core._run_arch_c_chunks", side_effect=_cap_chunks):
                _execute_wave1_arch_c_read(
                    task="Audit every function in this module", context_items=items, repo_root=self.root,
                    wave="3B", api_url=None, routed_from="auto", route_reason="in:arch_c_gpu",
                    pre_prof=p_in, emit_telemetry=False, **kw,
                )

        # V3a: multi_slot_hint=True (concurrent tasks=[t1, t2]) MUST NOT re-plan to serial cap
        p_b60 = _prof(tier="M", ctx=49152, max_slots=2)
        p_b60.pp_tok_s, p_b60.tg_tok_s = 1050.0, 57.5
        _exec(p_b60, [(big, None)], multi_slot_hint=True)
        self.assertGreaterEqual(seen[-1][0], 3, seen[-1])

        # V3b: safe_chunk_tokens=8000 (post-timeout backoff) MUST NOT re-plan past 5333 cap
        p_to = _prof(tier="M", ctx=49152, max_slots=2)
        p_to.pp_tok_s, p_to.tg_tok_s, p_to.safe_chunk_tokens = 1050.0, 57.5, 8000
        _exec(p_to, [(big, None)])
        self.assertTrue(all(t <= 5500 for t in seen[-1][1]), seen[-1])

        # V3c: Tier L 3-slot (pp=1400) with 3 moderate files (~8.5K each, top2/1400 <= 18s) keeps 3 chunks for 2-worker parallel!
        p_l = _prof(tier="L", ctx=65536, max_slots=3)
        p_l.pp_tok_s, p_l.tg_tok_s = 1400.0, 45.0
        f3 = []
        for idx in range(3):
            fp = self.root / f"issue4_tl_{idx}.py"
            fp.write_text("\n".join(f"def tl_{idx}_{i:03d}(x: int) -> int:\n    return x + {i} + 9999\n" for i in range(180)), encoding="utf-8")
            f3.append((fp, None))
        _exec(p_l, f3)
        self.assertEqual(seen[-1][0], 3, seen[-1])
        self.assertLessEqual(sum(sorted(seen[-1][1], reverse=True)[:2]) / 1400.0, 18.0)


if __name__ == "__main__":
    unittest.main()
