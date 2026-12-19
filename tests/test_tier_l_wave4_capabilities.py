"""Milestone 2 regression, anti-overwrite race stress & cross-tier parity tests for Wave 4 Tier L."""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from apprentice import backends, core, draft_engine, hook, mcp_stdio
from apprentice.capabilities import active_read_modes, build_inline_contract, build_tier_routing_hint
from apprentice.tiers import get_tier_profile, get_tier_strategy


def _make_profile(tier: str, *, ctx: int = 65536, slots: int = 2) -> backends.ModelProfile:
    spec = get_tier_profile(tier)
    return backends.ModelProfile(
        backend="llamacpp",
        api_url="http://127.0.0.1:8080/v1",
        state="ONLINE_READY",
        model_id=f"mock-{tier.lower()}",
        context_length=ctx,
        tier=tier,
        is_thinking_model=(tier == "L"),
        pp_tok_s=spec.pp_seed,
        tg_tok_s=spec.tg_seed,
        max_slots=slots,
        allow_deep=spec.allow_deep,
        vram_regime="full_vram",
        reasoning_off_value="none",
        kv_is_unified=True,
    )


def _make_n_modified_repo(root: Path, count: int) -> list[str]:
    files = []
    for i in range(count):
        rel = f"mod_{i:02d}.py"
        (root / rel).write_text(f"def fn_{i}(x):\n    return x + {i}\n", encoding="utf-8")
        files.append(rel)
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    subprocess.run(["git", "config", "user.email", "t@local"], cwd=root, check=True)
    subprocess.run(["git", "config", "user.name", "t"], cwd=root, check=True)
    subprocess.run(["git", "add", "."], cwd=root, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=root, check=True)
    for i, rel in enumerate(files):
        (root / rel).write_text(f"def fn_{i}(x):\n    return x + {i} + 1\n", encoding="utf-8")
    return files


class TestWave4TierLCapabilities(unittest.TestCase):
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

    def test_01_draft_large_spec_and_anti_overwrite_race_stress(self) -> None:
        # Tier L raised to 4096; Tier M/S/0-GPU untouched
        self.assertEqual(get_tier_profile("L").draft_max_out, 4096)
        self.assertEqual(get_tier_profile("M").draft_max_out, 2560)
        self.assertEqual(get_tier_profile("S").draft_max_out, 0)
        self.assertEqual(get_tier_profile("0-GPU").draft_max_out, 0)

        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            existing = repo / "existing.py"
            existing.write_text("KEEP_ME = 1\n", encoding="utf-8")
            written, skip = draft_engine._promote_brand_new_target(repo, "existing.py", "OVERWRITTEN = 1\n")
            self.assertIsNone(written)
            self.assertIsNotNone(skip)
            self.assertEqual(existing.read_text(encoding="utf-8"), "KEEP_ME = 1\n")

            # Race stress: 10 threads racing to promote the same brand-new file -> strictly 1 writer, 9 skipped
            winners: list[str] = []
            skips: list[str] = []
            lk = threading.Lock()
            barrier = threading.Barrier(10)

            def _racer(idx: int) -> None:
                barrier.wait()
                w, sk = draft_engine._promote_brand_new_target(repo, "new_race.py", f"WINNER = {idx}\n")
                with lk:
                    if w is not None:
                        winners.append(w)
                    if sk is not None:
                        skips.append(sk)

            ts = [threading.Thread(target=_racer, args=(i,)) for i in range(10)]
            for t in ts:
                t.start()
            for t in ts:
                t.join(timeout=5.0)
            self.assertEqual(len(winners), 1)
            self.assertEqual(len(skips), 9)

    def test_02_wide_review_12f_tier_l_while_tier_m_locked_at_8(self) -> None:
        self.assertEqual(get_tier_profile("L").review_max_gpu_files, 12)
        self.assertEqual(get_tier_profile("M").review_max_gpu_files, 8)
        self.assertEqual(get_tier_profile("S").review_max_gpu_files, 8)

        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            files_13 = _make_n_modified_repo(repo, 13)
            prof_m = _make_profile("M", ctx=32768, slots=2)
            prof_l = _make_profile("L", ctx=65536, slots=2)

            def fake_chat(*_a, **_kw):
                return {
                    "content": json.dumps({"items": []}), "finish_reason": "stop",
                    "prompt_tokens": 120, "completion_tokens": 10, "elapsed_s": 0.01,
                    "saw_thinking": False, "context_truncated_by_server": False,
                    "obs_pp_direct": 1200.0, "obs_tg_direct": 95.0,
                }

            with mock.patch.dict(os.environ, {"APPRENTICE_WAVE_OVERRIDE": "4"}):
                # Tier M still rejects 9 files at cap=8
                with mock.patch.object(core, "discover_backend", return_value=prof_m):
                    r_m9 = core.run_review(repo=str(repo), files=files_13[:9], focus="gpu", gpu_allowed=True)
                self.assertEqual(r_m9["status"], "handoff_to_cloud")
                self.assertEqual(r_m9.get("max_files"), 8)

                # Tier L accepts 12 files cleanly in 1 call
                with mock.patch.object(core, "discover_backend", return_value=prof_l), \
                     mock.patch.object(core, "chat_completion", side_effect=fake_chat):
                    r_l12 = core.run_review(repo=str(repo), files=files_13[:12], focus="gpu", gpu_allowed=True)
                self.assertEqual(r_l12["status"], "ok")
                self.assertEqual(r_l12["metrics"]["files_reviewed"], 12)

                # Tier L rejects 13 files cleanly at cap=12
                with mock.patch.object(core, "discover_backend", return_value=prof_l):
                    r_l13 = core.run_review(repo=str(repo), files=files_13, focus="gpu", gpu_allowed=True)
                self.assertEqual(r_l13["status"], "handoff_to_cloud")
                self.assertEqual(r_l13.get("max_files"), 12)

    def test_03_read_map_deferred_even_in_wave4(self) -> None:
        self.assertEqual(active_read_modes("4", "L"), ["auto", "answer", "outline", "extract", "sieve", "slice"])
        self.assertNotIn("map", active_read_modes("4", None))
        with tempfile.TemporaryDirectory() as td:
            f = Path(td) / "a.py"
            f.write_text("x = 1\n", encoding="utf-8")
            with mock.patch.dict(os.environ, {"APPRENTICE_WAVE_OVERRIDE": "4"}):
                res = core.run_read(task="map repo", mode="map", files=["a.py"], repo=td, gpu_allowed=True)
            self.assertEqual(res["status"], "wave_disabled")

    def test_04_mcp_surface_ceilings_and_zero_cross_tier_drift(self) -> None:
        # INV:8 strict ceiling: <= 4 tools, <= 26 params on Wave 4 Tier L
        w4_l = mcp_stdio.get_tool_definitions("4", "L")
        total_params = sum(len((t.get("inputSchema") or {}).get("properties") or {}) for t in w4_l)
        self.assertEqual(len(w4_l), 4)
        self.assertLessEqual(total_params, 26)
        self.assertEqual(total_params, 26)

        # Non-L tiers NEVER see `deep` in schema
        for t in ("0-GPU", "S", "M"):
            defs = {d["name"]: d for d in mcp_stdio.get_tool_definitions("4", t)}
            self.assertNotIn("deep", defs["apprentice_read"]["inputSchema"]["properties"])
            self.assertNotIn("deep", defs["apprentice_review"]["inputSchema"]["properties"])

        # Wave 4 Tier L dynamic routing hint & inline contract advertise Wave 4 capabilities at 0 bytes to AGENTS.md
        hint_l4 = build_tier_routing_hint(wave="4", tier="L", kb=43, eff_slots=2)
        self.assertIn("<=12f", hint_l4)
        self.assertIn("deep=True, async_job=True", hint_l4)
        self.assertIn("<=130L", hint_l4)

        c_l4 = build_inline_contract("4", "L")
        self.assertIn("deep", c_l4["tools"]["apprentice_read"])
        self.assertIn("deep", c_l4["tools"]["apprentice_review"])
        self.assertIn("<=130L", c_l4["tools"]["apprentice_draft"])

        # Tier M Wave 4 contract & hints do NOT leak deep or 12f or 130L
        hint_m4 = build_tier_routing_hint(wave="4", tier="M", kb=32, eff_slots=2)
        c_m4 = build_inline_contract("4", "M")
        self.assertNotIn("deep=True", hint_m4)
        self.assertIn("<=8f", hint_m4)
        self.assertNotIn("deep", c_m4["tools"]["apprentice_read"])
        self.assertIn("<=80L", c_m4["tools"]["apprentice_draft"])

        # Tier L Wave 3B stays bit-for-bit aligned with MultiSlotTierStrategy
        hint_l3b = get_tier_strategy("L").build_routing_hint(wave="3B", kb=43, eff_slots=2)
        self.assertNotIn("deep=True", hint_l3b)
        self.assertIn("<=8f", hint_l3b)

    def test_05_tier_l_benchmark_offline_check(self) -> None:
        import sys
        bench_dir = str(Path(__file__).resolve().parent.parent / "extras" / "benchmarks")
        if bench_dir not in sys.path:
            sys.path.insert(0, bench_dir)
        import tier_l_benchmark

        res = tier_l_benchmark.run_offline_check()
        self.assertTrue(res["passed"], f"tier_l_benchmark offline check failed: {res}")

    def test_06_hook_second_eyes_batch_cap_wave4_tier_l_vs_tier_m(self) -> None:
        """Wave 4 Tier L raises hook Second-Eyes split threshold to <=12f while Tier M & Wave 3B stay <=8f."""
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            big = tmp / "big.py"
            big.write_text("# x\n" * 1200, encoding="utf-8")

            def _extract_msg(res: dict | None) -> str:
                if not isinstance(res, dict):
                    return ""
                steps = res.get("injectSteps") or []
                if steps:
                    return str(steps[0]["systemMessage"]["systemMessage"])
                return str(res.get("systemMessage") or "")

            def _run_case(wave: str, tier: str, n_edits: int) -> str:
                cid = f"c_se_{wave}_{tier}_{n_edits}"
                tr = tmp / f"{cid}.jsonl"
                tr.write_text(json.dumps({"step_index": 0, "type": "USER_INPUT"}) + "\n", encoding="utf-8")
                prof = _make_profile(tier, ctx=(65536 if tier == "L" else 32768), slots=2)
                with mock.patch.dict(os.environ, {"APPRENTICE_WAVE_OVERRIDE": wave, "APPRENTICE_GPU_GATE": "auto"}), \
                     mock.patch.object(hook, "discover_backend", return_value=prof), \
                     mock.patch.object(hook, "read_live_active_jobs", return_value=[]):
                    hook.evaluate_hook_event({"hookEventName": "SessionStart", "conversationId": cid}, now_override=1000.0)
                    hook.evaluate_hook_event({"hookEventName": "PreInvocation", "conversationId": cid, "model": "gemini-4-neon-high", "transcriptPath": str(tr), "initialNumSteps": 1}, now_override=1001.0)
                    # Burn cooldown so mid-edit nudge only fires when se_force triggers (>se_max_files)
                    with tr.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps({"step_index": 2, "type": "PLANNER_RESPONSE", "model": "gemini-4-neon-high", "tool_calls": [{"name": "read_file", "args": {"Path": str(big)}} for _ in range(3)]}) + "\n")
                    self.assertIn("[APPRENTICE NUDGE]", _extract_msg(hook.evaluate_hook_event({"hookEventName": "PreInvocation", "conversationId": cid, "model": "gemini-4-neon-high", "transcriptPath": str(tr), "initialNumSteps": 3}, now_override=1002.0)))
                    with tr.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps({"step_index": 4, "type": "PLANNER_RESPONSE", "model": "gemini-4-neon-high", "tool_calls": [{"name": "edit_file", "args": {"Path": f"/repo/f{i}.py"}} for i in range(1, n_edits + 1)]}) + "\n")
                    out = hook.evaluate_hook_event({"hookEventName": "PreInvocation", "conversationId": cid, "model": "gemini-4-neon-high", "transcriptPath": str(tr), "initialNumSteps": 5}, now_override=1005.0)
                return _extract_msg(out)

            # Wave 4 Tier L: 9 files stays quiescent (<=12f); 13 files fires with <=12-file split guidance
            self.assertEqual(_run_case("4", "L", 9), "")
            m_l13 = _run_case("4", "L", 13)
            self.assertIn("[APPRENTICE SECOND-EYES] 13 modified code file(s)", m_l13)
            self.assertIn("<=12-file batches", m_l13)

            # Wave 4 Tier M & Wave 3B Tier L stay locked at <=8-file batches
            m_m9 = _run_case("4", "M", 9)
            self.assertIn("<=8-file batches", m_m9)
            m_l3b9 = _run_case("3B", "L", 9)
            self.assertIn("<=8-file batches", m_l3b9)


if __name__ == "__main__":
    unittest.main()
