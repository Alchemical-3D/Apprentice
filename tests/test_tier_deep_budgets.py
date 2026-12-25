"""Value #2/#3/#4 regression & Tier S/M/L isolation tests for TierProfileSpec scaling laws."""
from __future__ import annotations

import unittest
from apprentice.backends import ModelProfile
from apprentice.core import _effective_deep_input_cap
from apprentice.planner import (
    compute_call_timeout_s,
    compute_context_budgets,
    compute_effective_chunk_cap,
    evaluate_sync_tasks_budget,
)
from apprentice.tiers import get_tier_profile


def _mk(tier: str, ctx: int, pp: float, tg: float, slots: int = 2, bpt: float = 3.1) -> ModelProfile:
    return ModelProfile(
        backend="llamacpp", api_url="http://127.0.0.1:8080/v1", state="ONLINE_READY",
        model_id=f"test-{tier.lower()}", context_length=ctx, tier=tier,
        is_thinking_model=True, pp_tok_s=pp, tg_tok_s=tg, max_slots=slots, effective_slots=slots,
        kv_is_unified=True, allow_deep=(tier == "L"), bytes_per_token=bpt,
    )


class TestTierProfileSpecScalingAndIsolation(unittest.TestCase):
    def test_tier_s_and_m_specs_keep_zero_large_overrides(self) -> None:
        for t in ("0-GPU", "S", "M"):
            spec = get_tier_profile(t)
            self.assertEqual(spec.deep_async_budget_s, 0.0)
            self.assertEqual(spec.deep_expected_out_tokens, 0)
            self.assertEqual(spec.deep_max_input_tokens_large_ctx, 0)
            self.assertEqual(spec.async_chunk_prefill_window_s, 0.0)
        self.assertEqual(get_tier_profile("S").tasks_sync_eta_fraction, 0.30)
        self.assertEqual(get_tier_profile("M").tasks_sync_eta_fraction, 0.40)

        spec_l = get_tier_profile("L")
        self.assertEqual(spec_l.deep_async_budget_s, 360.0)
        self.assertEqual(spec_l.deep_expected_out_tokens, 4096)
        self.assertEqual(spec_l.deep_max_input_tokens_large_ctx, 48_000)
        self.assertEqual(spec_l.async_chunk_prefill_window_s, 35.0)
        self.assertEqual(spec_l.tasks_sync_eta_fraction, 0.80)

    def test_tier_s_and_m_timeouts_and_chunks_strictly_invariant(self) -> None:
        ps = _mk("S", ctx=8192, pp=500.0, tg=40.0, slots=1)
        pm = _mk("M", ctx=32768, pp=1000.0, tg=60.0, slots=2)
        self.assertEqual(
            compute_call_timeout_s(ps, in_tokens=4000, max_output_tokens=1536, is_async=False, deep=False),
            compute_call_timeout_s(ps, in_tokens=4000, max_output_tokens=1536, expected_out_tokens=600, is_async=False, deep=False),
        )
        self.assertEqual(
            compute_call_timeout_s(pm, in_tokens=12000, max_output_tokens=2048, is_async=True, deep=False),
            compute_call_timeout_s(pm, in_tokens=12000, max_output_tokens=2048, expected_out_tokens=600, is_async=True, deep=False),
        )
        # Tier S and M async chunk caps stay identical to sync (20s window)
        self.assertEqual(
            compute_effective_chunk_cap(pm, input_budget=24000, deep=False, multi_slot=True, is_async=False),
            compute_effective_chunk_cap(pm, input_budget=24000, deep=False, multi_slot=True, is_async=True),
        )
        # Tier M sync tasks ETA limit stays 36.0s (90 * 0.40)
        bm = evaluate_sync_tasks_budget(pm, total_bytes=60_000, n_gpu_tasks=2, sync_turn_budget_s=90.0)
        self.assertEqual(bm["eta_limit_s"], 36.0)

    def test_tier_l_deep_timeout_and_large_ctx_input_cap(self) -> None:
        pl_131 = _mk("L", ctx=131072, pp=1070.0, tg=95.0, slots=2)
        pl_262 = _mk("L", ctx=262144, pp=1070.0, tg=95.0, slots=2)
        spec_l = get_tier_profile("L")

        # 131K keeps 28K deep cap; 262K (>=196K) unlocks 48K deep cap
        self.assertEqual(_effective_deep_input_cap(pl_131, spec_l), 28_000)
        self.assertEqual(_effective_deep_input_cap(pl_262, spec_l), 48_000)

        # Deep timeout uses 4096 out_est; standard stays tight
        std_to = compute_call_timeout_s(pl_262, in_tokens=20000, max_output_tokens=2048, is_async=True, deep=False)
        deep_to = compute_call_timeout_s(pl_262, in_tokens=20000, max_output_tokens=6144, is_async=True, deep=True)
        self.assertLess(std_to, 100.0)
        self.assertGreater(deep_to, 180.0)
        self.assertLessEqual(deep_to, 300.0)

    def test_tier_l_async_chunk_cap_and_sync_tasks_budget(self) -> None:
        pl_262 = _mk("L", ctx=262144, pp=1070.0, tg=95.0, slots=2, bpt=3.34)
        _, in_b, _ = compute_context_budgets(pl_262, deep=False)
        payload_b = in_b - 500
        # Sync stays at 20s (~14.2K tok); async unlocks 35s (~24.9K tok)
        sync_cap = compute_effective_chunk_cap(pl_262, input_budget=payload_b, deep=False, multi_slot=True, is_async=False)
        async_cap = compute_effective_chunk_cap(pl_262, input_budget=payload_b, deep=False, multi_slot=True, is_async=True)
        self.assertLess(sync_cap, 16000)
        self.assertGreaterEqual(async_cap, 24000)

        # 158 KB 2-task batch (previously rejected at 63.8s vs 60.3s) now passes cleanly inside 72.0s budget!
        b = evaluate_sync_tasks_budget(pl_262, total_bytes=158_343, n_gpu_tasks=2, sync_turn_budget_s=90.0)
        self.assertEqual(b["eta_limit_s"], 72.0)
        self.assertTrue(b["allowed_sync"])

    def test_tier_l_single_slot_sync_tasks_min_batch_and_isolation(self) -> None:
        from pathlib import Path
        from unittest.mock import patch
        from apprentice.core import run_read
        from apprentice.tiers import get_tier_strategy

        repo_root = str(Path(__file__).resolve().parents[1])

        # Tier 0-GPU/S/M keep tasks_sync_min_batch == 0; Tier L allows 2 sequential sync tasks on 1-slot fast engines
        for t in ("0-GPU", "S", "M"):
            self.assertEqual(get_tier_profile(t).tasks_sync_min_batch, 0)
        self.assertEqual(get_tier_profile("L").tasks_sync_min_batch, 2)

        # Routing hint advertises tasks=[<= 2 sync] on 1-slot Tier L while keeping 1-file sync label
        h_l1 = get_tier_strategy("L").build_routing_hint(kb=72, eff_slots=1)
        self.assertIn("tasks=[<= 2 sync]", h_l1)
        self.assertIn("1-file sync", h_l1)
        # Tier M 1-slot remains strictly <= 1 sync
        h_m1 = get_tier_strategy("M").build_routing_hint(kb=24, eff_slots=1)
        self.assertIn("tasks=[<= 1 sync]", h_m1)

        # Live dispatch check: Tier L eff_slots=1 rejects 3 tasks (max_sync_slots=2), Tier M eff_slots=1 rejects 2 tasks (max_sync_slots=1)
        pl_1s = _mk("L", ctx=262144, pp=3500.0, tg=120.0, slots=1)
        pm_1s = _mk("M", ctx=32768, pp=1000.0, tg=60.0, slots=1)
        sample_tasks = [
            {"task": "q1", "files": ["apprentice/tiers.py"], "mode": "answer"},
            {"task": "q2", "files": ["apprentice/planner.py"], "mode": "answer"},
            {"task": "q3", "files": ["apprentice/core.py"], "mode": "answer"},
        ]
        with patch("apprentice.core.is_session_gpu_allowed", return_value=True), \
             patch("apprentice.core.discover_backend", return_value=pl_1s):
            r_l3 = run_read(repo=repo_root, tasks=sample_tasks, async_job=False)
            self.assertEqual((r_l3["status"], r_l3["max_sync_slots"]), ("handoff_to_cloud", 2))
        with patch("apprentice.core.is_session_gpu_allowed", return_value=True), \
             patch("apprentice.core.discover_backend", return_value=pm_1s):
            r_m2 = run_read(repo=repo_root, tasks=sample_tasks[:2], async_job=False)
            self.assertEqual((r_m2["status"], r_m2["max_sync_slots"]), ("handoff_to_cloud", 1))


if __name__ == "__main__":
    unittest.main(verbosity=2)
