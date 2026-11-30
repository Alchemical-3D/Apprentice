"""Targeted Phase 1 unit tests: Tier S Wave-3B routing/contract, Arch-C alignment, D-09 removal & Tier M parity."""
from __future__ import annotations

import unittest

from apprentice.backends import ModelProfile
from apprentice.capabilities import (
    TIER_PROFILES,
    build_inline_contract,
    build_tier_routing_hint,
    check_allowed,
    get_tier_strategy,
)
from apprentice.hook import _build_compaction_recap


class TestTierSPhase1(unittest.TestCase):
    def test_d09_max_chunk_tokens_retired_across_all_tiers(self) -> None:
        for tier_key, spec in TIER_PROFILES.items():
            self.assertFalse(hasattr(spec, "max_chunk_tokens"), f"{tier_key} still exposes retired max_chunk_tokens")
            self.assertTrue(hasattr(spec, "repack_chunk_tokens"))

    def test_tier_s_wave3b_routing_hint_and_compaction_recap(self) -> None:
        h_w2 = build_tier_routing_hint(tier="S", wave="2", kb=18, eff_slots=1)
        h_w3b = build_tier_routing_hint(tier="S", wave="3B", kb=18, eff_slots=1)
        self.assertIn("Wave 2 Tier S (1-slot async/sync", h_w2)
        self.assertIn("Wave 3B Tier S (1-slot async/sync", h_w3b)
        self.assertIn("async_job=True", h_w3b)
        self.assertIn("<=80L/8KB", h_w3b)
        self.assertNotIn("1-file sync", h_w3b)

        p_s = ModelProfile(
            state="ONLINE_READY", backend="lmstudio", api_url="http://127.0.0.1:1234",
            model_id="gemma-4-e4b-it", context_length=12288, is_thinking_model=False,
            tier="S", max_slots=1, effective_slots=1, allow_deep=False,
            pp_tok_s=1000.0, tg_tok_s=55.0, vram_regime="full_vram", kv_is_unified=True,
        )
        recap = _build_compaction_recap(p_s, wave="3B")
        self.assertIn("Wave 3B Tier S (1-slot async/sync", recap)
        self.assertIn("[CONTRACT RECAP]", recap)
        self.assertLessEqual(len(recap.encode("utf-8")), 1180)

    def test_tier_s_wave3b_contract_no_leak_and_tier_m_preserved(self) -> None:
        c_s = build_inline_contract(wave="3B", tier="S")
        self.assertNotIn("apprentice_draft", c_s["tools"])
        self.assertLessEqual(len(c_s["rules"][1]), 260)
        self.assertIn("Tier S (1-slot", c_s["rules"][1])
        self.assertNotIn("draft.validation.smoke", c_s["rules"][2])
        self.assertNotIn("multi-file GPU", c_s["rules"][2])
        self.assertIn("heavy GPU calls via async_job=True", c_s["rules"][2])

        c_m = build_inline_contract(wave="3B", tier="M")
        self.assertIn("apprentice_draft", c_m["tools"])
        self.assertIn("passing draft.validation.smoke", c_m["rules"][2])
        self.assertIn("heavy/multi-file GPU via async_job=True", c_m["rules"][2])

    def test_tier_s_arch_c_rules_aligned_with_max_items(self) -> None:
        strat = get_tier_strategy("S")
        rules = strat.arch_c_task_rules()
        self.assertIn(f"up to {strat.spec.arch_c_max_items} concise", rules)
        self.assertNotIn("up to 6 concise", rules)
        self.assertIn("1-15 lines", rules)
        self.assertIn("real logic/tables", rules)
        sys_prompt = strat.build_arch_c_system()
        self.assertIn("3. ", sys_prompt)
        self.assertIn("5. Keep findings terse", sys_prompt)

    def test_tier_s_wave3b_guardrails_intact(self) -> None:
        spec_s = TIER_PROFILES["S"]
        self.assertEqual(spec_s.max_slots, 1)
        self.assertFalse(spec_s.allow_second_eyes_nudge)
        self.assertTrue(spec_s.multi_file_auto_fallback)
        ok_d, rej_d = check_allowed("draft.bounded", tier="S", wave="3B")
        self.assertFalse(ok_d)
        self.assertEqual((rej_d or {}).get("status"), "handoff_to_cloud")


if __name__ == "__main__":
    unittest.main()
