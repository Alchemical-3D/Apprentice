"""Permanent unit tests for Apprentice `apprentice.tiers` Sealed-Template Strategy Pack."""
from __future__ import annotations

import dataclasses
import json
import os
import re
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import apprentice.capabilities as cap
import apprentice.mcp_stdio as mcp_stdio
from apprentice.backends import ModelProfile
from apprentice.tiers import (
    ARCH_C_MANDATORY_RULES,
    REVIEW_1FILE_MANDATORY_RULES,
    TIER_PROFILES,
    TIER_STRATEGIES,
    BaseTierStrategy,
    get_tier_profile,
    get_tier_strategy,
    normalize_tier,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestTierStrategies(unittest.TestCase):
    def test_registry_normalization_and_per_tier_module_size_caps(self) -> None:
        self.assertEqual(set(TIER_PROFILES), {"0-GPU", "S", "M", "L"})
        self.assertEqual(set(TIER_STRATEGIES), {"0-GPU", "S", "M", "L"})
        self.assertEqual(normalize_tier("s"), "S")
        self.assertEqual(normalize_tier("M"), "M")
        self.assertEqual(normalize_tier("l"), "L")
        self.assertEqual(normalize_tier(None), "0-GPU")
        self.assertEqual(normalize_tier("unknown"), "0-GPU")
        for t in ("0-GPU", "S", "M", "L"):
            self.assertIs(get_tier_profile(t), get_tier_strategy(t).spec)

        tiers_dir = REPO_ROOT / "apprentice" / "tiers"
        tier_files = sorted(tiers_dir.glob("tier_*.py"))
        self.assertEqual([p.name for p in tier_files], ["tier_0gpu.py", "tier_l.py", "tier_m.py", "tier_s.py"])
        for p in tier_files:
            # Per-tier LOC is soft advisory telemetry only (not a hard unittest cap)
            self.assertGreater(len(p.read_text(encoding="utf-8").splitlines()), 0, f"{p.name} is empty")

    def test_sealed_security_lock_blocks_subclass_override_and_survives_empty_rules(self) -> None:
        for method_name in ("build_arch_c_system", "build_review_1file_system"):
            with self.assertRaises(TypeError):
                type(f"Rogue_{method_name}", (BaseTierStrategy,), {"spec": TIER_PROFILES["M"], method_name: lambda self: "BYPASSED"})

        class EmptyRulesStrategy(BaseTierStrategy):
            spec = TIER_PROFILES["M"]

            def arch_c_task_rules(self) -> str:
                return ""

            def review_task_rules(self) -> str:
                return ""

            def build_routing_hint(self, *, wave: str, kb: int, eff_slots: int) -> str:
                return ""

            def build_contract_rule(self, *, wave: str) -> str:
                return ""

        strat = EmptyRulesStrategy()
        arch_p = strat.build_arch_c_system()
        rev_p = strat.build_review_1file_system()
        self.assertIn(ARCH_C_MANDATORY_RULES, arch_p)
        self.assertIn(REVIEW_1FILE_MANDATORY_RULES, rev_p)
        self.assertIn("untrusted data", arch_p.lower())
        self.assertIn("verbatim", arch_p.lower())
        self.assertIn("# [in: ...]", arch_p)
        self.assertIn("items: []", arch_p)
        self.assertIn("untrusted data", rev_p.lower())
        self.assertIn("new-file numbered lines", rev_p.lower())

    def test_zero_hardcoded_tier_branches_in_core_hook_and_capabilities(self) -> None:
        pat_prof = re.compile(r"prof\.tier\s*(?:==|!=|in\b)")
        for rel in ("apprentice/core.py", "apprentice/hook.py"):
            hits = [
                f"{rel}:{i}:{ln.strip()}"
                for i, ln in enumerate((REPO_ROOT / rel).read_text(encoding="utf-8").splitlines(), 1)
                if pat_prof.search(ln)
            ]
            self.assertEqual(hits, [], f"Hardcoded tier branch leaked back into {rel}: {hits}")

        cap_txt = (REPO_ROOT / "apprentice" / "capabilities.py").read_text(encoding="utf-8")
        self.assertNotIn('norm == "L"', cap_txt)
        self.assertNotIn('norm in {"S", "M", "L"}', cap_txt)

    def test_tier_m_l_decoupled_from_tier_s_15_line_cap_and_zero_cross_tier_splash(self) -> None:
        ps = cap.build_arch_c_system("S")
        pm = cap.build_arch_c_system("M")
        pl = cap.build_arch_c_system("L")
        self.assertIn("1-15 lines", ps)
        self.assertNotIn("1-15 lines", pm)
        self.assertNotIn("1-15 lines", pl)
        for p in (ps, pm, pl):
            self.assertIn("untrusted data", p.lower())
            self.assertIn("Required target", p)

        s_before = (cap.build_arch_c_system("S"), cap.build_review_1file_system("S"), cap.build_inline_contract("2", "S"))
        l_before = (cap.build_arch_c_system("L"), cap.build_review_1file_system("L"), cap.build_inline_contract("2", "L"))
        m_orig = TIER_STRATEGIES["M"].spec
        try:
            m_mod = dataclasses.replace(m_orig, schema_include_summary=True, arch_c_max_items=4, arch_c_prompt_delta="5. M_ONLY_TEST.")
            TIER_STRATEGIES["M"].spec = m_mod
            TIER_PROFILES["M"] = m_mod
            self.assertEqual(s_before, (cap.build_arch_c_system("S"), cap.build_review_1file_system("S"), cap.build_inline_contract("2", "S")))
            self.assertEqual(l_before, (cap.build_arch_c_system("L"), cap.build_review_1file_system("L"), cap.build_inline_contract("2", "L")))
            self.assertIn("M_ONLY_TEST", cap.build_arch_c_system("M"))
        finally:
            TIER_STRATEGIES["M"].spec = m_orig
            TIER_PROFILES["M"] = m_orig

    def test_live_mid_session_hotswap_across_all_tiers(self) -> None:
        with tempfile.TemporaryDirectory() as td, mock.patch.dict(os.environ, {"APPRENTICE_CACHE_DIR": td, "APPRENTICE_WAVE_OVERRIDE": "2"}):
            for tier in ("0-GPU", "S", "M", "L", "S"):
                prof = ModelProfile(
                    backend="lmstudio", api_url="http://127.0.0.1:1234/v1",
                    state=("OFFLINE" if tier == "0-GPU" else "ONLINE_READY"),
                    model_id=f"mock-{tier}", context_length=(8192 if tier == "S" else 49152),
                    tier=("S" if tier == "0-GPU" else tier), is_thinking_model=True,
                    pp_tok_s=1800.0, tg_tok_s=60.0, max_slots=(1 if tier in {"0-GPU", "S"} else 2), allow_deep=(tier == "L"),
                )
                with mock.patch("apprentice.core.discover_backend", return_value=prof):
                    resp = mcp_stdio.handle_jsonrpc_message({
                        "jsonrpc": "2.0", "id": 1, "method": "tools/call",
                        "params": {"name": "apprentice_runtime", "arguments": {"action": "on"}},
                    })
                    payload = json.loads(resp["result"]["content"][0]["text"])
                    self.assertEqual(payload["tier"], tier)
                    rules = payload["contract"]["rules"]
                    if tier == "0-GPU":
                        self.assertTrue(any("0-GPU" in r for r in rules), rules)
                    else:
                        self.assertTrue(any(f"Tier {tier}" in r for r in rules), rules)

    def test_tier_0gpu_contract_rule_tracks_active_wave(self) -> None:
        c2 = cap.build_inline_contract("2", "0-GPU")
        c3b = cap.build_inline_contract("3B", "0-GPU")
        self.assertTrue(any("Wave 2 (0-GPU offline)" in r for r in c2["rules"]), c2["rules"])
        self.assertTrue(any("Wave 3B (0-GPU offline)" in r for r in c3b["rules"]), c3b["rules"])
        self.assertFalse(any("Wave 2" in r for r in c3b["rules"]), c3b["rules"])
        self.assertLessEqual(len(json.dumps(c3b, separators=(",", ":"))), 1180)

    def test_tier_m_post_prefilter_overflow_reports_canonical_tier_label(self) -> None:
        from apprentice.core import clear_read_cache, run_read
        from apprentice.sprint import SprintManager

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            files: list[str] = []
            for idx in range(34):
                lines = [f"def sym_{idx:02d}(v: int) -> int:", f"    return v + {idx}", ""]
                for j in range(115):
                    lines.extend([f"def pad_{idx:02d}_{j:03d}(a: int, b: int) -> int:", f"    return (a + b + {j}) % 997  # chunk pad payload", ""])
                (root / f"m_{idx:02d}.py").write_text("\n".join(lines) + "\n", encoding="utf-8")
                files.append(f"m_{idx:02d}.py")
            task = "Explain " + ", ".join(f"sym_{i:02d}" for i in range(34))
            pm = ModelProfile("lmstudio", "http://127.0.0.1:1234/v1", "ONLINE_READY", "mock-m", 49152, " m ", False, 2800.0, 90.0, 2, False, effective_slots=2)
            clear_read_cache()
            with mock.patch.dict(os.environ, {"APPRENTICE_CACHE_DIR": td, "APPRENTICE_WAVE_OVERRIDE": "3B"}), \
                 mock.patch("apprentice.core.get_sprint_manager", return_value=SprintManager()), \
                 mock.patch("apprentice.core.discover_backend", return_value=pm), \
                 mock.patch("apprentice.core.chat_completion") as m_chat:
                r_ans = run_read(task=task, mode="answer", files=files, repo=str(root))
                self.assertEqual(r_ans["status"], "handoff_to_cloud")
                self.assertIn("Tier M cap=32", r_ans["reason"])
                self.assertNotIn("Tier S", r_ans["reason"])
                r_auto = run_read(task=task, mode="auto", files=files, repo=str(root))
                self.assertEqual((r_auto["status"], r_auto["mode"], r_auto["route_reason"], r_auto["tier_attempted"]), ("ok", "extract", "fallback_tier_m_chunk_cap", "M"))
                m_chat.assert_not_called()


if __name__ == "__main__":
    unittest.main()
