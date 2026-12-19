"""Regression & red-team tests for two-regime inline wire sweet spot, fair slice water-fill,
routing/schema-skip directives, and exhaustive-audit nudge suppression."""
from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from apprentice import foundation, grounding, hook, mcp_stdio, wire_budget
from apprentice.backends import ModelProfile
from apprentice.extractors import slice_files
from apprentice.grounding import build_bounded_outline_anchors
from apprentice.tiers import get_tier_strategy


class TestInlineWireSweetSpotAndRedTeam(unittest.TestCase):
    def setUp(self) -> None:
        foundation.clear_read_cache()

    def test_portable_dynamic_wire_budgets_and_env_override(self) -> None:
        # 100% portable linear dynamic scaling (12 KB -> 24 KB reads/tasks; 12-16 KB compound reviews)
        self.assertFalse(hasattr(wire_budget, "INLINE_SOFT_TARGET_BYTES"))
        self.assertFalse(hasattr(wire_budget, "inline_soft_wire_cap_bytes"))
        self.assertEqual(wire_budget.soft_read_char_budget("slice", 1), 10_200)
        self.assertEqual(wire_budget.soft_read_char_budget("slice", 2), 13_200)
        self.assertEqual(wire_budget.soft_read_char_budget("extract", 2), 13_200)
        self.assertEqual(wire_budget.soft_read_char_budget("extract", 5), 22_200)
        self.assertEqual(wire_budget.soft_read_char_budget("answer", 1, raw_input_bytes=90_000, base_budget=4800), 10_200)
        self.assertEqual(wire_budget.soft_read_char_budget("answer", 2, raw_input_bytes=90_000, base_budget=4800), 9_600)
        self.assertEqual(wire_budget.soft_read_char_budget("answer", 3, raw_input_bytes=90_000, base_budget=4800), 12_800)
        self.assertEqual(wire_budget.soft_read_char_budget("answer", 5, raw_input_bytes=180_000, base_budget=4800), 19_200)

        self.assertEqual(wire_budget.effective_wire_cap_bytes({"mode": "extract", "file": "a.py"}), 12_000)
        self.assertEqual(wire_budget.effective_wire_cap_bytes({"mode": "extract", "files": ["a.py", "b.py"]}), 15_000)
        self.assertEqual(wire_budget.effective_wire_cap_bytes({"mode": "slice", "file": "a.py", "slices": [{}, {}]}), 15_000)
        self.assertEqual(wire_budget.effective_wire_cap_bytes({"mode": "answer", "files": ["a.py", "b.py", "c.py"]}), 18_000)
        self.assertEqual(wire_budget.effective_wire_cap_bytes({"mode": "extract", "files": [f"f{i}.py" for i in range(5)]}), 24_000)
        self.assertEqual(wire_budget.effective_wire_cap_bytes({"mode": "tasks", "task_count": 2, "results": [{"file": "a.py"}, {"file": "b.py"}]}), 15_000)
        self.assertEqual(wire_budget.effective_wire_cap_bytes({"cpu_checks": {"ok": True}, "gpu_review": {"status": "ok"}}), 12_000)

        # Standard portable APPRENTICE_WIRE_CAP_BYTES override (clamped 4 KB..64 KB; invalid values ignored)
        with mock.patch.dict(os.environ, {"APPRENTICE_WIRE_CAP_BYTES": "9600"}):
            self.assertEqual(wire_budget.configured_wire_cap_bytes(), 9_600)
            self.assertEqual(wire_budget.effective_wire_cap_bytes({"mode": "extract", "files": ["a.py", "b.py"]}), 9_600)
            self.assertEqual(wire_budget.soft_read_char_budget("slice", 1), 7_800)
        with mock.patch.dict(os.environ, {"APPRENTICE_WIRE_CAP_BYTES": "1024"}):
            self.assertEqual(wire_budget.configured_wire_cap_bytes(), wire_budget.MIN_WIRE_CAP_BYTES)
        with mock.patch.dict(os.environ, {"APPRENTICE_WIRE_CAP_BYTES": "999999"}):
            self.assertEqual(wire_budget.configured_wire_cap_bytes(), wire_budget.MAX_ENV_WIRE_CAP_BYTES)
        with mock.patch.dict(os.environ, {"APPRENTICE_WIRE_CAP_BYTES": "not-an-int"}):
            self.assertIsNone(wire_budget.configured_wire_cap_bytes())
            self.assertEqual(wire_budget.effective_wire_cap_bytes({"mode": "extract", "file": "a.py"}), 12_000)

    def test_slice_fair_waterfill_zero_eviction_and_escape_heavy_wire_safety(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # 1) Multi-range same-file slice: both slices retained, clean line boundary, <= effective cap
            big = root / "big.py"
            big.write_text("\n".join(f"LINE_{i:04d} = 'payload_value_{i}_padding_text_here'" for i in range(1, 400)) + "\n", encoding="utf-8")
            res_2sl = mcp_stdio.dispatch_tool_call("apprentice_read", {
                "repo": str(root), "mode": "slice", "files": ["big.py#L10-L150", "big.py#L200-L265"],
            })
            self.assertEqual(res_2sl["status"], "ok")
            self.assertEqual(len(res_2sl.get("slices") or []), 2)
            self.assertLessEqual(wire_budget.serialized_utf8_bytes(res_2sl), wire_budget.effective_wire_cap_bytes(res_2sl))
            # Slice 2 (66 lines) must be 100% preserved by fair water-fill!
            self.assertEqual(len(res_2sl["slices"][1]["text"].splitlines()), 66)

            # 2) Adversarial 1.26x escape-heavy regex/backslash/Unicode file stays <= configured cap (and default 12 KB cap)!
            esc = root / "escape_heavy.py"
            esc_pat = '\\(?:[\\"\'\\n\\t]+)\\s*{(?P<k_%d>[^\\"}]+)}'
            esc.write_text(
                "\n".join(
                    f'PAT_{i:03d} = re.compile(r"' + (esc_pat % i) + '")  # — résumé Ω'
                    for i in range(1, 200)
                ) + "\n",
                encoding="utf-8",
            )
            res_esc = mcp_stdio.dispatch_tool_call("apprentice_read", {
                "repo": str(root), "mode": "slice", "files": ["escape_heavy.py#L1-L180"],
            })
            self.assertEqual(res_esc["status"], "ok")
            self.assertLessEqual(wire_budget.serialized_utf8_bytes(res_esc), wire_budget.WIRE_ENVELOPE_CAP_BYTES)
            with mock.patch.dict(os.environ, {"APPRENTICE_WIRE_CAP_BYTES": "9600"}):
                foundation.clear_read_cache()
                res_esc_env = mcp_stdio.dispatch_tool_call("apprentice_read", {
                    "repo": str(root), "mode": "slice", "files": ["escape_heavy.py#L1-L180"],
                })
                self.assertEqual(res_esc_env["status"], "ok")
                self.assertLessEqual(wire_budget.serialized_utf8_bytes(res_esc_env), 9_600)

            # 3) Adversarial 1 giant + 3 small slices: all 3 small slices stay 100% intact
            for nm in ("s1.py", "s2.py", "s3.py"):
                (root / nm).write_text("\n".join(f"X_{i} = {i}" for i in range(1, 21)) + "\n", encoding="utf-8")
            sl_adv = slice_files(
                [(big, (1, 250)), (root / "s1.py", (1, 20)), (root / "s2.py", (1, 20)), (root / "s3.py", (1, 20))],
                repo_root=root, max_total_chars=8_800,
            )
            self.assertEqual([len(s["text"].splitlines()) for s in sl_adv["slices"][1:]], [20, 20, 20])

    def test_outline_anchors_respect_portable_wire_ceiling(self) -> None:
        core_py = Path(__file__).resolve().parent.parent / "apprentice" / "core.py"
        fake_hunks = {"coverage": "partial", "blocks": [{"file": "apprentice/core.py", "lines": "L1-L120", "text": "x" * 7800}]}
        ol = build_bounded_outline_anchors(
            context_items=[(core_py, None)], repo_root=core_py.parent.parent, hunks=fake_hunks,
            raw_input_bytes=core_py.stat().st_size, has_targets=False, max_hunk_budget=8400,
        )
        est_total = 7800 + 900 + len(json.dumps(ol).encode("utf-8"))
        self.assertLessEqual(est_total, wire_budget.WIRE_ENVELOPE_CAP_BYTES)
        with mock.patch.dict(os.environ, {"APPRENTICE_WIRE_CAP_BYTES": "9600"}):
            ol_env = build_bounded_outline_anchors(
                context_items=[(core_py, None)], repo_root=core_py.parent.parent, hunks=fake_hunks,
                raw_input_bytes=core_py.stat().st_size, has_targets=False, max_hunk_budget=8400,
            )
            self.assertLessEqual(7800 + 900 + len(json.dumps(ol_env).encode("utf-8")), 9_600)

    def test_routing_hints_and_agents_md_schema_skip_and_spill_protocol(self) -> None:
        ag = (Path(__file__).resolve().parent.parent / "plugin/rules/AGENTS.md").read_text(encoding="utf-8")
        self.assertLessEqual(len(ag.encode("utf-8")), 3500)
        self.assertIn("never read mcp schema `.json`", ag.lower())
        self.assertIn("`#L` ranges", ag)
        self.assertIn("APPRENTICE_WIRE_CAP_BYTES", ag)
        for retired in ("output.txt", "PRE-WARM", "SHADOW CRITIC", "overwriteResult", "auto-sieved"):
            self.assertNotIn(retired, ag)
        for tier_k in ("L", "M", "0-GPU"):
            hint = get_tier_strategy(tier_k).build_routing_hint(kb=36, eff_slots=2)
            self.assertIn("skip MCP schema", hint)
        self.assertIn("do NOT call `apprentice_draft`", get_tier_strategy("0-GPU").build_routing_hint(kb=0, eff_slots=0))


if __name__ == "__main__":
    unittest.main()
