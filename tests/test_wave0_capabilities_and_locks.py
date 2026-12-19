"""Wave 0 capability matrix, negative Wave 1..4 locks, pure-stdlib AST audit, and ceiling tripwires."""
from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from apprentice import capabilities, mcp_stdio
from apprentice.core import run_draft, run_read, run_review, run_runtime
from apprentice.hook import evaluate_hook_event
from apprentice.sprint import set_session_control

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestWave0CapabilitiesAndLocks(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self._old_cache = os.environ.get("APPRENTICE_CACHE_DIR")
        self._old_wave = os.environ.pop("APPRENTICE_WAVE_OVERRIDE", None)
        os.environ["APPRENTICE_CACHE_DIR"] = str(Path(self._tmp.name) / "cache")
        self.repo = Path(self._tmp.name) / "repo"
        self.repo.mkdir()
        (self.repo / "sample.py").write_text("VAL = 42\ndef run(x):\n    return x + VAL\n", encoding="utf-8")

    def tearDown(self) -> None:
        if self._old_cache is None:
            os.environ.pop("APPRENTICE_CACHE_DIR", None)
        else:
            os.environ["APPRENTICE_CACHE_DIR"] = self._old_cache
        if self._old_wave is None:
            os.environ.pop("APPRENTICE_WAVE_OVERRIDE", None)
        else:
            os.environ["APPRENTICE_WAVE_OVERRIDE"] = self._old_wave
        self._tmp.cleanup()

    def test_code_pinned_wave0_and_matrix_progression(self) -> None:
        # Retired Wave 0..4 scaffolding symbols must stay permanently absent
        for retired in ("ENABLED_WAVE", "get_active_wave", "is_wave_enabled", "WAVE_RANK", "wave0_profile_dict"):
            self.assertFalse(hasattr(capabilities, retired), f"Retired symbol {retired!r} leaked on capabilities")

        # 0-GPU ops allowed across ALL tiers (including 0-GPU and degraded_offload)
        for op in ("read.outline", "read.extract", "read.sieve", "read.slice", "review.cpu", "review.tests", "review.validators", "runtime.control"):
            for tier in ("0-GPU", "S", "M", "L"):
                ok, rej = capabilities.check_allowed(op, tier=tier, vram_regime="degraded_offload")
                self.assertTrue(ok, f"Expected 0-GPU {op} allowed on {tier}: {rej}")

        # Deferred ops rejected cleanly with status='unsupported'
        ok_map, rej_map = capabilities.check_allowed("read.map", tier="L")
        self.assertFalse(ok_map)
        assert rej_map is not None
        self.assertEqual(rej_map["status"], "unsupported")

        # Tier locks & degraded_offload guards
        ok_deep_m, rej_m = capabilities.check_allowed("deep", tier="M")
        self.assertFalse(ok_deep_m)
        self.assertEqual((rej_m or {}).get("status"), "handoff_to_cloud")
        ok_deep_l, _ = capabilities.check_allowed("deep", tier="L")
        self.assertTrue(ok_deep_l)

        ok_deg, rej_deg = capabilities.check_allowed("read.tasks", tier="M", vram_regime="degraded_offload")
        self.assertFalse(ok_deg)
        self.assertEqual((rej_deg or {}).get("vram_regime"), "degraded_offload")
        ok_deg_ans, rej_deg_ans = capabilities.check_allowed("read.answer", tier="M", vram_regime="degraded_offload")
        self.assertFalse(ok_deg_ans)
        self.assertEqual((rej_deg_ans or {}).get("vram_regime"), "degraded_offload")

        # Uniform >=4 KB entry floor (no sweeping >4 KB GPU floor walls)
        self.assertEqual(capabilities.MIN_READ_FLOOR_BYTES, 4096)
        self.assertFalse(hasattr(capabilities, "dynamic_roi_floor_bytes"))

    def test_pure_stdlib_ast_audit_ceilings_and_wire_snippet_preservation(self) -> None:
        # 1) Every apprentice/**/*.py imports ONLY stdlib + relative internal modules (zero pip/venv/Homunculus lock-in)
        stdlib = set(sys.stdlib_module_names)
        py_files = sorted((REPO_ROOT / "apprentice").rglob("*.py"))
        self.assertGreater(len(py_files), 0)
        for py in py_files:
            rel_py = py.relative_to(REPO_ROOT)
            tree = ast.parse(py.read_text(encoding="utf-8"), filename=str(py))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".", 1)[0]
                        self.assertIn(top, stdlib | {"apprentice"}, f"Non-stdlib import {top!r} in {rel_py}")
                elif isinstance(node, ast.ImportFrom):
                    if node.level > 0:
                        continue
                    top = (node.module or "").split(".", 1)[0]
                    self.assertIn(top, stdlib | {"apprentice"}, f"Non-stdlib import {top!r} in {rel_py}")

        # 2) Strict structural ceilings across ALL tiers (AGENTS.md <= 3500 B; SKILL.md <= 3500 B hard cap)
        self.assertLessEqual((REPO_ROOT / "plugin" / "rules" / "AGENTS.md").stat().st_size, 3500)
        self.assertLessEqual((REPO_ROOT / "plugin" / "skills" / "apprentice" / "SKILL.md").stat().st_size, 3500)
        for t in ("0-GPU", "S", "M", "L", None):
            defs = capabilities.active_tool_definitions(t)
            self.assertLessEqual(len(defs), 4)
            self.assertLessEqual(sum(len(d["inputSchema"]["properties"]) for d in defs), 26)

        # 3) _slim_wire_dict NEVER drops verbatim blocks/slices/snippets even > 12 KB!
        huge = {
            "blocks": [{"file": "a.py", "text": "X" * 6000}],
            "slices": [{"file": "b.py", "text": "Y" * 6000}],
            "snippets": [{"file": "c.py", "text": "Z" * 6000}],
            "metrics": {"elapsed_s": 0.01, "wire_bytes": 19000, "deep": False, "net_tokens_saved": 500},
        }
        slim = mcp_stdio._slim_wire_dict(huge)
        self.assertEqual(len(slim["blocks"]), 1)
        self.assertEqual(len(slim["slices"]), 1)
        self.assertEqual(len(slim["snippets"]), 1)
        self.assertNotIn("wire_bytes", slim["metrics"])
        self.assertEqual(slim["metrics"]["net_tokens_saved"], 500)


if __name__ == "__main__":
    unittest.main()
