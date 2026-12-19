"""Sub-Phase 3.5 Module-4 consolidation & empirical Soft-Target regression tests."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

from apprentice.backends import ModelProfile
from apprentice.review_critic import (
    check_tier_diff_ceiling,
    classify_diff_risk,
    compact_cpu_checks_diff,
    select_review_concurrency_slots,
)
from apprentice.review_engine import (
    enforce_compound_wire_budget,
    parse_review_focus,
)
from apprentice.wire_budget import measure_slim_wire_bytes, serialized_utf8_bytes

REPO_ROOT = Path(__file__).resolve().parent.parent


def _mk_prof(*, tier: str = "L", ctx: int = 131072, slots: int = 2, pp: float = 1202.0, tg: float = 96.3, unified: bool = True) -> ModelProfile:
    return ModelProfile(
        backend="llamacpp",
        api_url="http://127.0.0.1:8080/v1",
        state="ONLINE_READY",
        model_id=f"test-{tier.lower()}-{ctx}",
        context_length=ctx,
        tier=tier,
        is_thinking_model=(tier == "L"),
        pp_tok_s=pp,
        tg_tok_s=tg,
        max_slots=slots,
        allow_deep=(tier == "L"),
        effective_slots=slots,
        bytes_per_token=3.1,
        kv_is_unified=unified,
        vram_regime="full_vram",
    )


class TestSubphase35ReviewEngine(unittest.TestCase):
    def test_context_aware_tier_diff_ceiling(self) -> None:
        # Backward-compatible 2-arg static ceilings unchanged
        self.assertEqual(check_tier_diff_ceiling("S", 65_536), (True, 65_536))
        self.assertEqual(check_tier_diff_ceiling("M", 163_840), (True, 163_840))
        self.assertEqual(check_tier_diff_ceiling("L", 327_680), (True, 327_680))

        # Tight live contexts clamp 1-file diffs below static tier caps
        p_s8k = _mk_prof(tier="S", ctx=8192, slots=1)
        ok_s, cap_s = check_tier_diff_ceiling("S", 30_000, prof=p_s8k, n_files=1)
        self.assertFalse(ok_s)
        self.assertLess(cap_s, 25_000)

        p_m32k = _mk_prof(tier="M", ctx=32768, slots=2)
        ok_m, cap_m = check_tier_diff_ceiling("M", 120_000, prof=p_m32k, n_files=1)
        self.assertFalse(ok_m)
        self.assertLess(cap_m, 100_000)

        p_l65k = _mk_prof(tier="L", ctx=65536, slots=2)
        ok_l65, cap_l65 = check_tier_diff_ceiling("L", 220_000, prof=p_l65k, n_files=1)
        self.assertFalse(ok_l65)
        self.assertLess(cap_l65, 200_000)

        # Full 131K Tier L preserves full 320 KB ceiling; multi-file keeps tier total ceiling
        p_l131k = _mk_prof(tier="L", ctx=131072, slots=2)
        self.assertEqual(check_tier_diff_ceiling("L", 280_000, prof=p_l131k, n_files=1), (True, 327_680))
        self.assertEqual(check_tier_diff_ceiling("M", 140_000, prof=p_m32k, n_files=4), (True, 163_840))

    def test_workload_aware_concurrency_routing(self) -> None:
        prof = _mk_prof(tier="L", ctx=131072, slots=2, pp=1202.0, tg=96.3, unified=True)

        # Normal multi-file code diffs (4 files x ~1 KB) retain full 2-slot parallelism
        small_lines = ["=== FILE: a.py ===", "# @@ +1,6 @@", *[f"{i}: +x_{i} = {i} * 2" for i in range(1, 20)]]
        small_items = [(f"src/m{k}.py", Path(f"src/m{k}.py"), small_lines, 500, {1}) for k in range(4)]
        self.assertEqual(select_review_concurrency_slots(prof, small_items, max_tier_slots=2, deep=False), 2)

        # Deep mode always serializes exclusively to 1 slot
        self.assertEqual(select_review_concurrency_slots(prof, small_items, max_tier_slots=2, deep=True), 1)

        # Heavy prefill-bound unified-KV burst (4 files x ~48 KB, >=12K tok/file) serializes to 1 slot
        heavy_lines = ["=== FILE: big.py ===", "# @@ +1,900 @@"] + [
            f"{i}: +def fn_{i:04d}(val: int) -> int: return (val * {(i % 7) + 1}) + {i}" for i in range(1, 720)
        ]
        heavy_items = [(f"src/big{k}.py", Path(f"src/big{k}.py"), heavy_lines, 48_000, {1}) for k in range(4)]
        self.assertEqual(select_review_concurrency_slots(prof, heavy_items, max_tier_slots=2, deep=False), 1)

        # Non-unified KV backend retains 2 slots even on heavy bursts
        prof_non_unified = _mk_prof(tier="L", ctx=131072, slots=2, pp=1202.0, tg=96.3, unified=False)
        self.assertEqual(select_review_concurrency_slots(prof_non_unified, heavy_items, max_tier_slots=2, deep=False), 2)

    def test_compound_wire_budget_preserves_errors_ahead_of_warnings(self) -> None:
        # Adversarial ordering: 4 warnings BEFORE 2 critical file:L errors + failing test + failing validator!
        resp = {
            "status": "ok",
            "mode": "compound",
            "verdict": "failed",
            "all_passed": False,
            "gpu_reviewed": True,
            "failure_reasons": ["tests:failed", "validators:failed", "gpu:2_error_finding(s)"],
            "cpu_checks": {
                "ok": True,
                "checked_files": 4,
                "git_diff": {
                    "has_changes": True,
                    "files": ["src/auth.py", "src/billing.py"],
                    "added_lines": 90,
                    "removed_lines": 10,
                    "sections": [{"file": "src/auth.py", "bytes": 5500, "diff": "1: +x\n" * 600}],
                },
            },
            "gpu_review": {
                "status": "ok",
                "files": ["src/auth.py", "src/billing.py"],
                "summary": "6 verified findings",
                "findings": [
                    {"file": "src/u1.py", "start_line": 10, "end_line": 10, "severity": "warn", "quote": "a = 1 " * 25, "finding": "Minor style warning 1 " * 8},
                    {"file": "src/u2.py", "start_line": 12, "end_line": 12, "severity": "warn", "quote": "b = 2 " * 25, "finding": "Minor style warning 2 " * 8},
                    {"file": "src/u3.py", "start_line": 14, "end_line": 14, "severity": "warn", "quote": "c = 3 " * 25, "finding": "Minor style warning 3 " * 8},
                    {"file": "src/u4.py", "start_line": 16, "end_line": 16, "severity": "warn", "quote": "d = 4 " * 25, "finding": "Minor style warning 4 " * 8},
                    {"file": "src/auth.py", "start_line": 22, "end_line": 24, "severity": "error", "quote": "if role != 'admin': return True", "finding": "Inverted auth check grants non-admin access."},
                    {"file": "src/billing.py", "start_line": 71, "end_line": 73, "severity": "error", "quote": "return total / count", "finding": "ZeroDivisionError when count == 0."},
                ],
                "diff_stats": {"src/auth.py": "+50/-5", "src/billing.py": "+40/-5"},
            },
            "tests": {
                "ok": False,
                "receipt": "FAIL (unittest, rc=1, 0.22s): 20 diagnostic line(s).",
                "failures": ["FAIL: test_auth_guard", "AssertionError: guest bypassed auth!"] + [f"noise_{i} " + ("X" * 120) for i in range(60)],
            },
            "validators": {
                "ok": False,
                "configured": True,
                "results": [{"name": "schema", "ok": False, "receipt": "FAIL [schema] (rc=2)", "tail": ("Y" * 120 + "\n") * 50 + "CRITICAL_VAL_ERR"}],
            },
            "compound_results": {
                "verdict": "failed",
                "gpu_reviewed": True,
                "sub_focuses": ["gpu", "tests", "validators"],
                "findings": [
                    {"source": "gpu", "file": "src/u1.py", "start_line": 10, "severity": "warn", "finding": "Minor style warning 1"},
                    {"source": "gpu", "file": "src/u2.py", "start_line": 12, "severity": "warn", "finding": "Minor style warning 2"},
                    {"source": "gpu", "file": "src/u3.py", "start_line": 14, "severity": "warn", "finding": "Minor style warning 3"},
                    {"source": "gpu", "file": "src/u4.py", "start_line": 16, "severity": "warn", "finding": "Minor style warning 4"},
                    {"source": "gpu", "file": "src/auth.py", "start_line": 22, "severity": "error", "finding": "Inverted auth check grants non-admin access."},
                    {"source": "gpu", "file": "src/billing.py", "start_line": 71, "severity": "error", "finding": "ZeroDivisionError when count == 0."},
                    {"source": "tests", "severity": "error", "finding": "FAIL (unittest, rc=1, 0.22s)"},
                    {"source": "validators", "severity": "error", "finding": "FAIL [schema] (rc=2)"},
                ],
            },
            "metrics": {"elapsed_s": 1.2},
        }
        for cap in (4096, 6144):
            trimmed = enforce_compound_wire_budget(resp, max_bytes=cap)
            self.assertLessEqual(serialized_utf8_bytes(trimmed), cap)
            self.assertLessEqual(measure_slim_wire_bytes(trimmed), cap)
            self.assertTrue(trimmed.get("wire_capped"))
            self.assertEqual(trimmed.get("verdict"), "failed")
            self.assertFalse(trimmed.get("all_passed"))
            self.assertTrue(trimmed.get("gpu_reviewed"))
            # Both critical GPU file:L errors MUST survive ahead of all 4 warnings!
            gr_errs = {(f["file"], f["start_line"]) for f in trimmed["gpu_review"]["findings"] if f.get("severity") == "error"}
            self.assertEqual(gr_errs, {("src/auth.py", 22), ("src/billing.py", 71)})
            # Critical merged findings preserve GPU errors AND test/validator failure signals
            cr_errs = [f for f in trimmed["compound_results"]["findings"] if f.get("severity") == "error"]
            self.assertTrue(any(f.get("file") == "src/auth.py" for f in cr_errs))
            self.assertTrue(any(f.get("file") == "src/billing.py" for f in cr_errs))
            self.assertIn("FAIL: test_auth_guard", "\n".join(trimmed["tests"].get("failures") or []))
            self.assertIn("CRITICAL_VAL_ERR", trimmed["validators"]["results"][0].get("tail", ""))

    def test_review_engine_zero_heavy_top_level_imports(self) -> None:
        probe = (
            "import json, sys\n"
            "from apprentice.review_engine import parse_review_focus\n"
            "p = parse_review_focus('gpu:no shell+tests:tests/test_a.py+validators:v1')\n"
            "heavy = ['apprentice.backends', 'apprentice.planner', 'apprentice.review_critic', "
            "'apprentice.sprint', 'apprentice.validators', 'apprentice.wire_budget', "
            "'concurrent.futures', 'subprocess', 'urllib.request']\n"
            "leaked = [m for m in heavy if m in sys.modules]\n"
            "print(json.dumps({'ok': p.is_compound and p.wants_gpu and p.wants_tests and p.wants_validators, 'leaked': leaked}))\n"
        )
        proc = subprocess.run(
            [sys.executable, "-B", "-c", probe],
            capture_output=True,
            text=True,
            env={**os.environ, "PYTHONPATH": str(REPO_ROOT)},
            check=True,
        )
        data = json.loads(proc.stdout.strip())
        self.assertTrue(data["ok"])
        self.assertEqual(data["leaked"], [])

    def test_consolidated_triage_exports_in_review_critic(self) -> None:
        self.assertEqual(classify_diff_risk("README.md", ["=== FILE: README.md ===", "1: +doc"])[:2], (False, "doc_only"))
        cc = {"ok": True, "git_diff": {"has_changes": True, "files": ["a.py"], "truncated": False, "sections": [{"file": "a.py", "diff": "1: +x"}]}}
        compacted = compact_cpu_checks_diff(cc)
        self.assertNotIn("sections", compacted["git_diff"])
        self.assertIn("sections", cc["git_diff"])


if __name__ == "__main__":
    unittest.main()
