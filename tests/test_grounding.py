"""Tests for <1ms deterministic line-anchor grounding, quote snapping, and AST/secret checks."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from apprentice.grounding import (
    parse_structured_response,
    run_deterministic_review_checks,
    validate_staged_file,
    verify_grounded_items,
)


class TestGroundingAndOracles(unittest.TestCase):
    def test_parse_structured_response_variants(self) -> None:
        raw_fenced = 'Here is the result:\n```json\n{"summary":"ok","items":[{"file":"a.py","start_line":1,"end_line":2}]}\n```'
        parsed = parse_structured_response(raw_fenced)
        self.assertTrue(parsed["parsed_json"])
        self.assertEqual(parsed["summary"], "ok")
        self.assertEqual(len(parsed["items"]), 1)

        bad = parse_structured_response("Just plain text without JSON")
        self.assertFalse(bad["parsed_json"])
        self.assertIn("plain text", bad["raw_fallback"])

    def test_posix_suffix_disambiguation_and_quote_snap(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            f1 = repo / "skills" / "alpha" / "SKILL.md"
            f2 = repo / "skills" / "beta" / "SKILL.md"
            f1.parent.mkdir(parents=True)
            f2.parent.mkdir(parents=True)
            f1.write_text('line1\nalpha_key = 42\nmsg = (\n    "hello "\n    "world"\n)\n`code_tok` ok\n', encoding="utf-8")
            f2.write_text("line1\nline2\nline3\nbeta_key = 99\nline5\n", encoding="utf-8")

            items = [
                # Exact path-suffix match on colliding basename SKILL.md (PRIN-06)
                {"file": "alpha/SKILL.md", "start_line": 2, "end_line": 2, "quote": "alpha_key = 42", "finding": "alpha"},
                # Off-by-2 line shift auto-snaps deterministically to line 4
                {"file": "beta/SKILL.md", "start_line": 2, "end_line": 2, "quote": "beta_key = 99", "finding": "beta"},
                # Ordered verbatim fragments joined with '...' pass; fabricated fragment still fails
                {"file": "beta/SKILL.md", "start_line": 1, "end_line": 5, "quote": "line1 ... beta_key = 99", "finding": "elided"},
                {"file": "beta/SKILL.md", "start_line": 1, "end_line": 5, "quote": "line1 ... fake_key = 0", "finding": "bad_elided"},
                # Wrapped Python string literal & stripped backticks pass; wrong identifier still fails
                {"file": "alpha/SKILL.md", "start_line": 3, "end_line": 7, "quote": "hello world", "finding": "wrapped_str"},
                {"file": "alpha/SKILL.md", "start_line": 7, "end_line": 7, "quote": "code_tok ok", "finding": "backticks"},
                {"file": "alpha/SKILL.md", "start_line": 2, "end_line": 2, "quote": "alpha_var = 42", "finding": "wrong_ident"},
                # Out-of-bounds line rejected cleanly
                {"file": "alpha/SKILL.md", "start_line": 99, "end_line": 100, "quote": "nope", "finding": "bad"},
                # Quote mismatch flagged cleanly
                {"file": "alpha/SKILL.md", "start_line": 1, "end_line": 2, "quote": "totally fabricated", "finding": "hallucinated"},
            ]
            res = verify_grounded_items(items, source_paths=[f1, f2], repo_root=repo)
            self.assertEqual(res["verified_count"], 5)
            self.assertEqual(res["flagged_count"], 4)
            self.assertEqual(res["items"][0]["verify_note"], "EXACT_ANCHOR_AND_QUOTE")
            self.assertTrue(res["items"][1]["verified"])
            self.assertEqual(res["items"][1]["start_line"], 4)
            self.assertEqual(res["items"][2]["verify_note"], "EXACT_ELIDED_SEGMENTS")
            self.assertEqual(res["items"][3]["verify_note"], "QUOTE_MISMATCH")
            self.assertTrue(res["items"][4]["verified"])
            self.assertTrue(res["items"][5]["verified"])
            self.assertEqual(res["items"][6]["verify_note"], "QUOTE_MISMATCH")
            self.assertIn("OUT_OF_BOUNDS", res["items"][7]["verify_note"])
            self.assertEqual(res["items"][8]["verify_note"], "QUOTE_MISMATCH")

    def test_staged_validation_and_cpu_review_checks(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            good_py = repo / "good.py"
            good_py.write_text("import sys\nprint('SMOKE_PASS')\n", encoding="utf-8")
            v_ok = validate_staged_file(good_py, smoke_cmd=[], repo_root=repo)
            self.assertTrue(v_ok["syntax_ok"])

            v_smoke = validate_staged_file(good_py, smoke_cmd=["--flag"], repo_root=repo)
            self.assertTrue(v_smoke["smoke"]["ok"])
            self.assertIn("SMOKE_PASS", v_smoke["smoke"]["stdout"])

            bad_py = repo / "broken.py"
            bad_py.write_text("def broken(:\n    pass\n", encoding="utf-8")
            v_bad = validate_staged_file(bad_py)
            self.assertFalse(v_bad["syntax_ok"])

            # CPU review catches syntax errors & secret literals (constructed dynamically so test stays cleanroom)
            leak_py = repo / "leak.py"
            fake_aws = "AKIA" + "1234567890ABCDEF"
            leak_py.write_text(f"KEY = '{fake_aws}'\n", encoding="utf-8")
            chk = run_deterministic_review_checks(repo, [bad_py, leak_py])
            self.assertFalse(chk["ok"])
            self.assertEqual(len(chk["py_syntax_errors"]), 1)
            self.assertEqual(len(chk["secret_hits"]), 1)


if __name__ == "__main__":
    unittest.main()
