"""Tests for <1ms deterministic line-anchor grounding, quote snapping, and AST/secret checks."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from apprentice.draft_engine import build_allowlisted_smoke_cmd as _build_allowlisted_smoke_cmd, extract_fenced_code, validate_staged_file
from apprentice.grounding import (
    parse_structured_response,
    verify_grounded_items,
)
from apprentice.validators import run_deterministic_review_checks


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

        # Stray Windows-path backslashes (e.g. .\install.ps1) recover without corrupting valid escapes (C:\install)
        win_raw = r'{"summary":"ok","items":[{"file":"README.md","start_line":1,"end_line":1,"quote":"bash install.sh\n.\install.ps1 C:\\install"}]}'
        win_parsed = parse_structured_response(win_raw)
        self.assertTrue(win_parsed["parsed_json"])
        self.assertIn(r".\install.ps1 C:\install", win_parsed["items"][0]["quote"])

        trunc = parse_structured_response('{"summary":"cut off')
        self.assertFalse(trunc["parsed_json"])

        # Option A raw_decode: recovers valid structured JSON even when trailing prose includes `{...}`
        trailing = parse_structured_response('{"summary":"ok","items":[],"open_questions":[]} Note: {ignored trailing brace}')
        self.assertTrue(trailing["parsed_json"])
        self.assertEqual(trailing["summary"], "ok")
        non_schema_prefix = parse_structured_response('{"noise":1} trailing junk')
        self.assertFalse(non_schema_prefix["parsed_json"])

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

            # R2-1: `-m unittest` runs Python module runner (catching failures even without __main__)
            ut_pass = repo / "test_ut_pass.py"
            ut_pass.write_text("import unittest\nclass T(unittest.TestCase):\n    def test_ok(self):\n        self.assertEqual(2+2, 4)\n", encoding="utf-8")
            v_ut_ok = validate_staged_file(ut_pass, smoke_cmd=["-m", "unittest"], repo_root=repo)
            self.assertTrue(v_ut_ok["smoke"]["ok"])
            ut_fail = repo / "test_ut_fail.py"
            ut_fail.write_text("import unittest\nclass T(unittest.TestCase):\n    def test_bad(self):\n        self.assertEqual(2+2, 5)\n", encoding="utf-8")
            v_ut_fail = validate_staged_file(ut_fail, smoke_cmd="-m unittest -v", repo_root=repo)
            self.assertFalse(v_ut_fail["smoke"]["ok"])

            # R2-2: Unclosed fenced code block (with or without preamble) strips opening fence cleanly
            self.assertEqual(extract_fenced_code("Here is code:\n```python\nx = 1\ny = 2\n"), "x = 1\ny = 2\n")
            self.assertEqual(extract_fenced_code("```py\ndef f():\n    return 3\n```"), "def f():\n    return 3\n")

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

    def test_round1_diff_prefix_strip_and_md_only_bold_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            py_f = root / "math_ops.py"
            py_f.write_text("def power(x):\n    return x ** 2\n", encoding="utf-8")
            md_f = root / "guide.md"
            md_f.write_text(
                "- **Core Goal**: Keep `>= 4 KB` reads local.\n"
                "| **`<= 2`** *(hard tier cap)* | 500 * 2 * 3 |\n",
                encoding="utf-8",
            )

            res = verify_grounded_items(
                [
                    # Leading diff '+' stripped cleanly on .py
                    {"file": "math_ops.py", "start_line": 2, "end_line": 2, "quote": "+    return x ** 2", "finding": "ok"},
                    # '**' MUST NOT be stripped on .py (x ** 2 != x 2)
                    {"file": "math_ops.py", "start_line": 2, "end_line": 2, "quote": "return x 2", "finding": "bad"},
                    # '**' bold & '*...*' italic emphasis normalized ONLY on .md files (arithmetic ' * ' preserved)
                    {"file": "guide.md", "start_line": 1, "end_line": 1, "quote": "Core Goal: Keep >= 4 KB reads local.", "finding": "ok"},
                    {"file": "guide.md", "start_line": 2, "end_line": 2, "quote": "<= 2 (hard tier cap)", "finding": "italic ok"},
                    {"file": "guide.md", "start_line": 2, "end_line": 2, "quote": "500 2 3", "finding": "math bad"},
                ],
                source_paths=[py_f, md_f],
                repo_root=root,
            )
            self.assertTrue(res["items"][0]["verified"])
            self.assertFalse(res["items"][1]["verified"])
            self.assertTrue(res["items"][2]["verified"])
            self.assertEqual(res["items"][2]["verify_note"], "EXACT_MD_EMPHASIS_NORMALIZED")
            self.assertTrue(res["items"][3]["verified"])
            self.assertEqual(res["items"][3]["verify_note"], "EXACT_MD_EMPHASIS_NORMALIZED")
            self.assertFalse(res["items"][4]["verified"])

    def test_sprint3_multiline_pep8_signature_grounding(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            py_f = root / "sig.py"
            py_f.write_text(
                "def compute_budget(\n"
                "    ctx: int,\n"
                "    *,\n"
                "    deep: bool = False,\n"
                ") -> int:\n"
                "    return ctx\n",
                encoding="utf-8",
            )
            res = verify_grounded_items(
                [
                    # Single-line quote of a PEP-8 multi-line signature must verify cleanly
                    {"file": "sig.py", "start_line": 1, "end_line": 5, "quote": "def compute_budget(ctx: int, *, deep: bool = False) -> int:", "finding": "ok"},
                    # Hallucinated default value MUST still fail verification
                    {"file": "sig.py", "start_line": 1, "end_line": 5, "quote": "def compute_budget(ctx: int, *, deep: bool = True) -> int:", "finding": "bad"},
                ],
                source_paths=[py_f],
                repo_root=root,
            )
            self.assertTrue(res["items"][0]["verified"])
            self.assertFalse(res["items"][1]["verified"])

    def test_sprint4a_security_truth_and_quote_normalization(self) -> None:
        from unittest import mock
        import os
        import subprocess
        from apprentice.grounding import redact_secrets

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # D-1: smoke_cmd rejects arbitrary executables and scrubs sensitive env vars
            py_f = root / "env_check.py"
            py_f.write_text("import os\nassert 'ANTHROPIC_API_KEY' not in os.environ\nprint('CLEAN_ENV')\n", encoding="utf-8")
            old_k = os.environ.get("ANTHROPIC_API_KEY")
            os.environ["ANTHROPIC_API_KEY"] = "sk-" + "ant-api03-" + "TEST_SECRET_VALUE_1234567890"
            try:
                bad_smoke = validate_staged_file(py_f, smoke_cmd=["curl", "http://example.com"])
                self.assertFalse(bad_smoke["smoke"]["ran"])
                self.assertIn("SMOKE_REJECTED", bad_smoke["smoke"]["stderr"])
                bad_mod = validate_staged_file(py_f, smoke_cmd=["-m", "http.server"])
                self.assertFalse(bad_mod["smoke"]["ran"])
                bad_c = validate_staged_file(py_f, smoke_cmd=["python3", "-c", "print(1)"])
                self.assertFalse(bad_c["smoke"]["ran"])
                ok_smoke = validate_staged_file(py_f, smoke_cmd=["--check"])
                self.assertTrue(ok_smoke["smoke"]["ok"])
                self.assertIn("CLEAN_ENV", ok_smoke["smoke"]["stdout"])
            finally:
                if old_k is None:
                    os.environ.pop("ANTHROPIC_API_KEY", None)
                else:
                    os.environ["ANTHROPIC_API_KEY"] = old_k

            # D-3, D-6, D-10, C-6, and quote-style/\n normalization
            dot_f = root / ".github" / "workflows" / "ci.yml"
            dot_f.parent.mkdir(parents=True)
            dot_f.write_text("name: CI\non: [push]\n", encoding="utf-8")
            u1 = root / "a" / "shared" / "utils.py"
            u2 = root / "b" / "shared" / "utils.py"
            u1.parent.mkdir(parents=True)
            u2.parent.mkdir(parents=True)
            long_body = "\n".join(f'LINE_{i} = "val_{i}"' for i in range(1, 55)) + "\n"
            u1.write_text(long_body, encoding="utf-8")
            u2.write_text('KEY = "sk-ant-api03-' + 'A' * 24 + '"\n', encoding="utf-8")

            res = verify_grounded_items(
                [
                    # D-6: dot-dir path preserved intact (not stripped to github/workflows/ci.yml)
                    {"file": "./.github/workflows/ci.yml", "start_line": 1, "end_line": 2, "quote": "name: CI", "finding": "ci"},
                    # D-3: empty & 1-char quotes & full-file span rejected
                    {"file": "a/shared/utils.py", "start_line": 1, "end_line": 1, "quote": "", "finding": "empty"},
                    {"file": "a/shared/utils.py", "start_line": 1, "end_line": 1, "quote": "x", "finding": "tiny"},
                    {"file": "a/shared/utils.py", "start_line": 1, "end_line": 54, "quote": 'LINE_1 = "val_1"', "finding": "wide"},
                    # D-10: ambiguous 2-segment suffix flagged instead of silently picking last file
                    {"file": "shared/utils.py", "start_line": 1, "end_line": 1, "quote": 'LINE_1 = "val_1"', "finding": "ambig"},
                    # Live fix: single-quote swap and literal \n normalize cleanly
                    {"file": "a/shared/utils.py", "start_line": 1, "end_line": 2, "quote": "LINE_1 = 'val_1'\\nLINE_2 = 'val_2'", "finding": "qswap"},
                    # C-6: secret literal inside quote/finding is redacted before returning to cloud
                    {"file": "b/shared/utils.py", "start_line": 1, "end_line": 1, "quote": 'KEY = "sk-ant-api03-' + 'A' * 24 + '"', "finding": "Found sk-proj-" + "B" * 24},
                ],
                source_paths=[dot_f, u1, u2],
                repo_root=root,
            )
            self.assertTrue(res["items"][0]["verified"])
            self.assertEqual(res["items"][0]["file"], ".github/workflows/ci.yml")
            self.assertEqual(res["items"][1]["verify_note"], "NO_QUOTE")
            self.assertEqual(res["items"][2]["verify_note"], "QUOTE_TOO_SHORT")
            self.assertIn("SPAN_TOO_WIDE", res["items"][3]["verify_note"])
            self.assertIn("AMBIGUOUS_SUFFIX", res["items"][4]["verify_note"])
            self.assertTrue(res["items"][5]["verified"])
            self.assertEqual(res["items"][5]["verify_note"], "EXACT_QUOTE_STYLE_NORMALIZED")
            self.assertIn("[REDACTED:SECRET]", res["items"][6]["quote"])
            self.assertIn("[REDACTED:SECRET]", res["items"][6]["finding"])
            self.assertNotIn("sk-ant-", res["items"][6]["quote"])

            # D-3: zero items reports verified_pct=None (not 100.0)
            empty_v = verify_grounded_items([], source_paths=[dot_f], repo_root=root)
            self.assertIsNone(empty_v["verified_pct"])

            # D-4: broadened secret regex catches modern Anthropic, OpenAI proj, Google, Slack, GitHub PATs
            for sample in (
                "sk-ant-api03-" + "X" * 24,
                "sk-proj-" + "Y" * 24,
                "AIza" + "Z" * 35,
                "xoxb-" + "1234567890-abc",
                "github_pat_" + "W" * 52,
            ):
                self.assertEqual(redact_secrets(sample), "[REDACTED:SECRET]")

            # v5 portability: Homunculus special-casing is permanently deleted from grounding.py
            import apprentice.grounding as gr_mod
            self.assertFalse(hasattr(gr_mod, "_resolve_optional_homunculus_root"))
            chk = run_deterministic_review_checks(root, [u2])
            self.assertFalse(chk["ok"])
            self.assertEqual(len(chk["secret_hits"]), 1)
            self.assertNotIn("homunculus_oracles", chk)

            # D-5: Relative fp + resolved repo_root must not crash with ValueError
            old_cwd = os.getcwd()
            os.chdir(root)
            try:
                chk_rel = run_deterministic_review_checks(root.resolve(), [Path("a/shared/utils.py")])
                self.assertTrue(chk_rel["ok"])
            finally:
                os.chdir(old_cwd)

    def test_sprint4b_smoke_cmd_discover_and_staged_path_normalization(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td) / "repo"
            stage = Path(td) / "stage"
            repo.mkdir()
            stage.mkdir()
            (repo / "helper.py").write_text("def double(x): return x * 2\n", encoding="utf-8")
            st = stage / "test_helper.py"
            st.write_text(
                "import unittest\nfrom helper import double\n"
                "class T(unittest.TestCase):\n"
                "    def test_ok(self): self.assertEqual(double(3), 6)\n"
                "    def test_zero(self): self.assertEqual(double(0), 0)\n",
                encoding="utf-8",
            )

            # Vector 1: unittest discover -s tests -v (flag form & positional form & -k filter)
            for sc in (
                ["-m", "unittest", "discover", "-s", "tests", "-v"],
                "python3 -m unittest discover tests -p test_*.py -v -f",
                ["-m", "unittest", "discover", "--start-directory=tests", "-k", "test_ok", "-v"],
                ["-m", "unittest", "tests/test_helper.py", "-v"],
                ["-m", "unittest", "tests.test_helper", "-v"],
                ["-m", "unittest", "test_helper.T.test_ok", "-v"],
            ):
                val = validate_staged_file(st, smoke_cmd=sc, repo_root=repo)
                self.assertTrue(val["syntax_ok"], f"Syntax failed for {sc}")
                self.assertTrue(val["smoke"]["ok"], f"Smoke failed for {sc}: {val['smoke']}")

            # Vector 2: -k filter preserves selective test execution (only 1 test runs, not 2)
            v_k = validate_staged_file(st, smoke_cmd=["-m", "unittest", "discover", "-s", "tests", "-k", "test_zero", "-v"], repo_root=repo)
            self.assertIn("Ran 1 test", v_k["smoke"]["stderr"])

            # Vector 3: pytest staged path & nodeid rewriting preserves flags without altering test filter
            cmd_p1, err_p1 = _build_allowlisted_smoke_cmd(st, ["-m", "pytest", "tests/test_helper.py", "-q", "-k", "ok"])
            self.assertIsNone(err_p1)
            self.assertEqual(cmd_p1[-4:], ["test_helper.py", "-q", "-k", "ok"])
            cmd_p2, err_p2 = _build_allowlisted_smoke_cmd(st, ["-m", "pytest", "tests/test_helper.py::T::test_ok", "-q"])
            self.assertIsNone(err_p2)
            self.assertEqual(cmd_p2[-2:], ["test_helper.py::T::test_ok", "-q"])

            # Vector 4: Disallowed modules/flags remain strictly rejected
            for bad in (["-m", "os"], ["-c", "print(1)"], ["bash", "-c", "id"], ["scratch/other_evil.py", "--self-test"]):
                cmd_b, err_b = _build_allowlisted_smoke_cmd(st, bad)
                self.assertIsNone(cmd_b)
                self.assertIn("SMOKE_REJECTED", err_b or "")

            # Vector 5 (Option A): Direct repo-relative script smoke runs with cwd=repo_root & APPRENTICE_REPO_ROOT
            (repo / "config").mkdir()
            (repo / "config" / "data.txt").write_text("READY\n", encoding="utf-8")
            cli_st = stage / "reconcile.py"
            cli_st.write_text(
                "import os, sys\nfrom pathlib import Path\n"
                "assert Path('config/data.txt').read_text(encoding='utf-8').strip() == 'READY'\n"
                "assert Path(os.environ['APPRENTICE_REPO_ROOT']).resolve() == Path.cwd().resolve()\n"
                "assert '--self-test' in sys.argv\nprint('OK')\n",
                encoding="utf-8",
            )
            for sc_cli in (["scratch/reconcile.py", "--self-test"], ["scratch\\reconcile.py", "--self-test"]):
                v_cli = validate_staged_file(cli_st, smoke_cmd=sc_cli, repo_root=repo)
                self.assertTrue(v_cli["smoke"]["ran"])
                self.assertTrue(v_cli["smoke"]["ok"], f"Option A smoke failed: {v_cli['smoke']}")
                self.assertEqual(v_cli["smoke"]["stdout"], "OK")

    def test_port03_salvage_trailing_clipped_item_and_fail_closed(self) -> None:
        from apprentice.grounding import parse_structured_response
        trunc = (
            '{"items": ['
            '{"start_line": 10, "end_line": 15, "quote": "def alpha():", "finding": "alpha"}, '
            '{"start_line": 42, "end_line": 48, "quote": "review_1file_max_lines=80", "finding": "clipped mid-sent'
        )
        p = parse_structured_response(trunc)
        self.assertEqual(len(p["items"]), 2)
        self.assertEqual((p["items"][1]["start_line"], p["items"][1]["end_line"]), (42, 48))
        self.assertEqual(p["items"][1]["quote"], "review_1file_max_lines=80")
        bad = '{"items": [{"start_line": 10, "end_line": 15, "quote": "ok", "finding": "f"}, {"start_line": 99, "end_line": 100, "quote": "unclosed'
        self.assertEqual(len(parse_structured_response(bad)["items"]), 1)

    def test_arch_c_schema_file_first_and_compact_json_header(self) -> None:
        from apprentice.tiers import get_tier_strategy
        strat = get_tier_strategy("L")
        schema = strat.build_arch_c_schema(["a.md", "b.md"])
        item_schema = schema["json_schema"]["schema"]["properties"]["items"]["items"]
        self.assertEqual(list(item_schema["properties"].keys())[0], "file")
        self.assertEqual(item_schema["required"], list(item_schema["properties"].keys()))
        self.assertIn("compact single-line JSON", strat.build_arch_c_system())

    def test_verify_inner_quote_elision_fallback_and_safety_gate(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "guide.md").write_text(
                '1. Bolts **overtightened past 1.2 Nm** pull the brass insert ("jacking") and crack.\n',
                encoding="utf-8",
            )
            (root / "safety.py").write_text(
                'EXTS = {".step", ".stp", ".stl", ".3mf", ".iges", ".igs", ".fcstd"}\n',
                encoding="utf-8",
            )
            items = [
                {"file": "guide.md", "start_line": 1, "end_line": 1, "quote": "Bolts overtightened past 1.2 Nm pull the brass insert (jacking) and crack.", "finding": "ok md"},
                {"file": "safety.py", "start_line": 1, "end_line": 1, "quote": "{.step, .stp, .stl, .3mf, .iges, .igs, .fcstd}", "finding": "ok py"},
                {"file": "safety.py", "start_line": 1, "end_line": 1, "quote": "{.step, .stp}", "finding": "too short <16c"},
                {"file": "guide.md", "start_line": 1, "end_line": 1, "quote": "Bolts overtightened past 9.9 Nm pull the brass insert (jacking)", "finding": "wrong number"},
            ]
            res = verify_grounded_items(items, source_paths=[root / "guide.md", root / "safety.py"], repo_root=root)
            self.assertEqual(res["verified_count"], 2)
            self.assertEqual(res["flagged_count"], 2)
            self.assertEqual(res["items"][0]["verify_note"], "EXACT_INNER_QUOTES_NORMALIZED")
            self.assertEqual(res["items"][1]["verify_note"], "EXACT_INNER_QUOTES_NORMALIZED")
            self.assertFalse(res["items"][2]["verified"])
            self.assertFalse(res["items"][3]["verified"])


if __name__ == "__main__":
    unittest.main()
