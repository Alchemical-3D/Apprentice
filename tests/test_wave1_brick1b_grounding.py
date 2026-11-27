"""Unit & adversarial tests for Wave 1 Brick 1B: span merger, proportional verbatim hunks, task-term recall & wire guard."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from apprentice.grounding import (
    audit_task_term_recall,
    build_verbatim_hunks,
    merge_verified_spans,
    parse_structured_response,
    verify_grounded_items,
)
from apprentice.mcp_stdio import _slim_wire_dict


class TestWave1Brick1BGrounding(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_merge_verified_spans_overlap_adjacent_and_label_dedup(self) -> None:
        items = [
            {"file": "a.py", "start_line": 20, "end_line": 22, "quote": "q3", "finding": "Far cluster", "verified": True},
            {"file": "a.py", "start_line": 10, "end_line": 12, "quote": "q2", "finding": "secret rule", "verified": True},
            {"file": "a.py", "start_line": 5, "end_line": 7, "quote": "q1", "finding": "Secret Rule", "verified": True},
            {"file": "a.py", "start_line": 13, "end_line": 14, "quote": "q4", "finding": "Second label", "verified": True},
            {"file": "a.py", "start_line": 6, "end_line": 9, "quote": "bad", "finding": "Unverified ignored", "verified": False},
            {"file": "b.py", "start_line": 2, "end_line": 3, "quote": "qb", "finding": "Other file", "verified": True},
        ]
        # Gap between L7 and L10 is 2 lines (L8, L9) <= 4 -> merges into L5-L14; L14->L20 has 5 lines (L15..L19) > 4 -> separate
        merged = merge_verified_spans(items, max_gap=4)
        self.assertEqual(len(merged), 3)
        self.assertEqual((merged[0]["file"], merged[0]["start_line"], merged[0]["end_line"]), ("a.py", 5, 14))
        self.assertEqual(merged[0]["labels"], ["Secret Rule", "Second label"])
        self.assertEqual(len(merged[0]["source_items"]), 3)
        self.assertEqual((merged[1]["file"], merged[1]["start_line"], merged[1]["end_line"]), ("a.py", 20, 22))
        self.assertEqual((merged[2]["file"], merged[2]["start_line"], merged[2]["end_line"]), ("b.py", 2, 3))

        # With max_gap=0, only touching/overlapping spans merge (L5-7 separate from L10-12, L10-12 merges with L13-14)
        tight = merge_verified_spans(items, max_gap=0)
        self.assertEqual([(m["file"], m["start_line"], m["end_line"]) for m in tight], [
            ("a.py", 5, 7), ("a.py", 10, 14), ("a.py", 20, 22), ("b.py", 2, 3),
        ])

    def test_proportional_budget_trim_and_overflow_preserves_verified_quotes(self) -> None:
        lines = [f"ITEM_{i:03d} = 'payload_value_{i:03d}_" + ("x" * 60) + "'" for i in range(1, 260)]
        fp = self.root / "big.py"
        fp.write_text("\n".join(lines) + "\n", encoding="utf-8")
        raw_b = fp.stat().st_size

        raw_items = [
            {"file": "big.py", "start_line": 1, "end_line": 12, "quote": lines[0], "finding": "First block"},
            {"file": "big.py", "start_line": 50, "end_line": 68, "quote": lines[49], "finding": "Second block (will trim)"},
            {"file": "big.py", "start_line": 150, "end_line": 160, "quote": lines[149], "finding": "Third block (will overflow)"},
        ]
        ver = verify_grounded_items(raw_items, source_paths=[fp], repo_root=self.root)
        self.assertEqual(ver["verified_count"], 3)

        hunks = build_verbatim_hunks(
            ver, source_paths=[fp], repo_root=self.root, raw_source_bytes=raw_b,
            min_budget=1500, max_budget=1800,
        )
        self.assertEqual(hunks["provenance"], "disk_verbatim")
        self.assertEqual(hunks["budget_bytes"], 1800)
        self.assertEqual(hunks["coverage"], "partial")
        self.assertIn("budget_trimmed", hunks["partial_reasons"])
        self.assertIn("budget_overflow", hunks["partial_reasons"])
        self.assertEqual(len(hunks["blocks"]), 2)
        self.assertFalse(hunks["blocks"][0]["truncated"])
        self.assertTrue(hunks["blocks"][1]["truncated"])
        self.assertIn("mode='slice' files=['big.py#L", hunks["blocks"][1]["text"])
        self.assertEqual(len(hunks["items"]), 1)
        self.assertTrue(hunks["items"][0]["verified"])
        self.assertEqual(hunks["items"][0]["start_line"], 150)
        self.assertIn("ITEM_150", hunks["items"][0]["quote"])

    def test_round_robin_multi_file_fairness_and_top_to_bottom_sort(self) -> None:
        lines_a = [f"A_{i:03d} = '" + ("a" * 55) + "'" for i in range(1, 120)]
        lines_b = [f"B_{i:03d} = '" + ("b" * 55) + "'" for i in range(1, 120)]
        fa, fb = self.root / "alpha.py", self.root / "beta.py"
        fa.write_text("\n".join(lines_a) + "\n", encoding="utf-8")
        fb.write_text("\n".join(lines_b) + "\n", encoding="utf-8")

        raw_items = [
            {"file": "alpha.py", "start_line": 1, "end_line": 12, "quote": lines_a[0], "finding": "Alpha 1"},
            {"file": "alpha.py", "start_line": 40, "end_line": 52, "quote": lines_a[39], "finding": "Alpha 2"},
            {"file": "alpha.py", "start_line": 80, "end_line": 92, "quote": lines_a[79], "finding": "Alpha 3"},
            {"file": "beta.py", "start_line": 1, "end_line": 12, "quote": lines_b[0], "finding": "Beta 1"},
        ]
        ver = verify_grounded_items(raw_items, source_paths=[fa, fb], repo_root=self.root)
        hunks = build_verbatim_hunks(
            ver, source_paths=[fa, fb], repo_root=self.root,
            raw_source_bytes=fa.stat().st_size + fb.stat().st_size,
            min_budget=1500, max_budget=1800,
        )
        files_in_blocks = [b["file"] for b in hunks["blocks"]]
        self.assertIn("alpha.py", files_in_blocks)
        self.assertIn("beta.py", files_in_blocks)
        self.assertEqual(hunks["coverage"], "partial")

    def test_fail_closed_coverage_matrix_and_covered_vs_uncovered_flagged(self) -> None:
        lines = [f"VAL_{i:02d} = {i}" for i in range(1, 40)]
        fp = self.root / "mod.py"
        fp.write_text("\n".join(lines) + "\n", encoding="utf-8")

        ver_empty = verify_grounded_items([], source_paths=[fp], repo_root=self.root)
        res_empty = build_verbatim_hunks(
            ver_empty, source_paths=[fp], repo_root=self.root,
            task="Find Klipper PID constants pid_kp and pid_ki in mod.py",
        )
        self.assertEqual(res_empty["coverage"], "complete")
        self.assertEqual(res_empty["partial_reasons"], [])
        self.assertEqual(res_empty["missed_task_terms"], [])

        ver_cov_flag = verify_grounded_items([
            {"file": "mod.py", "start_line": 5, "end_line": 10, "quote": "VAL_05 = 5", "finding": "Good"},
            {"file": "mod.py", "start_line": 7, "end_line": 7, "quote": "WRONG_QUOTE_TEXT", "finding": "Bad dup"},
        ], source_paths=[fp], repo_root=self.root)
        self.assertEqual(ver_cov_flag["flagged_count"], 1)
        res_cov_flag = build_verbatim_hunks(ver_cov_flag, source_paths=[fp], repo_root=self.root)
        self.assertEqual(res_cov_flag["uncovered_flagged_count"], 0)
        self.assertEqual(res_cov_flag["coverage"], "complete")

        ver_uncov_flag = verify_grounded_items([
            {"file": "mod.py", "start_line": 5, "end_line": 7, "quote": "VAL_05 = 5", "finding": "Good"},
            {"file": "mod.py", "start_line": 25, "end_line": 26, "quote": "HALLUCINATED_LINE", "finding": "Outside"},
        ], source_paths=[fp], repo_root=self.root)
        res_uncov = build_verbatim_hunks(ver_uncov_flag, source_paths=[fp], repo_root=self.root)
        self.assertEqual(res_uncov["uncovered_flagged_count"], 1)
        self.assertEqual(res_uncov["coverage"], "partial")
        self.assertIn("uncovered_flagged_items", res_uncov["partial_reasons"])

        res_fail = build_verbatim_hunks(
            ver_empty, source_paths=[fp], repo_root=self.root,
            chunks_failed=1, chunks_skipped=2, all_parsed_json=False,
        )
        self.assertEqual(res_fail["coverage"], "partial")
        self.assertEqual(set(res_fail["partial_reasons"]), {"chunks_failed", "chunks_skipped", "unparsed_model_output"})

    def test_audit_task_term_recall_catches_dotenv_skips_docstrings_and_respects_ranges(self) -> None:
        src_lines = [
            '"""Module guarding .env files and secrets."""',
            "SECRET_FILES = {'.netrc', '.npmrc', 'id_rsa'}",
            "FORBIDDEN = {'.git', '.ssh'}",
            *[f"def helper_{i}(): return {i}" for i in range(1, 25)],
            "def check_env(name: str) -> bool:",
            "    return name == '.env' or name.startswith('.env.')",
            "def compute_cap(x: int) -> int:",
            "    return x * 2",
            "def caller_one(): return compute_cap(4)",
        ]
        fp = self.root / "safety.py"
        fp.write_text("\n".join(src_lines) + "\n", encoding="utf-8")

        # 1) Model returns L2-L3 covering SECRET_FILES, but completely misses '.env' code at L29!
        ver = verify_grounded_items([
            {"file": "safety.py", "start_line": 2, "end_line": 3, "quote": "SECRET_FILES = {'.netrc'", "finding": "Secret constants"},
        ], source_paths=[fp], repo_root=self.root)
        hunks = build_verbatim_hunks(
            ver, source_paths=[fp], repo_root=self.root,
            task="List every blocked secret pattern enforced by safety.py, including exact constants and .env handling.",
        )
        self.assertEqual(hunks["coverage"], "partial")
        self.assertIn("missed_task_terms", hunks["partial_reasons"])
        self.assertEqual(hunks["missed_task_terms"], [{"file": "safety.py", "term": ".env", "lines": ["L29"]}])

        # 2) Once L29 IS covered, module docstring L1 mentioning '.env' does NOT cause false partial!
        ver_full = verify_grounded_items([
            {"file": "safety.py", "start_line": 2, "end_line": 3, "quote": "SECRET_FILES = {'.netrc'", "finding": "Secret constants"},
            {"file": "safety.py", "start_line": 28, "end_line": 29, "quote": "return name == '.env'", "finding": "Dotenv guard"},
        ], source_paths=[fp], repo_root=self.root)
        hunks_full = build_verbatim_hunks(
            ver_full, source_paths=[fp], repo_root=self.root,
            task="List every blocked secret pattern enforced by safety.py, including exact constants and .env handling.",
        )
        self.assertEqual(hunks_full["missed_task_terms"], [])
        self.assertEqual(hunks_full["coverage"], "complete")

        # 3) Covering def compute_cap (L30-31) does NOT noise-flag caller_one (L32), unless task asks for callers!
        ver_def = verify_grounded_items([
            {"file": "safety.py", "start_line": 30, "end_line": 31, "quote": "def compute_cap(x: int) -> int:", "finding": "Cap def"},
        ], source_paths=[fp], repo_root=self.root)
        h_explain = build_verbatim_hunks(ver_def, source_paths=[fp], repo_root=self.root, task="Explain how compute_cap works.")
        self.assertEqual(h_explain["missed_task_terms"], [])
        self.assertEqual(h_explain["coverage"], "complete")
        h_callers = build_verbatim_hunks(ver_def, source_paths=[fp], repo_root=self.root, task="Find all callers of compute_cap.")
        self.assertEqual(h_callers["missed_task_terms"], [{"file": "safety.py", "term": "compute_cap", "lines": ["L32"]}])
        self.assertEqual(h_callers["coverage"], "partial")

        # 4) Covering ONLY the caller (L32) still catches uncovered definition L30!
        ver_call_only = verify_grounded_items([
            {"file": "safety.py", "start_line": 32, "end_line": 32, "quote": "def caller_one(): return compute_cap(4)", "finding": "Caller"},
        ], source_paths=[fp], repo_root=self.root)
        h_def_miss = build_verbatim_hunks(ver_call_only, source_paths=[fp], repo_root=self.root, task="Explain compute_cap.")
        self.assertEqual(h_def_miss["missed_task_terms"], [{"file": "safety.py", "term": "compute_cap", "lines": ["L30"]}])

        # 5) When restricted via allowed_ranges to L2-L10, L29 MUST NOT be flagged!
        hunks_sliced = build_verbatim_hunks(
            ver, source_paths=[fp], repo_root=self.root,
            task="List every blocked secret pattern enforced by safety.py, including exact constants and .env handling.",
            allowed_ranges={"safety.py": [(2, 10)]},
        )
        self.assertEqual(hunks_sliced["missed_task_terms"], [])
        self.assertEqual(hunks_sliced["coverage"], "complete")

        # 6) Common prose hyphenated phrases ('multi-file', 'fail-closed', 'CPU-offloaded') never false-alarm
        indexed = {"safety.py": ["multi-file fail-closed CPU-offloaded check", "return True"]}
        self.assertEqual(
            audit_task_term_recall("Run multi-file fail-closed CPU-offloaded audit on 8K context in v5", [], indexed_files=indexed),
            [],
        )

        # 7) Self-healing auto_splice_missed=True splices verbatim missed anchors (with parent def/table header!) -> coverage=complete
        h_spliced = build_verbatim_hunks(
            ver, source_paths=[fp], repo_root=self.root,
            task="List every blocked secret pattern enforced by safety.py, including exact constants and .env handling.",
            auto_splice_missed=True,
        )
        self.assertEqual(h_spliced["missed_task_terms"], [])
        self.assertEqual(h_spliced["coverage"], "complete")
        self.assertTrue(any("return name == '.env'" in b["text"] and "def check_env" in b["text"] for b in h_spliced["blocks"]))

        # 7) RC-1A: Sentence-start Title-Case English hyphens never false-alarm while technical hyphens survive
        from apprentice.grounding import _extract_recall_terms
        eng_terms = _extract_recall_terms(
            "Cross-check Multi-file End-to-end Step-by-step Re-run Non-code Read-only Trade-off",
            exclude_files=set(),
        )
        self.assertEqual(eng_terms, [])
        tech_terms = _extract_recall_terms(
            "Verify PC4-M10, O-rings, O-Ring, Arch-C, Wave-3B, X-axis, 0-GPU, and --staged",
            exclude_files=set(),
        )
        for expected in ("PC4-M10", "O-rings", "O-Ring", "Arch-C", "Wave-3B", "X-axis", "0-GPU", "--staged"):
            self.assertIn(expected, tech_terms)

        # 8) RC-1B: Markdown prose 'references' does not trigger exhaustive code call-site recall; Python code & 'every occurrence' still do
        md_idx = {
            "BOM.md": [
                "| Item | Qty |",
                "| M3 Heat Set Inserts | 4 |",
                "Note: cross-check all M3 bolts in assembly.",
                "Also verify M3 SHCS length.",
            ],
        }
        md_blk = [{"file": "BOM.md", "start_line": 2, "end_line": 2, "text": "2: | M3 Heat Set Inserts | 4 |"}]
        self.assertEqual(
            audit_task_term_recall("Cross-check M3 specs and note any cross-file references", md_blk, indexed_files=md_idx),
            [],
        )
        md_every = audit_task_term_recall("Find every occurrence of M3 in BOM.md", md_blk, indexed_files=md_idx)
        self.assertEqual(len(md_every), 1)
        self.assertEqual(md_every[0]["lines"], ["L3", "L4"])

        py_idx = {
            "safety.py": [
                "def validate_loopback_url(url):",
                "    return url",
                "def caller_a(u):",
                "    return validate_loopback_url(u)",
            ],
        }
        py_blk = [{"file": "safety.py", "start_line": 1, "end_line": 2, "text": "1: def validate_loopback_url(url):\n2:     return url"}]
        py_refs = audit_task_term_recall("Find definition and references of validate_loopback_url", py_blk, indexed_files=py_idx)
        self.assertEqual(py_refs, [{"file": "safety.py", "term": "validate_loopback_url", "lines": ["L4"]}])

    def test_parse_structured_response_salvages_truncated_items_fail_closed(self) -> None:
        trunc = (
            '{"summary":"Found 3 rules","items":['
            '{"file":"a.py","start_line":10,"end_line":12,"quote":"def alpha():","finding":"Alpha"},'
            '{"file":"a.py","start_line":20,"end_line":22,"quote":"def beta():","finding":"Beta"},'
            '{"file":"a.py","start_line":30,"end_line":35,"quote":"def gamma_cut'
        )
        parsed = parse_structured_response(trunc)
        self.assertFalse(parsed["parsed_json"])
        self.assertTrue(parsed.get("truncated_recovered"))
        self.assertEqual(parsed["summary"], "Found 3 rules")
        self.assertEqual(len(parsed["items"]), 2)
        self.assertEqual([it["start_line"] for it in parsed["items"]], [10, 20])

    def test_secret_redaction_and_utf16_parity_in_verbatim_hunks(self) -> None:
        raw_secret = "ghp_" + ("9" * 40)
        text = f"# Header\nTOKEN = '{raw_secret}'\nMODE = 'strict'\n"
        fp = self.root / "utf16_cfg.py"
        fp.write_bytes(text.encode("utf-16"))

        ver = verify_grounded_items([
            {"file": "utf16_cfg.py", "start_line": 2, "end_line": 3, "quote": "TOKEN = '[REDACTED:SECRET]'", "finding": "Redacted token"},
        ], source_paths=[fp], repo_root=self.root)
        self.assertEqual(ver["verified_count"], 1)

        hunks = build_verbatim_hunks(ver, source_paths=[fp], repo_root=self.root)
        self.assertEqual(hunks["coverage"], "complete")
        self.assertEqual(len(hunks["blocks"]), 1)
        blk_txt = hunks["blocks"][0]["text"]
        self.assertNotIn(raw_secret, blk_txt)
        self.assertIn("[REDACTED:SECRET]", blk_txt)
        self.assertIn("3: MODE = 'strict'", blk_txt)

    def test_mcp_slim_wire_preserves_gpu_grounding_and_overflow_items(self) -> None:
        gpu_resp = {
            "status": "ok", "mode": "answer", "wave": "1", "tier": "M",
            "provenance": "disk_verbatim", "coverage": "partial",
            "file": "apprentice/safety.py",
            "blocks": [
                {"file": "apprentice/safety.py", "start_line": 1, "end_line": 5, "lines": "L1-L5", "truncated": False, "text": "1: x = 1"},
                {"file": "apprentice/safety.py", "start_line": 10, "end_line": 20, "lines": "L10-L20", "truncated": True, "text": "10: z = 2"},
            ],
            "items": [{"file": "apprentice/safety.py", "start_line": 90, "end_line": 92, "quote": "y = 2", "finding": "Overflow", "verified": True}],
            "grounding": {"verified_count": 2, "flagged_count": 0, "verified_pct": 100.0, "verify_ms": 0.4},
            "metrics": {"elapsed_s": 1.2, "gpu_elapsed_s": 0.9, "net_tokens_saved": 1200, "prompt_tokens": 500},
        }
        slim_gpu = _slim_wire_dict(gpu_resp)
        self.assertIn("grounding", slim_gpu)
        self.assertEqual(slim_gpu["grounding"]["verified_count"], 2)
        self.assertIn("items", slim_gpu)
        self.assertEqual(slim_gpu["items"][0]["quote"], "y = 2")
        self.assertNotIn("file", slim_gpu["blocks"][0])
        self.assertNotIn("start_line", slim_gpu["blocks"][0])
        self.assertNotIn("truncated", slim_gpu["blocks"][0])
        self.assertTrue(slim_gpu["blocks"][1]["truncated"])
        self.assertEqual(slim_gpu["metrics"], {"elapsed_s": 1.2, "gpu_elapsed_s": 0.9, "net_tokens_saved": 1200})

        w0_resp = {
            "status": "ok", "mode": "extract", "wave": "0", "tier": "0-GPU",
            "provenance": "disk_verbatim", "coverage": "complete",
            "file": "apprentice/safety.py",
            "blocks": [{"file": "apprentice/safety.py", "lines": "L1-L5", "text": "1: x = 1"}],
            "items": ["L1-5: [def] foo"],
            "grounding": {"verified_count": 1, "flagged_count": 0, "verified_pct": 100.0, "verify_ms": 0.2},
            "metrics": {"elapsed_s": 0.01, "gpu_elapsed_s": 0.0, "net_tokens_saved": 500},
        }
        slim_w0 = _slim_wire_dict(w0_resp)
        self.assertNotIn("grounding", slim_w0)
        self.assertNotIn("items", slim_w0)
        self.assertEqual(slim_w0["metrics"], {"elapsed_s": 0.01, "net_tokens_saved": 500})

    def test_trailing_comma_and_outer_quote_verbatim_grounding(self) -> None:
        fp = self.root / "opener_and_str.py"
        fp.write_text(
            "OPENER = build_opener(\n"
            "    ProxyHandler({}),\n"
            "    _NoRedirectHandler(),\n"
            ")\n"
            'DESC = (\n'
            '    "a"\n'
            '    if cond\n'
            '    else "\'\' (AST+secrets+diff), \'gpu\' (code diff critic; non-code auto-skips)."\n'
            ')\n',
            encoding="utf-8",
        )
        ver = verify_grounded_items([
            {"file": "opener_and_str.py", "start_line": 1, "end_line": 4, "quote": "_NoRedirectHandler(),", "finding": "trailing comma before )"},
            {"file": "opener_and_str.py", "start_line": 8, "end_line": 8, "quote": '"else "\'\' (AST+secrets+diff), \'gpu\' (code diff critic; non-code auto-skips)."', "finding": "outer-quote prefixed line"},
            {"file": "opener_and_str.py", "start_line": 1, "end_line": 4, "quote": "ProxyHandler(),", "finding": "hallucinated call must still fail"},
            {"file": "opener_and_str.py", "start_line": 8, "end_line": 8, "quote": '"fabricated nonexistent string literal"', "finding": "wrapped hallucination must still fail"},
        ], source_paths=[fp], repo_root=self.root)
        self.assertEqual(ver["verified_count"], 2)
        self.assertEqual(ver["flagged_count"], 2)
        self.assertTrue(ver["items"][0]["verified"])
        self.assertTrue(ver["items"][1]["verified"])
        self.assertFalse(ver["items"][2]["verified"])
        self.assertFalse(ver["items"][3]["verified"])

    def test_parent_header_preservation_markdown_tables_and_cfg_sections(self) -> None:
        md = self.root / "matrix.md"
        md.write_text(
            "# Matrix\n\n"
            "| Dimension | Tier M | degraded_offload |\n"
            "| :--- | :--- | :--- |\n"
            "| Row1 | alpha | beta |\n"
            "| Row2 | gamma | delta |\n"
            "| Row3 | tg_cut | tg < 25.0 tok/s |\n",
            encoding="utf-8",
        )
        ver_md = verify_grounded_items([
            {"file": "matrix.md", "start_line": 7, "end_line": 7, "quote": "tg < 25.0 tok/s", "finding": "offload cutoff"},
        ], source_paths=[md], repo_root=self.root)
        hunks_md = build_verbatim_hunks(
            ver_md, source_paths=[md], repo_root=self.root,
            task="What are the cutoffs for degraded_offload?",
        )
        self.assertEqual(hunks_md["coverage"], "complete")
        self.assertEqual(hunks_md["missed_task_terms"], [])
        blk_txt = hunks_md["blocks"][0]["text"]
        self.assertIn("3: | Dimension | Tier M | degraded_offload |", blk_txt)
        self.assertIn("7: | Row3 | tg_cut | tg < 25.0 tok/s |", blk_txt)
        # Intermediate unrelated rows (L5-L6) and separator (L4) must NOT bloat the block
        self.assertNotIn("5: | Row1", blk_txt)
        self.assertNotIn("4: | :---", blk_txt)

        # Already starting on header line -> zero duplicate header
        ver_hdr = verify_grounded_items([
            {"file": "matrix.md", "start_line": 3, "end_line": 5, "quote": "| Dimension | Tier M |", "finding": "header"},
        ], source_paths=[md], repo_root=self.root)
        hunks_hdr = build_verbatim_hunks(ver_hdr, source_paths=[md], repo_root=self.root, task="Check Dimension")
        self.assertEqual(hunks_hdr["blocks"][0]["text"].count("3: | Dimension"), 1)

        # INI/TOML/cfg section header preserved for mid-section config lines
        cfg = self.root / "printer.cfg"
        cfg.write_text(
            "[stepper_x]\n"
            "step_pin: PF13\n"
            "dir_pin: PF12\n"
            "rotation_distance: 40\n",
            encoding="utf-8",
        )
        ver_cfg = verify_grounded_items([
            {"file": "printer.cfg", "start_line": 4, "end_line": 4, "quote": "rotation_distance: 40", "finding": "x distance"},
        ], source_paths=[cfg], repo_root=self.root)
        hunks_cfg = build_verbatim_hunks(ver_cfg, source_paths=[cfg], repo_root=self.root, task="Check stepper_x rotation_distance")
        self.assertEqual(hunks_cfg["coverage"], "complete")
        self.assertEqual(hunks_cfg["missed_task_terms"], [])
        self.assertIn("1: [stepper_x]", hunks_cfg["blocks"][0]["text"])
        self.assertIn("4: rotation_distance: 40", hunks_cfg["blocks"][0]["text"])

        # Tight budget must NEVER drop all matched body lines just to emit a parent header
        hunks_tight = build_verbatim_hunks(
            ver_md, source_paths=[md], repo_root=self.root,
            task="offload", min_budget=60, max_budget=60, max_ratio=0.05,
        )
        self.assertIn("7: | Row3", hunks_tight["blocks"][0]["text"])


if __name__ == "__main__":
    unittest.main()
