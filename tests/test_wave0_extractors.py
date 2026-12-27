"""Wave 0 `0-GPU` deterministic extractor tests (AST outline/extract, Markdown tables/BOM, JSON/TOML/INI, markers, sieve, slice)."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from apprentice import extractors
from apprentice.extractors import (
    build_code_outline,
    extract_from_file,
    scan_markers,
    sieve_log_text,
    slice_files,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestWave0Extractors(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.repo = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_outline_r25_p12_no_tail_truncation_slice_and_query(self) -> None:
        # 1) Real apprentice/core.py outline MUST expose ALL public entrypoints (solves Sprint 1 R25/P12)
        ol_core = build_code_outline(REPO_ROOT / "apprentice" / "core.py", repo_root=REPO_ROOT)
        joined = "\n".join(ol_core["items"])
        for sym in ("clear_read_cache", "run_read", "run_draft", "run_review", "run_runtime"):
            self.assertIn(sym, joined, f"Missing public symbol {sym} in core.py outline")

        # 2) Synthetic 100+ symbol file: private helpers must NOT evict tail public functions!
        big_py = self.repo / "many_syms.py"
        lines = [f"CONST_{i} = {i}" for i in range(45)]
        lines += [f"def _private_alpha_{i}(v):\n    return v + {i}" for i in range(45)]
        lines += ["def public_tail_alpha(x: int) -> int:\n    return x * 2", "def public_tail_omega(y: str) -> str:\n    return y.strip()"]
        big_py.write_text("\n".join(lines) + "\n", encoding="utf-8")

        ol_full = build_code_outline(big_py, repo_root=self.repo)
        txt_full = "\n".join(ol_full["items"])
        self.assertIn("def public_tail_alpha", txt_full)
        self.assertIn("def public_tail_omega", txt_full)

        # 3) #L slice applied BEFORE capping isolates tail cleanly
        total_lines = len(big_py.read_text(encoding="utf-8").splitlines())
        ol_sl = build_code_outline(big_py, repo_root=self.repo, line_slice=(total_lines - 3, total_lines))
        self.assertEqual(len(ol_sl["items"]), 2)
        self.assertTrue(any("public_tail_omega" in it for it in ol_sl["items"]))

        # 4) Query filtering ignores target filename, matches tail symbol, AND reports unambiguous public/private totals!
        ol_q = build_code_outline(big_py, repo_root=self.repo, query="Find public_tail_alpha and public_tail_omega in many_syms.py")
        self.assertEqual(len(ol_q["items"]), 2)
        self.assertIn("2/2 public symbols matched", ol_q["summary"])
        self.assertIn("2 public", ol_q["summary"])

        # 5) Public-overview query ("public ... including X") keeps ALL 5/5 public functions without leaking private substrings!
        ol_pub = build_code_outline(
            REPO_ROOT / "apprentice" / "core.py", repo_root=REPO_ROOT,
            query="public functions and line numbers including run_read, run_review, run_draft, run_runtime",
        )
        pub_joined = "\n".join(ol_pub["items"])
        for sym in ("clear_read_cache", "run_read", "run_draft", "run_review", "run_runtime"):
            self.assertIn(f"def {sym}(", pub_joined)
        self.assertNotIn("_run_read_tasks_fanout", pub_joined)
        self.assertIn("5/5 public symbols matched", ol_pub["summary"])

    def test_python_ast_extract_symbols_methods_constants_and_callsites(self) -> None:
        mod = self.repo / "engine.py"
        mod.write_text(
            "CPU_FLOOR = 4096\n"
            "GPU_FLOOR = 10240\n\n"
            "class Router:\n"
            "    def route(self, size: int) -> str:\n"
            "        if size >= GPU_FLOOR:\n"
            "            return self._dispatch(size)\n"
            "        return 'native'\n\n"
            "    def _dispatch(self, n: int) -> str:\n"
            "        return helper_call(n)\n\n"
            "def helper_call(val: int) -> str:\n"
            "    return f'ok:{val}'\n\n"
            "def caller_entry() -> str:\n"
            "    return helper_call(CPU_FLOOR)\n",
            encoding="utf-8",
        )
        # Exact constant + class method lookup
        r_const = extract_from_file(mod, repo_root=self.repo, task="What are CPU_FLOOR and Router.route?")
        self.assertTrue(any("CPU_FLOOR = 4096" in b["text"] for b in r_const["blocks"]))
        self.assertTrue(any("def route(self, size: int)" in b["text"] for b in r_const["blocks"]))

        # Call-site lookup for helper_call (hyphenated 'call-sites' must NOT emit bogus literal_hits!)
        r_calls = extract_from_file(mod, repo_root=self.repo, task="Find all callers and call-sites of helper_call")
        call_joined = "\n".join(r_calls["items"])
        self.assertIn("Router._dispatch", call_joined)
        self.assertIn("caller_entry", call_joined)
        self.assertIn("L11:", call_joined)
        self.assertIn("L17:", call_joined)
        self.assertNotIn("literal_hits", [b["kind"] for b in r_calls["blocks"]])

        # Mixed symbol + literal lookup returns BOTH AST symbol and unmatched string literal lines
        mix = self.repo / "seal_tool.py"
        mix.write_text("SEAL_PATH = 'kernel_seal.json'\ndef verify_seal():\n    return True\n# run ssh-keygen -Y verify\n", encoding="utf-8")
        r_mix = extract_from_file(mix, repo_root=self.repo, task="Extract kernel_seal.json, verify_seal, and ssh-keygen")
        mix_txt = "\n".join(b["text"] for b in r_mix["blocks"])
        self.assertIn("def verify_seal", mix_txt)
        self.assertIn("kernel_seal.json", mix_txt)
        self.assertIn("ssh-keygen", mix_txt)

    def test_markdown_table_bom_compact_alnum_and_github_alerts(self) -> None:
        bom = self.repo / "BOM.md"
        bom.write_text(
            "# Bill of Materials\n\n"
            "> [!CAUTION]\n"
            "> NEVER print structural parts in PLA or PETG. Use ABS, ASA, or PC.\n\n"
            "## Fasteners\n\n"
            "| Part | Spec | Qty | Notes |\n"
            "| :--- | :--- | :---: | :--- |\n"
            "| Heat-Set Insert | M3x5x4mm | 14 | Brass |\n"
            "| Long Screw | M3 x 65mm SHCS | 2 | Toolhead clamp |\n"
            "| Short Screw | M3 x 8mm SHCS | 8 | Cover plate |\n"
            "| Sealing Ring | 9x2 mm O-ring | 2 | Manifold + Nozzle |\n"
            "| Fitting | PC4-M10 | 1 | Bowden coupler |\n",
            encoding="utf-8",
        )
        # Compact-alnum query ("M3x65mm", "M3x8mm") matches spaced table cells ("M3 x 65mm", "M3 x 8mm") verbatim!
        res = extract_from_file(bom, repo_root=self.repo, task="Report specs for M3x65mm SHCS, M3x8mm SHCS, 9x2 O-rings, PC4-M10, and forbidden materials")
        joined_blocks = "\n".join(b["text"] for b in res["blocks"])
        for expected in ("M3 x 65mm SHCS", "M3 x 8mm SHCS", "9x2 mm O-ring", "PC4-M10", "PLA or PETG"):
            self.assertIn(expected, joined_blocks, f"Missing verbatim row/alert for {expected}")

        # 2-char alphanumeric spec 'M3' with >=5 occurrences must NEVER be dropped as prose stopword!
        bom_many_m3 = self.repo / "BOM_M3.md"
        bom_many_m3.write_text(
            "# BOM\n\n| Item | Qty | Description |\n| :--- | :---: | :--- |\n"
            "| M3 Heat Set Inserts | 4 | M3x5x4mm brass |\n"
            "| M3 x 65mm SHCS | 2 | Tie-bolts |\n"
            "| M3 x 8mm SHCS | 8 | Cover screws |\n"
            "| M3 x 20mm BHCS | 2 | Strain relief |\n"
            "| M3 x 24mm BHCS | 2 | Baffle |\n"
            "| M3 Grub Screws | 2 | M3x4mm set screws |\n"
            "| O-Ring 9x2 | 2 | Seals air path |\n",
            encoding="utf-8",
        )
        r_m3 = extract_from_file(bom_many_m3, repo_root=self.repo, task="list all M3 fasteners, heat-set inserts, and O-rings with their quantities")
        m3_txt = "\n".join(b["text"] for b in r_m3["blocks"])
        for exp in ("M3x5x4mm", "65mm", "8mm", "20mm", "24mm", "Grub", "9x2"):
            self.assertIn(exp, m3_txt, f"2-char alnum M3 dropped row containing {exp}")
        self.assertEqual(res["provenance"], "disk_verbatim")

        # Multi-topic 4-part Markdown query preserves 1-hit rare identifier lines (P05 PreToolUse/:1234 + blocked/Blocks stem)
        doc_mt = self.repo / "guide.md"
        doc_mt.write_text(
            "# Guide\n\n"
            "## Models\nMid-Deep hosts: Neon, Carbon, Opus.\n\n"
            "## Floors\nSplit floors: 4096 bytes CPU vs 10240 bytes GPU.\n\n"
            "## Firewalls\n"
            "- Loopback-Only Endpoints: 127.0.0.1 and localhost.\n"
            "- Unconditional PreToolUse HTTP Guard: Blocks raw curl calls to :1234, :11434, or :8080.\n\n"
            "## Status\nBenchmarks tracked as [TBD: bench_receipts].\n",
            encoding="utf-8",
        )
        r_mt = extract_from_file(doc_mt, repo_root=self.repo, task="Extract Mid-Deep model list, split byte floors, loopback ports blocked by PreToolUse, and open TBD benchmark")
        mt_txt = "\n".join(b["text"] for b in r_mt["blocks"])
        for tok in ("Neon", "4096", "10240", ":1234", "bench_receipts"):
            self.assertIn(tok, mt_txt, f"Multi-topic IDF extractor dropped rare term {tok}")

    def test_json_toml_ini_extract_and_deterministic_markers(self) -> None:
        cfg_j = self.repo / "plugin.json"
        cfg_j.write_text(json.dumps({"name": "apprentice", "version": "5.0.0", "limits": {"max_params": 26, "agents_bytes": 800}}, indent=2) + "\n", encoding="utf-8")
        r_j = extract_from_file(cfg_j, repo_root=self.repo, task="Check max_params and version")
        self.assertTrue(any("limits.max_params" in it and "26" in it for it in r_j["items"]))
        self.assertTrue(any("version" in it and "5.0.0" in it for it in r_j["items"]))

        cfg_ini = self.repo / "printer.cfg"
        cfg_ini.write_text(
            "[extruder]\nstep_pin: PB3\ndir_pin: PB4\nrotation_distance: 22.678\n\n"
            "[heater_bed]\nheater_pin: PA1\nmax_temp: 120\n",
            encoding="utf-8",
        )
        ol_ini = build_code_outline(cfg_ini, repo_root=self.repo)
        self.assertTrue(any("[extruder]" in it for it in ol_ini["items"]))
        r_ini = extract_from_file(cfg_ini, repo_root=self.repo, task="Find rotation_distance and max_temp")
        joined_ini = "\n".join(r_ini["items"])
        self.assertIn("extruder.rotation_distance: 22.678", joined_ini)
        self.assertIn("heater_bed.max_temp: 120", joined_ini)

        # Deterministic [TBD] / [CONFLICT] / TODO / FIXME marker scan
        doc = self.repo / "spec.md"
        doc.write_text(
            "# Spec\nLine 2 ok\nTorque: [TBD: confirm_torque_nm]\n"
            "Note: [CONFLICT: 5mm vs 10mm]\n# TODO: add pressure test\n# FIXME: tighten clamp\n",
            encoding="utf-8",
        )
        m_all = scan_markers([(doc, None)], repo_root=self.repo, task="Find all TBD CONFLICT TODO FIXME markers")
        self.assertEqual(len(m_all), 4)
        self.assertTrue(any("spec.md#L3:" in m and "confirm_torque_nm" in m for m in m_all))
        m_tbd_only = scan_markers([(doc, None)], repo_root=self.repo, task="Extract open TBD markers")
        self.assertEqual(len(m_tbd_only), 1)
        self.assertIn("confirm_torque_nm", m_tbd_only[0])

    def test_slice_passthrough_multirange_cap_and_secret_redaction(self) -> None:
        # < 4 KB unsliced pass-through
        small = self.repo / "tiny.txt"
        fake_tok = "sk-proj-" + "A" * 28
        small.write_text(f"alpha\nbeta\nKEY={fake_tok}\ndelta\n", encoding="utf-8")
        sl_small = slice_files([(small, None)], repo_root=self.repo)
        self.assertEqual(sl_small["coverage"], "complete")
        self.assertTrue(sl_small["slices"][0]["passthrough"])
        self.assertIn("[REDACTED:SECRET]", sl_small["slices"][0]["text"])
        self.assertNotIn(fake_tok, sl_small["slices"][0]["text"])

        # Multi-range explicit #L slicing on > 4 KB file
        big = self.repo / "large.py"
        big.write_text("\n".join(f"LINE_{i:04d} = {i}  # padding 1234567890" for i in range(1, 301)) + "\n", encoding="utf-8")
        sl_multi = slice_files([(big, (10, 12)), (big, (250, 252))], repo_root=self.repo)
        self.assertEqual(sl_multi["coverage"], "complete")
        self.assertEqual(len(sl_multi["slices"]), 2)
        self.assertIn("10: LINE_0010", sl_multi["slices"][0]["text"])
        self.assertIn("252: LINE_0252", sl_multi["slices"][1]["text"])

        # Unsliced > 4 KB caps cleanly with coverage='partial'
        sl_cap = slice_files([(big, None)], repo_root=self.repo)
        self.assertEqual(sl_cap["coverage"], "partial")
        self.assertEqual(sl_cap["slices"][0]["end_line"], 120)

        # MAX_FILE_READ_BYTES guard
        old_cap = extractors.MAX_FILE_READ_BYTES
        extractors.MAX_FILE_READ_BYTES = 128
        try:
            with self.assertRaises(ValueError) as cm:
                extract_from_file(big, repo_root=self.repo, task="LINE_0010")
            self.assertIn("FILE_TOO_LARGE", str(cm.exception))
        finally:
            extractors.MAX_FILE_READ_BYTES = old_cap

    def test_sieve_log_query_boost_and_dedup(self) -> None:
        log = self.repo / "ci.log"
        log.write_text(
            "test_passing_case ... ok\n" * 60
            + "2026-11-23T01:01:00Z ERROR PermissionError: readonly cache\n"
            + "  File 'core.py', line 42, in run_runtime\n"
            + "Ran 61 tests in 1.234s\n"
            + "2026-11-23T01:02:00Z INFO target_token_xyz completed\n",
            encoding="utf-8",
        )
        # Generic query word ("test") MUST NOT starve real errors or 'Ran 61 tests' summary!
        sv = sieve_log_text(log, repo_root=self.repo, query="Triage test target_token_xyz failures")
        joined = "\n".join(sv["items"])
        self.assertIn("PermissionError", joined)
        self.assertIn("Ran 61 tests", joined)
        self.assertIn("target_token_xyz", joined)
        self.assertIn("[x60]", joined)

    def test_extract_python_fair_share_waterfill_and_exact_first_sub_filter(self) -> None:
        py = self.repo / "fair_mod.py"
        long_body = "\n".join(f"    v_{i} = x + {i}" for i in range(1, 82))
        short_body = "\n".join(f"    s_{i} = y + {i}" for i in range(1, 14))
        six_fns = "\n\n".join(
            f"def sym_{k}(val):\n" + "\n".join(f"    r_{j} = val + {j}  # filler line padding {k}" for j in range(1, 36)) + "\n    return val"
            for k in range(1, 7)
        )
        py.write_text(
            f"def long_worker(x):\n{long_body}\n    return v_81\n\n"
            f"def long_worker_helper(x):\n    return x * 999\n\n"
            f"def short_guard(y):\n{short_body}\n    return s_13\n\n"
            f"def prefilter_helper(z):\n    return z + 7\n\n"
            f"{six_fns}\n",
            encoding="utf-8",
        )
        # 1) 83L + 15L pair completes cleanly without 45L truncation AND skips substring noise for exact-matched term!
        r1 = extract_from_file(py, repo_root=self.repo, task="long_worker short_guard")
        self.assertEqual(r1["coverage"], "complete")
        names1 = [b["name"] for b in r1["blocks"]]
        self.assertEqual(names1, ["long_worker", "short_guard"])
        self.assertIn("return v_81", r1["blocks"][0]["text"])
        self.assertNotIn("long_worker_helper", names1)

        # 2) Unmatched partial stem still falls back to substring matching alongside exact matches
        r2 = extract_from_file(py, repo_root=self.repo, task="short_guard prefilter")
        self.assertEqual([b["name"] for b in r2["blocks"]], ["short_guard", "prefilter_helper"])

        # 3) 6 long siblings share max_chars fairly without starving later symbols
        r3 = extract_from_file(py, repo_root=self.repo, task="sym_1 sym_2 sym_3 sym_4 sym_5 sym_6")
        self.assertEqual([b["name"] for b in r3["blocks"]], [f"sym_{k}" for k in range(1, 7)])
        self.assertEqual(r3["coverage"], "partial")

    def test_slice_files_honest_raw_bytes_and_zero_phantom_savings(self) -> None:
        from apprentice.core import run_read

        big = self.repo / "huge_module.py"
        lines = [f"ITEM_{i:04d} = {i}  # payload padding 0123456789abcdef0123456789" for i in range(1, 501)]
        big.write_text("\n".join(lines) + "\n", encoding="utf-8")
        full_size = big.stat().st_size
        self.assertGreater(full_size, 25_000)

        # Explicit #L10-L109 (100 lines) MUST report requested-range bytes, NOT full_size, and 0 phantom saved tokens
        sl = slice_files([(big, (10, 109))], repo_root=self.repo, max_total_chars=16_000)
        expected_range_b = sum(len(lines[i - 1].encode("utf-8")) + 1 for i in range(10, 110))
        self.assertEqual(sl["raw_bytes"], expected_range_b)
        self.assertLess(sl["raw_bytes"], full_size // 3)

        rd = run_read(mode="slice", files=["huge_module.py#L10-L109"], repo=str(self.repo))
        self.assertEqual(rd["status"], "ok")
        self.assertLessEqual(rd["metrics"]["net_tokens_saved"], 0)

        # Unsliced read still reports full st_size
        sl_unsliced = slice_files([(big, None)], repo_root=self.repo)
        self.assertEqual(sl_unsliced["raw_bytes"], full_size)


if __name__ == "__main__":
    unittest.main()
