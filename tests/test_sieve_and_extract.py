"""Outcome-invariant tests for log sieve, AST/diff extraction, and edit-safe passthrough."""

from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path

from apprentice.core.extract import collect_git_diff, extract_bundle, load_files
from apprentice.core.router import RuntimeState, decide_and_execute
from apprentice.core.sieve import sieve_text


class TestSieveAndExtract(unittest.TestCase):
    def test_sieve_compresses_noisy_logs_preserving_100pct_errors(self) -> None:
        lines = ["2026-12-28T10:00:00Z INFO build starting target=core"]
        for i in range(1, 251):
            lines.append(f"2026-12-28T10:00:{i % 60:02d}Z INFO worker={i} heartbeat ok latency={i * 0.1:.1f}ms")
        lines.append("Traceback (most recent call last):")
        lines.append('  File "src/engine.py", line 142, in compute_rate')
        lines.append("    raise ValueError('INVARIANT_BROKEN_CODE_991')")
        lines.append("ValueError: INVARIANT_BROKEN_CODE_991")
        for i in range(251, 451):
            lines.append(f"2026-12-28T10:01:{i % 60:02d}Z DEBUG cache probe slot={i} hit=true")
        lines.append("EXIT CODE 1: 1 failed, 450 passed")
        raw = "\n".join(lines)

        out, folded, stats = sieve_text(raw)
        self.assertTrue(folded)
        self.assertLess(len(out), len(raw) * 0.35)
        self.assertGreater(stats["folded_lines"], 350)
        for must_keep in ("INVARIANT_BROKEN_CODE_991", 'File "src/engine.py", line 142', "EXIT CODE 1", "#L"):
            self.assertIn(must_keep, out)

    def test_sieve_folds_identifier_numbers_and_full_disk_truncated_log(self) -> None:
        lines = ["2026-12-28T08:00:00Z [INFO] runner: starting job #9001"]
        for i in range(1, 501):
            lines.append(
                f"2026-12-28T08:00:{i % 60:02d}Z [INFO] unit: PASS tests/test_mod_{i % 5}.py::test_case_{i:04d} ms={i % 90}"
            )
        lines.append("2026-12-28T08:02:10Z [ERROR] FAIL tests/test_core.py::test_boundary")
        lines.append('2026-12-28T08:02:10Z [ERROR]   File "src/core.py", line 88, in decode')
        lines.append("2026-12-28T08:02:10Z [ERROR]   ValueError: ERR-7712 length mismatch")
        for i in range(501, 801):
            lines.append(
                f"2026-12-28T08:03:{i % 60:02d}Z [INFO] probe: worker_node_{i:03d} latency_p99_ms=12.4 status=OK"
            )
        lines.append("2026-12-28T08:04:00Z [ERROR] runner: exited with code 1")
        full_log = "\n".join(lines) + "\n"

        out, folded, stats = sieve_text(full_log)
        self.assertTrue(folded)
        self.assertLess(len(out), len(full_log) * 0.10)
        self.assertGreater(stats["folded_lines"], 750)
        self.assertIn("ERR-7712", out)
        self.assertIn("exited with code 1", out)

        with tempfile.TemporaryDirectory() as td:
            log_path = Path(td) / "build.log"
            log_path.write_text(full_log, encoding="utf-8")
            # Simulate Pi truncating the native `read` output to the first 30 KB (before the error!)
            preview = full_log[:30_000]
            self.assertNotIn("ERR-7712", preview)
            rt = RuntimeState(gpu_gate="off")
            res = decide_and_execute(
                {
                    "action": "filter_result",
                    "repo": td,
                    "tool_name": "read",
                    "path": "build.log",
                    "text": preview,
                },
                rt,
            )
            self.assertTrue(res["ok"])
            self.assertTrue(res["modified"])
            self.assertEqual(res["telemetry"]["mode"], "sieve")
            self.assertIn("read_full_log_sieve", res["telemetry"]["route_reason"])
            self.assertIn("ERR-7712", res["text"])
            self.assertIn("exited with code 1", res["text"])

            # Bounded read with small limit (<=120) MUST preserve slice verbatim without whole-file rewrite
            sliced = decide_and_execute(
                {
                    "action": "filter_result",
                    "repo": td,
                    "tool_name": "read",
                    "path": "build.log",
                    "offset": 1,
                    "limit": 50,
                    "text": preview,
                },
                rt,
            )
            self.assertFalse(sliced["modified"])
            self.assertEqual(sliced["text"], preview)

            # Large noisy log slice (>18 KB, limit > 120) sieves the returned slice without reading full disk
            big_slice = decide_and_execute(
                {
                    "action": "filter_result",
                    "repo": td,
                    "tool_name": "read",
                    "path": "build.log",
                    "offset": 1,
                    "limit": 400,
                    "text": preview,
                },
                rt,
            )
            self.assertTrue(big_slice["modified"])
            self.assertEqual(big_slice["telemetry"]["mode"], "sieve")
            self.assertIn("read_slice_log_sieve", big_slice["telemetry"]["route_reason"])
            self.assertNotIn("ERR-7712", big_slice["text"])

    def test_dense_exhaustive_prose_passes_verbatim(self) -> None:
        # 60 unique policy clauses with distinct numeric limits -> MUST preserve 100% verbatim
        clauses = [
            f"Clause {i:02d}: Subsystems operating in tier {i} shall enforce timeout={100 + i * 7}ms, "
            f"retry_cap={i % 5 + 1}, and audit_code=POL-{1000 + i} without exception across failover boundaries."
            for i in range(1, 61)
        ]
        prose = "# Strict Operational Specification\n\n" + "\n".join(clauses) + "\n"
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "SPEC_DENSE.md"
            p.write_text(prose, encoding="utf-8")
            rt = RuntimeState(gpu_gate="off")

            # Via native tool_result(read): exact raw verbatim, NO line-number mutation!
            r_native = decide_and_execute(
                {"action": "filter_result", "tool_name": "read", "path": "SPEC_DENSE.md", "text": prose},
                rt,
            )
            self.assertFalse(r_native["modified"])
            self.assertEqual(r_native["text"], prose)

            # Via explicit apprentice_read: lossless passthrough with 100% clauses & #L line numbers intact!
            r_tool = decide_and_execute(
                {"action": "read", "repo": td, "paths": ["SPEC_DENSE.md"], "question": "Check all clause limits"},
                rt,
            )
            self.assertTrue(r_tool["ok"])
            self.assertEqual(r_tool["telemetry"]["route"], "passthrough")
            self.assertIn("1: # Strict Operational Specification", r_tool["text"])
            for i in (1, 17, 35, 60):
                self.assertIn(f"POL-{1000 + i}", r_tool["text"])

            # Multi-file dense prose bundle (<= 26 KB) ALSO stays lossless passthrough (never sliced or sent to GPU)
            (Path(td) / "SUMMARY.md").write_text("# Summary\nAll clauses must match SPEC_DENSE.md.\n", encoding="utf-8")
            r_multi_prose = decide_and_execute(
                {
                    "action": "read",
                    "repo": td,
                    "paths": ["SUMMARY.md", "SPEC_DENSE.md"],
                    "question": "Compare every clause",
                },
                RuntimeState(gpu_gate="auto"),
            )
            self.assertTrue(r_multi_prose["ok"])
            self.assertEqual(r_multi_prose["telemetry"]["route"], "passthrough")
            self.assertEqual(r_multi_prose["telemetry"]["tier"], "0-GPU")
            self.assertIn("POL-1060", r_multi_prose["text"])

    def test_large_multifile_ast_and_diff_extraction(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            subprocess.run(["git", "init", "-q"], cwd=td, check=True)
            subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=td, check=True)
            subprocess.run(["git", "config", "user.name", "Test"], cwd=td, check=True)

            # Create 2 large Python modules > 12 KB combined
            funcs_a = [
                f"def helper_{i}(x: int) -> int:\n    '''Boilerplate helper {i}'''\n    val = x + {i}\n    return val * 2\n"
                for i in range(1, 95)
            ]
            funcs_a.append(
                "def calculate_tax_quota(amount: float, region: str) -> float:\n"
                "    '''Critical quota tax formula.'''\n"
                "    rate = 0.15 if region == 'eu' else 0.08\n"
                "    return round(amount * rate, 2)\n"
            )
            (repo / "billing.py").write_text("\n".join(funcs_a), encoding="utf-8")
            (repo / "config.py").write_text("DEFAULT_REGION = 'us'\nTAX_FLOOR = 10\n", encoding="utf-8")
            subprocess.run(["git", "add", "."], cwd=td, check=True)
            subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=td, check=True)

            # Modify calculate_tax_quota so git diff highlights it
            updated = (repo / "billing.py").read_text(encoding="utf-8").replace("0.15", "0.19")
            (repo / "billing.py").write_text(updated, encoding="utf-8")

            diff_txt, touched = collect_git_diff(repo)
            self.assertIn("0.19", diff_txt)
            self.assertIn("billing.py", touched)

            files, warns = load_files(repo, ["billing.py", "config.py"])
            self.assertEqual(warns, [])
            out, meta = extract_bundle(
                files,
                question="What changed in calculate_tax_quota?",
                diff_text=diff_txt,
                diff_touched=touched,
                token_budget=900,
                passthrough_bytes=1000,
            )
            self.assertEqual(meta["strategy"], "structural_extract")
            self.assertEqual(meta["anchored_pct"], 100.0)
            self.assertIn("calculate_tax_quota", out)
            self.assertIn("0.19", out)
            self.assertIn("billing.py#L", out)
            self.assertIn("omitted_index", out)

    def test_native_read_edit_safe_passthrough_never_adds_line_prefixes(self) -> None:
        rt = RuntimeState(gpu_gate="off")
        code = "def greet(name: str) -> str:\n    return f'hi {name}'\n"
        res = decide_and_execute(
            {"action": "filter_result", "tool_name": "read", "path": "app.py", "text": code},
            rt,
        )
        self.assertTrue(res["ok"])
        self.assertFalse(res["modified"])
        self.assertEqual(res["text"], code)
        self.assertNotIn("1: def greet", res["text"])

    def test_bash_preserves_numbered_source_code_and_diffs_and_never_folds_short_spans(self) -> None:
        rt = RuntimeState(gpu_gate="off")
        # 1) Line-numbered Python source code printed via bash MUST NOT be log-sieved
        code_lines = []
        for i in range(1, 120):
            code_lines.append(f"{i * 4 - 3:4d}: def get_option_{i}(self, section, option):")
            code_lines.append(f"{i * 4 - 2:4d}:     if not self.fileconfig.has_option(section, option):")
            code_lines.append(f"{i * 4 - 1:4d}:         return None")
            code_lines.append(f"{i * 4:4d}:     self.access_tracking[(section, option)] = True")
        numbered_py = "\n".join(code_lines) + "\n"
        r_code = decide_and_execute({"action": "filter_result", "tool_name": "bash", "text": numbered_py}, rt)
        self.assertTrue(r_code["ok"])
        self.assertFalse(r_code["modified"])
        self.assertEqual(r_code["telemetry"]["route"], "passthrough")
        self.assertEqual(r_code["text"], numbered_py)

        # 2) Unified git diff printed via bash MUST NOT be log-sieved
        diff_lines = ["diff --git a/cfg.ini b/cfg.ini", "--- a/cfg.ini", "+++ b/cfg.ini", "@@ -1,60 +1,60 @@"]
        for i in range(1, 120):
            diff_lines.append(f"-setting_{i} = old_val_{i}")
            diff_lines.append(f"+setting_{i} = new_val_{i}")
        diff_text = "\n".join(diff_lines) + "\n"
        r_diff = decide_and_execute({"action": "filter_result", "tool_name": "bash", "text": diff_text}, rt)
        self.assertTrue(r_diff["ok"])
        self.assertFalse(r_diff["modified"])
        self.assertEqual(r_diff["telemetry"]["route"], "passthrough")

        # 3) sieve_text MUST NEVER emit 1-line or 2-line folded markers
        mixed = ["2026-12-28T10:00:00Z INFO start"]
        for i in range(40):
            mixed.append(f"2026-12-28T10:00:{i % 60:02d}Z INFO heartbeat worker={i} status=ok")
        mixed.append("2026-12-28T10:01:00Z ERROR first failure")
        mixed.append("2026-12-28T10:01:01Z INFO single line between errors")
        mixed.append("2026-12-28T10:01:02Z ERROR second failure")
        for i in range(40):
            mixed.append(f"2026-12-28T10:02:{i % 60:02d}Z DEBUG probe slot={i} hit=true")
        sieved, folded, _ = sieve_text("\n".join(mixed))
        self.assertTrue(folded)
        self.assertNotIn("[... 1 lines folded", sieved)
        self.assertNotIn("[... 2 lines folded", sieved)
        self.assertIn("ERROR first failure", sieved)
        self.assertIn("ERROR second failure", sieved)

    def test_extract_slices_cfg_on_sections_not_hash_comments(self) -> None:
        from apprentice.core.extract import _slice_generic_blocks, load_files

        with tempfile.TemporaryDirectory() as td:
            cfg = Path(td) / "control.cfg"
            cfg.write_text(
                "# ==============================================\n"
                "# 1. HARDWARE DEFINITIONS\n"
                "# ==============================================\n"
                "# Comment line about pins\n"
                "[fan_generic pump_cool]\n"
                "pin: PF7\n"
                "shutdown_speed: 0\n"
                "# Another comment\n"
                "[fan_generic pump_warm]\n"
                "pin: PF9\n"
                "shutdown_speed: 0\n"
                "[gcode_macro M106]\n"
                "gcode:\n"
                "  SET_FAN_SPEED FAN=pump_cool SPEED=1.0\n",
                encoding="utf-8",
            )
            loaded, _ = load_files(Path(td), ["control.cfg"])
            spans = _slice_generic_blocks(loaded[0])
            names = [name for name, _, _ in spans]
            self.assertEqual(len(spans), 4)
            self.assertIn("[fan_generic pump_cool]", names)
            self.assertIn("[fan_generic pump_warm]", names)
            self.assertIn("[gcode_macro M106]", names)

    def test_sieve_folds_verbose_passing_tests_and_preserves_failures(self) -> None:
        from apprentice.core.signals import analyze_payload

        lines = []
        for i in range(60):
            lines.append(f"test_check_{i:03d} (pkg.TestSuite.test_check_{i:03d})")
            lines.append(f"Verify invariant {i} holds across module. ... ok")
        lines.extend(["", "-" * 70, "Ran 60 tests in 4.120s", "", "OK"])
        raw = "\n".join(lines)
        self.assertTrue(analyze_payload(raw).is_log_like)
        out, folded, _ = sieve_text(raw)
        self.assertTrue(folded)
        self.assertLess(len(out), len(raw) * 0.30)
        self.assertIn("Ran 60 tests in 4.120s", out)

        failing = lines[:40] + [
            "test_fail_case (pkg.TestSuite.test_fail_case)",
            "Must preserve failing test output. ... FAIL",
            "Traceback (most recent call last):",
            '  File "apprentice/core/safety.py", line 75, in resolve_contained_path',
            "AssertionError: expected block",
        ] + lines[40:-1] + ["FAILED (failures=1)"]
        fout, ffolded, _ = sieve_text("\n".join(failing))
        self.assertTrue(ffolded)
        for token in ("test_fail_case", "FAIL", "AssertionError: expected block", "FAILED (failures=1)"):
            self.assertIn(token, fout)

    def test_dep_path_sieve_isolation_traceback_and_json_guards(self) -> None:
        from apprentice.core.router import RuntimeState, decide_and_execute
        from apprentice.core.signals import DEP_PATH_RE

        rt = RuntimeState(gpu_gate="off")
        with tempfile.TemporaryDirectory() as td:
            # Mixed .venv flood + identical-template real rg lines: fold .venv ONLY, keep 100% of rg lines
            dep = [f"./site/.venv/lib/python3.14/site-packages/pkg_{i}/mod_{i}.py" for i in range(120)]
            rg = [f"./src/mod_{i}.py:{i+10}: verify spec clause alpha_{i} value {i * 7}." for i in range(190)]
            res_mix = decide_and_execute(
                {"action": "filter_result", "tool_name": "bash", "text": "\n".join(dep + rg), "repo": td},
                rt,
            )
            self.assertEqual(res_mix["telemetry"]["route"], "cpu_sieve")
            for ln in rg:
                self.assertIn(ln, res_mix["text"])

            # Traceback inside .venv MUST stay intact
            tb = dep[:50] + [
                "Traceback (most recent call last):",
                '  File "/proj/.venv/lib/python3.14/site-packages/mkdocs/config.py", line 88, in load_config',
                "ValueError: bad anchor",
            ] + dep[50:]
            res_tb = decide_and_execute(
                {"action": "filter_result", "tool_name": "bash", "text": "\n".join(tb), "repo": td},
                rt,
            )
            self.assertEqual(res_tb["telemetry"]["route"], "cpu_sieve")
            self.assertIn("mkdocs/config.py", res_tb["text"])
            self.assertIn("ValueError: bad anchor", res_tb["text"])

            # Whole pretty-printed JSON manifest MUST stay passthrough; NDJSON logs & unittest+JSON still sieve
            js = ["{"] + [f'  "pkg_{i}": "node_modules/pkg_{i}/dist/index.js",' for i in range(120)] + ['  "ok": true', "}"]
            res_js = decide_and_execute(
                {"action": "filter_result", "tool_name": "bash", "text": "\n".join(js), "repo": td},
                rt,
            )
            self.assertEqual(res_js["telemetry"]["route"], "passthrough")

            nd = [f'{{"ts":"2026-12-29T10:00:{i%60:02d}Z","level":"INFO","job":{i}}}' for i in range(120)]
            nd.insert(50, '{"ts":"2026-12-29T10:01:00Z","level":"ERROR","msg":"disk full"}')
            res_nd = decide_and_execute(
                {"action": "filter_result", "tool_name": "bash", "text": "\n".join(nd), "repo": td},
                rt,
            )
            self.assertEqual(res_nd["telemetry"]["route"], "cpu_sieve")
            self.assertIn("disk full", res_nd["text"])

            ut_js = (
                [f"test_mod_{i:02d} (test_suite.TestApp.test_mod_{i:02d}) ... ok" for i in range(50)]
                + ["{"] + [f'  "field_{k}": "value_{k}",' for k in range(25)] + ['  "ok": true', "}"]
                + ["", "-" * 70, "Ran 50 tests in 2.1s", "", "OK"]
            )
            res_uj = decide_and_execute(
                {"action": "filter_result", "tool_name": "bash", "text": "\n".join(ut_js), "repo": td},
                rt,
            )
            self.assertEqual(res_uj["telemetry"]["route"], "cpu_sieve")
            self.assertIn("Ran 50 tests in 2.1s", res_uj["text"])

            # Non-dep directory names never false-match
            self.assertFalse(DEP_PATH_RE.search("./revenue/report.md"))
            self.assertFalse(DEP_PATH_RE.search("./event/handler.py"))


if __name__ == "__main__":
    unittest.main()
