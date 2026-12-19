"""Wave 1 Brick 1A unit & adversarial tests: structural chunker, scope breadcrumbs, binary/encoding & secret parity."""
from __future__ import annotations

import os
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

from apprentice.backends import ModelProfile
from apprentice.core import run_read
from apprentice.extractors import scan_markers, sieve_log_text
from apprentice.grounding import verify_grounded_items
from apprentice.validators import run_deterministic_review_checks
from apprentice.planner import (
    build_execution_plan,
    discover_changed_files,
    format_diff_with_real_lines,
    format_line_numbered_block,
    split_structural_units,
)
from apprentice.safety import detect_text_encoding, is_binary_file


def _tier_s_8k() -> ModelProfile:
    return ModelProfile(
        "lmstudio", "http://127.0.0.1:1234/v1", "ONLINE_READY", "qwen3-8b", 8192, "S",
        False, 1000.0, 55.0, 1, False, effective_slots=1, bytes_per_token=2.8,
    )


class TestWave1Brick1APlanner(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self._old_cache = os.environ.get("APPRENTICE_CACHE_DIR")
        os.environ["APPRENTICE_CACHE_DIR"] = self._tmp.name

    def tearDown(self) -> None:
        if self._old_cache is None:
            os.environ.pop("APPRENTICE_CACHE_DIR", None)
        else:
            os.environ["APPRENTICE_CACHE_DIR"] = self._old_cache
        self._tmp.cleanup()

    def test_python_structural_split_decorators_methods_and_overlap(self) -> None:
        # Build Python module with decorators+comments and a 320-line oversized class
        lines = [
            "CONST_A = 1",
            "",
            "# Auth helper comment",
            "@staticmethod",
            "def alpha_fn(x: int) -> int:",
            "    return x + 1",
            "",
            "class BigEngine:",
        ]
        for m in range(1, 25):
            lines.append(f"    # Method {m} note")
            lines.append(f"    def step_{m:02d}(self, payload: str) -> str:")
            for k in range(12):
                lines.append(f"        val_{k} = f'method_{m:02d}_step_{k:02d}_' + payload  # padding commentary for chunk pressure")
            lines.append("        return val_0")
            lines.append("")
        lines.append("def tail_fn() -> bool:")
        lines.append("    return True")

        p = Path(self._tmp.name) / "engine.py"
        p.write_text("\n".join(lines) + "\n", encoding="utf-8")

        # 1) Top-level unit partition binds decorators + leading comments cleanly & drops 0 lines
        numbered = [f"{i}: {ln}" for i, ln in enumerate(lines, start=1)]
        units = split_structural_units(numbered, suffix=".py")
        self.assertEqual(units[0][0], 0)
        self.assertEqual(units[-1][1], len(numbered))
        for a, b in zip(units, units[1:]):
            self.assertEqual(a[1], b[0])
        alpha_unit = next(u for u in units if any("def alpha_fn" in numbered[i] for i in range(u[0], u[1])))
        alpha_txt = "\n".join(numbered[alpha_unit[0] : alpha_unit[1]])
        self.assertIn("# Auth helper comment", alpha_txt)
        self.assertIn("@staticmethod", alpha_txt)

        # 2) Tight 8K Tier S splits BigEngine between methods, emits `# [in: class BigEngine]`, keeps 6L overlap
        plan = build_execution_plan(_tier_s_8k(), prompt="Find step_20", context_items=[(p, None)], repo_root=Path(self._tmp.name))
        self.assertTrue(plan.allowed)
        self.assertGreaterEqual(len(plan.chunks), 2)
        for ch in plan.chunks:
            self.assertLessEqual(ch.est_tokens, plan.single_shot_input_budget)
            self.assertEqual(ch.total_chunks, len(plan.chunks))

        # Chunk 2 continues inside BigEngine -> carries non-numbered parent breadcrumb, ZERO foreign L-numbers
        self.assertIn("# [in: class BigEngine]", plan.chunks[1].text)
        self.assertNotRegex(plan.chunks[1].text, r"# \[in:[^\]]*\bL\d+")

        # Same-file 6-line overlap verified via real-line slice labels
        m1 = re.search(r"#L(\d+)-L(\d+)$", plan.chunks[0].slices[0])
        m2 = re.search(r"#L(\d+)-L(\d+)$", plan.chunks[1].slices[0])
        assert m1 and m2
        self.assertLess(int(m2.group(1)), int(m1.group(2)))
        self.assertLessEqual(int(m1.group(2)) - int(m2.group(1)) + 1, 6)

    def test_markdown_fence_table_atomicity_giant_table_banner_and_grounding_safety(self) -> None:
        # 1) Small tables & code fences containing `# comment` stay atomic
        md_lines = [
            "# Guide",
            "```bash",
            "# not a markdown heading",
            "echo ok",
            "```",
            "## Fasteners",
            "| Part | Spec | Qty |",
            "| :--- | :--- | :---: |",
            "| M3x8 | SHCS | 4 |",
            "| M3x12 | BHCS | 2 |",
        ]
        units = split_structural_units([f"{i}: {ln}" for i, ln in enumerate(md_lines, start=1)], suffix=".md")
        fence_u = next(u for u in units if any("```bash" in md_lines[i] for i in range(u[0], u[1])))
        self.assertIn("echo ok", "\n".join(md_lines[fence_u[0] : fence_u[1]]))
        tbl_u = next(u for u in units if any("| M3x8 |" in md_lines[i] for i in range(u[0], u[1])))
        tbl_txt = "\n".join(md_lines[tbl_u[0] : tbl_u[1]])
        self.assertIn("| Part | Spec | Qty |", tbl_txt)
        self.assertIn("| M3x12 |", tbl_txt)

        # 2) Giant 260-row BOM table splits cleanly with non-numbered column banner & honest #L slice labels
        bom = ["# Hardware BOM", "", "## Fasteners", "| Part | Material | Spec | Qty | Notes |", "| :--- | :--- | :--- | :---: | :--- |"]
        for r in range(1, 261):
            bom.append(f"| M3x{r:02d}mm SHCS | Black Oxide Steel | DIN 912 Class 12.9 Socket Head | {r % 12 + 1} | Mount point A-{r:03d} torque 1.2 Nm |")
        bp = Path(self._tmp.name) / "BOM.md"
        bp.write_text("\n".join(bom) + "\n", encoding="utf-8")

        plan = build_execution_plan(_tier_s_8k(), prompt="Check M3x200mm", context_items=[(bp, None)], repo_root=Path(self._tmp.name))
        self.assertTrue(plan.allowed and len(plan.chunks) >= 3)
        # Dense pipe/digit table lowers sec_bpt to <=2.15 so actual BPE tokens stay safely inside 8K ctx
        for ch in plan.chunks:
            self.assertLessEqual(ch.raw_bytes, 14500)
        c2 = plan.chunks[1]
        self.assertIn("# [in: ## Fasteners | table cols: | Part | Material | Spec | Qty | Notes |]", c2.text)
        # Banner MUST NOT poison slice label back to #L4!
        m2 = re.search(r"#L(\d+)-L(\d+)$", c2.slices[0])
        assert m2
        self.assertGreater(int(m2.group(1)), 50)
        # Grounding safety: real row verifies, banner quote fails closed
        ver = verify_grounded_items(
            [
                {"file": "BOM.md", "start_line": 205, "end_line": 205, "quote": bom[204], "finding": "row200"},
                {"file": "BOM.md", "start_line": 205, "end_line": 205, "quote": "# [in: ## Fasteners | table cols: | Part | Material | Spec | Qty | Notes |]", "finding": "banner"},
            ],
            source_paths=[bp],
            repo_root=Path(self._tmp.name),
        )
        self.assertTrue(ver["items"][0]["verified"])
        self.assertFalse(ver["items"][1]["verified"])

    def test_real_line_slice_labels_cfg_and_diff_hunks(self) -> None:
        # Real #L200-L260 slice MUST stamp #L200-L260 (NOT #L1-L61) on both single-chunk and split paths
        p = Path(self._tmp.name) / "sliced.py"
        p.write_text("\n".join(f"row_{i} = {i}" for i in range(1, 301)) + "\n", encoding="utf-8")
        plan = build_execution_plan(_tier_s_8k(), prompt="check", context_items=[(p, (200, 260))], repo_root=Path(self._tmp.name))
        self.assertTrue(plan.allowed)
        self.assertEqual(plan.chunks[0].slices, ["sliced.py#L200-L260"])
        self.assertIn("(lines 200-260 of 300)", plan.chunks[0].text)

        # Oversized TOML/CFG section carries `[in: [stepper_x]]`
        cfg = ["[stepper_x]"] + [f"pin_{i:03d} = PA{i % 16}  # klipper stepper configuration comment text padding" for i in range(420)]
        cp = Path(self._tmp.name) / "printer.cfg"
        cp.write_text("\n".join(cfg) + "\n", encoding="utf-8")
        cplan = build_execution_plan(_tier_s_8k(), prompt="check pin_350", context_items=[(cp, None)], repo_root=Path(self._tmp.name))
        self.assertTrue(cplan.allowed and len(cplan.chunks) >= 2)
        self.assertIn("# [in: [stepper_x]]", cplan.chunks[1].text)

        # Git diff splits on `# @@ ` hunks
        diff_body = ["# @@ -10,3 +10,3 @@", "10:  a = 1", "11: +a = 2", "# @@ -50,3 +50,3 @@", "50:  b = 1", "51: +b = 2"]
        self.assertEqual(split_structural_units(diff_body, is_diff=True), [(0, 3), (3, 6)])

    def test_binary_encoding_guard_utf16_bom_log_nul_and_review_skip(self) -> None:
        repo = Path(self._tmp.name) / "repo"
        repo.mkdir()
        subprocess.run(["git", "init", "-q"], cwd=repo, check=True)

        png = repo / "render.png"
        png.write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR" + b"\x00" * 32)
        raw_bin = repo / "blob.dat"
        raw_bin.write_bytes(b"HEADER\x00\x01\x02BINARY")
        empty = repo / "empty.txt"
        empty.write_bytes(b"")
        bom_py = repo / "bom_win.py"
        bom_py.write_bytes(b"\xef\xbb\xbfVALUE = 42\n")
        utf16_f = repo / "notes_u16.txt"
        utf16_f.write_bytes("alpha = 1\nbeta = 2\n".encode("utf-16"))
        crash_log = repo / "klippy.log"
        crash_log.write_bytes(b"2026-11-23T10:00:00Z INFO boot\x00\n2026-11-23T10:00:01Z ERROR MCU_SHUTDOWN\n")
        ok_py = repo / "ok.py"
        ok_py.write_text("X = 1\n", encoding="utf-8")

        self.assertTrue(is_binary_file(png))
        self.assertTrue(is_binary_file(raw_bin))
        self.assertFalse(is_binary_file(empty))
        self.assertEqual(detect_text_encoding(bom_py), "utf-8-sig")
        self.assertEqual(detect_text_encoding(utf16_f), "utf-16")

        # Planner rejects binary files fail-closed
        bplan = build_execution_plan(_tier_s_8k(), prompt="read", context_items=[(png, None)], repo_root=repo)
        self.assertFalse(bplan.allowed)
        self.assertIn("[BINARY_FILE]", bplan.handoff_reason or "")

        # Wave 0 run_read returns clean handoff_to_cloud on binary; sieve tolerates stray NUL in .log
        r_bin = run_read(mode="extract", files=["render.png"], repo=str(repo))
        self.assertEqual(r_bin["status"], "handoff_to_cloud")
        self.assertIn("[BINARY_FILE]", r_bin["reason"])
        sv = sieve_log_text(crash_log, repo_root=repo)
        self.assertEqual(sv["flagged_lines"], 1)
        self.assertTrue(any("MCU_SHUTDOWN" in x for x in sv["items"]))

        # UTF-16LE parity between planner and grounding verifier
        _lbl, u16_lines, _rb = format_line_numbered_block(utf16_f, repo_root=repo)
        self.assertIn("2: beta = 2", u16_lines)
        ver_u16 = verify_grounded_items(
            [{"file": "notes_u16.txt", "start_line": 2, "end_line": 2, "quote": "beta = 2", "finding": "u16"}],
            source_paths=[utf16_f], repo_root=repo,
        )
        self.assertTrue(ver_u16["items"][0]["verified"])

        # Binary files silently skipped by discover_changed_files, run_deterministic_review_checks & scan_markers
        changed = discover_changed_files(repo)
        self.assertNotIn("render.png", {p.name for p in changed})
        self.assertIn("ok.py", {p.name for p in changed})
        chk = run_deterministic_review_checks(repo, [png, ok_py, bom_py])
        self.assertTrue(chk["ok"])
        self.assertEqual(chk["checked_files"], 2)
        self.assertEqual(scan_markers([(png, None)], repo_root=repo), [])

    def test_per_line_input_secret_redaction_and_grounding_parity(self) -> None:
        repo = Path(self._tmp.name)
        fake_sk = "sk-proj-" + "A" * 24
        cfg = repo / "app_config.py"
        cfg.write_text(
            "HEADER = 1\n"
            f'TOKEN_VAL = "{fake_sk}"\n'
            f'API_KEY = "{fake_sk}"\n'
            "api_key:\n"
            f'  "{"B" * 20}"\n'
            "TAIL_SENTINEL = 99\n",
            encoding="utf-8",
        )
        _lbl, blk, _rb = format_line_numbered_block(cfg, repo_root=repo)
        joined = "\n".join(blk)
        self.assertNotIn(fake_sk, joined)
        self.assertIn('2: TOKEN_VAL = "[REDACTED:SECRET]"', blk)
        self.assertIn("3: [REDACTED:SECRET]", blk)
        # Per-line redaction MUST preserve exact line numbers (no newline collapse shift!)
        self.assertIn("6: TAIL_SENTINEL = 99", blk)

        # Diff formatter also redacts per-line
        diff_txt = f"diff --git a/app_config.py b/app_config.py\n@@ -1,2 +1,2 @@\n HEADER = 1\n+TOKEN_VAL = \"{fake_sk}\"\n"
        dsecs = format_diff_with_real_lines(diff_txt)
        self.assertNotIn(fake_sk, "\n".join(dsecs[0][1]))
        self.assertIn("[REDACTED:SECRET]", "\n".join(dsecs[0][1]))

        # Grounding parity: local model quoting `[REDACTED:SECRET]` verifies cleanly, AND CPU review still catches raw secrets!
        ver = verify_grounded_items(
            [
                {"file": "app_config.py", "start_line": 2, "end_line": 2, "quote": 'TOKEN_VAL = "[REDACTED:SECRET]"', "finding": "key"},
                {"file": "app_config.py", "start_line": 3, "end_line": 3, "quote": "[REDACTED:SECRET]", "finding": "api_key"},
            ],
            source_paths=[cfg], repo_root=repo,
        )
        self.assertTrue(ver["items"][0]["verified"])
        self.assertTrue(ver["items"][1]["verified"])
        chk = run_deterministic_review_checks(repo, [cfg])
        self.assertFalse(chk["ok"])
        self.assertEqual(len(chk["secret_hits"]), 2)

    def test_fail_closed_unsplittable_line_prompt_starvation_offline_and_max_chunks(self) -> None:
        # 1) Minified 60 KB single-line JSON bomb -> [UNSPLITTABLE_LINE]
        min_json = Path(self._tmp.name) / "bundle.json"
        min_json.write_text('{"k":"' + ("x" * 60000) + '"}\n', encoding="utf-8")
        p_min = build_execution_plan(_tier_s_8k(), prompt="parse", context_items=[(min_json, None)])
        self.assertFalse(p_min.allowed)
        self.assertIn("[UNSPLITTABLE_LINE]", p_min.handoff_reason or "")

        # 2) Oversized prompt leaving < 512 payload tokens -> [PROMPT_TOO_LARGE]
        tiny = Path(self._tmp.name) / "tiny.py"
        tiny.write_text("x = 1\n", encoding="utf-8")
        p_prm = build_execution_plan(_tier_s_8k(), prompt=("word " * 5000), context_items=[(tiny, None)])
        self.assertFalse(p_prm.allowed)
        self.assertIn("[PROMPT_TOO_LARGE]", p_prm.handoff_reason or "")

        # 3) OFFLINE / UNLOADED profile rejected fail-closed
        for bad_state in ("OFFLINE", "UNLOADED"):
            off = ModelProfile("lmstudio", "http://127.0.0.1:1234/v1", bad_state, "none", 8192, "S", False, 1000.0, 55.0, 1, False)
            p_off = build_execution_plan(off, prompt="read", context_items=[(tiny, None)])
            self.assertFalse(p_off.allowed)
            self.assertIn(bad_state, p_off.handoff_reason or "")

        # 4) Wave-2 ready max_chunks=1 rejects multi-chunk file cleanly
        big = Path(self._tmp.name) / "multi.py"
        big.write_text("\n".join(f"def fn_{i:03d}(a): return a + {i}  # padding line text" for i in range(500)) + "\n", encoding="utf-8")
        p_cap1 = build_execution_plan(_tier_s_8k(), prompt="read", context_items=[(big, None)], max_chunks=1)
        self.assertFalse(p_cap1.allowed)
        self.assertIn("cap=1", p_cap1.handoff_reason or "")

    def test_real_sprint_py_stress_zero_overflow_and_parent_breadcrumb(self) -> None:
        sprint_py = Path(__file__).resolve().parent.parent / "apprentice" / "sprint.py"
        plan = build_execution_plan(_tier_s_8k(), prompt="Find submit_batch", context_items=[(sprint_py, None)], repo_root=sprint_py.parent.parent)
        self.assertTrue(plan.allowed and len(plan.chunks) >= 2)
        for ch in plan.chunks:
            self.assertLessEqual(ch.est_tokens, plan.single_shot_input_budget)
        self.assertTrue(any("# [in: class SprintManager]" in ch.text for ch in plan.chunks[1:]))

        # Regression: Python keyword arg `type=int,` inside a split function MUST NOT be mistaken for a TS/Go `type` block header
        big_fn = ["def main(argv: list[str] | None = None) -> int:"]
        for i in range(1, 260):
            big_fn.append("    parser.add_argument(")
            big_fn.append(f"        '--opt-{i:03d}',")
            big_fn.append("        type=int,")
            big_fn.append(f"        help='Option {i:03d} description padding text for chunking pressure',")
            big_fn.append("    )")
        big_fn.append("    return 0")
        bp = Path(self._tmp.name) / "cli_main.py"
        bp.write_text("\n".join(big_fn) + "\n", encoding="utf-8")
        p_fn = build_execution_plan(_tier_s_8k(), prompt="Check opt-240", context_items=[(bp, None)], repo_root=Path(self._tmp.name))
        self.assertTrue(p_fn.allowed and len(p_fn.chunks) >= 2)
        self.assertIn("# [in: def main(argv: list[str] | None = None) -> int]", p_fn.chunks[1].text)
        self.assertNotIn("type=int", "\n".join(ln for ln in p_fn.chunks[1].text.splitlines() if ln.startswith("# [in:")))

    def test_bpe_dense_json_and_crlf_unicode_4k_packing_balance(self) -> None:
        import json

        # 1) Dense pretty-printed JSON (22 KB on 8K ctx) lowers BPE B/tok so chunk 1 stays well under 8K ctx
        obj = {f"zone_{i:02d}": {"id": i, "sensor": f"NTC-100K-{i:02d}", "pid_kp": round(21.4 + i * 0.13, 2), "pins": [f"PA{i%16}", f"PB{i%16}"]} for i in range(1, 60)}
        jp = Path(self._tmp.name) / "zones.json"
        jp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
        jplan = build_execution_plan(_tier_s_8k(), prompt="Find zone_47", context_items=[(jp, None)], repo_root=Path(self._tmp.name), max_output_tokens=768)
        self.assertTrue(jplan.allowed and len(jplan.chunks) >= 2)
        for ch in jplan.chunks:
            self.assertLessEqual(ch.raw_bytes, 11000)

        # 2) Heavy Unicode + CRLF + UTF-8 BOM on 4096 ctx packs balanced Chunk 1 (no tiny 6-line orphan chunk!)
        p4k = ModelProfile("lmstudio", "http://127.0.0.1:1234/v1", "ONLINE_READY", "qwen3-4b", 4096, "S", False, 1000.0, 55.0, 1, False, effective_slots=1, bytes_per_token=2.8)
        u_lines = ["# Spec — Rev α", "", "## Limits", "- ⚠️ `240°C – 285°C` (±2.5°C), `100 kΩ` @ `25°C`.", ""]
        u_lines.extend(f"- Check #{i:03d}: ΔT ≤ 3.5°C, torque `1.2 N·m ± 0.1 N·m`, gap `120 µm` — OK." for i in range(1, 140))
        up = Path(self._tmp.name) / "uni_crlf.md"
        up.write_bytes(b"\xef\xbb\xbf" + ("\r\n".join(u_lines) + "\r\n").encode("utf-8"))
        uplan = build_execution_plan(p4k, prompt="Check limits", context_items=[(up, None)], repo_root=Path(self._tmp.name), max_output_tokens=768)
        self.assertTrue(uplan.allowed and len(uplan.chunks) >= 3)
        # Chunk 1 must NOT flush at line 6 with an orphan heading; it packs the first quarter-blocks cleanly!
        m1 = re.search(r"#L(\d+)-L(\d+)$", uplan.chunks[0].slices[0])
        assert m1
        self.assertGreater(int(m1.group(2)), 20)
        for ch in uplan.chunks:
            self.assertLessEqual(ch.raw_bytes, 5500)


if __name__ == "__main__":
    unittest.main()
