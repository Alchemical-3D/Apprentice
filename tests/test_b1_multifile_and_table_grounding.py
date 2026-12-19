"""Permanent unit & adversarial regression tests for Bottleneck-1 output-quality fixes (B1-F1..F4).

Covers:
- B1-F1: Fail-closed `unrepresented_files` tracking on multi-file reads (no silent drops; whitespace-only exempt)
- B1-F2: Deterministic 0-GPU backstop splice for GPU-dropped files (no fabricated hits, slice-boundary safe, secret-redacted)
- B1-F3: Multi-file hunk budget & `arch_c_max_items` scaling (1-file & tight Tier-S budgets untouched)
- B1-F4: Bounded Markdown table-aware trim grace (<=1200B / <=12 rows, rejects pipe-stuffed non-table logs & giant rows)
"""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from tests._test_compat import try_file_symlink

from apprentice import core, grounding, wire_budget
from apprentice.backends import ModelProfile

REPO_ROOT = Path(__file__).resolve().parent.parent


def _mock_prof(tier: str = "M") -> ModelProfile:
    return ModelProfile(
        backend="lmstudio", api_url="http://127.0.0.1:1234/v1",
        state="ONLINE_READY", model_id="gemma-4-26b-a4b-it-ud@q4_k_xl",
        context_length=49152, tier=tier, is_thinking_model=False,
        pp_tok_s=1284.5, tg_tok_s=56.52, max_slots=2, allow_deep=False,
        bytes_per_token=3.6, reasoning_off_value="none",
    )


def _run_mocked(repo: Path, files: list[str], task: str, fake_fn, *, include_git_diff: bool = False, clear_cache: bool = True) -> dict:
    if clear_cache:
        core.clear_read_cache()
    captured = []

    def _fake_chat(prof, *, system_prompt, user_prompt, max_tokens, deep, temperature, timeout_s, workers, response_format):
        captured.append({
            "user_prompt": user_prompt,
            "max_items": response_format["json_schema"]["schema"]["properties"]["items"]["maxItems"],
        })
        payload = fake_fn(user_prompt, response_format)
        return {
            "content": payload if isinstance(payload, str) else json.dumps(payload),
            "elapsed_s": 0.04,
            "prompt_tokens": 400,
            "completion_tokens": 100,
            "context_truncated_by_server": False,
        }

    with tempfile.TemporaryDirectory(prefix="apprentice_t_b1_") as cache_td, \
         mock.patch.dict(os.environ, {"APPRENTICE_CACHE_DIR": cache_td}), \
         mock.patch.object(core, "discover_backend", return_value=_mock_prof()), \
         mock.patch.object(core, "chat_completion", side_effect=_fake_chat):
        res = core.run_read(
            task=task, mode="answer", files=files, repo=str(repo),
            include_git_diff=include_git_diff, gpu_allowed=True,
        )
    res["_captured"] = captured
    return res


class TestB1MultiFileAndTableGrounding(unittest.TestCase):
    def test_single_file_bounds_unchanged(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "small.py"
            p.write_text("\n".join(f"CONST_{i} = {i}  # padding text to exceed 4096 bytes floor" for i in range(90)), encoding="utf-8")
            res = _run_mocked(
                Path(td), ["small.py"], "Find CONST_5 and CONST_80",
                lambda up, rf: {"items": [
                    {"start_line": 6, "end_line": 6, "quote": "CONST_5 = 5", "finding": "CONST_5"},
                    {"start_line": 81, "end_line": 81, "quote": "CONST_80 = 80", "finding": "CONST_80"},
                ]},
            )
            self.assertEqual(res["_captured"][0]["max_items"], 8)
            self.assertEqual(res.get("coverage"), "complete")
            self.assertNotIn("unrepresented_files", res)

    def test_irrelevant_second_file_flagged_honestly_and_preserved_by_slim_wire(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "relevant.py").write_text("\n".join(f"# line {i}\nALPHA_LIMIT = 42" for i in range(120)), encoding="utf-8")
            (root / "unrelated.txt").write_text("\n".join(f"banana orange kiwi line {i}" for i in range(120)), encoding="utf-8")
            res = _run_mocked(
                root, ["relevant.py", "unrelated.txt"], "Find ALPHA_LIMIT definition",
                lambda up, rf: {"items": [{"file": "relevant.py", "start_line": 2, "end_line": 2, "quote": "ALPHA_LIMIT = 42", "finding": "ALPHA_LIMIT"}]},
            )
            wire = wire_budget.slim_wire_dict({k: v for k, v in res.items() if k != "_captured"})
            self.assertEqual(wire.get("coverage"), "partial")
            self.assertIn("unrepresented_files", wire.get("partial_reasons") or [])
            self.assertEqual(wire.get("unrepresented_files"), ["unrelated.txt"])
            self.assertTrue(all(b.get("file") != "unrelated.txt" for b in wire.get("blocks", [])))

    def test_empty_and_whitespace_files_do_not_false_alarm_unrepresented(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "good.py").write_text("GOOD_LIMIT = 99\n" + "\n".join(f"x_{i} = {i}" for i in range(180)), encoding="utf-8")
            (root / "empty.md").write_text("", encoding="utf-8")
            (root / "ws.txt").write_text("   \n\n\t\n   \n", encoding="utf-8")
            res = _run_mocked(
                root, ["good.py", "empty.md", "ws.txt"], "Find GOOD_LIMIT value",
                lambda up, rf: {"items": [{"file": "good.py", "start_line": 1, "end_line": 1, "quote": "GOOD_LIMIT = 99", "finding": "limit"}]},
            )
            self.assertEqual(res.get("status"), "ok")
            self.assertFalse(res.get("unrepresented_files"))

    def test_identical_basenames_backstop_and_schema_scaling(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            flist = []
            for idx, name in enumerate(["a", "b", "c", "d", "e"], 1):
                d = root / "svc" / name
                d.mkdir(parents=True)
                fn = f"svc/{name}/config.yaml"
                flist.append(fn)
                body = [f"service_name: svc_{name}", f"listen_port: {8000 + idx}"] + [f"opt_{j}: val_{name}_{j}" for j in range(120)]
                (d / "config.yaml").write_text("\n".join(body), encoding="utf-8")
            res = _run_mocked(
                root, flist, "Extract listen_port across all config.yaml services",
                lambda up, rf: {"items": [
                    {"file": "svc/a/config.yaml", "start_line": 1, "end_line": 2, "quote": "listen_port: 8001", "finding": "svc_a"},
                    {"file": "config.yaml", "start_line": 2, "end_line": 2, "quote": "listen_port: 8001", "finding": "spoof"},
                ]},
            )
            blks = res.get("blocks", [])
            self.assertEqual(len({b.get("file") for b in blks}), 5)
            self.assertGreaterEqual(max(c["max_items"] for c in res["_captured"]), 10)
            for idx, nm in enumerate(["a", "b", "c", "d", "e"], 1):
                self.assertTrue(any(f"800{idx}" in b["text"] for b in blks if b.get("file") == f"svc/{nm}/config.yaml"))

    def test_slice_boundary_containment_in_backstop(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            a_lines = [f"A_LINE_{i} = {i}" for i in range(1, 201)]
            a_lines[14] = "TARGET_NEEDLE = 'IN_SLICE_A'"
            b_lines = [f"B_LINE_{i} = {i}" for i in range(1, 201)]
            b_lines[4] = "TARGET_NEEDLE = 'OUTSIDE_SLICE_L5'"
            (root / "a.py").write_text("\n".join(a_lines), encoding="utf-8")
            (root / "b.py").write_text("\n".join(b_lines), encoding="utf-8")
            res = _run_mocked(
                root, ["a.py#L10-L40", "b.py#L50-L90"], "Find TARGET_NEEDLE",
                lambda up, rf: {"items": [{"file": "a.py", "start_line": 15, "end_line": 15, "quote": "TARGET_NEEDLE = 'IN_SLICE_A'", "finding": "a"}]},
            )
            blob = json.dumps({k: v for k, v in res.items() if k != "_captured"})
            self.assertNotIn("OUTSIDE_SLICE_L5", blob)
            self.assertIn("b.py", res.get("unrepresented_files") or [])

    def test_table_grace_caps_200_row_table_and_rejects_pipe_log_and_giant_row(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # 1) 200-row real Markdown table
            rows = ["# Huge", "", "| ID | Metric | Desc |", "| :--- | :---: | :--- |"]
            rows += [f"| R{i:03d} | `{i}` | Table row payload {i} for stress testing |" for i in range(1, 201)]
            p_tbl = root / "huge.md"
            p_tbl.write_text("\n".join(rows), encoding="utf-8")
            vrf = {"items": [{"file": "huge.md", "start_line": 3, "end_line": 204, "quote": "| ID |", "finding": "tbl", "verified": True}], "verified_count": 1, "flagged_count": 0}
            h_tbl = grounding.build_verbatim_hunks(vrf, source_paths=[p_tbl], repo_root=root, raw_source_bytes=p_tbl.stat().st_size, max_budget=2000)
            self.assertEqual(h_tbl["coverage"], "partial")
            self.assertIn("table rows)", h_tbl["blocks"][0]["text"])
            self.assertLessEqual(h_tbl["used_bytes"], 3400)

            # 2) Pipe-stuffed non-table log (no |--- separator)
            p_log = root / "pipes.log"
            p_log.write_text("\n".join(f"| INFO | w{i} | {'x'*60} |" for i in range(300)), encoding="utf-8")
            vrf_l = {"items": [{"file": "pipes.log", "start_line": 1, "end_line": 300, "quote": "| INFO |", "finding": "log", "verified": True}], "verified_count": 1, "flagged_count": 0}
            h_log = grounding.build_verbatim_hunks(vrf_l, source_paths=[p_log], repo_root=root, raw_source_bytes=p_log.stat().st_size, max_budget=2000)
            self.assertLessEqual(h_log["used_bytes"], 2200)
            self.assertNotIn("table rows)", h_log["blocks"][0]["text"])

            # 3) Giant 3KB single table row refused
            giant = "| BIG | " + ("A" * 2900) + " |"
            p_g = root / "giant.md"
            p_g.write_text("\n".join(["| C | V |", "| :--- | :--- |", "| r1 | ok |", giant, "| r3 | ok |"]), encoding="utf-8")
            vrf_g = {"items": [{"file": "giant.md", "start_line": 1, "end_line": 5, "quote": "| C | V |", "finding": "g", "verified": True}], "verified_count": 1, "flagged_count": 0}
            h_g = grounding.build_verbatim_hunks(vrf_g, source_paths=[p_g], repo_root=root, raw_source_bytes=p_g.stat().st_size, max_budget=1500)
            self.assertLessEqual(h_g["used_bytes"], 2700)
            self.assertNotIn(giant, h_g["blocks"][0]["text"])

    def test_secret_redaction_and_innocuous_symlink_escape(self) -> None:
        with tempfile.TemporaryDirectory() as td_out, tempfile.TemporaryDirectory() as td_repo:
            ext = Path(td_out) / "outside_notes.txt"
            ext.write_text("EXTERNAL_CANARY = 777\n" * 150, encoding="utf-8")
            root = Path(td_repo)
            (root / "a").mkdir(); (root / "b").mkdir()
            (root / "a" / "notes.txt").write_text("INTERNAL = 1\n" + "pad\n" * 180, encoding="utf-8")
            if try_file_symlink(ext, root / "b" / "notes.txt"):
                with self.assertRaises(Exception) as ctx:
                    _run_mocked(
                        root, ["a/notes.txt", "b/notes.txt"], "Find INTERNAL and EXTERNAL_CANARY",
                        lambda up, rf: {"items": [{"file": "a/notes.txt", "start_line": 1, "end_line": 1, "quote": "INTERNAL = 1", "finding": "i"}]},
                    )
                self.assertNotIn("EXTERNAL_CANARY", str(ctx.exception))

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fake_ghp = "ghp_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8"
            fake_aws = "AKIA" + "IOSFODNN7EXAMPLE"
            tbl = ["# Sec", "", "| Svc | Key |", "| :--- | :--- |"] + [f"| s{i} | ok |" for i in range(1, 20)] + [f"| gh | {fake_ghp} |"]
            (root / "t.md").write_text("\n".join(tbl + ["pad " * 40] * 40), encoding="utf-8")
            (root / "m.py").write_text(f"SERVICE_KEY = '{fake_aws}'\n" + "\n".join(f"x_{i} = {i}" for i in range(150)), encoding="utf-8")
            res = _run_mocked(
                root, ["t.md", "m.py"], "Extract Svc table and SERVICE_KEY",
                lambda up, rf: {"items": [{"file": "t.md", "start_line": 3, "end_line": 24, "quote": "| Svc | Key |", "finding": "t"}]},
            )
            blob = json.dumps({k: v for k, v in res.items() if k != "_captured"})
            self.assertNotIn(fake_ghp, blob)
            self.assertNotIn(fake_aws, blob)
            self.assertIn("[REDACTED", blob)

    def test_git_diff_dirty_and_clean_multi_file(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            subprocess.run(["git", "init", "-q"], cwd=str(root), check=True)
            subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=str(root), check=True)
            subprocess.run(["git", "config", "user.name", "Test"], cwd=str(root), check=True)
            (root / "dirty.py").write_text("DIFF_RATE = 10\n" + "\n".join(f"d_{i} = {i}" for i in range(160)), encoding="utf-8")
            (root / "clean.py").write_text("CLEAN_RATE = 20\n" + "\n".join(f"c_{i} = {i}" for i in range(160)), encoding="utf-8")
            subprocess.run(["git", "add", "."], cwd=str(root), check=True)
            subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=str(root), check=True)
            (root / "dirty.py").write_text("DIFF_RATE = 99\n" + "\n".join(f"d_{i} = {i}" for i in range(160)), encoding="utf-8")
            res = _run_mocked(
                root, ["dirty.py", "clean.py"], "Compare DIFF_RATE and CLEAN_RATE",
                lambda up, rf: {"items": [{"file": "dirty.py", "start_line": 1, "end_line": 1, "quote": "DIFF_RATE = 99", "finding": "chg"}]},
                include_git_diff=True,
            )
            self.assertNotIn("dirty.py", res.get("unrepresented_files") or [])
            self.assertTrue(any(b.get("file") == "clean.py" and "CLEAN_RATE = 20" in b["text"] for b in res.get("blocks", [])))


if __name__ == "__main__":
    unittest.main()
