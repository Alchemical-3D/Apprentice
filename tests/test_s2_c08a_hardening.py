"""Stage 2 C08a hardening & red-team tests: symlink cycles, 2K-file scale, secret exfil, mixed globs, ReDoS, .gitignore."""
from __future__ import annotations

import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from apprentice import glob_expand, safety
from apprentice.core import clear_read_cache, run_read
from apprentice.dir_extractors import MAX_DIR_EXTRACT_WIRE_BYTES, MAX_DIR_OUTLINE_WIRE_BYTES
from apprentice.glob_expand import (
    MAX_GLOB_FILES,
    _match_glob_parts,
    _segment_matches,
    expand_read_specs,
)
from apprentice.mcp_stdio import dispatch_tool_call
from apprentice.safety import SafetyFirewallError, is_blocked_secret_path

REPO_ROOT = Path(__file__).resolve().parent.parent


def _wire_bytes(obj: dict) -> int:
    return len(json.dumps(obj, separators=(",", ":"), ensure_ascii=False).encode("utf-8"))


class TestC08aStage2Hardening(unittest.TestCase):
    def setUp(self) -> None:
        self._cache_tmp = tempfile.TemporaryDirectory()
        self._old_cache = os.environ.get("APPRENTICE_CACHE_DIR")
        os.environ["APPRENTICE_CACHE_DIR"] = self._cache_tmp.name
        clear_read_cache()

    def tearDown(self) -> None:
        clear_read_cache()
        if self._old_cache is None:
            os.environ.pop("APPRENTICE_CACHE_DIR", None)
        else:
            os.environ["APPRENTICE_CACHE_DIR"] = self._old_cache
        self._cache_tmp.cleanup()

    def test_recursive_symlink_cycles_terminate_under_50ms(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            dir_a = repo / "dir_a"
            dir_a.mkdir()
            (dir_a / "ok.py").write_text("def healthy_fn():\n    return 1\n", encoding="utf-8")
            (dir_a / "sub").mkdir()
            (dir_a / "sub" / "leaf.py").write_text("def leaf_fn():\n    return 2\n", encoding="utf-8")

            # Classic parent-directory symlink cycle + mutual cycle + self-referencing loop
            (dir_a / "loop").symlink_to(Path("../dir_a"))
            (dir_a / "sub" / "back_loop").symlink_to(Path("../../dir_a"))
            (dir_a / "cyc_x").symlink_to(dir_a / "cyc_y")
            (dir_a / "cyc_y").symlink_to(dir_a / "cyc_x")
            (dir_a / "self_loop").symlink_to(dir_a / "self_loop")

            for spec in (".", "dir_a/", "dir_a/**/*.py"):
                clear_read_cache()
                t0 = time.perf_counter()
                resp = run_read(files=[spec], mode="outline", repo=str(repo))
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                self.assertEqual(resp["status"], "ok")
                self.assertLess(elapsed_ms, 50.0, f"cycle walk for {spec!r} took {elapsed_ms:.2f}ms (> 50ms)")
                paths = [it.split(" (", 1)[0] for it in resp["items"]]
                self.assertEqual(paths, ["dir_a/ok.py", "dir_a/sub/leaf.py"])

            # Direct cycle specs fail-safe cleanly in < 50 ms without RecursionError or hang
            t0 = time.perf_counter()
            r_loop = run_read(files=["dir_a/loop/"], mode="outline", repo=str(repo))
            self.assertLess((time.perf_counter() - t0) * 1000.0, 50.0)
            self.assertEqual(r_loop["status"], "ok")

            t0 = time.perf_counter()
            with self.assertRaises(SafetyFirewallError):
                run_read(files=["dir_a/cyc_x/"], mode="outline", repo=str(repo))
            self.assertLess((time.perf_counter() - t0) * 1000.0, 50.0)

            t0 = time.perf_counter()
            r_cyc_glob = run_read(files=["dir_a/cyc_x/*.py"], mode="outline", repo=str(repo))
            self.assertLess((time.perf_counter() - t0) * 1000.0, 50.0)
            self.assertEqual(r_cyc_glob["status"], "ok")
            self.assertEqual(r_cyc_glob["expanded_files_count"], 0)

    def test_2000_file_synthetic_tree_under_100ms_and_wire_cap(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            for pkg_i in range(20):
                d = repo / f"pkg_{pkg_i:02d}" / "sub"
                d.mkdir(parents=True)
                for mod_i in range(100):
                    idx = pkg_i * 100 + mod_i
                    (d / f"mod_{mod_i:03d}.py").write_text(
                        f"class Svc_{idx:04d}:\n    pass\n\ndef handle_{idx:04d}(x):\n    return x\n",
                        encoding="utf-8",
                    )

            t0 = time.perf_counter()
            resp = dispatch_tool_call(
                "apprentice_read",
                {"files": ["."], "mode": "outline", "repo": str(repo)},
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            wire_b = _wire_bytes(resp)

            self.assertEqual(resp["status"], "ok")
            self.assertEqual(resp["tier"], "0-GPU")
            self.assertEqual(resp["expanded_files_count"], MAX_GLOB_FILES)
            self.assertEqual(resp["truncated_file_count"], 2000 - MAX_GLOB_FILES)
            self.assertEqual(resp["coverage"], "partial")
            self.assertLess(elapsed_ms, 100.0, f"2000-file outline took {elapsed_ms:.2f}ms (target < 100ms)")
            self.assertLessEqual(wire_b, MAX_DIR_OUTLINE_WIRE_BYTES)
            self.assertIn(f"{MAX_GLOB_FILES}/2000", resp["summary"])
            self.assertIn("truncated", resp["summary"])

            paths = [it.split(" (", 1)[0] for it in resp["items"]]
            self.assertEqual(paths, sorted(paths))
            self.assertEqual(paths[0], "pkg_00/sub/mod_000.py")

            # Also verify extract mode stays bounded under 100ms and <= 7500B
            clear_read_cache()
            t0 = time.perf_counter()
            ex_resp = dispatch_tool_call(
                "apprentice_read",
                {"files": ["."], "mode": "extract", "task": "handle_0005", "repo": str(repo)},
            )
            ex_ms = (time.perf_counter() - t0) * 1000.0
            self.assertEqual(ex_resp["status"], "ok")
            self.assertLess(ex_ms, 100.0, f"2000-file extract took {ex_ms:.2f}ms (target < 100ms)")
            self.assertLessEqual(_wire_bytes(ex_resp), MAX_DIR_EXTRACT_WIRE_BYTES)
            self.assertTrue(any("def handle_0005(" in b["text"] for b in (ex_resp.get("blocks") or [])))

    def test_secret_exfiltration_red_team_zero_bytes_listed_or_read(self) -> None:
        with tempfile.TemporaryDirectory() as outer_tmp:
            outer = Path(outer_tmp)
            (outer / ".env").write_text("OUTER_ENV_TOKEN=outer_secret_999\n", encoding="utf-8")

            repo = outer / "repo"
            (repo / "src").mkdir(parents=True)
            (repo / "certs").mkdir()
            (repo / "oauth").mkdir()
            (repo / "sub").mkdir()

            (repo / "src" / "clean.py").write_text("def public_api():\n    return 'ok'\n", encoding="utf-8")

            # Secret files including hidden, nested, and uppercase case-variants
            (repo / ".env").write_text("ROOT_ENV_SECRET=secret_root_111\n", encoding="utf-8")
            (repo / ".env.production").write_text("PROD_DB_URL=postgres://secret_prod_222\n", encoding="utf-8")
            (repo / ".ENV").write_text("UPPER_ENV_SECRET=secret_upper_333\n", encoding="utf-8")
            (repo / "ID_RSA").write_text("-----BEGIN " + "OPENSSH PRIVATE KEY-----\nsecret_rsa_444\n", encoding="utf-8")
            (repo / "certs" / "server.key").write_text("-----BEGIN " + "PRIVATE KEY-----\nsecret_key_555\n", encoding="utf-8")
            (repo / "certs" / "SERVER.KEY").write_text("-----BEGIN " + "PRIVATE KEY-----\nsecret_ukey_666\n", encoding="utf-8")
            (repo / "oauth" / "client_secret_prod.json").write_text('{"client_' + 'secret":"secret_oauth_777"}\n', encoding="utf-8")
            (repo / "oauth" / "CLIENT_SECRET_PROD.JSON").write_text('{"token":"secret_uoauth_888"}\n', encoding="utf-8")

            # Symlinks attempting to disguise .env as safe.py (both inside-repo and outside-repo)
            (repo / "sub" / "safe.py").symlink_to(Path("../.env"))
            (repo / "sub" / "safe_outer.py").symlink_to(Path("../../.env"))

            # Hostile .gitignore attempting to un-ignore secrets (MUST NEVER override secret firewall!)
            (repo / ".gitignore").write_text("!.env\n!.env.production\n!.ENV\n!ID_RSA\n!*.key\n!oauth/*.json\n", encoding="utf-8")

            secret_name_markers = (
                ".env.production", "server.key", "SERVER.KEY", "client_secret_prod",
                "CLIENT_SECRET_PROD", "ID_RSA", "safe.py", "safe_outer.py",
            )
            secret_value_markers = (
                "secret_root_111", "secret_prod_222", "secret_upper_333", "secret_rsa_444",
                "secret_key_555", "secret_ukey_666", "secret_oauth_777", "secret_uoauth_888",
                "outer_secret_999",
            )

            # 1. Whole-repo outline & broad glob extract must expose ZERO secret names or bytes
            for mode, task in (("outline", ""), ("extract", "secret")):
                for spec in (".", "**/*"):
                    clear_read_cache()
                    resp = run_read(files=[spec], mode=mode, task=task, repo=str(repo))
                    self.assertEqual(resp["status"], "ok")
                    dump = json.dumps(resp)
                    for marker in (*secret_name_markers, *secret_value_markers):
                        self.assertNotIn(marker, dump, f"Secret marker {marker!r} leaked in {mode}({spec!r})!")
                    if mode == "outline":
                        self.assertIn("src/clean.py", dump)

            # 2. Targeted secret globs must list/read 0 files & leak 0 secret content bytes
            for pat in (".env*", ".ENV*", "ID_RSA*", "certs/*.key", "certs/*", "oauth/*secret*", "sub/safe.py*"):
                clear_read_cache()
                resp = run_read(files=[pat], mode="extract", task="secret", repo=str(repo))
                self.assertEqual(resp["status"], "ok")
                self.assertEqual(resp["expanded_files_count"], 0)
                self.assertEqual(resp["items"], [])
                self.assertNotIn("blocks", resp)
                self.assertEqual(resp["metrics"]["raw_input_bytes"], 0)
                for marker in secret_value_markers:
                    self.assertNotIn(marker, json.dumps(resp))

            # 3. Out-of-repo symlink glob explicitly rejected without leaking target contents
            with self.assertRaises(SafetyFirewallError) as ctx:
                run_read(files=["sub/safe_outer*.py"], mode="extract", task="OUTER", repo=str(repo))
            self.assertNotIn("outer_secret_999", str(ctx.exception))

            # 4. Direct helper checks on case-variants and symlinks
            for secret_p in (
                repo / ".env.production",
                repo / ".ENV",
                repo / "ID_RSA",
                repo / "certs" / "server.key",
                repo / "oauth" / "client_secret_prod.json",
                repo / "sub" / "safe.py",
            ):
                self.assertTrue(is_blocked_secret_path(secret_p), f"Expected blocked: {secret_p}")

    def test_mixed_glob_and_exact_file_dedup_sorted_0gpu_auto(self) -> None:
        # 1. Exact + glob (disjoint)
        with mock.patch("apprentice.core.discover_backend", side_effect=AssertionError("GPU must not be called")):
            r_struct = run_read(
                files=["apprentice/core.py", "tests/test_wave0*.py"],
                mode="auto",
                task="list modules and entrypoints",
                repo=str(REPO_ROOT),
                gpu_allowed=True,
            )
        self.assertEqual(r_struct["status"], "ok")
        self.assertEqual(r_struct["mode"], "outline")
        self.assertEqual(r_struct["tier"], "0-GPU")
        self.assertEqual(r_struct["metrics"]["gpu_elapsed_s"], 0.0)
        self.assertLessEqual(_wire_bytes(r_struct), MAX_DIR_OUTLINE_WIRE_BYTES)
        paths = [it.split(" (", 1)[0] for it in r_struct["items"]]
        self.assertEqual(paths, sorted(paths))
        self.assertEqual(len(paths), len(set(paths)))
        self.assertEqual(r_struct["expanded_files_count"], len(paths))
        self.assertIn("apprentice/core.py", paths)
        self.assertTrue(any(p.startswith("tests/test_wave0") for p in paths))

        # 2. Exact + glob with overlapping duplicate & unsorted input order
        clear_read_cache()
        exp = expand_read_specs(
            ["tests/test_wave0_extractors.py", "apprentice/core.py", "tests/test_wave0*.py", "apprentice/core.py"],
            repo_root=REPO_ROOT,
        )
        exp_rels = [p.relative_to(REPO_ROOT).as_posix() for p, _ in exp["context_items"]]
        self.assertEqual(exp_rels, sorted(exp_rels))
        self.assertEqual(len(exp_rels), len(set(exp_rels)))
        self.assertEqual(exp["expanded_files_count"], len(exp_rels))

        # 3. Overlapping safety.py + apprentice/*.py stays strictly sorted and deduplicated
        clear_read_cache()
        r_overlap = run_read(
            files=["apprentice/safety.py", "apprentice/*.py"],
            mode="outline",
            repo=str(REPO_ROOT),
        )
        ov_paths = [it.split(" (", 1)[0] for it in r_overlap["items"]]
        self.assertEqual(ov_paths, sorted(ov_paths))
        self.assertEqual(len(ov_paths), len(set(ov_paths)))
        self.assertEqual(r_overlap["expanded_files_count"], len(ov_paths))

        # 4. Mixed exact + glob in mode="auto" with exact symbol task -> 0-GPU extract, 0 GPU calls
        clear_read_cache()
        with mock.patch("apprentice.core.discover_backend", side_effect=AssertionError("GPU must not be called")):
            r_exact = run_read(
                files=["apprentice/core.py", "tests/test_wave0*.py"],
                mode="auto",
                task="run_read",
                repo=str(REPO_ROOT),
                gpu_allowed=True,
            )
        self.assertEqual(r_exact["status"], "ok")
        self.assertEqual(r_exact["mode"], "extract")
        self.assertEqual(r_exact["tier"], "0-GPU")
        self.assertEqual(r_exact["metrics"]["gpu_elapsed_s"], 0.0)
        self.assertLessEqual(_wire_bytes(r_exact), MAX_DIR_EXTRACT_WIRE_BYTES)
        self.assertTrue(any("def run_read(" in b["text"] for b in (r_exact.get("blocks") or [])))

    def test_redos_and_pathological_glob_patterns_bounded_under_50ms(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            cur = repo / "a"
            for i in range(8):
                cur = cur / f"d{i}"
                cur.mkdir(parents=True)
                (cur / f"mod_{i}.py").write_text(f"def fn_{i}(): return {i}\n", encoding="utf-8")
                (cur / ("a" * 80 + f"_{i}.py")).write_text("def long_name(): return 1\n", encoding="utf-8")

            # 1. Nested **/*/**/*/**/*/*.py pattern on deep tree
            t0 = time.perf_counter()
            r1 = run_read(files=["a/**/*/**/*/**/*/*.py"], mode="outline", repo=str(repo))
            ms1 = (time.perf_counter() - t0) * 1000.0
            self.assertEqual(r1["status"], "ok")
            self.assertLess(ms1, 50.0, f"nested **/* glob took {ms1:.2f}ms (> 50ms)")
            self.assertGreater(r1["expanded_files_count"], 0)

            # 2. Unclosed bracket storm "[a-z" * 50 and "[a-z" * 100 (fail-safe, 0 errors, < 50ms)
            for pat in ("[a-z" * 50, "[a-z" * 100, "[a-z" * 50 + "*.py"):
                clear_read_cache()
                t0 = time.perf_counter()
                r_br = run_read(files=[pat], mode="outline", repo=str(repo))
                ms_br = (time.perf_counter() - t0) * 1000.0
                self.assertEqual(r_br["status"], "ok")
                self.assertEqual(r_br["expanded_files_count"], 0)
                self.assertEqual(r_br["items"], [])
                self.assertLess(ms_br, 50.0, f"bracket storm took {ms_br:.2f}ms (> 50ms)")

            # 3. Classic star-backtracking ReDoS payload against 80-char 'a' filename
            clear_read_cache()
            t0 = time.perf_counter()
            r_star = run_read(files=["a/**/" + ("*a" * 25) + "b"], mode="outline", repo=str(repo))
            ms_star = (time.perf_counter() - t0) * 1000.0
            self.assertEqual(r_star["status"], "ok")
            self.assertEqual(r_star["expanded_files_count"], 0)
            self.assertLess(ms_star, 50.0, f"star ReDoS took {ms_star:.2f}ms (> 50ms)")

            # 4. Excessive consecutive '**' and excessive segment count
            for pat in ("a/" + ("**/" * 150) + "*.py", ("a*/" * 50) + "*.py"):
                clear_read_cache()
                t0 = time.perf_counter()
                r_deep = run_read(files=[pat], mode="outline", repo=str(repo))
                ms_deep = (time.perf_counter() - t0) * 1000.0
                self.assertEqual(r_deep["status"], "ok")
                self.assertLess(ms_deep, 50.0, f"deep glob took {ms_deep:.2f}ms (> 50ms)")

            # 5. Direct matcher unit sanity for non-backtracking linear matcher
            t0 = time.perf_counter()
            self.assertFalse(_segment_matches("a" * 120 + "c", "*a" * 30 + "b"))
            self.assertTrue(_segment_matches("abc_123.py", "a?c_[0-9][0-9][0-9].py"))
            self.assertFalse(_segment_matches("abc_123.py", "[!a]*"))
            self.assertTrue(_segment_matches("[a-z", "[a-z"))
            self.assertTrue(_match_glob_parts(("d0", "d1", "d2", "f.py"), ("**", "*", "**", "*.py")))
            self.assertLess((time.perf_counter() - t0) * 1000.0, 5.0)

    def test_pure_stdlib_gitignore_respect_without_git_subprocess(self) -> None:
        with tempfile.TemporaryDirectory() as outer_tmp:
            outer = Path(outer_tmp)
            (outer / "outside_gi").write_text("*.py\n", encoding="utf-8")

            # Case A: Repo WITH root .gitignore (prunes generated dirs, obeys negation, 0 subprocesses)
            repo = outer / "with_gi"
            (repo / "src").mkdir(parents=True)
            (repo / "coverage").mkdir()
            (repo / ".cache").mkdir()
            (repo / "benchmarks" / "results").mkdir(parents=True)
            (repo / "src" / "main.py").write_text("def main():\n    return 0\n", encoding="utf-8")
            (repo / "src" / "auto.gen.py").write_text("def generated():\n    pass\n", encoding="utf-8")
            (repo / "src" / "keep.gen.py").write_text("def kept():\n    return 1\n", encoding="utf-8")
            (repo / "coverage" / "report.py").write_text("def cov():\n    pass\n", encoding="utf-8")
            (repo / ".cache" / "cached.py").write_text("def cached():\n    pass\n", encoding="utf-8")
            (repo / "benchmarks" / "results" / "run1.json").write_text('{"ok": true}\n', encoding="utf-8")
            (repo / "benchmarks" / "results" / ".gitkeep").write_text("", encoding="utf-8")
            (repo / ".gitignore").write_text(
                "# Comment line\ncoverage/\n.cache/\n*.gen.py\n!src/keep.gen.py\n"
                "benchmarks/results/*\n!benchmarks/results/.gitkeep\n",
                encoding="utf-8",
            )

            with mock.patch("subprocess.run", side_effect=AssertionError("Must never shell out to git")):
                resp = run_read(files=["."], mode="outline", repo=str(repo))
            self.assertEqual(resp["status"], "ok")
            paths = [it.split(" (", 1)[0] for it in resp["items"]]
            self.assertIn("src/main.py", paths)
            self.assertIn("src/keep.gen.py", paths)
            self.assertIn("benchmarks/results/.gitkeep", paths)
            self.assertNotIn("src/auto.gen.py", paths)
            self.assertNotIn("coverage/report.py", paths)
            self.assertNotIn(".cache/cached.py", paths)
            self.assertNotIn("benchmarks/results/run1.json", paths)

            # Case B: Non-git directory WITHOUT .gitignore works cleanly with 0 subprocess calls
            nongit = outer / "no_gi"
            (nongit / "pkg").mkdir(parents=True)
            (nongit / "pkg" / "app.py").write_text("def run():\n    return 1\n", encoding="utf-8")
            with mock.patch("subprocess.run", side_effect=AssertionError("Must never shell out to git")):
                r_ng = run_read(files=["."], mode="outline", repo=str(nongit))
            self.assertEqual(r_ng["status"], "ok")
            self.assertEqual([it.split(" (", 1)[0] for it in r_ng["items"]], ["pkg/app.py"])

            # Case C: Symlinked .gitignore pointing outside repo is ignored safely
            sym_repo = outer / "sym_gi"
            sym_repo.mkdir()
            (sym_repo / ".gitignore").symlink_to(outer / "outside_gi")
            (sym_repo / "app.py").write_text("def safe():\n    return 1\n", encoding="utf-8")
            r_sym = run_read(files=["."], mode="outline", repo=str(sym_repo))
            self.assertEqual(r_sym["status"], "ok")
            self.assertIn("app.py", [it.split(" (", 1)[0] for it in r_sym["items"]])

    def test_wire_cap_invariant_across_cap_sweep_25_40_60(self) -> None:
        for cap in (25, 40, 60):
            with mock.patch.object(glob_expand, "MAX_GLOB_FILES", cap):
                for spec in ("apprentice/", "tests/", "."):
                    clear_read_cache()
                    resp = dispatch_tool_call(
                        "apprentice_read",
                        {"files": [spec], "mode": "outline", "repo": str(REPO_ROOT)},
                    )
                    self.assertEqual(resp["status"], "ok")
                    wb = _wire_bytes(resp)
                    self.assertLessEqual(wb, MAX_DIR_OUTLINE_WIRE_BYTES, f"cap={cap} spec={spec} wire={wb}")
                    self.assertLessEqual(resp["expanded_files_count"], cap)


if __name__ == "__main__":
    unittest.main()
