"""Stage 1 C08a tests: safe, bounded directory & glob expansion in 0-GPU apprentice_read."""
from __future__ import annotations

import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from apprentice.core import clear_read_cache, run_read
from apprentice.dir_extractors import MAX_DIR_EXTRACT_WIRE_BYTES, MAX_DIR_OUTLINE_WIRE_BYTES
from apprentice.mcp_stdio import dispatch_tool_call, get_tool_definitions
from apprentice.glob_expand import MAX_GLOB_FILES, expand_read_specs
from apprentice.safety import SafetyFirewallError, is_blocked_secret_path

REPO_ROOT = Path(__file__).resolve().parent.parent


from tests._test_compat import wire_bytes as _wire_bytes


class TestC08aDirGlobRead(unittest.TestCase):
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

    def test_apprentice_dir_outline_speed_wire_and_symbols(self) -> None:
        t0 = time.perf_counter()
        resp = dispatch_tool_call(
            "apprentice_read",
            {"files": ["apprentice/"], "mode": "outline", "repo": str(REPO_ROOT)},
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        wire_b = _wire_bytes(resp)

        total_pkg_py = sum(1 for p in (REPO_ROOT / "apprentice").rglob("*.py") if "__pycache__" not in p.parts)
        from apprentice.glob_expand import MAX_GLOB_FILES

        self.assertEqual(resp["status"], "ok")
        self.assertEqual(resp["mode"], "outline")
        self.assertEqual(resp["tier"], "0-GPU")
        self.assertEqual(resp["truncated_file_count"], max(0, total_pkg_py - MAX_GLOB_FILES))
        self.assertEqual(resp["expanded_files_count"], min(total_pkg_py, MAX_GLOB_FILES))
        self.assertLessEqual(wire_b, MAX_DIR_OUTLINE_WIRE_BYTES, f"wire_b={wire_b} > {MAX_DIR_OUTLINE_WIRE_BYTES}")
        self.assertLess(elapsed_ms, 30.0, f"outline took {elapsed_ms:.2f}ms (target < 30ms)")

        joined = "\n".join(resp["items"])
        self.assertIn("apprentice/core.py", joined)
        self.assertIn("run_read", joined)
        self.assertIn("apprentice/grounding.py", joined)
        self.assertNotIn("__pycache__", joined)
        self.assertNotIn(".pyc", joined)

        # Subpackage outline verifies nested tiers/ discovery cleanly under MAX_GLOB_FILES=40
        resp_tiers = dispatch_tool_call(
            "apprentice_read",
            {"files": ["apprentice/tiers/"], "mode": "outline", "repo": str(REPO_ROOT)},
        )
        self.assertEqual(resp_tiers["status"], "ok")
        self.assertIn("apprentice/tiers/tier_l.py", "\n".join(resp_tiers["items"]))

        # Deterministic sorted POSIX order
        paths = [it.split(" (", 1)[0] for it in resp["items"]]
        self.assertEqual(paths, sorted(paths))

    def test_apprentice_glob_extract_redact_secrets_exact_hits(self) -> None:
        resp = dispatch_tool_call(
            "apprentice_read",
            {
                "files": ["apprentice/*.py"],
                "mode": "extract",
                "task": "redact_secrets",
                "repo": str(REPO_ROOT),
            },
        )
        wire_b = _wire_bytes(resp)

        self.assertEqual(resp["status"], "ok")
        self.assertEqual(resp["mode"], "extract")
        self.assertEqual(resp["tier"], "0-GPU")
        self.assertLessEqual(wire_b, MAX_DIR_EXTRACT_WIRE_BYTES)
        top_py = sum(1 for p in (REPO_ROOT / "apprentice").glob("*.py"))
        self.assertGreater(resp["expanded_files_count"], 10)
        self.assertEqual(resp["truncated_file_count"], max(0, top_py - MAX_GLOB_FILES))

        blocks = resp.get("blocks") or []
        self.assertGreaterEqual(len(blocks), 5)
        block_files = {b["file"] for b in blocks}
        self.assertIn("apprentice/grounding.py", block_files)
        self.assertIn("apprentice/core.py", block_files)
        self.assertIn("apprentice/extractors.py", block_files)
        # Single '*' must NOT match nested apprentice/tiers/*.py
        self.assertFalse(any(f.startswith("apprentice/tiers/") for f in block_files))
        # Exact definition of redact_secrets present verbatim via narrowed glob
        resp_s = dispatch_tool_call(
            "apprentice_read",
            {"files": ["apprentice/s*.py"], "mode": "extract", "task": "redact_secrets", "repo": str(REPO_ROOT)},
        )
        self.assertTrue(any("def redact_secrets(" in b["text"] for b in (resp_s.get("blocks") or [])))

    def test_auto_mode_structural_query_routes_0gpu_without_gpu_calls(self) -> None:
        with mock.patch("apprentice.core.discover_backend", side_effect=AssertionError("GPU backend must not be called")):
            resp = run_read(
                files=["apprentice/"],
                mode="auto",
                task="list modules and entrypoints",
                repo=str(REPO_ROOT),
                gpu_allowed=True,
            )
        self.assertEqual(resp["status"], "ok")
        self.assertEqual(resp["mode"], "outline")
        self.assertEqual(resp["tier"], "0-GPU")
        self.assertEqual(resp["routed_from"], "auto")
        self.assertEqual(resp["route_reason"], "in:dir_glob_outline")
        self.assertEqual(resp["metrics"]["gpu_elapsed_s"], 0.0)
        self.assertLessEqual(_wire_bytes(resp), MAX_DIR_OUTLINE_WIRE_BYTES)

    def test_auto_mode_symbol_query_routes_0gpu_extract_without_gpu_calls(self) -> None:
        with mock.patch("apprentice.core.discover_backend", side_effect=AssertionError("GPU backend must not be called")):
            resp = run_read(
                files=["apprentice/*.py"],
                mode="auto",
                task="is_symlink_or_junction",
                repo=str(REPO_ROOT),
                gpu_allowed=True,
            )
        self.assertEqual(resp["status"], "ok")
        self.assertEqual(resp["mode"], "extract")
        self.assertEqual(resp["tier"], "0-GPU")
        self.assertEqual(resp["routed_from"], "auto")
        self.assertEqual(resp["route_reason"], "in:dir_glob_extract")
        self.assertEqual(resp["metrics"]["gpu_elapsed_s"], 0.0)
        self.assertTrue(any("def is_symlink_or_junction(" in b["text"] for b in (resp.get("blocks") or [])))

    def test_adversarial_traversal_symlinks_secrets_and_ignored_dirs(self) -> None:
        with tempfile.TemporaryDirectory() as outer_tmp:
            outer = Path(outer_tmp)
            outside_dir = outer / "outside"
            outside_dir.mkdir()
            outside_secret = outside_dir / "outside_secret.py"
            outside_secret.write_text("TOP_SECRET_MARKER = 'NEVER_READ_ME'\n", encoding="utf-8")

            repo = outer / "repo"
            repo.mkdir()
            (repo / "src").mkdir()
            (repo / "src" / "app.py").write_text("def greet(name):\n    return f'hi {name}'\n", encoding="utf-8")
            (repo / "src" / "helper.py").write_text("def helper_fn():\n    return 42\n", encoding="utf-8")

            # Secret files that must NEVER be listed or read
            syn_sk = "sk-" + "secret-value"
            (repo / ".env").write_text(f"API_KEY={syn_sk}\n", encoding="utf-8")
            (repo / ".env.local").write_text("DB_PASS=supersecret\n", encoding="utf-8")
            (repo / "secret.key").write_text("-----BEGIN " + "PRIVATE KEY-----\n", encoding="utf-8")
            (repo / "cert.pem").write_text("-----BEGIN CERTIFICATE-----\n", encoding="utf-8")
            (repo / "id_rsa").write_text("PRIVATE KEY\n", encoding="utf-8")
            (repo / "client_secret.json").write_text('{"client_' + 'secret": "xyz"}\n', encoding="utf-8")
            (repo / "src" / "client_secret_prod.json").write_text('{"token": "abc"}\n', encoding="utf-8")
            (repo / ".ssh").mkdir()
            (repo / ".ssh" / "config").write_text("Host prod\n", encoding="utf-8")

            # Ignored dirs & binaries/CAD files
            for ign in (".git", "__pycache__", "node_modules", ".venv", "dist", "build"):
                d = repo / ign
                d.mkdir()
                (d / "ignored.py").write_text("def should_not_appear():\n    pass\n", encoding="utf-8")
            (repo / "src" / "logo.png").write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00")
            (repo / "src" / "part.step").write_text("ISO-10303-21;\n", encoding="utf-8")
            (repo / "src" / "rawbin").write_bytes(b"\x7fELF\x00\x01\x02\x03")

            # Symlinks: out-of-repo file, out-of-repo dir, symlink named .env -> safe file, innocent.py -> .env
            (repo / "src" / "escape_file.py").symlink_to(outside_secret)
            (repo / "escape_dir").symlink_to(outside_dir)
            (repo / "src" / ".env.symlink").symlink_to(repo / "src" / "app.py")
            (repo / "src" / "innocent_alias.py").symlink_to(repo / ".env")

            # 1. Traversal patterns rejected
            for bad in ("../**", "..\\**", "src/../../outside/*.py", "../outside/", "/etc/*"):
                with self.assertRaises(SafetyFirewallError, msg=f"Expected rejection for {bad!r}"):
                    run_read(files=[bad], mode="outline", repo=str(repo))

            # 2. Explicit out-of-repo symlink dir / glob rejected
            for bad_sym in ("escape_dir/", "escape_dir", "escape_dir/*.py", "src/escape_*.py"):
                with self.assertRaises(SafetyFirewallError, msg=f"Expected rejection for {bad_sym!r}"):
                    run_read(files=[bad_sym], mode="outline", repo=str(repo))

            # 3. Direct forbidden dir rejected
            with self.assertRaises(SafetyFirewallError):
                run_read(files=[".ssh/"], mode="outline", repo=str(repo))

            # 4. Whole-repo outline lists ONLY safe text files (never secrets, binaries, ignored dirs, or escape symlinks)
            resp = run_read(files=["."], mode="outline", repo=str(repo))
            self.assertEqual(resp["status"], "ok")
            dump = json.dumps(resp)
            self.assertIn("src/app.py", dump)
            self.assertIn("src/helper.py", dump)
            for forbidden_tok in (
                ".env", "secret.key", "cert.pem", "id_rsa", "client_secret",
                "outside_secret", "escape_file", "escape_dir", "innocent_alias",
                "ignored.py", "logo.png", "part.step", "rawbin", "NEVER_READ_ME",
                syn_sk, "supersecret",
            ):
                self.assertNotIn(forbidden_tok, dump, f"Leaked {forbidden_tok!r} in outline!")

            # 5. Direct secret glob returns 0 files & never leaks names
            for secret_glob in (".env*", "*.key", "client_secret*.json", "**/*secret*"):
                s_resp = run_read(files=[secret_glob], mode="extract", task="API_KEY", repo=str(repo))
                self.assertEqual(s_resp["status"], "ok")
                self.assertEqual(s_resp["expanded_files_count"], 0)
                self.assertEqual(s_resp["items"], [])
                self.assertNotIn(syn_sk, json.dumps(s_resp))

            # 6. Helper check
            self.assertTrue(is_blocked_secret_path(repo / ".env"))
            self.assertTrue(is_blocked_secret_path(repo / "src" / "innocent_alias.py"))
            self.assertTrue(is_blocked_secret_path(repo / "src" / ".env.symlink"))
            self.assertFalse(is_blocked_secret_path(repo / "src" / "app.py"))

    def test_huge_500_file_dir_bounded_deterministically_under_100ms(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            big = repo / "big_pkg"
            big.mkdir()
            for i in range(500):
                (big / f"mod_{i:03d}.py").write_text(
                    f"def func_{i:03d}(x):\n    return x + {i}\n\nclass Cls_{i:03d}:\n    pass\n",
                    encoding="utf-8",
                )

            t0 = time.perf_counter()
            resp = dispatch_tool_call(
                "apprentice_read",
                {"files": ["big_pkg/"], "mode": "outline", "repo": str(repo)},
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            wire_b = _wire_bytes(resp)

            self.assertEqual(resp["status"], "ok")
            self.assertEqual(resp["expanded_files_count"], MAX_GLOB_FILES)
            self.assertEqual(resp["truncated_file_count"], 500 - MAX_GLOB_FILES)
            self.assertEqual(resp["coverage"], "partial")
            self.assertLess(elapsed_ms, 100.0, f"500-file outline took {elapsed_ms:.2f}ms (target < 100ms)")
            self.assertLessEqual(wire_b, MAX_DIR_OUTLINE_WIRE_BYTES, f"wire_b={wire_b} > {MAX_DIR_OUTLINE_WIRE_BYTES}")

            # Deterministic first 40 files in sorted POSIX order
            first_paths = [it.split(" (", 1)[0] for it in resp["items"]]
            self.assertEqual(first_paths[0], "big_pkg/mod_000.py")
            self.assertEqual(first_paths[-1], f"big_pkg/mod_{len(first_paths) - 1:03d}.py")
            self.assertEqual(first_paths, sorted(first_paths))

    def test_empty_dir_and_unmatched_glob_fail_safe(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            (repo / "empty_dir").mkdir()
            (repo / "secret_only").mkdir()
            (repo / "secret_only" / ".env").write_text("SECRET=1\n", encoding="utf-8")
            (repo / "secret_only" / "priv.key").write_text("KEY=2\n", encoding="utf-8")

            for mode in ("outline", "extract", "auto"):
                resp = run_read(files=["empty_dir/"], mode=mode, task="find something", repo=str(repo))
                self.assertEqual(resp["status"], "ok")
                self.assertEqual(resp["tier"], "0-GPU")
                self.assertEqual(resp["items"], [])
                self.assertEqual(resp["expanded_files_count"], 0)
                self.assertEqual(resp["truncated_file_count"], 0)

            sec_resp = run_read(files=["secret_only/"], mode="outline", repo=str(repo))
            self.assertEqual(sec_resp["status"], "ok")
            self.assertEqual(sec_resp["expanded_files_count"], 0)
            self.assertEqual(sec_resp["items"], [])
            self.assertNotIn(".env", json.dumps(sec_resp))
            self.assertNotIn("priv.key", json.dumps(sec_resp))

            miss_glob = run_read(files=["*.nonexistent_ext"], mode="extract", task="foo", repo=str(repo))
            self.assertEqual(miss_glob["status"], "ok")
            self.assertEqual(miss_glob["expanded_files_count"], 0)

            with self.assertRaises(SafetyFirewallError):
                run_read(files=["missing_dir/"], mode="outline", repo=str(repo))

    def test_windows_backslash_pattern_normalization(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            (repo / "pkg" / "sub").mkdir(parents=True)
            (repo / "pkg" / "a.py").write_text("def alpha():\n    return 1\n", encoding="utf-8")
            (repo / "pkg" / "sub" / "b.py").write_text("def beta():\n    return 2\n", encoding="utf-8")

            r1 = run_read(files=[r"pkg\*.py"], mode="outline", repo=str(repo))
            self.assertEqual(r1["expanded_files_count"], 1)
            self.assertTrue(any("pkg/a.py" in it for it in r1["items"]))
            self.assertFalse(any("pkg/sub/b.py" in it for it in r1["items"]))

            r2 = run_read(files=[r".\pkg\**\*.py"], mode="outline", repo=str(repo))
            self.assertEqual(r2["expanded_files_count"], 2)
            self.assertTrue(any("pkg/a.py" in it for it in r2["items"]))
            self.assertTrue(any("pkg/sub/b.py" in it for it in r2["items"]))

            r3 = run_read(files=[r"pkg\sub\\"], mode="outline", repo=str(repo))
            self.assertEqual(r3["expanded_files_count"], 1)
            self.assertTrue(any("pkg/sub/b.py" in it for it in r3["items"]))

    def test_tasks_fanout_with_dir_and_glob_0gpu(self) -> None:
        with mock.patch("apprentice.core.discover_backend", side_effect=AssertionError("GPU must not be called")):
            resp = run_read(
                tasks=[
                    {"files": ["apprentice/"], "mode": "auto", "task": "list modules and entrypoints"},
                    {"files": ["apprentice/*.py"], "mode": "extract", "task": "redact_secrets"},
                ],
                repo=str(REPO_ROOT),
                gpu_allowed=True,
            )
        self.assertEqual(resp["status"], "ok")
        self.assertEqual(resp["tier"], "0-GPU")
        self.assertEqual(resp["ok_count"], 2)
        self.assertEqual(resp["results"][0]["mode"], "outline")
        self.assertEqual(resp["results"][1]["mode"], "extract")

    def test_existing_exact_reads_and_mcp_surface_unchanged(self) -> None:
        # Single-file exact outline has zero dir/glob fields and preserves single `file` key
        r_single = run_read(files=["apprentice/safety.py"], mode="outline", repo=str(REPO_ROOT))
        self.assertEqual(r_single["status"], "ok")
        self.assertEqual(r_single["file"], "apprentice/safety.py")
        self.assertNotIn("expanded_files_count", r_single)
        self.assertNotIn("truncated_file_count", r_single)

        # Multi-file exact extract unchanged
        r_multi = run_read(
            files=["apprentice/safety.py", "apprentice/extractors.py"],
            mode="extract",
            task="detect_text_encoding",
            repo=str(REPO_ROOT),
        )
        self.assertEqual(r_multi["status"], "ok")
        self.assertNotIn("expanded_files_count", r_multi)
        self.assertTrue(any("def detect_text_encoding(" in b["text"] for b in (r_multi.get("blocks") or [])))

        # Empty files list still raises ValueError
        with self.assertRaises(ValueError):
            run_read(files=[], mode="outline", repo=str(REPO_ROOT))

        # Exact missing file still raises SafetyFirewallError
        with self.assertRaises(SafetyFirewallError):
            run_read(files=["apprentice/no_such_file.py"], mode="outline", repo=str(REPO_ROOT))

        # Zero new MCP tools or parameters
        w4_defs = get_tool_definitions("L")
        self.assertEqual(len(w4_defs), 4)
        self.assertLessEqual(sum(len((t["inputSchema"].get("properties") or {})) for t in w4_defs), 26)

        # Direct expand_read_specs check for exact file
        exp_exact = expand_read_specs(["apprentice/safety.py"], repo_root=REPO_ROOT)
        self.assertFalse(exp_exact["was_expanded"])


if __name__ == "__main__":
    unittest.main()
