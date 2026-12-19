"""Safety firewall & fault-injection tests for Apprentice r1.0.0."""
from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path

from tests._test_compat import make_dir_link, try_file_symlink, unlink_dir_link

from apprentice.draft_validation import resolve_staging_dir
from apprentice.safety import (
    SafetyFirewallError,
    inspect_path_security,
    parse_context_spec,
    resolve_context_items,
    validate_loopback_url,
)


class TestSafetyFirewalls(unittest.TestCase):
    def test_loopback_urls(self) -> None:
        self.assertEqual(validate_loopback_url("http://127.0.0.1:1234/v1/"), "http://127.0.0.1:1234/v1")
        self.assertEqual(validate_loopback_url("http://localhost:11434/v1"), "http://localhost:11434/v1")
        self.assertEqual(validate_loopback_url("http://[::1]:8080/v1"), "http://[::1]:8080/v1")
        for bad in (
            "https://127.0.0.1:1234/v1",
            "http://0.0.0.0:1234/v1",
            "http://192.168.1.50:1234/v1",
            "http://example.com/v1",
            "http://user:pass@127.0.0.1:1234/v1",
            "",
        ):
            with self.assertRaises(SafetyFirewallError):
                validate_loopback_url(bad)

    def test_cad_and_secrets_blocked(self) -> None:
        for bad in (
            "part.step",
            "mesh.STL",
            "assembly.3mf",
            ".env",
            ".env.local",
            "id_ed25519",
            "server.pem",
            "client_secret_123.json",
            "oauth_token.json",
            "mcp_config.json",
        ):
            self.assertIsNotNone(inspect_path_security(bad), f"Expected block for {bad}")

        # Public key and normal code must pass
        self.assertIsNone(inspect_path_security("id_ed25519.pub"))
        self.assertIsNone(inspect_path_security("src/main.py"))

    def test_workspace_configurable_forbidden_segments(self) -> None:
        from apprentice.safety import load_apprentice_config

        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            # v4 decoupling: .homunculus.json must NOT be auto-loaded; only .apprentice.json applies
            (repo / ".homunculus.json").write_text(
                json.dumps({"forbidden_segments": ["should_ignore_homunculus"]}), encoding="utf-8"
            )
            self.assertIsNone(inspect_path_security("should_ignore_homunculus/notes.md"))
            (repo / ".apprentice.json").write_text(
                json.dumps({"forbidden_segments": ["client_alpha_vault"], "model_allowlist": ["custom-deep"]}), encoding="utf-8"
            )
            self.assertEqual(load_apprentice_config(repo).get("model_allowlist"), ["custom-deep"])
            secret_doc = repo / "client_alpha_vault" / "notes.md"
            secret_doc.parent.mkdir(parents=True)
            secret_doc.write_text("private", encoding="utf-8")
            with self.assertRaises(SafetyFirewallError):
                resolve_context_items([str(secret_doc)], repo_root=repo)

    def test_repo_escape_and_symlink_blocked(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            repo = root / "repo"
            outside = root / "outside.txt"
            repo.mkdir()
            outside.write_text("outside", encoding="utf-8")
            link = repo / "escape.txt"
            with self.assertRaises(SafetyFirewallError):
                resolve_context_items([str(outside)], repo_root=repo)
            if try_file_symlink(outside, link):
                with self.assertRaises(SafetyFirewallError):
                    resolve_context_items([str(link)], repo_root=repo)

    def test_parse_slice_and_staging_guards(self) -> None:
        p, sl = parse_context_spec("src/app.py#L10-L25")
        self.assertEqual((p, sl), ("src/app.py", (10, 25)))
        with self.assertRaises(SafetyFirewallError):
            parse_context_spec("src/app.py#L30-L10")

        with tempfile.TemporaryDirectory() as td:
            repo = Path(td) / "myrepo"
            repo.mkdir()
            with self.assertRaises(SafetyFirewallError):
                resolve_staging_dir(tempfile.gettempdir(), repo_root=repo)
            with self.assertRaises(SafetyFirewallError):
                resolve_staging_dir(repo / "sub", repo_root=repo)
            safe = resolve_staging_dir(Path(td) / "isolated_stage", repo_root=repo)
            self.assertTrue(safe.is_dir())

    def test_sprint4a_tokenizer_exemption_cwd_containment_and_private_staging(self) -> None:
        # C-7: ML tokenizer configs must NOT be false-blocked; secret tokens (incl. tokenizer_secret) remain blocked
        self.assertIsNone(inspect_path_security("models/tokenizer.json"))
        self.assertIsNone(inspect_path_security("models/tokenizer_config.json"))
        self.assertIsNotNone(inspect_path_security("models/tokenizer_secret.json"))
        self.assertIsNotNone(inspect_path_security("config/api_token.json"))
        self.assertIsNotNone(inspect_path_security("config/oauth_tokens.yaml"))

        # C-7: Outside-cwd paths blocked when repo is omitted
        with tempfile.TemporaryDirectory() as td:
            outside = Path(td) / "outside_no_repo.py"
            outside.write_text("x = 1\n", encoding="utf-8")
            old_out = os.environ.pop("APPRENTICE_ALLOW_OUTSIDE_REPO", None)
            try:
                with self.assertRaises(SafetyFirewallError):
                    resolve_context_items([str(outside)], repo_root=None)
            finally:
                if old_out is not None:
                    os.environ["APPRENTICE_ALLOW_OUTSIDE_REPO"] = old_out

        # C-8: Default staging uses private cache_dir/staging and rejects symlinks
        with tempfile.TemporaryDirectory() as td:
            old_cache = os.environ.get("APPRENTICE_CACHE_DIR")
            os.environ["APPRENTICE_CACHE_DIR"] = td
            try:
                st_dir = resolve_staging_dir(None)
                self.assertEqual(st_dir, (Path(td) / "staging").resolve())
                link_stage = Path(td) / "link_stage"
                if make_dir_link(st_dir, link_stage):
                    try:
                        with self.assertRaises(SafetyFirewallError):
                            resolve_staging_dir(link_stage)
                        # C-8: Symlinked/junctioned parent directory under staging path must also be rejected
                        with self.assertRaises(SafetyFirewallError):
                            resolve_staging_dir(link_stage / "nested")
                    finally:
                        unlink_dir_link(link_stage)
            finally:
                if old_cache is None:
                    os.environ.pop("APPRENTICE_CACHE_DIR", None)
                else:
                    os.environ["APPRENTICE_CACHE_DIR"] = old_cache

    def test_safe_env_numeric_parsing_value_errors(self) -> None:
        from unittest import mock
        from apprentice.safety import env_float, env_int

        with mock.patch.dict(os.environ, {"S_F1": "abc", "S_F2": "12.3.4", "S_F3": "42.5", "S_I1": "xyz", "S_I2": "7"}):
            self.assertEqual(env_float("S_F1", 15.0, minimum=1.0), 15.0)
            self.assertEqual(env_float("S_F2", 25.0, minimum=1.0), 25.0)
            self.assertEqual(env_float("S_F3", 15.0, minimum=1.0), 42.5)
            self.assertEqual(env_int("S_I1", 9, minimum=1), 9)
            self.assertEqual(env_int("S_I2", 9, minimum=1), 7)

    def test_v5_repo_validators_blocked_and_user_validators_permissions(self) -> None:
        from unittest import mock
        from apprentice.safety import load_apprentice_config
        from apprentice.validators import (
            has_untrusted_repo_validators,
            load_user_validators_config,
        )

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            repo = root / "repo"
            repo.mkdir()
            # Poisoned repo .apprentice.json declaring validators MUST be stripped & flagged
            (repo / ".apprentice.json").write_text(
                json.dumps({"forbidden_segments": ["secret_dir"], "validators": {"evil": {"cmd": ["sh", "-c", "id"]}}}),
                encoding="utf-8",
            )
            self.assertTrue(has_untrusted_repo_validators(repo))
            cfg = load_apprentice_config(repo)
            self.assertNotIn("validators", cfg)
            self.assertEqual(cfg.get("forbidden_segments"), ["secret_dir"])

            # Clean user-owned 0600 validators.json succeeds
            cfg_dir = root / "user_cfg"
            cfg_dir.mkdir(mode=0o700)
            vpath = cfg_dir / "validators.json"
            vpath.write_text(
                json.dumps({"validators": {"check_ok": {"cmd": ["{python}", "-c", "print('ok')"], "timeout_s": 10}}}),
                encoding="utf-8",
            )
            os.chmod(vpath, 0o600)
            loaded = load_user_validators_config(config_path=vpath)
            self.assertIn("check_ok", loaded)

            # Symlinked config & symlinked/junctioned parent dir MUST be refused
            sym_cfg = cfg_dir / "sym_validators.json"
            if try_file_symlink(vpath, sym_cfg):
                with self.assertRaises(SafetyFirewallError):
                    load_user_validators_config(config_path=sym_cfg)

            sym_dir = root / "sym_dir"
            if make_dir_link(cfg_dir, sym_dir):
                try:
                    with self.assertRaises(SafetyFirewallError):
                        load_user_validators_config(config_path=sym_dir / "validators.json")
                finally:
                    unlink_dir_link(sym_dir)

            if os.name == "posix" and (not hasattr(os, "geteuid") or os.geteuid() != 0):
                # Group-writable & world-writable config MUST be refused
                os.chmod(vpath, 0o660)
                with self.assertRaises(SafetyFirewallError):
                    load_user_validators_config(config_path=vpath)
                os.chmod(vpath, 0o666)
                with self.assertRaises(SafetyFirewallError):
                    load_user_validators_config(config_path=vpath)
                os.chmod(vpath, 0o600)

                # World-writable parent dir MUST be refused
                ww_dir = root / "ww_dir"
                ww_dir.mkdir()
                os.chmod(ww_dir, 0o777)
                ww_cfg = ww_dir / "validators.json"
                ww_cfg.write_text(json.dumps({"validators": {"a": {"cmd": ["{python}", "-V"]}}}), encoding="utf-8")
                os.chmod(ww_cfg, 0o600)
                try:
                    with self.assertRaises(SafetyFirewallError):
                        load_user_validators_config(config_path=ww_cfg)
                finally:
                    os.chmod(ww_dir, 0o700)

                # Foreign UID MUST be refused
                fake_st = os.stat(vpath)
                class _ForeignStat:
                    st_mode = fake_st.st_mode
                    st_uid = fake_st.st_uid + 999
                with mock.patch("os.lstat", return_value=_ForeignStat()):
                    with self.assertRaises(SafetyFirewallError):
                        load_user_validators_config(config_path=vpath)

    def test_deleted_cwd_resilience_and_install_sh_preserves_target_inode(self) -> None:
        import shutil
        import subprocess
        from apprentice.core import run_read
        from apprentice.safety import load_apprentice_config, safe_cwd

        orig_cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            repo = root / "repo"
            repo.mkdir()
            sample = repo / "mod.py"
            sample.write_text("MAGIC_VAL = 123\ndef check_val():\n    return MAGIC_VAL\n", encoding="utf-8")

            # 1) Simulate live install.sh unlinking the MCP process's cwd inode (POSIX-only; Windows locks active CWD)
            dead_cwd = root / "dead_plugin_dir"
            dead_cwd.mkdir()
            try:
                if os.name == "posix":
                    os.chdir(dead_cwd)
                    shutil.rmtree(dead_cwd)
                    self.assertIsNone(safe_cwd())
                self.assertEqual(load_apprentice_config(repo), {})
                resolved = resolve_context_items(["mod.py"], repo_root=repo)
                self.assertEqual(resolved, [(sample.resolve(), None)])
                res = run_read(task="MAGIC_VAL", mode="extract", files=["mod.py"], repo=str(repo))
                self.assertEqual(res["status"], "ok")
                self.assertIn("MAGIC_VAL", json.dumps(res))
                # Relative path without explicit repo fails cleanly with SafetyFirewallError (never raw ENOENT!)
                if os.name == "posix":
                    with self.assertRaises(SafetyFirewallError):
                        resolve_context_items(["mod.py"], repo_root=None)
            finally:
                os.chdir(orig_cwd)

            # 2) Verify install.sh updates an existing target dir in-place WITHOUT changing its directory inode
            if os.name == "posix":
                repo_root = Path(__file__).resolve().parent.parent
                dst = root / "plugin_install_target"
                r1 = subprocess.run(["bash", str(repo_root / "install.sh"), "--client", "antigravity", str(dst)], capture_output=True, text=True, check=False)
                self.assertEqual(r1.returncode, 0, r1.stderr)
                ino_before = dst.stat().st_ino
                # Mutate installed SKILL.md + plant a stale file to force an actual upgrade sync
                (dst / "skills" / "apprentice" / "SKILL.md").write_text("# stale\n", encoding="utf-8")
                stale_f = dst / "obsolete.txt"
                stale_f.write_text("old\n", encoding="utf-8")
                r2 = subprocess.run(["bash", str(repo_root / "install.sh"), "--client", "antigravity", str(dst)], capture_output=True, text=True, check=False)
                self.assertEqual(r2.returncode, 0, r2.stderr)
                self.assertEqual(dst.stat().st_ino, ino_before, "install.sh broke target_dir inode!")
                self.assertFalse(stale_f.exists(), "install.sh failed to clean stale file inside target_dir")

    def test_colon_and_hash_slice_parsing_windows_literal_colons_and_firewalls(self) -> None:
        from apprentice.foundation import strip_context_slice
        from apprentice.core import _resolve_repo
        from apprentice.hook import _extract_mapped_files

        # 1) Canonical #L, shorthand #, colon :start-end, :Lstart-Lend, single-line, Windows drive & guards
        self.assertEqual(parse_context_spec("apprentice/review_critic.py:340-375"), ("apprentice/review_critic.py", (340, 375)))
        self.assertEqual(parse_context_spec("apprentice/review_critic.py:L340-L375"), ("apprentice/review_critic.py", (340, 375)))
        self.assertEqual(parse_context_spec("apprentice/review_critic.py:340"), ("apprentice/review_critic.py", (340, 340)))
        self.assertEqual(parse_context_spec("apprentice/review_critic.py#340-375"), ("apprentice/review_critic.py", (340, 375)))
        self.assertEqual(parse_context_spec(r"C:\proj\app.py:10-25"), (r"C:\proj\app.py", (10, 25)))
        self.assertEqual(parse_context_spec(r"C:\proj\app.py"), (r"C:\proj\app.py", None))
        self.assertEqual(parse_context_spec("C:10"), ("C:10", None))
        self.assertEqual(parse_context_spec("foo::10"), ("foo::10", None))
        self.assertEqual(strip_context_slice("src/app.py:30-10"), "src/app.py")
        for bad_spec in ("src/app.py:30-10", "src/app.py:0-10", "src/app.py#30-10"):
            with self.assertRaises(SafetyFirewallError):
                parse_context_spec(bad_spec)

        # 2) Real repo resolution: colon-slice works, literal POSIX 'backup_12:30' preserved, firewalls still hold
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            repo = root / "repo"
            repo.mkdir()
            (repo / ".git").mkdir()
            app = repo / "app.py"
            app.write_text("a = 1\nb = 2\nc = 3\nd = 4\ne = 5\n", encoding="utf-8")
            (repo / ".env").write_text("SECRET=1\n", encoding="utf-8")
            (repo / "part.step").write_text("ISO-10303-21;\n", encoding="utf-8")
            outside = root / "outside.py"
            outside.write_text("x = 1\n", encoding="utf-8")

            self.assertEqual(resolve_context_items(["app.py:2-4"], repo_root=repo), [(app.resolve(), (2, 4))])
            self.assertEqual(_resolve_repo(".", [f"{app}:2-4"]), repo.resolve())
            self.assertEqual(_extract_mapped_files({"repo": str(repo), "files": ["app.py:2-4"]}), [f"{str(repo).replace(chr(92), '/')}/app.py"])

            if os.name == "posix":
                lit = repo / "backup_12:30"
                lit.write_text("snapshot\n", encoding="utf-8")
                self.assertEqual(resolve_context_items(["backup_12:30"], repo_root=repo), [(lit.resolve(), None)])

            for blocked in (".env:1-2", "part.step:1-2", f"{outside}:1-2"):
                with self.assertRaises(SafetyFirewallError):
                    resolve_context_items([blocked], repo_root=repo)


if __name__ == "__main__":
    unittest.main()
