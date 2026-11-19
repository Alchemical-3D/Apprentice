"""Safety firewall & fault-injection tests for Apprentice v3.0."""
from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path

from apprentice.safety import (
    SafetyFirewallError,
    inspect_path_security,
    parse_context_spec,
    resolve_context_items,
    resolve_staging_dir,
    validate_loopback_url,
)


class TestSafetyFirewalls(unittest.TestCase):
    def test_loopback_urls(self) -> None:
        self.assertEqual(validate_loopback_url("http://127.0.0.1:1234/v1/"), "http://127.0.0.1:1234/v1")
        self.assertEqual(validate_loopback_url("http://localhost:11434/v1"), "http://localhost:11434/v1")
        self.assertEqual(validate_loopback_url("http://[::1]:8080/v1"), "http://[::1]:8080/v1")
        for bad in (
            "https://127.0.0.1:1234/v1",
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
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            (repo / ".apprentice.json").write_text(
                json.dumps({"forbidden_segments": ["client_alpha_vault"]}), encoding="utf-8"
            )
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
            os.symlink(outside, link)

            with self.assertRaises(SafetyFirewallError):
                resolve_context_items([str(outside)], repo_root=repo)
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


if __name__ == "__main__":
    unittest.main()
