"""Red-team security, containment, redaction, binary, and fail-closed installer tests."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

from apprentice.core.safety import (
    ContainmentError,
    is_binary_bytes,
    read_safe_text,
    redact_secrets,
    resolve_contained_path,
)
from scripts.install import OwnershipError, install_pi_extension, uninstall_pi_extension


class TestSafetyAndRedTeam(unittest.TestCase):
    def test_blocks_path_escape_and_symlinks(self) -> None:
        with tempfile.TemporaryDirectory() as outer, tempfile.TemporaryDirectory() as repo:
            outer_file = Path(outer) / "secret_note.txt"
            outer_file.write_text("outside", encoding="utf-8")
            repo_p = Path(repo)
            ok_file = repo_p / "src.py"
            ok_file.write_text("x = 1\n", encoding="utf-8")

            self.assertEqual(resolve_contained_path(repo_p, "src.py"), ok_file.resolve())
            with self.assertRaises(ContainmentError):
                resolve_contained_path(repo_p, "../outside.txt")
            with self.assertRaises(ContainmentError):
                resolve_contained_path(repo_p, str(outer_file))

            escape_link = repo_p / "escape.txt"
            try:
                escape_link.symlink_to(outer_file)
            except OSError:
                return
            with self.assertRaises(ContainmentError):
                resolve_contained_path(repo_p, "escape.txt")

    def test_blocks_sensitive_files_and_sensitive_symlinks(self) -> None:
        with tempfile.TemporaryDirectory() as repo:
            repo_p = Path(repo)
            for name in (".env", ".env.production", "private.pem", "server.key", "client_secret_123.json", "id_ed25519"):
                (repo_p / name).write_text("SECRET=1", encoding="utf-8")
                with self.assertRaises(ContainmentError, msg=f"Should block {name}"):
                    resolve_contained_path(repo_p, name)

            ssh_dir = repo_p / ".ssh"
            ssh_dir.mkdir()
            (ssh_dir / "config").write_text("Host *", encoding="utf-8")
            with self.assertRaises(ContainmentError):
                resolve_contained_path(repo_p, ".ssh/config")

            alias = repo_p / "harmless.txt"
            try:
                alias.symlink_to(repo_p / ".env")
            except OSError:
                return
            with self.assertRaises(ContainmentError):
                resolve_contained_path(repo_p, "harmless.txt")

    def test_redacts_secrets_and_preserves_clean_code(self) -> None:
        tok_openai = "sk-" + "live-" + "AbCdEf1234567890GhIjKlMn"
        tok_gh = "ghp_" + "1234567890abcdef1234567890"
        tok_aws = "AKIA" + "IOSFODNN7EXAMPLE"
        tok_bearer = "Bearer " + "eyJ" + "fakeTokenPayloadForRedTeam0123456"
        inline_pw = "pass" + "word" + " = 'supersecretvalue'"
        pem = (
            "-----" + "BEGIN RSA PRIVATE KEY" + "-----\n"
            + "MIIEowIBAAKCAQEA\n"
            + "-----" + "END RSA PRIVATE KEY" + "-----"
        )
        raw = f"a={tok_openai}\nb={tok_gh}\nc={tok_aws}\nAuthorization: {tok_bearer}\n{inline_pw}\n{pem}\n"
        clean, count = redact_secrets(raw)
        self.assertGreaterEqual(count, 6)
        for leak in (tok_openai, tok_gh, tok_aws, "supersecretvalue", "MIIEowIBAAKCAQEA"):
            self.assertNotIn(leak, clean)

        code = "def add(a: int, b: int) -> int:\n    return a + b\n"
        out, n = redact_secrets(code)
        self.assertEqual(out, code)
        self.assertEqual(n, 0)

    def test_binary_detection_and_size_cap(self) -> None:
        self.assertTrue(is_binary_bytes(b"\x89PNG\r\n\x1a\n\x00\x00\x00IHDR"))
        self.assertFalse(is_binary_bytes("Hello UTF-8 — αβγ 🚀\n".encode("utf-8")))
        with tempfile.TemporaryDirectory() as repo:
            p = Path(repo) / "blob.bin"
            p.write_bytes(b"\x00\x01\x02\x03" * 20)
            with self.assertRaises(ValueError):
                read_safe_text(repo, "blob.bin")

            big = Path(repo) / "big.txt"
            big.write_text("line\n" * 1000, encoding="utf-8")
            _, text, _ = read_safe_text(repo, "big.txt", max_bytes=200)
            self.assertIn("TRUNCATED", text)

    def test_installer_fail_closed_ownership_guards(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            # 1) Fresh copy install + re-install + uninstall
            target = base / "ext_apprentice"
            r1 = install_pi_extension(repo_root=repo_root, target_dir=target, mode="copy")
            self.assertTrue(r1["ok"])
            self.assertTrue((target / "index.ts").is_file())
            self.assertTrue((target / ".apprentice-managed.json").is_file())

            r2 = install_pi_extension(repo_root=repo_root, target_dir=target, mode="copy")
            self.assertEqual(r2["state"], "owned_dir")

            u1 = uninstall_pi_extension(repo_root=repo_root, target_dir=target)
            self.assertTrue(u1["removed"])
            self.assertFalse(target.exists())

            # 2) Foreign unmanaged directory must fail closed on install AND uninstall
            foreign = base / "foreign_ext"
            foreign.mkdir()
            (foreign / "index.ts").write_text("// user custom extension\n", encoding="utf-8")
            with self.assertRaises(OwnershipError):
                install_pi_extension(repo_root=repo_root, target_dir=foreign, mode="copy")
            with self.assertRaises(OwnershipError):
                uninstall_pi_extension(repo_root=repo_root, target_dir=foreign)
            self.assertTrue((foreign / "index.ts").is_file())

            # 3) Foreign symlink must fail closed
            other_dir = base / "other"
            other_dir.mkdir()
            foreign_link = base / "foreign_link"
            try:
                foreign_link.symlink_to(other_dir)
            except OSError:
                return
            with self.assertRaises(OwnershipError):
                install_pi_extension(repo_root=repo_root, target_dir=foreign_link, mode="symlink")


if __name__ == "__main__":
    unittest.main()
