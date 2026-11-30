"""Safety, cross-OS portability, and manifest-lifecycle tests for scripts/install.py & install.sh."""
from __future__ import annotations

import importlib.util
import json
import os
import shlex
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_installer():
    spec = importlib.util.spec_from_file_location("apprentice_installer", REPO_ROOT / "scripts" / "install.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["apprentice_installer"] = mod
    spec.loader.exec_module(mod)
    return mod


inst = _load_installer()


class TestInstallerSafetyAndPortability(unittest.TestCase):
    def test_refuses_catastrophic_and_foreign_targets(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td).resolve()
            fake_home = root / "home"
            fake_home.mkdir()
            fake_cwd = root / "cwd"
            fake_cwd.mkdir()

            # Foreign non-empty directory with valuable user data
            foreign = root / "my_important_files"
            foreign.mkdir()
            valuable = foreign / "precious.txt"
            valuable.write_text("DO NOT DELETE\n", encoding="utf-8")

            # Symlink target pointing at foreign directory
            sym_target = root / "sym_plugin"
            os.symlink(foreign, sym_target)

            dangerous = [
                Path("/"),
                fake_home,
                fake_cwd,
                REPO_ROOT,
                REPO_ROOT.parent,
                Path(tempfile.gettempdir()),
                fake_home / ".gemini",
                fake_home / ".gemini" / "config" / "plugins",
                fake_home / ".claude",
                fake_home / ".cursor",
                foreign,
                sym_target,
            ]
            for bad in dangerous:
                with self.subTest(target=str(bad)):
                    with self.assertRaises(inst.InstallSafetyError):
                        inst.install_bundle(
                            "antigravity", bad, repo_root=REPO_ROOT, home=fake_home, cwd=fake_cwd
                        )

            # Prove foreign data was completely untouched
            self.assertTrue(valuable.is_file())
            self.assertEqual(valuable.read_text(encoding="utf-8"), "DO NOT DELETE\n")

    def test_spaces_quotes_and_bom_free_json_posix_and_windows(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td).resolve()
            fake_repo = root / "Jane's Projects" / "Apprentice Copy"
            (fake_repo / "plugin" / "rules").mkdir(parents=True)
            (fake_repo / "plugin" / "skills" / "apprentice").mkdir(parents=True)
            for rel in (
                "plugin/plugin.json",
                "plugin/mcp_config.json.template",
                "plugin/hooks.json.template",
                "plugin/claude_hooks.json.template",
                "plugin/rules/AGENTS.md",
                "plugin/skills/apprentice/SKILL.md",
            ):
                (fake_repo / rel).write_bytes((REPO_ROOT / rel).read_bytes())

            # POSIX bundle with spaces & single quote in paths
            posix_dst = root / "dst_posix"
            inst.install_bundle(
                "antigravity",
                posix_dst,
                repo_root=fake_repo,
                python_bin="/opt/My Python/bin/python3",
                target_os="posix",
            )
            for jf in ("mcp_config.json", "hooks.json", "plugin.json", ".apprentice-manifest.json"):
                raw = (posix_dst / jf).read_bytes()
                self.assertFalse(raw.startswith(b"\xef\xbb\xbf"), f"Unexpected UTF-8 BOM in {jf}")
                json.loads(raw.decode("utf-8"))

            hooks_posix = json.loads((posix_dst / "hooks.json").read_text(encoding="utf-8"))
            cmd_posix = hooks_posix["apprentice-guard"]["PreInvocation"][0]["command"]
            toks = shlex.split(cmd_posix)
            self.assertEqual(toks[0], "env")
            self.assertEqual(toks[1], f"PYTHONPATH={fake_repo.resolve().as_posix()}")
            self.assertEqual(toks[2], "/opt/My Python/bin/python3")

            # Windows bundle with spaces & single quote in paths
            win_dst = root / "dst_win"
            inst.install_bundle(
                "claude",
                win_dst,
                repo_root=fake_repo,
                python_bin=r"C:\Program Files\Python312\python.exe",
                target_os="windows",
            )
            hooks_win_raw = (win_dst / "hooks.json").read_bytes()
            self.assertFalse(hooks_win_raw.startswith(b"\xef\xbb\xbf"))
            hooks_win = json.loads(hooks_win_raw.decode("utf-8"))
            cmd_win = hooks_win["hooks"]["UserPromptSubmit"][0]["hooks"][0]["command"]
            self.assertTrue(cmd_win.startswith('"C:/Program Files/Python312/python.exe" -B -c '))
            self.assertIn(r"\'s Projects", cmd_win)

    def test_inode_preserved_dry_run_and_manifest_uninstall(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td).resolve()
            dst = root / "plugin_apprentice"

            # Dry run leaves disk untouched
            dr = inst.install_bundle("cursor", dst, dry_run=True)
            self.assertEqual(dr["status"], "dry_run")
            self.assertFalse(dst.exists())

            # Real install + idempotent re-sync + stale cleanup preserving inode
            r1 = inst.install_bundle("antigravity", dst)
            self.assertEqual(r1["status"], "installed")
            self.assertTrue((dst / ".apprentice-manifest.json").is_file())
            ino_before = dst.stat().st_ino

            r_sync = inst.install_bundle("antigravity", dst)
            self.assertEqual(r_sync["status"], "in_sync")

            stale = dst / "obsolete_old.txt"
            stale.write_text("stale\n", encoding="utf-8")
            r2 = inst.install_bundle("antigravity", dst)
            self.assertEqual(r2["status"], "installed")
            self.assertEqual(dst.stat().st_ino, ino_before)
            self.assertFalse(stale.exists())

            # Uninstall preserves non-manifest user file if added later, or removes dir when clean
            u1 = inst.uninstall_bundle(dst)
            self.assertEqual(u1["status"], "uninstalled")
            self.assertFalse(dst.exists())

    def test_cli_rejects_unknown_flags_and_all_with_target(self) -> None:
        if os.name != "posix":
            return
        with tempfile.TemporaryDirectory() as td:
            p1 = subprocess.run(
                ["bash", str(REPO_ROOT / "install.sh"), "--bogus-flag", td],
                capture_output=True, text=True, check=False,
            )
            self.assertNotEqual(p1.returncode, 0)
            p2 = subprocess.run(
                ["bash", str(REPO_ROOT / "install.sh"), "--client", "all", str(Path(td) / "x")],
                capture_output=True, text=True, check=False,
            )
            self.assertNotEqual(p2.returncode, 0)

    def test_runtime_cross_os_hardening_guards(self) -> None:
        from apprentice.draft_engine import validate_draft_inputs
        from apprentice.grounding import _populate_smoke_mirror, _scrubbed_smoke_env
        from apprentice.hook import RAW_LOOPBACK_INFERENCE_RE, _is_exempt_read
        from apprentice.safety import SafetyFirewallError
        from apprentice.validators import _clean_env, _parse_test_focus

        with tempfile.TemporaryDirectory() as td:
            root = Path(td).resolve()
            repo = root / "repo"
            (repo / ".git").mkdir(parents=True)
            (repo / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
            (repo / ".env").write_text("SECRET=123\n", encoding="utf-8")
            (repo / "app.py").write_text("X = 1\n", encoding="utf-8")
            staged = root / "new_test.py"
            staged.write_text("import app\n", encoding="utf-8")
            mroot = root / "mirror"
            mroot.mkdir()
            mir = _populate_smoke_mirror(repo, mroot, "new_test.py", staged)
            self.assertIsNotNone(mir)
            self.assertFalse((mroot / ".git").exists())
            self.assertFalse((mroot / ".env").exists())
            self.assertTrue((mroot / "app.py").is_symlink())

            with self.assertRaises(SafetyFirewallError):
                validate_draft_inputs(
                    target_file=".GIT/hooks/pre-commit", prompt="x", context_files=[], repo_root=repo, staging_dir=None
                )

            smoke_env = _scrubbed_smoke_env(root, repo)
            self.assertEqual(smoke_env["USERPROFILE"], str(root))

            prev_up = os.environ.get("USERPROFILE")
            try:
                os.environ["USERPROFILE"] = str(root)
                cenv = _clean_env(repo)
                self.assertEqual(cenv["USERPROFILE"], str(root))
            finally:
                if prev_up is None:
                    os.environ.pop("USERPROFILE", None)
                else:
                    os.environ["USERPROFILE"] = prev_up

            _, argv_bad, err_bad = _parse_test_focus(repo, "tests:pytest -k=foo;rm")
            self.assertIsNone(argv_bad)
            self.assertIsNotNone(err_bad)

        self.assertIsNotNone(RAW_LOOPBACK_INFERENCE_RE.search("Invoke-RestMethod http://127.0.0.1:1234/v1/models"))
        self.assertIsNotNone(RAW_LOOPBACK_INFERENCE_RE.search("iwr http://localhost:11434/api/ps"))
        self.assertTrue(_is_exempt_read(r"D:\Workspace\.Cache\Apprentice\staging\a.py"))


if __name__ == "__main__":
    unittest.main()
