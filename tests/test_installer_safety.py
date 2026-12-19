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

from tests._test_compat import make_dir_link, unlink_dir_link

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

            # Symlink/junction target pointing at foreign directory
            sym_target = root / "sym_plugin"
            has_sym = make_dir_link(foreign, sym_target, add_cleanup=self.addCleanup)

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
                *([sym_target] if has_sym else []),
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
        from apprentice.draft_validation import populate_smoke_mirror as _populate_smoke_mirror, scrubbed_smoke_env as _scrubbed_smoke_env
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
            self.assertTrue((mroot / "app.py").is_file())
            if os.name == "posix":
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

    def test_inspect_and_sync_installed_multi_client_and_archive_migration(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td).resolve()
            fake_home = root / "home"
            fake_cwd = root / "cwd"
            fake_home.mkdir()
            fake_cwd.mkdir()

            # Sentinel user-owned config that must NEVER be touched
            user_cfg_dir = fake_home / ".config" / "apprentice"
            user_cfg_dir.mkdir(parents=True)
            validators_p = user_cfg_dir / "validators.json"
            validators_p.write_text('{"custom": ["echo", "ok"]}\n', encoding="utf-8")
            val_before = validators_p.read_bytes()

            def _make_archive_repo(path: Path, ver: str) -> None:
                (path / "plugin" / "rules").mkdir(parents=True)
                (path / "plugin" / "skills" / "apprentice").mkdir(parents=True)
                for rel in (
                    "plugin/mcp_config.json.template",
                    "plugin/hooks.json.template",
                    "plugin/claude_hooks.json.template",
                    "plugin/rules/AGENTS.md",
                    "plugin/skills/apprentice/SKILL.md",
                ):
                    (path / rel).write_bytes((REPO_ROOT / rel).read_bytes())
                pj = json.loads((REPO_ROOT / "plugin" / "plugin.json").read_text(encoding="utf-8"))
                pj["version"] = ver
                (path / "plugin" / "plugin.json").write_text(json.dumps(pj, indent=2) + "\n", encoding="utf-8")

            repo_v1 = root / "Apprentice-r1.0.1"
            repo_v2 = root / "Apprentice-r1.0.2"
            _make_archive_repo(repo_v1, "1.0.1")
            _make_archive_repo(repo_v2, "1.0.2")

            # Empty home -> inspect finds 0 clients, sync_installed fails closed
            empty_info = inst.inspect_installs(repo_root=repo_v1, home=fake_home, cwd=fake_cwd)
            self.assertEqual(empty_info["install_method"], "archive")
            self.assertEqual(empty_info["installed_clients"], [])
            empty_sync = inst.sync_installed_bundles(repo_root=repo_v1, home=fake_home, cwd=fake_cwd)
            self.assertEqual(empty_sync["status"], "no_installed_clients")

            # Install antigravity + claude from v1
            ag_dst = fake_home / ".gemini" / "config" / "plugins" / "apprentice"
            cl_dst = fake_home / ".claude" / "apprentice"
            inst.install_bundle("antigravity", ag_dst, repo_root=repo_v1, home=fake_home, cwd=fake_cwd)
            inst.install_bundle("claude", cl_dst, repo_root=repo_v1, home=fake_home, cwd=fake_cwd)

            # Inspect from v2 shows both clients out of sync (read-only)
            info_v2 = inst.inspect_installs(repo_root=repo_v2, home=fake_home, cwd=fake_cwd)
            self.assertEqual(info_v2["repo_version"], "1.0.2")
            self.assertEqual([c["client"] for c in info_v2["installed_clients"]], ["antigravity", "claude"])
            self.assertTrue(all(c["installed_version"] == "1.0.1" for c in info_v2["installed_clients"]))
            self.assertTrue(all(not c["in_sync"] for c in info_v2["installed_clients"]))

            # Dry-run sync leaves v1 on disk untouched
            dr = inst.sync_installed_bundles(repo_root=repo_v2, dry_run=True, home=fake_home, cwd=fake_cwd)
            self.assertEqual(dr["status"], "dry_run")
            self.assertEqual(len(dr["results"]), 2)
            self.assertEqual(json.loads((ag_dst / "plugin.json").read_text(encoding="utf-8"))["version"], "1.0.1")

            # Live sync atomically repoints BOTH clients to v2
            synced = inst.sync_installed_bundles(repo_root=repo_v2, dry_run=False, home=fake_home, cwd=fake_cwd)
            self.assertEqual(synced["status"], "synced")
            self.assertEqual(len(synced["results"]), 2)
            for dst in (ag_dst, cl_dst):
                self.assertEqual(json.loads((dst / "plugin.json").read_text(encoding="utf-8"))["version"], "1.0.2")
                mcp = json.loads((dst / "mcp_config.json").read_text(encoding="utf-8"))
                self.assertEqual(mcp["mcpServers"]["sidecar"]["env"]["PYTHONPATH"], repo_v2.resolve().as_posix())

            # Inspect from v2 now shows both in_sync=True, bundle_digest present, sync_diff empty, and validators.json is untouched
            info_after = inst.inspect_installs(repo_root=repo_v2, home=fake_home, cwd=fake_cwd)
            self.assertTrue(all(c["in_sync"] for c in info_after["installed_clients"]))
            self.assertTrue(all(c["sync_diff"] == [] and c["installed_bundle_digest"] == c["repo_bundle_digest"] for c in info_after["installed_clients"]))

            # Microsoft Store Python alias stub MUST be rejected fail-closed
            stub_py = str(root / "AppData" / "Local" / "Microsoft" / "WindowsApps" / "python3.exe")
            with self.assertRaises(inst.InstallSafetyError):
                inst.build_bundle("antigravity", repo_root=repo_v2, python_bin=stub_py, target_os="windows")
            self.assertEqual(validators_p.read_bytes(), val_before)

            # CLI rejects conflicting flags
            self.assertEqual(inst.main(["--inspect", "--uninstall"]), 2)
            self.assertEqual(inst.main(["--inspect", "--sync-installed"]), 2)
            self.assertEqual(inst.main(["--sync-installed", str(root / "custom")]), 2)

    def test_single_source_version_from_plugin_json(self) -> None:
        import shutil
        import apprentice

        pj_ver = json.loads((REPO_ROOT / "plugin" / "plugin.json").read_text(encoding="utf-8"))["version"]
        self.assertEqual(apprentice.__version__, pj_ver)
        self.assertEqual(inst._read_repo_version(REPO_ROOT), pj_ver)

        with tempfile.TemporaryDirectory() as td:
            fake_repo = Path(td).resolve() / "Apprentice-custom"
            shutil.copytree(REPO_ROOT / "plugin", fake_repo / "plugin")
            pj_path = fake_repo / "plugin" / "plugin.json"
            pj = json.loads(pj_path.read_text(encoding="utf-8"))
            pj["version"] = "9.8.7"
            pj_path.write_text(json.dumps(pj, indent=2) + "\n", encoding="utf-8")

            self.assertEqual(inst._read_repo_version(fake_repo), "9.8.7")
            bundle = inst.build_bundle("cursor", repo_root=fake_repo, python_bin="/usr/bin/python3", target_os="posix")
            self.assertIn("Apprentice r9.8.7", bundle["rules/apprentice.mdc"].decode("utf-8"))
            self.assertEqual(json.loads(bundle[inst.MANIFEST_NAME].decode("utf-8"))["version"], "9.8.7")

    def test_probe_repo_git_reports_exact_git_tag(self) -> None:
        import subprocess

        with tempfile.TemporaryDirectory() as td:
            root = Path(td).resolve()
            # Archive dir without .git reports archive + git_tag=None
            arch_dir = root / "archive_copy"
            arch_dir.mkdir()
            arch_info = inst._probe_repo_git(arch_dir)
            self.assertEqual(arch_info["install_method"], "archive")
            self.assertIsNone(arch_info["git_tag"])

            # Git repo checked out to exact tag reports git_tag cleanly even in detached HEAD
            repo = root / "tagged_repo"
            repo.mkdir()
            env = {
                **os.environ,
                "GIT_AUTHOR_NAME": "Test",
                "GIT_AUTHOR_EMAIL": "test@example.com",
                "GIT_COMMITTER_NAME": "Test",
                "GIT_COMMITTER_EMAIL": "test@example.com",
            }
            subprocess.run(["git", "-C", str(repo), "init", "-q"], check=True, env=env)
            (repo / "README.md").write_text("hello\n", encoding="utf-8")
            subprocess.run(["git", "-C", str(repo), "add", "README.md"], check=True, env=env)
            subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", "init"], check=True, env=env)
            untagged = inst._probe_repo_git(repo)
            self.assertEqual(untagged["install_method"], "git")
            self.assertIsNone(untagged["git_tag"])

            subprocess.run(["git", "-C", str(repo), "tag", "r9.9.9"], check=True, env=env)
            subprocess.run(["git", "-C", str(repo), "checkout", "-q", "r9.9.9"], check=True, env=env)
            tagged = inst._probe_repo_git(repo)
            self.assertEqual(tagged["install_method"], "git")
            self.assertEqual(tagged["git_branch"], "HEAD")
            self.assertEqual(tagged["git_tag"], "r9.9.9")


if __name__ == "__main__":
    unittest.main()
