"""Slice 1 Headless CLI contract tests + 7-vector Red-Team suite."""
from __future__ import annotations

import io
import json
import os
import stat
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

import apprentice.__main__ as main_mod
from apprentice.backends import ModelProfile
from apprentice.cli_headless import (
    EXIT_ERROR,
    EXIT_FINDINGS,
    EXIT_OK,
    classify_exit_code,
    format_cli_output,
    redact_payload,
    resolve_gpu_policy,
    validate_output_path,
    write_cli_output,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _mk_profile(state: str = "ONLINE_READY", vram_regime: str = "full_vram", tier: str = "L") -> ModelProfile:
    return ModelProfile(
        backend="llama.cpp",
        api_url="http://127.0.0.1:8080/v1",
        state=state,
        model_id="test-model",
        context_length=65536,
        tier=tier,
        is_thinking_model=False,
        pp_tok_s=1000.0,
        tg_tok_s=50.0,
        max_slots=2,
        allow_deep=True,
        vram_regime=vram_regime,
    )


class TestExitCodeContractRedTeam(unittest.TestCase):
    """Vector 1: Fail-open exit code audit across all commands and edge states."""

    def test_hard_error_and_unknown_statuses_never_return_zero(self) -> None:
        bad_statuses = (
            "error", "blocked", "timeout", "handoff_to_cloud", "async_required",
            "invalid", "unavailable", "offline", "rejected", "busy",
            "wave_disabled", "confirmation_required", "", "mystery_status",
        )
        for cmd in ("read", "review", "draft", "status", "calibrate", "lifecycle", "on"):
            for st in bad_statuses:
                rc = classify_exit_code(cmd, {"status": st})
                self.assertEqual(rc, EXIT_ERROR, f"{cmd} with status={st!r} must exit 2, got {rc}")
            self.assertEqual(classify_exit_code(cmd, None), EXIT_ERROR)
            self.assertEqual(classify_exit_code(cmd, ["not-a-dict"]), EXIT_ERROR)

    def test_review_findings_and_nested_failures_exit_one(self) -> None:
        self.assertEqual(classify_exit_code("review", {"status": "ok", "all_passed": True}), EXIT_OK)
        self.assertEqual(classify_exit_code("review", {"status": "ok", "all_passed": False}), EXIT_FINDINGS)
        self.assertEqual(classify_exit_code("review", {"status": "partial", "all_passed": True}), EXIT_FINDINGS)
        self.assertEqual(classify_exit_code("review", {"status": "ok", "cpu_checks": {"ok": False}}), EXIT_FINDINGS)
        self.assertEqual(classify_exit_code("review", {"status": "ok", "tests": {"ok": False}}), EXIT_FINDINGS)
        self.assertEqual(classify_exit_code("review", {"status": "ok", "validators": {"ok": False}}), EXIT_FINDINGS)

    def test_draft_and_read_partial_exit_one(self) -> None:
        self.assertEqual(classify_exit_code("draft", {"status": "ok", "smoke_ok": True, "promoted": True}), EXIT_OK)
        self.assertEqual(classify_exit_code("draft", {"status": "needs_review"}), EXIT_FINDINGS)
        self.assertEqual(classify_exit_code("draft", {"status": "ok", "smoke_ok": False}), EXIT_FINDINGS)
        self.assertEqual(classify_exit_code("draft", {"status": "ok", "promoted": False}), EXIT_FINDINGS)
        self.assertEqual(classify_exit_code("read", {"status": "ok"}), EXIT_OK)
        self.assertEqual(classify_exit_code("read", {"status": "partial"}), EXIT_FINDINGS)

    def test_status_check_and_require_gpu_matrix(self) -> None:
        ok_gpu = {"status": "ok", "profile": {"state": "ONLINE_READY", "vram_regime": "full_vram"}}
        degraded = {"status": "ok", "profile": {"state": "ONLINE_READY", "vram_regime": "degraded_offload"}}
        offline = {"status": "ok", "profile": {"state": "OFFLINE", "vram_regime": "full_vram"}}
        unloaded = {"status": "ok", "profile": {"state": "UNLOADED", "vram_regime": "full_vram"}}
        missing_prof = {"status": "ok"}

        self.assertEqual(classify_exit_code("status", offline, check_mode=True, require_gpu=False), EXIT_OK)
        self.assertEqual(classify_exit_code("status", ok_gpu, check_mode=True, require_gpu=True), EXIT_OK)
        for bad in (degraded, offline, unloaded, missing_prof):
            self.assertEqual(classify_exit_code("status", bad, check_mode=True, require_gpu=True), EXIT_ERROR)


class TestOutputPathAndSymlinkRedTeam(unittest.TestCase):
    """Vector 2: Symlink escape, forbidden dir, reserved filename, and atomic write checks."""

    def test_rejects_symlink_targets_and_symlink_ancestors(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            victim = base / "victim.txt"
            victim.write_text("DO_NOT_TOUCH\n", encoding="utf-8")

            # 1) Direct symlink to existing file
            sym_file = base / "link.md"
            sym_file.symlink_to(victim)
            ok, err = write_cli_output(str(sym_file), "hijack")
            self.assertFalse(ok)
            self.assertIn("symlink", (err or "").lower())
            self.assertEqual(victim.read_text(encoding="utf-8"), "DO_NOT_TOUCH\n")

            # 2) Dangling symlink target
            dangling = base / "dangling.md"
            dangling.symlink_to(base / "nonexistent_victim.txt")
            ok, err = write_cli_output(str(dangling), "hijack")
            self.assertFalse(ok)
            self.assertFalse((base / "nonexistent_victim.txt").exists())

            # 3) Symlink parent directory
            real_sub = base / "real_sub"
            real_sub.mkdir()
            sym_dir = base / "sym_sub"
            sym_dir.symlink_to(real_sub)
            ok, err = write_cli_output(str(sym_dir / "out.md"), "hijack")
            self.assertFalse(ok)
            self.assertIn("symlink", (err or "").lower())
            self.assertFalse((real_sub / "out.md").exists())

            # 4) Symlink grandparent directory
            nested = real_sub / "deep"
            nested.mkdir()
            ok, err = write_cli_output(str(sym_dir / "deep" / "out.md"), "hijack")
            self.assertFalse(ok)
            self.assertIn("symlink", (err or "").lower())
            self.assertFalse((nested / "out.md").exists())

    def test_rejects_directory_missing_parent_forbidden_dirs_and_reserved_names(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            self.assertFalse(write_cli_output(str(base), "x")[0])
            self.assertFalse(write_cli_output(str(base / "no_such_dir" / "out.md"), "x")[0])
            self.assertFalse(write_cli_output("", "x")[0])
            self.assertFalse(write_cli_output(str(base / "bad\x00name.md"), "x")[0])
            for bad_name in ("CON", "NUL", "COM1.txt", "lpt9.md"):
                self.assertFalse(validate_output_path(str(base / bad_name))[0])
            for forb in (".ssh", ".gnupg", ".aws", "credentials"):
                d = base / forb
                d.mkdir()
                self.assertFalse(write_cli_output(str(d / "out.md"), "x")[0])

    def test_atomic_write_permissions_and_cleanup(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "report.md"
            ok, err = write_cli_output(str(out), "hello world")
            self.assertTrue(ok, err)
            self.assertEqual(out.read_text(encoding="utf-8"), "hello world\n")
            if os.name == "posix":
                mode = stat.S_IMODE(out.stat().st_mode)
                self.assertEqual(mode, 0o600)
            leftovers = list(Path(td).glob(".apprentice_out_*.tmp"))
            self.assertEqual(leftovers, [])


class TestSecretRedactionRedTeam(unittest.TestCase):
    """Vector 3: Secret redaction parity across json, summary, markdown, and --output."""

    def test_all_formats_and_file_output_redact_secrets(self) -> None:
        fake_ghp = "ghp_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8"
        fake_aws = "AKIA" + "IOSFODNN7EXAMPLE"
        fake_uri = "https://admin:SuperSecretPass99@example.com/db"
        fake_pem = "-----BEGIN " + "RSA PRIVATE KEY-----\nMIIEpAIBAAKCAQEA12345\n-----END " + "RSA PRIVATE KEY-----"
        payload = {
            "status": "ok",
            "tier": "0-GPU",
            "summary": f"Found {fake_ghp} and {fake_aws}",
            "reason": f"Connected via {fake_uri}\n{fake_pem}",
        }

        for fmt in ("json", "summary", "markdown"):
            rendered = format_cli_output("read", payload, fmt=fmt, exit_code=EXIT_OK)
            for secret in (fake_ghp, fake_aws, "SuperSecretPass99", "MIIEpAIBAAKCAQEA12345"):
                self.assertNotIn(secret, rendered, f"Secret leaked in format={fmt}")
            if fmt == "json":
                parsed = json.loads(rendered)
                self.assertEqual(parsed["status"], "ok")

        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "safe.md"
            ok, err = write_cli_output(str(out), f"leak {fake_ghp} {fake_aws}")
            self.assertTrue(ok, err)
            txt = out.read_text(encoding="utf-8")
            self.assertNotIn(fake_ghp, txt)
            self.assertNotIn(fake_aws, txt)
            self.assertIn("[REDACTED:SECRET]", txt)


class TestGpuPolicyAndCliWiring(unittest.TestCase):
    """Vector 4 & 5: GPU policy matrix + CLI dispatch + zero-import hook regression."""

    def test_gpu_policy_off_auto_require(self) -> None:
        with mock.patch("apprentice.backends.discover_backend") as m_disc:
            self.assertEqual(resolve_gpu_policy("off"), (False, None))
            self.assertEqual(resolve_gpu_policy("auto"), (None, None))
            m_disc.assert_not_called()

        with mock.patch("apprentice.backends.discover_backend", return_value=_mk_profile("ONLINE_READY", "full_vram")):
            self.assertEqual(resolve_gpu_policy("require"), (True, None))

        for bad_prof in (
            _mk_profile("OFFLINE", "full_vram"),
            _mk_profile("UNLOADED", "full_vram"),
            _mk_profile("ONLINE_READY", "degraded_offload"),
        ):
            with mock.patch("apprentice.backends.discover_backend", return_value=bad_prof):
                allowed, err = resolve_gpu_policy("require")
                self.assertIsNone(allowed)
                self.assertIsNotNone(err)
                self.assertEqual(err["status"], "unavailable")

        # Non-loopback URL must fail closed cleanly (no raw traceback)
        allowed, err = resolve_gpu_policy("require", api_url="http://192.168.1.99:8080/v1")
        self.assertIsNone(allowed)
        self.assertEqual(err["status"], "error")

    def test_strict_exit_opt_in_and_env_var(self) -> None:
        buf = io.StringIO()
        with mock.patch("apprentice.__main__.run_read", return_value={"status": "wave_disabled"}), \
             redirect_stdout(buf):
            # Legacy plain CLI preserves rc=0
            self.assertEqual(main_mod.main(["read", "--file", "a.py"]), EXIT_OK)
            # Explicit --strict-exit enforces rc=2
            self.assertEqual(main_mod.main(["read", "--file", "a.py", "--strict-exit"]), EXIT_ERROR)
            # Env var APPRENTICE_CLI_STRICT_EXIT=1 enforces rc=2 globally
            with mock.patch.dict(os.environ, {"APPRENTICE_CLI_STRICT_EXIT": "1"}):
                self.assertEqual(main_mod.main(["read", "--file", "a.py"]), EXIT_ERROR)

    def test_main_gpu_policy_require_blocks_before_calling_run_read(self) -> None:
        buf = io.StringIO()
        with mock.patch("apprentice.backends.discover_backend", return_value=_mk_profile("OFFLINE")), \
             mock.patch("apprentice.__main__.run_read") as m_read, \
             redirect_stdout(buf):
            rc = main_mod.main(["read", "--file", "a.py", "--gpu-policy", "require", "--format", "summary"])
        self.assertEqual(rc, EXIT_ERROR)
        m_read.assert_not_called()
        self.assertIn("status=unavailable", buf.getvalue())

    def test_cli_invariants_preserved(self) -> None:
        parser = main_mod.build_parser()
        # INV:Apprentice:3 — --mode default must stay None
        args_rd = parser.parse_args(["read", "--file", "a.py"])
        self.assertIsNone(args_rd.mode)
        self.assertEqual(args_rd.gpu_policy, "auto")
        self.assertEqual(args_rd.output_format, "json")

        # _normalize_argv with --smoke-cmd + new flags
        norm = main_mod._normalize_argv([
            "draft", "--target-file", "x.py", "--prompt", "p",
            "--smoke-cmd", "--self-test", "--gpu-policy", "off", "--format", "summary",
        ])
        args_dr = parser.parse_args(norm)
        self.assertEqual(args_dr.smoke_cmd, "--self-test")
        self.assertEqual(args_dr.gpu_policy, "off")
        self.assertEqual(args_dr.output_format, "summary")

    def test_real_subprocess_cli_and_hook_zero_import(self) -> None:
        env = dict(os.environ)
        env["PYTHONPATH"] = str(REPO_ROOT)

        # 1) Real subprocess read --gpu-policy off --format summary
        p1 = subprocess.run(
            [
                sys.executable, "-B", "-m", "apprentice", "read",
                "--mode", "outline", "--file", "apprentice/__init__.py",
                "--repo", str(REPO_ROOT), "--gpu-policy", "off", "--format", "summary",
            ],
            cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, check=False,
        )
        self.assertEqual(p1.returncode, EXIT_OK, p1.stderr)
        self.assertIn("[apprentice read] status=ok rc=0", p1.stdout)

        # 2) Real subprocess review --format markdown --output --quiet + symlink attack
        with tempfile.TemporaryDirectory() as td:
            out_md = Path(td) / "review.md"
            p2 = subprocess.run(
                [
                    sys.executable, "-B", "-m", "apprentice", "review",
                    "--repo", str(REPO_ROOT), "--file", "apprentice/__init__.py",
                    "--no-git-diff", "--gpu-policy", "off",
                    "--format", "markdown", "--output", str(out_md), "--quiet",
                ],
                cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, check=False,
            )
            self.assertEqual(p2.returncode, EXIT_OK, p2.stderr)
            self.assertEqual(p2.stdout.strip(), "")
            self.assertIn("## Apprentice `review` Report", out_md.read_text(encoding="utf-8"))

            sym = Path(td) / "evil.md"
            sym.symlink_to(out_md)
            p3 = subprocess.run(
                [
                    sys.executable, "-B", "-m", "apprentice", "status",
                    "--check", "--output", str(sym), "--quiet",
                ],
                cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, check=False,
            )
            self.assertEqual(p3.returncode, EXIT_ERROR)
            self.assertIn("symlink", p3.stderr.lower())

        # 3) Zero-import check: `main(["hook"])` must NOT import `apprentice.cli_headless`
        probe = (
            "import json, sys; "
            "from apprentice.__main__ import main; "
            "rc = main(['hook']); "
            "sys.stderr.write(json.dumps({'rc': rc, 'has_headless': 'apprentice.cli_headless' in sys.modules}))"
        )
        p4 = subprocess.run(
            [sys.executable, "-B", "-c", probe],
            input="{}", cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, check=False,
        )
        self.assertEqual(p4.returncode, 0, p4.stderr)
        info = json.loads(p4.stderr.strip().splitlines()[-1])
        self.assertFalse(info["has_headless"], "apprentice hook must not import cli_headless")


if __name__ == "__main__":
    unittest.main()
