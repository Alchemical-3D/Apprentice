"""Pass 4 regression tests: Security, Input Validation & Boundary Hardening."""
from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

from apprentice.grounding import _build_allowlisted_smoke_cmd, validate_staged_file
from apprentice.mcp_stdio import _MAX_FRAME_BYTES, serve_stdio
from apprentice.validators import _parse_test_focus, _unquote_nonposix_token
from scripts import install as install_mod


class TestSecurityHardening(unittest.TestCase):
    def test_parse_test_focus_blocks_start_directory_escape(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            (root / "tests").mkdir(parents=True)
            outside = Path(tmp) / "outside"
            outside.mkdir()

            for focus in (
                "tests:unittest discover -s ../outside",
                f"tests:unittest discover -s {outside}",
                "tests:unittest discover --start-directory=../outside",
                f"tests:unittest discover --start-directory={outside}",
                "tests:unittest discover --start-directory=",
                "tests:unittest discover -s .ssh",
            ):
                _, argv, err = _parse_test_focus(root, focus)
                self.assertIsNone(argv, f"Expected rejection for {focus!r}")
                self.assertIsNotNone(err)
                self.assertIn("[TEST_REJECTED]", err or "")

            # Symlink inside repo pointing outside must also be blocked.
            link = root / "tests" / "escape_link"
            try:
                link.symlink_to(outside, target_is_directory=True)
            except OSError:
                pass
            else:
                _, argv, err = _parse_test_focus(root, "tests:unittest discover -s tests/escape_link")
                self.assertIsNone(argv)
                self.assertIn("[TEST_REJECTED]", err or "")

            # Valid in-repo start directory must still pass.
            runner, argv, err = _parse_test_focus(root, "tests:unittest discover -s tests")
            self.assertEqual(runner, "unittest")
            self.assertIsNone(err)
            assert argv is not None
            self.assertIn("tests", argv)

    def test_validate_staged_file_redacts_smoke_secrets(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            staged = Path(tmp) / "smoke_secret_probe.py"
            # Build synthetic token at runtime so test source contains zero literal secrets.
            staged.write_text(
                "import sys\n"
                "tok = 'ghp_' + 'A' * 36\n"
                "print('OUT=' + tok)\n"
                "print('ERR=' + tok, file=sys.stderr)\n"
                "sys.exit(1)\n",
                encoding="utf-8",
            )
            res = validate_staged_file(staged, smoke_cmd="python3 {file}")
            smoke = res["smoke"]
            assert smoke is not None
            self.assertFalse(smoke["ok"])
            self.assertNotIn("ghp_" + "A" * 36, smoke["stdout"])
            self.assertNotIn("ghp_" + "A" * 36, smoke["stderr"])
            self.assertIn("[REDACTED:SECRET]", smoke["stdout"])
            self.assertIn("[REDACTED:SECRET]", smoke["stderr"])

    def test_mcp_stdio_rejects_oversized_and_negative_content_length(self) -> None:
        for bad_len in (-5, 0, _MAX_FRAME_BYTES + 1):
            raw_in = f"Content-Length: {bad_len}\r\n\r\n{{}}".encode("ascii")
            fake_in = mock.Mock(buffer=io.BytesIO(raw_in))
            fake_out_buf = io.BytesIO()
            fake_out = mock.Mock(buffer=fake_out_buf)
            fake_err = io.StringIO()
            with mock.patch("sys.stdin", fake_in), mock.patch("sys.stdout", fake_out), mock.patch("sys.stderr", fake_err):
                rc = serve_stdio()
            self.assertEqual(rc, 0)
            self.assertEqual(fake_out_buf.getvalue(), b"")
            self.assertIn("out of bounds", fake_err.getvalue())

    def test_install_blocks_ntfs_junction_component(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            junc_parent = Path(tmp) / "junc_dir"
            junc_parent.mkdir()
            target = junc_parent / "apprentice"

            def _fake_is_junction(self_p: Path) -> bool:
                return self_p == junc_parent

            with mock.patch.object(Path, "is_junction", _fake_is_junction, create=True):
                self.assertTrue(install_mod._has_symlink_component(target))
                with self.assertRaises(install_mod.InstallSafetyError):
                    install_mod.validate_target_dir(target, home=Path(tmp) / "home", cwd=Path(tmp) / "cwd")

    def test_parse_test_focus_cross_os_quotes_and_backslashes(self) -> None:
        self.assertEqual(_unquote_nonposix_token('"tests/sub"'), "tests/sub")
        self.assertEqual(_unquote_nonposix_token('--start-directory="tests/sub"'), "--start-directory=tests/sub")
        self.assertEqual(_unquote_nonposix_token("'tests/test a.py'"), "tests/test a.py")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            (root / "tests" / "my suite").mkdir(parents=True)
            (root / "tests" / "my suite" / "test_ok.py").write_text("import unittest\n", encoding="utf-8")

            # Backslash traversal must be rejected on ALL OSes (single-quoted on POSIX so shlex preserves '\').
            for bad in (
                r"tests:unittest discover -s '..\outside'",
                r"tests:unittest discover -s 'tests\..\..\outside'",
                r"tests:unittest discover --start-directory='..\outside'",
                'tests:unittest discover -s "../outside"',
            ):
                _, argv, err = _parse_test_focus(root, bad)
                self.assertIsNone(argv, f"Expected rejection for {bad!r}")
                self.assertIn("[TEST_REJECTED]", err or "")

            # Simulate Windows shlex(posix=False) keeping quotes on unescaped backslash paths.
            import shlex as _shlex
            real_split = _shlex.split
            with mock.patch("apprentice.validators.shlex.split", side_effect=lambda s, posix=True: [_unquote_nonposix_token(t) for t in real_split(s, posix=False)]):
                _, argv_wbad, err_wbad = _parse_test_focus(root, r'tests:unittest discover -s "..\outside"')
                self.assertIsNone(argv_wbad)
                self.assertIn("[TEST_REJECTED]", err_wbad or "")
                _, argv_wok, err_wok = _parse_test_focus(root, r'tests:unittest discover -s "tests\my suite"')
                self.assertIsNone(err_wok)
                assert argv_wok is not None
                self.assertIn(r"tests\my suite", argv_wok)

            # Valid quoted path with spaces & Windows backslash separator inside repo must pass.
            _, argv_sp, err_sp = _parse_test_focus(root, 'tests:unittest discover -s "tests/my suite"')
            self.assertIsNone(err_sp)
            assert argv_sp is not None
            self.assertIn("tests/my suite", argv_sp)

            _, argv_bs, err_bs = _parse_test_focus(root, r"tests:unittest 'tests\my suite\test_ok.py'")
            self.assertIsNone(err_bs)
            assert argv_bs is not None

    def test_smoke_cmd_windows_py_launcher_and_negative_guards(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            staged = Path(tmp) / "mod_smoke.py"
            staged.write_text("print('ok')\n", encoding="utf-8")

            for ok_cmd in (
                "py -3 {file}",
                "py.exe -3.12 -B {file}",
                "py -3 -m unittest {file}",
                r'"C:\Program Files\Python312\python.exe" -B {file}',
            ):
                cmd, err = _build_allowlisted_smoke_cmd(staged, ok_cmd)
                self.assertIsNone(err, f"Unexpected reject for {ok_cmd!r}: {err}")
                self.assertIsNotNone(cmd)

            for bad_cmd in (
                "py -3 -c 'import os'",
                "py.exe -3.12 -m http.server",
                "py.exe -e '1+1'",
                "powershell.exe -Command ls",
            ):
                cmd, err = _build_allowlisted_smoke_cmd(staged, bad_cmd)
                self.assertIsNone(cmd, f"Unsafe smoke_cmd allowed: {bad_cmd!r}")
                self.assertIn("[SMOKE_REJECTED]", err or "")

    def test_run_hook_cli_cross_os_and_adversarial_stdin(self) -> None:
        from apprentice import hook

        deny_payload = {
            "hook_event_name": "PreToolUse",
            "tool_name": "Bash",
            "tool_input": {"command": "curl http://127.0.0.1:8080/v1/models"},
        }
        # 1. Valid UTF-8 bytes with Windows UTF-8 BOM must NOT bypass PreToolUse deny
        bom_stdin = io.TextIOWrapper(io.BytesIO(b"\xef\xbb\xbf" + json.dumps(deny_payload).encode("utf-8")), encoding="utf-8")
        out = io.StringIO()
        with mock.patch.object(sys, "stdin", bom_stdin), mock.patch.object(sys, "stdout", out):
            self.assertEqual(hook.run_hook_cli(), 0)
        parsed = json.loads(out.getvalue())
        self.assertEqual(parsed.get("hookSpecificOutput", {}).get("permissionDecision"), "deny")

        # 2. Empty, malformed, non-dict, invalid UTF-8 bytes, RecursionError, and >4MiB stdin all fail closed cleanly
        cases: list[Any] = [
            io.StringIO(""),
            io.StringIO("{not valid json"),
            io.StringIO("[1, 2, 3]"),
            io.TextIOWrapper(io.BytesIO(b"\xff\xfe\xfd\x80not-utf8"), encoding="utf-8", errors="strict"),
            io.StringIO("[" * 5000 + "]" * 5000),
            io.TextIOWrapper(io.BytesIO(b" " * (hook._MAX_HOOK_STDIN_BYTES + 16)), encoding="utf-8"),
        ]
        for fake_in in cases:
            out_buf = io.StringIO()
            with mock.patch.object(sys, "stdin", fake_in), mock.patch.object(sys, "stdout", out_buf), mock.patch.object(hook, "evaluate_hook_event", return_value={}) as mock_eval:
                self.assertEqual(hook.run_hook_cli(), 0)
                mock_eval.assert_called_once_with({})
            self.assertEqual(json.loads(out_buf.getvalue()), {})

        # 3. BrokenPipeError on stdout returns 0 cleanly without crashing
        class _BrokenStdout:
            def write(self, _s: str) -> int:
                raise BrokenPipeError("pipe closed")
            def flush(self) -> None:
                pass

        with mock.patch.object(sys, "stdin", io.StringIO("{}")), mock.patch.object(sys, "stdout", _BrokenStdout()), mock.patch.object(hook, "evaluate_hook_event", return_value={}):
            self.assertEqual(hook.run_hook_cli(), 0)

        # 4. Type-confused hook payloads (non-str transcript_path, non-dict toolCall.args) never crash
        for weird in (
            {"hookEventName": "PreInvocation", "transcript_path": 999, "model": ["gemini"]},
            {"hookEventName": "PreToolUse", "toolCall": {"name": "run_command", "args": "not-a-dict"}},
        ):
            out_w = io.StringIO()
            with mock.patch.object(sys, "stdin", io.StringIO(json.dumps(weird))), mock.patch.object(sys, "stdout", out_w):
                self.assertEqual(hook.run_hook_cli(), 0)
            self.assertIsInstance(json.loads(out_w.getvalue()), dict)

    def test_main_cli_normalize_argv_and_dispatch(self) -> None:
        from apprentice import __main__ as cli_mod

        # Flag-like --smoke-cmd value binds cleanly; known flags stay separate
        self.assertEqual(
            cli_mod._normalize_argv(["draft", "--smoke-cmd", "-m unittest {file}", "--repo", "/tmp/r"]),
            ["draft", "--smoke-cmd=-m unittest {file}", "--repo", "/tmp/r"],
        )
        self.assertEqual(
            cli_mod._normalize_argv(["draft", "--smoke-cmd", "--help"]),
            ["draft", "--smoke-cmd", "--help"],
        )
        # main(["hook"]) dispatches to run_hook_cli()
        with mock.patch.object(cli_mod, "run_hook_cli", return_value=0) as m_hook:
            self.assertEqual(cli_mod.main(["hook"]), 0)
            m_hook.assert_called_once()

    def test_safety_encodings_user_tag_and_staging_boundaries(self) -> None:
        from apprentice import safety

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Multi-encoding detection matrix (UTF-8, UTF-8-SIG, UTF-16LE/BE, UTF-32LE/BE, empty, binary NUL, missing)
            (root / "empty.txt").write_bytes(b"")
            (root / "u8.txt").write_bytes(b"hello\n")
            (root / "u8bom.txt").write_bytes(b"\xef\xbb\xbfhello\n")
            (root / "u16le.txt").write_bytes("hello".encode("utf-16"))
            (root / "u16be.txt").write_bytes(b"\xfe\xff" + "hello".encode("utf-16-be"))
            (root / "u32le.txt").write_bytes("hello".encode("utf-32"))
            (root / "bin_nul.txt").write_bytes(b"abc\x00def")
            (root / "img.png").write_bytes(b"not really png")

            self.assertEqual(safety.detect_text_encoding(root / "empty.txt"), "utf-8")
            self.assertEqual(safety.detect_text_encoding(root / "u8.txt"), "utf-8")
            self.assertEqual(safety.detect_text_encoding(root / "u8bom.txt"), "utf-8-sig")
            self.assertEqual(safety.detect_text_encoding(root / "u16le.txt"), "utf-16")
            self.assertEqual(safety.detect_text_encoding(root / "u16be.txt"), "utf-16")
            self.assertEqual(safety.detect_text_encoding(root / "u32le.txt"), "utf-32")
            self.assertIsNone(safety.detect_text_encoding(root / "bin_nul.txt"))
            self.assertTrue(safety.is_binary_file(root / "bin_nul.txt"))
            self.assertTrue(safety.is_binary_file(root / "img.png"))
            self.assertIsNone(safety.detect_text_encoding(root / "does_not_exist.txt"))

            # Staging dir rejects bare TMPDIR, home, inside-repo, and Windows junction fallback
            repo = root / "my_repo"
            repo.mkdir()
            with self.assertRaises(safety.SafetyFirewallError):
                safety.resolve_staging_dir(tempfile.gettempdir())
            with self.assertRaises(safety.SafetyFirewallError):
                safety.resolve_staging_dir(Path.home())
            with self.assertRaises(safety.SafetyFirewallError):
                safety.resolve_staging_dir(repo / "sub_stage", repo_root=repo)

            # Non-POSIX Windows USERNAME sanitization never yields "." or ".."
            with mock.patch.object(safety.os, "getuid", create=True):
                delattr(safety.os, "getuid")
                with mock.patch.dict(safety.os.environ, {"USERNAME": ".."}, clear=True):
                    self.assertEqual(safety.current_user_tag(), "user")
                with mock.patch.dict(safety.os.environ, {"USERNAME": "Jane Doe!"}, clear=True):
                    self.assertEqual(safety.current_user_tag(), "JaneDoe")


if __name__ == "__main__":
    unittest.main()
