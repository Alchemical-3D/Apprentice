"""Pass 4 regression tests: Security, Input Validation & Boundary Hardening."""
from __future__ import annotations

import io
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from apprentice.grounding import validate_staged_file
from apprentice.mcp_stdio import _MAX_FRAME_BYTES, serve_stdio
from apprentice.validators import _parse_test_focus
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


if __name__ == "__main__":
    unittest.main()
