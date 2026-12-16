"""Unit & adversarial security tests for lean single-pass re-export facade draft grounding."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from apprentice.draft_validation import (
    check_facade_import_leaks,
    extract_draft_import_summary,
    resolve_facade_reexports,
)


class TestFacadeDraftGrounding(unittest.TestCase):
    def _make_pkg(self, root: Path) -> dict[str, Path]:
        pkg = root / "mypkg"
        pkg.mkdir(parents=True, exist_ok=True)
        (pkg / "__init__.py").write_text("", encoding="utf-8")
        leaf = pkg / "_leaf.py"
        leaf.write_text(
            "def helper_alpha(x: int) -> int:\n"
            "    return x * 2\n\n"
            "def _private_only() -> int:\n"
            "    return 99\n",
            encoding="utf-8",
        )
        mid = pkg / "mid.py"
        mid.write_text(
            "from ._leaf import helper_alpha, _private_only\n\n"
            "def mid_fn(y: int) -> int:\n"
            "    return helper_alpha(y) + 1\n",
            encoding="utf-8",
        )
        facade = pkg / "public_api.py"
        facade.write_text(
            "from .mid import helper_alpha, mid_fn\n\n"
            "def top_fn() -> int:\n"
            "    return 1\n",
            encoding="utf-8",
        )
        return {"leaf": leaf, "mid": mid, "facade": facade}

    def test_1hop_and_2hop_single_pass_resolution_and_leak_gate(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            files = self._make_pkg(root)
            ctx_1, map_1 = resolve_facade_reexports(
                [(files["mid"], None)], "Test helper_alpha and mid_fn from mypkg.mid", root
            )
            self.assertIn("PUBLIC FACADE `mypkg.mid.helper_alpha`", ctx_1)
            self.assertIn("def helper_alpha(x: int) -> int:", ctx_1)
            self.assertNotIn("_private_only", ctx_1)
            self.assertIn(("mypkg._leaf", "helper_alpha"), map_1)

            ctx_2, map_2 = resolve_facade_reexports(
                [(files["facade"], None)], "Test helper_alpha and mid_fn from mypkg.public_api", root, max_hops=2
            )
            self.assertIn("PUBLIC FACADE `mypkg.public_api.helper_alpha`", ctx_2)
            self.assertIn("def helper_alpha(x: int) -> int:", ctx_2)
            self.assertIn("def mid_fn(y: int) -> int:", ctx_2)

            bad = "from mypkg._leaf import helper_alpha\n"
            leaks = check_facade_import_leaks(bad, reexport_map=map_2, prompt="Test helper_alpha from mypkg.public_api")
            self.assertEqual(len(leaks), 1)
            self.assertIn("FACADE_IMPORT_LEAK", leaks[0])
            self.assertIn("mypkg.public_api", leaks[0])
            self.assertEqual(
                check_facade_import_leaks("from mypkg.public_api import helper_alpha\n", reexport_map=map_2, prompt="Test from mypkg.public_api"),
                [],
            )
            self.assertEqual(
                check_facade_import_leaks(bad, reexport_map=map_2, prompt="Test helper_alpha directly from mypkg._leaf"),
                [],
            )

    def test_adversarial_traversal_symlink_and_secret_module_blocked(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            outside = base / "outside_secret.py"
            outside.write_text("def stolen() -> str:\n    return 'TOP_SECRET'\n", encoding="utf-8")
            repo = base / "repo"
            pkg = repo / "pkg"
            pkg.mkdir(parents=True)
            (pkg / "__init__.py").write_text("", encoding="utf-8")
            (pkg / "sym_link.py").symlink_to(outside)
            facade = pkg / "api.py"
            facade.write_text(
                "from ..outside_secret import stolen\n"
                "from .sym_link import stolen as sym_stolen\n",
                encoding="utf-8",
            )
            ctx, rmap = resolve_facade_reexports([(facade, None)], "Test stolen and sym_stolen from pkg.api", repo)
            self.assertNotIn("TOP_SECRET", ctx)
            self.assertEqual(rmap, {})

    def test_extract_draft_import_summary_filters_stdlib(self) -> None:
        code = (
            "import unittest\n"
            "from pathlib import Path\n"
            "from apprentice.safety import SafetyFirewallError, is_path_within, strip_dot_slash\n"
        )
        self.assertEqual(
            extract_draft_import_summary(code),
            ["imports: from apprentice.safety import SafetyFirewallError, is_path_within, strip_dot_slash"],
        )


if __name__ == "__main__":
    unittest.main()
