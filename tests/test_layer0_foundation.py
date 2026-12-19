"""Layer-0 foundation acyclicity, import-hygiene, and Wave 0-4 retirement invariants."""
from __future__ import annotations

import ast
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from apprentice import foundation, git_diff, safety, session_store

REPO_ROOT = Path(__file__).resolve().parent.parent
APPRENTICE_DIR = REPO_ROOT / "apprentice"

LAYER0_ALLOWED_DEPS: dict[str, set[str]] = {
    "foundation": set(),
    "session_store": {"foundation"},
    "safety": {"foundation"},
    "git_diff": {"foundation", "safety"},
}

RETIRED_LAYER0_FILES = (
    "_wave.py",
    "_hook_io.py",
    "_fs_io.py",
    "_proc_utils.py",
    "_session_store.py",
    "_text_safety.py",
    "_syntax_patterns.py",
    "read_cache.py",
)

FORBIDDEN_WAVE_TOKENS = (
    "_wave",
    "APPRENTICE_WAVE_OVERRIDE",
    "is_wave_enabled",
    "WAVE_ORDER",
    "get_active_wave",
    "normalize_wave",
    "wave_rank",
    "wave0_profile_dict",
)


def _internal_imports(py_path: Path) -> set[str]:
    tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
    deps: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "apprentice" or alias.name.startswith("apprentice."):
                    parts = alias.name.split(".")
                    if len(parts) > 1:
                        deps.add(parts[1])
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0:
                if node.module:
                    deps.add(node.module.split(".", 1)[0])
                else:
                    for alias in node.names:
                        deps.add(alias.name)
            elif node.module and (node.module == "apprentice" or node.module.startswith("apprentice.")):
                parts = node.module.split(".")
                if len(parts) > 1:
                    deps.add(parts[1])
    return deps


class TestLayer0FoundationInvariants(unittest.TestCase):
    def test_layer0_strict_acyclic_dependency_graph_and_retired_files(self) -> None:
        for retired in RETIRED_LAYER0_FILES:
            self.assertFalse((APPRENTICE_DIR / retired).exists(), f"Retired file still present: {retired}")

        for mod_name, allowed in LAYER0_ALLOWED_DEPS.items():
            py_path = APPRENTICE_DIR / f"{mod_name}.py"
            self.assertTrue(py_path.is_file(), f"Missing Layer-0 module: {mod_name}.py")
            actual = _internal_imports(py_path)
            self.assertTrue(
                actual.issubset(allowed),
                f"Layer-0 violation in {mod_name}.py: actual={sorted(actual)} allowed={sorted(allowed)}",
            )

        # Verify topological order has zero cycles
        visited: set[str] = set()
        visiting: set[str] = set()

        def _dfs(node: str) -> None:
            self.assertNotIn(node, visiting, f"Cycle detected at {node}")
            if node in visited:
                return
            visiting.add(node)
            for dep in _internal_imports(APPRENTICE_DIR / f"{node}.py"):
                if dep in LAYER0_ALLOWED_DEPS:
                    _dfs(dep)
            visiting.remove(node)
            visited.add(node)

        for mod_name in LAYER0_ALLOWED_DEPS:
            _dfs(mod_name)

    def test_layer0_zero_heavy_eager_imports(self) -> None:
        forbidden = [
            "subprocess", "urllib", "urllib.request", "urllib.parse",
            "ast", "threading", "concurrent", "shlex", "tempfile",
            "apprentice.core", "apprentice.backends", "apprentice.capabilities",
            "apprentice.hook", "apprentice.extractors", "apprentice.git_diff",
        ]
        probe = (
            "import json, sys\n"
            "import apprentice.foundation\n"
            "import apprentice.session_store\n"
            "import apprentice.safety\n"
            f"leaked = [m for m in {forbidden!r} if m in sys.modules]\n"
            "print(json.dumps(leaked))\n"
        )
        proc = subprocess.run(
            [sys.executable, "-B", "-c", probe],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=15,
            check=True,
        )
        self.assertEqual(json.loads(proc.stdout.strip()), [])

    def test_zero_retired_wave_tokens_across_apprentice_package(self) -> None:
        hits: list[str] = []
        for py in sorted(APPRENTICE_DIR.rglob("*.py")):
            text = py.read_text(encoding="utf-8")
            for tok in FORBIDDEN_WAVE_TOKENS:
                if tok in text:
                    hits.append(f"{py.relative_to(REPO_ROOT)}:{tok}")
        self.assertEqual(hits, [], f"Retired Wave tokens leaked: {hits}")

    def test_consolidated_layer0_exports_and_wave_free_cache_key(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            f = repo / "a.py"
            f.write_text("x = 1\n", encoding="utf-8")
            foundation.clear_read_cache()
            k1 = foundation.read_cache_key("extract", "x", [(f, None)], repo)
            k2 = foundation.read_cache_key("extract", "x", [(f, None)], repo)
            self.assertEqual(k1, k2)
            foundation.cache_put(k1, {"status": "ok", "items": ["1: x = 1"]})
            got = foundation.cache_get(k1)
            self.assertIsNotNone(got)
            assert got is not None
            self.assertEqual(got["status"], "ok")
        self.assertTrue(callable(session_store.resolve_gpu_gate))
        self.assertTrue(callable(safety.redact_secrets))
        self.assertTrue(callable(git_diff.capture_git_diff))


if __name__ == "__main__":
    unittest.main()
