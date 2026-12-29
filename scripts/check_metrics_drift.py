#!/usr/bin/env python3
"""Tier-1 deterministic ratchet, pure-stdlib purity, portability, and drift checker."""

from __future__ import annotations

import ast
import json
import re
import sys
from pathlib import Path

# Locked Slice 5 tightened Ratchet A-Revised ceilings
MAX_PRODUCTION_LOC = 2200
MAX_AST_BRANCHES = 900
MAX_PI_CUSTOM_TOOLS = 1
MAX_PI_TURN1_EST_TOKENS = 120

_TS_BRANCH_RE = re.compile(r"\b(if|else\s+if|for|while|case|catch)\b|&&|\|\||\?")
_PY_BRANCH_NODES = (
    ast.If,
    ast.For,
    ast.AsyncFor,
    ast.While,
    ast.Try,
    ast.ExceptHandler,
    ast.With,
    ast.AsyncWith,
    ast.IfExp,
)
_PORTABILITY_FORBIDDEN_RE = re.compile(
    r"(?:/home/[A-Za-z0-9_.-]+/|/Users/[A-Za-z0-9_.-]+/|C:\\\\Users\\\\|nemochonk|qwen4-35b|192\.168\.\d+\.\d+)"
)


def measure_complexity(repo_root: Path) -> dict[str, object]:
    py_loc = 0
    ts_loc = 0
    branches = 0
    files: list[str] = []

    for sub in ("apprentice", "clients/pi", "src"):
        d = repo_root / sub
        if not d.is_dir():
            continue
        for f in sorted(d.rglob("*")):
            if not f.is_file():
                continue
            if any(part in ("__pycache__", "node_modules", ".git", "tests") for part in f.parts):
                continue
            if f.suffix not in (".py", ".ts", ".js") or f.name.startswith("test_"):
                continue
            files.append(f.relative_to(repo_root).as_posix())
            text = f.read_text(encoding="utf-8", errors="replace")
            if f.suffix == ".py":
                py_loc += sum(1 for ln in text.splitlines() if ln.strip() and not ln.lstrip().startswith("#"))
                tree = ast.parse(text, filename=str(f))
                for node in ast.walk(tree):
                    if isinstance(node, _PY_BRANCH_NODES):
                        branches += 1
                    elif isinstance(node, ast.BoolOp):
                        branches += max(1, len(node.values) - 1)
                    elif hasattr(ast, "match_case") and isinstance(node, ast.match_case):
                        branches += 1
            else:
                ts_loc += sum(
                    1
                    for ln in text.splitlines()
                    if ln.strip()
                    and not ln.lstrip().startswith("//")
                    and not ln.lstrip().startswith("/*")
                    and not ln.lstrip().startswith("*")
                )
                branches += len(_TS_BRANCH_RE.findall(text))

    return {
        "production_loc": py_loc + ts_loc,
        "python_loc": py_loc,
        "ts_loc": ts_loc,
        "branch_count": branches,
        "files_measured": files,
    }


def check_stdlib_purity(repo_root: Path) -> list[str]:
    allowed = set(sys.stdlib_module_names) | {"apprentice", "__future__"}
    violations: list[str] = []
    for sub in ("apprentice", "scripts"):
        d = repo_root / sub
        if not d.is_dir():
            continue
        for f in sorted(d.rglob("*.py")):
            if "__pycache__" in f.parts:
                continue
            tree = ast.parse(f.read_text(encoding="utf-8"), filename=str(f))
            rel = f.relative_to(repo_root).as_posix()
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".")[0]
                        if top not in allowed:
                            violations.append(f"{rel}: third-party import '{top}'")
                elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                    top = node.module.split(".")[0]
                    if top not in allowed:
                        violations.append(f"{rel}: third-party import '{top}'")
    return violations


def check_pi_footprint(repo_root: Path) -> tuple[int, int, list[str]]:
    pi_file = repo_root / "clients" / "pi" / "index.ts"
    if not pi_file.is_file():
        return 0, 0, ["Missing clients/pi/index.ts"]
    text = pi_file.read_text(encoding="utf-8")
    tool_count = len(re.findall(r"\bpi\.registerTool\s*\(", text))
    errors: list[str] = []
    if tool_count > MAX_PI_CUSTOM_TOOLS:
        errors.append(f"Pi custom tool count {tool_count} exceeds ratchet {MAX_PI_CUSTOM_TOOLS}")

    # Estimate actual model-visible Turn-1 payload: serialized JSON schema + snippet + guidelines
    if tool_count == 0:
        est_tokens = 0
    else:
        desc_m = re.search(r'description:\s*"([^"]*)"', text)
        snip_m = re.search(r'promptSnippet:\s*"([^"]*)"', text)
        guide_m = re.search(r"promptGuidelines:\s*\[([\s\S]*?)\]", text)
        schema_m = re.search(r"const\s+apprenticeReadSchema\s*=\s*Type\.Object\(\{([\s\S]*?)\}\);", text)
        props = re.findall(r"(\w+):\s*Type\.", schema_m.group(1)) if schema_m else []
        wire_payload = json.dumps(
            {
                "name": "apprentice_read",
                "description": desc_m.group(1) if desc_m else "",
                "parameters": {
                    "type": "object",
                    "properties": {p: {"type": "string"} for p in props},
                    "required": props[:1],
                },
            }
        )
        prompt_text = (snip_m.group(1) if snip_m else "") + " " + (guide_m.group(1) if guide_m else "")
        est_tokens = max(1, int((len(wire_payload) + len(prompt_text)) / 3.2))
    if est_tokens > MAX_PI_TURN1_EST_TOKENS:
        errors.append(f"Estimated Pi Turn-1 tool footprint {est_tokens} tok > ratchet {MAX_PI_TURN1_EST_TOKENS}")
    return tool_count, est_tokens, errors


def check_portability_and_version(repo_root: Path) -> list[str]:
    errors: list[str] = []
    for sub in ("apprentice", "clients", "scripts"):
        d = repo_root / sub
        if not d.is_dir():
            continue
        for f in sorted(d.rglob("*")):
            if not f.is_file() or f.suffix not in (".py", ".ts", ".js") or "__pycache__" in f.parts:
                continue
            if f.name == "check_metrics_drift.py":
                continue
            txt = f.read_text(encoding="utf-8", errors="replace")
            m = _PORTABILITY_FORBIDDEN_RE.search(txt)
            if m:
                errors.append(f"{f.relative_to(repo_root).as_posix()}: forbidden non-portable literal '{m.group(0)}'")

    pyproj = (repo_root / "pyproject.toml").read_text(encoding="utf-8")
    init_py = (repo_root / "apprentice" / "__init__.py").read_text(encoding="utf-8")
    m_p = re.search(r'^version\s*=\s*"([^"]+)"', pyproj, re.M)
    m_i = re.search(r'^__version__\s*=\s*"([^"]+)"', init_py, re.M)
    if not m_p or not m_i or m_p.group(1) != m_i.group(1):
        errors.append(f"Version mismatch: pyproject.toml={m_p.group(1) if m_p else None} vs __init__.py={m_i.group(1) if m_i else None}")

    readme_path = repo_root / "README.md"
    mcp_marker = "<!-- mcp-name: io.github.Alchemical-3D/apprentice -->"
    if not readme_path.is_file() or mcp_marker not in readme_path.read_text(encoding="utf-8"):
        errors.append(f"README.md missing required MCP Registry marker: {mcp_marker}")
    return errors


def run_all_checks(repo_root: Path) -> dict[str, object]:
    comp = measure_complexity(repo_root)
    errors: list[str] = []
    if int(comp["production_loc"]) > MAX_PRODUCTION_LOC:
        errors.append(f"production_loc {comp['production_loc']} > ratchet {MAX_PRODUCTION_LOC}")
    if int(comp["branch_count"]) > MAX_AST_BRANCHES:
        errors.append(f"branch_count {comp['branch_count']} > ratchet {MAX_AST_BRANCHES}")
    errors.extend(check_stdlib_purity(repo_root))
    tool_count, est_t1, pi_errs = check_pi_footprint(repo_root)
    errors.extend(pi_errs)
    errors.extend(check_portability_and_version(repo_root))
    return {
        "ok": len(errors) == 0,
        "complexity": comp,
        "pi_custom_tools": tool_count,
        "pi_turn1_est_tokens": est_t1,
        "ratchets": {
            "max_production_loc": MAX_PRODUCTION_LOC,
            "max_ast_branches": MAX_AST_BRANCHES,
            "max_pi_custom_tools": MAX_PI_CUSTOM_TOOLS,
            "max_pi_turn1_est_tokens": MAX_PI_TURN1_EST_TOKENS,
        },
        "errors": errors,
    }


def main() -> int:
    repo = Path(__file__).resolve().parent.parent
    report = run_all_checks(repo)
    print(json.dumps(report, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
