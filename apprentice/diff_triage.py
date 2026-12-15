"""0-GPU diff risk triage, diff line counting, and manifest partitioning.

Extracted from `validators.py` so diff classification, path skip rules, and
manifest partitioning live in a focused Layer-2 module with zero subprocess
or user-validator dependencies.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from .git_diff import discover_diff_manifest

_DOC_ONLY_SUFFIXES = frozenset({".md", ".mdx", ".txt", ".rst"})
_LOCKFILE_NAMES = frozenset({
    "package-lock.json", "yarn.lock", "pnpm-lock.yaml", "poetry.lock",
    "cargo.lock", "uv.lock", "gemfile.lock", "composer.lock", "pipfile.lock",
    "go.sum", "flake.lock",
})
_GENERATED_SUFFIXES = frozenset({".lock", ".svg", ".map"})
_MINIFIED_ENDINGS = (".min.js", ".min.css")
_HASH_COMMENT_SUFFIXES = frozenset({".py", ".sh", ".bash", ".zsh", ".cfg", ".ini", ".toml", ".yaml", ".yml"})
_SLASH_COMMENT_SUFFIXES = frozenset({".js", ".ts", ".tsx", ".jsx", ".c", ".cc", ".cpp", ".h", ".hpp", ".go", ".rs", ".java"})
_ADDED_DIFF_LINE_RE = re.compile(r"^(\d+):\s*\+(.*)$")
_NUMBERED_DIFF_LINE_RE = re.compile(r"^(\d+):\s?(.*)$")


def count_diff_lines(diff_lines: list[str]) -> tuple[int, int]:
    """Count (+added, -removed) lines in formatted real-line diff lines (<0.05 ms, precompiled regex)."""
    add_n = sum(1 for ln in diff_lines if _ADDED_DIFF_LINE_RE.match(ln))
    rem_n = sum(1 for ln in diff_lines if ln.startswith("-: -"))
    return add_n, rem_n


def classify_path_diff_skip(fname: str) -> str | None:
    """Single-source-of-truth path triage (<0.05 ms): return skip reason for docs/lockfiles/generated assets, else None."""
    p = Path(fname)
    low_name = p.name.lower()
    suf = p.suffix.lower()
    if suf in _DOC_ONLY_SUFFIXES:
        return "doc_only"
    if low_name in _LOCKFILE_NAMES or suf in _GENERATED_SUFFIXES or low_name.endswith(_MINIFIED_ENDINGS):
        return "lockfile_or_generated"
    return None


def classify_diff_risk(fname: str, diff_section_lines: list[str]) -> tuple[bool, str, int, set[int]]:
    """Stage-1 0-GPU Risk-Triage (<1 ms): skip GPU on empty/doc/lockfile/whitespace/comment diffs & extract changed line anchors."""
    body = diff_section_lines[1:] if (diff_section_lines and diff_section_lines[0].startswith("=== FILE:")) else list(diff_section_lines)
    changed_texts: list[str] = []
    changed_lines: set[int] = set()
    pending_del = False
    last_ln: int | None = None
    for ln in body:
        if ln.startswith("# @@ "):
            if pending_del and last_ln is not None:
                changed_lines.add(last_ln)
            pending_del = False
            continue
        if ln.startswith("-: -"):
            changed_texts.append(ln[4:])
            pending_del = True
            continue
        if (m_add := _ADDED_DIFF_LINE_RE.match(ln)):
            ln_no = int(m_add.group(1))
            changed_lines.add(ln_no)
            changed_texts.append(m_add.group(2))
            last_ln, pending_del = ln_no, False
            continue
        if (m_num := _NUMBERED_DIFF_LINE_RE.match(ln)):
            ln_no = int(m_num.group(1))
            if pending_del:
                changed_lines.add(ln_no)
                pending_del = False
            last_ln = ln_no
    if pending_del and last_ln is not None:
        changed_lines.add(last_ln)

    chg_cnt = len(changed_texts)
    if chg_cnt == 0:
        return False, "empty_diff", 0, set()
    if (path_skip := classify_path_diff_skip(fname)) is not None:
        return False, path_skip, chg_cnt, changed_lines
    suf = Path(fname).suffix.lower()
    non_blank = [t.strip() for t in changed_texts if t.strip()]
    if not non_blank:
        return False, "whitespace_only", chg_cnt, changed_lines
    if suf in _HASH_COMMENT_SUFFIXES and all(t.startswith(("#", ";")) if suf in {".ini", ".cfg"} else t.startswith("#") for t in non_blank):
        return False, "comment_only", chg_cnt, changed_lines
    if suf in _SLASH_COMMENT_SUFFIXES and all(t.startswith(("//", "/*", "*", "*/")) for t in non_blank):
        return False, "comment_only", chg_cnt, changed_lines
    return True, "code_or_config", chg_cnt, changed_lines


def triage_diff_manifest(
    repo_root: Path, *, paths: list[Path] | None = None,
) -> tuple[list[Path], list[Path], list[dict[str, Any]], bool]:
    """Single-source-of-truth (<3 ms) diff manifest partition into (code_paths, doc_paths, skipped_entries, had_manifest)."""
    manifest = discover_diff_manifest(repo_root, paths=paths)
    if not manifest:
        return [], [], [], False
    code_paths: list[Path] = []
    doc_paths: list[Path] = []
    skipped: list[dict[str, Any]] = []
    for entry in manifest:
        rel, cand, chg_n = str(entry["file"]), entry["path"], int(entry["changed_lines"])
        if entry["is_binary"]:
            skipped.append({"file": rel, "reason": "non_code_diff:binary", "changed_lines": 0})
            continue
        if not entry["exists"]:
            skipped.append({"file": rel, "reason": "deleted_file", "changed_lines": chg_n})
            continue
        if (path_skip := classify_path_diff_skip(rel)) is not None:
            skipped.append({"file": rel, "reason": f"non_code_diff:{path_skip}", "changed_lines": chg_n})
            if path_skip == "doc_only":
                doc_paths.append(cand)
            continue
        code_paths.append(cand)
    return code_paths, doc_paths, skipped, True


def compact_cpu_checks_diff(cpu_checks: dict[str, Any]) -> dict[str, Any]:
    """Return non-mutating copy of `cpu_checks` with `git_diff` reduced to compact summary (no raw `sections`)."""
    if not isinstance(cpu_checks, dict):
        return cpu_checks
    gd = cpu_checks.get("git_diff")
    if not isinstance(gd, dict) or ("sections" not in gd and "truncated" not in gd):
        return cpu_checks
    compact_gd = {k: v for k, v in gd.items() if k not in {"sections", "truncated"}}
    return {**cpu_checks, "git_diff": compact_gd}
