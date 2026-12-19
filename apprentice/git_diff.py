"""Hardened git status/diff discovery and real-line unified diff formatting.

Extracted from `planner.py` while strictly preserving the 2 guarded `_git_safe_args`
subprocess call sites (zero hooks, zero fsmonitor, zero clean/smudge filters).
"""
from __future__ import annotations

import os
import re
import stat
import subprocess
from pathlib import Path
from typing import Any

from ._fs_io import is_path_within
from ._proc_utils import safe_subprocess_cwd, subprocess_isolation_kwargs
from ._text_safety import redact_secrets
from .capabilities import TIER_PROFILES
from .safety import inspect_path_security, is_binary_file, load_forbidden_segments

_DIFF_GIT_HDR_RE = re.compile(r"^diff --git a/(.+?) b/(.+)$")
_GIT_FILTER_HDR_RE = re.compile(r'^\s*\[filter\s+"([^"\r\n]+)"\]', re.IGNORECASE | re.MULTILINE)
_GIT_CFG_FILTER_CACHE: dict[str, tuple[int, int, tuple[str, ...]]] = {}
_TIER_REVIEW_DIFF_BYTES: dict[str, int] = {
    t: s.review_diff_bytes
    for t, s in TIER_PROFILES.items()
    if t != "0-GPU"
}


def _git_safe_args(repo_root: Path) -> list[str]:
    """Build hardened git base args neutralizing fsmonitor, hooks, pager, and local clean/smudge filters."""
    args = ["git", "-c", "core.fsmonitor=false", "-c", "core.hooksPath=/dev/null", "-c", "core.pager=cat"]
    cfg = repo_root / ".git" / "config"
    try:
        st = os.lstat(cfg)
        if stat.S_ISREG(st.st_mode) and 0 < st.st_size <= 65_536:
            cfg_key = str(cfg)
            cached = _GIT_CFG_FILTER_CACHE.get(cfg_key)
            if cached is not None and cached[0] == st.st_mtime_ns and cached[1] == st.st_size:
                filter_args = cached[2]
            else:
                raw = cfg.read_text(encoding="utf-8", errors="ignore")
                built: list[str] = []
                for name in dict.fromkeys(_GIT_FILTER_HDR_RE.findall(raw)):
                    built.extend(["-c", f"filter.{name}.clean=", "-c", f"filter.{name}.smudge=", "-c", f"filter.{name}.process=", "-c", f"filter.{name}.required=false"])
                filter_args = tuple(built)
                if len(_GIT_CFG_FILTER_CACHE) >= 32:
                    _GIT_CFG_FILTER_CACHE.clear()
                _GIT_CFG_FILTER_CACHE[cfg_key] = (st.st_mtime_ns, st.st_size, filter_args)
            args.extend(filter_args)
    except OSError:
        pass
    args.extend(["--no-optional-locks", "-C", str(repo_root)])
    return args


def git_porcelain_lines(repo_root: Path, *, timeout: float = 10.0) -> list[str]:
    """Return `git status --porcelain -uall` lines safely (empty on non-git or error)."""
    if not (repo_root / ".git").exists():
        return []
    try:
        proc = subprocess.run(
            [*_git_safe_args(repo_root), "status", "--porcelain", "-uall"],
            cwd=safe_subprocess_cwd(repo_root),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=max(0.01, float(timeout)),
            check=False,
            **subprocess_isolation_kwargs(),
        )
    except (OSError, subprocess.SubprocessError):
        return []
    return proc.stdout.splitlines() if proc.returncode == 0 else []


def discover_changed_files(repo_root: Path, *, max_files: int = 64) -> list[Path]:
    """Discover staged, modified, and untracked repo files safely (works on unborn HEAD)."""
    if not (lines := git_porcelain_lines(repo_root)):
        return []
    forbid, out = load_forbidden_segments(repo_root), []
    for ln in lines:
        if len(ln) < 4 or "D" in ln[:2]:
            continue
        rel = ln[3:].strip().split(" -> ", 1)[-1].strip().strip('"')
        p = (repo_root / rel).resolve(strict=False)
        if p.is_file() and is_path_within(p, repo_root) and inspect_path_security(p, forbidden_segments=forbid) is None and not is_binary_file(p):
            out.append(p)
            if len(out) >= max_files:
                break
    return out


def _scoped_git_path_args(repo_root: Path, paths: list[Path] | None, forbid: frozenset[str]) -> list[str] | None:
    """Return `['--', *rels]` for security-checked paths inside repo_root, `[]` if unscoped, or `None` if all filtered."""
    if not paths:
        return []
    r_res = repo_root.resolve(strict=False)
    rels = [
        p_res.relative_to(r_res).as_posix()
        for p in paths
        if is_path_within((p_res := p.resolve(strict=False)), r_res) and inspect_path_security(p_res, forbidden_segments=forbid) is None
    ]
    return ["--", *rels] if rels else None


def _run_git_diff_fallback(repo_root: Path, base_args: list[str], path_args: list[str], *, require_nonblank: bool = False) -> str:
    """Run `git diff` across HEAD -> --cached -> working-tree fallbacks safely (1 spawn on clean valid HEAD)."""
    git_base = _git_safe_args(repo_root)
    for ref in (["HEAD"], ["--cached"], []):
        try:
            proc = subprocess.run(
                [*git_base, "diff", "--no-ext-diff", "--no-textconv", *base_args, *ref, *path_args],
                cwd=safe_subprocess_cwd(repo_root),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=10,
                check=False,
                **subprocess_isolation_kwargs(),
            )
            if proc.returncode == 0:
                if proc.stdout.strip() if require_nonblank else proc.stdout:
                    return proc.stdout
                # When `git diff HEAD` exits 0 with empty stdout, HEAD exists and both index & worktree are clean.
                if ref == ["HEAD"]:
                    return ""
        except (OSError, subprocess.SubprocessError):
            continue
    return ""


def discover_diff_manifest(
    repo_root: Path, *, paths: list[Path] | None = None,
) -> list[dict[str, Any]]:
    """Fast (<3 ms) NUL-safe `git diff -z --numstat --no-renames` manifest with line counts, binary & existence flags."""
    if not (repo_root / ".git").exists():
        return []
    forbid = load_forbidden_segments(repo_root)
    r_res = repo_root.resolve(strict=False)
    path_args = _scoped_git_path_args(repo_root, paths, forbid)
    if path_args is None:
        return []
    raw = _run_git_diff_fallback(repo_root, ["-z", "--numstat", "--no-renames"], path_args)
    if not raw:
        return []
    out: list[dict[str, Any]] = []
    for rec in raw.split("\0"):
        if not rec or "\t" not in rec:
            continue
        parts = rec.split("\t", 2)
        if len(parts) != 3:
            continue
        add_s, del_s, rel = parts[0].strip(), parts[1].strip(), parts[2].strip()
        if not rel:
            continue
        cand = (repo_root / rel).resolve(strict=False)
        if not is_path_within(cand, r_res) or inspect_path_security(cand, forbidden_segments=forbid) is not None:
            continue
        is_bin = (add_s == "-" or del_s == "-")
        chg_lines = 0 if is_bin else ((int(add_s) if add_s.isdigit() else 0) + (int(del_s) if del_s.isdigit() else 0))
        out.append({"file": rel, "path": cand, "changed_lines": chg_lines, "is_binary": is_bin, "exists": cand.is_file()})
    return out


def capture_git_diff(
    repo_root: Path, *, max_bytes: int | None = None, tier: str | None = None,
    paths: list[Path] | None = None, context_lines: int = 3,
) -> str:
    """Capture tier-scaled staged + unstaged git diff (unborn HEAD safe) filtering sensitive/CAD paths."""
    tb = _TIER_REVIEW_DIFF_BYTES.get((tier or "").upper())
    eff_max_b = max_bytes if max_bytes is not None else (tb if tb is not None else 120_000)
    if not (repo_root / ".git").exists():
        return ""
    forbid = load_forbidden_segments(repo_root)
    path_args = _scoped_git_path_args(repo_root, paths, forbid)
    if path_args is None:
        return ""
    ctx_flag = [f"-U{max(0, int(context_lines))}"] if context_lines != 3 else []
    diff = _run_git_diff_fallback(repo_root, ctx_flag, path_args, require_nonblank=True)
    if not diff:
        return ""
    kept, cur, allowed = [], [], True
    for ln in diff.splitlines():
        if ln.startswith("diff --git "):
            if cur and allowed:
                kept.append("\n".join(cur))
            cur = [ln]
            m = _DIFF_GIT_HDR_RE.match(ln)
            allowed = True if not m else (is_path_within((cand := (repo_root / m.group(2).strip('"')).resolve(strict=False)), repo_root) and inspect_path_security(cand, forbidden_segments=forbid) is None)
        else:
            cur.append(ln)
    if cur and allowed:
        kept.append("\n".join(cur))
    filtered = "\n".join(kept)
    raw = filtered.encode("utf-8", errors="replace")
    return raw[:eff_max_b].decode("utf-8", errors="ignore") + f"\n... [diff truncated at {eff_max_b} bytes]" if len(raw) > eff_max_b else filtered


def format_diff_with_real_lines(diff_txt: str) -> list[tuple[str, list[str], int]]:
    """Split unified diff into per-file sections using actual target line numbers (`@@ +new @@`)."""
    sections, cur_file, cur_lines, new_ln = [], None, [], 0

    def _flush() -> None:
        if cur_file and cur_lines:
            sections.append((cur_file, [f"=== FILE: {cur_file} (git diff) ===", *cur_lines], len("\n".join(cur_lines).encode("utf-8", errors="ignore"))))

    for ln in diff_txt.splitlines():
        if ln.startswith("diff --git "):
            _flush()
            m = _DIFF_GIT_HDR_RE.match(ln)
            cur_file, cur_lines, new_ln = (m.group(2).strip('"') if m else "working_tree.patch"), [], 0
        elif ln.startswith("@@ "):
            m = re.search(r"\+(\d+)", ln)
            new_ln = int(m.group(1)) if m else 1
            cur_lines.append(f"# {ln}")
        elif ln.startswith(("+++ ", "--- ", "index ", "new file ", "deleted file ", "old mode ", "new mode ", "\\ ")):
            continue
        elif cur_file is not None and new_ln > 0:
            if ln.startswith("-"):
                cur_lines.append(f"-: {redact_secrets(ln)}")
            else:
                cur_lines.append(f"{new_ln}: {redact_secrets(ln)}")
                new_ln += 1
    _flush()
    return sections
