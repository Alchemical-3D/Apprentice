"""Unified Layer-0 hardened git diff capture, syntax/hunk parsing & water-filling utilities.

Consolidates guarded git subprocesses (`_git_safe_args`: zero hooks, zero fsmonitor,
zero clean/smudge filters) with structural syntax patterns, parent-header resolution,
diff hunk parsing, and water-filling budget math — imports strictly stdlib + Layer-0
(`foundation`, `safety`), with zero Layer-1+ coupling.
"""
from __future__ import annotations

import os
import re
import stat
import subprocess
from pathlib import Path
from typing import Any

from .foundation import is_path_within, safe_subprocess_cwd, subprocess_isolation_kwargs
from .safety import inspect_path_security, is_binary_file, load_forbidden_segments, redact_secrets

# ---------------------------------------------------------------------------
# Section 1: Structural Syntax Patterns, Diff Hunk Parsing & Water-Fill Math
# ---------------------------------------------------------------------------

MD_TABLE_SEP_RE = re.compile(r"^\s*\|?\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)+\|?\s*$")
INI_SEC_RE = re.compile(r"^\[{1,2}([^\[\]]+)\]{1,2}\s*$")
NUM_LINE_PFX_RE = re.compile(r"^(\d+):", re.M)
LINE_NUM_CONTENT_RE = re.compile(r"^(\d+): (.*)$")
JSON_TOP_KEY_RE = re.compile(r'^\s{1,4}"([^"]+)"\s*:')
MD_HDR_RE = re.compile(r"^(#{1,4})\s+(.+?)\s*$")
DIFF_HUNK_RE = re.compile(r"^# @@ ")
PY_HDR_RE = re.compile(r"^\s*(?:async\s+)?(?:def|class)\s+[A-Za-z_]")

GENERIC_SYM_RE = re.compile(
    r"^\s*"
    r"(?:export\s+)?"
    r"(?:default\s+)?"
    r"(?:declare\s+)?"
    r"(?:pub(?:\([^)\n]{1,32}\))?\s+)?"
    r"(?:abstract\s+)?"
    r"(?:unsafe\s+)?"
    r"(?:async\s+)?"
    r"(?:(?:def|class|function|fn|struct|enum|trait|interface|type)\s+"
    r"|impl(?:<[^>\n]{1,64}>)?\s+"
    r"|func\s+(?:\([^)\n]{1,64}\)\s+)?)"
    r"([A-Za-z_][A-Za-z0-9_]*)"
)
SHELL_FN_RE = re.compile(r"^\s*(?:function\s+)?([A-Za-z_][A-Za-z0-9_-]*)\s*\(\)\s*\{")
SHELL_KW_FN_RE = re.compile(r"^\s*function\s+([A-Za-z_][A-Za-z0-9_-]*)\s*(?:\(\)\s*)?\{")


def is_definition_line(line: str, term: str) -> bool:
    """Return True when `line` appears to define symbol/section `term`."""
    esc = re.escape(term)
    if term.startswith("[") and term.endswith("]"):
        return bool(re.match(rf"^\s*{esc}\s*$", line, re.IGNORECASE))
    return bool(
        re.match(
            rf"^\s*(?:export\s+)?(?:async\s+)?(?:def|class|function|fn|func|struct|impl|interface|type|const|let|var)\s+{esc}\b",
            line,
        )
        or re.match(rf"^\s*{esc}\s*(?::[^=]+)?=", line)
        or re.match(rf"^\s*\[{{1,2}}[^\]]*{esc}[^\]]*\]{{1,2}}\s*$", line, re.IGNORECASE)
    )


def parent_header_line(rel: str, lines: list[str], s_ln: int) -> int | None:
    """Return 1-based parent header line for mid-table Markdown, INI/TOML/cfg, or Python def/class blocks."""
    if s_ln <= 1 or s_ln > len(lines):
        return None
    suf, cur = Path(rel).suffix.lower(), lines[s_ln - 1]
    if suf in {".md", ".mdx"}:
        if "|" not in cur:
            return None
        top = s_ln - 1
        while top > 0 and "|" in lines[top - 1]:
            top -= 1
        return (top + 1) if (top + 1 < len(lines) and MD_TABLE_SEP_RE.match(lines[top + 1]) and (top + 1) < s_ln) else None
    if suf in {".toml", ".ini", ".cfg", ".conf"}:
        s_cur = cur.strip()
        if not s_cur or s_cur.startswith(("#", ";")) or INI_SEC_RE.match(s_cur):
            return None
        for k in range(s_ln - 2, -1, -1):
            if (sk := lines[k].strip()) and not sk.startswith(("#", ";")) and INI_SEC_RE.match(sk):
                return k + 1
        return None
    if suf == ".py" and (cur_ind := len(cur) - len(cur.lstrip(" \t"))) > 0 and not PY_HDR_RE.match(cur):
        for k in range(s_ln - 2, max(-1, s_ln - 142), -1):
            if not (sk := lines[k].lstrip(" \t")) or sk.startswith("#"):
                continue
            if (k_ind := len(lines[k]) - len(sk)) < cur_ind:
                if PY_HDR_RE.match(sk):
                    return k + 1
                if k_ind == 0:
                    return None
    return None


def parse_formatted_diff_hunks(diff_lines: list[str]) -> list[dict[str, Any]]:
    """Parse real-line formatted diff section lines (`=== FILE: ...`, `# @@ ...`, `N: ...`, `-: ...`) into hunks."""
    hunks: list[dict[str, Any]] = []
    cur: dict[str, Any] | None = None
    for ln in diff_lines:
        if ln.startswith("=== FILE: "):
            continue
        if ln.startswith("# @@ "):
            if cur is not None:
                hunks.append(cur)
            cur = {"header": ln, "lines": [], "changed_lines": set(), "removed_lines": [], "start_line": None, "end_line": None}
            continue
        if cur is None:
            cur = {"header": "", "lines": [], "changed_lines": set(), "removed_lines": [], "start_line": None, "end_line": None}
        cur["lines"].append(ln)
        if ln.startswith("-: -"):
            cur["removed_lines"].append(ln[4:])
        elif (m := LINE_NUM_CONTENT_RE.match(ln)):
            ln_no = int(m.group(1))
            if cur["start_line"] is None:
                cur["start_line"] = ln_no
            cur["end_line"] = ln_no
            if m.group(2).startswith("+"):
                cur["changed_lines"].add(ln_no)
    if cur is not None and (cur["lines"] or cur["header"]):
        hunks.append(cur)
    return hunks


def truncate_diff_sections(sections: list[tuple[str, list[str], int]], *, max_chars: int) -> str:
    """Render a concise multi-file formatted diff preview capped to `max_chars`."""
    if not sections or max_chars <= 0:
        return ""
    joined = "\n\n".join("\n".join(lines) for _, lines, _ in sections)
    if len(joined) <= max_chars:
        return joined
    suffix = "\n... [diff preview truncated]"
    cut = max(0, max_chars - len(suffix))
    return joined[:cut].rstrip() + suffix


def water_fill_caps(demands: list[int], total_budget: int, *, min_floor: int = 0) -> list[int]:
    """Proportional water-filling allocation: small demands get 100%, surplus flows to larger items."""
    n = len(demands)
    if n == 0 or total_budget <= 0:
        return [0] * n
    norm = [max(0, int(d)) for d in demands]
    if sum(norm) <= total_budget:
        return norm
    alloc = [0] * n
    rem_budget = int(total_budget)
    active = list(range(n))
    while active and rem_budget > 0:
        share = max(min_floor, rem_budget // len(active))
        next_active: list[int] = []
        spent = 0
        for idx in active:
            if norm[idx] <= share:
                alloc[idx] = norm[idx]
                spent += norm[idx]
            else:
                next_active.append(idx)
        if len(next_active) == len(active):
            even = rem_budget // len(active)
            extra = rem_budget - even * len(active)
            for pos, idx in enumerate(active):
                alloc[idx] = min(norm[idx], even + (1 if pos < extra else 0))
            break
        rem_budget = max(0, rem_budget - spent)
        active = next_active
    return alloc


# ---------------------------------------------------------------------------
# Section 2: Hardened Git Status/Diff Discovery & Real-Line Formatting
# ---------------------------------------------------------------------------

_DIFF_GIT_HDR_RE = re.compile(r"^diff --git a/(.+?) b/(.+)$")
_GIT_FILTER_HDR_RE = re.compile(r'^\s*\[filter\s+"([^"\r\n]+)"\]', re.IGNORECASE | re.MULTILINE)
_GIT_CFG_FILTER_CACHE: dict[str, tuple[int, int, tuple[str, ...]]] = {}
_TIER_REVIEW_DIFF_BYTES: dict[str, int] = {
    "S": 65_536,
    "M": 163_840,
    "L": 327_680,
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


_DOC_ONLY_SUFFIXES = frozenset({".md", ".mdx", ".txt", ".rst"})
_LOCKFILE_NAMES = frozenset({
    "package-lock.json", "yarn.lock", "pnpm-lock.yaml", "poetry.lock",
    "cargo.lock", "uv.lock", "gemfile.lock", "composer.lock", "pipfile.lock",
    "go.sum", "flake.lock",
})
_GENERATED_SUFFIXES = frozenset({".lock", ".svg", ".map"})
_MINIFIED_ENDINGS = (".min.js", ".min.css")
_ADDED_DIFF_LINE_RE = re.compile(r"^(\d+):\s*\+(.*)$")


def count_diff_lines(diff_lines: list[str]) -> tuple[int, int]:
    """Count (+added, -removed) lines in formatted real-line diff lines (<0.05 ms)."""
    add_n = sum(1 for ln in diff_lines if _ADDED_DIFF_LINE_RE.match(ln))
    rem_n = sum(1 for ln in diff_lines if ln.startswith("-: -"))
    return add_n, rem_n


def classify_path_diff_skip(fname: str) -> str | None:
    """Single-source-of-truth path triage (<0.05 ms): return skip reason for docs/lockfiles/generated assets, else None."""
    p = Path(fname)
    low_name, suf = p.name.lower(), p.suffix.lower()
    if suf in _DOC_ONLY_SUFFIXES:
        return "doc_only"
    if low_name in _LOCKFILE_NAMES or suf in _GENERATED_SUFFIXES or low_name.endswith(_MINIFIED_ENDINGS):
        return "lockfile_or_generated"
    return None


def triage_diff_manifest(
    repo_root: Path, *, paths: list[Path] | None = None,
) -> tuple[list[Path], list[Path], list[dict[str, Any]], bool]:
    """Fast (<3 ms) diff manifest partition into (code_paths, doc_paths, skipped_entries, had_manifest)."""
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
        elif not entry["exists"]:
            skipped.append({"file": rel, "reason": "deleted_file", "changed_lines": chg_n})
        elif (path_skip := classify_path_diff_skip(rel)) is not None:
            skipped.append({"file": rel, "reason": f"non_code_diff:{path_skip}", "changed_lines": chg_n})
            if path_skip == "doc_only":
                doc_paths.append(cand)
        else:
            code_paths.append(cand)
    return code_paths, doc_paths, skipped, True
