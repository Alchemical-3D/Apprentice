"""ReDoS-proof, iterative directory & glob expansion within repo security boundaries.

Extracted from `safety.py` so path-walking, `.gitignore` pruning, and `MAX_GLOB_FILES`
DoS bounds stay isolated from core credential/boundary security primitives.
"""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Iterable

from .foundation import is_path_within, safe_cwd, strip_dot_slash
from .safety import (
    BINARY_EXTENSIONS,
    FORBIDDEN_CAD_EXTENSIONS,
    SafetyFirewallError,
    check_path_name_security,
    inspect_path_security,
    is_blocked_secret_path,
    load_forbidden_segments,
    parse_context_spec,
    resolve_context_items,
)

MAX_GLOB_FILES = 40
MAX_GLOB_WALK_ENTRIES = 10_000
MAX_GLOB_PATTERN_CHARS = 512
MAX_GLOB_PATTERN_SEGMENTS = 32
MAX_GITIGNORE_BYTES = 65_536
MAX_GITIGNORE_RULES = 256
GLOB_IGNORED_DIRS = frozenset({
    ".git", "__pycache__", "node_modules", ".venv", "venv",
    "dist", "build", ".pytest_cache", ".mypy_cache", ".ruff_cache",
    ".tox", ".eggs", ".hg", ".svn", ".idea", ".vscode",
})
_WIN_DRIVE_RE = re.compile(r"^[A-Za-z]:/")


def has_glob_pattern(spec: str) -> bool:
    """Return True when spec contains glob wildcards (*, ?, or [)."""
    s = (spec or "").strip().replace("\\", "/")
    return ("*" in s) or ("?" in s) or ("[" in s)


def glob_static_base(spec: str) -> str:
    """Return the non-wildcard directory prefix of a normalized spec (for repo checks)."""
    s = (spec or "").strip().replace("\\", "/")
    parts = s.split("/")
    out: list[str] = []
    for part in parts:
        if has_glob_pattern(part):
            break
        out.append(part)
    joined = "/".join(out).rstrip("/")
    return joined or "."


def _parse_glob_segment(pat: str) -> list[tuple[str, Any]]:
    """Parse a single glob segment into non-backtracking tokens (unclosed '[' stays literal)."""
    tokens: list[tuple[str, Any]] = []
    i, n = 0, len(pat)
    while i < n:
        ch = pat[i]
        if ch == "*":
            if not tokens or tokens[-1][0] != "*":
                tokens.append(("*", None))
            i += 1
        elif ch == "?":
            tokens.append(("?", None))
            i += 1
        elif ch == "[":
            j = i + 1
            if j < n and pat[j] in {"!", "^"}:
                j += 1
            if j < n and pat[j] == "]":
                j += 1
            close = pat.find("]", j)
            if close == -1:
                tokens.append(("lit", "["))
                i += 1
                continue
            body = pat[i + 1 : close]
            neg = False
            if body and body[0] in {"!", "^"}:
                neg = True
                body = body[1:]
            singles: set[str] = set()
            ranges: list[tuple[str, str]] = []
            k, bn = 0, len(body)
            while k < bn:
                if k + 2 < bn and body[k + 1] == "-":
                    lo, hi = body[k], body[k + 2]
                    ranges.append((lo, hi) if lo <= hi else (hi, lo))
                    k += 3
                else:
                    singles.add(body[k])
                    k += 1
            tokens.append(("cls", (neg, singles, ranges)))
            i = close + 1
        else:
            tokens.append(("lit", ch))
            i += 1
    return tokens


def _token_matches_char(tok: tuple[str, Any], ch: str) -> bool:
    kind, val = tok
    if kind == "lit":
        return ch == val
    if kind == "?":
        return True
    neg, singles, ranges = val
    hit = (ch in singles) or any(lo <= ch <= hi for lo, hi in ranges)
    return (not hit) if neg else hit


def _segment_matches(seg: str, pat: str) -> bool:
    """Linear-time, ReDoS-proof single-segment glob matcher (never crosses directory boundaries)."""
    if os.name == "nt":
        seg, pat = seg.lower(), pat.lower()
    if pat == "*":
        return True
    if "*" not in pat and "?" not in pat and "[" not in pat:
        return seg == pat
    if "?" not in pat and "[" not in pat and pat.count("*") == 1:
        pre, suf = pat.split("*", 1)
        return len(seg) >= len(pre) + len(suf) and seg.startswith(pre) and seg.endswith(suf)

    tokens = _parse_glob_segment(pat)
    si = ti = 0
    sn, tn = len(seg), len(tokens)
    star_ti = -1
    star_si = 0
    while si < sn:
        if ti < tn and tokens[ti][0] == "*":
            star_ti = ti
            star_si = si
            ti += 1
        elif ti < tn and _token_matches_char(tokens[ti], seg[si]):
            si += 1
            ti += 1
        elif star_ti != -1:
            star_si += 1
            si = star_si
            ti = star_ti + 1
        else:
            return False
    while ti < tn and tokens[ti][0] == "*":
        ti += 1
    return ti == tn


def _normalize_glob_parts(pat_parts: tuple[str, ...]) -> tuple[str, ...]:
    """Collapse redundant consecutive '**' segments into a single '**'."""
    out: list[str] = []
    for seg in pat_parts:
        if seg == "**" and out and out[-1] == "**":
            continue
        out.append(seg)
    return tuple(out)


def _match_glob_parts(rel_parts: tuple[str, ...], pat_parts: tuple[str, ...]) -> bool:
    """Iterative O(|rel| * |pat|) POSIX segment matcher with '**' matching 0+ directories (zero RecursionError)."""
    norm_pat = _normalize_glob_parts(pat_parts)
    n_pat = len(norm_pat)
    dp = [False] * (n_pat + 1)
    dp[0] = True
    for pi in range(n_pat):
        if norm_pat[pi] == "**" and dp[pi]:
            dp[pi + 1] = True

    for seg in rel_parts:
        nxt = [False] * (n_pat + 1)
        for pi in range(n_pat):
            token = norm_pat[pi]
            if token == "**":
                if dp[pi] or dp[pi + 1] or nxt[pi]:
                    nxt[pi + 1] = True
            elif dp[pi] and _segment_matches(seg, token):
                nxt[pi + 1] = True
        for pi in range(n_pat):
            if norm_pat[pi] == "**" and nxt[pi]:
                nxt[pi + 1] = True
        dp = nxt
        if not any(dp):
            return False
    return dp[n_pat]


def _load_root_gitignore(base_root: Path) -> list[tuple[bool, bool, bool, tuple[str, ...]]]:
    """Load lightweight pure-stdlib rules from root `.gitignore` (NEVER used for security; 0 overhead if absent)."""
    gi_path = base_root / ".gitignore"
    try:
        if gi_path.is_symlink():
            gi_res = gi_path.resolve(strict=False)
            forbid = load_forbidden_segments(base_root)
            if not is_path_within(gi_res, base_root) or is_blocked_secret_path(gi_res, forbidden_segments=forbid):
                return []
        if not gi_path.is_file():
            return []
        st = gi_path.stat()
        if st.st_size <= 0 or st.st_size > MAX_GITIGNORE_BYTES:
            return []
        raw_text = gi_path.read_text(encoding="utf-8", errors="replace")
    except (OSError, RuntimeError):
        return []

    rules: list[tuple[bool, bool, bool, tuple[str, ...]]] = []
    for raw_line in raw_text.splitlines():
        line = raw_line.rstrip("\r\n")
        if not line:
            continue
        while line.endswith(" ") and not line.endswith("\\ "):
            line = line[:-1]
        if not line or line.startswith("#"):
            continue
        negated = False
        if line.startswith("!"):
            negated = True
            line = line[1:]
        elif line.startswith(("\\#", "\\!")):
            line = line[1:]
        if not line or len(line) > 256:
            continue

        dir_only = line.endswith("/")
        if dir_only:
            line = line.rstrip("/")
        if not line:
            continue

        anchored = line.startswith("/")
        if anchored:
            line = line.lstrip("/")
        if "/" in line:
            anchored = True
        parts = _normalize_glob_parts(tuple(seg for seg in line.split("/") if seg and seg != "."))
        if not parts or len(parts) > 16:
            continue
        rules.append((negated, dir_only, anchored, parts))
        if len(rules) >= MAX_GITIGNORE_RULES:
            break
    return rules


def _is_gitignored(
    rel_parts: tuple[str, ...],
    *,
    is_dir: bool,
    rules: list[tuple[bool, bool, bool, tuple[str, ...]]],
) -> bool:
    """Evaluate root `.gitignore` rules in order for a relative POSIX path (never overrides security firewall)."""
    if not rules or not rel_parts:
        return False
    basename = rel_parts[-1]
    ignored = False
    for negated, dir_only, anchored, pat_parts in rules:
        if dir_only and not is_dir:
            continue
        if anchored:
            matched = _match_glob_parts(rel_parts, pat_parts)
        elif len(pat_parts) == 1:
            matched = _segment_matches(basename, pat_parts[0])
        else:
            matched = _match_glob_parts(rel_parts, ("**", *pat_parts))
        if matched:
            ignored = not negated
    return ignored


def _walk_safe_repo_files(
    walk_root: Path,
    *,
    base_root: Path,
    forbid: frozenset[str],
    pat_parts: tuple[str, ...] | None,
    recursive: bool,
    max_walk_entries: int,
    gitignore_rules: list[tuple[bool, bool, bool, tuple[str, ...]]] | None = None,
) -> tuple[list[tuple[str, Path]], bool, int]:
    """Deterministically walk `walk_root` iteratively (0 RecursionError) with pruning, cycle guard, secret filtering, and containment."""
    matched: list[tuple[str, Path]] = []
    walked = 0
    walk_capped = False
    boundary_rejected = 0
    norm_pat = _normalize_glob_parts(pat_parts) if pat_parts is not None else None
    gi_rules = gitignore_rules or []

    try:
        walk_res = walk_root.resolve(strict=False)
        walk_rel_prefix = walk_res.relative_to(base_root).parts
    except (ValueError, OSError, RuntimeError):
        return [], False, 1

    visited_dirs: set[tuple[int, int]] = set()
    try:
        root_st = os.stat(walk_res)
        visited_dirs.add((root_st.st_dev, root_st.st_ino))
    except OSError:
        pass

    stack: list[tuple[Path, tuple[str, ...]]] = [(walk_res, ())]
    while stack and not walk_capped:
        cur_dir, rel_prefix = stack.pop()
        try:
            with os.scandir(cur_dir) as it:
                entries = sorted(it, key=lambda e: e.name)
        except OSError:
            continue
        sub_dirs: list[tuple[Path, tuple[str, ...]]] = []
        for entry in entries:
            walked += 1
            if walked > max_walk_entries:
                walk_capped = True
                break
            name = entry.name
            name_low = name.lower()
            rel_parts = (*rel_prefix, name)
            full_rel_parts = (*walk_rel_prefix, *rel_parts)
            try:
                is_sym = entry.is_symlink()
            except OSError:
                continue

            if is_sym:
                entry_p = Path(entry.path)
                try:
                    target_res = entry_p.resolve(strict=False)
                except (OSError, RuntimeError):
                    continue
                if not is_path_within(target_res, base_root):
                    if norm_pat is None or _match_glob_parts(rel_parts, norm_pat):
                        boundary_rejected += 1
                    continue
                try:
                    if target_res.is_dir() or not target_res.is_file():
                        continue
                except OSError:
                    continue
                if is_blocked_secret_path(entry_p, forbidden_segments=forbid):
                    continue
                suf_low = target_res.suffix.lower()
                if suf_low in BINARY_EXTENSIONS or entry_p.suffix.lower() in BINARY_EXTENSIONS:
                    continue
                if norm_pat is not None and not _match_glob_parts(rel_parts, norm_pat):
                    continue
                try:
                    target_rel_parts = target_res.relative_to(base_root).parts
                except ValueError:
                    continue
                if gi_rules and (
                    _is_gitignored(full_rel_parts, is_dir=False, rules=gi_rules)
                    or _is_gitignored(target_rel_parts, is_dir=False, rules=gi_rules)
                ):
                    continue
                matched.append(("/".join(target_rel_parts), target_res))
                continue

            try:
                is_dir = entry.is_dir(follow_symlinks=False)
            except OSError:
                continue
            if is_dir:
                if name_low in GLOB_IGNORED_DIRS or name_low in forbid:
                    continue
                if gi_rules and _is_gitignored(full_rel_parts, is_dir=True, rules=gi_rules):
                    continue
                if recursive:
                    try:
                        st = entry.stat(follow_symlinks=False)
                        dev_ino = (st.st_dev, st.st_ino)
                    except OSError:
                        continue
                    if dev_ino in visited_dirs:
                        continue
                    visited_dirs.add(dev_ino)
                    sub_dirs.append((cur_dir / name, rel_parts))
                continue

            try:
                if not entry.is_file(follow_symlinks=False):
                    continue
            except OSError:
                continue

            if norm_pat is not None and not _match_glob_parts(rel_parts, norm_pat):
                continue
            dot = name_low.rfind(".")
            suf_low = name_low[dot:] if dot > 0 else ""
            if suf_low in BINARY_EXTENSIONS or suf_low in FORBIDDEN_CAD_EXTENSIONS:
                continue
            res_p = cur_dir / name
            if name_low in forbid or check_path_name_security(res_p) is not None:
                continue
            if gi_rules and _is_gitignored(full_rel_parts, is_dir=False, rules=gi_rules):
                continue
            matched.append(("/".join(full_rel_parts), res_p))

        if sub_dirs and not walk_capped:
            stack.extend(reversed(sub_dirs))

    return matched, walk_capped, boundary_rejected


def expand_read_specs(
    specs: Iterable[str],
    *,
    repo_root: Path | None = None,
    max_files: int | None = None,
    max_walk_entries: int = MAX_GLOB_WALK_ENTRIES,
) -> dict[str, Any]:
    """Expand file, directory, and glob specs safely within `repo_root` with deterministic bounds."""
    repo_res = repo_root.resolve(strict=False) if repo_root is not None else None
    raw_cwd = safe_cwd()
    cwd_res = raw_cwd.resolve(strict=False) if raw_cwd is not None else None
    base_root = repo_res if repo_res is not None else cwd_res
    forbid = load_forbidden_segments(repo_res)
    gi_rules: list[tuple[bool, bool, bool, tuple[str, ...]]] | None = None

    exact_raw_specs: list[str] = []
    exact_roots: list[str] = []
    expanded_map: dict[Path, str] = {}
    roots: list[str] = []
    was_expanded = False
    walk_capped = False

    def _require_base(raw_label: str) -> Path:
        if base_root is None:
            raise SafetyFirewallError(
                f"[MISSING_REPO] Relative path {raw_label!r} requires explicit `repo` (process cwd unavailable)."
            )
        return base_root

    def _get_gitignore(b_root: Path) -> list[tuple[bool, bool, bool, tuple[str, ...]]]:
        nonlocal gi_rules
        if gi_rules is None:
            gi_rules = _load_root_gitignore(b_root)
        return gi_rules

    for raw in specs:
        raw_s = (raw or "").strip()
        if not raw_s:
            continue
        if "\x00" in raw_s:
            raise SafetyFirewallError("[SAFETY_FIREWALL] NUL byte rejected in path spec.")
        norm_s = raw_s.replace("\\", "/")

        is_glob = has_glob_pattern(norm_s)
        if is_glob and "*" not in norm_s and "?" not in norm_s:
            try:
                lit_p = Path(os.path.expanduser(norm_s))
                if not lit_p.is_absolute() and base_root is not None:
                    lit_p = base_root / lit_p
                if lit_p.is_file():
                    is_glob = False
            except OSError:
                pass

        is_dir_spec = False
        if not is_glob:
            if norm_s in {".", "./"} or norm_s.endswith("/"):
                is_dir_spec = True
            else:
                path_part, line_slice = parse_context_spec(raw_s)
                if line_slice is None and path_part:
                    cand_dir = Path(os.path.expanduser(path_part.replace("\\", "/")))
                    if not cand_dir.is_absolute() and base_root is not None:
                        cand_dir = base_root / cand_dir
                    try:
                        if cand_dir.exists() and cand_dir.is_dir():
                            is_dir_spec = True
                    except OSError:
                        pass

        if not is_glob and not is_dir_spec:
            exact_raw_specs.append(raw_s)
            exact_roots.append(strip_dot_slash(norm_s))
            continue

        was_expanded = True
        b_root = _require_base(raw)
        clean_norm = norm_s
        while clean_norm.startswith("./") and len(clean_norm) > 2:
            clean_norm = clean_norm[2:]
        raw_parts = [seg for seg in clean_norm.split("/") if seg]
        if ".." in raw_parts:
            raise SafetyFirewallError(
                f"[REPO_BOUNDARY] Path traversal '..' rejected in directory/glob spec: {raw!r}"
            )
        roots.append(clean_norm)

        if is_dir_spec:
            dir_str = "." if clean_norm in {".", "./"} else clean_norm.rstrip("/")
            cand = Path(os.path.expanduser(dir_str))
            if not cand.is_absolute():
                cand = b_root / cand
            try:
                cand_res = cand.resolve(strict=False)
            except (OSError, RuntimeError) as exc:
                raise SafetyFirewallError(f"[SAFETY_FIREWALL] Cyclic or unresolvable directory: {raw}") from exc
            if not is_path_within(cand_res, b_root):
                raise SafetyFirewallError(
                    f"[REPO_BOUNDARY] Directory escapes target repo {b_root}: {raw}"
                )
            if reason := inspect_path_security(cand, forbidden_segments=forbid):
                raise SafetyFirewallError(f"[SAFETY_FIREWALL] {reason}")
            try:
                cand_exists = cand.exists()
            except OSError:
                cand_exists = False
            if not cand_exists:
                raise SafetyFirewallError(f"[MISSING_FILE] Directory not found: {cand}")
            if not cand_res.is_dir():
                raise SafetyFirewallError(f"[MISSING_FILE] Path is not a directory: {cand}")
            rel_dir_parts = cand_res.relative_to(b_root).parts
            if any(part.lower() in GLOB_IGNORED_DIRS for part in rel_dir_parts):
                continue
            found, capped, _rej = _walk_safe_repo_files(
                cand, base_root=b_root, forbid=forbid, pat_parts=None,
                recursive=True, max_walk_entries=max_walk_entries,
                gitignore_rules=_get_gitignore(b_root),
            )
            walk_capped = walk_capped or capped
            for rel_p, res_p in found:
                expanded_map.setdefault(res_p, rel_p)
            continue

        if len(clean_norm) > MAX_GLOB_PATTERN_CHARS:
            continue
        is_abs_glob = clean_norm.startswith(("~", "/")) or bool(_WIN_DRIVE_RE.match(clean_norm))
        split_parts = clean_norm.split("/")
        first_wild = next((i for i, seg in enumerate(split_parts) if has_glob_pattern(seg)), len(split_parts))
        static_prefix_parts = split_parts[:first_wild]
        glob_parts = _normalize_glob_parts(tuple(seg for seg in split_parts[first_wild:] if seg and seg != "."))
        if not glob_parts:
            glob_parts = ("*",)
        if len(glob_parts) > MAX_GLOB_PATTERN_SEGMENTS:
            continue

        if is_abs_glob:
            prefix_str = "/".join(static_prefix_parts)
            if not prefix_str or prefix_str == "~":
                raise SafetyFirewallError(
                    f"[REPO_BOUNDARY] Broad absolute/home glob outside repo rejected: {raw!r}"
                )
            walk_root = Path(os.path.expanduser(prefix_str))
        else:
            rel_static = [seg for seg in static_prefix_parts if seg and seg != "."]
            walk_root = b_root.joinpath(*rel_static) if rel_static else b_root

        try:
            walk_res = walk_root.resolve(strict=False)
        except (OSError, RuntimeError):
            continue
        if not is_path_within(walk_res, b_root):
            raise SafetyFirewallError(
                f"[REPO_BOUNDARY] Glob pattern escapes target repo {b_root}: {raw!r}"
            )
        if reason := inspect_path_security(walk_root, forbidden_segments=forbid):
            raise SafetyFirewallError(f"[SAFETY_FIREWALL] {reason}")
        try:
            if not walk_root.exists() or not walk_res.is_dir():
                continue
        except OSError:
            continue
        rel_walk_parts = walk_res.relative_to(b_root).parts
        if any(part.lower() in GLOB_IGNORED_DIRS for part in rel_walk_parts):
            continue

        recursive = ("**" in glob_parts) or (len(glob_parts) > 1)
        found, capped, boundary_rej = _walk_safe_repo_files(
            walk_root, base_root=b_root, forbid=forbid, pat_parts=glob_parts,
            recursive=recursive, max_walk_entries=max_walk_entries,
            gitignore_rules=_get_gitignore(b_root),
        )
        walk_capped = walk_capped or capped
        if not found and boundary_rej > 0:
            raise SafetyFirewallError(
                f"[REPO_BOUNDARY] Glob pattern {raw!r} matched only out-of-repo symlink(s)."
            )
        for rel_p, res_p in found:
            expanded_map.setdefault(res_p, rel_p)

    # Batch-resolve all exact specs in one pass (avoids N× .apprentice.json config reads).
    exact_items = resolve_context_items(exact_raw_specs, repo_root=repo_root, require_exists=True) if exact_raw_specs else []

    if not was_expanded:
        return {
            "context_items": exact_items,
            "was_expanded": False,
            "expanded_files_count": 0,
            "total_matched_count": len(exact_items),
            "truncated_file_count": 0,
            "walk_capped": False,
            "roots": [],
        }

    exact_by_path: dict[Path, tuple[int, int] | None] = {}
    for p, lslice in exact_items:
        if p not in exact_by_path or (exact_by_path[p] is None and lslice is not None):
            exact_by_path[p] = lslice

    for p in exact_by_path:
        expanded_map.pop(p, None)

    sorted_expanded = sorted(expanded_map.items(), key=lambda kv: kv[1])
    eff_max = MAX_GLOB_FILES if max_files is None else max_files
    cap = max(1, int(eff_max))
    glob_slots = max(0, cap - len(exact_by_path))
    selected_expanded = sorted_expanded[:glob_slots]
    truncated_file_count = max(0, len(sorted_expanded) - len(selected_expanded))

    def _posix_sort_key(p: Path) -> str:
        if base_root is not None:
            try:
                return p.relative_to(base_root).as_posix()
            except ValueError:
                pass
        return p.as_posix()

    combined_pairs: list[tuple[str, Path, tuple[int, int] | None]] = [
        (_posix_sort_key(p), p, lslice) for p, lslice in exact_by_path.items()
    ]
    combined_pairs.extend((rel_p, res_p, None) for res_p, rel_p in selected_expanded)
    combined_pairs.sort(key=lambda item: item[0])
    combined = [(p, lslice) for _, p, lslice in combined_pairs]

    all_roots = [*exact_roots, *roots]
    return {
        "context_items": combined,
        "was_expanded": True,
        "expanded_files_count": len(combined),
        "total_matched_count": len(exact_by_path) + len(sorted_expanded),
        "truncated_file_count": truncated_file_count,
        "walk_capped": walk_capped,
        "roots": all_roots,
    }
