"""Fail-closed safety firewalls for Apprentice.

Enforces:
  1. Loopback-only inference endpoints (127.0.0.1 / localhost / ::1).
  2. Binary/CAD file guard (.step/.stp/.stl/.3mf/.iges/.igs/.fcstd blocked).
  3. Zero credential/secret file access (.env*, private keys, token/oauth JSONs).
  4. Single-repo containment & configurable workspace forbidden path segments
     (loaded from env or `.apprentice.json` — zero hardcoded private client names).
  5. Safe isolated staging directory resolution (rejecting bare TMPDIR or repo roots).
  6. User-owned external validator registry (`~/.config/apprentice/validators.json`
     ONLY — UID-owned, non-symlink, non-group/world-writable; NEVER loaded from repo).
"""
from __future__ import annotations

import json, math, os, re, shlex, stat, subprocess, tempfile, urllib.parse
from pathlib import Path
from typing import Any, Iterable

from ._hook_io import (
    CONTEXT_SLICE_RE,
    MAX_CONFIG_FILE_BYTES,
    MAX_JSON_DICT_BYTES,
    is_path_within,
    is_symlink_or_junction,
    load_apprentice_config,
    match_context_slice as _match_context_slice,
    read_bounded_json_file,
    read_json_dict,
    resolve_cache_base,
    safe_cwd,
    strip_context_slice,
    strip_dot_slash,
)

LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
FORBIDDEN_CAD_EXTENSIONS = frozenset({".step", ".stp", ".stl", ".3mf", ".iges", ".igs", ".fcstd"})

BINARY_EXTENSIONS = frozenset({
    ".png", ".jpg", ".jpeg", ".gif", ".webp", ".ico", ".bmp", ".tif", ".tiff", ".psd",
    ".pdf", ".zip", ".tar", ".gz", ".bz2", ".xz", ".7z", ".rar", ".whl", ".jar", ".class",
    ".pyc", ".pyo", ".so", ".dll", ".dylib", ".exe", ".o", ".a", ".lib", ".wasm",
    ".sqlite", ".sqlite3", ".db", ".bin", ".dat", ".gguf", ".onnx", ".pt", ".pth", ".safetensors",
    ".mp3", ".mp4", ".wav", ".flac", ".avi", ".mov", ".mkv", ".ttf", ".otf", ".woff", ".woff2",
})

DEFAULT_FORBIDDEN_DIRS = frozenset({".ssh", ".gnupg", ".aws", "credentials"})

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

PRIVATE_KEY_PREFIXES = ("id_rsa", "id_ed25519", "id_ecdsa", "id_dsa", "id_xmss")
SECRET_EXTENSIONS = frozenset({".pem", ".key", ".p12", ".pfx", ".kdbx"})
SECRET_FILENAMES = frozenset(
    {".netrc", "_netrc", ".git-credentials", ".npmrc", ".pypirc", "mcp_config.json"}
)
SECRET_NAME_MARKER_RE = re.compile(
    r"(?:^|[^a-z0-9])(?:secrets?|oauth|tokens?|credentials?|private[_-]?key|local-identity|cloud-account)(?:$|[^a-z0-9])",
    re.IGNORECASE,
)
SECRET_TEXT_EXTENSIONS = frozenset(
    {".json", ".yaml", ".yml", ".toml", ".ini", ".cfg", ".conf", ".txt"}
)

VALIDATOR_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,47}$")


class SafetyFirewallError(ValueError):
    """Raised when a URL, file path, validator config, or staging target violates a safety boundary."""


def validate_loopback_url(url: str) -> str:
    """Ensure inference URL targets strictly http:// on loopback."""
    raw = (url or "").strip().rstrip("/")
    if not raw:
        raise SafetyFirewallError("[LOOPBACK_REQUIRED] Empty inference API URL.")
    parsed = urllib.parse.urlparse(raw)
    host = (parsed.hostname or "").lower()
    if parsed.scheme != "http" or host not in LOOPBACK_HOSTS:
        raise SafetyFirewallError(
            f"[LOOPBACK_REQUIRED] Refusing non-loopback endpoint: {url!r}"
        )
    if parsed.username or parsed.password:
        raise SafetyFirewallError("[LOOPBACK_REQUIRED] Credentials in URL rejected.")
    return raw


def sanitize_exec_path(raw_path: str, repo_root: Path | None = None) -> str:
    """Drop empty, relative ('.'), and untrusted repo-local entries from PATH to prevent binary hijacking."""
    repo_res = repo_root.resolve(strict=False) if repo_root is not None else None
    safe_entries: list[str] = []
    for raw_entry in (raw_path or "").split(os.pathsep):
        entry = raw_entry.strip()
        if not entry or entry in {".", "./"}:
            continue
        p = Path(entry)
        if not p.is_absolute():
            continue
        if repo_res is not None and is_path_within(p, repo_res):
            continue
        safe_entries.append(entry)
    return os.pathsep.join(safe_entries) or "/usr/bin:/bin"


UNTRUSTED_REPO_VALIDATOR_FILES = (".apprentice-validators.json",)


def has_untrusted_repo_validators(repo_root: Path | None) -> bool:
    """Return True if a repo attempts to declare forbidden validators (`.apprentice.json` or `.apprentice-validators.json`)."""
    if repo_root is None:
        return False
    for fname in UNTRUSTED_REPO_VALIDATOR_FILES:
        if os.path.lexists(repo_root / fname):
            return True
    cfg = repo_root / ".apprentice.json"
    if not os.path.lexists(cfg) or is_symlink_or_junction(cfg):
        return False
    data, err = read_bounded_json_file(cfg)
    return err is None and isinstance(data, dict) and "validators" in data


def load_forbidden_segments(repo_root: Path | None = None) -> frozenset[str]:
    """Load optional `.apprentice.json` / env forbidden path segments without hardcoding private names."""
    segs = set(DEFAULT_FORBIDDEN_DIRS)
    env_raw = os.environ.get("APPRENTICE_FORBIDDEN_SEGMENTS", "").strip()
    if env_raw:
        for tok in env_raw.split(","):
            clean = tok.strip().lower()
            if clean:
                segs.add(clean)

    data = load_apprentice_config(repo_root)
    for key in ("forbidden_segments", "forbidden_dirs"):
        raw = data.get(key)
        if isinstance(raw, list):
            for item in raw:
                if isinstance(item, str) and item.strip():
                    segs.add(item.strip().lower())
    return frozenset(segs)


def _check_path_name_security(cand: Path) -> str | None:
    """Check filename/extension/credential markers on a single Path candidate."""
    name_low = cand.name.lower()
    suffix_low = cand.suffix.lower()

    if suffix_low in FORBIDDEN_CAD_EXTENSIONS:
        return f"ZERO_ADHOC_CAD_PARSING blocks raw CAD/mesh file: {cand.name}"

    if (
        name_low == ".env"
        or name_low.startswith(".env.")
        or (suffix_low == ".env" and not name_low.endswith((".example.env", ".sample.env", ".template.env")))
    ):
        return f"Credential file blocked: {cand.name}"

    if name_low in SECRET_FILENAMES or suffix_low in SECRET_EXTENSIONS:
        return f"Secret/key file blocked: {cand.name}"

    if any(name_low.startswith(pref) for pref in PRIVATE_KEY_PREFIXES) and suffix_low != ".pub":
        return f"Private SSH key blocked: {cand.name}"

    if suffix_low in SECRET_TEXT_EXTENSIONS and SECRET_NAME_MARKER_RE.search(cand.stem):
        return f"Potential credential config blocked: {cand.name}"

    return None


def inspect_path_security(
    raw_path: str | Path,
    *,
    forbidden_segments: frozenset[str] | None = None,
) -> str | None:
    """Return a concise violation reason if path is blocked, else None."""
    p = Path(os.path.expanduser(str(raw_path)))
    try:
        res = p.resolve(strict=False)
    except (OSError, RuntimeError):
        return f"Unresolvable or cyclic symlink path blocked: {raw_path}"
    forbid = forbidden_segments if forbidden_segments is not None else load_forbidden_segments()

    if reason := _check_path_name_security(res):
        return reason
    if p.name != res.name and (reason := _check_path_name_security(p)):
        return reason

    for candidate in (p, res):
        parts_low = {part.lower() for part in candidate.parts}
        hit = parts_low & forbid
        if hit:
            return f"Forbidden path segment {sorted(hit)} in {raw_path}"

    return None


def is_blocked_secret_path(
    raw_path: str | Path,
    *,
    forbidden_segments: frozenset[str] | None = None,
) -> bool:
    """Return True when path is blocked by Apprentice secret/CAD/forbidden-segment firewalls."""
    return inspect_path_security(raw_path, forbidden_segments=forbidden_segments) is not None


def detect_text_encoding(path: Path, *, sample_bytes: int = 8192) -> str | None:
    """Return text encoding ('utf-8', 'utf-8-sig', 'utf-16', 'utf-32') or None if binary."""
    if path.suffix.lower() in BINARY_EXTENSIONS:
        return None
    try:
        with path.open("rb") as fh:
            sample = fh.read(sample_bytes)
    except OSError:
        return None
    if not sample:
        return "utf-8"
    if sample.startswith((b"\xff\xfe\x00\x00", b"\x00\x00\xfe\xff")):
        return "utf-32"
    if sample.startswith((b"\xff\xfe", b"\xfe\xff")):
        return "utf-16"
    if b"\x00" in sample:
        return None
    return "utf-8-sig" if sample.startswith(b"\xef\xbb\xbf") else "utf-8"


def is_binary_file(path: Path, *, sample_bytes: int = 8192) -> bool:
    """Return True when path has a known binary extension or NUL bytes (non-UTF-16/32)."""
    return detect_text_encoding(path, sample_bytes=sample_bytes) is None


def parse_context_spec(spec: str) -> tuple[str, tuple[int, int] | None]:
    """Parse 'path/to/file.py#L10-L40' or 'path/to/file.py:10-40' into (path_str, (start, end) | None)."""
    path_part, m = _match_context_slice(spec)
    if m is None:
        return path_part, None
    start, end = int(m.group("start")), int(m.group("end") or m.group("start"))
    if start < 1 or end < start:
        raise SafetyFirewallError(f"Invalid line slice in {spec!r} (start={start}, end={end}).")
    return path_part, (start, end)


def resolve_context_items(
    specs: Iterable[str],
    *,
    repo_root: Path | None = None,
    require_exists: bool = True,
) -> list[tuple[Path, tuple[int, int] | None]]:
    """Validate and resolve file/slice specs, enforcing security and repo containment."""
    repo_res = repo_root.resolve(strict=False) if repo_root is not None else None
    allow_outside = os.environ.get("APPRENTICE_ALLOW_OUTSIDE_REPO", "").strip().lower() in {"1", "true", "yes"}
    extra_roots = [
        Path(os.path.expanduser(p.strip())).resolve(strict=False)
        for p in os.environ.get("APPRENTICE_ALLOW_PATHS", "").split(os.pathsep)
        if p.strip()
    ]
    raw_cwd = safe_cwd()
    cwd_res = raw_cwd.resolve(strict=False) if raw_cwd is not None else None
    forbid = load_forbidden_segments(repo_res)
    items: list[tuple[Path, tuple[int, int] | None]] = []

    def _to_resolved(path_str: str, raw_label: str) -> Path:
        p = Path(os.path.expanduser(path_str))
        if not p.is_absolute():
            base_dir = repo_res if repo_res is not None else cwd_res
            if base_dir is None:
                raise SafetyFirewallError(
                    f"[MISSING_REPO] Relative path {raw_label!r} requires explicit `repo` (process cwd unavailable)."
                )
            p = base_dir / p
        return p.resolve(strict=False)

    def _in_boundary(res_p: Path) -> bool:
        if repo_res is not None:
            return is_path_within(res_p, repo_res)
        return allow_outside or (cwd_res is not None and is_path_within(res_p, cwd_res)) or any(is_path_within(res_p, r) for r in extra_roots)

    for raw in specs:
        raw_s = (raw or "").strip()
        if not raw_s:
            continue
        if ":" in raw_s and "#l" not in raw_s.lower():
            lit_res = _to_resolved(raw_s, raw)
            if _in_boundary(lit_res) and not inspect_path_security(lit_res, forbidden_segments=forbid) and lit_res.is_file():
                items.append((lit_res, None))
                continue
        path_part, line_slice = parse_context_spec(raw_s)
        if not path_part:
            continue
        res = _to_resolved(path_part, raw)

        reason = inspect_path_security(res, forbidden_segments=forbid)
        if reason:
            raise SafetyFirewallError(f"[SAFETY_FIREWALL] {reason}")

        if repo_res is not None:
            if not is_path_within(res, repo_res):
                raise SafetyFirewallError(
                    f"[REPO_BOUNDARY] Path escapes target repo {repo_res}: {raw}"
                )
        elif not _in_boundary(res):
            raise SafetyFirewallError(
                f"[REPO_BOUNDARY] Path outside cwd {cwd_res or '<unavailable>'} without `repo` or APPRENTICE_ALLOW_PATHS: {raw}"
            )
        if require_exists and not res.is_file():
            raise SafetyFirewallError(f"[MISSING_FILE] File not found: {res}")

        items.append((res, line_slice))
    return items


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
                # Unclosed '[' is treated safely as literal character (fail-safe, zero regex error).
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
    # Fast path for single '*' patterns (e.g. '*.py', 'test_*.py', 'prefix*')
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
    """Load lightweight pure-stdlib rules from root `.gitignore` (NEVER used for security; 0 overhead if absent).

    Returns list of `(negated, dir_only, anchored, pat_parts)` tuples.
    """
    gi_path = base_root / ".gitignore"
    try:
        if gi_path.is_symlink():
            gi_res = gi_path.resolve(strict=False)
            if not is_path_within(gi_res, base_root) or is_blocked_secret_path(gi_res):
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
        # Strip unescaped trailing spaces
        while line.endswith(" ") and not line.endswith("\\ "):
            line = line[:-1]
        if not line:
            continue
        if line.startswith("#"):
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
                # Never descend into symlinked directories; only allow file symlinks resolving inside base_root.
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
                # Unconditional secret/CAD firewall checks BOTH symlink name and resolved target
                if is_blocked_secret_path(entry_p, forbidden_segments=forbid) or is_blocked_secret_path(
                    target_res, forbidden_segments=forbid
                ):
                    continue
                suf_low = target_res.suffix.lower()
                if (
                    suf_low in BINARY_EXTENSIONS
                    or suf_low in FORBIDDEN_CAD_EXTENSIONS
                    or entry_p.suffix.lower() in BINARY_EXTENSIONS
                    or entry_p.suffix.lower() in FORBIDDEN_CAD_EXTENSIONS
                ):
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
                # Unconditional pruning of VCS/vendor/build and forbidden dirs
                if name_low in GLOB_IGNORED_DIRS or name_low in forbid:
                    continue
                # Lightweight root .gitignore directory pruning (never overrides security)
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
            # Regular file inside verified canonical cur_dir (0 symlinks in ancestors) -> 0 extra resolve() syscalls!
            res_p = cur_dir / name
            if name_low in forbid or _check_path_name_security(res_p) is not None:
                continue
            if gi_rules and _is_gitignored(full_rel_parts, is_dir=False, rules=gi_rules):
                continue
            rel_base = "/".join(full_rel_parts)
            matched.append((rel_base, res_p))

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
    """Expand file, directory, and glob specs safely within `repo_root` with deterministic bounds.

    Exact single/multi-file specs delegate directly to `resolve_context_items` with zero behavioral change.
    Directory and glob specs normalize Windows backslashes, reject traversal/out-of-repo roots, prune
    build/VCS/vendor/gitignored dirs, unconditionally exclude binaries/secrets/out-of-repo symlinks,
    deduplicate and sort deterministically in POSIX order, and enforce `max_files`.
    """
    repo_res = repo_root.resolve(strict=False) if repo_root is not None else None
    raw_cwd = safe_cwd()
    cwd_res = raw_cwd.resolve(strict=False) if raw_cwd is not None else None
    base_root = repo_res if repo_res is not None else cwd_res
    forbid = load_forbidden_segments(repo_res)
    gi_rules: list[tuple[bool, bool, bool, tuple[str, ...]]] | None = None

    exact_items: list[tuple[Path, tuple[int, int] | None]] = []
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
            # Literal filename containing '[' (e.g. data[1].txt) stays exact when it exists as a regular file.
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
            exact_items.extend(resolve_context_items([raw_s], repo_root=repo_root, require_exists=True))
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

        # Glob pattern expansion with pathological complexity guard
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

    # Deduplicate exact items cleanly (preserve line slice if specified) and exclude them from glob cap consumption.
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


def _has_unsafe_symlink_component(path: Path) -> bool:
    """Reject symlinks on path or its non-system ancestors (preserving OS /var -> /private/var)."""
    if path.is_absolute():
        cur = path
    else:
        base_cwd = safe_cwd()
        cur = (base_cwd / path) if base_cwd is not None else path
    os_roots = {Path("/"), Path("/var"), Path("/tmp"), Path("/etc")}
    for cand in (cur, *cur.parents):
        if cand in os_roots or cand.parent == cand:
            break
        if cand.is_symlink() or (hasattr(cand, "is_junction") and cand.is_junction()):
            return True
    return False


def resolve_user_validators_path() -> Path:
    """Return user-owned validator registry path (APPRENTICE_VALIDATORS_CONFIG or ~/.config/apprentice/validators.json)."""
    env_p = os.environ.get("APPRENTICE_VALIDATORS_CONFIG", "").strip()
    if env_p:
        return Path(os.path.expanduser(env_p))
    return Path.home() / ".config" / "apprentice" / "validators.json"


def load_user_validators_config(*, config_path: Path | None = None) -> dict[str, dict[str, Any]]:
    """Load user-owned external validators strictly fail-closed (UID, non-symlink, mode 0600/0644 non-group/world-writable).

    Returns `{name: spec}` or `{}` if config file does not exist.
    Raises `SafetyFirewallError` on symlink, foreign UID, group/world-writable file,
    world-writable parent directory, or invalid schema.
    """
    raw_path = config_path if config_path is not None else resolve_user_validators_path()
    # Check symlink on target and non-system ancestors BEFORE exists() so dangling symlinks are also rejected!
    if raw_path.is_symlink() or _has_unsafe_symlink_component(raw_path):
        raise SafetyFirewallError(
            f"[VALIDATOR_CONFIG_UNSAFE] Refusing symlinked validators config or ancestor: {raw_path}"
        )
    if not raw_path.exists():
        return {}

    try:
        st = os.lstat(raw_path)
    except OSError as exc:
        raise SafetyFirewallError(f"[VALIDATOR_CONFIG_UNSAFE] Cannot stat {raw_path}: {exc}") from exc

    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
        raise SafetyFirewallError(f"[VALIDATOR_CONFIG_UNSAFE] Validators config is not a regular file: {raw_path}")

    if hasattr(os, "getuid"):
        my_uid = os.getuid()
        if st.st_uid != my_uid:
            raise SafetyFirewallError(
                f"[VALIDATOR_CONFIG_UNSAFE] Validators config owned by uid {st.st_uid} != {my_uid}: {raw_path}"
            )
        if (st.st_mode & 0o022) != 0:
            raise SafetyFirewallError(
                f"[VALIDATOR_CONFIG_UNSAFE] Validators config must not be group/world-writable (chmod 600): {raw_path}"
            )
        try:
            pst = os.lstat(raw_path.parent)
            if (pst.st_mode & 0o002) != 0:
                raise SafetyFirewallError(
                    f"[VALIDATOR_CONFIG_UNSAFE] Validators config parent dir is world-writable: {raw_path.parent}"
                )
        except OSError as exc:
            raise SafetyFirewallError(f"[VALIDATOR_CONFIG_UNSAFE] Cannot stat parent dir: {exc}") from exc

    if st.st_size > MAX_CONFIG_FILE_BYTES:
        raise SafetyFirewallError(
            f"[VALIDATOR_CONFIG_INVALID] Validators config exceeds {MAX_CONFIG_FILE_BYTES} bytes: {raw_path}"
        )

    try:
        payload = json.loads(raw_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, RecursionError) as exc:
        raise SafetyFirewallError(f"[VALIDATOR_CONFIG_INVALID] Failed parsing {raw_path}: {exc}") from exc

    if not isinstance(payload, dict):
        raise SafetyFirewallError(f"[VALIDATOR_CONFIG_INVALID] Root must be JSON object: {raw_path}")

    if "validators" in payload:
        raw_map = payload["validators"]
        if not isinstance(raw_map, dict):
            raise SafetyFirewallError(f"[VALIDATOR_CONFIG_INVALID] 'validators' must be a JSON object: {raw_path}")
    else:
        raw_map = payload

    out: dict[str, dict[str, Any]] = {}
    for name, spec in raw_map.items():
        if not isinstance(name, str) or not VALIDATOR_NAME_RE.match(name):
            raise SafetyFirewallError(f"[VALIDATOR_CONFIG_INVALID] Invalid validator name: {name!r}")
        if not isinstance(spec, dict):
            raise SafetyFirewallError(f"[VALIDATOR_CONFIG_INVALID] Validator '{name}' spec must be an object.")
        cmd = spec.get("cmd")
        if (
            not isinstance(cmd, list)
            or not cmd
            or not all(isinstance(tok, str) and tok.strip() and "\x00" not in tok for tok in cmd)
        ):
            raise SafetyFirewallError(f"[VALIDATOR_CONFIG_INVALID] Validator '{name}' requires non-empty string list `cmd`.")
        raw_to = spec.get("timeout_s", 30.0)
        try:
            to_s = float(raw_to)
            if isinstance(raw_to, bool) or not math.isfinite(to_s):
                to_s = 30.0
        except (TypeError, ValueError):
            to_s = 30.0
        raw_pmb = spec.get("pass_max_bytes", 240)
        if raw_pmb is None:
            pmb = 240
        elif isinstance(raw_pmb, bool):
            raise SafetyFirewallError(f"[VALIDATOR_CONFIG_INVALID] Validator '{name}' pass_max_bytes must be an integer.")
        else:
            try:
                pmb = int(raw_pmb)
            except (TypeError, ValueError) as exc:
                raise SafetyFirewallError(
                    f"[VALIDATOR_CONFIG_INVALID] Validator '{name}' invalid pass_max_bytes: {raw_pmb!r}"
                ) from exc
        exts = [str(e).lower() for e in (spec.get("file_extensions") or []) if isinstance(e, str) and e.startswith(".")]
        out[name] = {
            "cmd": list(cmd),
            "timeout_s": max(1.0, min(120.0, to_s)),
            "description": str(spec.get("description") or "")[:140],
            "file_extensions": exts,
            "pass_max_bytes": max(80, min(250, pmb)),
        }
    return out


def current_user_tag() -> str:
    """Return a filesystem-safe per-user identifier (POSIX UID or sanitized username)."""
    if hasattr(os, "getuid"):
        return str(os.getuid())
    raw = os.environ.get("USERNAME") or os.environ.get("USER") or "user"
    cleaned = "".join(ch for ch in raw if ch.isalnum() or ch in "._-").strip(".")
    return cleaned or "user"


def resolve_staging_dir(
    staging_dir: str | Path | None = None,
    *,
    repo_root: Path | None = None,
) -> Path:
    """Validate and create a private isolated staging directory outside Git repos and bare TMPDIR."""
    raw_dir = Path(os.path.expanduser(str(staging_dir))) if staging_dir else (resolve_cache_base() / "staging")
    if _has_unsafe_symlink_component(raw_dir):
        raise SafetyFirewallError(f"[STAGING_UNSAFE] Refusing symlink staging_dir or ancestor: {raw_dir}")
    res = raw_dir.resolve(strict=False)
    tmp_root = Path(tempfile.gettempdir()).resolve(strict=False)

    if res == tmp_root or res.parent == res or res == Path.home().resolve(strict=False):
        raise SafetyFirewallError(
            f"[STAGING_UNSAFE] Refusing bare root/home/TMPDIR as staging_dir: {res}"
        )
    if repo_root is not None and is_path_within(res, repo_root):
        raise SafetyFirewallError(
            f"[STAGING_UNSAFE] Staging dir must stay outside live repo {repo_root}: {res}"
        )
    reason = inspect_path_security(res)
    if reason:
        raise SafetyFirewallError(f"[SAFETY_FIREWALL] {reason}")

    try:
        res.mkdir(parents=True, exist_ok=True)
    except OSError:
        if staging_dir:
            raise
        fb_raw = tmp_root / f"apprentice_staging_{current_user_tag()}"
        if fb_raw.is_symlink() or (hasattr(fb_raw, "is_junction") and fb_raw.is_junction()):
            raise SafetyFirewallError(f"[STAGING_UNSAFE] Refusing symlink/junction fallback staging_dir: {fb_raw}")
        res = fb_raw.resolve(strict=False)
        res.mkdir(parents=True, exist_ok=True)

    st = os.lstat(res)
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode) or (hasattr(res, "is_junction") and res.is_junction()):
        raise SafetyFirewallError(f"[STAGING_UNSAFE] Staging target is not a real directory: {res}")
    if hasattr(os, "getuid") and st.st_uid != os.getuid():
        raise SafetyFirewallError(f"[STAGING_UNSAFE] Staging dir owned by uid {st.st_uid} != {os.getuid()}: {res}")
    try:
        os.chmod(res, 0o700)
    except OSError:
        pass
    return res


def env_int(name: str, default: int, *, minimum: int | None = None) -> int:
    """Parse integer environment variable safely (never crashes on malformed strings)."""
    raw = (os.environ.get(name) or "").strip()
    try:
        val = int(raw) if raw else default
    except ValueError:
        val = default
    return max(minimum, val) if minimum is not None else val


def env_float(name: str, default: float, *, minimum: float | None = None) -> float:
    """Parse finite float environment variable safely (rejects NaN/Inf/malformed strings)."""
    raw = (os.environ.get(name) or "").strip()
    try:
        val = float(raw) if raw else default
        if not math.isfinite(val):
            val = default
    except ValueError:
        val = default
    return max(minimum, val) if minimum is not None else val


def safe_subprocess_cwd(preferred: Path | None = None) -> str:
    """Return an existing directory for subprocess cwd even if the caller's cwd was unlinked."""
    for cand in (preferred, Path.home(), Path(tempfile.gettempdir())):
        if cand is not None:
            try:
                if cand.is_dir():
                    return str(cand)
            except OSError:
                continue
    return tempfile.gettempdir()


def _unquote_nonposix_token(tok: str) -> str:
    """Strip matching outer quotes retained by shlex.split(..., posix=False) on Windows."""
    if len(tok) >= 2 and tok[0] == tok[-1] and tok[0] in {'"', "'"}:
        return tok[1:-1]
    if "=" in tok:
        k, v = tok.split("=", 1)
        if len(v) >= 2 and v[0] == v[-1] and v[0] in {'"', "'"}:
            return f"{k}={v[1:-1]}"
    return tok


def split_cmd_tokens(cmd: str, *, split_fn: Any = None) -> list[str]:
    """Split a command string cross-OS, unquoting Windows non-POSIX tokens safely."""
    use_posix = os.name != "nt"
    splitter = split_fn or shlex.split
    tokens = splitter(cmd, posix=use_posix)
    return tokens if use_posix else [_unquote_nonposix_token(t) for t in tokens]


def subprocess_isolation_kwargs() -> dict[str, Any]:
    """Return cross-OS subprocess kwargs that sever inherited MCP STDIO stdin handles."""
    kw: dict[str, Any] = {"stdin": subprocess.DEVNULL, "close_fds": True}
    if os.name == "nt" and hasattr(subprocess, "CREATE_NO_WINDOW"):
        kw["creationflags"] = subprocess.CREATE_NO_WINDOW
    return kw
