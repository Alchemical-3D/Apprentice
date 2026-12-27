"""Unified 0-GPU extraction engine (pure Python 3.10+ stdlib, strictly acyclic Layer 2).

Consolidates single-file code/doc/JSON/TOML/INI outline & extraction, streaming
O(1)-RAM log sieving, `#L` disk slicing, ReDoS-proof bounded directory/glob
expansion, directory outlines, and failing-symbol body extraction.
"""
from __future__ import annotations

import json
import os
import re
from collections import Counter, deque
from pathlib import Path
from typing import Any, Iterable

from .foundation import env_int, is_path_within, rel_posix_label as _rel_label, safe_cwd, strip_dot_slash
from .git_diff import (
    GENERIC_SYM_RE as _GENERIC_SYM_RE,
    INI_SEC_RE as _INI_SEC_RE,
    JSON_TOP_KEY_RE as _JSON_TOP_KEY_RE,
    MD_HDR_RE as _MD_HDR_RE,
    MD_TABLE_SEP_RE as _MD_TABLE_SEP_RE,
    SHELL_FN_RE as _SHELL_FN_RE,
    SHELL_KW_FN_RE as _SHELL_KW_FN_RE,
    is_definition_line as _is_definition_line,
    parent_header_line as _parent_header_line,
    water_fill_caps as _water_fill_caps,
)
from .safety import (
    ANSI_ESCAPE_RE,
    BINARY_EXTENSIONS,
    FORBIDDEN_CAD_EXTENSIONS,
    PRIVKEY_BEGIN_RE,
    PRIVKEY_END_RE,
    SafetyFirewallError,
    check_path_name_security,
    detect_text_encoding,
    detect_text_encoding_from_bytes,
    find_private_key_line_numbers as _pem_secret_line_numbers,
    inspect_path_security,
    is_binary_file,
    is_blocked_secret_path,
    load_forbidden_segments,
    parse_context_spec,
    redact_extended_secrets,
    redact_secrets,
    resolve_context_items,
    strip_ansi_and_ctrl,
    strip_bidi_and_invisible,
)
from .wire_budget import WIRE_ENVELOPE_CAP_BYTES, json_str_bytes, serialized_utf8_bytes

MAX_FILE_READ_BYTES = env_int("APPRENTICE_MAX_FILE_BYTES", 4 * 1024 * 1024, minimum=65536)
SMALL_PASSTHROUGH_BYTES = 4096
MAX_DIR_OUTLINE_WIRE_BYTES = WIRE_ENVELOPE_CAP_BYTES
MAX_DIR_EXTRACT_WIRE_BYTES = WIRE_ENVELOPE_CAP_BYTES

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
LOG_EXTENSIONS = frozenset({".log", ".jsonl", ".out", ".trace", ".err"})
AST_OUTLINE_SUFFIXES = frozenset({".py", ".js", ".ts", ".tsx", ".jsx", ".rs", ".go", ".json", ".toml", ".ini", ".cfg", ".conf"})

_WIN_DRIVE_RE = re.compile(r"^[A-Za-z]:/")
_MD_ALERT_RE = re.compile(r"^\s*>\s*\[!(NOTE|TIP|IMPORTANT|WARNING|CAUTION)\]\s*$", re.I)
_KV_LINE_RE = re.compile(r"^\s*([A-Za-z0-9_.\"-]+)\s*([=:])\s*(.+?)\s*$")
_INDEXED_OUTLINE_RE = re.compile(
    r"^L(\d+)(?:-(\d+))?:\s*((?:(?:def|class|function|fn|func|struct|impl|interface|type)\s+)|\[|)([A-Za-z_][A-Za-z0-9_]{2,}[A-Za-z_])(\d+)(?:\(|:(?:\s|$)|\]$|\s*—|\s*$)"
)
MARKER_QUERY_RE = re.compile(r"\b(TBD|TODO|FIXME|CONFLICT|XXX)\b", re.I)
_MARKER_QUERY_RE = MARKER_QUERY_RE
_CALLSITE_HINT_RE = re.compile(r"\b(?:callers?|call[- ]?sites?|references?|where\b.*\bcalled|invocations?)\b", re.I)
_OUTLINE_PUBLIC_OVERVIEW_RE = re.compile(r"\b(?:public|all|structural|overview|module|entrypoints?|including|especially|notably)\b", re.I)
_OUTLINE_PRIVATE_HINT_RE = re.compile(r"\b(?:private|internal|helpers?)\b", re.I)
_COMPACT_RE = re.compile(r"[\s_-]+")
_PY_TOP_SYM_RE = re.compile(r"^(?:async\s+def|def|(class))\s+([A-Za-z_][A-Za-z0-9_]*)", re.M)
_LINE_NO_PFX_RE = re.compile(r"^(\d+):\s*")

_LOG_HARD_RE = re.compile(
    r'(?i)(?:"(?:error|partial|timeout|needs_review|fail(?:ed)?)"|(?:Error|Exception)s?\b'
    r"|\b(?:error|fail(?:ed|ure)?|traceback|fatal|critical|panic(?:ked)?|timeout|violation(?:s)?)\b"
    r"|undefined reference\b|ld returned \d+ exit status|cannot find -l|^\s*E\s{2,})"
)
_LOG_WARN_RE = re.compile(r"\bwarn(?:ing)?\b", re.I)
_LOG_CTX_TRIG_RE = re.compile(r"(?i)(?:traceback\b|\bFAIL\b|\b(?:fatal|panic(?:ked)?)\b|(?:Error|Exception)(?:\s*\[[A-Za-z0-9_]+\])?:)")
_LOG_ROUTINE_RECORD_RE = re.compile(
    r'^(?:(?:\[?\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}[^\s\]]*\]?\s+|\[\d{2}:\d{2}:\d{2}[^\]]*\]\s+)?'
    r'\[?(?:INFO|DEBUG|TRACE|NOTICE)\]?(?:\s|:|\[)|\{.*"(?:level|lvl|severity)"\s*:\s*"(?:info|debug|trace|notice)")',
    re.I,
)
_LOG_STEP_RE = re.compile(
    r"^\s*(?:\[STEP\b|CI FINAL STATUS|SUMMARY:|Ran\s+\d+\s+tests?\b|OK(?:\s*\([^)]*\))?\s*$|FAILED\s*\(|Found\s+\d+\s+errors?\b|={3,}\s+\d+\s+(?:failed|passed)\b|test result:\s*(?:ok|FAILED)\b|={6,}\s*$)"
)
_LOG_TS_RE = re.compile(r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}[^\s\"']*")
_LOG_HEX_RE = re.compile(r"[0-9a-f]{8,}", re.I)
_LOG_NUM_RE = re.compile(r"\b\d+(?:\.\d+)?(?=\b|[a-zA-Z%])")
_LOG_SHAPE_FAST_RE = re.compile(
    r"\d{4}-\d{2}-\d{2}[t ]\d{2}:\d{2}:\d{2}[^\s\"']*|[0-9a-f]{8,}|\d+(?:\.\d+)?",
    re.ASCII,
)
_LOG_QUERY_STOP = frozenset({
    "the", "and", "for", "from", "with", "that", "this", "what", "which", "where", "when", "how",
    "all", "every", "each", "list", "show", "find", "check", "error", "errors", "warn", "warning",
    "warnings", "lines", "line", "file", "files", "logs",
})
_QUERY_STOP = frozenset({
    "the", "and", "for", "from", "with", "that", "this", "what", "which", "where", "when", "how",
    "all", "every", "each", "list", "show", "get", "find", "extract", "inspect", "check", "report",
    "outline", "symbols", "symbol", "functions", "function", "classes", "class", "methods", "method",
    "sections", "section", "headings", "heading", "public", "private", "line", "lines", "numbers",
    "number", "file", "files", "code", "table", "tables", "rows", "row", "exact", "verbatim",
    "structure", "structural", "overview", "module", "entrypoint", "entrypoints", "including",
    "especially", "notably", "schema", "keys", "key", "values", "value", "specifically", "unnecessarily",
    "implementations", "implementation", "full", "read", "not", "are", "does", "into", "their",
    "about", "across", "verify", "whether", "state", "also", "both", "any", "only", "using", "used",
    "callers", "caller", "call", "calls", "callsite", "callsites", "call-site", "call-sites", "sites", "site", "references",
})
DIR_STRUCTURAL_STOP = frozenset({
    "modules", "directory", "directories", "dir", "dirs", "folder", "folders", "tree", "layout",
    "repo", "repository", "package", "packages", "exports", "map", "inventory", "summary", "contents",
    "top-level", "toplevel", "top", "level", "in", "of", "is", "by", "on", "to", "a", "an", "under",
    "inside", "within", "hierarchy", "structure", "files", "entrypoint", "entrypoints",
})

_FAILING_TEST_NAME_RE = re.compile(r"(?:(?:FAIL|ERROR):\s+(test_\w+)|FAILED\s+\S+::(test_\w+)|\bin\s+(test_\w+)\b)")
_DEF_OR_CLASS_LINE_RE = re.compile(r"^\s*(?:\d+:\s*)?(\s*)(?:(?:async\s+)?def|class)\s+(\w+)\b")
_LINE_NUM_PREFIX_RE = re.compile(r"^\s*\d+:\s?")
_HEADER_END_RE = re.compile(r":\s*(?:#.*)?$")


# ---------------------------------------------------------------------------
# 1. Bounded text I/O & query term utilities
# ---------------------------------------------------------------------------

def read_bounded_text(path: Path, rel: str, *, max_file_bytes: int | None = None) -> tuple[str, list[str], int]:
    cap = max_file_bytes if max_file_bytes is not None else MAX_FILE_READ_BYTES
    st_size = path.stat().st_size
    if st_size > cap:
        raise ValueError(f"[FILE_TOO_LARGE] {rel} ({st_size:,} bytes > {cap:,} limit).")
    if path.suffix.lower() in BINARY_EXTENSIONS:
        raise ValueError(f"[BINARY_FILE] {rel} is binary and cannot be extracted as text.")
    raw_bytes_data = path.read_bytes()
    enc = detect_text_encoding_from_bytes(raw_bytes_data, suffix=path.suffix)
    if enc is None:
        raise ValueError(f"[BINARY_FILE] {rel} is binary and cannot be extracted as text.")
    raw = raw_bytes_data.decode(enc, errors="replace")
    return raw, raw.splitlines(), len(raw_bytes_data) if enc == "utf-8" else len(raw.encode("utf-8", errors="ignore"))


_read_bounded_text = read_bounded_text


def _compact_alnum(text: str) -> str:
    return _COMPACT_RE.sub("", text.lower())


def extract_query_terms(task: str, *, exclude_file: str = "") -> list[str]:
    """Extract informative query tokens (skipping stopwords & the target filename itself)."""
    if not task or not task.strip():
        return []
    excl = {exclude_file.lower(), Path(exclude_file).name.lower()} if exclude_file else set()
    out, seen = [], set()
    for tok in re.findall(r"[A-Za-z0-9_./:-]{2,}", task):
        clean = tok.strip(".,:;()[]{}\"'`?")
        low = clean.lower()
        if not clean or len(clean) < 2 or low in _QUERY_STOP or low in excl:
            continue
        if low not in seen:
            seen.add(low)
            out.append(clean)
    return out


_extract_query_terms = extract_query_terms


def _term_variant_groups(terms: list[str]) -> list[list[tuple[str, str]]]:
    groups: list[list[tuple[str, str]]] = []
    for t in terms:
        low = t.lower()
        grp, seen = [(low, _compact_alnum(t))], {low}
        for sfx, min_len in (("ing", 6), ("ed", 6), ("es", 6), ("s", 5)):
            if len(low) >= min_len and low.endswith(sfx) and not (sfx == "s" and low.endswith("ss")):
                stem = low[:-len(sfx)]
                if len(stem) >= 3 and stem not in seen:
                    seen.add(stem)
                    grp.append((stem, _compact_alnum(stem)))
        groups.append(grp)
    return groups


def _group_matches(text_low: str, text_comp: str, grp: list[tuple[str, str]]) -> bool:
    return any((tl in text_low) or (len(tc) >= 3 and tc in text_comp) for tl, tc in grp)


def _text_matches_groups(text_low: str, text_comp: str, groups: list[list[tuple[str, str]]]) -> bool:
    return any(_group_matches(text_low, text_comp, grp) for grp in groups)


# ---------------------------------------------------------------------------
# 2. Streaming O(1)-RAM log sieve (shared by file read & inline buffer sieve)
# ---------------------------------------------------------------------------

def _extract_log_query_terms(query: str, *, exclude_file: str = "") -> list[str]:
    if not query:
        return []
    excl, seen = exclude_file.lower(), []
    for raw in re.findall(r"[A-Za-z0-9_.-]{4,}", query):
        low = raw.lower().strip(".-")
        if len(low) >= 4 and low not in _LOG_QUERY_STOP and not (excl and low in excl) and low not in seen:
            seen.append(low)
    return seen


def sieve_byte_lines(
    line_iter: Any,
    *,
    rel: str,
    st_size: int,
    truncated: bool = False,
    line_offset: int = 0,
    loc_pfx: str = "L",
    max_lines: int = 44,
    query: str = "",
    strip_ansi: bool = False,
    max_shape_lines: int = 4000,
    query_terms: list[str] | None = None,
) -> dict[str, Any]:
    """Core O(1)-RAM streaming log line sieve shared by file and inline-buffer entrypoints."""
    q_terms = query_terms if query_terms is not None else _extract_log_query_terms(query, exclude_file=rel)
    head_lim = max(12, max_lines // 3)
    tail_lim = max(16, max_lines - head_lim - 6)
    hard_head, hard_tail, warns, q_hits, steps = [], deque(maxlen=tail_lim), [], [], []
    primary_head, primary_tail, ctx_lines = [], deque(maxlen=tail_lim), []
    shapes: Counter[str] = Counter()
    primary_shapes: Counter[str] = Counter()
    samples: dict[str, str] = {}
    hard_total = primary_total = warn_total = line_cnt = ctx_left = 0

    shape_sub = _LOG_SHAPE_FAST_RE.sub
    hard_search = _LOG_HARD_RE.search
    warn_search = _LOG_WARN_RE.search
    step_match = _LOG_STEP_RE.match

    def _shape(txt_low: str) -> str:
        return shape_sub("#", txt_low)

    def _push_hard(item: str, *, is_primary: bool = True) -> None:
        nonlocal hard_total, primary_total
        hard_total += 1
        (hard_head if len(hard_head) < head_lim else hard_tail).append(item)
        if is_primary:
            primary_total += 1
            sig_p = _shape(item.split(": ", 1)[-1][:120].lower())
            primary_shapes[sig_p] += 1
            if primary_shapes[sig_p] <= 2:
                (primary_head if len(primary_head) < head_lim else primary_tail).append(item)
        elif len(ctx_lines) < max_lines:
            ctx_lines.append(item)

    in_pem, pem_skipped = False, 0
    for raw_ln in line_iter:
        line_cnt += 1
        s = raw_ln[:2048].decode("utf-8", errors="replace") if isinstance(raw_ln, (bytes, bytearray)) else str(raw_ln)[:2048]
        if strip_ansi and "\x1b" in s:
            s = ANSI_ESCAPE_RE.sub("", s)
        s = s.replace("\x00", "").strip()
        if not s:
            ctx_left = 0
            continue
        if "PRIVATE KEY-----" in s and PRIVKEY_BEGIN_RE.search(s):
            in_pem, pem_skipped, s = True, 0, "[REDACTED:PRIVATE_KEY_BLOCK]"
        elif in_pem:
            pem_skipped += 1
            if "PRIVATE KEY-----" in s and PRIVKEY_END_RE.search(s):
                in_pem = False
                continue
            if pem_skipped <= 128:
                continue
            in_pem = False
        elif "PRIVATE KEY-----" in s and PRIVKEY_END_RE.search(s):
            s = "[REDACTED:PRIVATE_KEY_BLOCK]"

        low = s.lower()
        maybe_flag = (
            (low[0] == "e" and len(low) >= 3 and low[1].isspace())
            or "err" in low
            or "fail" in low
            or "warn" in low
            or "exc" in low
            or "trace" in low
            or "fat" in low
            or "crit" in low
            or "pan" in low
            or "time" in low
            or "viol" in low
            or "undef" in low
            or "ld " in low
            or "cannot" in low
            or "part" in low
            or "needs" in low
        )
        lbl_l = f"{loc_pfx}{line_offset + line_cnt}"
        if maybe_flag and hard_search(s):
            _push_hard(redact_extended_secrets(f"{lbl_l}: {s[:220]}"))
            if _LOG_CTX_TRIG_RE.search(s):
                ctx_left = 6
        elif maybe_flag and warn_search(s):
            warn_total += 1
            if len(warns) < 12:
                warns.append(redact_extended_secrets(f"{lbl_l}: {s[:220]}"))
        elif ctx_left > 0:
            if _LOG_ROUTINE_RECORD_RE.match(s):
                ctx_left = 0
            else:
                _push_hard(redact_extended_secrets(f"{lbl_l}: {s[:220]}"), is_primary=False)
                ctx_left -= 1
        elif len(steps) < 16 and step_match(s) and not s.startswith("======"):
            steps.append(redact_extended_secrets(f"{lbl_l}: {s[:160]}"))
        elif q_terms and len(q_hits) < 10 and any(t in low for t in q_terms):
            q_hits.append(redact_extended_secrets(f"{lbl_l}: {s[:220]}"))

        if line_cnt <= max_shape_lines and len(shapes) < 4096:
            sig = _shape(low[:200])
            shapes[sig] += 1
            if sig not in samples:
                samples[sig] = redact_extended_secrets(f"{lbl_l}: {s[:120]}")

    flagged = hard_head + list(hard_tail)
    if len(flagged) < max_lines:
        flagged = flagged + warns[:max_lines - len(flagged)]
    top_shapes = [f"[x{cnt}] {samples[sig]}" for sig, cnt in shapes.most_common(6)]
    step_room = max(0, max_lines - min(len(flagged), max(16, max_lines - 14)) - len(top_shapes))
    core_f = flagged[:max(16, max_lines - len(top_shapes) - min(len(steps), step_room))]
    q_room = max(0, max_lines - len(core_f) - min(len(steps), step_room) - len(top_shapes))
    items = core_f + steps[:step_room] + q_hits[:q_room] + top_shapes
    partial = truncated or (hard_total > len(hard_head) + len(hard_tail))
    tot_flag = primary_total + warn_total
    return {
        "file": rel, "lines": line_cnt, "raw_bytes": st_size, "tail_only": truncated,
        "coverage": "partial" if partial else "complete", "flagged_lines": tot_flag,
        "unique_shapes": len(shapes), "items": items[:max_lines],
        "hard_head": hard_head, "hard_tail": list(hard_tail),
        "primary_head": primary_head, "primary_tail": list(primary_tail),
        "ctx_lines": ctx_lines, "steps": steps, "top_shapes": top_shapes,
        "summary": f"CPU log sieve of {rel} ({st_size:,}B, {line_cnt}L{' tail' if truncated else ''}): {tot_flag} error/warn lines, {len(shapes)} unique shapes.",
    }


def sieve_log_bytes(
    raw: bytes,
    *,
    label: str = "inline",
    total_bytes: int | None = None,
    truncated: bool = False,
    max_lines: int = 44,
    query: str = "",
    stream_cap: int = 16 * 1024 * 1024,
    strip_ansi: bool = True,
    max_shape_lines: int = 4000,
) -> dict[str, Any]:
    """Pure-Python (0 GPU) log sieve over an in-memory bytes buffer."""
    st_size = total_bytes if total_bytes is not None else len(raw)
    is_trunc, line_offset, buf = truncated or (len(raw) > stream_cap), 0, raw
    if len(raw) > stream_cap:
        cut = max(0, len(raw) - 256 * 1024)
        nl = raw.find(b"\n", cut)
        tail_start = (nl + 1) if nl != -1 else cut
        line_offset, buf = raw[:tail_start].count(b"\n"), raw[tail_start:]
    return sieve_byte_lines(
        buf.splitlines(), rel=label, st_size=st_size, truncated=is_trunc, line_offset=line_offset,
        loc_pfx="tail+L" if truncated else "L", max_lines=max_lines, query=query,
        strip_ansi=strip_ansi, max_shape_lines=max_shape_lines,
    )


def sieve_log_text(
    path: Path, repo_root: Path | None = None, *, max_lines: int = 44, query: str = "", stream_cap: int = 16 * 1024 * 1024,
) -> dict[str, Any]:
    """Pure-Python (0 GPU) O(1)-RAM streaming log/JSONL deduplicator & head+tail error/traceback extractor."""
    rel, suf = _rel_label(path, repo_root), path.suffix.lower()
    if suf in BINARY_EXTENSIONS or (suf not in LOG_EXTENSIONS and is_binary_file(path)):
        raise ValueError(f"[BINARY_FILE] {rel} is binary and cannot be sieved as text.")
    st_size, truncated, line_offset, loc_pfx = path.stat().st_size, False, 0, "L"
    truncated = st_size > stream_cap
    q_terms = [t.lower() for t in _extract_query_terms(query, exclude_file=rel) if len(t) >= 4]
    with path.open("rb") as fh:
        if truncated:
            fh.seek(max(0, st_size - 256 * 1024))
            fh.readline()
            tail_start = fh.tell()
            if st_size <= 32 * 1024 * 1024:
                fh.seek(0)
                rem = tail_start
                while rem > 0 and (chunk := fh.read(min(65536, rem))):
                    line_offset += chunk.count(b"\n")
                    rem -= len(chunk)
            else:
                loc_pfx = "tail+L"
            fh.seek(tail_start)
        res = sieve_byte_lines(
            fh, rel=rel, st_size=st_size, truncated=truncated, line_offset=line_offset,
            loc_pfx=loc_pfx, max_lines=max_lines, query=query, query_terms=q_terms,
        )
    for k in ("hard_head", "hard_tail", "primary_head", "primary_tail", "ctx_lines", "steps", "top_shapes"):
        res.pop(k, None)
    return res


# ---------------------------------------------------------------------------
# 3. ReDoS-proof iterative directory & glob expansion
# ---------------------------------------------------------------------------

def has_glob_pattern(spec: str) -> bool:
    """Return True when spec contains glob wildcards (*, ?, or [)."""
    s = (spec or "").strip().replace("\\", "/")
    return ("*" in s) or ("?" in s) or ("[" in s)


def glob_static_base(spec: str) -> str:
    """Return the non-wildcard directory prefix of a normalized spec."""
    out: list[str] = []
    for part in (spec or "").strip().replace("\\", "/").split("/"):
        if has_glob_pattern(part):
            break
        out.append(part)
    return "/".join(out).rstrip("/") or "."


def _parse_glob_segment(pat: str) -> list[tuple[str, Any]]:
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
            j = i + 1 + (1 if (i + 1 < n and pat[i + 1] in {"!", "^"}) else 0)
            if j < n and pat[j] == "]":
                j += 1
            if (close := pat.find("]", j)) == -1:
                tokens.append(("lit", "["))
                i += 1
                continue
            body = pat[i + 1 : close]
            neg = bool(body and body[0] in {"!", "^"})
            if neg:
                body = body[1:]
            singles, ranges, k, bn = set(), [], 0, len(body)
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
    si = ti = star_si = 0
    sn, tn, star_ti = len(seg), len(tokens), -1
    while si < sn:
        if ti < tn and tokens[ti][0] == "*":
            star_ti, star_si, ti = ti, si, ti + 1
        elif ti < tn:
            kind, val = tokens[ti]
            ch = seg[si]
            ok = (ch == val) if kind == "lit" else (True if kind == "?" else (((ch in val[1]) or any(lo <= ch <= hi for lo, hi in val[2])) ^ val[0]))
            if ok:
                si += 1
                ti += 1
            elif star_ti != -1:
                star_si += 1
                si, ti = star_si, star_ti + 1
            else:
                return False
        elif star_ti != -1:
            star_si += 1
            si, ti = star_si, star_ti + 1
        else:
            return False
    while ti < tn and tokens[ti][0] == "*":
        ti += 1
    return ti == tn


def _normalize_glob_parts(pat_parts: tuple[str, ...]) -> tuple[str, ...]:
    out: list[str] = []
    for seg in pat_parts:
        if not (seg == "**" and out and out[-1] == "**"):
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
            tok = norm_pat[pi]
            if tok == "**":
                if dp[pi] or dp[pi + 1] or nxt[pi]:
                    nxt[pi + 1] = True
            elif dp[pi] and _segment_matches(seg, tok):
                nxt[pi + 1] = True
        for pi in range(n_pat):
            if norm_pat[pi] == "**" and nxt[pi]:
                nxt[pi + 1] = True
        dp = nxt
        if not any(dp):
            return False
    return dp[n_pat]


def _load_root_gitignore(base_root: Path) -> list[tuple[bool, bool, bool, tuple[str, ...]]]:
    gi_path = base_root / ".gitignore"
    try:
        if gi_path.is_symlink():
            gi_res = gi_path.resolve(strict=False)
            if not is_path_within(gi_res, base_root) or is_blocked_secret_path(gi_res, forbidden_segments=load_forbidden_segments(base_root)):
                return []
        if not gi_path.is_file() or not (0 < gi_path.stat().st_size <= MAX_GITIGNORE_BYTES):
            return []
        raw_text = gi_path.read_text(encoding="utf-8", errors="replace")
    except (OSError, RuntimeError):
        return []
    rules: list[tuple[bool, bool, bool, tuple[str, ...]]] = []
    for raw_line in raw_text.splitlines():
        line = raw_line.rstrip("\r\n")
        while line.endswith(" ") and not line.endswith("\\ "):
            line = line[:-1]
        if not line or line.startswith("#"):
            continue
        negated = line.startswith("!")
        if negated or line.startswith(("\\#", "\\!")):
            line = line[1:]
        if not line or len(line) > 256:
            continue
        dir_only = line.endswith("/")
        line = line.rstrip("/") if dir_only else line
        anchored = line.startswith("/") or ("/" in line)
        parts = _normalize_glob_parts(tuple(seg for seg in line.lstrip("/").split("/") if seg and seg != "."))
        if parts and len(parts) <= 16:
            rules.append((negated, dir_only, anchored, parts))
            if len(rules) >= MAX_GITIGNORE_RULES:
                break
    return rules


def _is_gitignored(rel_parts: tuple[str, ...], *, is_dir: bool, rules: list[tuple[bool, bool, bool, tuple[str, ...]]]) -> bool:
    if not rules or not rel_parts:
        return False
    basename, ignored = rel_parts[-1], False
    for negated, dir_only, anchored, pat_parts in rules:
        if dir_only and not is_dir:
            continue
        matched = (
            _match_glob_parts(rel_parts, pat_parts) if anchored
            else (_segment_matches(basename, pat_parts[0]) if len(pat_parts) == 1 else _match_glob_parts(rel_parts, ("**", *pat_parts)))
        )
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
    """Deterministically walk `walk_root` iteratively with pruning, cycle guard, secret filtering, and containment."""
    matched: list[tuple[str, Path]] = []
    walked, walk_capped, boundary_rejected = 0, False, 0
    norm_pat = _normalize_glob_parts(pat_parts) if pat_parts is not None else None
    gi_rules = gitignore_rules or []
    try:
        walk_res = walk_root.resolve(strict=False)
        walk_rel_prefix = walk_res.relative_to(base_root).parts
    except (ValueError, OSError, RuntimeError):
        return [], False, 1

    visited_dirs: set[tuple[int, int]] = set()
    try:
        st0 = os.stat(walk_res)
        visited_dirs.add((st0.st_dev, st0.st_ino))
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
            name, name_low = entry.name, entry.name.lower()
            rel_parts, full_rel_parts = (*rel_prefix, name), (*walk_rel_prefix, *rel_prefix, name)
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
                if is_blocked_secret_path(entry_p, forbidden_segments=forbid) or target_res.suffix.lower() in BINARY_EXTENSIONS or entry_p.suffix.lower() in BINARY_EXTENSIONS:
                    continue
                if norm_pat is not None and not _match_glob_parts(rel_parts, norm_pat):
                    continue
                try:
                    target_rel_parts = target_res.relative_to(base_root).parts
                except ValueError:
                    continue
                if gi_rules and (_is_gitignored(full_rel_parts, is_dir=False, rules=gi_rules) or _is_gitignored(target_rel_parts, is_dir=False, rules=gi_rules)):
                    continue
                matched.append(("/".join(target_rel_parts), target_res))
                continue

            try:
                is_dir = entry.is_dir(follow_symlinks=False)
            except OSError:
                continue
            if is_dir:
                if name_low in GLOB_IGNORED_DIRS or name_low in forbid or (gi_rules and _is_gitignored(full_rel_parts, is_dir=True, rules=gi_rules)):
                    continue
                if recursive:
                    try:
                        st = entry.stat(follow_symlinks=False)
                        dev_ino = (st.st_dev, st.st_ino)
                    except OSError:
                        continue
                    if dev_ino not in visited_dirs:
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
            suf_low = name_low[dot:] if (dot := name_low.rfind(".")) > 0 else ""
            res_p = cur_dir / name
            if suf_low in BINARY_EXTENSIONS or suf_low in FORBIDDEN_CAD_EXTENSIONS or name_low in forbid or check_path_name_security(res_p) is not None:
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
    base_root = repo_res if repo_res is not None else (raw_cwd.resolve(strict=False) if raw_cwd is not None else None)
    forbid = load_forbidden_segments(repo_res)
    gi_rules: list[tuple[bool, bool, bool, tuple[str, ...]]] | None = None
    exact_raw_specs, exact_roots, roots = [], [], []
    expanded_map: dict[Path, str] = {}
    was_expanded = walk_capped = False

    def _require_base(raw_label: str) -> Path:
        if base_root is None:
            raise SafetyFirewallError(f"[MISSING_REPO] Relative path {raw_label!r} requires explicit `repo` (process cwd unavailable).")
        return base_root

    def _get_gi(b_root: Path) -> list[tuple[bool, bool, bool, tuple[str, ...]]]:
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
                lit_p = (base_root / lit_p) if (not lit_p.is_absolute() and base_root is not None) else lit_p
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
                    cand_dir = (base_root / cand_dir) if (not cand_dir.is_absolute() and base_root is not None) else cand_dir
                    try:
                        is_dir_spec = cand_dir.exists() and cand_dir.is_dir()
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
        if ".." in [seg for seg in clean_norm.split("/") if seg]:
            raise SafetyFirewallError(f"[REPO_BOUNDARY] Path traversal '..' rejected in directory/glob spec: {raw!r}")
        roots.append(clean_norm)

        if is_dir_spec:
            cand = Path(os.path.expanduser("." if clean_norm in {".", "./"} else clean_norm.rstrip("/")))
            cand = cand if cand.is_absolute() else (b_root / cand)
            try:
                cand_res = cand.resolve(strict=False)
            except (OSError, RuntimeError) as exc:
                raise SafetyFirewallError(f"[SAFETY_FIREWALL] Cyclic or unresolvable directory: {raw}") from exc
            if not is_path_within(cand_res, b_root):
                raise SafetyFirewallError(f"[REPO_BOUNDARY] Directory escapes target repo {b_root}: {raw}")
            if reason := inspect_path_security(cand, forbidden_segments=forbid):
                raise SafetyFirewallError(f"[SAFETY_FIREWALL] {reason}")
            try:
                exists = cand.exists()
            except OSError:
                exists = False
            if not exists:
                raise SafetyFirewallError(f"[MISSING_FILE] Directory not found: {cand}")
            if not cand_res.is_dir():
                raise SafetyFirewallError(f"[MISSING_FILE] Path is not a directory: {cand}")
            if any(part.lower() in GLOB_IGNORED_DIRS for part in cand_res.relative_to(b_root).parts):
                continue
            found, capped, _ = _walk_safe_repo_files(cand, base_root=b_root, forbid=forbid, pat_parts=None, recursive=True, max_walk_entries=max_walk_entries, gitignore_rules=_get_gi(b_root))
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
        glob_parts = _normalize_glob_parts(tuple(seg for seg in split_parts[first_wild:] if seg and seg != ".")) or ("*",)
        if len(glob_parts) > MAX_GLOB_PATTERN_SEGMENTS:
            continue
        if is_abs_glob:
            prefix_str = "/".join(static_prefix_parts)
            if not prefix_str or prefix_str == "~":
                raise SafetyFirewallError(f"[REPO_BOUNDARY] Broad absolute/home glob outside repo rejected: {raw!r}")
            walk_root = Path(os.path.expanduser(prefix_str))
        else:
            rel_static = [seg for seg in static_prefix_parts if seg and seg != "."]
            walk_root = b_root.joinpath(*rel_static) if rel_static else b_root
        try:
            walk_res = walk_root.resolve(strict=False)
        except (OSError, RuntimeError):
            continue
        if not is_path_within(walk_res, b_root):
            raise SafetyFirewallError(f"[REPO_BOUNDARY] Glob pattern escapes target repo {b_root}: {raw!r}")
        if reason := inspect_path_security(walk_root, forbidden_segments=forbid):
            raise SafetyFirewallError(f"[SAFETY_FIREWALL] {reason}")
        try:
            if not walk_root.exists() or not walk_res.is_dir():
                continue
        except OSError:
            continue
        if any(part.lower() in GLOB_IGNORED_DIRS for part in walk_res.relative_to(b_root).parts):
            continue
        found, capped, boundary_rej = _walk_safe_repo_files(
            walk_root, base_root=b_root, forbid=forbid, pat_parts=glob_parts,
            recursive=("**" in glob_parts) or (len(glob_parts) > 1), max_walk_entries=max_walk_entries, gitignore_rules=_get_gi(b_root),
        )
        walk_capped = walk_capped or capped
        if not found and boundary_rej > 0:
            raise SafetyFirewallError(f"[REPO_BOUNDARY] Glob pattern {raw!r} matched only out-of-repo symlink(s).")
        for rel_p, res_p in found:
            expanded_map.setdefault(res_p, rel_p)

    exact_items = resolve_context_items(exact_raw_specs, repo_root=repo_root, require_exists=True) if exact_raw_specs else []
    if not was_expanded:
        return {"context_items": exact_items, "was_expanded": False, "expanded_files_count": 0, "total_matched_count": len(exact_items), "truncated_file_count": 0, "walk_capped": False, "roots": []}

    exact_by_path: dict[Path, tuple[int, int] | None] = {}
    for p, lslice in exact_items:
        if p not in exact_by_path or (exact_by_path[p] is None and lslice is not None):
            exact_by_path[p] = lslice
    for p in exact_by_path:
        expanded_map.pop(p, None)

    sorted_expanded = sorted(expanded_map.items(), key=lambda kv: kv[1])
    cap = max(1, int(MAX_GLOB_FILES if max_files is None else max_files))
    selected_expanded = sorted_expanded[:max(0, cap - len(exact_by_path))]
    truncated_file_count = max(0, len(sorted_expanded) - len(selected_expanded))

    def _posix_key(p: Path) -> str:
        if base_root is not None:
            try:
                return p.relative_to(base_root).as_posix()
            except ValueError:
                pass
        return p.as_posix()

    combined_pairs = sorted(
        [(_posix_key(p), p, lslice) for p, lslice in exact_by_path.items()] + [(rel_p, res_p, None) for res_p, rel_p in selected_expanded],
        key=lambda item: item[0],
    )
    return {
        "context_items": [(p, lslice) for _, p, lslice in combined_pairs],
        "was_expanded": True,
        "expanded_files_count": len(combined_pairs),
        "total_matched_count": len(exact_by_path) + len(sorted_expanded),
        "truncated_file_count": truncated_file_count,
        "walk_capped": walk_capped,
        "roots": [*exact_roots, *roots],
    }


# ---------------------------------------------------------------------------
# 4. Single-file 0-GPU outline, extractors, marker scan, slice & symbol bodies
# ---------------------------------------------------------------------------

def _collapse_indexed_runs(items: list[str], min_run: int = 4) -> list[str]:
    out: list[str] = []
    run: list[tuple[str, int, int, str, str, str]] = []

    def _flush() -> None:
        if len(run) >= min_run:
            first, last = run[0], run[-1]
            rng = f"L{first[1]}-{last[2]}" if last[2] > first[1] else f"L{first[1]}"
            out.append(f"{rng}: {first[3]}{first[4]}{first[5]}..{last[5]}{']' if first[3] == '[' else ''} ({len(run)} similar)")
        else:
            out.extend(r[0] for r in run)
        run.clear()

    for ln in items:
        m = _INDEXED_OUTLINE_RE.match(ln)
        if m and ((m.group(3) == "[") == ln.endswith("]")):
            entry = (ln, int(m.group(1)), int(m.group(2) or m.group(1)), m.group(3), m.group(4), m.group(5))
            if not run or (run[0][3], run[0][4]) == (entry[3], entry[4]):
                run.append(entry)
                continue
            _flush()
            run.append(entry)
            continue
        _flush()
        out.append(ln)
    _flush()
    return out


def _py_const_preview(node: Any, lines: list[str]) -> str:
    try:
        ln = lines[node.lineno - 1].strip()
        if "=" in ln and (rhs := ln.split("=", 1)[1].strip()) and len(rhs) <= 44 and not rhs.endswith(("(", "[", "{", "\\")):
            return f" = {rhs}"
    except (IndexError, AttributeError):
        pass
    return ""


def _parse_outline_entries(raw: str, lines: list[str], rel: str, suf: str, *, include_doc: bool = True) -> list[tuple[int, int, int, str, str]]:
    entries: list[tuple[int, int, int, str, str]] = []
    if suf == ".py":
        import ast
        try:
            tree = ast.parse(raw, filename=rel)
        except SyntaxError as exc:
            return [(exc.lineno or 1, exc.lineno or 1, 0, "SyntaxError", f"L{exc.lineno or 1}: [SyntaxError] {exc.msg}")]
        for node in tree.body:
            e_ln = getattr(node, "end_lineno", None) or getattr(node, "lineno", 1)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                args = [a.arg for a in node.args.args[:6]] + (["..."] if len(node.args.args) > 6 else []) + (["*", *(a.arg for a in node.args.kwonlyargs[:3])] if node.args.kwonlyargs else [])
                doc = (ast.get_docstring(node) or "").splitlines() if include_doc else []
                d_sfx = f" — {doc[0][:60]}" if doc and doc[0].strip() else ""
                entries.append((node.lineno, e_ln, 1 if node.name.startswith("_") else 0, node.name, f"L{node.lineno}-{e_ln}: def {node.name}({', '.join(args)}){d_sfx}"))
            elif isinstance(node, ast.ClassDef):
                ms = [f"{m.name}(L{m.lineno}-{m.end_lineno or m.lineno})" for m in node.body if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))]
                m_sfx = (f": {', '.join(ms[:12])}" + (f" (+{len(ms)-12})" if len(ms) > 12 else "")) if ms else ""
                entries.append((node.lineno, e_ln, 1 if node.name.startswith("_") else 0, node.name, f"L{node.lineno}-{e_ln}: class {node.name}{m_sfx}"))
            elif isinstance(node, (ast.Assign, ast.AnnAssign)):
                for t in (node.targets if isinstance(node, ast.Assign) else [node.target]):
                    if isinstance(t, ast.Name) and t.id.isupper() and len(t.id) >= 3:
                        rng = f"L{node.lineno}-{e_ln}" if e_ln > node.lineno else f"L{node.lineno}"
                        entries.append((node.lineno, e_ln, 2, t.id, f"{rng}: {t.id}{_py_const_preview(node, lines)}"))
        return entries

    if suf == ".json":
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError as exc:
            return [(exc.lineno or 1, exc.lineno or 1, 0, "JSONError", f"L{exc.lineno or 1}: [JSONError] {exc.msg}")]
        if isinstance(obj, dict):
            key_ln: dict[str, int] = {}
            for idx, ln in enumerate(lines, start=1):
                if (m_k := re.match(r'^\s{1,4}"([^"]+)"\s*:', ln)) and m_k.group(1) not in key_ln:
                    key_ln[m_k.group(1)] = idx
            for k, v in obj.items():
                ln_no = key_ln.get(k, 1)
                if isinstance(v, dict):
                    ks = list(v.keys())
                    sub = f", item_keys={list(v[ks[0]].keys())[:10]}" if (ks and isinstance(v[ks[0]], dict)) else ""
                    entries.append((ln_no, ln_no, 0, k, f'L{ln_no}: "{k}": object({len(v)} keys, sample={ks[:4]}{sub})'))
                elif isinstance(v, list):
                    sub = f", item_keys={list(v[0].keys())[:10]}" if (v and isinstance(v[0], dict)) else ""
                    entries.append((ln_no, ln_no, 0, k, f'L{ln_no}: "{k}": array({len(v)}{sub})'))
                else:
                    entries.append((ln_no, ln_no, 0, k, f'L{ln_no}: "{k}": {type(v).__name__}={str(v)[:60]!r}'))
        elif isinstance(obj, list):
            sub = f", item_keys={list(obj[0].keys())[:10]}" if (obj and isinstance(obj[0], dict)) else ""
            entries.append((1, len(lines), 0, "root", f"L1: root=array({len(obj)}{sub})"))
        return entries

    if suf == ".md":
        hdrs, in_fence = [], False
        for idx, ln in enumerate(lines, start=1):
            if ln.strip().startswith("```"):
                in_fence = not in_fence
            elif not in_fence and (m_h := _MD_HDR_RE.match(ln)):
                hdrs.append((idx, len(m_h.group(1)), m_h.group(1), m_h.group(2).strip()))
        return [
            (ln_no, max(ln_no, end_ln), 0, title, f"L{ln_no}-{max(ln_no, end_ln)}: {hashes} {title[:72]}")
            for i, (ln_no, lvl, hashes, title) in enumerate(hdrs)
            for end_ln in [next((hdrs[j][0] - 1 for j in range(i + 1, len(hdrs)) if hdrs[j][1] <= lvl), len(lines))]
        ]

    if suf in {".cfg", ".ini", ".toml", ".conf"}:
        secs = [(idx, m_i.group(1).strip()) for idx, ln in enumerate(lines, start=1) if not ln.strip().startswith(("#", ";")) and (m_i := _INI_SEC_RE.match(ln.strip()))]
        if secs:
            return [
                (ln_no, max(ln_no, (secs[i + 1][0] - 1) if (i + 1) < len(secs) else len(lines)), 0, sn, f"L{ln_no}-{max(ln_no, (secs[i + 1][0] - 1) if (i + 1) < len(secs) else len(lines))}: [{sn}]")
                for i, (ln_no, sn) in enumerate(secs)
            ]
        return [(idx, idx, 0, m_kv.group(1), f"L{idx}: {m_kv.group(1)} {m_kv.group(2)} {m_kv.group(3)[:50]}") for idx, ln in enumerate(lines, start=1) if (s := ln.strip()) and not s.startswith(("#", ";")) and (m_kv := _KV_LINE_RE.match(s))]

    for idx, ln in enumerate(lines, start=1):
        if (m_g := _GENERIC_SYM_RE.match(ln)):
            entries.append((idx, idx, 0, m_g.group(1), f"L{idx}: {ln.strip()[:80]}"))
        elif suf in {".sh", ".bash", ".zsh"} and ((m_sh := _SHELL_FN_RE.match(ln)) or (m_sh := _SHELL_KW_FN_RE.match(ln))):
            entries.append((idx, idx, 0, m_sh.group(1), f"L{idx}: function {m_sh.group(1)}()"))
    return entries


def build_code_outline(
    path: Path, repo_root: Path | None = None, *, include_doc: bool = True,
    line_slice: tuple[int, int] | None = None, query: str = "", max_items: int = 80, max_file_bytes: int | None = None,
    public_only: bool = False,
) -> dict[str, Any]:
    """Pure-Python (<5 ms, 0 GPU) full-file outline: pre-cap #L slicing, query filtering, and public-symbol priority."""
    rel = _rel_label(path, repo_root)
    raw, lines, raw_bytes = read_bounded_text(path, rel, max_file_bytes=max_file_bytes)
    entries = _parse_outline_entries(raw, lines, rel, path.suffix.lower(), include_doc=include_doc)
    if line_slice is not None:
        sl, el = line_slice
        entries = [e for e in entries if e[1] >= sl and e[0] <= el]
    if public_only:
        entries = [e for e in entries if e[2] == 0]
    raw_cnt = len(entries)
    pub_tot, priv_tot, const_tot = sum(e[2] == 0 for e in entries), sum(e[2] == 1 for e in entries), sum(e[2] == 2 for e in entries)

    q_lows = [t.lower() for t in extract_query_terms(query, exclude_file=rel) if len(t) >= 3]
    filtered_by_query = False
    if q_lows and entries:
        matched = [e for e in entries if any(t in e[3].lower() or t in e[4].lower() for t in q_lows)]
        if matched and len(matched) < len(entries):
            if _OUTLINE_PUBLIC_OVERVIEW_RE.search(query or "") and not _OUTLINE_PRIVATE_HINT_RE.search(query or ""):
                exact_q = set(q_lows)
                keep_ids = {id(e) for e in entries if e[2] == 0} | {id(e) for e in matched if (e[2] == 0 or e[3].lower() in exact_q)}
                if (kept_ov := [e for e in entries if id(e) in keep_ids]) and len(kept_ov) < len(entries):
                    entries, filtered_by_query = kept_ov, True
            else:
                entries, filtered_by_query = matched, True

    if not filtered_by_query and entries:
        prio_by_line = {e[0]: e[2] for e in entries}
        collapsed = [((int(m_l.group(1)) if (m_l := re.match(r"^L(\d+)", txt)) else 0), prio_by_line.get(int(m_l.group(1)) if m_l else 0, 1), txt) for txt in _collapse_indexed_runs([e[4] for e in entries])]
    else:
        collapsed = [(e[0], e[2], e[4]) for e in entries]

    total_groups = len(collapsed)
    if total_groups <= max_items:
        selected = collapsed
    else:
        chosen: list[tuple[int, int, str]] = []
        for prio in (0, 1, 2):
            if (room := max_items - len(chosen)) > 0:
                chosen.extend([ce for ce in collapsed if ce[1] == prio][:room])
        selected = sorted(chosen, key=lambda r: r[0])

    out_items = [redact_secrets(r[2]) for r in selected]
    if path.suffix.lower() == ".py":
        pub_shown = sum(r[1] == 0 for r in selected)
        cnt_lbl = (
            f"{f'{pub_shown}/{pub_tot} public symbols matched' if pub_shown > 0 else f'{len(out_items)}/{raw_cnt} symbols matched'} ({raw_cnt} total: {pub_tot} public, {priv_tot} private, {const_tot} consts)"
            if filtered_by_query
            else f"{raw_cnt} symbols ({pub_tot} public, {priv_tot} private, {const_tot} consts; showing {pub_shown}/{pub_tot} public)"
        )
    else:
        cnt_lbl = f"{raw_cnt} symbols ({total_groups} groups)" if total_groups < raw_cnt else f"{total_groups} symbol/section anchors"
    return {
        "file": rel, "lines": len(lines), "raw_bytes": raw_bytes, "items": out_items,
        "more": max(0, total_groups - len(out_items)), "filtered_by_query": filtered_by_query,
        "summary": f"CPU outline of {rel} ({len(lines)}L, {raw_bytes:,}B): {cnt_lbl}.",
    }


def scan_markers(
    context_items: list[tuple[Path, tuple[int, int] | None]], *, repo_root: Path | None = None,
    task: str = "", max_hits: int = 40, max_chars: int = 3600,
) -> list[str]:
    """Deterministic 100%-recall sweep for [TBD], [CONFLICT], TODO, FIXME, XXX markers."""
    wanted = {m.upper() for m in MARKER_QUERY_RE.findall(task or "")} or {"TBD", "CONFLICT", "TODO", "FIXME", "XXX"}
    pat = re.compile(rf"(?:\[(?:{'|'.join(sorted(wanted))})|\b(?:{'|'.join(sorted(wanted))})\b)", re.I)
    out, used = [], 0
    for p, lslice in context_items:
        lbl = _rel_label(p, repo_root)
        if (enc := detect_text_encoding(p)) is None:
            continue
        try:
            if p.stat().st_size > MAX_FILE_READ_BYTES:
                continue
            lines = p.read_text(encoding=enc, errors="replace").splitlines()
        except OSError:
            continue
        sl, el = lslice if lslice is not None else (1, len(lines))
        for idx in range(max(1, sl), min(len(lines), el) + 1):
            if (ln := lines[idx - 1].strip()) and pat.search(ln):
                entry = redact_secrets(f"{lbl}#L{idx}: {ln[:160]}")
                if len(out) >= max_hits or (used + len(entry)) > max_chars:
                    return out
                out.append(entry)
                used += len(entry)
    return out


def _extract_python(raw: str, lines: list[str], rel: str, *, task: str, line_slice: tuple[int, int] | None, max_chars: int = 6500) -> dict[str, Any]:
    import ast
    try:
        tree = ast.parse(raw, filename=rel)
    except SyntaxError as exc:
        return {"items": [f"L{exc.lineno or 1}: [SyntaxError] {exc.msg}"], "blocks": [], "coverage": "partial"}

    sl, el = line_slice if line_slice is not None else (1, len(lines))
    terms = extract_query_terms(task, exclude_file=rel)
    term_lows, want_calls = [t.lower() for t in terms], bool(_CALLSITE_HINT_RE.search(task or ""))

    nodes: list[tuple[str, str, int, int]] = []
    for node in tree.body:
        n_s, n_e = node.lineno, node.end_lineno or node.lineno
        if n_e < sl or n_s > el:
            continue
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            nodes.append(("func", node.name, n_s, n_e))
        elif isinstance(node, ast.ClassDef):
            nodes.append(("class", node.name, n_s, n_e))
            for sub in node.body:
                if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)) and (sub.end_lineno or sub.lineno) >= sl and sub.lineno <= el:
                    nodes.append(("method", f"{node.name}.{sub.name}", sub.lineno, sub.end_lineno or sub.lineno))
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            for t in (node.targets if isinstance(node, ast.Assign) else [node.target]):
                if isinstance(t, ast.Name):
                    nodes.append(("const", t.id, n_s, n_e))

    blocks, items, used_chars, truncated = [], [], 0, False

    def _add_block(kind: str, name: str, s_ln: int, e_ln: int, *, body_cap: int = 40, char_cap: int | None = None) -> None:
        nonlocal used_chars, truncated
        eff_e = min(e_ln, s_ln + body_cap - 1) if (e_ln - s_ln + 1) > body_cap else e_ln
        if char_cap is not None:
            kept, acc = [], 0
            for i in range(max(1, s_ln), min(len(lines), eff_e) + 1):
                ln_s = f"{i}: {redact_secrets(lines[i - 1])}"
                if kept and acc + len(ln_s) + 1 > char_cap:
                    break
                kept.append(ln_s)
                acc += len(ln_s) + 1
            eff_e, txt = (s_ln + len(kept) - 1 if kept else s_ln), "\n".join(kept)
        else:
            txt = "\n".join(f"{i}: {redact_secrets(lines[i - 1])}" for i in range(max(1, s_ln), min(len(lines), eff_e) + 1))
        if eff_e < e_ln:
            txt += f"\n... [L{eff_e + 1}-L{e_ln} omitted; if needed: mode='slice' files=['{rel}#L{s_ln}-L{e_ln}']]"
            truncated = True
        if used_chars + len(txt) > max_chars and blocks:
            truncated = True
            return
        used_chars += len(txt)
        blocks.append({"file": rel, "kind": kind, "name": name, "lines": f"L{s_ln}-L{eff_e}", "text": txt})
        items.append(redact_secrets(f"L{s_ln}-{e_ln}: [{kind}] {name}"))

    if want_calls and term_lows:
        targets, call_hits = {t.split(".")[-1] for t in term_lows if len(t) >= 3}, []
        def _walk(cur: ast.AST, encl: str) -> None:
            for ch in ast.iter_child_nodes(cur):
                nxt = (f"{encl}.{ch.name}" if encl != "<module>" else ch.name) if isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) else encl
                if isinstance(ch, ast.Call):
                    cn = ch.func.id if isinstance(ch.func, ast.Name) else (ch.func.attr if isinstance(ch.func, ast.Attribute) else "")
                    if cn and cn.lower() in targets and sl <= ch.lineno <= el:
                        call_hits.append(redact_secrets(f"L{ch.lineno}: [call:{encl}] {lines[ch.lineno - 1].strip()[:140]}"))
                _walk(ch, nxt)
        _walk(tree, "<module>")
        items.extend(call_hits[:40])
        truncated = truncated or (len(call_hits) > 40)

    seen_spans: set[tuple[int, int]] = set()
    if term_lows:
        exact = [e for e in nodes if e[1].split(".")[-1].lower() in term_lows or e[1].lower() in term_lows]
        exact_names = {e[1].lower() for e in exact} | {e[1].split(".")[-1].lower() for e in exact}
        unmatched = [t for t in term_lows if t not in exact_names]
        sub = [e for e in nodes if e not in exact and any(len(t) >= 4 and (t in e[1].lower()) for t in unmatched)]
        ordered = [e for e in (exact + sub) if not ((e[2], e[3]) in seen_spans or seen_spans.add((e[2], e[3])))]
        if ordered:
            raw_lens = [sum(len(lines[i - 1]) + 7 for i in range(max(1, e[2]), min(len(lines), min(e[3], e[2] + (95 if e[0] != "class" else 30) - 1)) + 1)) for e in ordered]
            rem_c, rem_n, floor_share, fair_caps = max_chars, len(ordered), min(400, max(160, max_chars // max(1, len(ordered)))), {}
            for idx, rl in sorted(enumerate(raw_lens), key=lambda p: p[1]):
                share = max(floor_share, rem_c // max(1, rem_n))
                fair_caps[idx] = max(120, share - 110) if rl > share else rl + 64
                rem_c, rem_n = max(0, rem_c - min(rl, share)), rem_n - 1
            for idx, (kind, name, n_s, n_e) in enumerate(ordered):
                _add_block(kind, name, n_s, n_e, body_cap=95 if kind != "class" else 30, char_cap=fair_caps[idx])

    ident_unmatched = [t.lower() for t in terms if ("_" in t or bool(re.search(r"[a-z][A-Z]", t))) and t.lower() not in {b["name"].split(".")[-1].lower() for b in blocks} and not any(t.lower() in b["name"].lower() for b in blocks)]
    if (body_q := term_lows if not blocks else (ident_unmatched if used_chars < max_chars - 900 else [])):
        scored = []
        for entry in nodes:
            if entry[0] == "method" or (entry[2], entry[3]) in seen_spans:
                continue
            body_l = "\n".join(lines[entry[2] - 1 : entry[3]]).lower()
            if (uniq := sum(1 for t in body_q if len(t) >= 3 and t in body_l)) > 0:
                scored.append((uniq, sum(body_l.count(t) for t in body_q if len(t) >= 3), entry))
        b_lim, b_cap = (6, 30) if not blocks else (3, 90)
        for _, _, (kind, name, n_s, n_e) in sorted(scored, key=lambda r: (r[0], r[1]), reverse=True)[:b_lim]:
            seen_spans.add((n_s, n_e))
            _add_block(kind, name, n_s, n_e, body_cap=b_cap)

    if term_lows:
        emitted_low = "\n".join(b["text"] for b in blocks).lower()
        if (missing := [t for t in term_lows if len(t) >= 4 and t not in emitted_low]):
            lit_hits, covered_m = [], set()
            for idx in range(max(1, sl), min(len(lines), el) + 1):
                ln_l = lines[idx - 1].lower()
                if (matched_t := [t for t in missing if t in ln_l and t not in covered_m]):
                    covered_m.update(matched_t)
                    lit_hits.append((idx, lines[idx - 1].strip()))
                    if len(lit_hits) >= 12 or len(covered_m) == len(missing):
                        break
            if lit_hits:
                blocks.append({"file": rel, "kind": "literal_hits", "name": ",".join(sorted(covered_m))[:60], "lines": f"L{lit_hits[0][0]}-L{lit_hits[-1][0]}", "text": "\n".join(f"{n}: {redact_secrets(t[:180])}" for n, t in lit_hits)})
                items.extend(redact_secrets(f"L{n}: [literal_hit] {t[:140]}") for n, t in lit_hits)

    if not blocks and not items:
        items = [f"L{n_s}-{n_e}: [{k}] {nm}" for k, nm, n_s, n_e in nodes if k != "method" and not nm.startswith("_")]
    return {"items": items, "blocks": blocks, "coverage": "partial" if truncated else "complete"}


def _extract_markdown(lines: list[str], rel: str, *, task: str, line_slice: tuple[int, int] | None, max_chars: int = 7500) -> dict[str, Any]:
    sl, el = line_slice if line_slice is not None else (1, len(lines))
    groups = _term_variant_groups(extract_query_terms(task, exclude_file=rel))
    want_all = bool(re.search(r"\b(?:all tables?|full bom|entire bom|full bill of materials|all rows|all settings|all parameters|all specs)\b", task or "", re.I))
    want_warn = bool(re.search(r"\b(?:forbidden|prohibited|avoid|never|warning|caution|unsafe|danger|critical)\b", task or "", re.I))

    tables, alerts, cur_sec, in_fence, i, limit = [], [], "(top)", False, sl - 1, min(len(lines), el)
    while i < limit:
        ln, ln_no = lines[i], i + 1
        if ln.strip().startswith("```"):
            in_fence = not in_fence; i += 1; continue
        if in_fence:
            i += 1; continue
        if (m_h := _MD_HDR_RE.match(ln)):
            cur_sec = m_h.group(2).strip(); i += 1; continue
        if "|" in ln and (i + 1) < limit and _MD_TABLE_SEP_RE.match(lines[i + 1]):
            rows, j = [], i + 2
            while j < limit and "|" in lines[j] and lines[j].strip():
                rows.append((j + 1, lines[j].strip())); j += 1
            tables.append({"section": cur_sec, "start_line": ln_no, "header": ln.strip(), "rows": rows})
            i = j; continue
        if (m_al := _MD_ALERT_RE.match(ln)):
            a_lines, j = [(ln_no, ln)], i + 1
            while j < limit and lines[j].lstrip().startswith(">"):
                a_lines.append((j + 1, lines[j])); j += 1
            alerts.append({"section": cur_sec, "kind": m_al.group(1).upper(), "start_line": ln_no, "end_line": a_lines[-1][0], "lines": a_lines})
            i = j; continue
        i += 1

    line_data = [(idx, s, s.lower(), _compact_alnum(s)) for idx in range(sl, limit + 1) if (s := lines[idx - 1].strip()) and not s.startswith(("---", "***", "<img", "<div", "</div", "<p ", "</p>", "<br", "[!["))]
    df = [sum(1 for _, _, low, comp in line_data if _group_matches(low, comp, g)) for g in groups]
    ubiq_cap, has_rare = max(6, int(len(line_data) * 0.22)), any(0 < d <= 3 for d in df)
    sig_idx = [gi for gi, g in enumerate(groups) if len(groups) < 4 or (df[gi] <= ubiq_cap and not (len(g[0][0]) <= 2 and g[0][0].isalpha() and df[gi] >= 5 and has_rare))] or list(range(len(groups)))
    sig_groups, rare_groups = [groups[gi] for gi in sig_idx], [groups[gi] for gi in sig_idx if 0 < df[gi] <= 4]
    blocks, items, used, truncated = [], [], 0, False

    def _emit(kind: str, name: str, s_ln: int, e_ln: int, txt: str) -> None:
        nonlocal used, truncated
        clean = "\n".join(redact_secrets(ln) for ln in txt.splitlines())
        if used + len(clean) > max_chars and blocks:
            truncated = True; return
        used += len(clean)
        blocks.append({"file": rel, "kind": kind, "name": name, "lines": f"L{s_ln}-L{e_ln}", "text": clean})
        items.append(redact_secrets(f"L{s_ln}-{e_ln}: [{kind}] {name}"))

    for tbl in tables:
        m_rows = tbl["rows"] if (want_all or not sig_groups) else [(rn, rt) for rn, rt in tbl["rows"] if _text_matches_groups(rt.lower(), _compact_alnum(rt), sig_groups)]
        if not m_rows:
            sec_s = tbl["section"] + " " + tbl["header"]
            if len(tbl["rows"]) <= 10 and _text_matches_groups(sec_s.lower(), _compact_alnum(sec_s), rare_groups or sig_groups):
                m_rows = tbl["rows"]
            else:
                continue
        _emit("table", tbl["section"], tbl["start_line"], m_rows[-1][0], "\n".join([f"{tbl['start_line']}: {tbl['header']}", *(f"{rn}: {rt}" for rn, rt in m_rows)]))

    for al in alerts:
        al_txt = al["section"] + " " + " ".join(x for _, x in al["lines"])
        al_l, al_c = al_txt.lower(), _compact_alnum(al_txt)
        if want_all or not sig_groups or (want_warn and al["kind"] in {"CAUTION", "WARNING"}) or (bool(rare_groups) and _text_matches_groups(al_l, al_c, rare_groups)) or sum(1 for g in sig_groups if _group_matches(al_l, al_c, g)) >= (2 if len(sig_groups) >= 4 else 1):
            _emit(f"alert:{al['kind']}", al["section"], al["start_line"], al["end_line"], "\n".join(f"{rn}: {rt}" for rn, rt in al["lines"]))

    if sig_idx:
        covered = {int(m_r.group(1)) for blk in blocks for m_r in re.finditer(r"^(\d+):", blk["text"], re.M)}
        em_all = "\n".join(b["text"] for b in blocks)
        em_l, em_c = em_all.lower(), _compact_alnum(em_all)
        uncov_g = {gi for gi in sig_idx if df[gi] > 0 and not _group_matches(em_l, em_c, groups[gi])}
        scored_p = []
        for idx, s, low, comp in line_data:
            if idx in covered or "|" in s:
                continue
            if (m_g := {gi for gi in sig_idx if _group_matches(low, comp, groups[gi])}) and (any(df[gi] <= 3 for gi in m_g) or len(m_g) >= (2 if len(sig_idx) >= 4 else 1) or (m_g & uncov_g)):
                scored_p.append((sum(1.0 / max(1, df[gi]) for gi in m_g), len(m_g), idx, s, m_g))
        scored_p.sort(key=lambda r: (-r[0], -r[1], r[2]))
        chosen_p, covered_g = [], set(sig_idx) - uncov_g
        for row in scored_p:
            if len(chosen_p) < 8 or (len(chosen_p) < 12 and (row[4] - covered_g)):
                chosen_p.append(row); covered_g.update(row[4])
        if chosen_p:
            chosen_p.sort(key=lambda r: r[2])
            _emit("matched_lines", "prose", chosen_p[0][2], chosen_p[-1][2], "\n".join(f"{r[2]}: {r[3]}" for r in chosen_p))
    return {"items": items, "blocks": blocks, "coverage": "partial" if truncated else "complete"}


def _walk_json_paths(obj: Any, prefix: str = "", depth: int = 0) -> list[tuple[str, str, Any]]:
    out: list[tuple[str, str, Any]] = []
    if depth > 6 or not isinstance(obj, dict):
        return out
    for k, v in obj.items():
        path = f"{prefix}.{k}" if prefix else str(k)
        out.append((path, str(k), v))
        if isinstance(v, dict):
            out.extend(_walk_json_paths(v, path, depth + 1))
        elif isinstance(v, list):
            for i, el in enumerate(v[:64]):
                if isinstance(el, dict):
                    ep = f"{path}[{i}]"
                    out.append((ep, str(k), el))
                    out.extend(_walk_json_paths(el, ep, depth + 1))
    return out


def _extract_json(raw: str, lines: list[str], rel: str, *, task: str, line_slice: tuple[int, int] | None, max_chars: int = 6500) -> dict[str, Any]:
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError as exc:
        return {"items": [f"L{exc.lineno or 1}: [JSONError] {exc.msg}"], "blocks": [], "coverage": "partial"}

    sl, el = line_slice if line_slice is not None else (1, len(lines))
    terms = extract_query_terms(task, exclude_file=rel)
    key_lines: dict[str, list[int]] = {}
    for idx in range(sl, min(len(lines), el) + 1):
        if (m_k := re.match(r'^\s*"([^"]+)"\s*:', lines[idx - 1])):
            key_lines.setdefault(m_k.group(1).lower(), []).append(idx)

    def _anchored_line(path_lbl: str, leaf_k: str) -> int:
        floor_ln = sl
        for seg in [p.lower() for p in re.split(r"\.|\[|\]", path_lbl) if p and not p.isdigit()][:-1]:
            if (nxt := next((ln for ln in (key_lines.get(seg) or []) if ln >= floor_ln), None)) is not None:
                floor_ln = nxt
        leaf_cands = key_lines.get(leaf_k.lower()) or []
        return next((ln for ln in leaf_cands if ln >= floor_ln), leaf_cands[0] if leaf_cands else floor_ln)

    flat_paths = _walk_json_paths(obj)
    term_lows = [t.lower() for t in terms]
    term_set = set(term_lows)
    matched_parent_prefixes: set[str] = set()
    for cp, cl, _ in flat_paths:
        if cl.lower() in term_set:
            cp_l = cp.lower()
            while (dot_idx := cp_l.rfind(".")) > 0:
                cp_l = cp_l[:dot_idx]
                matched_parent_prefixes.add(cp_l)
    scope_prefixes = [fp.lower() for fp, lf, vl in flat_paths if isinstance(vl, dict) and (lf.lower() in term_set or fp.lower() in term_set) and fp.lower() in matched_parent_prefixes]
    leaf_scopes = [s for s in scope_prefixes if not any(o != s and o.startswith(s + ".") for o in scope_prefixes)]
    raw_cands, seen_cands = [], set()

    def _queue(path_lbl: str, leaf_k: str, node: Any) -> None:
        if (pl := path_lbl.lower()) not in seen_cands:
            seen_cands.add(pl)
            raw_cands.append((path_lbl, leaf_k, node))

    for tok in terms:
        node, ok = obj, True
        for part in [p for p in re.split(r"\.|\[|\]", tok) if p]:
            if isinstance(node, dict) and part in node:
                node = node[part]
            elif isinstance(node, list) and part.isdigit() and 0 <= int(part) < len(node):
                node = node[int(part)]
            else:
                ok = False; break
        if ok:
            _queue(tok, tok.split(".")[-1].split("[")[0], node)
            continue
        t_low = tok.lower()
        hits = [(fp, lf, vl) for fp, lf, vl in flat_paths if lf.lower() == t_low or fp.lower() == t_low] or [
            (fp, lf, vl) for fp, lf, vl in flat_paths if isinstance(vl, dict) and any(isinstance(sv, str) and sv.lower() == t_low for sv in vl.values())
        ]
        if leaf_scopes and len(hits) > 1 and (scoped := [h for h in hits if any(h[0].lower() == sc or h[0].lower().startswith(sc + ".") for sc in leaf_scopes)]):
            hits = scoped
        for fp, lf, vl in hits:
            _queue(fp, lf, vl)

    cand_paths_low = [c[0].lower() for c in raw_cands]
    filtered = [c for c in raw_cands if not (isinstance(c[2], dict) and any(op.startswith(c[0].lower() + ".") for op in cand_paths_low))]
    items, blocks, used, truncated = [], [], 0, False
    for path_lbl, leaf_k, node in filtered:
        ln_no = _anchored_line(path_lbl, leaf_k)
        val_s = redact_secrets(json.dumps(node, separators=(",", ":"), ensure_ascii=False))
        if len(val_s) > 1600:
            val_s, truncated = val_s[:1600] + "... [truncated]", True
        entry_len = len(val_s) + len(path_lbl) + 32
        if used + entry_len <= max_chars or not blocks:
            used += entry_len
            blocks.append({"file": rel, "kind": "json_path", "name": path_lbl, "lines": f"L{ln_no}-L{ln_no}", "text": f"{ln_no}: {path_lbl} = {val_s}"})
            items.append(redact_secrets(f"L{ln_no}: {path_lbl} = {val_s[:120]}"))
        else:
            truncated = True

    if not blocks and terms:
        if (hits := [(idx, lines[idx - 1].strip()) for idx in range(sl, min(len(lines), el) + 1) if any(t in lines[idx - 1].lower() for t in term_lows)]):
            sel, truncated = hits[:30], len(hits) > 30
            blocks.append({"file": rel, "kind": "json_lines", "name": "matched", "lines": f"L{sel[0][0]}-L{sel[-1][0]}", "text": "\n".join(f"{n}: {redact_secrets(s)}" for n, s in sel)})
            items.extend(redact_secrets(f"L{n}: {s[:140]}") for n, s in sel[:20])
    if not items and not blocks:
        items = [redact_secrets(e[4]) for e in _parse_outline_entries(raw, lines, rel, ".json", include_doc=False)[:60]]
    return {"items": items, "blocks": blocks, "coverage": "partial" if truncated else "complete"}


def _extract_toml_ini_cfg(lines: list[str], rel: str, *, task: str, line_slice: tuple[int, int] | None, max_chars: int = 6500) -> dict[str, Any]:
    sl, el = line_slice if line_slice is not None else (1, len(lines))
    t_lows = [t.lower() for t in extract_query_terms(task, exclude_file=rel)]
    sections: list[dict[str, Any]] = []
    cur: dict[str, Any] = {"name": "(root)", "start_line": sl, "entries": []}
    for idx in range(sl, min(len(lines), el) + 1):
        s = lines[idx - 1].strip()
        if not s or s.startswith(("#", ";")):
            continue
        if (m_sec := _INI_SEC_RE.match(s)):
            if cur["entries"] or cur["name"] != "(root)":
                sections.append(cur)
            cur = {"name": m_sec.group(1).strip(), "start_line": idx, "entries": []}
        elif (m_kv := _KV_LINE_RE.match(s)):
            cur["entries"].append((idx, m_kv.group(1).strip('"\''), s))
    if cur["entries"] or cur["name"] != "(root)":
        sections.append(cur)

    matched_secs = [s for s in sections if t_lows and any(t == s["name"].lower() or (len(t) >= 3 and t in s["name"].lower()) for t in t_lows)]
    blocks, items, used, truncated = [], [], 0, False
    for sec in (matched_secs or sections):
        sl_n = sec["name"].lower()
        sec_hit = (not t_lows) or any(t == sl_n or t in sl_n for t in t_lows)
        ents = [(n, k, fs) for n, k, fs in sec["entries"] if sec_hit or any(t in (f"{sl_n}.{k.lower()}" if sec["name"] != "(root)" else k.lower()) or t in fs.lower() for t in t_lows)]
        if not sec_hit and not ents:
            continue
        body = ([f"{sec['start_line']}: [{sec['name']}]"] if sec["name"] != "(root)" else []) + [f"{n}: {fs}" for n, _, fs in ents]
        txt = "\n".join(redact_secrets(ln) for ln in body)
        if used + len(txt) > max_chars and blocks:
            truncated = True; break
        used += len(txt)
        e_ln = ents[-1][0] if ents else sec["start_line"]
        blocks.append({"file": rel, "kind": "config_section", "name": sec["name"], "lines": f"L{sec['start_line']}-L{e_ln}", "text": txt})
        pfx = f"{sec['name']}." if sec["name"] != "(root)" else ""
        if ents:
            for n, _, fs in ents[:12]:
                if len(items) < 28:
                    items.append(redact_secrets(f"L{n}: {pfx}{fs[:140]}"))
        else:
            items.append(redact_secrets(f"L{sec['start_line']}: [{sec['name']}]"))
    return {"items": items, "blocks": blocks, "coverage": "partial" if truncated else "complete"}


def extract_from_text(
    raw: str, lines: list[str], raw_bytes: int, rel: str, suf: str, *, task: str = "",
    line_slice: tuple[int, int] | None = None, max_chars: int | None = None,
) -> dict[str, Any]:
    """Dispatch deterministic 0-GPU extraction on already-loaded text."""
    if suf == ".py":
        res = _extract_python(raw, lines, rel, task=task, line_slice=line_slice, max_chars=max_chars or 6500)
    elif suf == ".md":
        res = _extract_markdown(lines, rel, task=task, line_slice=line_slice, max_chars=max_chars or 7500)
    elif suf == ".json":
        res = _extract_json(raw, lines, rel, task=task, line_slice=line_slice, max_chars=max_chars or 6500)
    elif suf in {".toml", ".ini", ".cfg", ".conf"}:
        res = _extract_toml_ini_cfg(lines, rel, task=task, line_slice=line_slice, max_chars=max_chars or 6500)
    else:
        sl, el = line_slice if line_slice is not None else (1, len(lines))
        terms = [t.lower() for t in extract_query_terms(task, exclude_file=rel) if len(t) >= 2]
        hits = [(idx, lines[idx - 1]) for idx in range(sl, min(len(lines), el) + 1) if (not terms) or any(t in lines[idx - 1].lower() for t in terms)]
        sel = hits[:40]
        res = {
            "items": [redact_secrets(f"L{n}: {ln.strip()[:140]}") for n, ln in sel[:25]],
            "blocks": ([{"file": rel, "kind": "matched_lines", "name": rel, "lines": f"L{sel[0][0]}-L{sel[-1][0]}", "text": "\n".join(f"{n}: {redact_secrets(ln)}" for n, ln in sel)}] if sel else []),
            "coverage": "partial" if len(hits) > 40 else "complete",
        }
    return {
        "file": rel, "lines": len(lines), "raw_bytes": raw_bytes, "provenance": "disk_verbatim",
        "items": res["items"], "blocks": res["blocks"], "coverage": res["coverage"],
        "summary": f"CPU extract of {rel} ({len(lines)}L, {raw_bytes:,}B): {len(res['blocks'])} verbatim block(s), {len(res['items'])} anchor(s).",
    }


def extract_from_file(
    path: Path, repo_root: Path | None = None, *, task: str = "",
    line_slice: tuple[int, int] | None = None, max_file_bytes: int | None = None, max_chars: int | None = None,
) -> dict[str, Any]:
    """Dispatch deterministic 0-GPU extraction by file format and query intent."""
    rel = _rel_label(path, repo_root)
    raw, lines, raw_bytes = read_bounded_text(path, rel, max_file_bytes=max_file_bytes)
    return extract_from_text(raw, lines, raw_bytes, rel, path.suffix.lower(), task=task, line_slice=line_slice, max_chars=max_chars)


def slice_files(
    context_items: list[tuple[Path, tuple[int, int] | None]], *, repo_root: Path | None = None,
    max_total_chars: int = 7400, unsliced_cap_lines: int = 120, max_file_bytes: int | None = None,
) -> dict[str, Any]:
    """Exact multi-range `#L` disk slicer & `<= 4 KB` 0-GPU pass-through with fair water-fill budgeting."""
    cap = max_file_bytes if max_file_bytes is not None else MAX_FILE_READ_BYTES
    staged, total_raw = [], 0
    for p, lslice in context_items:
        rel, st_size = _rel_label(p, repo_root), p.stat().st_size
        if (enc := detect_text_encoding(p)) is None:
            raise ValueError(f"[BINARY_FILE] {rel} is binary and cannot be sliced as text.")
        if lslice is None and st_size > cap:
            raise ValueError(f"[FILE_TOO_LARGE] {rel} ({st_size:,} bytes > {cap:,} limit); pass #L slices.")
        if lslice is not None and st_size > cap:
            sl, el = lslice
            sel, tot = [], 0
            with p.open("r", encoding=enc, errors="replace") as fh:
                for idx, ln in enumerate(fh, start=1):
                    tot = idx
                    if idx < sl:
                        continue
                    if idx > el:
                        break
                    sel.append(f"{idx}: {redact_secrets(ln.rstrip(chr(10)).rstrip(chr(13)))}")
            e_eff, raw_b, partial = (sl + len(sel) - 1 if sel else sl), sum(len(x.encode("utf-8", errors="ignore")) + 1 for x in sel), False
        else:
            all_lines = p.read_text(encoding=enc, errors="replace").splitlines()
            tot = len(all_lines)
            if lslice is not None:
                sl, el, partial = max(1, lslice[0]), (min(tot, lslice[1]) if tot > 0 else lslice[0]), False
            elif st_size <= SMALL_PASSTHROUGH_BYTES:
                sl, el, partial = 1, tot, False
            else:
                sl, el, partial = 1, min(tot, unsliced_cap_lines), tot > unsliced_cap_lines
            sel = [f"{idx}: {redact_secrets(all_lines[idx - 1])}" for idx in range(sl, el + 1)] if tot > 0 and el >= sl else []
            if lslice is not None and p.suffix.lower() == ".py" and sl > 1 and sel:
                if (hdr_ln := _parent_header_line(rel, all_lines, sl)) and hdr_ln < sl:
                    sel.insert(0, f"{hdr_ln}: {redact_secrets(all_lines[hdr_ln - 1])}")
            raw_b = (
                sum(len(all_lines[idx - 1].encode("utf-8", errors="ignore")) + 1 for idx in range(sl, el + 1))
                if (lslice is not None and tot > 0 and el >= sl)
                else (0 if lslice is not None else st_size)
            )
            e_eff = el
        total_raw += raw_b
        txt = "\n".join(sel)
        staged.append((rel, sl, e_eff, tot, lslice is None and st_size <= SMALL_PASSTHROUGH_BYTES, partial, sel, txt, json_str_bytes(txt)))

    fair_caps = _water_fill_caps([row[8] for row in staged], max(160, int(max_total_chars)))
    slices_out, any_partial = [], False
    for idx_s, (rel, sl, e_eff, tot, is_pt, partial, sel, txt, sz_i) in enumerate(staged):
        cap_i = fair_caps[idx_s]
        if sz_i > cap_i:
            kept, acc, limit_b = [], 0, max(120, cap_i - 54)
            for ln in sel:
                ln_b = json_str_bytes(ln)
                if kept and acc + ln_b + 2 > limit_b:
                    break
                kept.append(ln)
                acc += ln_b + 2
            if not kept and sel:
                kept.append(sel[0][:max(64, limit_b // 2)])
            txt, partial = "\n".join(kept) + "\n... [wire cap reached; narrow #L range]", True
        any_partial = any_partial or partial
        slices_out.append({"file": rel, "start_line": sl, "end_line": e_eff, "total_lines": tot, "lines": f"L{sl}-L{e_eff}", "passthrough": is_pt, "truncated": partial, "text": txt})
    return {"slices": slices_out, "raw_bytes": total_raw, "coverage": "partial" if any_partial else "complete", "summary": f"CPU slice across {len(slices_out)} range(s) ({total_raw:,}B)."}


def _extract_block_lines(ctx_lines: list[str], start_idx: int, max_lines: int = 120) -> str:
    raw0 = _LINE_NUM_PREFIX_RE.sub("", ctx_lines[start_idx])
    base_indent = len(raw0) - len(raw0.lstrip(" \t"))
    pdepth = raw0.count("(") + raw0.count("[") + raw0.count("{") - raw0.count(")") - raw0.count("]") - raw0.count("}")
    in_header = not (pdepth <= 0 and bool(_HEADER_END_RE.search(raw0)))
    end_idx = min(len(ctx_lines), start_idx + max_lines)
    for j in range(start_idx + 1, end_idx):
        stripped = _LINE_NUM_PREFIX_RE.sub("", ctx_lines[j])
        if stripped.startswith(("# [in: ", "===")):
            end_idx = j
            break
        s_trim = stripped.strip()
        if in_header:
            pdepth += stripped.count("(") + stripped.count("[") + stripped.count("{") - stripped.count(")") - stripped.count("]") - stripped.count("}")
            if pdepth <= 0 and _HEADER_END_RE.search(s_trim):
                in_header = False
            continue
        if s_trim and not s_trim.startswith("#") and (len(stripped) - len(stripped.lstrip(" \t"))) <= base_indent and not s_trim.startswith((")", "]", "}")):
            end_idx = j
            break
    while end_idx > start_idx + 1 and not _LINE_NUM_PREFIX_RE.sub("", ctx_lines[end_idx - 1]).strip():
        end_idx -= 1
    return "\n".join(ctx_lines[start_idx:end_idx])


_CONST_ASSIGN_RE = re.compile(r"^([A-Z][A-Z0-9_]{2,})\s*(?::[^=]+)?=\s*")


def _extract_const_lines(ctx_lines: list[str], start_idx: int, max_lines: int = 10) -> str:
    raw0 = _LINE_NUM_PREFIX_RE.sub("", ctx_lines[start_idx])
    pdepth = raw0.count("(") + raw0.count("[") + raw0.count("{") - raw0.count(")") - raw0.count("]") - raw0.count("}")
    end_idx = start_idx + 1
    while pdepth > 0 and end_idx < min(len(ctx_lines), start_idx + max_lines):
        raw_j = _LINE_NUM_PREFIX_RE.sub("", ctx_lines[end_idx])
        pdepth += raw_j.count("(") + raw_j.count("[") + raw_j.count("{") - raw_j.count(")") - raw_j.count("]") - raw_j.count("}")
        end_idx += 1
    return "\n".join(ctx_lines[start_idx:end_idx])


def extract_failing_symbol_bodies(err_detail: str, code_text: str, ctx_text: str, max_chars: int = 7200) -> str:
    """Extract verbatim def/class bodies, 1-hop helpers, and referenced constants for failing test callees."""
    if not (err_detail and code_text and ctx_text):
        return ""
    import ast
    failing_tests = {next(g for g in m if g) for m in _FAILING_TEST_NAME_RE.findall(err_detail)}
    try:
        tree = ast.parse(code_text)
    except SyntaxError:
        return ""
    imported_syms = {nm for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) for a in node.names for nm in (a.name, a.asname) if nm}
    called_syms = {
        sub.func.id if isinstance(sub.func, ast.Name) else sub.func.attr
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and (not failing_tests or node.name in failing_tests)
        for sub in ast.walk(node)
        if isinstance(sub, ast.Call) and isinstance(sub.func, (ast.Name, ast.Attribute))
    }
    if not called_syms:
        return ""
    ctx_lines = ctx_text.splitlines()
    all_defs: dict[str, int] = {}
    all_consts: dict[str, int] = {}
    for idx, ln in enumerate(ctx_lines):
        if (m := _DEF_OR_CLASS_LINE_RE.match(ln)) and m.group(2) not in all_defs:
            all_defs[m.group(2)] = idx
        else:
            raw = _LINE_NUM_PREFIX_RE.sub("", ln)
            if (mc := _CONST_ASSIGN_RE.match(raw)) and mc.group(1) not in all_consts:
                all_consts[mc.group(1)] = idx
    primary = {nm: idx for nm, idx in all_defs.items() if nm in called_syms}
    out_chunks: list[str] = []
    seen_defs: set[str] = set()
    used = 0
    for nm, idx in sorted(primary.items(), key=lambda kv: (0 if kv[0] in imported_syms else 1, kv[1])):
        txt = _extract_block_lines(ctx_lines, idx, max_lines=120)
        if used + len(txt) <= max_chars:
            out_chunks.append(txt); used += len(txt); seen_defs.add(nm)
        elif not out_chunks:
            out_chunks.append(txt[:max_chars]); used = max_chars; seen_defs.add(nm)
    if not out_chunks:
        return ""
    # 1-hop helper closure for callees referenced inside the primary failing body
    helper_calls = set(re.findall(r"\b([A-Za-z_][A-Za-z0-9_]{1,64})\s*\(", "\n".join(out_chunks)))
    for nm, idx in sorted(((k, all_defs[k]) for k in helper_calls if k in all_defs and k not in seen_defs), key=lambda kv: kv[1]):
        txt = _extract_block_lines(ctx_lines, idx, max_lines=60)
        if used + len(txt) + 2 <= max_chars:
            out_chunks.append(txt); used += len(txt) + 2; seen_defs.add(nm)
    # Referenced module-level constant closure (prevents blind heals when >16KB context is dropped)
    ref_consts = set(re.findall(r"\b([A-Z][A-Z0-9_]{2,})\b", "\n".join(out_chunks)))
    const_chunks: list[str] = []
    for _, idx in sorted(((k, all_consts[k]) for k in ref_consts if k in all_consts), key=lambda kv: kv[1]):
        ctxt = _extract_const_lines(ctx_lines, idx)
        if used + len(ctxt) + 1 <= max_chars:
            const_chunks.append(ctxt); used += len(ctxt) + 1
    if const_chunks:
        return "\n".join(const_chunks) + "\n\n" + "\n\n".join(out_chunks)
    return "\n\n".join(out_chunks)


# ---------------------------------------------------------------------------
# 5. Multi-file directory outline & glob exact extractor
# ---------------------------------------------------------------------------

def sanitize_dir_text(text: str, *, keep_newlines: bool = False) -> str:
    """Scrub extended secrets, ANSI escapes, BiDi overrides, control chars, and lone surrogates."""
    if not text:
        return ""
    s = str(text)
    if not (not keep_newlines and s.isascii() and s.isprintable()):
        s = strip_bidi_and_invisible(strip_ansi_and_ctrl(s.encode("utf-8", errors="replace").decode("utf-8"), keep_newlines=keep_newlines))
    return redact_extended_secrets(s)


def _fmt_compact_bytes(n_bytes: int) -> str:
    if n_bytes >= 1024:
        kb = n_bytes / 1024.0
        return f"{kb:.0f}KB" if kb >= 10.0 else f"{kb:.1f}KB"
    return f"{n_bytes}B"


def fast_top_symbols(raw: str, lines: list[str], suf: str) -> list[str]:
    """Sub-millisecond top-level public symbol/heading/section extractor for directory outlines."""
    if suf == ".py":
        pub, priv = [], []
        for m in _PY_TOP_SYM_RE.finditer(raw):
            name = m.group(2)
            (priv if name.startswith("_") else pub).append(f"class {name}" if m.group(1) else name)
        return list(dict.fromkeys(pub)) if pub else list(dict.fromkeys(priv))[:8]
    if suf == ".md":
        hdrs, in_fence = [], False
        for ln in lines:
            if ln.strip().startswith("```"):
                in_fence = not in_fence
            elif not in_fence and (m_h := _MD_HDR_RE.match(ln)) and len(m_h.group(1)) <= 2:
                hdrs.append(m_h.group(2).strip()[:48])
        return hdrs
    if suf == ".json":
        keys, seen = [], set()
        for ln in lines[:400]:
            if (m_k := _JSON_TOP_KEY_RE.match(ln)) and m_k.group(1) not in seen:
                seen.add(m_k.group(1)); keys.append(m_k.group(1))
                if len(keys) >= 16:
                    break
        return keys
    if suf in {".toml", ".ini", ".cfg", ".conf"}:
        return list(dict.fromkeys(f"[{m_i.group(1).strip()}]" for ln in lines if (s := ln.strip()) and not s.startswith(("#", ";")) and (m_i := _INI_SEC_RE.match(s))))
    if suf in {".sh", ".bash", ".zsh"}:
        return list(dict.fromkeys(f"{m_sh.group(1)}()" for ln in lines if (m_sh := _SHELL_FN_RE.match(ln)) or (m_sh := _SHELL_KW_FN_RE.match(ln))))
    return list(dict.fromkeys(m_g.group(1) for ln in lines if (m_g := _GENERIC_SYM_RE.match(ln))))


_fast_top_symbols = fast_top_symbols


def _format_tree_entry(rel: str, line_cnt: int, raw_bytes: int, syms: list[str], char_cap: int) -> str:
    prefix = f"{rel} ({line_cnt}L, {_fmt_compact_bytes(raw_bytes)})"
    if not syms:
        return sanitize_dir_text(prefix)
    avail = char_cap - len(prefix) - 2
    if avail < 16:
        return sanitize_dir_text(f"{prefix} ({len(syms)} syms)")
    chosen, used = [], 0
    for idx, sym in enumerate(syms):
        tail_res = len(f" (+{len(syms) - idx - 1})") if (len(syms) - idx - 1) > 0 else 0
        sep = 2 if chosen else 0
        if chosen and (used + sep + len(sym) + tail_res) > avail:
            break
        if not chosen and (len(sym) + tail_res) > avail:
            chosen.append(sym[:max(8, avail - tail_res - 1)] + "…")
            break
        chosen.append(sym)
        used += sep + len(sym)
    omitted = len(syms) - len(chosen)
    return sanitize_dir_text(f"{prefix}: {', '.join(chosen)}{f' (+{omitted})' if omitted > 0 else ''}")


def build_directory_outline(
    context_items: list[tuple[Path, tuple[int, int] | None]],
    repo_root: Path | None = None,
    *,
    task: str = "",
    roots: list[str] | None = None,
    truncated_file_count: int = 0,
    walk_capped: bool = False,
    max_wire_bytes: int = MAX_DIR_OUTLINE_WIRE_BYTES,
) -> dict[str, Any]:
    """Fast (<30 ms, 0 GPU) compact tree + top-level symbols bounded strictly under `max_wire_bytes`."""
    raw_entries: list[tuple[str, int, int, list[str]]] = []
    total_raw = 0
    for p, _ in context_items:
        rel = _rel_label(p, repo_root)
        try:
            raw, lines, raw_bytes = read_bounded_text(p, rel)
        except (ValueError, OSError):
            continue
        total_raw += raw_bytes
        raw_syms = fast_top_symbols(raw, lines, p.suffix.lower())
        syms = [c.strip() for c in sanitize_dir_text("\n".join(s.replace("\r", " ").replace("\n", " ") for s in raw_syms), keep_newlines=True).splitlines() if c.strip()] if raw_syms else []
        raw_entries.append((sanitize_dir_text(rel), len(lines), raw_bytes, syms))

    if (q_terms := [t.lower() for t in extract_query_terms(task) if len(t) >= 3 and t.lower() not in DIR_STRUCTURAL_STOP]) and raw_entries:
        filtered = []
        for rel, lcnt, rb, syms in raw_entries:
            if any(t in rel.lower() for t in q_terms):
                filtered.append((rel, lcnt, rb, syms))
            elif (m_syms := [s for s in syms if any(t in s.lower() for t in q_terms)]):
                filtered.append((rel, lcnt, rb, m_syms))
        if filtered:
            raw_entries = filtered

    items_byte_budget = max(1200, int(max_wire_bytes) - 1100)
    full_lines = [_format_tree_entry(rel, lcnt, rb, syms, 640) for rel, lcnt, rb, syms in raw_entries]
    full_lens = [json_str_bytes(s) + 1 for s in full_lines]
    caps = _water_fill_caps(full_lens, max(200, items_byte_budget - 2)) if full_lines else []
    formatted_lines = [
        full_lines[i] if full_lens[i] <= caps[i] else _format_tree_entry(*raw_entries[i], max(56, caps[i] - 4))
        for i in range(len(raw_entries))
    ]

    items_out, used_bytes, more_items = [], 2, 0
    for (rel, lcnt, rb, _), line_str in zip(raw_entries, formatted_lines):
        enc_len = json_str_bytes(line_str) + 1
        if items_out and (used_bytes + enc_len) > items_byte_budget:
            short_str = sanitize_dir_text(f"{rel} ({lcnt}L, {_fmt_compact_bytes(rb)})")
            if (used_bytes + (short_len := json_str_bytes(short_str) + 1)) <= items_byte_budget:
                items_out.append(short_str); used_bytes += short_len
            else:
                more_items += 1
            continue
        items_out.append(line_str); used_bytes += enc_len

    root_lbl, total_matched = ", ".join((roots or [])[:3]) or "expanded files", len(raw_entries) + truncated_file_count
    if truncated_file_count > 0 or walk_capped:
        summary = f"CPU directory outline of {root_lbl} ({len(items_out)}/{f'{total_matched}+' if walk_capped else total_matched} files shown, {truncated_file_count} truncated{', walk cap reached' if walk_capped else ''} — narrow dir/glob for rest, {total_raw:,}B)."
    else:
        summary = f"CPU directory outline of {root_lbl} ({len(raw_entries)} files, {total_raw:,}B): {len(items_out)} shown."
    return {
        "items": items_out, "blocks": [], "raw_bytes": total_raw, "more": more_items,
        "coverage": "partial" if (truncated_file_count > 0 or more_items > 0 or walk_capped) else "complete",
        "summary": sanitize_dir_text(summary),
    }


def extract_from_expanded_files(
    context_items: list[tuple[Path, tuple[int, int] | None]],
    repo_root: Path | None = None,
    *,
    task: str = "",
    roots: list[str] | None = None,
    truncated_file_count: int = 0,
    walk_capped: bool = False,
    max_wire_bytes: int = MAX_DIR_EXTRACT_WIRE_BYTES,
) -> dict[str, Any]:
    """Fast 0-GPU multi-file glob/dir exact extractor: definitions first + exact line hits, strictly <= `max_wire_bytes`."""
    terms = extract_query_terms(task)
    if not terms and (tok := (task or "").strip().strip("`'\"()")) and " " not in tok:
        terms = [tok]
    want_markers = bool(MARKER_QUERY_RE.search(task or ""))
    if not terms and not want_markers:
        return build_directory_outline(
            context_items, repo_root=repo_root, task=task, roots=roots,
            truncated_file_count=truncated_file_count, walk_capped=walk_capped, max_wire_bytes=max_wire_bytes,
        )

    term_lows = [t.lower() for t in terms if len(t) >= 2]
    total_raw = files_scanned = 0
    matched_files: list[dict[str, Any]] = []
    for p, _ in context_items:
        rel = _rel_label(p, repo_root)
        try:
            raw, lines, raw_bytes = read_bounded_text(p, rel)
        except (ValueError, OSError):
            continue
        total_raw += raw_bytes; files_scanned += 1
        if term_lows and not any(tl in raw.lower() for tl in term_lows):
            continue
        pem_lines = _pem_secret_line_numbers(lines) if "PRIVATE KEY-----" in raw else set()
        def_lines, hit_lines = [], []
        for idx, ln in enumerate(lines, start=1):
            if (matched_t := [t for t, tl in zip(terms, term_lows) if tl in ln.lower()]):
                hit_lines.append((idx, "[REDACTED:SECRET]" if idx in pem_lines else ln))
                if any(_is_definition_line(ln, t) for t in matched_t):
                    def_lines.append(idx)
        if hit_lines:
            matched_files.append({"rel": sanitize_dir_text(rel), "raw_rel": rel, "raw": raw, "lines": lines, "raw_bytes": raw_bytes, "suf": p.suffix.lower(), "pem_lines": pem_lines, "def_lines": def_lines, "hit_lines": hit_lines})

    body_budget = max(1400, int(max_wire_bytes) - 1350)
    blocks_out, items_out, used_bytes, any_partial, more_hits = [], [], 0, truncated_file_count > 0, 0
    def_covered_lines: dict[str, set[int]] = {}
    def_files = [mf for mf in matched_files if mf["def_lines"]]
    def_budget = int(body_budget * (0.75 if len(matched_files) == 1 else 0.45))
    per_def_cap = max(360, min(1400, def_budget // max(1, len(def_files)))) if def_files else 0

    for mf in def_files:
        if used_bytes >= def_budget:
            break
        rel, pem_lines = mf["rel"], mf["pem_lines"]
        ex = extract_from_text(mf["raw"], mf["lines"], mf["raw_bytes"], mf["raw_rel"], mf["suf"], task=task, max_chars=per_def_cap)
        for blk in (ex.get("blocks") or []):
            clean_lines = [
                f"{m_ln.group(1)}: [REDACTED:SECRET]" if ((m_ln := _LINE_NO_PFX_RE.match(bln)) and int(m_ln.group(1)) in pem_lines) else sanitize_dir_text(bln)
                for bln in str(blk.get("text") or "").splitlines()
            ]
            txt = "\n".join(clean_lines)
            if len(txt) > per_def_cap:
                cut, acc = [], 0
                for ln in clean_lines:
                    if cut and acc + len(ln) + 1 > per_def_cap - 48:
                        break
                    cut.append(ln); acc += len(ln) + 1
                txt, any_partial = "\n".join(cut) + "\n... [truncated for wire cap]", True
            cand_blk = {**blk, "file": rel, "name": sanitize_dir_text(str(blk.get("name") or "")), "text": txt}
            b_sz = serialized_utf8_bytes(cand_blk) + 2
            if blocks_out and (used_bytes + b_sz) > def_budget:
                any_partial = True; break
            blocks_out.append(cand_blk); used_bytes += b_sz
            cov = def_covered_lines.setdefault(rel, set())
            for ln in txt.splitlines():
                if (m_ln := _LINE_NO_PFX_RE.match(ln)):
                    cov.add(int(m_ln.group(1)))

    n_mf = len(matched_files)
    per_file_hit_budget = max(180, max(0, body_budget - used_bytes) // max(1, n_mf)) if n_mf else 0
    tag_name = sanitize_dir_text(",".join(terms[:3])[:48] or "matches")

    for mf in matched_files:
        rel = mf["rel"]
        remaining = [(ln_no, ln) for ln_no, ln in mf["hit_lines"] if ln_no not in def_covered_lines.get(rel, set())]
        if not remaining:
            ln0, txt0 = mf["hit_lines"][0]
            anc = sanitize_dir_text(f"{rel}#L{ln0}: {sanitize_dir_text(txt0.strip())[:100]}")
            if (used_bytes + (a_sz := json_str_bytes(anc) + 2)) <= body_budget:
                items_out.append(anc); used_bytes += a_sz
            continue
        chosen, blk_chars = [], 0
        max_hits, file_cap = (8 if n_mf > 4 else 16), min(per_file_hit_budget, max(160, body_budget - used_bytes - 96))
        for ln_no, ln in remaining:
            ft = f"{ln_no}: {sanitize_dir_text(ln.rstrip())[:160]}"
            if chosen and (len(chosen) >= max_hits or (blk_chars + len(ft) + 1) > file_cap):
                break
            chosen.append((ln_no, ft)); blk_chars += len(ft) + 1
        omitted = len(remaining) - len(chosen)
        if omitted > 0:
            any_partial = True; more_hits += omitted
        blk_txt = "\n".join(ft for _, ft in chosen) + (f"\n... (+{omitted} more hit(s) in {rel})" if omitted > 0 else "")
        cand_blk = {"file": rel, "kind": "matched_lines", "name": tag_name, "lines": f"L{chosen[0][0]}-L{chosen[-1][0]}", "text": blk_txt}
        b_sz = serialized_utf8_bytes(cand_blk) + 2
        if blocks_out and (used_bytes + b_sz) > body_budget:
            first_rem = sanitize_dir_text(remaining[0][1].strip())
            anc = sanitize_dir_text(f"{rel}#L{remaining[0][0]} (+{len(remaining) - 1} hits): {first_rem[:90]}" if len(remaining) > 1 else f"{rel}#L{remaining[0][0]}: {first_rem[:100]}")
            if (used_bytes + (a_sz := json_str_bytes(anc) + 2)) <= body_budget:
                items_out.append(anc); used_bytes += a_sz
            any_partial = True; more_hits += len(remaining)
            continue
        blocks_out.append(cand_blk); used_bytes += b_sz
        anc = sanitize_dir_text(f"{rel}#L{chosen[0][0]} ({len(mf['hit_lines'])} hit(s))")
        if (used_bytes + (a_sz := json_str_bytes(anc) + 2)) <= body_budget:
            items_out.append(anc); used_bytes += a_sz

    markers = [sanitize_dir_text(m) for m in (scan_markers(context_items, repo_root=repo_root, task=task, max_chars=max(0, min(1400, body_budget - used_bytes))) if want_markers and (body_budget - used_bytes) >= 160 else [])]
    root_lbl, total_matched = ", ".join((roots or [])[:3]) or "expanded files", files_scanned + truncated_file_count
    trunc_clause = f"/{f'{total_matched}+' if walk_capped else total_matched} files scanned, {truncated_file_count} truncated — narrow dir/glob for rest" if (truncated_file_count > 0 or walk_capped) else " files scanned"
    return {
        "items": items_out, "blocks": blocks_out, "markers": markers, "raw_bytes": total_raw, "more": more_hits,
        "coverage": "partial" if (any_partial or walk_capped) else "complete",
        "summary": sanitize_dir_text(f"CPU glob extract of {root_lbl} ({files_scanned}{trunc_clause}, {total_raw:,}B): {len(matched_files)} file(s) matched, {len(blocks_out)} verbatim block(s)."),
    }
