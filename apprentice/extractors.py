"""0-GPU deterministic extraction engines for Apprentice (pure Python 3.10+ stdlib)."""
from __future__ import annotations

import ast, json, re
from collections import Counter, deque
from pathlib import Path
from typing import Any

from ._text_safety import (
    PEM_BODY_LINE_RE,
    PEM_FINAL_B64_RE,
    PRIVKEY_BEGIN_RE,
    PRIVKEY_END_RE,
    redact_extended_secrets,
    strip_ansi_and_ctrl,
    strip_bidi_and_invisible,
)
from .grounding import _INI_SEC_RE, _MD_TABLE_SEP_RE, _is_definition_line, _parent_header_line, redact_secrets
from .safety import BINARY_EXTENSIONS, detect_text_encoding, env_int, is_binary_file, is_path_within

MAX_FILE_READ_BYTES = env_int("APPRENTICE_MAX_FILE_BYTES", 4 * 1024 * 1024, minimum=65536)
SMALL_PASSTHROUGH_BYTES = 4096
MAX_DIR_OUTLINE_WIRE_BYTES = 7_500
MAX_DIR_EXTRACT_WIRE_BYTES = 7_500

LOG_EXTENSIONS = frozenset({".log", ".jsonl", ".out", ".trace", ".err"})
AST_OUTLINE_SUFFIXES = frozenset({".py", ".js", ".ts", ".tsx", ".jsx", ".rs", ".go", ".json", ".toml", ".ini", ".cfg"})

_PY_TOP_SYM_RE = re.compile(r"^(?:async\s+def|def|(class))\s+([A-Za-z_][A-Za-z0-9_]*)", re.M)
_JSON_TOP_KEY_RE = re.compile(r'^\s{1,4}"([^"]+)"\s*:')
_DIR_STRUCTURAL_STOP = frozenset({
    "modules", "directory", "directories", "dir", "dirs", "folder", "folders",
    "tree", "layout", "repo", "repository", "package", "packages", "exports",
    "map", "inventory", "summary", "contents", "top-level", "toplevel", "top",
    "level", "in", "of", "is", "by", "on", "to", "a", "an", "under", "inside",
    "within", "hierarchy", "structure", "files", "entrypoint", "entrypoints",
})

_GENERIC_SYM_RE = re.compile(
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
_SHELL_FN_RE = re.compile(r"^\s*(?:function\s+)?([A-Za-z_][A-Za-z0-9_-]*)\s*\(\)\s*\{")
_SHELL_KW_FN_RE = re.compile(r"^\s*function\s+([A-Za-z_][A-Za-z0-9_-]*)\s*(?:\(\)\s*)?\{")
_MD_HDR_RE = re.compile(r"^(#{1,4})\s+(.+?)\s*$")
_MD_ALERT_RE = re.compile(r"^\s*>\s*\[!(NOTE|TIP|IMPORTANT|WARNING|CAUTION)\]\s*$", re.I)
_KV_LINE_RE = re.compile(r"^\s*([A-Za-z0-9_.\"-]+)\s*([=:])\s*(.+?)\s*$")
_LOG_FLAG_RE = re.compile(
    r'(?i)(?:"(?:error|partial|timeout|needs_review|fail(?:ed)?)"'
    r"|(?:Error|Exception)s?\b"
    r"|\b(?:fail(?:ed|ure)?|traceback|fatal|critical|panic(?:ked)?|warn(?:ing)?|violation(?:s)?)\b"
    r"|undefined reference\b|ld returned \d+ exit status|cannot find -l|^\s*E\s{2,})"
)
_LOG_HARD_RE = re.compile(
    r'(?i)(?:"(?:error|partial|timeout|needs_review|fail(?:ed)?)"'
    r"|(?:Error|Exception)s?\b"
    r"|\b(?:error|fail(?:ed|ure)?|traceback|fatal|critical|panic(?:ked)?|timeout|violation(?:s)?)\b"
    r"|undefined reference\b|ld returned \d+ exit status|cannot find -l|^\s*E\s{2,})"
)
_LOG_CTX_TRIG_RE = re.compile(
    r"(?i)(?:traceback\b|\bFAIL\b|\b(?:fatal|panic(?:ked)?)\b|(?:Error|Exception)(?:\s*\[[A-Za-z0-9_]+\])?:)"
)
_LOG_STEP_RE = re.compile(
    r"^\s*(?:\[STEP\b|CI FINAL STATUS|SUMMARY:|Ran\s+\d+\s+tests?\b|FAILED\s*\(|Found\s+\d+\s+errors?\b|={3,}\s+\d+\s+failed\b|={6,}\s*$)"
)
_LOG_TS_RE = re.compile(r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}[^\s\"']*")
_LOG_HEX_RE = re.compile(r"[0-9a-f]{8,}", re.IGNORECASE)
_LOG_NUM_RE = re.compile(r"\b\d+(?:\.\d+)?(?=\b|[a-zA-Z%])")
_INDEXED_OUTLINE_RE = re.compile(r"^L(\d+)(?:-(\d+))?:\s*((?:(?:def|class|function|fn|func|struct|impl|interface|type)\s+)|\[|)([A-Za-z_][A-Za-z0-9_]{2,}[A-Za-z_])(\d+)(?:\(|:(?:\s|$)|\]$|\s*—|\s*$)")
_MARKER_QUERY_RE = re.compile(r"\b(TBD|TODO|FIXME|CONFLICT|XXX)\b", re.I)
_CALLSITE_HINT_RE = re.compile(r"\b(?:callers?|call[- ]?sites?|references?|where\b.*\bcalled|invocations?)\b", re.I)
_OUTLINE_PUBLIC_OVERVIEW_RE = re.compile(r"\b(?:public|all|structural|overview|module|entrypoints?|including|especially|notably)\b", re.I)
_OUTLINE_PRIVATE_HINT_RE = re.compile(r"\b(?:private|internal|helpers?)\b", re.I)
_COMPACT_RE = re.compile(r"[\s_-]+")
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


def _rel_label(path: Path, repo_root: Path | None) -> str:
    if repo_root is not None and is_path_within(path, repo_root):
        return path.resolve(strict=False).relative_to(repo_root.resolve(strict=False)).as_posix()
    return path.name


def _read_bounded_text(path: Path, rel: str, *, max_file_bytes: int | None = None) -> tuple[str, list[str], int]:
    cap = max_file_bytes if max_file_bytes is not None else MAX_FILE_READ_BYTES
    st_size = path.stat().st_size
    if st_size > cap:
        raise ValueError(f"[FILE_TOO_LARGE] {rel} ({st_size:,} bytes > {cap:,} limit).")
    enc = detect_text_encoding(path)
    if enc is None:
        raise ValueError(f"[BINARY_FILE] {rel} is binary and cannot be extracted as text.")
    raw = path.read_text(encoding=enc, errors="replace")
    return raw, raw.splitlines(), len(raw.encode("utf-8", errors="ignore"))


def _compact_alnum(text: str) -> str:
    return _COMPACT_RE.sub("", text.lower())


def _extract_query_terms(task: str, *, exclude_file: str = "") -> list[str]:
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


def _term_variant_groups(terms: list[str]) -> list[list[tuple[str, str]]]:
    """Group (lowercase, compact-alnum) variants per query term with light -s/-es/-ed/-ing folding."""
    groups: list[list[tuple[str, str]]] = []
    for t in terms:
        low, comp = t.lower(), _compact_alnum(t)
        grp: list[tuple[str, str]] = [(low, comp)]
        seen = {low}
        for sfx, min_len in (("ing", 6), ("ed", 6), ("es", 6), ("s", 5)):
            if len(low) >= min_len and low.endswith(sfx) and not (sfx == "s" and low.endswith("ss")):
                stem = low[: -len(sfx)]
                if len(stem) >= 3 and stem not in seen:
                    seen.add(stem)
                    grp.append((stem, _compact_alnum(stem)))
        groups.append(grp)
    return groups


def _group_matches(text_low: str, text_comp: str, grp: list[tuple[str, str]]) -> bool:
    return any((tl in text_low) or (len(tc) >= 3 and tc in text_comp) for tl, tc in grp)


def _text_matches_groups(text_low: str, text_comp: str, groups: list[list[tuple[str, str]]]) -> bool:
    return any(_group_matches(text_low, text_comp, grp) for grp in groups)


def _collapse_indexed_runs(items: list[str], min_run: int = 4) -> list[str]:
    """Collapse >=min_run consecutive indexed symbol families into one exact line-range anchor."""
    out: list[str] = []
    run: list[tuple[str, int, int, str, str, str]] = []

    def _flush() -> None:
        if len(run) >= min_run:
            first, last = run[0], run[-1]
            rng = f"L{first[1]}-{last[2]}" if last[2] > first[1] else f"L{first[1]}"
            sfx = "]" if first[3] == "[" else ""
            out.append(f"{rng}: {first[3]}{first[4]}{first[5]}..{last[5]}{sfx} ({len(run)} similar)")
        else:
            out.extend(r[0] for r in run)
        run.clear()

    for ln in items:
        m = _INDEXED_OUTLINE_RE.match(ln)
        if m and ((m.group(3) == "[") == ln.endswith("]")):
            entry = (ln, int(m.group(1)), int(m.group(2) or m.group(1)), m.group(3), m.group(4), m.group(5))
            if run and (run[0][3], run[0][4]) == (entry[3], entry[4]):
                run.append(entry)
                continue
            _flush()
            run.append(entry)
            continue
        _flush()
        out.append(ln)
    _flush()
    return out


def _py_const_preview(node: ast.AST, lines: list[str]) -> str:
    try:
        ln = lines[node.lineno - 1].strip()  # type: ignore[attr-defined]
        if "=" in ln:
            rhs = ln.split("=", 1)[1].strip()
            if rhs and len(rhs) <= 44 and not rhs.endswith(("(", "[", "{", "\\")):
                return f" = {rhs}"
    except (IndexError, AttributeError):
        pass
    return ""


def _parse_outline_entries(
    raw: str, lines: list[str], rel: str, suf: str, *, include_doc: bool = True,
) -> list[tuple[int, int, int, str, str]]:
    """Return full-file structural entries as (start_line, end_line, priority, name, text)."""
    entries: list[tuple[int, int, int, str, str]] = []
    if suf == ".py":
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
        return [(ln_no, max(ln_no, end_ln), 0, title, f"L{ln_no}-{max(ln_no, end_ln)}: {hashes} {title[:72]}") for i, (ln_no, lvl, hashes, title) in enumerate(hdrs) for end_ln in [next((hdrs[j][0] - 1 for j in range(i + 1, len(hdrs)) if hdrs[j][1] <= lvl), len(lines))]]

    if suf in {".cfg", ".ini", ".toml"}:
        secs = [(idx, m_i.group(1).strip()) for idx, ln in enumerate(lines, start=1) if not ln.strip().startswith(("#", ";")) and (m_i := _INI_SEC_RE.match(ln.strip()))]
        if secs:
            return [(ln_no, max(ln_no, (secs[i + 1][0] - 1) if (i + 1) < len(secs) else len(lines)), 0, sn, f"L{ln_no}-{max(ln_no, (secs[i + 1][0] - 1) if (i + 1) < len(secs) else len(lines))}: [{sn}]") for i, (ln_no, sn) in enumerate(secs)]
        return [(idx, idx, 0, m_kv.group(1), f"L{idx}: {m_kv.group(1)} {m_kv.group(2)} {m_kv.group(3)[:50]}") for idx, ln in enumerate(lines, start=1) if (s := ln.strip()) and not s.startswith(("#", ";")) and (m_kv := _KV_LINE_RE.match(s))]

    for idx, ln in enumerate(lines, start=1):
        if (m_g := _GENERIC_SYM_RE.match(ln)):
            entries.append((idx, idx, 0, m_g.group(1), f"L{idx}: {ln.strip()[:80]}"))
        elif suf in {".sh", ".bash", ".zsh"} and (m_sh := _SHELL_FN_RE.match(ln)):
            entries.append((idx, idx, 0, m_sh.group(1), f"L{idx}: function {m_sh.group(1)}()"))
    return entries


def build_code_outline(
    path: Path, repo_root: Path | None = None, *, include_doc: bool = True,
    line_slice: tuple[int, int] | None = None, query: str = "", max_items: int = 80, max_file_bytes: int | None = None,
    public_only: bool = False,
) -> dict[str, Any]:
    """Pure-Python (<5 ms, 0 GPU) full-file outline: pre-cap #L slicing, query filtering, and public-symbol priority."""
    rel = _rel_label(path, repo_root)
    raw, lines, raw_bytes = _read_bounded_text(path, rel, max_file_bytes=max_file_bytes)
    entries = _parse_outline_entries(raw, lines, rel, path.suffix.lower(), include_doc=include_doc)
    if line_slice is not None:
        sl, el = line_slice
        entries = [e for e in entries if e[1] >= sl and e[0] <= el]
    if public_only:
        entries = [e for e in entries if e[2] == 0]
    raw_cnt = len(entries)
    pub_tot = sum(1 for e in entries if e[2] == 0)
    priv_tot = sum(1 for e in entries if e[2] == 1)
    const_tot = sum(1 for e in entries if e[2] == 2)

    q_lows = [t.lower() for t in _extract_query_terms(query, exclude_file=rel) if len(t) >= 3]
    filtered_by_query = False
    if q_lows and entries:
        matched = [e for e in entries if any(t in e[3].lower() or t in e[4].lower() for t in q_lows)]
        if matched and len(matched) < len(entries):
            if _OUTLINE_PUBLIC_OVERVIEW_RE.search(query or "") and not _OUTLINE_PRIVATE_HINT_RE.search(query or ""):
                exact_q = set(q_lows)
                keep_ids = {id(e) for e in entries if e[2] == 0} | {
                    id(e) for e in matched if (e[2] == 0 or e[3].lower() in exact_q)
                }
                kept_ov = [e for e in entries if id(e) in keep_ids]
                if kept_ov and len(kept_ov) < len(entries):
                    entries, filtered_by_query = kept_ov, True
            else:
                entries, filtered_by_query = matched, True

    if not filtered_by_query and entries:
        prio_by_line = {e[0]: e[2] for e in entries}
        collapsed: list[tuple[int, int, str]] = []
        for txt in _collapse_indexed_runs([e[4] for e in entries]):
            ln0 = int(m_l.group(1)) if (m_l := re.match(r"^L(\d+)", txt)) else 0
            collapsed.append((ln0, prio_by_line.get(ln0, 1), txt))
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
        pub_shown = sum(1 for r in selected if r[1] == 0)
        if filtered_by_query:
            head = f"{pub_shown}/{pub_tot} public symbols matched" if pub_shown > 0 else f"{len(out_items)}/{raw_cnt} symbols matched"
            cnt_lbl = f"{head} ({raw_cnt} total: {pub_tot} public, {priv_tot} private, {const_tot} consts)"
        else:
            cnt_lbl = f"{raw_cnt} symbols ({pub_tot} public, {priv_tot} private, {const_tot} consts; showing {pub_shown}/{pub_tot} public)"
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
    wanted = {m.upper() for m in _MARKER_QUERY_RE.findall(task or "")} or {"TBD", "CONFLICT", "TODO", "FIXME", "XXX"}
    pat = re.compile(rf"(?:\[(?:{'|'.join(sorted(wanted))})|\b(?:{'|'.join(sorted(wanted))})\b)", re.I)
    out, used = [], 0
    for p, lslice in context_items:
        lbl = _rel_label(p, repo_root)
        enc = detect_text_encoding(p)
        if enc is None:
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
                out.append(entry); used += len(entry)
    return out


def _extract_python(
    raw: str, lines: list[str], rel: str, *, task: str, line_slice: tuple[int, int] | None, max_chars: int = 6500,
) -> dict[str, Any]:
    """Exact Python AST symbol, signature, class-method, constant, and call-site extractor."""
    try:
        tree = ast.parse(raw, filename=rel)
    except SyntaxError as exc:
        return {"items": [f"L{exc.lineno or 1}: [SyntaxError] {exc.msg}"], "blocks": [], "coverage": "partial"}

    sl, el = line_slice if line_slice is not None else (1, len(lines))
    terms = _extract_query_terms(task, exclude_file=rel)
    term_lows = [t.lower() for t in terms]
    want_calls = bool(_CALLSITE_HINT_RE.search(task or ""))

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
                if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    ms, me = sub.lineno, sub.end_lineno or sub.lineno
                    if me >= sl and ms <= el:
                        nodes.append(("method", f"{node.name}.{sub.name}", ms, me))
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            for t in (node.targets if isinstance(node, ast.Assign) else [node.target]):
                if isinstance(t, ast.Name):
                    nodes.append(("const", t.id, n_s, n_e))

    blocks: list[dict[str, Any]] = []
    items: list[str] = []
    used_chars, truncated = 0, False

    def _add_block(kind: str, name: str, s_ln: int, e_ln: int, *, body_cap: int = 40, char_cap: int | None = None) -> None:
        nonlocal used_chars, truncated
        eff_e = min(e_ln, s_ln + body_cap - 1) if (e_ln - s_ln + 1) > body_cap else e_ln
        if char_cap is not None:
            kept: list[str] = []
            acc = 0
            for i in range(max(1, s_ln), min(len(lines), eff_e) + 1):
                ln_s = f"{i}: {redact_secrets(lines[i - 1])}"
                if kept and acc + len(ln_s) + 1 > char_cap:
                    break
                kept.append(ln_s)
                acc += len(ln_s) + 1
            eff_e = s_ln + len(kept) - 1 if kept else s_ln
            txt = "\n".join(kept)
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
        targets = {t.split(".")[-1] for t in term_lows if len(t) >= 3}
        call_hits: list[str] = []

        def _walk(cur: ast.AST, encl: str) -> None:
            for ch in ast.iter_child_nodes(cur):
                nxt = (f"{encl}.{ch.name}" if encl != "<module>" else ch.name) if isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) else encl
                if isinstance(ch, ast.Call):
                    fn = ch.func
                    cn = fn.id if isinstance(fn, ast.Name) else (fn.attr if isinstance(fn, ast.Attribute) else "")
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
            # Water-fill max_chars fairly (shortest first) up to 95L for functions so 50-95L bodies complete without starving siblings.
            raw_lens = [
                sum(len(lines[i - 1]) + 7 for i in range(max(1, e[2]), min(len(lines), min(e[3], e[2] + (95 if e[0] != "class" else 30) - 1)) + 1))
                for e in ordered
            ]
            rem_c, rem_n = max_chars, len(ordered)
            floor_share = min(400, max(160, max_chars // max(1, rem_n)))
            fair_caps: dict[int, int] = {}
            for idx, rl in sorted(enumerate(raw_lens), key=lambda p: p[1]):
                share = max(floor_share, rem_c // max(1, rem_n))
                alloc = min(rl, share)
                fair_caps[idx] = max(120, share - 110) if rl > share else rl + 64
                rem_c = max(0, rem_c - alloc)
                rem_n -= 1
            for idx, (kind, name, n_s, n_e) in enumerate(ordered):
                _add_block(kind, name, n_s, n_e, body_cap=95 if kind != "class" else 30, char_cap=fair_caps[idx])

    ident_unmatched = [t.lower() for t in terms if ("_" in t or bool(re.search(r"[a-z][A-Z]", t))) and t.lower() not in {b["name"].split(".")[-1].lower() for b in blocks} and not any(t.lower() in b["name"].lower() for b in blocks)]
    body_q = term_lows if not blocks else (ident_unmatched if used_chars < max_chars - 900 else [])
    if body_q:
        scored = []
        for entry in nodes:
            if entry[0] == "method" or (entry[2], entry[3]) in seen_spans:
                continue
            body_l = "\n".join(lines[entry[2] - 1 : entry[3]]).lower()
            uniq = sum(1 for t in body_q if len(t) >= 3 and t in body_l)
            if uniq > 0:
                scored.append((uniq, sum(body_l.count(t) for t in body_q if len(t) >= 3), entry))
        b_lim, b_cap = (6, 30) if not blocks else (3, 90)
        for _u, _h, (kind, name, n_s, n_e) in sorted(scored, key=lambda r: (r[0], r[1]), reverse=True)[:b_lim]:
            seen_spans.add((n_s, n_e))
            _add_block(kind, name, n_s, n_e, body_cap=b_cap)

    if term_lows:
        emitted_low = "\n".join(b["text"] for b in blocks).lower()
        missing = [t for t in term_lows if len(t) >= 4 and t not in emitted_low]
        if missing:
            lit_hits, covered_m = [], set()
            for idx in range(max(1, sl), min(len(lines), el) + 1):
                ln_l = lines[idx - 1].lower()
                matched_t = [t for t in missing if t in ln_l and t not in covered_m]
                if matched_t:
                    covered_m.update(matched_t)
                    lit_hits.append((idx, lines[idx - 1].strip()))
                    if len(lit_hits) >= 12 or len(covered_m) == len(missing):
                        break
            if lit_hits:
                lit_txt = "\n".join(f"{n}: {redact_secrets(t[:180])}" for n, t in lit_hits)
                blocks.append({"file": rel, "kind": "literal_hits", "name": ",".join(sorted(covered_m))[:60], "lines": f"L{lit_hits[0][0]}-L{lit_hits[-1][0]}", "text": lit_txt})
                items.extend(redact_secrets(f"L{n}: [literal_hit] {t[:140]}") for n, t in lit_hits)

    if not blocks and not items:
        items = [f"L{n_s}-{n_e}: [{k}] {nm}" for k, nm, n_s, n_e in nodes if k != "method" and not nm.startswith("_")]
    return {"items": items, "blocks": blocks, "coverage": "partial" if truncated else "complete"}


def _extract_markdown(
    lines: list[str], rel: str, *, task: str, line_slice: tuple[int, int] | None, max_chars: int = 7500,
) -> dict[str, Any]:
    """Deterministic Markdown heading, GFM table/BOM/spec-row, and alert-callout extractor."""
    sl, el = line_slice if line_slice is not None else (1, len(lines))
    groups = _term_variant_groups(_extract_query_terms(task, exclude_file=rel))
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
    ubiq_cap = max(6, int(len(line_data) * 0.22))
    has_rare = any(0 < d <= 3 for d in df)
    sig_idx = [gi for gi, g in enumerate(groups) if len(groups) < 4 or (df[gi] <= ubiq_cap and not (len(g[0][0]) <= 2 and g[0][0].isalpha() and df[gi] >= 5 and has_rare))] or list(range(len(groups)))
    sig_groups = [groups[gi] for gi in sig_idx]
    rare_groups = [groups[gi] for gi in sig_idx if 0 < df[gi] <= 4]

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
        warn_match = want_warn and al["kind"] in {"CAUTION", "WARNING"}
        al_hits = sum(1 for g in sig_groups if _group_matches(al_l, al_c, g))
        al_rare = bool(rare_groups) and _text_matches_groups(al_l, al_c, rare_groups)
        if want_all or not sig_groups or warn_match or al_rare or al_hits >= (2 if len(sig_groups) >= 4 else 1):
            _emit(f"alert:{al['kind']}", al["section"], al["start_line"], al["end_line"], "\n".join(f"{rn}: {rt}" for rn, rt in al["lines"]))

    if sig_idx:
        covered = {int(m_r.group(1)) for blk in blocks for m_r in re.finditer(r"^(\d+):", blk["text"], re.M)}
        em_all = "\n".join(b["text"] for b in blocks)
        em_l, em_c = em_all.lower(), _compact_alnum(em_all)
        uncov_g = {gi for gi in sig_idx if df[gi] > 0 and not _group_matches(em_l, em_c, groups[gi])}
        scored_p: list[tuple[float, int, int, str, set[int]]] = []
        for idx, s, low, comp in line_data:
            if idx in covered or "|" in s:
                continue
            m_g = {gi for gi in sig_idx if _group_matches(low, comp, groups[gi])}
            if not m_g:
                continue
            if any(df[gi] <= 3 for gi in m_g) or len(m_g) >= (2 if len(sig_idx) >= 4 else 1) or (m_g & uncov_g):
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
    """Flatten JSON object into (dot_path, leaf_key, value) tuples (bounded depth)."""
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
                    ep = f"{path}[{i}]"; out.append((ep, str(k), el)); out.extend(_walk_json_paths(el, ep, depth + 1))
    return out


def _extract_json(
    raw: str, lines: list[str], rel: str, *, task: str, line_slice: tuple[int, int] | None, max_chars: int = 6500,
) -> dict[str, Any]:
    """Deterministic scoped JSON key-path & value extractor with parent-anchored line numbers and deduped subtrees."""
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError as exc:
        return {"items": [f"L{exc.lineno or 1}: [JSONError] {exc.msg}"], "blocks": [], "coverage": "partial"}

    sl, el = line_slice if line_slice is not None else (1, len(lines))
    terms = _extract_query_terms(task, exclude_file=rel)
    key_lines: dict[str, list[int]] = {}
    for idx in range(sl, min(len(lines), el) + 1):
        if (m_k := re.match(r'^\s*"([^"]+)"\s*:', lines[idx - 1])):
            key_lines.setdefault(m_k.group(1).lower(), []).append(idx)

    def _anchored_line(path_lbl: str, leaf_k: str) -> int:
        parts = [p.lower() for p in re.split(r"\.|\[|\]", path_lbl) if p and not p.isdigit()]
        floor_ln = sl
        for seg in parts[:-1]:
            cands = key_lines.get(seg) or []
            nxt = next((ln for ln in cands if ln >= floor_ln), None)
            if nxt is not None:
                floor_ln = nxt
        leaf_cands = key_lines.get(leaf_k.lower()) or []
        return next((ln for ln in leaf_cands if ln >= floor_ln), leaf_cands[0] if leaf_cands else floor_ln)

    flat_paths = _walk_json_paths(obj)
    term_lows = [t.lower() for t in terms]
    term_set = set(term_lows)
    scope_prefixes = [
        fp.lower() for fp, lf, vl in flat_paths
        if isinstance(vl, dict) and (lf.lower() in term_set or fp.lower() in term_set)
        and any(cp.lower().startswith(fp.lower() + ".") and cl.lower() in term_set for cp, cl, _ in flat_paths)
    ]
    leaf_scopes = [s for s in scope_prefixes if not any(o != s and o.startswith(s + ".") for o in scope_prefixes)]
    raw_cands, seen_cands = [], set()

    def _queue(path_lbl: str, leaf_k: str, node: Any) -> None:
        if (pl := path_lbl.lower()) not in seen_cands:
            seen_cands.add(pl); raw_cands.append((path_lbl, leaf_k, node))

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
        hits_for_tok = [(fp, lf, vl) for fp, lf, vl in flat_paths if lf.lower() == t_low or fp.lower() == t_low]
        if not hits_for_tok:
            hits_for_tok = [(fp, lf, vl) for fp, lf, vl in flat_paths if isinstance(vl, dict) and any(isinstance(sv, str) and sv.lower() == t_low for sv in vl.values())]
        if leaf_scopes and len(hits_for_tok) > 1:
            scoped_hits = [h for h in hits_for_tok if any(h[0].lower() == sc or h[0].lower().startswith(sc + ".") for sc in leaf_scopes)]
            if scoped_hits:
                hits_for_tok = scoped_hits
        for fp, lf, vl in hits_for_tok:
            _queue(fp, lf, vl)

    cand_paths_low = [c[0].lower() for c in raw_cands]
    filtered_cands = [
        c for c in raw_cands
        if not (isinstance(c[2], dict) and any(op.startswith(c[0].lower() + ".") for op in cand_paths_low))
    ]

    items, blocks, used, truncated = [], [], 0, False
    for path_lbl, leaf_k, node in filtered_cands:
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
        hits = [(idx, lines[idx - 1].strip()) for idx in range(sl, min(len(lines), el) + 1) if any(t in lines[idx - 1].lower() for t in term_lows)]
        if hits:
            sel = hits[:30]
            truncated = len(hits) > 30
            blocks.append({"file": rel, "kind": "json_lines", "name": "matched", "lines": f"L{sel[0][0]}-L{sel[-1][0]}", "text": "\n".join(f"{n}: {redact_secrets(s)}" for n, s in sel)})
            items.extend(redact_secrets(f"L{n}: {s[:140]}") for n, s in sel[:20])

    if not items and not blocks:
        items = [redact_secrets(e[4]) for e in _parse_outline_entries(raw, lines, rel, ".json", include_doc=False)[:60]]
    return {"items": items, "blocks": blocks, "coverage": "partial" if truncated else "complete"}


def _extract_toml_ini_cfg(
    lines: list[str], rel: str, *, task: str, line_slice: tuple[int, int] | None, max_chars: int = 6500,
) -> dict[str, Any]:
    """Deterministic TOML / INI / `.cfg` section & key-path extractor with exact line anchors."""
    sl, el = line_slice if line_slice is not None else (1, len(lines))
    t_lows = [t.lower() for t in _extract_query_terms(task, exclude_file=rel)]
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
    scan_secs = matched_secs if matched_secs else sections
    blocks, items, used, truncated = [], [], 0, False
    for sec in scan_secs:
        sl_n = sec["name"].lower()
        sec_hit = (not t_lows) or any(t == sl_n or t in sl_n for t in t_lows)
        ents = [
            (n, k, fs) for n, k, fs in sec["entries"]
            if sec_hit or any(t in (f"{sl_n}.{k.lower()}" if sec["name"] != "(root)" else k.lower()) or t in fs.lower() for t in t_lows)
        ]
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


def extract_from_file(
    path: Path, repo_root: Path | None = None, *, task: str = "",
    line_slice: tuple[int, int] | None = None, max_file_bytes: int | None = None, max_chars: int | None = None,
) -> dict[str, Any]:
    """Dispatch deterministic 0-GPU extraction by file format and query intent."""
    rel = _rel_label(path, repo_root)
    raw, lines, raw_bytes = _read_bounded_text(path, rel, max_file_bytes=max_file_bytes)
    suf = path.suffix.lower()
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
        terms = [t.lower() for t in _extract_query_terms(task, exclude_file=rel) if len(t) >= 2]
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


_ANSI_ESCAPE_RE = re.compile(r"\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\))")


def _sieve_byte_lines(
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
) -> dict[str, Any]:
    """Core O(1)-RAM streaming log line sieve shared by file and inline-buffer entrypoints."""
    q_terms = [t.lower() for t in _extract_query_terms(query, exclude_file=rel) if len(t) >= 4]
    head_lim, tail_lim = max(12, max_lines // 3), max(16, max_lines - max(12, max_lines // 3) - 6)
    hard_head, hard_tail, warns, q_hits, steps = [], deque(maxlen=tail_lim), [], [], []
    shapes, samples = Counter(), {}
    hard_total = warn_total = line_cnt = ctx_left = 0

    def _push_hard(item: str) -> None:
        nonlocal hard_total
        hard_total += 1
        (hard_head if len(hard_head) < head_lim else hard_tail).append(item)

    in_pem = False
    pem_skipped = 0
    for raw_ln in line_iter:
        line_cnt += 1
        if isinstance(raw_ln, (bytes, bytearray)):
            s = raw_ln[:2048].decode("utf-8", errors="replace")
        else:
            s = str(raw_ln)[:2048]
        if strip_ansi and "\x1b" in s:
            s = _ANSI_ESCAPE_RE.sub("", s)
        s = s.replace("\x00", "").strip()
        if not s:
            ctx_left = 0
            continue
        if PRIVKEY_BEGIN_RE.search(s):
            in_pem = True
            pem_skipped = 0
            s = "[REDACTED:PRIVATE_KEY_BLOCK]"
        elif in_pem:
            pem_skipped += 1
            if PRIVKEY_END_RE.search(s):
                in_pem = False
                continue
            if pem_skipped <= 128:
                continue
            in_pem = False
        elif PRIVKEY_END_RE.search(s):
            s = "[REDACTED:PRIVATE_KEY_BLOCK]"
        lbl_l = f"{loc_pfx}{line_offset + line_cnt}"
        if _LOG_FLAG_RE.search(s):
            item = redact_extended_secrets(f"{lbl_l}: {s[:220]}")
            if _LOG_HARD_RE.search(s):
                _push_hard(item)
                if _LOG_CTX_TRIG_RE.search(s):
                    ctx_left = 6
            else:
                warn_total += 1
                if len(warns) < 12:
                    warns.append(item)
        elif ctx_left > 0:
            _push_hard(redact_extended_secrets(f"{lbl_l}: {s[:220]}"))
            ctx_left -= 1
        elif _LOG_STEP_RE.match(s) and not s.startswith("======") and len(steps) < 16:
            steps.append(redact_extended_secrets(f"{lbl_l}: {s[:160]}"))
        elif q_terms and len(q_hits) < 10 and any(t in s.lower() for t in q_terms):
            q_hits.append(redact_extended_secrets(f"{lbl_l}: {s[:220]}"))
        if line_cnt <= max_shape_lines and len(shapes) < 4096:
            sig = _LOG_NUM_RE.sub("<N>", _LOG_HEX_RE.sub("<HEX>", _LOG_TS_RE.sub("<TS>", s[:200])))
            shapes[sig] += 1
            if sig not in samples:
                samples[sig] = redact_extended_secrets(f"{lbl_l}: {s[:120]}")

    flagged = hard_head + list(hard_tail)
    if len(flagged) < max_lines:
        flagged = flagged + warns[: max_lines - len(flagged)]
    top_shapes = [f"[x{cnt}] {samples[sig]}" for sig, cnt in shapes.most_common(6)]
    step_room = max(0, max_lines - min(len(flagged), max(16, max_lines - 14)) - len(top_shapes))
    core_f = flagged[: max(16, max_lines - len(top_shapes) - min(len(steps), step_room))]
    q_room = max(0, max_lines - len(core_f) - min(len(steps), step_room) - len(top_shapes))
    items = core_f + steps[:step_room] + q_hits[:q_room] + top_shapes
    partial = truncated or (hard_total > len(hard_head) + len(hard_tail))
    tot_flag = hard_total + warn_total
    return {
        "file": rel, "lines": line_cnt, "raw_bytes": st_size, "tail_only": truncated,
        "coverage": "partial" if partial else "complete",
        "flagged_lines": tot_flag, "unique_shapes": len(shapes), "items": items[:max_lines],
        "hard_head": hard_head, "hard_tail": list(hard_tail), "steps": steps, "top_shapes": top_shapes,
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
    """Pure-Python (0 GPU) log sieve over an in-memory bytes buffer (for inline hook/tool outputs)."""
    st_size = total_bytes if total_bytes is not None else len(raw)
    tail_cap = 256 * 1024
    is_trunc = truncated or (len(raw) > stream_cap)
    line_offset = 0
    buf = raw
    if len(raw) > stream_cap:
        cut = max(0, len(raw) - tail_cap)
        nl = raw.find(b"\n", cut)
        tail_start = (nl + 1) if nl != -1 else cut
        line_offset = raw[:tail_start].count(b"\n")
        buf = raw[tail_start:]
    return _sieve_byte_lines(
        buf.splitlines(),
        rel=label,
        st_size=st_size,
        truncated=is_trunc,
        line_offset=line_offset,
        loc_pfx="tail+L" if truncated else "L",
        max_lines=max_lines,
        query=query,
        strip_ansi=strip_ansi,
        max_shape_lines=max_shape_lines,
    )


def sieve_log_text(
    path: Path, repo_root: Path | None = None, *, max_lines: int = 44, query: str = "", stream_cap: int = 16 * 1024 * 1024,
) -> dict[str, Any]:
    """Pure-Python (0 GPU) O(1)-RAM streaming log/JSONL deduplicator & head+tail error/traceback extractor."""
    rel, suf = _rel_label(path, repo_root), path.suffix.lower()
    if suf in BINARY_EXTENSIONS or (suf not in LOG_EXTENSIONS and is_binary_file(path)):
        raise ValueError(f"[BINARY_FILE] {rel} is binary and cannot be sieved as text.")
    st_size, tail_cap = path.stat().st_size, 256 * 1024
    truncated, line_offset, loc_pfx = st_size > stream_cap, 0, "L"

    with path.open("rb") as fh:
        if truncated:
            fh.seek(max(0, st_size - tail_cap)); fh.readline()
            tail_start = fh.tell()
            if st_size <= 32 * 1024 * 1024:
                fh.seek(0); rem = tail_start
                while rem > 0 and (chunk := fh.read(min(65536, rem))):
                    line_offset += chunk.count(b"\n"); rem -= len(chunk)
            else:
                loc_pfx = "tail+L"
            fh.seek(tail_start)
        res = _sieve_byte_lines(
            fh, rel=rel, st_size=st_size, truncated=truncated, line_offset=line_offset,
            loc_pfx=loc_pfx, max_lines=max_lines, query=query,
        )
    res.pop("hard_head", None)
    res.pop("hard_tail", None)
    res.pop("steps", None)
    res.pop("top_shapes", None)
    return res


def slice_files(
    context_items: list[tuple[Path, tuple[int, int] | None]], *, repo_root: Path | None = None,
    max_total_chars: int = 7400, unsliced_cap_lines: int = 120, max_file_bytes: int | None = None,
) -> dict[str, Any]:
    """Exact multi-range `#L` disk slicer & `< 4 KB` 0-GPU pass-through."""
    cap = max_file_bytes if max_file_bytes is not None else MAX_FILE_READ_BYTES
    slices_out, total_raw, used_chars, any_partial = [], 0, 0, False
    for p, lslice in context_items:
        rel, st_size = _rel_label(p, repo_root), p.stat().st_size
        enc = detect_text_encoding(p)
        if enc is None:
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
            e_eff, raw_b = el, st_size
        total_raw += raw_b
        txt = "\n".join(sel)
        if used_chars + len(txt) > max_total_chars:
            txt, partial = txt[: max(0, max_total_chars - used_chars)] + "\n... [wire cap reached; narrow #L range]", True
        used_chars += len(txt); any_partial = any_partial or partial
        slices_out.append({"file": rel, "start_line": sl, "end_line": e_eff, "total_lines": tot, "lines": f"L{sl}-L{e_eff}", "passthrough": lslice is None and st_size <= SMALL_PASSTHROUGH_BYTES, "truncated": partial, "text": txt})
    return {"slices": slices_out, "raw_bytes": total_raw, "coverage": "partial" if any_partial else "complete", "summary": f"CPU slice across {len(slices_out)} range(s) ({total_raw:,}B)."}


def _sanitize_dir_text(text: str, *, keep_newlines: bool = False) -> str:
    """Scrub extended secrets, ANSI escapes, BiDi overrides, control chars, and lone surrogates for dir/glob outputs."""
    if not text:
        return ""
    s = str(text)
    if not (not keep_newlines and s.isascii() and s.isprintable()):
        s = s.encode("utf-8", errors="replace").decode("utf-8")
        s = strip_bidi_and_invisible(strip_ansi_and_ctrl(s, keep_newlines=keep_newlines))
    return redact_extended_secrets(s)


def _sanitize_symbol_list(syms: list[str]) -> list[str]:
    if not syms:
        return []
    one_lines = [s.replace("\r", " ").replace("\n", " ") for s in syms]
    cleaned = _sanitize_dir_text("\n".join(one_lines), keep_newlines=True).splitlines()
    return [c.strip() for c in cleaned if c.strip()]


def _pem_secret_line_numbers(lines: list[str]) -> set[int]:
    """Return 1-based line numbers belonging to full, truncated, or orphan-END PEM private key blocks."""
    out: set[int] = set()
    in_key = False
    key_lines = 0
    for idx, ln in enumerate(lines, start=1):
        if PRIVKEY_BEGIN_RE.search(ln):
            in_key = True
            key_lines = 0
            out.add(idx)
            continue
        if in_key:
            key_lines += 1
            out.add(idx)
            if PRIVKEY_END_RE.search(ln) or key_lines >= 128:
                in_key = False
            continue
        if PRIVKEY_END_RE.search(ln):
            out.add(idx)
            back = idx - 1
            while back >= 1 and (idx - back) <= 128:
                prev = strip_ansi_and_ctrl(lines[back - 1], keep_newlines=False).strip()
                if not prev or PEM_BODY_LINE_RE.match(prev) or (len(prev) >= 2 and PEM_FINAL_B64_RE.fullmatch(prev)):
                    out.add(back)
                    back -= 1
                else:
                    break
    return out


def _fmt_compact_bytes(n_bytes: int) -> str:
    if n_bytes >= 1024:
        kb = n_bytes / 1024.0
        return f"{kb:.0f}KB" if kb >= 10.0 else f"{kb:.1f}KB"
    return f"{n_bytes}B"


def _fast_top_symbols(raw: str, lines: list[str], suf: str) -> list[str]:
    """Sub-millisecond top-level public symbol/heading/section extractor for directory outlines."""
    if suf == ".py":
        pub: list[str] = []
        priv: list[str] = []
        for m in _PY_TOP_SYM_RE.finditer(raw):
            name = m.group(2)
            label = f"class {name}" if m.group(1) else name
            if name.startswith("_"):
                priv.append(label)
            else:
                pub.append(label)
        return list(dict.fromkeys(pub)) if pub else list(dict.fromkeys(priv))[:8]

    if suf == ".md":
        hdrs: list[str] = []
        in_fence = False
        for ln in lines:
            if ln.strip().startswith("```"):
                in_fence = not in_fence
            elif not in_fence and (m_h := _MD_HDR_RE.match(ln)):
                if len(m_h.group(1)) <= 2:
                    hdrs.append(m_h.group(2).strip()[:48])
        return hdrs

    if suf == ".json":
        keys: list[str] = []
        seen: set[str] = set()
        for ln in lines[:400]:
            if (m_k := _JSON_TOP_KEY_RE.match(ln)) and m_k.group(1) not in seen:
                seen.add(m_k.group(1))
                keys.append(m_k.group(1))
                if len(keys) >= 16:
                    break
        return keys

    if suf in {".toml", ".ini", ".cfg", ".conf"}:
        secs: list[str] = []
        for ln in lines:
            s = ln.strip()
            if s and not s.startswith(("#", ";")) and (m_i := _INI_SEC_RE.match(s)):
                secs.append(f"[{m_i.group(1).strip()}]")
        return list(dict.fromkeys(secs))

    if suf in {".sh", ".bash", ".zsh"}:
        sh_syms: list[str] = []
        for ln in lines:
            if (m_sh := _SHELL_FN_RE.match(ln)) or (m_sh := _SHELL_KW_FN_RE.match(ln)):
                sh_syms.append(f"{m_sh.group(1)}()")
        return list(dict.fromkeys(sh_syms))

    syms: list[str] = []
    for ln in lines:
        if (m_g := _GENERIC_SYM_RE.match(ln)):
            syms.append(m_g.group(1))
    return list(dict.fromkeys(syms))


def _format_tree_entry(rel: str, line_cnt: int, raw_bytes: int, syms: list[str], char_cap: int) -> str:
    """Format one compact `<rel> (<L>L, <sz>): sym1, sym2 (+N)` entry within `char_cap`."""
    prefix = f"{rel} ({line_cnt}L, {_fmt_compact_bytes(raw_bytes)})"
    if not syms:
        return _sanitize_dir_text(prefix)
    avail = char_cap - len(prefix) - 2
    if avail < 16:
        return _sanitize_dir_text(f"{prefix} ({len(syms)} syms)")
    chosen: list[str] = []
    used = 0
    for idx, sym in enumerate(syms):
        rem_after = len(syms) - idx - 1
        tail_reserve = len(f" (+{rem_after})") if rem_after > 0 else 0
        sep = 2 if chosen else 0
        if chosen and (used + sep + len(sym) + tail_reserve) > avail:
            break
        if not chosen and (len(sym) + tail_reserve) > avail:
            chosen.append(sym[: max(8, avail - tail_reserve - 1)] + "…")
            used = len(chosen[0])
            break
        chosen.append(sym)
        used += sep + len(sym)
    omitted = len(syms) - len(chosen)
    sfx = f" (+{omitted})" if omitted > 0 else ""
    return _sanitize_dir_text(f"{prefix}: {', '.join(chosen)}{sfx}")


def _allocate_outline_caps(
    raw_entries: list[tuple[str, int, int, list[str]]],
    items_byte_budget: int,
) -> list[str]:
    """Water-filling per-file char budget allocation so short files return unused bytes to symbol-rich files."""
    n_files = len(raw_entries)
    if n_files == 0:
        return []
    # Pass 0: Try full symbol rendering (up to 640 chars/entry) to measure true demand per file.
    full_lines = [_format_tree_entry(rel, lcnt, rb, syms, 640) for rel, lcnt, rb, syms in raw_entries]
    full_lens = [len(json.dumps(s, ensure_ascii=False).encode("utf-8", errors="replace")) + 1 for s in full_lines]
    avail_budget = max(200, items_byte_budget - 2)  # reserve JSON array brackets []
    if sum(full_lens) <= avail_budget:
        return full_lines

    # Water-filling: lock entries whose full length fits the current fair share and redistribute leftover bytes.
    locked: list[str | None] = [None] * n_files
    rem_budget = avail_budget
    rem_indices = list(range(n_files))
    for _ in range(4):
        if not rem_indices:
            break
        fair = rem_budget // len(rem_indices)
        next_rem: list[int] = []
        progressed = False
        for idx in rem_indices:
            if full_lens[idx] <= fair:
                locked[idx] = full_lines[idx]
                rem_budget -= full_lens[idx]
                progressed = True
            else:
                next_rem.append(idx)
        rem_indices = next_rem
        if not progressed:
            break

    if rem_indices:
        # Subtract 4 bytes per entry for JSON quotes + comma overhead.
        per_cap = max(56, (rem_budget // len(rem_indices)) - 4)
        for idx in rem_indices:
            rel, lcnt, rb, syms = raw_entries[idx]
            locked[idx] = _format_tree_entry(rel, lcnt, rb, syms, per_cap)
    return [s or "" for s in locked]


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
            raw, lines, raw_bytes = _read_bounded_text(p, rel)
        except (ValueError, OSError):
            continue
        total_raw += raw_bytes
        safe_rel = _sanitize_dir_text(rel)
        syms = _sanitize_symbol_list(_fast_top_symbols(raw, lines, p.suffix.lower()))
        raw_entries.append((safe_rel, len(lines), raw_bytes, syms))

    # Optional non-structural query filter across symbols if caller named a specific topic.
    q_terms = [
        t.lower() for t in _extract_query_terms(task)
        if len(t) >= 3 and t.lower() not in _DIR_STRUCTURAL_STOP
    ]
    if q_terms and raw_entries:
        filtered: list[tuple[str, int, int, list[str]]] = []
        for rel, lcnt, rb, syms in raw_entries:
            rel_l = rel.lower()
            if any(t in rel_l for t in q_terms):
                filtered.append((rel, lcnt, rb, syms))
            else:
                m_syms = [s for s in syms if any(t in s.lower() for t in q_terms)]
                if m_syms:
                    filtered.append((rel, lcnt, rb, m_syms))
        if filtered:
            raw_entries = filtered

    # Leave >= 1,100 B headroom for JSON envelope, metrics, session_id, and ledger so MCP wire <= max_wire_bytes.
    items_byte_budget = max(1200, int(max_wire_bytes) - 1100)
    n_files = len(raw_entries)
    formatted_lines = _allocate_outline_caps(raw_entries, items_byte_budget)

    items_out: list[str] = []
    used_bytes = 2  # JSON array brackets []
    more_items = 0
    for (rel, lcnt, rb, _syms), line_str in zip(raw_entries, formatted_lines):
        enc_len = len(json.dumps(line_str, ensure_ascii=False).encode("utf-8", errors="replace")) + 1
        if items_out and (used_bytes + enc_len) > items_byte_budget:
            # Try path-only fallback before dropping entry so tree stays complete whenever possible.
            short_str = _sanitize_dir_text(f"{rel} ({lcnt}L, {_fmt_compact_bytes(rb)})")
            short_len = len(json.dumps(short_str, ensure_ascii=False).encode("utf-8", errors="replace")) + 1
            if (used_bytes + short_len) <= items_byte_budget:
                items_out.append(short_str)
                used_bytes += short_len
                continue
            more_items += 1
            continue
        items_out.append(line_str)
        used_bytes += enc_len

    root_lbl = ", ".join((roots or [])[:3]) or "expanded files"
    total_matched = n_files + truncated_file_count
    if truncated_file_count > 0 or walk_capped:
        tot_lbl = f"{total_matched}+" if walk_capped else str(total_matched)
        cap_note = ", walk cap reached" if walk_capped else ""
        summary = (
            f"CPU directory outline of {root_lbl} ({len(items_out)}/{tot_lbl} files shown, "
            f"{truncated_file_count} truncated{cap_note} — narrow dir/glob for rest, {total_raw:,}B)."
        )
    else:
        summary = (
            f"CPU directory outline of {root_lbl} ({n_files} files, {total_raw:,}B): "
            f"{len(items_out)} shown."
        )
    return {
        "items": items_out,
        "blocks": [],
        "raw_bytes": total_raw,
        "more": more_items,
        "coverage": "partial" if (truncated_file_count > 0 or more_items > 0 or walk_capped) else "complete",
        "summary": _sanitize_dir_text(summary),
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
    terms = _extract_query_terms(task)
    if not terms:
        tok = (task or "").strip().strip("`'\"()")
        if tok and " " not in tok:
            terms = [tok]
    want_markers = bool(_MARKER_QUERY_RE.search(task or ""))
    if not terms and not want_markers:
        return build_directory_outline(
            context_items, repo_root=repo_root, task=task, roots=roots,
            truncated_file_count=truncated_file_count, walk_capped=walk_capped,
            max_wire_bytes=max_wire_bytes,
        )

    term_lows = [t.lower() for t in terms if len(t) >= 2]
    total_raw = 0
    files_scanned = 0
    matched_files: list[dict[str, Any]] = []

    for p, _ in context_items:
        rel = _rel_label(p, repo_root)
        try:
            raw, lines, raw_bytes = _read_bounded_text(p, rel)
        except (ValueError, OSError):
            continue
        total_raw += raw_bytes
        files_scanned += 1
        raw_low = raw.lower()
        if term_lows and not any(tl in raw_low for tl in term_lows):
            continue

        pem_lines = _pem_secret_line_numbers(lines) if "PRIVATE KEY-----" in raw else set()
        def_lines: list[int] = []
        hit_lines: list[tuple[int, str]] = []
        for idx, ln in enumerate(lines, start=1):
            ln_low = ln.lower()
            matched_t = [t for t, tl in zip(terms, term_lows) if tl in ln_low]
            if not matched_t:
                continue
            hit_lines.append((idx, "[REDACTED:SECRET]" if idx in pem_lines else ln))
            if any(_is_definition_line(ln, t) for t in matched_t):
                def_lines.append(idx)
        if hit_lines:
            matched_files.append({
                "rel": _sanitize_dir_text(rel), "path": p,
                "pem_lines": pem_lines, "def_lines": def_lines, "hit_lines": hit_lines,
            })

    body_budget = max(1400, int(max_wire_bytes) - 1350)
    blocks_out: list[dict[str, Any]] = []
    items_out: list[str] = []
    used_bytes = 0
    any_partial = truncated_file_count > 0
    more_hits = 0
    def_covered_lines: dict[str, set[int]] = {}

    def _json_bytes(obj: Any) -> int:
        return len(json.dumps(obj, separators=(",", ":"), ensure_ascii=False).encode("utf-8", errors="replace"))

    # Pass 1: Definitions first (concise verbatim blocks, capped to <= 45% of body budget when multiple files match).
    def_files = [mf for mf in matched_files if mf["def_lines"]]
    def_budget = int(body_budget * (0.75 if len(matched_files) == 1 else 0.45))
    per_def_cap = max(360, min(1400, def_budget // max(1, len(def_files)))) if def_files else 0

    for mf in def_files:
        if used_bytes >= def_budget:
            break
        rel, p, pem_lines = mf["rel"], mf["path"], mf["pem_lines"]
        try:
            ex = extract_from_file(p, repo_root=repo_root, task=task, max_chars=per_def_cap)
        except (ValueError, OSError):
            continue
        for blk in (ex.get("blocks") or []):
            # Keep definition blocks tightly bounded and scrubbed (including multi-line PEM bodies).
            raw_blk_lines = str(blk.get("text") or "").splitlines()
            clean_blk_lines: list[str] = []
            for bln in raw_blk_lines:
                m_ln = re.match(r"^(\d+):\s*", bln)
                if m_ln and int(m_ln.group(1)) in pem_lines:
                    clean_blk_lines.append(f"{m_ln.group(1)}: [REDACTED:SECRET]")
                else:
                    clean_blk_lines.append(_sanitize_dir_text(bln))
            txt = "\n".join(clean_blk_lines)
            if len(txt) > per_def_cap:
                cut_lines: list[str] = []
                acc = 0
                for ln in clean_blk_lines:
                    if cut_lines and acc + len(ln) + 1 > per_def_cap - 48:
                        break
                    cut_lines.append(ln)
                    acc += len(ln) + 1
                txt = "\n".join(cut_lines) + "\n... [truncated for wire cap]"
                any_partial = True
            cand_blk = {**blk, "file": rel, "name": _sanitize_dir_text(str(blk.get("name") or "")), "text": txt}
            b_sz = _json_bytes(cand_blk) + 2
            if blocks_out and (used_bytes + b_sz) > def_budget:
                any_partial = True
                break
            blocks_out.append(cand_blk)
            used_bytes += b_sz
            cov = def_covered_lines.setdefault(rel, set())
            for ln in txt.splitlines():
                if (m_ln := re.match(r"^(\d+):", ln)):
                    cov.add(int(m_ln.group(1)))

    # Pass 2: Exact line hits across ALL matched files in deterministic sorted POSIX order.
    rem_budget = max(0, body_budget - used_bytes)
    n_mf = len(matched_files)
    per_file_hit_budget = max(180, rem_budget // max(1, n_mf)) if n_mf else 0
    tag_name = _sanitize_dir_text(",".join(terms[:3])[:48] or "matches")

    for mf in matched_files:
        rel = mf["rel"]
        covered = def_covered_lines.get(rel, set())
        remaining_hits = [(ln_no, ln) for ln_no, ln in mf["hit_lines"] if ln_no not in covered]
        if not remaining_hits:
            # Still include one concise anchor item if file was already covered by a def block.
            first_ln, first_txt = mf["hit_lines"][0]
            anc = _sanitize_dir_text(f"{rel}#L{first_ln}: {_sanitize_dir_text(first_txt.strip())[:100]}")
            a_sz = _json_bytes(anc) + 2
            if (used_bytes + a_sz) <= body_budget:
                items_out.append(anc)
                used_bytes += a_sz
            continue

        chosen_lines: list[tuple[int, str]] = []
        blk_chars = 0
        max_hits_per_file = 8 if n_mf > 4 else 16
        file_char_cap = min(per_file_hit_budget, max(160, body_budget - used_bytes - 96))
        for ln_no, ln in remaining_hits:
            formatted = f"{ln_no}: {_sanitize_dir_text(ln.rstrip())[:160]}"
            if chosen_lines and (len(chosen_lines) >= max_hits_per_file or (blk_chars + len(formatted) + 1) > file_char_cap):
                break
            chosen_lines.append((ln_no, formatted))
            blk_chars += len(formatted) + 1

        omitted = len(remaining_hits) - len(chosen_lines)
        if omitted > 0:
            any_partial = True
            more_hits += omitted
        blk_txt = "\n".join(ft for _, ft in chosen_lines)
        if omitted > 0:
            blk_txt += f"\n... (+{omitted} more hit(s) in {rel})"
        cand_blk = {
            "file": rel,
            "kind": "matched_lines",
            "name": tag_name,
            "lines": f"L{chosen_lines[0][0]}-L{chosen_lines[-1][0]}",
            "text": blk_txt,
        }
        b_sz = _json_bytes(cand_blk) + 2
        if blocks_out and (used_bytes + b_sz) > body_budget:
            # Fall back to single compact anchor item so every matched file stays visible.
            first_rem = _sanitize_dir_text(remaining_hits[0][1].strip())
            anc = _sanitize_dir_text(
                f"{rel}#L{remaining_hits[0][0]} (+{len(remaining_hits) - 1} hits): {first_rem[:90]}"
                if len(remaining_hits) > 1
                else f"{rel}#L{remaining_hits[0][0]}: {first_rem[:100]}"
            )
            a_sz = _json_bytes(anc) + 2
            if (used_bytes + a_sz) <= body_budget:
                items_out.append(anc)
                used_bytes += a_sz
            any_partial = True
            more_hits += len(remaining_hits)
            continue
        blocks_out.append(cand_blk)
        used_bytes += b_sz
        # Compact 1-line file anchor for fast scanning without duplicating full block lines.
        anc = _sanitize_dir_text(f"{rel}#L{chosen_lines[0][0]} ({len(mf['hit_lines'])} hit(s))")
        a_sz = _json_bytes(anc) + 2
        if (used_bytes + a_sz) <= body_budget:
            items_out.append(anc)
            used_bytes += a_sz

    raw_markers = (
        scan_markers(context_items, repo_root=repo_root, task=task, max_chars=max(0, min(1400, body_budget - used_bytes)))
        if want_markers and (body_budget - used_bytes) >= 160
        else []
    )
    markers = [_sanitize_dir_text(m) for m in raw_markers]
    root_lbl = ", ".join((roots or [])[:3]) or "expanded files"
    total_matched = files_scanned + truncated_file_count
    if truncated_file_count > 0 or walk_capped:
        tot_lbl = f"{total_matched}+" if walk_capped else str(total_matched)
        trunc_clause = f"/{tot_lbl} files scanned, {truncated_file_count} truncated — narrow dir/glob for rest"
    else:
        trunc_clause = " files scanned"
    summary = (
        f"CPU glob extract of {root_lbl} ({files_scanned}{trunc_clause}, {total_raw:,}B): "
        f"{len(matched_files)} file(s) matched, {len(blocks_out)} verbatim block(s)."
    )
    return {
        "items": items_out,
        "blocks": blocks_out,
        "markers": markers,
        "raw_bytes": total_raw,
        "more": more_hits,
        "coverage": "partial" if (any_partial or walk_capped) else "complete",
        "summary": _sanitize_dir_text(summary),
    }
