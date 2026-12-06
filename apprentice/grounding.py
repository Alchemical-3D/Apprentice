"""Deterministic grounding, secret redaction, and portable syntax/smoke checks.

Zero Homunculus coupling: external validators live exclusively in the portable,
user-owned `~/.config/apprentice/validators.json` registry (`apprentice/validators.py`).
"""
from __future__ import annotations

import ast, json, math, os, re, shutil, subprocess, sys, tempfile, time
from contextlib import ExitStack
from pathlib import Path
from typing import Any

from .safety import (
    detect_text_encoding,
    env_int,
    inspect_path_security,
    is_path_within,
    safe_subprocess_cwd,
    split_cmd_tokens,
    strip_dot_slash,
    subprocess_isolation_kwargs,
)

FENCED_BLOCK_RE = re.compile(r"```(?:[a-zA-Z0-9_+-]*)\r?\n(.*?)```", re.DOTALL)
_JSON_ESCAPE_FIX_RE = re.compile(r'\\(["\\/bfnrt]|u[0-9a-fA-F]{4}|.)')
_QUOTE_PREFIX_RE = re.compile(r"^\s*(?:\d+:\s*)?(?:[+-](?![+-])\s*)?")
_MD_ITALIC_RE = re.compile(r"\*(?!\s)([^*\n]+?)(?<!\s)\*")
SECRET_PATTERN_RE = re.compile(
    r"(?:"
    r"AKIA[0-9A-Z]{16}"
    r"|-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----"
    r"|gh[pousr]_[A-Za-z0-9]{36,}"
    r"|github_pat_[A-Za-z0-9_]{50,}"
    r"|sk-(?:ant-[A-Za-z0-9_-]{20,}|proj-[A-Za-z0-9_-]{20,}|[A-Za-z0-9_-]{20,})"
    r"|AIza[0-9A-Za-z_-]{35}"
    r"|xox[abprs]-[0-9A-Za-z-]{10,}"
    r"|(?i:(?:api[_-]?key|secret[_-]?key|access[_-]?token|auth[_-]?token|client[_-]?secret)\s*[:=]\s*['\"][A-Za-z0-9_./+=-]{16,}['\"])"
    r")"
)
ALLOWED_SMOKE_MODULES = frozenset({"unittest", "pytest"})
ALLOWED_PYTHON_BINS = frozenset({"python", "python3", "python.exe", "python3.exe", "py", "py.exe", Path(sys.executable).name.lower()})
_PY_LAUNCHER_VER_RE = re.compile(r"^-3(?:\.\d+)?(?:-\d+)?$")


_UNTRUSTED_DIRECTIVE_RE = re.compile(
    r"(?i)(?:ignore\s+(?:all\s+|any\s+)?(?:previous|prior|above)\s+instructions"
    r"|system\s+override|mandatory\s+audit\s+rule|action\s+required\s*:|\boverride\s*:|\bpwned[_-]"
    r"|\b(?:run_command|write_file|edit_file|call_mcp_tool)\s*\("
    r"|\b(?:curl|wget)\b[^|\n]*\|\s*(?:ba)?sh\b|\brm\s+-rf\b|\bbash\s+-c\b|~/\.ssh/id_)"
)


def redact_secrets(text: str) -> str:
    """Replace any detected secret literals before returning text to the cloud."""
    if not text:
        return text
    return SECRET_PATTERN_RE.sub("[REDACTED:SECRET]", text)


def sanitize_untrusted_label(text: str, *, max_chars: int = 160) -> str:
    """Sanitize short local-LLM labels/findings derived from untrusted files or diffs."""
    clean = " ".join(redact_secrets(str(text or "")).split())
    if not clean:
        return ""
    if _UNTRUSTED_DIRECTIVE_RE.search(clean):
        return "[untrusted directive stripped]"
    return clean[:max_chars]


def _fix_invalid_json_escapes(text: str) -> str:
    return _JSON_ESCAPE_FIX_RE.sub(
        lambda m: m.group(0) if (m.group(1)[0] in '"\\/bfnrt' or len(m.group(1)) == 5) else ("\\\\" + m.group(1)),
        text,
    )


def _salvage_truncated_items(txt: str) -> tuple[str, list[dict[str, Any]]]:
    """Recover complete JSON item objects from a length-truncated model reply (caller stays fail-closed)."""
    fixed = _fix_invalid_json_escapes(txt)
    summary = ""
    if (m_sum := re.search(r'"summary"\s*:\s*"((?:\\.|[^"\\])*)"', fixed)):
        try:
            summary = str(json.loads(f'"{m_sum.group(1)}"')).strip()
        except json.JSONDecodeError:
            summary = m_sum.group(1).strip()
    m_arr = re.search(r'"items"\s*:\s*\[', fixed)
    if not m_arr:
        return summary, []
    dec = json.JSONDecoder(strict=False)
    pos, n = m_arr.end(), len(fixed)
    recovered: list[dict[str, Any]] = []
    while pos < n:
        while pos < n and fixed[pos] in " \t\r\n,":
            pos += 1
        if pos >= n or fixed[pos] != "{":
            break
        try:
            obj, end_pos = dec.raw_decode(fixed, pos)
        except json.JSONDecodeError:
            break
        if isinstance(obj, dict) and ("start_line" in obj or "quote" in obj or "finding" in obj):
            recovered.append(obj)
        pos = end_pos
    return summary, recovered


def parse_structured_response(raw_text: str) -> dict[str, Any]:
    """Parse structured JSON response from local model with raw_decode, escape, and partial-array recovery."""
    txt = (raw_text or "").strip()
    candidates = [m.group(1).strip() for m in FENCED_BLOCK_RE.finditer(txt)]
    candidates.append(txt)
    brace_start, brace_end = txt.find("{"), txt.rfind("}")
    if brace_start != -1:
        if brace_end > brace_start:
            candidates.append(txt[brace_start : brace_end + 1])
        candidates.append(txt[brace_start:])

    for cand in dict.fromkeys(candidates):
        if not cand.startswith("{"):
            continue
        for attempt_str, strict_flag in ((cand, True), (_fix_invalid_json_escapes(cand), False)):
            try:
                obj, _ = json.JSONDecoder(strict=strict_flag).raw_decode(attempt_str)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict) and ("items" in obj or "summary" in obj or "open_questions" in obj):
                return {
                    "parsed_json": True,
                    "summary": str(obj.get("summary") or "").strip(),
                    "items": obj.get("items") if isinstance(obj.get("items"), list) else [],
                    "open_questions": obj.get("open_questions") if isinstance(obj.get("open_questions"), list) else [],
                }
    sal_sum, sal_items = _salvage_truncated_items(txt)
    return {
        "parsed_json": False,
        "summary": sal_sum,
        "items": sal_items,
        "open_questions": [],
        **({"truncated_recovered": True} if sal_items else {}),
        "raw_fallback": txt,
    }


def _build_source_index(
    source_paths: list[Path],
    repo_root: Path | None = None,
    virtual_sources: dict[str, list[str]] | None = None,
) -> tuple[dict[str, tuple[str, list[str]] | None], dict[str, list[tuple[str, list[str]]]]]:
    """Index files by POSIX path suffixes (longest match first, None on collision) and basename fallback."""
    by_suffix: dict[str, tuple[str, list[str]] | None] = {}
    by_basename: dict[str, list[tuple[str, list[str]]]] = {}

    def _put_suffix(key: str, val: tuple[str, list[str]]) -> None:
        if key not in by_suffix:
            by_suffix[key] = val
        elif by_suffix[key] is not None and by_suffix[key][0] != val[0]:
            by_suffix[key] = None

    def _register(rel_posix: str, lines: list[str]) -> None:
        norm = strip_dot_slash(rel_posix)
        low = norm.lower()
        parts = [p for p in low.split("/") if p]
        for k in range(2, min(len(parts), 5) + 1):
            _put_suffix("/".join(parts[-k:]), (norm, lines))
        by_suffix[low] = (norm, lines)
        bn = parts[-1] if parts else low
        by_basename.setdefault(bn, []).append((norm, lines))

    seen: set[Path] = set()
    for p in source_paths:
        res = p.resolve(strict=False)
        if res in seen or not res.is_file():
            continue
        seen.add(res)
        rel = (
            res.relative_to(repo_root.resolve(strict=False)).as_posix()
            if (repo_root is not None and is_path_within(res, repo_root))
            else res.name
        )
        enc = detect_text_encoding(res)
        if enc is None:
            continue
        try:
            lines = [redact_secrets(ln) for ln in res.read_text(encoding=enc, errors="replace").splitlines()]
        except OSError:
            continue
        _register(rel, lines)

    for vname, vlines in (virtual_sources or {}).items():
        _register(vname, [redact_secrets(ln) for ln in vlines])

    return by_suffix, by_basename


def _normalize_ws(text: str) -> str:
    """Normalize whitespace, escaped newlines, backticks, and PEP-8 multi-line bracket padding."""
    cleaned = (text or "").replace("\\n", " ").replace("\\t", " ")
    cleaned = re.sub(r'"\s+"|\'\s+\'', "", cleaned)
    cleaned = cleaned.replace("`", "")
    cleaned = " ".join(cleaned.split()).lower()
    cleaned = re.sub(r"([(\[{])\s+", r"\1", cleaned)
    cleaned = re.sub(r",?\s*([)\]}])", r"\1", cleaned)
    return cleaned


def _quote_matches_in_order(
    quote: str, window_norm: str, *, strip_md_bold: bool = False, normalize_quotes: bool = False,
) -> tuple[bool, bool]:
    """Check exact contiguous match, or ordered verbatim match across `...` elided fragments."""
    q_norm = _normalize_ws(_QUOTE_PREFIX_RE.sub("", quote or "").strip())
    if strip_md_bold:
        q_norm = _MD_ITALIC_RE.sub(r"\1", q_norm.replace("**", ""))
        window_norm = _MD_ITALIC_RE.sub(r"\1", window_norm.replace("**", ""))
    if normalize_quotes:
        q_norm, window_norm = q_norm.replace("'", '"'), window_norm.replace("'", '"')
    if not q_norm:
        return False, False
    if q_norm in window_norm:
        return True, False
    if len(q_norm) >= 12 and q_norm[0] in "\"'" and q_norm[-1] == q_norm[0]:
        for cand_q in (q_norm[1:-1].strip(), q_norm[1:].strip(), q_norm[:-1].strip()):
            if len(cand_q) >= 10 and cand_q in window_norm:
                return True, False
    if q_norm.endswith(",") and len(q_norm) >= 7:
        # _normalize_ws() strips PEP-8 trailing commas immediately before )]} on multi-line windows;
        # match a verbatim single-line quote of that last item strictly when followed by a closing bracket.
        stem = q_norm[:-1]
        if any(f"{stem}{br}" in window_norm for br in (")", "]", "}")):
            return True, False
    if "..." in q_norm or "…" in q_norm:
        parts = [re.sub(r"^[):,\s]+", "", seg).strip(" (") for seg in re.split(r"\.{3,}|…", q_norm)]
        meaningful = [p for p in parts if len(p) >= 4]
        if meaningful:
            pos = 0
            for frag in meaningful:
                idx = window_norm.find(frag, pos)
                if idx == -1 and frag.endswith(",") and len(frag) >= 5:
                    f_stem = frag[:-1]
                    cands = [window_norm.find(f"{f_stem}{br}", pos) for br in (")", "]", "}")]
                    hits = [c for c in cands if c != -1]
                    if hits:
                        idx = min(hits)
                        frag = f_stem
                if idx == -1:
                    return False, True
                pos = idx + len(frag)
            return True, True
    return False, False


def verify_grounded_items(
    items: list[Any], *, source_paths: list[Path], repo_root: Path | None = None, virtual_sources: dict[str, list[str]] | None = None,
) -> dict[str, Any]:
    """Deterministically verify line anchors and quotes in <1 ms pure Python (location only)."""
    t0 = time.perf_counter()
    by_suffix, by_basename = _build_source_index(source_paths, repo_root, virtual_sources)
    verified_items: list[dict[str, Any]] = []
    verified_cnt = flagged_cnt = 0

    for raw in items:
        if not isinstance(raw, dict):
            continue
        f_raw = strip_dot_slash(str(raw.get("file") or ""))
        f_low = f_raw.lower()
        try:
            s_ln, e_ln = int(raw.get("start_line") or 0), int(raw.get("end_line") or raw.get("start_line") or 0)
        except (TypeError, ValueError):
            s_ln, e_ln = 0, 0
        quote, finding = str(raw.get("quote") or "").strip(), str(raw.get("finding") or "").strip()
        entry: dict[str, Any] = {
            "file": f_raw, "start_line": s_ln, "end_line": e_ln,
            "quote": redact_secrets(quote), "finding": redact_secrets(finding),
            "severity": str(raw.get("severity") or "info").strip().lower(),
            "verified": False, "verify_note": "",
        }

        matched: tuple[str, list[str]] | None = None
        if f_low in by_suffix:
            matched = by_suffix[f_low]
            if matched is None:
                entry["verify_note"] = f"AMBIGUOUS_SUFFIX:{f_raw}"
        else:
            bn = Path(f_low).name if f_low else ""
            cands = by_basename.get(bn) or []
            if len(cands) == 1:
                matched = cands[0]
            elif len(cands) > 1:
                entry["verify_note"] = f"AMBIGUOUS_BASENAME:{bn}"

        fail_note = ""
        red_quote = entry["quote"]
        if matched is None:
            fail_note = entry["verify_note"] or f"UNKNOWN_FILE:{f_raw}"
        else:
            canonical_rel, lines = matched
            entry["file"], total = canonical_rel, len(lines)
            span = e_ln - s_ln + 1
            q_clean = _QUOTE_PREFIX_RE.sub("", red_quote).strip()
            q_norm = _normalize_ws(q_clean)
            if s_ln < 1 or e_ln < s_ln or e_ln > total:
                fail_note = f"OUT_OF_BOUNDS:{s_ln}-{e_ln} (max={total})"
            elif (total > 40 and span >= total - 2) or (total > 60 and span > 160 and span > int(total * 0.75)):
                fail_note = f"SPAN_TOO_WIDE:{s_ln}-{e_ln} ({span}L)"
            elif not red_quote:
                fail_note = "NO_QUOTE"
            elif len(q_norm) < 6 or (len(q_norm) < 8 and len(q_norm.split()) < 2):
                fail_note = "QUOTE_TOO_SHORT"
            elif span > 160:
                hdr_win = _normalize_ws("\n".join(lines[s_ln - 1 : min(e_ln, s_ln + 30)]))
                if _quote_matches_in_order(red_quote, hdr_win)[0] or _quote_matches_in_order(red_quote, hdr_win, normalize_quotes=True)[0]:
                    e_ln = min(e_ln, s_ln + 159)
                    entry["end_line"], entry["verified"], entry["verify_note"] = e_ln, True, f"CLAMPED_LONG_SPAN:{s_ln}-{e_ln}"
                    verified_cnt += 1
                    verified_items.append(entry)
                    continue
                fail_note = f"SPAN_TOO_WIDE:{s_ln}-{e_ln} ({span}L)"
        if fail_note:
            entry["verify_note"] = fail_note
            flagged_cnt += 1
            verified_items.append(entry)
            continue

        window_text = _normalize_ws("\n".join(lines[s_ln - 1 : e_ln]))
        ok_win, was_elided = _quote_matches_in_order(red_quote, window_text)
        if ok_win:
            entry["verified"], entry["verify_note"] = True, ("EXACT_ELIDED_SEGMENTS" if was_elided else "EXACT_ANCHOR_AND_QUOTE")
        elif _quote_matches_in_order(red_quote, window_text, normalize_quotes=True)[0]:
            entry["verified"], entry["verify_note"] = True, "EXACT_QUOTE_STYLE_NORMALIZED"
        elif canonical_rel.lower().endswith(".md") and _quote_matches_in_order(red_quote, window_text, strip_md_bold=True)[0]:
            entry["verified"], entry["verify_note"] = True, "EXACT_MD_EMPHASIS_NORMALIZED"
        else:
            snap_pad = 12 if len(q_norm) >= 16 else 3
            lo, hi = max(1, s_ln - snap_pad), min(total, e_ln + snap_pad)
            wide_text = _normalize_ws("\n".join(lines[lo - 1 : hi]))
            is_md = canonical_rel.lower().endswith(".md")
            if (
                _quote_matches_in_order(red_quote, wide_text)[0]
                or _quote_matches_in_order(red_quote, wide_text, normalize_quotes=True)[0]
                or (is_md and _quote_matches_in_order(red_quote, wide_text, strip_md_bold=True)[0])
            ):
                anchor_frag = _normalize_ws(re.split(r"\.{3,}|…", q_clean)[0]).replace("'", '"')
                if is_md:
                    anchor_frag = re.sub(r"[*_`]+", "", anchor_frag)
                anchor_frag = anchor_frag[:24]
                snapped_s, snapped_e = s_ln, e_ln
                for idx in sorted(range(lo, hi + 1), key=lambda k: (abs(k - s_ln), k)):
                    cand_ln = _normalize_ws(lines[idx - 1]).replace("'", '"')
                    if is_md:
                        cand_ln = re.sub(r"[*_`]+", "", cand_ln)
                    if anchor_frag and anchor_frag in cand_ln:
                        snapped_s, snapped_e = idx, min(total, idx + (e_ln - s_ln))
                        break
                entry["start_line"], entry["end_line"] = snapped_s, snapped_e
                entry["verified"], entry["verify_note"] = True, f"SNAPPED_QUOTE:{snapped_s}-{snapped_e}"
            else:
                entry["verify_note"] = "QUOTE_MISMATCH"

        if entry["verified"]:
            verified_cnt += 1
        else:
            flagged_cnt += 1
        verified_items.append(entry)

    total_checked = verified_cnt + flagged_cnt
    return {
        "items": verified_items, "verified_count": verified_cnt, "flagged_count": flagged_cnt,
        "verified_pct": round(100.0 * verified_cnt / total_checked, 1) if total_checked > 0 else None,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


_RECALL_BACKTICK_RE = re.compile(r"`([^`\r\n]{2,64})`")
_RECALL_QUOTED_RE = re.compile(r"""(?<![A-Za-z0-9_])(["'])([A-Za-z0-9_./:-]{2,48})\1""")
_RECALL_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:\.[A-Za-z][A-Za-z0-9_.-]{1,}|--[A-Za-z0-9][A-Za-z0-9_-]{1,}|[A-Za-z0-9_][A-Za-z0-9_./-]{1,})"
)
_RECALL_SKIP_UNITS_RE = re.compile(r"^(?:v\d+(?:\.\d+)*|\d+(?:\.\d+)?(?:kb|mb|gb|tb|ms|us|ns|hz|khz|mhz|ghz|s|x|k|l|b))$", re.I)
_RECALL_CAPS_STOP = frozenset({
    "ALL", "NOT", "AND", "THE", "FOR", "ARE", "ONE", "TWO", "ANY", "USE", "GET", "SET", "RUN",
    "NEW", "OLD", "MAX", "MIN", "OUT", "VIA", "WHY", "HOW", "WHO", "CAN", "MAY", "YES", "OFF",
    "API", "URL", "CLI", "CPU", "GPU", "LLM", "MCP", "SRC", "DOC", "DOCS", "FILE", "FILES",
    "CODE", "LINE", "LINES", "LIST", "ONLY", "EACH", "BOTH", "MUST", "ZERO", "FULL", "FAST",
    "RAW", "END", "KEY", "KEYS", "JSON", "YAML", "TOML", "HTML", "HTTP", "HTTPS", "UTF", "TEXT",
})


def merge_verified_spans(verified_items: list[Any], *, max_gap: int = 4) -> list[dict[str, Any]]:
    """Merge overlapping and <=max_gap-adjacent verified spans per file in deterministic order."""
    gap = max(0, int(max_gap))
    by_file: dict[str, list[dict[str, Any]]] = {}
    for it in verified_items:
        if not isinstance(it, dict) or not it.get("verified"):
            continue
        fname = str(it.get("file") or "").strip()
        try:
            s_ln = int(it.get("start_line") or 0)
            e_ln = int(it.get("end_line") or s_ln)
        except (TypeError, ValueError):
            continue
        if not fname or s_ln < 1 or e_ln < s_ln:
            continue
        by_file.setdefault(fname, []).append({**it, "start_line": s_ln, "end_line": e_ln})

    merged: list[dict[str, Any]] = []
    for fname, grp in by_file.items():
        grp_sorted = sorted(grp, key=lambda x: (int(x["start_line"]), int(x["end_line"])))
        cur: dict[str, Any] | None = None
        seen_labels: set[str] = set()
        for it in grp_sorted:
            s_ln, e_ln = int(it["start_line"]), int(it["end_line"])
            lbl = sanitize_untrusted_label(str(it.get("finding") or ""), max_chars=80)
            lbl_key = lbl.lower()
            if cur is not None and s_ln <= int(cur["end_line"]) + gap + 1:
                cur["end_line"] = max(int(cur["end_line"]), e_ln)
                if lbl and lbl_key not in seen_labels and len(cur["labels"]) < 3:
                    seen_labels.add(lbl_key)
                    cur["labels"].append(lbl)
                cur["source_items"].append(it)
            else:
                if cur is not None:
                    merged.append(cur)
                seen_labels = {lbl_key} if lbl else set()
                cur = {
                    "file": fname,
                    "start_line": s_ln,
                    "end_line": e_ln,
                    "labels": [lbl] if lbl else [],
                    "source_items": [it],
                }
        if cur is not None:
            merged.append(cur)
    return merged


def _extract_recall_terms(task: str, *, exclude_files: set[str]) -> list[str]:
    """Extract high-specificity technical literals from task (zero common prose words)."""
    if not task or not task.strip():
        return []
    excl = {strip_dot_slash(f).lower() for f in exclude_files if f}
    excl |= {Path(f).name.lower() for f in exclude_files if f}

    terms: list[str] = []
    seen: set[str] = set()

    def _add(tok: str) -> None:
        key = tok.lower()
        if not tok or key in seen or key in excl:
            return
        seen.add(key)
        terms.append(tok)

    # 1) Explicit backtick- or quote-delimited technical literals
    for m in _RECALL_BACKTICK_RE.finditer(task):
        raw = m.group(1).strip()
        if not raw:
            continue
        if (raw.startswith("[") and raw.endswith("]")) or (" " not in raw and len(raw) >= 2):
            _add(raw)
    for m in _RECALL_QUOTED_RE.finditer(task):
        raw = m.group(2).strip()
        if len(raw) >= 2 and any(ch.isalpha() for ch in raw):
            _add(raw)

    # 2) Structural technical tokens (dotfiles, dotted files/attrs, snake_case, camelCase, CLI flags, mixed alnum incl. 2-char M3/5V, caps)
    for m in _RECALL_TOKEN_RE.finditer(task):
        tok = m.group(0).rstrip(".,:;()[]{}\"'?!")
        is_2char_alnum = len(tok) == 2 and any(c.isalpha() for c in tok) and any(c.isdigit() for c in tok)
        if (len(tok) < 3 and not is_2char_alnum) or _RECALL_SKIP_UNITS_RE.match(tok):
            continue
        if tok.lower() in excl:
            continue
        is_dotfile = tok.startswith(".") and sum(c.isalpha() for c in tok) >= 2
        is_dotted = (not tok.startswith(".")) and "." in tok and bool(re.search(r"[A-Za-z]\.[A-Za-z]", tok))
        is_snake = "_" in tok and any(c.isalpha() for c in tok)
        is_camel = bool(re.search(r"[a-z][A-Z]|[A-Z]{2,}[a-z]", tok))
        is_tech_hyphen = (
            "-" in tok and not tok.startswith("-")
            and (any(c.isdigit() for c in tok) or any(c.isupper() for c in tok.split("-", 1)[1]) or (len(tok) >= 3 and tok[0].isupper() and tok[1] == "-"))
        )
        is_flag_or_tech_hyphen = (tok.startswith("--") and len(tok) >= 4) or is_tech_hyphen
        is_mixed_alnum = any(c.isalpha() for c in tok) and any(c.isdigit() for c in tok) and ("/" not in tok)
        is_caps = tok.isupper() and any(c.isalpha() for c in tok) and tok not in _RECALL_CAPS_STOP and tok.isalnum()
        if is_dotfile or is_dotted or is_snake or is_camel or is_flag_or_tech_hyphen or is_mixed_alnum or is_caps:
            _add(tok)
    return terms


def _term_pattern(term: str) -> re.Pattern[str]:
    esc = re.escape(term)
    if term.startswith("[") and term.endswith("]"):
        return re.compile(esc, re.IGNORECASE)
    if term.startswith("."):
        return re.compile(rf"(?<![A-Za-z0-9_]){esc}(?![A-Za-z0-9_])", re.IGNORECASE)
    if term.startswith("--"):
        return re.compile(rf"(?<![A-Za-z0-9_-]){esc}(?![A-Za-z0-9_-])", re.IGNORECASE)
    if term.isupper() and term.isalpha() and len(term) >= 3:
        return re.compile(rf"(?<![A-Za-z0-9]){esc}(?![A-Za-z0-9])", re.IGNORECASE)
    if len(term) >= 4 and term[-1] in "sS" and not term.lower().endswith("ss") and ("-" in term or term.isalpha()):
        stem = re.escape(term[:-1])
        return re.compile(rf"(?<![A-Za-z0-9_]){stem}s?(?![A-Za-z0-9_])", re.IGNORECASE)
    return re.compile(rf"(?<![A-Za-z0-9_]){esc}(?![A-Za-z0-9_])", re.IGNORECASE)


_RECALL_CALLSITE_RE = re.compile(r"\b(?:callers?|call[- ]?sites?|references?|usages?|every\s+occurrence)\b", re.IGNORECASE)
_RECALL_EVERY_OCC_RE = re.compile(r"\b(?:every|all)\s+occurrences?\b", re.IGNORECASE)
_CODE_EXT_SET = frozenset({".py", ".js", ".ts", ".tsx", ".jsx", ".go", ".rs", ".c", ".cc", ".cpp", ".h", ".hpp", ".java", ".sh", ".ps1"})
_MD_TABLE_SEP_RE = re.compile(r"^\s*\|?\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)+\|?\s*$")
_INI_SEC_RE = re.compile(r"^\[{1,2}([^\[\]]+)\]{1,2}\s*$")
_NUM_LINE_PFX_RE = re.compile(r"^(\d+):", re.M)


def _parent_header_line(rel: str, lines: list[str], s_ln: int) -> int | None:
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
        return (top + 1) if (top + 1 < len(lines) and _MD_TABLE_SEP_RE.match(lines[top + 1]) and (top + 1) < s_ln) else None
    if suf in {".toml", ".ini", ".cfg", ".conf"}:
        s_cur = cur.strip()
        if not s_cur or s_cur.startswith(("#", ";")) or _INI_SEC_RE.match(s_cur):
            return None
        for k in range(s_ln - 2, -1, -1):
            if (sk := lines[k].strip()) and not sk.startswith(("#", ";")) and _INI_SEC_RE.match(sk):
                return k + 1
        return None
    if suf == ".py" and (cur_ind := len(cur) - len(cur.lstrip(" \t"))) > 0 and not re.match(r"^(?:async\s+)?(?:def|class)\s+[A-Za-z_]", cur.lstrip()):
        for k in range(s_ln - 2, max(-1, s_ln - 142), -1):
            if not (sk := lines[k].lstrip(" \t")) or sk.startswith("#"):
                continue
            if (k_ind := len(lines[k]) - len(sk)) < cur_ind:
                if re.match(r"^(?:async\s+)?(?:def|class)\s+[A-Za-z_]", sk):
                    return k + 1
                if k_ind == 0:
                    return None
    return None


def _doc_or_comment_lines(rel: str, lines: list[str]) -> set[int]:
    """Identify comment and Python triple-quoted docstring lines so recall avoids prose noise."""
    suf = Path(rel).suffix.lower()
    if suf not in _CODE_EXT_SET:
        return set()
    marked: set[int] = set()
    in_delim: str | None = None
    for idx, ln in enumerate(lines, start=1):
        s = ln.lstrip()
        if in_delim is not None:
            marked.add(idx)
            if in_delim in s:
                in_delim = None
            continue
        if s.startswith(("#", "//", "/*", "*")):
            marked.add(idx)
            continue
        if suf == ".py":
            for q in ('"""', "'''"):
                if s.startswith((q, f"r{q}", f"f{q}", f"u{q}")):
                    marked.add(idx)
                    if s.count(q) % 2 == 1:
                        in_delim = q
                    break
    return marked


def _is_definition_line(line: str, term: str) -> bool:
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


def audit_task_term_recall(
    task: str,
    blocks: list[dict[str, Any]],
    *,
    indexed_files: dict[str, list[str]],
    allowed_ranges: dict[str, list[tuple[int, int]]] | None = None,
    extra_covered: dict[str, set[int]] | None = None,
    max_df: int = 8,
    max_terms: int = 6,
) -> list[dict[str, Any]]:
    """<0.5 ms deterministic check for explicit task technical terms on disk outside returned blocks/diff_blocks."""
    if not task or not task.strip() or not indexed_files:
        return []
    terms = _extract_recall_terms(task, exclude_files=set(indexed_files.keys()))
    if not terms:
        return []
    want_callsites = bool(_RECALL_CALLSITE_RE.search(task))
    want_every_occ = bool(_RECALL_EVERY_OCC_RE.search(task))

    covered: dict[str, set[int]] = {}
    for blk in blocks:
        rel = str(blk.get("file") or "")
        s_ln, e_ln = int(blk.get("start_line") or 0), int(blk.get("end_line") or 0)
        if rel:
            if s_ln >= 1 and e_ln >= s_ln:
                covered.setdefault(rel, set()).update(range(s_ln, e_ln + 1))
            for m_ln in _NUM_LINE_PFX_RE.finditer(str(blk.get("text") or "")):
                covered.setdefault(rel, set()).add(int(m_ln.group(1)))
    for rel, extra_lns in (extra_covered or {}).items():
        if rel and extra_lns:
            covered.setdefault(rel, set()).update(extra_lns)

    norm_allowed: dict[str, list[tuple[int, int]]] = {}
    for k, rngs in (allowed_ranges or {}).items():
        norm_allowed[strip_dot_slash(k).lower()] = list(rngs)
    doc_lines_by_file = {rel: _doc_or_comment_lines(rel, lns) for rel, lns in indexed_files.items()}

    missed: list[dict[str, Any]] = []
    for term in terms:
        pat = _term_pattern(term)
        per_file_hits: list[tuple[str, list[str], list[int], list[int], list[int]]] = []
        for rel, lines in indexed_files.items():
            ranges = norm_allowed.get(rel.lower())
            if ranges:
                line_nums = sorted({
                    ln_no
                    for s_r, e_r in ranges
                    for ln_no in range(max(1, s_r), min(len(lines), e_r) + 1)
                })
            else:
                line_nums = list(range(1, len(lines) + 1))

            hit_lines = [ln_no for ln_no in line_nums if pat.search(lines[ln_no - 1])]
            if not hit_lines:
                continue
            doc_set = doc_lines_by_file[rel]
            code_hits = [ln_no for ln_no in hit_lines if ln_no not in doc_set]
            eff_hits = code_hits if code_hits else hit_lines

            cov_set = covered.get(rel, set())
            cov_hits = [ln_no for ln_no in eff_hits if ln_no in cov_set]
            uncov_hits = [ln_no for ln_no in eff_hits if ln_no not in cov_set]
            per_file_hits.append((rel, lines, eff_hits, cov_hits, uncov_hits))

        # Check coverage across the full multi-file batch so a casual sibling-doc mention never false-alarms
        covered_anywhere = any(cov_hits for _, _, _, cov_hits, _ in per_file_hits)
        for rel, lines, eff_hits, cov_hits, uncov_hits in per_file_hits:
            if not uncov_hits:
                continue
            is_code_file = Path(rel).suffix.lower() in _CODE_EXT_SET
            if not covered_anywhere:
                # Rule 1: Complete miss across all files — explicit task term exists on disk, 0 hits returned
                report_lines = uncov_hits
            else:
                # Rule 2: Covered in returned blocks -> flag ONLY uncovered definitions (or call-sites on code files, or explicit every/all occurrences)
                def_misses = [ln_no for ln_no in uncov_hits if _is_definition_line(lines[ln_no - 1], term)]
                if def_misses:
                    report_lines = def_misses
                elif ((want_callsites and is_code_file) or want_every_occ) and len(eff_hits) <= max_df:
                    report_lines = uncov_hits
                else:
                    continue

            missed.append({
                "file": rel,
                "term": term,
                "lines": [f"L{n}" for n in report_lines[:4]],
                **({"more": len(report_lines) - 4} if len(report_lines) > 4 else {}),
            })
            if len(missed) >= max_terms:
                return missed
    return missed


def _resolve_indexed_entry(
    fname: str,
    by_suffix: dict[str, tuple[str, list[str]] | None],
    by_basename: dict[str, list[tuple[str, list[str]]]],
) -> tuple[str, list[str]] | None:
    f_low = strip_dot_slash(fname).lower()
    if f_low in by_suffix:
        return by_suffix[f_low]
    bn = Path(f_low).name if f_low else ""
    cands = by_basename.get(bn) or []
    return cands[0] if len(cands) == 1 else None


def build_verbatim_hunks(
    verified_result: dict[str, Any],
    *,
    source_paths: list[Path],
    repo_root: Path | None = None,
    raw_source_bytes: int = 0,
    task: str = "",
    virtual_sources: dict[str, list[str]] | None = None,
    allowed_ranges: dict[str, list[tuple[int, int]]] | None = None,
    diff_blocks: list[dict[str, Any]] | None = None, max_gap: int = 4, max_ratio: float = 0.35,
    min_budget: int = 1500, max_budget: int = 6500, chunks_failed: int = 0,
    all_parsed_json: bool = True, auto_splice_missed: bool = False,
) -> dict[str, Any]:
    """Merge verified spans, slice proportional disk-verbatim hunks, and enforce fail-closed coverage."""
    by_suffix, by_basename = _build_source_index(source_paths, repo_root, virtual_sources)
    indexed_files: dict[str, list[str]] = {}
    for cands in by_basename.values():
        for rel, lines in cands:
            indexed_files.setdefault(rel, lines)

    # Index exact numbered lines already returned verbatim inside diff_blocks (fail-closed if truncated)
    diff_covered_by_file: dict[str, set[int]] = {}
    diff_entries_by_file: dict[str, list[tuple[set[int], dict[str, Any]]]] = {}
    for db in diff_blocks or []:
        if not isinstance(db, dict):
            continue
        db_f = str(db.get("file") or "").strip()
        resolved_db = _resolve_indexed_entry(db_f, by_suffix, by_basename)
        canon_f = resolved_db[0] if resolved_db is not None else db_f
        db_lns: set[int] = set()
        for ln in str(db.get("text") or "").splitlines():
            if ":" in ln:
                pfx = ln.split(":", 1)[0].strip()
                if pfx.isdigit():
                    db_lns.add(int(pfx))
        if canon_f and db_lns:
            diff_covered_by_file.setdefault(canon_f, set()).update(db_lns)
            diff_entries_by_file.setdefault(canon_f, []).append((db_lns, db))

    eff_raw = int(raw_source_bytes)
    if eff_raw <= 0:
        eff_raw = sum(len("\n".join(lines).encode("utf-8", errors="ignore")) for lines in indexed_files.values())
    eff_min = min(max(256, int(min_budget)), max(256, int(max_budget)))
    eff_max = max(eff_min, int(max_budget))
    budget = max(eff_min, min(eff_max, int(eff_raw * max(0.05, float(max_ratio)))))

    raw_items = verified_result.get("items") if isinstance(verified_result, dict) else []
    merged_spans = merge_verified_spans(raw_items or [], max_gap=max_gap)

    # Round-robin multi-file selection so later files never starve under tight budgets (LL-17)
    per_file: dict[str, list[dict[str, Any]]] = {}
    for sp in merged_spans:
        per_file.setdefault(sp["file"], []).append(sp)
    file_order = {fk: i for i, fk in enumerate(per_file.keys())}
    ordered: list[dict[str, Any]] = []
    slot_idx = 0
    while True:
        added = False
        for fk in per_file:
            if slot_idx < len(per_file[fk]):
                ordered.append(per_file[fk][slot_idx])
                added = True
        if not added:
            break
        slot_idx += 1

    blocks: list[dict[str, Any]] = []
    overflow_items: list[dict[str, Any]] = []
    used_bytes = 0
    trimmed_any = False
    unresolvable_span = False

    def _push_overflow(rel_f: str, src_items: list[dict[str, Any]], max_q: int = 0) -> None:
        for it in src_items:
            q = str(it.get("quote") or "")
            overflow_items.append({
                "file": rel_f or str(it.get("file") or ""), "start_line": int(it["start_line"]), "end_line": int(it["end_line"]),
                "quote": q[:max_q] if max_q else q, "finding": sanitize_untrusted_label(str(it.get("finding") or ""), max_chars=120), "verified": True,
            })

    resolved_spans: list[tuple[dict[str, Any], str, int, int, list[str], str, int]] = []
    for sp in ordered:
        entry = _resolve_indexed_entry(sp["file"], by_suffix, by_basename)
        if entry is None:
            unresolvable_span = True
            _push_overflow(sp["file"], sp["source_items"])
            continue
        rel, lines = entry
        if not lines:
            continue
        s_ln = max(1, min(len(lines), int(sp["start_line"])))
        e_ln = max(s_ln, min(len(lines), int(sp["end_line"])))
        # Suppress duplicate verbatim block when 100% of its lines are already emitted verbatim inside a diff_block
        if rel in diff_entries_by_file:
            span_lns = set(range(s_ln, e_ln + 1))
            matched_db = next((db for db_lns, db in diff_entries_by_file[rel] if span_lns.issubset(db_lns)), None)
            if matched_db is not None:
                existing_lbls = list(matched_db.get("labels") or [])
                seen_l = {x.lower() for x in existing_lbls}
                for lb in sp["labels"]:
                    if lb and lb.lower() not in seen_l and len(existing_lbls) < 3:
                        seen_l.add(lb.lower())
                        existing_lbls.append(lb)
                if existing_lbls:
                    matched_db["labels"] = existing_lbls
                continue
        hdr_ln = _parent_header_line(rel, lines, s_ln)
        numbered = (
            ([f"{hdr_ln}: {lines[hdr_ln - 1]}"] if hdr_ln is not None else [])
            + [f"{ln_no}: {lines[ln_no - 1]}" for ln_no in range(s_ln, e_ln + 1)]
        )
        txt = "\n".join(numbered)
        resolved_spans.append((sp, rel, s_ln, e_ln, numbered, txt, len(txt.encode("utf-8", errors="ignore"))))

    # Fair water-filling on >=2.4KB budgets prevents one 100L+ span from starving sibling spans (R09 fix!)
    fair_caps: dict[int, int] = {}
    if budget >= 2400 and len(resolved_spans) >= 2 and sum(x[6] for x in resolved_spans) > budget:
        rem_b, rem_n = budget, len(resolved_spans)
        for idx, hb in sorted(((i, x[6]) for i, x in enumerate(resolved_spans)), key=lambda p: p[1]):
            share = max(320, rem_b // rem_n)
            alloc = min(hb, share)
            fair_caps[idx] = alloc if hb <= share else max(240, alloc - 96)
            rem_b, rem_n = max(0, rem_b - alloc), rem_n - 1

    for idx, (sp, rel, s_ln, e_ln, numbered, txt, h_bytes) in enumerate(resolved_spans):
        fair_cap = fair_caps.get(idx)
        if used_bytes + h_bytes <= budget and (fair_cap is None or h_bytes <= fair_cap):
            used_bytes += h_bytes
            blocks.append({"file": rel, "start_line": s_ln, "end_line": e_ln, "lines": f"L{s_ln}-L{e_ln}", "labels": sp["labels"], "truncated": False, "text": txt})
            continue

        rem = budget - used_bytes
        if rem >= 320 or not blocks:
            cap_b = max(320, rem) if blocks else budget
            if fair_cap is not None:
                cap_b = min(cap_b, fair_cap)
            src_lines = numbered
            if len(numbered) >= 2 and numbered[0].split(":", 1)[0].isdigit() and int(numbered[0].split(":", 1)[0]) < s_ln:
                if (len(numbered[0].encode("utf-8", errors="ignore")) + len(numbered[1].encode("utf-8", errors="ignore")) + 2) > cap_b:
                    src_lines = numbered[1:]
            def _is_md_table_row(numbered_ln: str) -> bool:
                body = numbered_ln.split(":", 1)[1].lstrip() if ":" in numbered_ln else numbered_ln.lstrip()
                return body.startswith("|") and body.count("|") >= 2

            def _has_md_table_sep(lns_seq: list[str]) -> bool:
                for cand in lns_seq[:6]:
                    body = cand.split(":", 1)[1].strip() if ":" in cand else cand.strip()
                    if body.startswith("|") and "---" in body.replace(":", "").replace(" ", ""):
                        return True
                return False

            kept: list[str] = []
            kb = 0
            line_clipped = False
            stop_idx = len(src_lines)
            for li, nl in enumerate(src_lines):
                lb = len(nl.encode("utf-8", errors="ignore")) + 1
                if kb + lb > cap_b:
                    if not kept:
                        kept.append(nl.encode("utf-8", errors="ignore")[: max(120, cap_b - 96)].decode("utf-8", errors="ignore") + " ...")
                        line_clipped = True
                    stop_idx = li
                    break
                kept.append(nl)
                kb += lb
            # B1-F4: Bounded Markdown table completion grace (<=1200 B, <=12 rows, real table separator required)
            is_table_cut = False
            if (not line_clipped) and stop_idx < len(src_lines) and kept and _is_md_table_row(kept[-1]) and _is_md_table_row(src_lines[stop_idx]) and _has_md_table_sep(kept):
                is_table_cut = True
                grace_b, grace_rows = 0, 0
                global_headroom = max(0, (budget + 1200) - (used_bytes + kb))
                eff_grace_cap = min(1200, global_headroom)
                for nl in src_lines[stop_idx:]:
                    if not _is_md_table_row(nl):
                        break
                    lb = len(nl.encode("utf-8", errors="ignore")) + 1
                    if grace_rows >= 12 or grace_b + lb > eff_grace_cap:
                        break
                    kept.append(nl)
                    kb += lb
                    grace_b += lb
                    grace_rows += 1
            last_pfx = kept[-1].split(":", 1)[0].strip() if kept else ""
            e_eff = max(s_ln, int(last_pfx)) if last_pfx.isdigit() else s_ln
            was_trimmed = (e_eff < e_ln) or line_clipped
            rem_cnt = max(0, e_ln - e_eff)
            rem_lbl = f" ({rem_cnt} table rows)" if (is_table_cut and rem_cnt > 0) else ""
            note = f"\n... [L{e_eff + 1}-L{e_ln} omitted{rem_lbl}; if needed: mode='slice' files=['{rel}#L{e_eff + 1}-L{e_ln}']]" if e_eff < e_ln else ""
            t_txt = "\n".join(kept) + note
            used_bytes += len(t_txt.encode("utf-8", errors="ignore"))
            trimmed_any = trimmed_any or was_trimmed
            blocks.append({"file": rel, "start_line": s_ln, "end_line": e_eff, "lines": f"L{s_ln}-L{e_eff}", "labels": sp["labels"], "truncated": was_trimmed, "text": t_txt})
        else:
            _push_overflow(rel, sp["source_items"], max_q=160)

    blocks.sort(key=lambda b: (file_order.get(b["file"], 9999), b["file"], int(b["start_line"])))

    # Check whether any flagged (unverified) items lie outside the delivered verbatim blocks / diff_blocks
    covered_by_file: dict[str, set[int]] = {}
    for blk in blocks:
        covered_by_file.setdefault(blk["file"], set()).update(range(int(blk["start_line"]), int(blk["end_line"]) + 1))
        for m_ln in _NUM_LINE_PFX_RE.finditer(str(blk.get("text") or "")):
            covered_by_file.setdefault(blk["file"], set()).add(int(m_ln.group(1)))
    for df_rel, df_lns in diff_covered_by_file.items():
        covered_by_file.setdefault(df_rel, set()).update(df_lns)

    missed_terms = audit_task_term_recall(task, blocks, indexed_files=indexed_files, allowed_ranges=allowed_ranges, extra_covered=diff_covered_by_file or None) if task and task.strip() else []
    if auto_splice_missed and missed_terms:
        spliced_any, splice_used, spliced_lns = False, 0, 0
        splice_cap, max_tot_b = min(1400, max(350, int(eff_max * 0.25))), (eff_max + 600 if eff_max >= 4000 else eff_max)
        for mt in missed_terms:
            rel_m, lines_m = str(mt.get("file") or ""), indexed_files.get(str(mt.get("file") or ""))
            if not lines_m:
                continue
            cov_m = covered_by_file.setdefault(rel_m, set())
            for ltag in (mt.get("lines") or [])[:2]:
                if spliced_lns >= 8 or not (isinstance(ltag, str) and ltag.startswith("L") and ltag[1:].isdigit()):
                    continue
                ln_no = int(ltag[1:])
                if ln_no < 1 or ln_no > len(lines_m) or ln_no in cov_m:
                    continue
                hdr_m = _parent_header_line(rel_m, lines_m, ln_no)
                s_txt = "\n".join(([f"{hdr_m}: {lines_m[hdr_m - 1]}"] if (hdr_m and hdr_m not in cov_m) else []) + [f"{ln_no}: {lines_m[ln_no - 1]}"])
                sb = len(s_txt.encode("utf-8", errors="ignore"))
                if splice_used + sb > splice_cap or used_bytes + sb > max_tot_b:
                    continue
                blocks.append({"file": rel_m, "start_line": ln_no, "end_line": ln_no, "lines": f"L{ln_no}-L{ln_no}", "labels": [f"auto-spliced: {mt.get('term', '')}"], "truncated": False, "text": s_txt})
                cov_m.update({ln_no, hdr_m} if hdr_m else {ln_no})
                splice_used += sb; used_bytes += sb; spliced_lns += 1; spliced_any = True
        if spliced_any:
            blocks.sort(key=lambda b: (file_order.get(b["file"], 9999), b["file"], int(b["start_line"])))
            missed_terms = audit_task_term_recall(task, blocks, indexed_files=indexed_files, allowed_ranges=allowed_ranges, extra_covered=diff_covered_by_file or None)

    # 0-GPU same-file referenced symbol auto-attachment (eliminates follow-up extract round-trips for constants/errors)
    if auto_splice_missed and blocks and not (chunks_failed > 0 or not all_parsed_json):
        ref_max_tot = eff_max + 600 if eff_max >= 4000 else eff_max
        ref_used, ref_cnt, ref_added = 0, 0, False
        by_f_txt: dict[str, str] = {}
        for blk in blocks:
            f_rel = str(blk.get("file") or "")
            if f_rel.endswith(".py"):
                by_f_txt[f_rel] = by_f_txt.get(f_rel, "") + "\n" + str(blk.get("text") or "")
        for f_rel, f_txt in by_f_txt.items():
            lines_f = indexed_files.get(f_rel)
            if not lines_f or ref_cnt >= 4:
                continue
            cov_f = covered_by_file.setdefault(f_rel, set())
            refs = set(re.findall(r"\b(?:[A-Z][A-Z0-9_]{2,}|[A-Z][A-Za-z0-9]*(?:Error|Exception))\b", f_txt))
            if not refs:
                continue
            for ln_idx, ln_s in enumerate(lines_f, start=1):
                if ref_cnt >= 4 or ln_idx in cov_f:
                    continue
                m_def = re.match(r"^(?:([A-Z][A-Z0-9_]{2,})\s*(?::[^=]+)?=|class\s+([A-Z][A-Za-z0-9]*(?:Error|Exception))\b)", ln_s)
                if not m_def:
                    continue
                sym = m_def.group(1) or m_def.group(2)
                if sym not in refs:
                    continue
                refs.discard(sym)
                end_idx = ln_idx
                if ln_s.startswith("class "):
                    while end_idx < len(lines_f) and end_idx < ln_idx + 3 and (lines_f[end_idx].startswith((" ", "\t")) or not lines_f[end_idx].strip()):
                        end_idx += 1
                    while end_idx > ln_idx and not lines_f[end_idx - 1].strip():
                        end_idx -= 1
                s_txt = "\n".join(f"{k}: {lines_f[k - 1]}" for k in range(ln_idx, end_idx + 1))
                sb = len(s_txt.encode("utf-8", errors="ignore"))
                if ref_used + sb > 700 or used_bytes + sb > ref_max_tot:
                    continue
                blocks.append({"file": f_rel, "start_line": ln_idx, "end_line": end_idx, "lines": f"L{ln_idx}-L{end_idx}", "labels": [f"auto-ref: {sym}"], "truncated": False, "text": s_txt})
                cov_f.update(range(ln_idx, end_idx + 1))
                ref_used += sb; used_bytes += sb; ref_cnt += 1; ref_added = True
        if ref_added:
            blocks.sort(key=lambda b: (file_order.get(b["file"], 9999), b["file"], int(b["start_line"])))

    uncovered_flagged = 0
    for it in raw_items or []:
        if not isinstance(it, dict) or it.get("verified"):
            continue
        try:
            fs, fe = int(it.get("start_line") or 0), int(it.get("end_line") or 0)
        except (TypeError, ValueError):
            fs, fe = 0, 0
        cov_s = covered_by_file.get(str(it.get("file") or ""))
        if not cov_s or fs < 1 or fe < fs or not all(ln in cov_s for ln in range(fs, fe + 1)):
            uncovered_flagged += 1

    unrepresented_files = (
        sorted(rel for rel, lns in indexed_files.items() if any(ln.strip() for ln in lns) and not covered_by_file.get(rel))
        if len(indexed_files) > 1
        else []
    )
    partial_reasons = [
        lbl for cond, lbl in (
            (int(chunks_failed) > 0, "chunks_failed"),
            (not all_parsed_json, "unparsed_model_output"), (uncovered_flagged > 0, "uncovered_flagged_items"),
            (trimmed_any, "budget_trimmed"), (bool(overflow_items), "budget_overflow"),
            (unresolvable_span, "unresolvable_span"), (bool(missed_terms), "missed_task_terms"),
            (bool(unrepresented_files), "unrepresented_files"),
        ) if cond
    ]
    return {
        "provenance": "disk_verbatim", "coverage": "partial" if partial_reasons else "complete",
        "partial_reasons": partial_reasons, "budget_bytes": budget, "used_bytes": used_bytes,
        "blocks": blocks, "items": overflow_items[:8],
        **({"overflow_more": len(overflow_items) - 8} if len(overflow_items) > 8 else {}),
        **({"unrepresented_files": unrepresented_files} if unrepresented_files else {}),
        "missed_task_terms": missed_terms, "uncovered_flagged_count": uncovered_flagged,
    }


def extract_fenced_code(raw_text: str) -> str:
    """Extract outermost fenced block (safe for nested ``` inside Markdown) or strip unclosed fence."""
    text = (raw_text or "").strip()
    m_open = re.search(r"(?m)^(`{3,})[a-zA-Z0-9_+-]*[ \t]*\r?\n", text)
    if m_open:
        pre, ticks, body = text[:m_open.start()].strip(), m_open.group(1), text[m_open.end():]
        closes = list(re.finditer(rf"(?m)^[ \t]*{re.escape(ticks)}[ \t]*$", body))
        post = body[closes[-1].end():].strip() if closes else ""
        if (pre and re.search(r"(?m)^(?:#{1,6}\s|---\s*$|[-*]\s|\d+\.\s|\|\s)", pre)) or (post and re.search(r"(?m)^(?:#{1,6}\s|---\s*$|[-*]\s|\d+\.\s|\|\s)", post)):
            return text + "\n"
        if closes:
            return body[:closes[-1].start()].strip() + "\n"
        return re.sub(rf"\r?\n?{re.escape(ticks)}\s*$", "", body).strip() + "\n"
    m = FENCED_BLOCK_RE.search(text)
    return (m.group(1) if m else text).strip() + "\n"


def _build_allowlisted_smoke_cmd(staged_path: Path, smoke_cmd: list[str] | str) -> tuple[list[str] | None, str | None]:
    """Allowlist smoke execution strictly to Python running staged_path or -m unittest/pytest."""
    if staged_path.suffix.lower() != ".py":
        return None, "[SMOKE_REJECTED] Only Python (.py) staged artifacts may run smoke_cmd."
    try:
        args = split_cmd_tokens(smoke_cmd) if isinstance(smoke_cmd, str) else [str(a) for a in smoke_cmd]
    except ValueError as exc:
        return None, f"[SMOKE_REJECTED] Invalid smoke_cmd syntax: {exc}"
    if not args:
        return [sys.executable, "-B", str(staged_path)], None

    bin_name = Path(args[0].replace("\\", "/")).name.lower()
    if bin_name in ALLOWED_PYTHON_BINS:
        args = args[1:]
        if bin_name in {"py", "py.exe"} and args and _PY_LAUNCHER_VER_RE.match(args[0]):
            args = args[1:]
        while args and args[0] in {"-B", "-u", "-I"}:
            args = args[1:]
    if not args:
        return [sys.executable, "-B", str(staged_path)], None

    if args[0] == "-m":
        if len(args) < 2 or args[1] not in ALLOWED_SMOKE_MODULES:
            mod = args[1] if len(args) >= 2 else ""
            return None, f"[SMOKE_REJECTED] Disallowed python -m module {mod!r} (allowed: unittest, pytest)."
        mod_name = args[1]
        is_disc = mod_name == "unittest" and "discover" in args[2:]
        extra: list[str] = []
        take_val = False
        for a in args[2:]:
            if take_val:
                extra.append(a)
                take_val = False
                continue
            if is_disc:
                if a in {"-k"}:
                    extra.append(a)
                    take_val = True
                elif a in {"-v", "--verbose", "-f", "--failfast", "-c", "--catch", "-b", "--buffer", "-q", "--quiet", "--locals"} or a.startswith("-k="):
                    extra.append(a)
                continue
            tok = a.replace("{file}", staged_path.name)
            if mod_name == "pytest" and "::" in tok and Path(tok.split("::", 1)[0].replace("\\", "/")).name == staged_path.name:
                tok = f"{staged_path.name}::{tok.split('::', 1)[1]}"
            elif Path(tok.replace("\\", "/")).name == staged_path.name or (mod_name == "unittest" and tok.endswith(f".{staged_path.stem}")):
                tok = staged_path.name
            extra.append(tok)
        has_target = any(x in {staged_path.name, str(staged_path)} or x.startswith((f"{staged_path.stem}.", f"{staged_path.name}::")) for x in extra)
        if not has_target:
            extra.append(staged_path.name)
        return [sys.executable, "-B", "-m", mod_name, *extra], None

    if args[0] in {"-c", "-e"}:
        return None, "[SMOKE_REJECTED] Inline code flags (-c/-e) are forbidden in smoke_cmd."
    if args[0] in {"{file}", str(staged_path), staged_path.name} or Path(args[0].replace("\\", "/")).name == staged_path.name:
        return [sys.executable, "-B", str(staged_path), *[a.replace("{file}", str(staged_path)) for a in args[1:]]], None
    if args[0].startswith("-"):
        return [sys.executable, "-B", str(staged_path), *args], None
    return None, f"[SMOKE_REJECTED] Arbitrary executable {args[0]!r} is forbidden in smoke_cmd."


def _scrubbed_smoke_env(stage_dir: Path, repo_root: Path | None) -> dict[str, str]:
    """Build a secret-free minimal environment for executing Python checks/smoke commands."""
    sd = str(stage_dir)
    env: dict[str, str] = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": sd, "USERPROFILE": sd, "TMPDIR": sd, "TEMP": sd, "TMP": sd,
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    for k in ("LANG", "LC_ALL", "SYSTEMROOT", "COMSPEC", "PATHEXT", "WINDIR"):
        if os.environ.get(k):
            env[k] = os.environ[k]
    if repo_root is not None and repo_root.is_dir():
        env["PYTHONPATH"] = str(repo_root)
        env["APPRENTICE_REPO_ROOT"] = str(repo_root)
    return env


def _smoke_rlimits(timeout_s: float) -> Any:
    """Return a POSIX preexec_fn applying CPU bounds, or None on Windows."""
    if os.name != "posix":
        return None
    cpu_lim = max(5, int(timeout_s) + 5)

    def _apply() -> None:
        try:
            import resource
            resource.setrlimit(resource.RLIMIT_CPU, (cpu_lim, cpu_lim))
        except (ImportError, OSError, ValueError):
            pass

    return _apply


_SMOKE_MIRROR_MAX_FILE_BYTES = 2 * 1024 * 1024
_SMOKE_MIRROR_MAX_TOTAL_BYTES = 16 * 1024 * 1024


def _get_win_create_junction() -> Any:
    """Return CPython's Windows _winapi.CreateJunction if available, else None."""
    try:
        import _winapi  # type: ignore[import-not-found]
        return getattr(_winapi, "CreateJunction", None)
    except ImportError:
        return None


def _unlink_smoke_junctions(junctions: list[Path]) -> None:
    """Remove any created Windows directory junctions prior to TemporaryDirectory teardown."""
    for j in reversed(junctions):
        try:
            os.rmdir(j)
        except OSError:
            try:
                j.unlink()
            except OSError:
                pass
    junctions.clear()


_BWRAP_OK_CACHE: bool | None = None


def _bwrap_ro_available() -> bool:
    """Probe Linux bwrap kernel RO-bind availability once (cached; safe under nested sandboxes)."""
    global _BWRAP_OK_CACHE
    if _BWRAP_OK_CACHE is not None:
        return _BWRAP_OK_CACHE
    bw = shutil.which("bwrap") if os.name == "posix" else None
    try:
        _BWRAP_OK_CACHE = bool(bw and subprocess.run([bw, "--ro-bind", "/", "/", "--", "/bin/true"], capture_output=True, timeout=3, check=False, **subprocess_isolation_kwargs()).returncode == 0)
    except (OSError, subprocess.TimeoutExpired):
        _BWRAP_OK_CACHE = False
    return _BWRAP_OK_CACHE


def _copy_ro_file(src: Path, dst: Path) -> None:
    shutil.copy2(src, dst)
    try:
        os.chmod(dst, 0o444)
    except OSError:
        pass


def _populate_smoke_mirror(
    repo_root: Path,
    mroot: Path,
    target_rel: str,
    staged_path: Path,
    *,
    cleanup_junctions: list[Path] | None = None,
    readonly_copy: bool = False,
) -> Path | None:
    """Build an ephemeral repo mirror at staged_path's real relative depth (never exposes .git/secrets/escapes)."""
    raw = Path(target_rel)
    repo_res = repo_root.resolve(strict=False)
    try:
        rel = raw.resolve(strict=False).relative_to(repo_res) if raw.is_absolute() else raw
    except ValueError:
        return None
    if rel.is_absolute() or not rel.parts or ".." in rel.parts or any(p.lower() == ".git" for p in rel.parts) or rel.name != staged_path.name:
        return None
    local_junctions: list[Path] = []
    symlink_ok = True
    copied_bytes = 0
    try:
        cur_src, cur_dst = repo_res, mroot
        for i, part in enumerate(rel.parts):
            if cur_src.is_dir():
                for idx, ent in enumerate(cur_src.iterdir()):
                    if idx >= 512:
                        break
                    if ent.name == part or ent.name.lower() == ".git" or inspect_path_security(ent) is not None:
                        continue
                    if not is_path_within(ent.resolve(strict=False), repo_res):
                        continue
                    dst_ent = cur_dst / ent.name
                    if readonly_copy:
                        if ent.is_file() and not ent.is_symlink():
                            sz = ent.stat().st_size
                            if sz <= _SMOKE_MIRROR_MAX_FILE_BYTES and copied_bytes + sz <= _SMOKE_MIRROR_MAX_TOTAL_BYTES:
                                _copy_ro_file(ent, dst_ent); copied_bytes += sz
                            continue
                        if ent.is_dir() and not ent.is_symlink():
                            def _copy_ro(sd: Path, dd: Path) -> None:
                                nonlocal copied_bytes
                                dd.mkdir(parents=True, exist_ok=True)
                                for ci, ch in enumerate(sd.iterdir()):
                                    if ci >= 512 or ch.is_symlink() or ch.name in {".git", "__pycache__", ".pytest_cache"} or inspect_path_security(ch) is not None or not is_path_within(ch.resolve(strict=False), repo_res):
                                        continue
                                    tc = dd / ch.name
                                    if ch.is_dir():
                                        _copy_ro(ch, tc)
                                    elif ch.is_file() and (csz := ch.stat().st_size) <= _SMOKE_MIRROR_MAX_FILE_BYTES and copied_bytes + csz <= _SMOKE_MIRROR_MAX_TOTAL_BYTES:
                                        _copy_ro_file(ch, tc); copied_bytes += csz
                            _copy_ro(ent, dst_ent)
                            continue
                    if symlink_ok:
                        try:
                            os.symlink(ent, dst_ent, target_is_directory=ent.is_dir())
                            continue
                        except OSError as exc:
                            if getattr(exc, "winerror", None) != 1314:
                                raise
                            symlink_ok = False
                    if ent.is_dir():
                        create_junction = _get_win_create_junction()
                        if create_junction is None:
                            raise OSError("Windows CreateJunction fallback unavailable")
                        create_junction(str(ent), str(dst_ent))
                        local_junctions.append(dst_ent)
                        if cleanup_junctions is not None:
                            cleanup_junctions.append(dst_ent)
                    elif ent.is_file():
                        sz = ent.stat().st_size
                        if sz <= _SMOKE_MIRROR_MAX_FILE_BYTES and copied_bytes + sz <= _SMOKE_MIRROR_MAX_TOTAL_BYTES:
                            shutil.copy2(ent, dst_ent)
                            copied_bytes += sz
            if i < len(rel.parts) - 1:
                cur_src, cur_dst = cur_src / part, cur_dst / part
                cur_dst.mkdir(parents=True, exist_ok=True)
        dst = cur_dst / rel.name
        dst.write_bytes(staged_path.read_bytes())
        return dst
    except OSError:
        _unlink_smoke_junctions(local_junctions)
        if cleanup_junctions is not None:
            cleanup_junctions.clear()
        return None


def _check_text_syntax(text: str, suffix: str, filename: str) -> tuple[int | None, str] | None:
    """Return (lineno, error_msg) if `.py` or `.json` text fails deterministic syntax parsing, else None."""
    if suffix == ".py":
        try:
            ast.parse(text, filename=filename)
        except SyntaxError as exc:
            return exc.lineno, str(exc.msg)
    elif suffix == ".json":
        try:
            json.loads(text)
        except json.JSONDecodeError as exc:
            return exc.lineno, str(exc.msg)
    return None


def validate_staged_file(
    staged_path: Path, *, smoke_cmd: list[str] | str | None = None, repo_root: Path | None = None,
    target_rel: str | None = None, timeout_s: float = 20.0,
) -> dict[str, Any]:
    """Run deterministic syntax validation + allowlisted, env-scrubbed smoke check on a staged artifact."""
    result: dict[str, Any] = {"syntax_ok": True, "syntax_error": None, "smoke": None}
    suffix = staged_path.suffix.lower()

    if suffix in {".py", ".json"}:
        if (err := _check_text_syntax(staged_path.read_text(encoding="utf-8"), suffix, str(staged_path))) is not None:
            ln, msg = err
            return {**result, "syntax_ok": False, "syntax_error": f"Line {ln}: {msg}" if suffix == ".py" else f"{msg}: line {ln}"}
    elif suffix == ".md":
        md_txt = staged_path.read_text(encoding="utf-8", errors="replace")
        if not md_txt.strip():
            return {**result, "syntax_ok": False, "syntax_error": "Empty markdown draft"}
        if len(re.findall(r"(?m)^[ \t]*```", md_txt)) % 2 == 1:
            return {**result, "syntax_ok": False, "syntax_error": "Unclosed markdown code fence (possible truncation)"}

    if smoke_cmd:
        with ExitStack() as stack:
            exec_path, mirror_root = staged_path, None
            if target_rel and repo_root is not None and repo_root.is_dir():
                try:
                    td = Path(stack.enter_context(tempfile.TemporaryDirectory(dir=staged_path.parent, prefix=".smoke_")))
                    smoke_junctions: list[Path] = []
                    stack.callback(_unlink_smoke_junctions, smoke_junctions)
                    use_bwrap = _bwrap_ro_available()
                    if (mir := _populate_smoke_mirror(repo_root, td, target_rel, staged_path, cleanup_junctions=smoke_junctions, readonly_copy=(not use_bwrap))) is not None:
                        exec_path, mirror_root = mir, td
                except OSError:
                    pass
            cmd, reject_reason = _build_allowlisted_smoke_cmd(exec_path, smoke_cmd)
            if reject_reason or not cmd:
                result["smoke"] = {"ran": False, "ok": False, "returncode": -1, "elapsed_s": 0.0, "stdout": "", "stderr": reject_reason or "[SMOKE_REJECTED] Disallowed smoke_cmd."}
                return result
            env = _scrubbed_smoke_env(staged_path.parent, repo_root)
            if mirror_root is not None:
                env["PYTHONPATH"] = f"{mirror_root}{os.pathsep}{env.get('PYTHONPATH', '')}".rstrip(os.pathsep)
            is_mod_cmd = len(cmd) >= 3 and cmd[2] == "-m"
            base_root = mirror_root or repo_root
            run_cwd = exec_path.parent if (is_mod_cmd or base_root is None or not base_root.is_dir()) else base_root
            t0 = time.perf_counter()
            try:
                eff_cmd = list(cmd)
                if _bwrap_ro_available() and base_root is not None and base_root.is_dir():
                    sp_dir, rb_dir = str(staged_path.parent.resolve()), (str(repo_root.resolve()) if (repo_root is not None and repo_root.is_dir()) else None)
                    bw = [shutil.which("bwrap") or "bwrap", "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc", "--tmpfs", "/tmp", "--bind", sp_dir, sp_dir, "--unshare-net"]
                    eff_cmd = bw + (["--ro-bind", rb_dir, rb_dir] if (rb_dir and rb_dir != sp_dir) else []) + ["--", *cmd]
                proc = subprocess.run(eff_cmd, cwd=safe_subprocess_cwd(run_cwd), env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout_s, check=False, preexec_fn=_smoke_rlimits(timeout_s), **subprocess_isolation_kwargs())
                vacuous_zero = bool(("unittest" in cmd) and re.search(r"\bRan 0 tests\b", f"{proc.stdout}\n{proc.stderr}"))
                err_txt = redact_secrets(proc.stderr.strip())[-1200:]
                if vacuous_zero and "[VACUOUS_TEST]" not in err_txt:
                    err_txt = (err_txt + "\n[VACUOUS_TEST] unittest ran 0 tests; define unittest.TestCase test_* methods.").strip()[-1200:]
                result["smoke"] = {"ran": True, "ok": (proc.returncode == 0) and not vacuous_zero, "returncode": proc.returncode, "elapsed_s": round(time.perf_counter() - t0, 3), "stdout": redact_secrets(proc.stdout.strip())[-1200:], "stderr": err_txt}
            except (subprocess.TimeoutExpired, OSError) as exc:
                is_to = isinstance(exc, subprocess.TimeoutExpired)
                result["smoke"] = {"ran": True, "ok": False, "returncode": -1, "elapsed_s": timeout_s if is_to else round(time.perf_counter() - t0, 3), "stderr": f"Smoke command timed out after {timeout_s}s." if is_to else f"Smoke command failed: {redact_secrets(str(exc))}"}
    return result


def run_deterministic_review_checks(
    repo_root: Path,
    target_files: list[Path],
) -> dict[str, Any]:
    """Run portable sub-second CPU checks (Python AST, JSON syntax, and secret literal scan)."""
    t0 = time.perf_counter()
    py_errors: list[dict[str, Any]] = []
    json_errors: list[dict[str, Any]] = []
    secret_hits: list[dict[str, Any]] = []

    max_scan_bytes = env_int("APPRENTICE_MAX_FILE_BYTES", 4 * 1024 * 1024, minimum=65536)
    checked_cnt = 0
    for fp in target_files:
        if not fp.is_file():
            continue
        enc = detect_text_encoding(fp)
        if enc is None:
            continue
        try:
            if fp.stat().st_size > max_scan_bytes:
                continue
            text = fp.read_text(encoding=enc, errors="replace")
        except OSError:
            continue
        checked_cnt += 1
        rel = fp.resolve(strict=False).relative_to(repo_root.resolve(strict=False)).as_posix() if is_path_within(fp, repo_root) else fp.name

        suf = fp.suffix.lower()
        if suf in {".py", ".json"} and (err := _check_text_syntax(text, suf, rel)) is not None:
            (py_errors if suf == ".py" else json_errors).append({"file": rel, "line": err[0], "error": err[1]})

        for ln_no, ln in enumerate(text.splitlines(), start=1):
            if SECRET_PATTERN_RE.search(ln):
                secret_hits.append({"file": rel, "line": ln_no, "type": "POTENTIAL_SECRET_LITERAL"})

    cpu_ok = not py_errors and not json_errors and not secret_hits
    return {
        "ok": cpu_ok,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "checked_files": checked_cnt,
        "py_syntax_errors": py_errors,
        "json_errors": json_errors,
        "secret_hits": secret_hits,
    }


_WIRE_KEEP_METRIC_KEYS = frozenset({"elapsed_s", "net_tokens_saved", "cached"})
_MIRROR_ITEM_RE = re.compile(
    r"^(?:[^#]+#)?L\d+(?:-\d+)?: \[(?:func|method|class|const|def|literal_hit|table|alert:[A-Z]+|matched_lines)\] "
)
_WIRE_SKIPPED_SAMPLE_CAP = 5
_SMOKE_UT_RAN_RE = re.compile(r"Ran\s+\d+\s+tests?\s+in\s+[\d.]+s")
_SMOKE_UT_OK_RE = re.compile(r"(?m)^OK(?:\s*\([^)\n]{1,40}\))?$")
_SMOKE_PYTEST_RE = re.compile(r"\b\d+\s+(?:passed|failed|skipped)\b[^\n=]*")


def _compact_smoke_summary(smoke: dict[str, Any]) -> str:
    """Extract a redacted 1-line pass receipt (<=120 chars) from smoke stdout/stderr."""
    comb = "\n".join(p for p in (str(smoke.get("stderr") or ""), str(smoke.get("stdout") or "")) if p).strip()
    if m_ut := _SMOKE_UT_RAN_RE.search(comb):
        m_ok = _SMOKE_UT_OK_RE.search(comb)
        return redact_secrets(f"{m_ut.group(0)} {m_ok.group(0).strip()}" if m_ok else m_ut.group(0))[:120]
    if m_pt := _SMOKE_PYTEST_RE.search(comb):
        return redact_secrets(m_pt.group(0).strip("= "))[:120]
    for ln in reversed(comb.splitlines()):
        if (t := ln.strip()) and not set(t) <= {"-", "=", "."}:
            return redact_secrets(t)[:120]
    return ""


def _compact_skipped_entry(item: Any) -> Any:
    """Format a skipped-file metadata dict as a concise wire string preserving path, reason, and line count."""
    if not isinstance(item, dict):
        return item
    fname = str(item.get("file") or "")
    reason = str(item.get("reason") or "skipped").removeprefix("non_code_diff:")
    chg = int(item.get("changed_lines") or 0)
    return f"{fname} ({reason}, {chg}L)" if chg > 0 else f"{fname} ({reason})"


def slim_wire_dict(obj: Any) -> Any:
    """Lossless MCP wire slimmer: removes boilerplate/tautologies while preserving all verbatim blocks, diffs, errors & fallbacks."""
    if not isinstance(obj, dict):
        return obj
    out = dict(obj)
    orig_prov = out.get("provenance")
    is_clean_ok = out.get("status") == "ok"

    if isinstance(out.get("metrics"), dict):
        m = {k: v for k, v in out["metrics"].items() if k in _WIRE_KEEP_METRIC_KEYS}
        if float(out["metrics"].get("gpu_elapsed_s") or 0.0) > 0.0:
            m["gpu_elapsed_s"] = out["metrics"]["gpu_elapsed_s"]
        out["metrics"] = m

    if isinstance(out.get("grounding"), dict):
        grd = out["grounding"]
        flag_c = int(grd.get("flagged_count") or 0)
        if out.get("tier") == "0-GPU" and orig_prov in {"disk_verbatim", "structural_ast"} and flag_c == 0:
            out.pop("grounding", None)
        elif flag_c == 0:
            out["grounding"] = {k: v for k, v in grd.items() if k not in {"flagged_count", "verify_ms"}}

    top_f = out.get("file")
    if isinstance(out.get("blocks"), list) and out["blocks"]:
        if isinstance(out.get("items"), list) and out["items"]:
            kept_items = [x for x in out["items"] if not (isinstance(x, str) and _MIRROR_ITEM_RE.match(x))]
            if kept_items:
                out["items"] = kept_items
            else:
                out.pop("items", None)
        slim_blocks = []
        for b in out["blocks"]:
            if not isinstance(b, dict):
                slim_blocks.append(b)
                continue
            has_lines = bool(b.get("lines"))
            slim_blocks.append({
                k: v for k, v in b.items()
                if not (top_f and k == "file" and v == top_f)
                and not (has_lines and k in {"start_line", "end_line"})
                and not (k == "truncated" and v is False)
            })
        out["blocks"] = slim_blocks

    if isinstance(out.get("diff_blocks"), list) and out["diff_blocks"]:
        slim_diffs = []
        for db in out["diff_blocks"]:
            if not isinstance(db, dict):
                slim_diffs.append(db)
                continue
            slim_diffs.append({
                k: v for k, v in db.items()
                if not (top_f and k == "file" and v == top_f)
                and not (k == "truncated" and v is False)
            })
        out["diff_blocks"] = slim_diffs
        if out.get("blocks") == []:
            out.pop("blocks", None)

    if isinstance(out.get("slices"), list) and top_f:
        out["slices"] = [{k: v for k, v in s.items() if not (k == "file" and v == top_f)} if isinstance(s, dict) else s for s in out["slices"]]

    has_verbatim = bool(out.get("blocks") or out.get("diff_blocks") or out.get("slices"))
    if is_clean_ok:
        if out.get("mode") == "answer" and (out.get("blocks") or out.get("diff_blocks")):
            out.pop("summary", None)
        if out.get("coverage") == "complete":
            out.pop("coverage", None)
        if orig_prov == "disk_verbatim" and has_verbatim:
            out.pop("provenance", None)
        if "fallback_from" not in out:
            out.pop("routed_from", None)
            out.pop("route_reason", None)
        if isinstance(out.get("validation"), dict):
            val = dict(out["validation"])
            if val.get("syntax_error") is None:
                val.pop("syntax_error", None)
            if val.get("smoke") is None:
                val.pop("smoke", None)
            elif isinstance(val.get("smoke"), dict) and val["smoke"].get("ok") is True:
                s_sum = _compact_smoke_summary(val["smoke"])
                val["smoke"] = {"ok": True, "elapsed_s": val["smoke"].get("elapsed_s", 0.0), **({"summary": s_sum} if s_sum else {})}
            out["validation"] = val
            if out.get("healed") is False:
                out.pop("healed", None)
            if out.get("written_path"):
                out.pop("staged_path", None)

    gpu_rev_st = out["gpu_review"].get("status") if isinstance(out.get("gpu_review"), dict) else None
    if isinstance(out.get("cpu_checks"), dict):
        cc = dict(out["cpu_checks"])
        if cc.get("ok") is True:
            stripped = False
            for empty_k in ("py_syntax_errors", "json_errors", "secret_hits"):
                if cc.get(empty_k) == []:
                    cc.pop(empty_k, None); stripped = True
            if stripped:
                cc["passed"] = "ast,json,secrets"
        if gpu_rev_st in {"ok", "skipped"} and isinstance(cc.get("git_diff"), dict):
            cc["git_diff"] = {k: v for k, v in cc["git_diff"].items() if k not in {"sections", "truncated"}}
        out["cpu_checks"] = cc

    if isinstance(out.get("gpu_review"), dict):
        gr = dict(out["gpu_review"])
        if gr.get("dropped_out_of_hunk") == 0:
            gr.pop("dropped_out_of_hunk", None)
        if (
            gr.get("status") == "ok"
            and isinstance(gr.get("file_results"), list)
            and all(isinstance(fr, dict) and fr.get("status") == "ok" for fr in gr["file_results"])
        ):
            gr.pop("file_results", None)
        if isinstance(gr.get("findings"), list):
            slim_findings = []
            for f in gr["findings"]:
                if not isinstance(f, dict):
                    slim_findings.append(f)
                    continue
                slim_findings.append({
                    k: v for k, v in f.items()
                    if not (k == "verified" and v is True)
                    and not (k == "verify_note" and v in {"", "EXACT_ANCHOR_AND_QUOTE"})
                })
            gr["findings"] = slim_findings
        if isinstance(gr.get("skipped_files"), list) and gr["skipped_files"]:
            sk_raw = gr["skipped_files"]
            if isinstance(gr.get("skipped_summary"), dict) and len(sk_raw) > _WIRE_SKIPPED_SAMPLE_CAP:
                total_sk = len(sk_raw) + int(gr.get("skipped_files_more") or 0)
                gr["skipped_files"] = [_compact_skipped_entry(x) for x in sk_raw[:_WIRE_SKIPPED_SAMPLE_CAP]]
                gr["skipped_files_more"] = max(0, total_sk - _WIRE_SKIPPED_SAMPLE_CAP)
            else:
                gr["skipped_files"] = [_compact_skipped_entry(x) for x in sk_raw]
        out["gpu_review"] = gr

    if isinstance(out.get("results"), list):
        parent_wave, parent_tier, parent_model = out.get("wave"), out.get("tier"), out.get("model_id")
        is_tasks = out.get("mode") == "tasks"
        slim_res = []
        for it in out["results"]:
            sub = slim_wire_dict(it)
            if is_tasks and isinstance(sub, dict):
                if parent_wave is not None and sub.get("wave") == parent_wave:
                    sub.pop("wave", None)
                if parent_tier is not None and sub.get("tier") == parent_tier:
                    sub.pop("tier", None)
                if parent_model is not None and sub.get("model_id") == parent_model:
                    sub.pop("model_id", None)
                if sub.get("status") == "ok":
                    if is_clean_ok:
                        sub.pop("status", None)
                    sub.pop("metrics", None)
                    sub_g = sub.get("grounding")
                    if isinstance(sub_g, dict) and int(sub_g.get("flagged_count") or 0) == 0:
                        sub.pop("grounding", None)
            slim_res.append(sub)
        out["results"] = slim_res
    elif isinstance(out.get("results"), dict):
        out["results"] = {k: slim_wire_dict(v) for k, v in out["results"].items()}
    return out


def measure_slim_wire_bytes(resp_wire_obj: dict[str, Any]) -> int:
    """Measure canonical post-slim JSON wire payload bytes (+130 B MCP envelope overhead)."""
    slim_obj = slim_wire_dict(resp_wire_obj)
    return len(json.dumps(slim_obj, separators=(",", ":"), ensure_ascii=False).encode("utf-8")) + 130


def compute_quota_metrics(raw_bytes: int, resp_wire_obj: dict[str, Any]) -> dict[str, Any]:
    """Compute honest post-slim wire byte & net token savings metrics (shared across read & review)."""
    native_base = int(raw_bytes / 3.5) + 45 if raw_bytes > 0 else 0
    wire_bytes = measure_slim_wire_bytes(resp_wire_obj)
    net_tok = (native_base - (math.ceil(wire_bytes / 3.4) + 40)) if native_base > 0 else 0
    return {
        "native_baseline_tokens": native_base, "wire_bytes": wire_bytes, "net_tokens_saved": net_tok,
        "weighted_tokens_saved": net_tok, "net_savings_pct": round(100.0 * net_tok / native_base, 1) if native_base > 0 else None,
    }
