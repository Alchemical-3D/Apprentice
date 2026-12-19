"""Deterministic source grounding, task-term recall, and verbatim hunk extraction.

Wire budgeting lives in `wire_budget.py`, draft staging/smoke validation lives in
`draft_validation.py`, and deterministic syntax/secret/validator checks live in
`validators.py` (re-exported cleanly here for backwards compatibility).
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import time
from pathlib import Path
from typing import Any

from ._fs_io import is_path_within, strip_dot_slash
from ._proc_utils import split_cmd_tokens
from ._syntax_patterns import (
    INI_SEC_RE as _INI_SEC_RE,
    MD_TABLE_SEP_RE as _MD_TABLE_SEP_RE,
    NUM_LINE_PFX_RE as _NUM_LINE_PFX_RE,
    is_definition_line as _is_definition_line,
    parent_header_line as _parent_header_line,
    water_fill_caps as _water_fill_caps,
)
from ._text_safety import (
    SECRET_PATTERN_RE,
    redact_extended_secrets,
    redact_secrets,
    sanitize_untrusted_label,
)
from .draft_validation import (
    ALLOWED_PYTHON_BINS,
    ALLOWED_SMOKE_MODULES,
    FENCED_BLOCK_RE,
    build_allowlisted_smoke_cmd as _dv_build_allowlisted_smoke_cmd,
    extract_fenced_code,
    get_win_create_junction as _get_win_create_junction,
    populate_smoke_mirror as _dv_populate_smoke_mirror,
    scrubbed_smoke_env as _scrubbed_smoke_env,
    unlink_smoke_junctions as _unlink_smoke_junctions,
    validate_staged_file,
)
from .safety import BINARY_EXTENSIONS, detect_text_encoding_from_bytes
from .validators import check_text_syntax as _check_text_syntax, run_deterministic_review_checks
from .wire_budget import (
    WIRE_ENVELOPE_CAP_BYTES,
    WIRE_ENVELOPE_COMPOUND_MAX_BYTES,
    WIRE_ENVELOPE_MAX_CAP_BYTES,
    WIRE_ENVELOPE_MULTIFILE_STEP_BYTES,
    WIRE_ENVELOPE_RESERVE_BYTES,
    compute_quota_metrics,
    INLINE_SOFT_TARGET_BYTES,
    effective_wire_cap_bytes,
    inline_soft_wire_cap_bytes,
    soft_read_char_budget,
    json_str_bytes,
    measure_slim_wire_bytes,
    serialized_utf8_bytes,
    slim_wire_dict,
    trim_to_wire_budget,
    truncate_text_to_json_budget,
)

_JSON_ESCAPE_FIX_RE = re.compile(r'\\(["\\/bfnrt]|u[0-9a-fA-F]{4}|.)')
_QUOTE_PREFIX_RE = re.compile(r"^\s*(?:\d+:\s*)?(?:[+-](?![+-])\s*)?")
_MD_ITALIC_RE = re.compile(r"\*(?!\s)([^*\n]+?)(?<!\s)\*")
_DIFF_FILE_HDR_RE = re.compile(r"^=== FILE:\s+(.+?)(?:\s+\(git diff\))?\s+===$")
_DIFF_REM_PFX_RE = re.compile(r"^\s*(?:-:\s*)?-\s?")
_REF_SYM_RE = re.compile(r"\b(?:[A-Z][A-Z0-9_]{2,}|[A-Z][A-Za-z0-9]*(?:Error|Exception))\b")
_REF_DEF_RE = re.compile(r"^(?:([A-Z][A-Z0-9_]{2,})\s*(?::[^=]+)?=|class\s+([A-Z][A-Za-z0-9]*(?:Error|Exception))\b)")


def _build_allowlisted_smoke_cmd(staged_path: Path, smoke_cmd: list[str] | str) -> tuple[list[str] | None, str | None]:
    return _dv_build_allowlisted_smoke_cmd(staged_path, smoke_cmd, split_fn=split_cmd_tokens)


def _populate_smoke_mirror(
    repo_root: Path, mroot: Path, target_rel: str, staged_path: Path,
    *, cleanup_junctions: list[Path] | None = None, readonly_copy: bool = False,
) -> Path | None:
    return _dv_populate_smoke_mirror(
        repo_root, mroot, target_rel, staged_path,
        cleanup_junctions=cleanup_junctions, readonly_copy=readonly_copy,
        get_junction_fn=_get_win_create_junction,
    )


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


def build_source_index(
    source_paths: list[Path],
    repo_root: Path | None = None,
    virtual_sources: dict[str, list[str]] | None = None,
) -> tuple[dict[str, tuple[str, list[str]] | None], dict[str, list[tuple[str, list[str]]]]]:
    """Index files by POSIX path suffixes (longest match first, None on collision) and basename fallback (single open)."""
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

    repo_res = repo_root.resolve(strict=False) if repo_root is not None else None
    seen: set[Path] = set()
    for p in source_paths:
        res = p.resolve(strict=False)
        if res in seen or not res.is_file() or res.suffix.lower() in BINARY_EXTENSIONS:
            continue
        seen.add(res)
        rel = res.relative_to(repo_res).as_posix() if (repo_res is not None and is_path_within(res, repo_res)) else res.name
        try:
            raw_bytes = res.read_bytes()
        except OSError:
            continue
        enc = detect_text_encoding_from_bytes(raw_bytes, suffix=res.suffix)
        if enc is None:
            continue
        lines = [redact_secrets(ln) for ln in raw_bytes.decode(enc, errors="replace").splitlines()]
        _register(rel, lines)

    for vname, vlines in (virtual_sources or {}).items():
        _register(vname, [redact_secrets(ln) for ln in vlines])

    return by_suffix, by_basename


_build_source_index = build_source_index


def normalize_ws(text: str) -> str:
    """Normalize whitespace, escaped newlines, backticks, and PEP-8 multi-line bracket padding."""
    cleaned = (text or "").replace("\\n", " ").replace("\\t", " ")
    cleaned = re.sub(r'"\s+"|\'\s+\'', "", cleaned)
    cleaned = cleaned.replace("`", "")
    cleaned = " ".join(cleaned.split()).lower()
    cleaned = re.sub(r"([(\[{])\s+", r"\1", cleaned)
    cleaned = re.sub(r",?\s*([)\]}])", r"\1", cleaned)
    return cleaned


_normalize_ws = normalize_ws


def quote_matches_in_order(
    quote: str, window_norm: str, *, strip_md_bold: bool = False, normalize_quotes: bool = False,
) -> tuple[bool, bool]:
    """Check exact contiguous match, or ordered verbatim match across `...` elided fragments."""
    q_norm = normalize_ws(_QUOTE_PREFIX_RE.sub("", quote or "").strip())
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


_quote_matches_in_order = quote_matches_in_order


def verify_grounded_items(
    items: list[Any], *, source_paths: list[Path], repo_root: Path | None = None,
    virtual_sources: dict[str, list[str]] | None = None,
    source_index: tuple[dict[str, tuple[str, list[str]] | None], dict[str, list[tuple[str, list[str]]]]] | None = None,
) -> dict[str, Any]:
    """Deterministically verify line anchors and quotes in <1 ms pure Python (location only)."""
    t0 = time.perf_counter()
    by_suffix, by_basename = source_index if source_index is not None else build_source_index(source_paths, repo_root, virtual_sources)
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


def extract_recall_terms(task: str, *, exclude_files: set[str]) -> list[str]:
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


_extract_recall_terms = extract_recall_terms


def term_pattern(term: str) -> re.Pattern[str]:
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


_term_pattern = term_pattern

RECALL_CALLSITE_RE = re.compile(r"\b(?:callers?|call[- ]?sites?|references?|usages?|every\s+occurrence)\b", re.IGNORECASE)
_RECALL_CALLSITE_RE = RECALL_CALLSITE_RE
_RECALL_EVERY_OCC_RE = re.compile(r"\b(?:every|all)\s+occurrences?\b", re.IGNORECASE)
_CODE_EXT_SET = frozenset({".py", ".js", ".ts", ".tsx", ".jsx", ".go", ".rs", ".c", ".cc", ".cpp", ".h", ".hpp", ".java", ".sh", ".ps1"})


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


def _index_diff_block_lines(
    diff_blocks: list[dict[str, Any]] | None,
    by_suffix: dict[str, tuple[str, list[str]] | None],
    by_basename: dict[str, list[tuple[str, list[str]]]],
) -> tuple[dict[str, set[int]], dict[str, list[tuple[set[int], dict[str, Any]]]]]:
    """Index exact numbered lines already returned verbatim inside diff_blocks."""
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
    return diff_covered_by_file, diff_entries_by_file


def _compute_fair_span_caps(
    resolved_spans: list[tuple[dict[str, Any], str, int, int, list[str], str, int]],
    primary_indices: set[int],
    budget: int,
) -> dict[int, int]:
    """Fair water-filling caps preventing one verbose file/span from starving sibling files/spans."""
    fair_caps: dict[int, int] = {}
    if len(resolved_spans) < 2 or sum(x[6] for x in resolved_spans) <= budget:
        return fair_caps
    n_rep_files = len(primary_indices)
    if n_rep_files >= 2:
        prim_list = sorted(((i, resolved_spans[i][6]) for i in primary_indices), key=lambda p: p[1])
        prim_total = sum(hb for _, hb in prim_list)
        if prim_total >= budget:
            rem_b, rem_n = budget, len(prim_list)
            for idx, hb in prim_list:
                share = max(180, rem_b // rem_n)
                alloc = min(hb, share)
                fair_caps[idx] = alloc if hb <= share else max(160, alloc - 96)
                rem_b, rem_n = max(0, rem_b - alloc), rem_n - 1
        else:
            for idx, hb in prim_list:
                fair_caps[idx] = hb
            sec_list = sorted(
                ((i, resolved_spans[i][6]) for i in range(len(resolved_spans)) if i not in primary_indices),
                key=lambda p: p[1],
            )
            if sec_list:
                rem_b, rem_n = max(0, budget - prim_total), len(sec_list)
                for idx, hb in sec_list:
                    share = max(240, rem_b // rem_n)
                    alloc = min(hb, share)
                    fair_caps[idx] = alloc if hb <= share else max(200, alloc - 96)
                    rem_b, rem_n = max(0, rem_b - alloc), rem_n - 1
    elif budget >= 2400:
        rem_b, rem_n = budget, len(resolved_spans)
        for idx, hb in sorted(((i, x[6]) for i, x in enumerate(resolved_spans)), key=lambda p: p[1]):
            share = max(320, rem_b // rem_n)
            alloc = min(hb, share)
            fair_caps[idx] = alloc if hb <= share else max(240, alloc - 96)
            rem_b, rem_n = max(0, rem_b - alloc), rem_n - 1
    return fair_caps


def _is_md_table_row(numbered_ln: str) -> bool:
    body = numbered_ln.split(":", 1)[1].lstrip() if ":" in numbered_ln else numbered_ln.lstrip()
    return body.startswith("|") and body.count("|") >= 2


def _has_md_table_sep(lns_seq: list[str]) -> bool:
    for cand in lns_seq[:6]:
        body = cand.split(":", 1)[1].strip() if ":" in cand else cand.strip()
        if body.startswith("|") and "---" in body.replace(":", "").replace(" ", ""):
            return True
    return False


def _truncate_span_lines(
    numbered: list[str],
    *,
    rel: str,
    s_ln: int,
    e_ln: int,
    cap_b: int,
    avail_budget: int,
    used_bytes: int,
    n_rep_files: int,
    rem_primaries: int,
) -> tuple[int, bool, str]:
    """Trim a numbered span to cap_b with bounded Markdown table completion grace."""
    src_lines = numbered
    if len(numbered) >= 2 and numbered[0].split(":", 1)[0].isdigit() and int(numbered[0].split(":", 1)[0]) < s_ln:
        if (len(numbered[0].encode("utf-8", errors="ignore")) + len(numbered[1].encode("utf-8", errors="ignore")) + 2) > cap_b:
            src_lines = numbered[1:]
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
    is_table_cut = False
    if (not line_clipped) and stop_idx < len(src_lines) and kept and _is_md_table_row(kept[-1]) and _is_md_table_row(src_lines[stop_idx]) and _has_md_table_sep(kept):
        is_table_cut = True
        grace_b, grace_rows = 0, 0
        grace_extra = 0 if (n_rep_files >= 2 and rem_primaries > 0) else 1200
        global_headroom = max(0, (avail_budget + grace_extra) - (used_bytes + kb))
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
    return e_eff, was_trimmed, "\n".join(kept) + note


def _splice_missed_terms(
    missed_terms: list[dict[str, Any]],
    blocks: list[dict[str, Any]],
    indexed_files: dict[str, list[str]],
    covered_by_file: dict[str, set[int]],
    *,
    used_bytes: int,
    eff_max: int,
) -> tuple[bool, int]:
    """Auto-splice up to 8 uncovered lines for explicit task technical terms."""
    spliced_any, splice_used, spliced_lns = False, 0, 0
    splice_cap = min(1400, max(350, int(eff_max * 0.25)))
    max_tot_b = eff_max + 600 if eff_max >= 4000 else eff_max
    for mt in missed_terms:
        rel_m = str(mt.get("file") or "")
        lines_m = indexed_files.get(rel_m)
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
            splice_used += sb
            used_bytes += sb
            spliced_lns += 1
            spliced_any = True
    return spliced_any, used_bytes


def _attach_referenced_py_defs(
    blocks: list[dict[str, Any]],
    indexed_files: dict[str, list[str]],
    covered_by_file: dict[str, set[int]],
    *,
    used_bytes: int,
    eff_max: int,
) -> tuple[bool, int]:
    """Attach up to 4 same-file referenced Python CONSTANT/Error definitions."""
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
        refs = set(_REF_SYM_RE.findall(f_txt))
        if not refs:
            continue
        for ln_idx, ln_s in enumerate(lines_f, start=1):
            if ref_cnt >= 4 or ln_idx in cov_f:
                continue
            m_def = _REF_DEF_RE.match(ln_s)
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
            ref_used += sb
            used_bytes += sb
            ref_cnt += 1
            ref_added = True
    return ref_added, used_bytes


def build_verbatim_hunks(
    verified_result: dict[str, Any],
    *,
    source_paths: list[Path],
    repo_root: Path | None = None,
    raw_source_bytes: int = 0,
    task: str = "",
    virtual_sources: dict[str, list[str]] | None = None,
    source_index: tuple[dict[str, tuple[str, list[str]] | None], dict[str, list[tuple[str, list[str]]]]] | None = None,
    allowed_ranges: dict[str, list[tuple[int, int]]] | None = None,
    diff_blocks: list[dict[str, Any]] | None = None,
    max_gap: int = 4,
    max_ratio: float = 0.35,
    min_budget: int = 1500,
    max_budget: int = 6500,
    chunks_failed: int = 0,
    all_parsed_json: bool = True,
    auto_splice_missed: bool = False,
) -> dict[str, Any]:
    """Merge verified spans, slice proportional disk-verbatim hunks, and enforce fail-closed coverage."""
    by_suffix, by_basename = source_index if source_index is not None else build_source_index(source_paths, repo_root, virtual_sources)
    indexed_files: dict[str, list[str]] = {}
    for cands in by_basename.values():
        for rel, lines in cands:
            indexed_files.setdefault(rel, lines)

    diff_covered_by_file, diff_entries_by_file = _index_diff_block_lines(diff_blocks, by_suffix, by_basename)

    eff_raw = int(raw_source_bytes)
    if eff_raw <= 0:
        eff_raw = sum(len("\n".join(lines).encode("utf-8", errors="ignore")) for lines in indexed_files.values())
    eff_min = min(max(256, int(min_budget)), max(256, int(max_budget)))
    eff_max = max(eff_min, int(max_budget))
    budget = max(eff_min, min(eff_max, int(eff_raw * max(0.05, float(max_ratio)))))

    raw_items = verified_result.get("items") if isinstance(verified_result, dict) else []
    merged_spans = merge_verified_spans(raw_items or [], max_gap=max_gap)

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
                "file": rel_f or str(it.get("file") or ""),
                "start_line": int(it["start_line"]),
                "end_line": int(it["end_line"]),
                "quote": q[:max_q] if max_q else q,
                "finding": sanitize_untrusted_label(str(it.get("finding") or ""), max_chars=120),
                "verified": True,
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

    primary_indices: set[int] = set()
    seen_primary_files: set[str] = set()
    for i, item_span in enumerate(resolved_spans):
        rel_f = item_span[1]
        if rel_f not in seen_primary_files:
            seen_primary_files.add(rel_f)
            primary_indices.add(i)
    n_rep_files = len(primary_indices)
    per_file_floor = min(512, max(180, budget // n_rep_files)) if n_rep_files >= 2 else 0
    fair_caps = _compute_fair_span_caps(resolved_spans, primary_indices, budget)

    for idx, (sp, rel, s_ln, e_ln, numbered, txt, h_bytes) in enumerate(resolved_spans):
        is_primary = idx in primary_indices
        rem_primaries = sum(1 for j in primary_indices if j > idx) if n_rep_files >= 2 else 0
        reserved_b = rem_primaries * min(per_file_floor, 280)
        avail_budget = budget - reserved_b
        fair_cap = fair_caps.get(idx)
        if used_bytes + h_bytes <= avail_budget and (fair_cap is None or h_bytes <= fair_cap):
            used_bytes += h_bytes
            blocks.append({"file": rel, "start_line": s_ln, "end_line": e_ln, "lines": f"L{s_ln}-L{e_ln}", "labels": sp["labels"], "truncated": False, "text": txt})
            continue
        rem = avail_budget - used_bytes
        if rem >= 320 or not blocks or (is_primary and n_rep_files >= 2):
            if is_primary and n_rep_files >= 2:
                cap_b = max(160, rem) if blocks else max(160, avail_budget)
            else:
                cap_b = max(320, rem) if blocks else budget
            if fair_cap is not None:
                cap_b = min(cap_b, max(160, fair_cap) if (is_primary and n_rep_files >= 2) else fair_cap)
            e_eff, was_trimmed, t_txt = _truncate_span_lines(
                numbered, rel=rel, s_ln=s_ln, e_ln=e_ln, cap_b=cap_b,
                avail_budget=avail_budget, used_bytes=used_bytes,
                n_rep_files=n_rep_files, rem_primaries=rem_primaries,
            )
            used_bytes += len(t_txt.encode("utf-8", errors="ignore"))
            trimmed_any = trimmed_any or was_trimmed
            blocks.append({"file": rel, "start_line": s_ln, "end_line": e_eff, "lines": f"L{s_ln}-L{e_eff}", "labels": sp["labels"], "truncated": was_trimmed, "text": t_txt})
        else:
            _push_overflow(rel, sp["source_items"], max_q=160)

    blocks.sort(key=lambda b: (file_order.get(b["file"], 9999), b["file"], int(b["start_line"])))

    covered_by_file: dict[str, set[int]] = {}
    for blk in blocks:
        covered_by_file.setdefault(blk["file"], set()).update(range(int(blk["start_line"]), int(blk["end_line"]) + 1))
        for m_ln in _NUM_LINE_PFX_RE.finditer(str(blk.get("text") or "")):
            covered_by_file.setdefault(blk["file"], set()).add(int(m_ln.group(1)))
    for df_rel, df_lns in diff_covered_by_file.items():
        covered_by_file.setdefault(df_rel, set()).update(df_lns)

    missed_terms = audit_task_term_recall(task, blocks, indexed_files=indexed_files, allowed_ranges=allowed_ranges, extra_covered=diff_covered_by_file or None) if task and task.strip() else []
    if auto_splice_missed and missed_terms:
        spliced_any, used_bytes = _splice_missed_terms(missed_terms, blocks, indexed_files, covered_by_file, used_bytes=used_bytes, eff_max=eff_max)
        if spliced_any:
            blocks.sort(key=lambda b: (file_order.get(b["file"], 9999), b["file"], int(b["start_line"])))
            missed_terms = audit_task_term_recall(task, blocks, indexed_files=indexed_files, allowed_ranges=allowed_ranges, extra_covered=diff_covered_by_file or None)

    if auto_splice_missed and blocks and not (chunks_failed > 0 or not all_parsed_json):
        ref_added, used_bytes = _attach_referenced_py_defs(blocks, indexed_files, covered_by_file, used_bytes=used_bytes, eff_max=eff_max)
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
            (not all_parsed_json, "unparsed_model_output"),
            (uncovered_flagged > 0, "uncovered_flagged_items"),
            (trimmed_any, "budget_trimmed"),
            (bool(overflow_items), "budget_overflow"),
            (unresolvable_span, "unresolvable_span"),
            (bool(missed_terms), "missed_task_terms"),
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


def extract_diff_removed_by_file(diff_lines: list[str]) -> dict[str, list[tuple[int, str]]]:
    """Map each file's `-: -...` removed diff lines to their nearest new-file line anchor (<0.1 ms)."""
    by_file: dict[str, list[tuple[int, str]]] = {}
    cur_file = ""
    pending: list[str] = []
    last_ln = 1

    def _flush() -> None:
        if pending:
            bucket = by_file.setdefault(cur_file, [])
            for rem in pending:
                bucket.append((last_ln, rem))
            pending.clear()

    for ln in diff_lines:
        if (m := _DIFF_FILE_HDR_RE.match(ln)):
            _flush()
            cur_file = m.group(1).strip()
            last_ln = 1
            continue
        if ln.startswith("# @@ "):
            _flush()
            continue
        if ln.startswith("-: -"):
            pending.append(ln[4:])
            continue
        if ":" in ln:
            pfx = ln.split(":", 1)[0].strip()
            if pfx.isdigit():
                cur_ln = int(pfx)
                if pending:
                    bucket = by_file.setdefault(cur_file, [])
                    for rem in pending:
                        bucket.append((cur_ln, rem))
                    pending.clear()
                last_ln = cur_ln
    _flush()
    return by_file


def extract_diff_removed_by_anchor(diff_lines: list[str]) -> list[tuple[int, str]]:
    """Flat list of `(anchor_line, removed_text)` across `diff_lines` (single-file helper)."""
    return [pair for pairs in extract_diff_removed_by_file(diff_lines).values() for pair in pairs]


def ground_diff_removed_fallbacks(
    vrf: dict[str, Any], diff_lines: list[str], *, radius: int = 8,
) -> dict[str, Any]:
    """Deterministically verify flagged QUOTE_MISMATCH / shrunk-file OUT_OF_BOUNDS items quoting `-:` removed lines."""
    if not vrf.get("flagged_count"):
        return vrf
    rem_by_file = extract_diff_removed_by_file(diff_lines)
    if not rem_by_file:
        return vrf
    ver_c, flag_c = int(vrf["verified_count"]), int(vrf["flagged_count"])
    for it in vrf.get("items") or []:
        note = str(it.get("verify_note") or "")
        is_oob = note.startswith("OUT_OF_BOUNDS:")
        if it.get("verified") or (note != "QUOTE_MISMATCH" and not is_oob):
            continue
        f_key = str(it.get("file") or "").strip()
        file_rems = rem_by_file.get(f_key)
        if file_rems is None and len(rem_by_file) == 1:
            only_k, only_v = next(iter(rem_by_file.items()))
            if not only_k or only_k == f_key or Path(only_k).name == Path(f_key).name:
                file_rems = only_v
        if not file_rems:
            continue
        s_ln, e_ln = int(it.get("start_line") or 0), int(it.get("end_line") or 0)
        q_raw = str(it.get("quote") or "").strip()
        q_stripped = "\n".join(_DIFF_REM_PFX_RE.sub("", ln, count=1) for ln in q_raw.splitlines()).strip()
        cands = [c for c in (q_stripped, q_raw) if len(c.strip()) >= 3]
        if not cands:
            continue
        oob_slack = max(radius, len(file_rems) + 2) if is_oob else radius
        near_pairs = [
            (anc, txt) for anc, txt in file_rems
            if ((s_ln - radius) <= anc <= (e_ln + radius)) or (is_oob and anc <= e_ln and (s_ln - anc) <= oob_slack)
        ]
        if not near_pairs:
            continue
        hay = normalize_ws("\n".join(txt for _, txt in near_pairs))
        if any(quote_matches_in_order(c, hay, normalize_quotes=True)[0] for c in cands):
            it["verified"] = True
            it["verify_note"] = "EXACT_DIFF_REMOVED_QUOTE"
            if is_oob:
                anc_ln = near_pairs[0][0]
                it["start_line"] = anc_ln
                it["end_line"] = anc_ln
            ver_c += 1
            flag_c = max(0, flag_c - 1)
    tot = ver_c + flag_c
    return {**vrf, "verified_count": ver_c, "flagged_count": flag_c, "verified_pct": round(100.0 * ver_c / tot, 1) if tot > 0 else None}


def build_verbatim_diff_blocks(
    diff_lines: list[str], vrf: dict[str, Any], *, max_bytes: int = 3200, radius: int = 15,
) -> list[dict[str, Any]]:
    """Extract deterministic secret-redacted verbatim diff hunks matching verified spans (<=max_bytes)."""
    if not diff_lines:
        return []
    hunks: list[tuple[str, list[str], set[int]]] = []
    cur_file = ""
    cur_hunk: list[str] = []
    cur_lns: set[int] = set()

    def _push() -> None:
        if cur_hunk:
            hunks.append((cur_file, list(cur_hunk), set(cur_lns)))
            cur_hunk.clear()
            cur_lns.clear()

    for ln in diff_lines:
        if (m := _DIFF_FILE_HDR_RE.match(ln)):
            _push()
            cur_file = m.group(1).strip()
            continue
        if ln.startswith("# @@ "):
            _push()
            cur_hunk.append(ln)
            continue
        cur_hunk.append(ln)
        if ":" in ln:
            pfx = ln.split(":", 1)[0].strip()
            if pfx.isdigit():
                cur_lns.add(int(pfx))
    _push()
    if not hunks:
        return []

    ver_spans = [
        (str(it.get("file") or "").strip(), int(it.get("start_line") or 0), int(it.get("end_line") or 0))
        for it in (vrf.get("items") or []) if it.get("verified")
    ]
    selected = [
        (f, hl) for f, hl, lns in hunks
        if any(
            (vf == f or Path(vf).name == Path(f).name)
            and (not lns or any((s - radius) <= n <= (e + radius) for n in lns))
            for vf, s, e in ver_spans
        )
    ] if ver_spans else []
    chosen = selected or [(f, hl) for f, hl, _ in hunks]

    out: list[dict[str, Any]] = []
    used = 0
    for f, hl in chosen:
        if used >= max_bytes:
            break
        txt = redact_secrets("\n".join(hl))
        raw_b = txt.encode("utf-8", errors="ignore")
        rem = max_bytes - used
        trunc = len(raw_b) > rem
        if trunc:
            txt = raw_b[: max(120, rem)].decode("utf-8", errors="ignore").rstrip() + "\n... [diff truncated]"
        used += len(txt.encode("utf-8", errors="ignore"))
        out.append({"file": f, "text": txt, "truncated": trunc})
    return out
