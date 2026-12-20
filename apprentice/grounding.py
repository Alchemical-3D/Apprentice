"""Efficiency-scoped deterministic source grounding, verbatim hunks, and Arch-C read pipeline.

Layer-3 module consolidating `grounding.py` + `read_pipeline.py` with strictly
acyclic imports. Preserves exact line-anchor verification, PEP-8 multi-line &
elided-segment quote matching, task-term recall + auto-splice, verbatim hunk
assembly, diff-removed fallbacks, and 0-GPU Arch-C chunk prefilter/repack.
"""
from __future__ import annotations

import json
import math
import re
import time
from pathlib import Path
from typing import Any

from .backends import tier_effective_slots
from .chunking import (
    ContextChunk,
    estimate_tokens,
    pack_section_chunks as _pack_section_chunks,
    section_fit_bpt as _section_fit_bpt,
    stable_fit_bpt,
)
from .extractors import AST_OUTLINE_SUFFIXES, MAX_FILE_READ_BYTES, build_code_outline
from .foundation import is_path_within, rel_posix_label as _rel_label, strip_dot_slash
from .git_diff import (
    NUM_LINE_PFX_RE as _NUM_LINE_PFX_RE,
    format_diff_with_real_lines,
    is_definition_line as _is_definition_line,
    parent_header_line as _parent_header_line,
    water_fill_caps as _water_fill_caps,
)
from .planner import compute_effective_chunk_cap, format_line_numbered_block
from .safety import (
    BINARY_EXTENSIONS,
    detect_text_encoding_from_bytes,
    redact_secrets,
    sanitize_untrusted_label,
)
from .tiers import get_tier_profile
from .wire_budget import WIRE_ENVELOPE_CAP_BYTES, configured_wire_cap_bytes

_FENCED_BLOCK_RE = re.compile(r"```(?:[a-zA-Z0-9_+-]+)?\s*\n(.*?)```", re.DOTALL)
_JSON_ESCAPE_FIX_RE = re.compile(r'\\(["\\/bfnrt]|u[0-9a-fA-F]{4}|.)')
_QUOTE_PREFIX_RE = re.compile(r"^\s*(?:\d+:\s*)?(?:[+-](?![+-])\s*)?")
_MD_ITALIC_RE = re.compile(r"\*(?!\s)([^*\n]+?)(?<!\s)\*")
_DIFF_FILE_HDR_RE = re.compile(r"^=== FILE:\s+(.+?)(?:\s+\(git diff\))?\s+===$")
_DIFF_REM_PFX_RE = re.compile(r"^\s*(?:-:\s*)?-\s?")
_REF_SYM_RE = re.compile(r"\b(?:[A-Z][A-Z0-9_]{2,}|[A-Z][A-Za-z0-9]*(?:Error|Exception))\b")
_REF_DEF_RE = re.compile(r"^(?:([A-Z][A-Z0-9_]{2,})\s*(?::[^=]+)?=|class\s+([A-Z][A-Za-z0-9]*(?:Error|Exception))\b)")

_RECALL_BACKTICK_RE = re.compile(r"`([^`\r\n]{2,64})`")
_RECALL_QUOTED_RE = re.compile(r"""(?<![A-Za-z0-9_])(["'])([A-Za-z0-9_./:-]{2,48})\1""")
_RECALL_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9_])(?:\.[A-Za-z][A-Za-z0-9_.-]{1,}|--[A-Za-z0-9][A-Za-z0-9_-]{1,}|[A-Za-z0-9_][A-Za-z0-9_./-]{1,})")
_RECALL_SKIP_UNITS_RE = re.compile(r"^(?:v\d+(?:\.\d+)*|\d+(?:\.\d+)?(?:kb|mb|gb|tb|ms|us|ns|hz|khz|mhz|ghz|s|x|k|l|b))$", re.I)
_RECALL_CAPS_STOP = frozenset({
    "ALL", "NOT", "AND", "THE", "FOR", "ARE", "ONE", "TWO", "ANY", "USE", "GET", "SET", "RUN",
    "NEW", "OLD", "MAX", "MIN", "OUT", "VIA", "WHY", "HOW", "WHO", "CAN", "MAY", "YES", "OFF",
    "API", "URL", "CLI", "CPU", "GPU", "LLM", "MCP", "SRC", "DOC", "DOCS", "FILE", "FILES",
    "CODE", "LINE", "LINES", "LIST", "ONLY", "EACH", "BOTH", "MUST", "ZERO", "FULL", "FAST",
    "RAW", "END", "KEY", "KEYS", "JSON", "YAML", "TOML", "HTML", "HTTP", "HTTPS", "UTF", "TEXT",
})
RECALL_CALLSITE_RE = re.compile(r"\b(?:callers?|call[- ]?sites?|references?|usages?|every\s+occurrence)\b", re.I)
_RECALL_CALLSITE_RE = RECALL_CALLSITE_RE
_RECALL_EVERY_OCC_RE = re.compile(r"\b(?:every|all)\s+occurrences?\b", re.I)
_CODE_EXT_SET = frozenset({".py", ".js", ".ts", ".tsx", ".jsx", ".go", ".rs", ".c", ".cc", ".cpp", ".h", ".hpp", ".java", ".sh", ".ps1"})

_ALL_CAPS_REF_RE = re.compile(r"\b([A-Z][A-Z0-9_]{3,})\b")
_ALL_CAPS_DEF_RE = re.compile(r"^\s*\d+:\s*([A-Z][A-Z0-9_]{3,})\s*(?::[^=]+)?=(?!=)")
_STRAY_UNIT_RE = re.compile(r"^\d+(?:\.\d+)?[a-zA-Z]{1,3}$")
_COMPOUND_CLAUSE_RE = re.compile(r"\b(?:and|or)\b", re.I)
_LINE_NUM_PFX_RE = re.compile(r"^\s*\d+:\s?")
_MULTI_PART_SPLIT_RE = re.compile(r"(?:^|\n|\s+)(?:\d+[.)]|[-*])\s+")
_CONCEPT_CLAUSE_RE = re.compile(r"(?:;|\b(?:and|also)\s+(?=(?:explain|describe|how|why|whether|confirm)\b))", re.I)
_BROAD_SCOPE_RE = re.compile(r"\b(?:(?:every|all)\s+(?:related|other|associated)|related\s+(?:constants?|helpers?|functions?|methods?|paths?|logic)|involved\s+in)\b", re.I)
_SLICE_LINE_RE = re.compile(r"#L(\d+)-L?(\d+)$")
_ANCHOR_LINE_RE = re.compile(r"^L(\d+)")


# ---------------------------------------------------------------------------
# 1. Structured JSON parsing & source indexing
# ---------------------------------------------------------------------------

def _fix_invalid_json_escapes(text: str) -> str:
    return _JSON_ESCAPE_FIX_RE.sub(
        lambda m: m.group(0) if (m.group(1)[0] in '"\\/bfnrt' or len(m.group(1)) == 5) else ("\\\\" + m.group(1)),
        text,
    )


def _salvage_truncated_items(txt: str) -> tuple[str, list[dict[str, Any]]]:
    """Recover complete JSON item objects from a length-truncated model reply (caller stays fail-closed)."""
    fixed, summary = _fix_invalid_json_escapes(txt), ""
    if (m_sum := re.search(r'"summary"\s*:\s*"((?:\\.|[^"\\])*)"', fixed)):
        try:
            summary = str(json.loads(f'"{m_sum.group(1)}"')).strip()
        except json.JSONDecodeError:
            summary = m_sum.group(1).strip()
    if not (m_arr := re.search(r'"items"\s*:\s*\[', fixed)):
        return summary, []
    dec, pos, n, recovered = json.JSONDecoder(strict=False), m_arr.end(), len(fixed), []
    while pos < n:
        while pos < n and fixed[pos] in " \t\r\n,":
            pos += 1
        if pos >= n or fixed[pos] != "{":
            break
        try:
            obj, pos = dec.raw_decode(fixed, pos)
        except json.JSONDecodeError:
            tail = fixed[pos:]
            m_s, m_e = re.search(r'"start_line"\s*:\s*(\d+)', tail), re.search(r'"end_line"\s*:\s*(\d+)', tail)
            m_q = re.search(r'"quote"\s*:\s*"((?:\\.|[^"\\])*)"', tail)
            if m_s and m_e and m_q and m_q.group(1).strip():
                try:
                    q_txt = str(json.loads(f'"{m_q.group(1)}"'))
                except json.JSONDecodeError:
                    q_txt = m_q.group(1)
                m_f = re.search(r'"file"\s*:\s*"((?:\\.|[^"\\])*)"', tail)
                m_l = re.search(r'"finding"\s*:\s*"((?:\\.|[^"\\])*)"', tail)
                tail_obj: dict[str, Any] = {
                    "start_line": int(m_s.group(1)), "end_line": int(m_e.group(1)),
                    "quote": q_txt, "finding": (m_l.group(1)[:80].strip() if m_l else "truncated span"),
                }
                if m_f:
                    tail_obj["file"] = m_f.group(1)
                recovered.append(tail_obj)
            break
        if isinstance(obj, dict) and ("start_line" in obj or "quote" in obj or "finding" in obj):
            recovered.append(obj)
    return summary, recovered


def parse_structured_response(raw_text: str) -> dict[str, Any]:
    """Parse structured JSON response from local model with raw_decode, escape, and partial-array recovery."""
    txt = (raw_text or "").strip()
    candidates = [m.group(1).strip() for m in _FENCED_BLOCK_RE.finditer(txt)] + [txt]
    b_start, b_end = txt.find("{"), txt.rfind("}")
    if b_start != -1:
        if b_end > b_start:
            candidates.append(txt[b_start : b_end + 1])
        candidates.append(txt[b_start:])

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
        "parsed_json": False, "summary": sal_sum, "items": sal_items, "open_questions": [],
        **({"truncated_recovered": True} if sal_items else {}), "raw_fallback": txt,
    }


def build_source_index(
    source_paths: list[Path], repo_root: Path | None = None, virtual_sources: dict[str, list[str]] | None = None,
) -> tuple[dict[str, tuple[str, list[str]] | None], dict[str, list[tuple[str, list[str]]]]]:
    """Index files by POSIX path suffixes (longest match first, None on collision) and basename fallback."""
    by_suffix: dict[str, tuple[str, list[str]] | None] = {}
    by_basename: dict[str, list[tuple[str, list[str]]]] = {}

    def _register(rel_posix: str, lines: list[str]) -> None:
        norm = strip_dot_slash(rel_posix)
        low = norm.lower()
        parts = [p for p in low.split("/") if p]
        for k in range(2, min(len(parts), 5) + 1):
            key = "/".join(parts[-k:])
            if key not in by_suffix:
                by_suffix[key] = (norm, lines)
            elif by_suffix[key] is not None and by_suffix[key][0] != norm:
                by_suffix[key] = None
        by_suffix[low] = (norm, lines)
        by_basename.setdefault(parts[-1] if parts else low, []).append((norm, lines))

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
        if (enc := detect_text_encoding_from_bytes(raw_bytes, suffix=res.suffix)) is None:
            continue
        _register(rel, [redact_secrets(ln) for ln in raw_bytes.decode(enc, errors="replace").splitlines()])

    for vname, vlines in (virtual_sources or {}).items():
        _register(vname, [redact_secrets(ln) for ln in vlines])
    return by_suffix, by_basename


_build_source_index = build_source_index


def _resolve_indexed_entry(
    fname: str,
    by_suffix: dict[str, tuple[str, list[str]] | None],
    by_basename: dict[str, list[tuple[str, list[str]]]],
) -> tuple[str, list[str]] | None:
    f_low = strip_dot_slash(fname).lower()
    if f_low in by_suffix:
        return by_suffix[f_low]
    cands = by_basename.get(Path(f_low).name if f_low else "") or []
    return cands[0] if len(cands) == 1 else None


# ---------------------------------------------------------------------------
# 2. Deterministic line-anchor & quote verification
# ---------------------------------------------------------------------------

def normalize_ws(text: str) -> str:
    """Normalize whitespace, escaped newlines, backticks, and PEP-8 multi-line bracket padding."""
    cleaned = re.sub(r'"\s+"|\'\s+\'', "", (text or "").replace("\\n", " ").replace("\\t", " ")).replace("`", "")
    cleaned = " ".join(cleaned.split()).lower()
    return re.sub(r",?\s*([)\]}])", r"\1", re.sub(r"([(\[{])\s+", r"\1", cleaned))


_normalize_ws = normalize_ws


def quote_matches_in_order(
    quote: str, window_norm: str, *, strip_md_bold: bool = False, normalize_quotes: bool = False,
    strip_inner_quotes: bool = False,
) -> tuple[bool, bool]:
    """Check exact contiguous match, or ordered verbatim match across `...`/`…` elided fragments."""
    q_norm = normalize_ws(_QUOTE_PREFIX_RE.sub("", quote or "").strip())
    if strip_md_bold:
        q_norm = _MD_ITALIC_RE.sub(r"\1", q_norm.replace("**", ""))
        window_norm = _MD_ITALIC_RE.sub(r"\1", window_norm.replace("**", ""))
    if normalize_quotes:
        q_norm, window_norm = q_norm.replace("'", '"'), window_norm.replace("'", '"')
    if strip_inner_quotes:
        q_norm = q_norm.replace('"', "").replace("'", "")
        window_norm = window_norm.replace('"', "").replace("'", "")
        if len(q_norm) < 16:
            return False, False
    if not q_norm:
        return False, False
    if q_norm in window_norm:
        return True, False
    if len(q_norm) >= 12 and q_norm[0] in "\"'" and q_norm[-1] == q_norm[0]:
        if any(len(c) >= 10 and c in window_norm for c in (q_norm[1:-1].strip(), q_norm[1:].strip(), q_norm[:-1].strip())):
            return True, False
    if q_norm.endswith(",") and len(q_norm) >= 7:
        stem = q_norm[:-1]
        if any(f"{stem}{br}" in window_norm for br in (")", "]", "}")):
            return True, False
    if "..." in q_norm or "…" in q_norm:
        meaningful = [p for seg in re.split(r"\.{3,}|…", q_norm) if len(p := re.sub(r"^[):,\s]+", "", seg).strip(" (")) >= 4]
        if meaningful:
            pos = 0
            for frag in meaningful:
                idx = window_norm.find(frag, pos)
                if idx == -1 and frag.endswith(",") and len(frag) >= 5:
                    hits = [c for br in (")", "]", "}") if (c := window_norm.find(f"{frag[:-1]}{br}", pos)) != -1]
                    if hits:
                        idx, frag = min(hits), frag[:-1]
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
        entry: dict[str, Any] = {
            "file": f_raw, "start_line": s_ln, "end_line": e_ln,
            "quote": redact_secrets(str(raw.get("quote") or "").strip()),
            "finding": redact_secrets(str(raw.get("finding") or "").strip()),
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

        fail_note, red_quote = "", entry["quote"]
        if matched is None:
            fail_note = entry["verify_note"] or f"UNKNOWN_FILE:{f_raw}"
        else:
            canonical_rel, lines = matched
            entry["file"], total = canonical_rel, len(lines)
            span = e_ln - s_ln + 1
            q_clean = _QUOTE_PREFIX_RE.sub("", red_quote).strip()
            q_norm = normalize_ws(q_clean)
            if s_ln < 1 or e_ln < s_ln or e_ln > total:
                fail_note = f"OUT_OF_BOUNDS:{s_ln}-{e_ln} (max={total})"
            elif (total > 40 and span >= total - 2) or (total > 60 and span > 160 and span > int(total * 0.75)):
                fail_note = f"SPAN_TOO_WIDE:{s_ln}-{e_ln} ({span}L)"
            elif not red_quote:
                fail_note = "NO_QUOTE"
            elif len(q_norm) < 6 or (len(q_norm) < 8 and len(q_norm.split()) < 2):
                fail_note = "QUOTE_TOO_SHORT"
            elif span > 160:
                hdr_win = normalize_ws("\n".join(lines[s_ln - 1 : min(e_ln, s_ln + 30)]))
                if quote_matches_in_order(red_quote, hdr_win)[0] or quote_matches_in_order(red_quote, hdr_win, normalize_quotes=True)[0]:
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

        is_md = canonical_rel.lower().endswith(".md")
        window_text = normalize_ws("\n".join(lines[s_ln - 1 : e_ln]))
        ok_win, was_elided = quote_matches_in_order(red_quote, window_text)
        if ok_win:
            entry["verified"], entry["verify_note"] = True, ("EXACT_ELIDED_SEGMENTS" if was_elided else "EXACT_ANCHOR_AND_QUOTE")
        elif quote_matches_in_order(red_quote, window_text, normalize_quotes=True)[0]:
            entry["verified"], entry["verify_note"] = True, "EXACT_QUOTE_STYLE_NORMALIZED"
        elif is_md and quote_matches_in_order(red_quote, window_text, strip_md_bold=True)[0]:
            entry["verified"], entry["verify_note"] = True, "EXACT_MD_EMPHASIS_NORMALIZED"
        elif quote_matches_in_order(red_quote, window_text, strip_md_bold=is_md, strip_inner_quotes=True)[0]:
            entry["verified"], entry["verify_note"] = True, "EXACT_INNER_QUOTES_NORMALIZED"
        else:
            snap_pad = 12 if len(q_norm) >= 16 else 3
            lo, hi = max(1, s_ln - snap_pad), min(total, e_ln + snap_pad)
            wide_text = normalize_ws("\n".join(lines[lo - 1 : hi]))
            if (
                quote_matches_in_order(red_quote, wide_text)[0]
                or quote_matches_in_order(red_quote, wide_text, normalize_quotes=True)[0]
                or (is_md and quote_matches_in_order(red_quote, wide_text, strip_md_bold=True)[0])
            ):
                anchor_frag = normalize_ws(re.split(r"\.{3,}|…", q_clean)[0]).replace("'", '"')
                anchor_frag = (re.sub(r"[*_`]+", "", anchor_frag) if is_md else anchor_frag)[:24]
                snapped_s, snapped_e = s_ln, e_ln
                for idx in sorted(range(lo, hi + 1), key=lambda k: (abs(k - s_ln), k)):
                    cand_ln = normalize_ws(lines[idx - 1]).replace("'", '"')
                    cand_ln = re.sub(r"[*_`]+", "", cand_ln) if is_md else cand_ln
                    if anchor_frag and anchor_frag in cand_ln:
                        snapped_s, snapped_e = idx, min(total, idx + (e_ln - s_ln))
                        break
                entry["start_line"], entry["end_line"] = snapped_s, snapped_e
                entry["verified"], entry["verify_note"] = True, f"SNAPPED_QUOTE:{snapped_s}-{snapped_e}"
            else:
                entry["verify_note"] = "QUOTE_MISMATCH"

        verified_cnt += int(entry["verified"])
        flagged_cnt += int(not entry["verified"])
        verified_items.append(entry)

    total_checked = verified_cnt + flagged_cnt
    return {
        "items": verified_items, "verified_count": verified_cnt, "flagged_count": flagged_cnt,
        "verified_pct": round(100.0 * verified_cnt / total_checked, 1) if total_checked > 0 else None,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


# ---------------------------------------------------------------------------
# 3. Span merger & task-term recall audit
# ---------------------------------------------------------------------------

def merge_verified_spans(verified_items: list[Any], *, max_gap: int = 4) -> list[dict[str, Any]]:
    """Merge overlapping and <=max_gap-adjacent verified spans per file in deterministic order."""
    gap = max(0, int(max_gap))
    by_file: dict[str, list[dict[str, Any]]] = {}
    for it in verified_items:
        if not isinstance(it, dict) or not it.get("verified"):
            continue
        fname = str(it.get("file") or "").strip()
        try:
            s_ln, e_ln = int(it.get("start_line") or 0), int(it.get("end_line") or it.get("start_line") or 0)
        except (TypeError, ValueError):
            continue
        if fname and 1 <= s_ln <= e_ln:
            by_file.setdefault(fname, []).append({**it, "start_line": s_ln, "end_line": e_ln})

    merged: list[dict[str, Any]] = []
    for fname, grp in by_file.items():
        cur: dict[str, Any] | None = None
        seen_labels: set[str] = set()
        for it in sorted(grp, key=lambda x: (int(x["start_line"]), int(x["end_line"]))):
            s_ln, e_ln = int(it["start_line"]), int(it["end_line"])
            lbl = sanitize_untrusted_label(str(it.get("finding") or ""), max_chars=80)
            lbl_key = lbl.lower()
            if cur is not None and s_ln <= int(cur["end_line"]) + gap + 1:
                cur["end_line"] = max(int(cur["end_line"]), e_ln)
                if lbl and lbl_key not in seen_labels and len(cur["labels"]) < 3:
                    seen_labels.add(lbl_key); cur["labels"].append(lbl)
                cur["source_items"].append(it)
            else:
                if cur is not None:
                    merged.append(cur)
                seen_labels = {lbl_key} if lbl else set()
                cur = {"file": fname, "start_line": s_ln, "end_line": e_ln, "labels": [lbl] if lbl else [], "source_items": [it]}
        if cur is not None:
            merged.append(cur)
    return merged


def extract_recall_terms(task: str, *, exclude_files: set[str]) -> list[str]:
    """Extract high-specificity technical literals from task (zero common prose words)."""
    if not task or not task.strip():
        return []
    excl = {strip_dot_slash(f).lower() for f in exclude_files if f} | {Path(f).name.lower() for f in exclude_files if f}
    terms, seen = [], set()

    def _add(tok: str) -> None:
        if tok and (key := tok.lower()) not in seen and key not in excl:
            seen.add(key); terms.append(tok)

    for m in _RECALL_BACKTICK_RE.finditer(task):
        raw = m.group(1).strip()
        if raw and ((raw.startswith("[") and raw.endswith("]")) or (" " not in raw and len(raw) >= 2)):
            _add(raw)
    for m in _RECALL_QUOTED_RE.finditer(task):
        raw = m.group(2).strip()
        if len(raw) >= 2 and any(ch.isalpha() for ch in raw):
            _add(raw)
    for m in _RECALL_TOKEN_RE.finditer(task):
        tok = m.group(0).rstrip(".,:;()[]{}\"'?!")
        is_2char_alnum = len(tok) == 2 and any(c.isalpha() for c in tok) and any(c.isdigit() for c in tok)
        if (len(tok) < 3 and not is_2char_alnum) or _RECALL_SKIP_UNITS_RE.match(tok) or tok.lower() in excl:
            continue
        is_dotfile = tok.startswith(".") and sum(c.isalpha() for c in tok) >= 2
        is_dotted = (not tok.startswith(".")) and "." in tok and bool(re.search(r"[A-Za-z]\.[A-Za-z]", tok))
        is_snake = "_" in tok and any(c.isalpha() for c in tok)
        is_camel = bool(re.search(r"[a-z][A-Z]|[A-Z]{2,}[a-z]", tok))
        is_tech_hyphen = "-" in tok and not tok.startswith("-") and (any(c.isdigit() for c in tok) or any(c.isupper() for c in tok.split("-", 1)[1]) or (len(tok) >= 3 and tok[0].isupper() and tok[1] == "-"))
        is_flag = (tok.startswith("--") and len(tok) >= 4) or is_tech_hyphen
        is_mixed = any(c.isalpha() for c in tok) and any(c.isdigit() for c in tok) and ("/" not in tok)
        is_caps = tok.isupper() and any(c.isalpha() for c in tok) and tok not in _RECALL_CAPS_STOP and tok.isalnum()
        if is_dotfile or is_dotted or is_snake or is_camel or is_flag or is_mixed or is_caps:
            _add(tok)
    return terms


_extract_recall_terms = extract_recall_terms


def term_pattern(term: str) -> re.Pattern[str]:
    esc = re.escape(term)
    if term.startswith("[") and term.endswith("]"):
        return re.compile(esc, re.I)
    if term.startswith("--"):
        return re.compile(rf"(?<![A-Za-z0-9_-]){esc}(?![A-Za-z0-9_-])", re.I)
    if term.isupper() and term.isalpha() and len(term) >= 3:
        return re.compile(rf"(?<![A-Za-z0-9]){esc}(?![A-Za-z0-9])", re.I)
    if len(term) >= 4 and term[-1] in "sS" and not term.lower().endswith("ss") and ("-" in term or term.isalpha()):
        return re.compile(rf"(?<![A-Za-z0-9_]){re.escape(term[:-1])}s?(?![A-Za-z0-9_])", re.I)
    return re.compile(rf"(?<![A-Za-z0-9_]){esc}(?![A-Za-z0-9_])", re.I)


_term_pattern = term_pattern


def _doc_or_comment_lines(rel: str, lines: list[str]) -> set[int]:
    suf = Path(rel).suffix.lower()
    if suf not in _CODE_EXT_SET:
        return set()
    marked, in_delim = set(), None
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
    if not (terms := extract_recall_terms(task, exclude_files=set(indexed_files.keys()))):
        return []
    want_callsites, want_every_occ = bool(RECALL_CALLSITE_RE.search(task)), bool(_RECALL_EVERY_OCC_RE.search(task))

    covered: dict[str, set[int]] = {}
    for blk in blocks:
        if (rel := str(blk.get("file") or "")):
            s_ln, e_ln = int(blk.get("start_line") or 0), int(blk.get("end_line") or 0)
            if 1 <= s_ln <= e_ln:
                covered.setdefault(rel, set()).update(range(s_ln, e_ln + 1))
            for m_ln in _NUM_LINE_PFX_RE.finditer(str(blk.get("text") or "")):
                covered.setdefault(rel, set()).add(int(m_ln.group(1)))
    for rel, extra_lns in (extra_covered or {}).items():
        if rel and extra_lns:
            covered.setdefault(rel, set()).update(extra_lns)

    norm_allowed = {strip_dot_slash(k).lower(): list(rngs) for k, rngs in (allowed_ranges or {}).items()}
    doc_lines_by_file = {rel: _doc_or_comment_lines(rel, lns) for rel, lns in indexed_files.items()}
    missed: list[dict[str, Any]] = []
    for term in terms:
        pat = term_pattern(term)
        per_file_hits = []
        for rel, lines in indexed_files.items():
            ranges = norm_allowed.get(rel.lower())
            line_nums = sorted({n for s_r, e_r in ranges for n in range(max(1, s_r), min(len(lines), e_r) + 1)}) if ranges else list(range(1, len(lines) + 1))
            if not (hit_lines := [n for n in line_nums if pat.search(lines[n - 1])]):
                continue
            code_hits = [n for n in hit_lines if n not in doc_lines_by_file[rel]]
            eff_hits = code_hits or hit_lines
            cov_set = covered.get(rel, set())
            per_file_hits.append((rel, lines, eff_hits, [n for n in eff_hits if n in cov_set], [n for n in eff_hits if n not in cov_set]))

        covered_anywhere = any(ch for _, _, _, ch, _ in per_file_hits)
        for rel, lines, eff_hits, _, uncov_hits in per_file_hits:
            if not uncov_hits:
                continue
            if not covered_anywhere:
                report_lines = uncov_hits
            elif (def_misses := [n for n in uncov_hits if _is_definition_line(lines[n - 1], term)]):
                report_lines = def_misses
            elif ((want_callsites and Path(rel).suffix.lower() in _CODE_EXT_SET) or want_every_occ) and len(eff_hits) <= max_df:
                report_lines = uncov_hits
            else:
                continue
            missed.append({"file": rel, "term": term, "lines": [f"L{n}" for n in report_lines[:4]], **({"more": len(report_lines) - 4} if len(report_lines) > 4 else {})})
            if len(missed) >= max_terms:
                return missed
    return missed


# ---------------------------------------------------------------------------
# 4. Proportional verbatim hunk builder & diff-removed fallbacks
# ---------------------------------------------------------------------------

def _is_md_table_row(numbered_ln: str) -> bool:
    body = numbered_ln.split(":", 1)[1].lstrip() if ":" in numbered_ln else numbered_ln.lstrip()
    return body.startswith("|") and body.count("|") >= 2


def _has_md_table_sep(lns_seq: list[str]) -> bool:
    return any((b := (c.split(":", 1)[1].strip() if ":" in c else c.strip())).startswith("|") and "---" in b.replace(":", "").replace(" ", "") for c in lns_seq[:6])


def _truncate_span_lines(
    numbered: list[str], *, rel: str, s_ln: int, e_ln: int, cap_b: int,
    avail_budget: int, used_bytes: int, n_rep_files: int, rem_primaries: int,
) -> tuple[int, bool, str]:
    src = numbered[1:] if (len(numbered) >= 2 and numbered[0].split(":", 1)[0].isdigit() and int(numbered[0].split(":", 1)[0]) < s_ln and (len(numbered[0].encode("utf-8", errors="ignore")) + len(numbered[1].encode("utf-8", errors="ignore")) + 2) > cap_b) else numbered
    kept, kb, line_clipped, stop_idx = [], 0, False, len(src)
    for li, nl in enumerate(src):
        lb = len(nl.encode("utf-8", errors="ignore")) + 1
        if kb + lb > cap_b:
            if not kept:
                kept.append(nl.encode("utf-8", errors="ignore")[:max(120, cap_b - 96)].decode("utf-8", errors="ignore") + " ...")
                line_clipped = True
            stop_idx = li
            break
        kept.append(nl); kb += lb
    is_table_cut = (not line_clipped) and stop_idx < len(src) and bool(kept) and _is_md_table_row(kept[-1]) and _is_md_table_row(src[stop_idx]) and _has_md_table_sep(kept)
    if is_table_cut:
        grace_b = grace_rows = 0
        eff_grace_cap = min(1200, max(0, (avail_budget + (0 if (n_rep_files >= 2 and rem_primaries > 0) else 1200)) - (used_bytes + kb)))
        for nl in src[stop_idx:]:
            if not _is_md_table_row(nl) or grace_rows >= 12 or grace_b + (lb := len(nl.encode("utf-8", errors="ignore")) + 1) > eff_grace_cap:
                break
            kept.append(nl); kb += lb; grace_b += lb; grace_rows += 1
    last_pfx = kept[-1].split(":", 1)[0].strip() if kept else ""
    e_eff = max(s_ln, int(last_pfx)) if last_pfx.isdigit() else s_ln
    rem_cnt = max(0, e_ln - e_eff)
    note = f"\n... [L{e_eff + 1}-L{e_ln} omitted{f' ({rem_cnt} table rows)' if (is_table_cut and rem_cnt > 0) else ''}; if needed: mode='slice' files=['{rel}#L{e_eff + 1}-L{e_ln}']]" if e_eff < e_ln else ""
    return e_eff, (e_eff < e_ln) or line_clipped, "\n".join(kept) + note


def _compute_fair_span_caps(resolved_spans: list[tuple[Any, ...]], primary_indices: set[int], budget: int) -> dict[int, int]:
    """Fair water-filling caps reusing `git_diff.water_fill_caps` so verbose spans never starve siblings."""
    if len(resolved_spans) < 2 or sum(x[6] for x in resolved_spans) <= budget:
        return {}

    def _wf_subset(indices: list[int], sub_budget: int, min_floor: int, trim_floor: int) -> dict[int, int]:
        if not indices:
            return {}
        sizes = [resolved_spans[i][6] for i in indices]
        caps = _water_fill_caps(sizes, sub_budget, min_floor=min_floor)
        return {idx: (sz if sz <= cap else max(trim_floor, cap - 96)) for idx, sz, cap in zip(indices, sizes, caps)}

    if len(primary_indices) >= 2:
        prim_idx = sorted(primary_indices)
        prim_total = sum(resolved_spans[i][6] for i in prim_idx)
        if prim_total >= budget:
            return _wf_subset(prim_idx, budget, 180, 160)
        fair = {i: resolved_spans[i][6] for i in prim_idx}
        sec_idx = [i for i in range(len(resolved_spans)) if i not in primary_indices]
        fair.update(_wf_subset(sec_idx, max(0, budget - prim_total), 240, 200))
        return fair
    return _wf_subset(list(range(len(resolved_spans))), budget, 320, 240) if budget >= 2400 else {}


def _splice_missed_terms(
    missed_terms: list[dict[str, Any]], blocks: list[dict[str, Any]], indexed_files: dict[str, list[str]],
    covered_by_file: dict[str, set[int]], *, used_bytes: int, eff_max: int,
) -> tuple[bool, int]:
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
            if not (1 <= ln_no <= len(lines_m)) or ln_no in cov_m:
                continue
            hdr_m = _parent_header_line(rel_m, lines_m, ln_no)
            s_txt = "\n".join(([f"{hdr_m}: {lines_m[hdr_m - 1]}"] if (hdr_m and hdr_m not in cov_m) else []) + [f"{ln_no}: {lines_m[ln_no - 1]}"])
            sb = len(s_txt.encode("utf-8", errors="ignore"))
            if splice_used + sb > splice_cap or used_bytes + sb > max_tot_b:
                continue
            blocks.append({"file": rel_m, "start_line": ln_no, "end_line": ln_no, "lines": f"L{ln_no}-L{ln_no}", "labels": [f"auto-spliced: {mt.get('term', '')}"], "truncated": False, "text": s_txt})
            cov_m.update({ln_no, hdr_m} if hdr_m else {ln_no})
            splice_used += sb; used_bytes += sb; spliced_lns += 1; spliced_any = True
    return spliced_any, used_bytes


def _attach_referenced_py_defs(
    blocks: list[dict[str, Any]], indexed_files: dict[str, list[str]], covered_by_file: dict[str, set[int]], *, used_bytes: int, eff_max: int,
) -> tuple[bool, int]:
    ref_max_tot, ref_used, ref_cnt, ref_added = (eff_max + 600 if eff_max >= 4000 else eff_max), 0, 0, False
    by_f_txt: dict[str, str] = {}
    for blk in blocks:
        if (f_rel := str(blk.get("file") or "")).endswith(".py"):
            by_f_txt[f_rel] = by_f_txt.get(f_rel, "") + "\n" + str(blk.get("text") or "")
    for f_rel, f_txt in by_f_txt.items():
        if ref_cnt >= 4 or not (lines_f := indexed_files.get(f_rel)) or not (refs := set(_REF_SYM_RE.findall(f_txt))):
            continue
        cov_f = covered_by_file.setdefault(f_rel, set())
        for ln_idx, ln_s in enumerate(lines_f, start=1):
            if ref_cnt >= 4 or ln_idx in cov_f or not (m_def := _REF_DEF_RE.match(ln_s)):
                continue
            if (sym := m_def.group(1) or m_def.group(2)) not in refs:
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
    return ref_added, used_bytes


def build_verbatim_hunks(
    verified_result: dict[str, Any], *, source_paths: list[Path], repo_root: Path | None = None,
    raw_source_bytes: int = 0, task: str = "", virtual_sources: dict[str, list[str]] | None = None,
    source_index: tuple[dict[str, tuple[str, list[str]] | None], dict[str, list[tuple[str, list[str]]]]] | None = None,
    allowed_ranges: dict[str, list[tuple[int, int]]] | None = None, diff_blocks: list[dict[str, Any]] | None = None,
    max_gap: int = 4, max_ratio: float = 0.35, min_budget: int = 1500, max_budget: int = 6500,
    chunks_failed: int = 0, all_parsed_json: bool = True, auto_splice_missed: bool = False,
) -> dict[str, Any]:
    """Merge verified spans, slice proportional disk-verbatim hunks, and enforce fail-closed coverage."""
    by_suffix, by_basename = source_index if source_index is not None else build_source_index(source_paths, repo_root, virtual_sources)
    indexed_files = {rel: lines for cands in by_basename.values() for rel, lines in cands}

    diff_covered_by_file: dict[str, set[int]] = {}
    diff_entries_by_file: dict[str, list[tuple[set[int], dict[str, Any]]]] = {}
    for db in diff_blocks or []:
        if not isinstance(db, dict):
            continue
        db_f = str(db.get("file") or "").strip()
        canon_f = (res_db[0] if (res_db := _resolve_indexed_entry(db_f, by_suffix, by_basename)) is not None else db_f)
        if (db_lns := {int(pfx) for ln in str(db.get("text") or "").splitlines() if ":" in ln and (pfx := ln.split(":", 1)[0].strip()).isdigit()}) and canon_f:
            diff_covered_by_file.setdefault(canon_f, set()).update(db_lns)
            diff_entries_by_file.setdefault(canon_f, []).append((db_lns, db))

    eff_raw = int(raw_source_bytes) or sum(len("\n".join(lines).encode("utf-8", errors="ignore")) for lines in indexed_files.values())
    eff_min = min(max(256, int(min_budget)), max(256, int(max_budget)))
    eff_max = max(eff_min, int(max_budget))
    budget = max(eff_min, min(eff_max, int(eff_raw * max(0.05, float(max_ratio)))))

    raw_items = verified_result.get("items") if isinstance(verified_result, dict) else []
    per_file: dict[str, list[dict[str, Any]]] = {}
    for sp in merge_verified_spans(raw_items or [], max_gap=max_gap):
        per_file.setdefault(sp["file"], []).append(sp)
    file_order = {fk: i for i, fk in enumerate(per_file)}
    ordered = [per_file[fk][slot] for slot in range(max((len(v) for v in per_file.values()), default=0)) for fk in per_file if slot < len(per_file[fk])]

    blocks, overflow_items, used_bytes, trimmed_any, unresolvable_span = [], [], 0, False, False

    def _push_overflow(rel_f: str, src_items: list[dict[str, Any]], max_q: int = 0) -> None:
        for it in src_items:
            q = str(it.get("quote") or "")
            overflow_items.append({"file": rel_f or str(it.get("file") or ""), "start_line": int(it["start_line"]), "end_line": int(it["end_line"]), "quote": q[:max_q] if max_q else q, "finding": sanitize_untrusted_label(str(it.get("finding") or ""), max_chars=120), "verified": True})

    resolved_spans = []
    for sp in ordered:
        if (entry := _resolve_indexed_entry(sp["file"], by_suffix, by_basename)) is None:
            unresolvable_span = True; _push_overflow(sp["file"], sp["source_items"]); continue
        rel, lines = entry
        if not lines:
            continue
        s_ln, e_ln = max(1, min(len(lines), int(sp["start_line"]))), max(1, min(len(lines), int(sp["end_line"])))
        e_ln = max(s_ln, e_ln)
        if rel in diff_entries_by_file and (matched_db := next((db for db_lns, db in diff_entries_by_file[rel] if set(range(s_ln, e_ln + 1)).issubset(db_lns)), None)) is not None:
            existing_lbls = list(matched_db.get("labels") or [])
            seen_l = {x.lower() for x in existing_lbls}
            for lb in sp["labels"]:
                if lb and lb.lower() not in seen_l and len(existing_lbls) < 3:
                    seen_l.add(lb.lower()); existing_lbls.append(lb)
            if existing_lbls:
                matched_db["labels"] = existing_lbls
            continue
        hdr_ln = _parent_header_line(rel, lines, s_ln)
        numbered = ([f"{hdr_ln}: {lines[hdr_ln - 1]}"] if hdr_ln is not None else []) + [f"{n}: {lines[n - 1]}" for n in range(s_ln, e_ln + 1)]
        txt = "\n".join(numbered)
        resolved_spans.append((sp, rel, s_ln, e_ln, numbered, txt, len(txt.encode("utf-8", errors="ignore"))))

    primary_indices, seen_pf = set(), set()
    for i, item_span in enumerate(resolved_spans):
        if item_span[1] not in seen_pf:
            seen_pf.add(item_span[1]); primary_indices.add(i)
    n_rep_files = len(primary_indices)
    per_file_floor = min(512, max(180, budget // n_rep_files)) if n_rep_files >= 2 else 0
    fair_caps = _compute_fair_span_caps(resolved_spans, primary_indices, budget)

    for idx, (sp, rel, s_ln, e_ln, numbered, txt, h_bytes) in enumerate(resolved_spans):
        is_primary = idx in primary_indices
        rem_primaries = sum(1 for j in primary_indices if j > idx) if n_rep_files >= 2 else 0
        avail_budget = budget - rem_primaries * min(per_file_floor, 280)
        fair_cap = fair_caps.get(idx)
        if used_bytes + h_bytes <= avail_budget and (fair_cap is None or h_bytes <= fair_cap):
            used_bytes += h_bytes
            blocks.append({"file": rel, "start_line": s_ln, "end_line": e_ln, "lines": f"L{s_ln}-L{e_ln}", "labels": sp["labels"], "truncated": False, "text": txt})
            continue
        rem = avail_budget - used_bytes
        if rem >= 320 or not blocks or (is_primary and n_rep_files >= 2):
            cap_b = (max(160, rem) if blocks else max(160, avail_budget)) if (is_primary and n_rep_files >= 2) else (max(320, rem) if blocks else budget)
            if fair_cap is not None:
                cap_b = min(cap_b, max(160, fair_cap) if (is_primary and n_rep_files >= 2) else fair_cap)
            e_eff, was_trimmed, t_txt = _truncate_span_lines(numbered, rel=rel, s_ln=s_ln, e_ln=e_ln, cap_b=cap_b, avail_budget=avail_budget, used_bytes=used_bytes, n_rep_files=n_rep_files, rem_primaries=rem_primaries)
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

    unrepresented_files = sorted(rel for rel, lns in indexed_files.items() if any(ln.strip() for ln in lns) and not covered_by_file.get(rel)) if len(indexed_files) > 1 else []
    partial_reasons = [
        lbl for cond, lbl in (
            (int(chunks_failed) > 0, "chunks_failed"), (not all_parsed_json, "unparsed_model_output"),
            (uncovered_flagged > 0, "uncovered_flagged_items"), (trimmed_any, "budget_trimmed"),
            (bool(overflow_items), "budget_overflow"), (unresolvable_span, "unresolvable_span"),
            (bool(missed_terms), "missed_task_terms"), (bool(unrepresented_files), "unrepresented_files"),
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
    cur_file, pending, last_ln = "", [], 1

    def _flush(anchor: int) -> None:
        if pending:
            by_file.setdefault(cur_file, []).extend((anchor, rem) for rem in pending)
            pending.clear()

    for ln in diff_lines:
        if (m := _DIFF_FILE_HDR_RE.match(ln)):
            _flush(last_ln); cur_file, last_ln = m.group(1).strip(), 1
        elif ln.startswith("# @@ "):
            _flush(last_ln)
        elif ln.startswith("-: -"):
            pending.append(ln[4:])
        elif ":" in ln and (pfx := ln.split(":", 1)[0].strip()).isdigit():
            last_ln = int(pfx)
            _flush(last_ln)
    _flush(last_ln)
    return by_file


def extract_diff_removed_by_anchor(diff_lines: list[str]) -> list[tuple[int, str]]:
    return [pair for pairs in extract_diff_removed_by_file(diff_lines).values() for pair in pairs]


def ground_diff_removed_fallbacks(vrf: dict[str, Any], diff_lines: list[str], *, radius: int = 8) -> dict[str, Any]:
    """Deterministically verify flagged QUOTE_MISMATCH / shrunk-file OUT_OF_BOUNDS items quoting `-:` removed lines."""
    if not vrf.get("flagged_count") or not (rem_by_file := extract_diff_removed_by_file(diff_lines)):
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
        if not (cands := [c for c in (q_stripped, q_raw) if len(c.strip()) >= 3]):
            continue
        oob_slack = max(radius, len(file_rems) + 2) if is_oob else radius
        if not (near_pairs := [(anc, txt) for anc, txt in file_rems if ((s_ln - radius) <= anc <= (e_ln + radius)) or (is_oob and anc <= e_ln and (s_ln - anc) <= oob_slack)]):
            continue
        hay = normalize_ws("\n".join(txt for _, txt in near_pairs))
        if any(quote_matches_in_order(c, hay, normalize_quotes=True)[0] for c in cands):
            it["verified"], it["verify_note"] = True, "EXACT_DIFF_REMOVED_QUOTE"
            if is_oob:
                it["start_line"] = it["end_line"] = near_pairs[0][0]
            ver_c += 1; flag_c = max(0, flag_c - 1)
    tot = ver_c + flag_c
    return {**vrf, "verified_count": ver_c, "flagged_count": flag_c, "verified_pct": round(100.0 * ver_c / tot, 1) if tot > 0 else None}


def build_verbatim_diff_blocks(diff_lines: list[str], vrf: dict[str, Any], *, max_bytes: int = 3200, radius: int = 15) -> list[dict[str, Any]]:
    """Extract deterministic secret-redacted verbatim diff hunks matching verified spans (<=max_bytes)."""
    if not diff_lines:
        return []
    hunks: list[tuple[str, list[str], set[int]]] = []
    cur_file, cur_hunk, cur_lns = "", [], set()

    def _push() -> None:
        if cur_hunk:
            hunks.append((cur_file, list(cur_hunk), set(cur_lns)))
            cur_hunk.clear(); cur_lns.clear()

    for ln in diff_lines:
        if (m := _DIFF_FILE_HDR_RE.match(ln)):
            _push(); cur_file = m.group(1).strip()
        elif ln.startswith("# @@ "):
            _push(); cur_hunk.append(ln)
        else:
            cur_hunk.append(ln)
            if ":" in ln and (pfx := ln.split(":", 1)[0].strip()).isdigit():
                cur_lns.add(int(pfx))
    _push()
    if not hunks:
        return []

    ver_spans = [(str(it.get("file") or "").strip(), int(it.get("start_line") or 0), int(it.get("end_line") or 0)) for it in (vrf.get("items") or []) if it.get("verified")]
    selected = [(f, hl) for f, hl, lns in hunks if any((vf == f or Path(vf).name == Path(f).name) and (not lns or any((s - radius) <= n <= (e + radius) for n in lns)) for vf, s, e in ver_spans)] if ver_spans else []
    out, used = [], 0
    for f, hl in (selected or [(f, hl) for f, hl, _ in hunks]):
        if used >= max_bytes:
            break
        txt = redact_secrets("\n".join(hl))
        raw_b, rem = txt.encode("utf-8", errors="ignore"), max_bytes - used
        trunc = len(raw_b) > rem
        if trunc:
            txt = raw_b[:max(120, rem)].decode("utf-8", errors="ignore").rstrip() + "\n... [diff truncated]"
        used += len(txt.encode("utf-8", errors="ignore"))
        out.append({"file": f, "text": txt, "truncated": trunc})
    return out


# ---------------------------------------------------------------------------
# 5. Arch-C read prefilter, constant hoisting, repack & bounded outline anchors
# ---------------------------------------------------------------------------

def is_stray_unit_prose_query(task: str, terms: list[str]) -> bool:
    """Return True only when a >=10-word prose bag matched a single numeric-unit token."""
    return len(terms) == 1 and len((task or "").split()) >= 10 and bool(_STRAY_UNIT_RE.match(terms[0]))


_is_stray_unit_prose_query = is_stray_unit_prose_query


def _chunk_required_targets(task: str, chunk_text: str, file_labels: list[str]) -> list[str]:
    return [t for t in extract_recall_terms(task, exclude_files=set(file_labels)) if term_pattern(t).search(chunk_text)][:10]


def build_chunk_target_hint(task: str, chunk_text: str, file_labels: list[str]) -> str:
    req_t = _chunk_required_targets(task, chunk_text, file_labels)
    if not req_t or is_stray_unit_prose_query(task, req_t):
        if len((task or "").split()) >= 12 and _COMPOUND_CLAUSE_RE.search(task or ""):
            return "\nCover EVERY distinct clause, condition, or mechanism in Task present in this chunk (do not stop after the first match; include both gate logic and lookup tables)."
        return ""
    return f"\nCover ALL topics/questions in Task present in this chunk (including: {', '.join(req_t)})."


def _has_untargeted_subtask(task: str, exclude_files: set[str]) -> bool:
    t = task or ""
    if _BROAD_SCOPE_RE.search(t):
        return True
    parts = [seg.strip() for seg in _MULTI_PART_SPLIT_RE.split(t) if seg.strip()]
    if len(parts) >= 2:
        return any(len(seg) >= 8 and not extract_recall_terms(seg, exclude_files=exclude_files) for seg in parts)
    clauses = [seg.strip() for seg in _CONCEPT_CLAUSE_RE.split(t) if seg.strip()]
    return len(clauses) >= 2 and any(len(seg) >= 36 and not extract_recall_terms(seg, exclude_files=exclude_files) for seg in clauses[1:])


def _prefilter_chunks_for_targets(chunks: list[Any], task: str, exclude_files: list[str], *, min_chunks: int = 2) -> tuple[list[Any], int]:
    """0-GPU chunk prefilter on >=min_chunks targeted reads; falls back to all chunks safely."""
    if len(chunks) < max(2, int(min_chunks)) or not (task or "").strip():
        return chunks, 0
    excl = set(exclude_files)
    if _has_untargeted_subtask(task, excl):
        return chunks, 0
    terms = extract_recall_terms(task, exclude_files=excl)
    if not terms or is_stray_unit_prose_query(task, terms):
        return chunks, 0
    want_callsites, keep_idxs = bool(RECALL_CALLSITE_RE.search(task)), set()
    chunk_lines = [[_LINE_NUM_PFX_RE.sub("", ln, count=1) for ln in ch.text.splitlines() if not ln.startswith(("=== FILE:", "# [in:"))] for ch in chunks]
    for term in terms:
        pat = term_pattern(term)
        def_idxs, code_idxs, any_idxs = [], [], []
        for idx, lines in enumerate(chunk_lines):
            has_def = has_code = has_any = False
            for src in lines:
                if not pat.search(src):
                    continue
                has_any = True
                if not src.lstrip().startswith(("#", "//", "/*", "*")):
                    has_code = True
                    if _is_definition_line(src, term):
                        has_def = True
            if has_def:
                def_idxs.append(idx)
            if has_code:
                code_idxs.append(idx)
            if has_any:
                any_idxs.append(idx)
        keep_idxs.update(def_idxs if (not want_callsites and def_idxs) else (code_idxs or any_idxs))
    if not keep_idxs:
        return chunks, 0
    for idx, ch in enumerate(chunks):
        if "(git diff) ===" in ch.text or "working_tree.patch" in ch.text:
            keep_idxs.add(idx)
    if len(keep_idxs) >= len(chunks):
        return chunks, 0
    return [ch for i, ch in enumerate(chunks) if i in keep_idxs], len(chunks) - len(keep_idxs)


def _effective_repack_cap(prof: Any, plan: Any, payload_b: int) -> int:
    spec = get_tier_profile(prof.tier)
    plan_cap = int(getattr(plan, "chunk_token_cap", 0) or 0) or compute_effective_chunk_cap(
        prof, input_budget=payload_b, deep=bool(getattr(plan, "deep", False)),
        multi_slot=(tier_effective_slots(prof, spec.max_slots) > 1),
        max_output_tokens=(getattr(plan, "max_output_tokens", None) or spec.arch_c_max_out),
    )
    return max(512, min(spec.repack_chunk_tokens or payload_b, plan_cap, payload_b))


def _repack_kept_chunks(kept: list[ContextChunk], *, cap_tok: int, prompt_tok: int, max_line_gap: int = 1000, allow_cross_file: bool = False) -> list[ContextChunk]:
    if len(kept) <= 1:
        return kept
    out, cur_texts, cur_slices, cur_tok, cur_bytes, prev_bnd = [], [], [], 0, 0, None
    for ch in kept:
        body_tok = max(1, ch.est_tokens - prompt_tok)
        pts = [(s.split("#", 1)[0], int(m.group(1)), int(m.group(2))) for s in ch.slices if (m := _SLICE_LINE_RE.search(s))]
        bnd = (pts[0][0], min(a for _, a, _ in pts), max(b for _, _, b in pts)) if pts else None
        far_jump = (not allow_cross_file) and prev_bnd is not None and bnd is not None and (bnd[0] != prev_bnd[0] or (bnd[1] - prev_bnd[2]) > max_line_gap)
        if cur_texts and (far_jump or (prompt_tok + cur_tok + body_tok) > cap_tok):
            out.append(ContextChunk(0, "\n\n".join(cur_texts), prompt_tok + cur_tok, cur_bytes, list(cur_slices)))
            cur_texts, cur_slices, cur_tok, cur_bytes = [], [], 0, 0
        cur_texts.append(ch.text); cur_slices.extend(ch.slices); cur_tok += body_tok; cur_bytes += ch.raw_bytes; prev_bnd = bnd
    if cur_texts:
        out.append(ContextChunk(0, "\n\n".join(cur_texts), prompt_tok + cur_tok, cur_bytes, list(cur_slices)))
    for c in out:
        c.total_chunks = len(out)
    return out


def _repack_budgets(prof: Any, plan: Any, task: str) -> tuple[int, int, int, float]:
    prompt_tok = estimate_tokens(task)
    payload_b = max(1024, plan.single_shot_input_budget - prompt_tok - 128)
    return prompt_tok, payload_b, _effective_repack_cap(prof, plan, payload_b), stable_fit_bpt(prof)


def _needed_all_caps(lines: list[str]) -> set[str]:
    ref_caps = set(_ALL_CAPS_REF_RE.findall("\n".join(lines)))
    return ref_caps - {m.group(1) for ln in lines if (m := _ALL_CAPS_DEF_RE.match(ln))} if ref_caps else set()


def _hoist_diff_consts(path: Path, rel: str, diff_lines: list[str], *, max_lines: int = 16) -> str:
    if path.suffix.lower() not in AST_OUTLINE_SUFFIXES or not (need := _needed_all_caps(diff_lines)):
        return ""
    try:
        if path.stat().st_size > MAX_FILE_READ_BYTES:
            return ""
        src_lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return ""
    out, seen = [], set()
    for idx, src in enumerate(src_lines, start=1):
        numbered = f"{idx}: {redact_secrets(src)}"
        if (m := _ALL_CAPS_DEF_RE.match(numbered)) and m.group(1) in need and m.group(1) not in seen:
            seen.add(m.group(1)); out.append(numbered)
            if src.rstrip().endswith(("(", "[", "{")):
                for k in range(idx + 1, min(len(src_lines), idx + 7) + 1):
                    out.append(f"{k}: {redact_secrets(src_lines[k - 1])}")
                    if any(ch in src_lines[k - 1] for ch in (")", "]", "}")):
                        break
            if len(out) >= max_lines:
                break
    return f"=== FILE: {rel} (referenced module constants) ===\n" + "\n".join(out) if out else ""


def _scope_untargeted_git_diff_chunks(
    *, prof: Any, plan: Any, task: str, context_items: list[tuple[Path, tuple[int, int] | None]], repo_root: Path | None, diff_txt: str,
) -> tuple[list[Any], int] | None:
    if not (diff_secs := format_diff_with_real_lines(diff_txt)):
        return None
    by_rel = {_rel_label(p, repo_root): p for p, _ in context_items}
    diff_rels = {d_rel for d_rel, _, _ in diff_secs}
    prompt_tok, payload_b, repack_cap, fit_bpt = _repack_budgets(prof, plan, task)
    body_cap = max(512, min(payload_b, repack_cap - prompt_tok))
    scoped: list[ContextChunk] = []
    for d_rel, d_lns, _ in diff_secs:
        d_bpt = _section_fit_bpt(fit_bpt, d_lns[1:])
        pre = _hoist_diff_consts(by_rel[d_rel], d_rel, d_lns[1:]) if d_rel in by_rel else ""
        pre_b = len(pre.encode("utf-8", errors="ignore")) if pre else 0
        pre_tok = max(1, math.ceil(pre_b / d_bpt)) if pre else 0
        diff_cap = max(512, body_cap - pre_tok) if (pre and (body_cap - pre_tok) >= 512) else body_cap
        try:
            d_ch = _pack_section_chunks(d_rel, d_lns[0], d_lns[1:], suffix=Path(d_rel).suffix.lower(), is_diff=True, chunk_tok_cap=diff_cap, fit_bpt=d_bpt, prompt_tok=prompt_tok, overlap_lines=6)
        except ValueError:
            return None
        if d_ch and pre and (d_ch[0].est_tokens + pre_tok) <= repack_cap:
            c0 = d_ch[0]
            d_ch[0] = ContextChunk(c0.total_chunks, pre + "\n\n" + c0.text, c0.est_tokens + pre_tok, c0.raw_bytes + pre_b, list(c0.slices))
        scoped.extend(d_ch)
    for rel, p in by_rel.items():
        if rel in diff_rels:
            continue
        try:
            lbl, lns, _ = format_line_numbered_block(p, repo_root=repo_root)
            scoped.extend(_pack_section_chunks(lbl, lns[0], lns[1:], suffix=p.suffix.lower(), is_diff=False, chunk_tok_cap=body_cap, fit_bpt=_section_fit_bpt(fit_bpt, lns[1:]), prompt_tok=prompt_tok, overlap_lines=6))
        except ValueError:
            continue
    repacked = _repack_kept_chunks(scoped, cap_tok=repack_cap, prompt_tok=prompt_tok, allow_cross_file=True)
    return (repacked, max(1, len(plan.chunks))) if (repacked and sum(c.est_tokens for c in repacked) < int(plan.est_input_tokens * 0.75)) else None


def _try_split_clean_files(
    *, prof: Any, plan: Any, task: str, context_items: list[tuple[Path, tuple[int, int] | None]], repo_root: Path | None, include_git_diff: bool,
) -> list[ContextChunk] | None:
    spec = get_tier_profile(prof.tier)
    if not (len(plan.chunks) == 1 and not include_git_diff and 2 <= len(context_items) <= max(2, tier_effective_slots(prof, spec.max_slots)) and plan.est_input_tokens > 8000 and all(sl is None for _, sl in context_items)):
        return None
    p_tok, _, r_cap, f_bpt = _repack_budgets(prof, plan, task)
    out_c: list[ContextChunk] = []
    try:
        for p, _ in context_items:
            lbl, lns, rb = format_line_numbered_block(p, repo_root=repo_root)
            s_txt = "\n".join(lns)
            s_tok = p_tok + max(1, math.ceil(len(s_txt.encode("utf-8", errors="ignore")) / _section_fit_bpt(f_bpt, lns[1:])))
            if s_tok > r_cap:
                return None
            out_c.append(ContextChunk(len(context_items), s_txt, s_tok, rb, [f"{lbl}#L1-L{max(1, len(lns) - 1)}"]))
    except ValueError:
        return None
    return out_c


def _hoist_micro_chunk_consts(micro: list[ContextChunk], kept: list[ContextChunk], file_meta: dict[str, tuple[str, float]], fit_bpt: float) -> None:
    kept_ids = {id(c) for c in kept}
    by_file_kept: dict[str, list[int]] = {}
    for ki, c in enumerate(kept):
        by_file_kept.setdefault(c.slices[0].split("#", 1)[0] if c.slices else "", []).append(ki)
    for lbl, k_indices in by_file_kept.items():
        suf, sec_bpt = file_meta.get(lbl, ("", fit_bpt))
        if suf not in AST_OUTLINE_SUFFIXES or not (needed_caps := _needed_all_caps("\n".join(kept[i].text for i in k_indices).splitlines())):
            continue
        const_lines, seen_c = [], set()
        for ch in micro:
            if (ch.slices[0].split("#", 1)[0] if ch.slices else "") != lbl or id(ch) in kept_ids:
                continue
            for ln in ch.text.splitlines():
                if (m_d := _ALL_CAPS_DEF_RE.match(ln)) and m_d.group(1) in needed_caps and m_d.group(1) not in seen_c:
                    seen_c.add(m_d.group(1)); const_lines.append(ln)
                    if len(const_lines) >= 20:
                        break
            if len(const_lines) >= 20:
                break
        if const_lines:
            pre_txt = f"=== FILE: {lbl} (referenced module constants) ===\n" + "\n".join(const_lines)
            pre_b = len(pre_txt.encode("utf-8", errors="ignore"))
            c0 = kept[k_indices[0]]
            kept[k_indices[0]] = ContextChunk(c0.total_chunks, pre_txt + "\n\n" + c0.text, c0.est_tokens + max(1, math.ceil(pre_b / sec_bpt)), c0.raw_bytes + pre_b, list(c0.slices))


def micro_prefilter_and_repack(
    *, prof: Any, plan: Any, task: str, context_items: list[tuple[Path, tuple[int, int] | None]],
    repo_root: Path | None, exclude_names: list[str], has_targets: bool, include_git_diff: bool = False, diff_txt: str = "",
) -> tuple[list[Any], int]:
    """Granular ~4.5K-tok 0-GPU prefilter + per-file ALL_CAPS preservation + tier repack."""
    if include_git_diff and diff_txt.strip() and not has_targets and plan.est_input_tokens > 3000 and all(sl is None for _, sl in context_items):
        if (scoped_res := _scope_untargeted_git_diff_chunks(prof=prof, plan=plan, task=task, context_items=context_items, repo_root=repo_root, diff_txt=diff_txt)) is not None:
            return scoped_res

    if has_targets and not _has_untargeted_subtask(task, set(exclude_names)) and plan.est_input_tokens > 4500 and all(sl is None for _, sl in context_items) and (not include_git_diff or bool(diff_txt.strip())):
        prompt_tok, _, repack_cap, fit_bpt = _repack_budgets(prof, plan, task)
        micro_cap, micro, file_meta = max(512, min(4500, repack_cap - prompt_tok)), [], {}
        try:
            for p, _ in context_items:
                label, lines, _ = format_line_numbered_block(p, repo_root=repo_root)
                sec_bpt = _section_fit_bpt(fit_bpt, lines[1:])
                file_meta[label] = (p.suffix.lower(), sec_bpt)
                micro.extend(_pack_section_chunks(label, lines[0], lines[1:], suffix=p.suffix.lower(), is_diff=False, chunk_tok_cap=micro_cap, fit_bpt=sec_bpt, prompt_tok=prompt_tok, overlap_lines=6))
            if include_git_diff and diff_txt.strip():
                if (diff_secs := format_diff_with_real_lines(diff_txt)):
                    for d_rel, d_lns, _ in diff_secs:
                        micro.extend(_pack_section_chunks(d_rel, d_lns[0], d_lns[1:], suffix=Path(d_rel).suffix.lower(), is_diff=True, chunk_tok_cap=micro_cap, fit_bpt=_section_fit_bpt(fit_bpt, d_lns[1:]), prompt_tok=prompt_tok, overlap_lines=6))
                else:
                    d_lines = [f"{i}: {redact_secrets(ln)}" for i, ln in enumerate(diff_txt.splitlines(), start=1)]
                    micro.extend(_pack_section_chunks("working_tree.patch", f"=== FILE: working_tree.patch (lines 1-{len(d_lines)}) ===", d_lines, suffix=".patch", is_diff=True, chunk_tok_cap=micro_cap, fit_bpt=fit_bpt, prompt_tok=prompt_tok, overlap_lines=6))
        except ValueError:
            micro = []
        if len(micro) >= 2:
            kept, pf = _prefilter_chunks_for_targets(micro, task, exclude_names, min_chunks=2)
            if pf == 0:
                return (_try_split_clean_files(prof=prof, plan=plan, task=task, context_items=context_items, repo_root=repo_root, include_git_diff=include_git_diff) or list(plan.chunks)), 0
            if pf > 0 and kept:
                _hoist_micro_chunk_consts(micro, kept, file_meta, fit_bpt)
            return _repack_kept_chunks(kept, cap_tok=repack_cap, prompt_tok=prompt_tok), pf

    if (split_c := _try_split_clean_files(prof=prof, plan=plan, task=task, context_items=context_items, repo_root=repo_root, include_git_diff=include_git_diff)) is not None:
        return split_c, 0
    return _prefilter_chunks_for_targets(list(plan.chunks), task, exclude_names, min_chunks=2)


def build_bounded_outline_anchors(
    *, context_items: list[tuple[Path, tuple[int, int] | None]], repo_root: Path | None,
    hunks: dict[str, Any], raw_input_bytes: int, has_targets: bool, max_hunk_budget: int,
) -> list[str]:
    """Zero-cost (<2ms) AST outline_anchors on partial single-file code reads or untargeted >=24KB."""
    if not (max_hunk_budget >= 4000 and len(context_items) == 1 and context_items[0][0].suffix.lower() in AST_OUTLINE_SUFFIXES and (hunks.get("coverage") != "complete" or (not has_targets and raw_input_bytes >= 24_576))):
        return []
    try:
        ol = build_code_outline(context_items[0][0], repo_root=repo_root, include_doc=False, line_slice=context_items[0][1], query="", public_only=(hunks.get("coverage") == "complete"))
        raw_ol = list(ol.get("items") or [])
        approx_b = len(json.dumps(hunks["blocks"]).encode("utf-8")) + 900
        ol_ceil = configured_wire_cap_bytes() or WIRE_ENVELOPE_CAP_BYTES
        rem_ol_b = min(2200, max(0, ol_ceil - approx_b)) if has_targets else max(0, ol_ceil - approx_b)
        if not raw_ol or rem_ol_b < 120:
            return []
        if len(json.dumps(raw_ol).encode("utf-8")) <= rem_ol_b:
            return raw_ol
        blk_lns = [int(m.group(1)) for b in hunks["blocks"] if (m := _ANCHOR_LINE_RE.match(str(b.get("lines") or "")))]
        picked, used_ol = [], 2
        for it in sorted(raw_ol, key=lambda x: min((abs((int(m.group(1)) if (m := _ANCHOR_LINE_RE.match(x)) else 0) - bl) for bl in blk_lns), default=(int(m.group(1)) if (m := _ANCHOR_LINE_RE.match(x)) else 0))):
            if used_ol + (add_b := len(it.encode("utf-8")) + 4) <= rem_ol_b:
                picked.append(it); used_ol += add_b
        return sorted(picked, key=lambda x: int(m.group(1)) if (m := _ANCHOR_LINE_RE.match(x)) else 0)
    except ValueError:
        return []


_build_chunk_target_hint = build_chunk_target_hint
_micro_prefilter_and_repack = micro_prefilter_and_repack
