"""Structural-boundary chunking, token estimation, and scope breadcrumbs.

Extracted from `planner.py` so token-fit math, AST/Markdown/INI/JSON/diff structural
unit splitting, and chunk packing live in one focused Layer-2 module.
"""
from __future__ import annotations

import ast
import math
import re
from dataclasses import dataclass, field
from typing import Any

from ._syntax_patterns import (
    DIFF_HUNK_RE as _DIFF_HUNK_RE,
    GENERIC_SYM_RE as _GENERIC_SYM_RE,
    INI_SEC_RE as _INI_SEC_RE,
    JSON_TOP_KEY_RE as _JSON_TOP_KEY_RE,
    LINE_NUM_CONTENT_RE as _LINE_NUM_RE,
    MD_HDR_RE as _MD_HDR_RE,
    MD_TABLE_SEP_RE as _MD_TABLE_SEP_RE,
    PY_HDR_RE as _PY_HDR_RE,
    SHELL_FN_RE as _SHELL_FN_RE,
)
from .capabilities import get_tier_profile

_BPE_ATOM_RE = re.compile(r"[A-Za-z_]{1,8}|[0-9]|[^\sA-Za-z0-9_]|\n| {2,4}")
_FILE_HDR_LINES_RE = re.compile(r"^(=== FILE: .+? )\(lines \d+-\d+ of ([^)]+)\)( ===)$")
_CODE_SUFFIXES = frozenset({".py", ".js", ".ts", ".tsx", ".jsx", ".rs", ".go", ".sh", ".bash", ".zsh", ".ps1", ".c", ".cc", ".cpp", ".h", ".hpp", ".java"})
_MD_SUFFIXES = frozenset({".md", ".mdx", ".rst"})
_CFG_SUFFIXES = frozenset({".toml", ".ini", ".cfg", ".conf"})


@dataclass
class ContextChunk:
    """One line-numbered, bounded text payload ready for a single inference call."""
    total_chunks: int
    text: str
    est_tokens: int
    raw_bytes: int
    slices: list[str] = field(default_factory=list)


def estimate_tokens(text: str, *, code_heavy: bool = False, bytes_per_token: float | None = None) -> int:
    """Calibrated token estimate (optional EMA bytes_per_token; default ~2.75 B/tok code, ~3.4 B/tok prose)."""
    if not text:
        return 0
    b_per_tok = float(bytes_per_token) if (bytes_per_token and bytes_per_token > 0) else (2.75 if code_heavy else 3.4)
    return max(1, math.ceil(len(text.encode("utf-8", errors="ignore")) / b_per_tok))


def _strip_line_prefix(ln: str) -> str:
    return m.group(2) if (m := _LINE_NUM_RE.match(ln)) else ln


def _line_range_bounds(part_lines: list[str]) -> tuple[int, int] | None:
    nums = [int(m.group(1)) for ln in part_lines if (m := _LINE_NUM_RE.match(ln))]
    return (nums[0], nums[-1]) if nums else None


def slice_label(label: str, part_lines: list[str]) -> str:
    b = _line_range_bounds(part_lines)
    return f"{label}#L{b[0]}-L{b[1]}" if b else f"{label}#L1-L{max(1, len(part_lines))}"


def _chunk_header(header: str, part_lines: list[str]) -> str:
    b = _line_range_bounds(part_lines)
    m = _FILE_HDR_LINES_RE.match(header) if b else None
    return f"{m.group(1)}(lines {b[0]}-{b[1]} of {m.group(2)}){m.group(3)}" if (b and m) else header


def _utf8_line_bytes(lines: list[str]) -> int:
    return sum(len(ln.encode("utf-8", errors="ignore")) + 1 for ln in lines)


def stable_fit_bpt(profile: Any) -> float:
    """Coarse-bucketed conservative B/tok ratio so minor EMA jitter never shifts chunk cuts or busts KV prefix caches."""
    raw = float(getattr(profile, "bytes_per_token", 3.1) or 3.1) * 0.90
    spec = get_tier_profile(getattr(profile, "tier", "M"))
    if raw < float(spec.bpt_low_max):
        return 2.30
    if raw < float(spec.bpt_mid_max):
        return 2.60
    return 3.00


def section_fit_bpt(base_fit_bpt: float, body_lines: list[str]) -> float:
    """Lower B/tok conservatively on BPE-dense JSON, Unicode, or digit/pipe-heavy tables."""
    sample = "\n".join(body_lines[:200])[:16000]
    if len(sample) < 128:
        return base_fit_bpt
    bpt = base_fit_bpt
    atoms = len(_BPE_ATOM_RE.findall(sample))
    if atoms > 0:
        atom_bpt = len(sample.encode("utf-8", errors="ignore")) / atoms
        if atom_bpt < 2.18:
            bpt = min(bpt, max(1.40, atom_bpt * 0.92))
    if (sum(1 for ch in sample if ch.isdigit() or ch == "|") / len(sample)) >= 0.16:
        bpt = min(bpt, 2.15)
    return bpt


def _cuts_to_units(cuts: list[int], total: int) -> list[tuple[int, int]]:
    pts = sorted({0, total, *(c for c in cuts if 0 < c < total)})
    return [(pts[i], pts[i + 1]) for i in range(len(pts) - 1) if pts[i + 1] > pts[i]]


def _python_node_cuts(raw_lines: list[str], nodes: list[ast.AST], offset: int = 0) -> list[int]:
    cuts: list[int] = []
    for node in nodes:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            s0 = min([node.lineno, *(d.lineno for d in node.decorator_list)]) - 1 + offset
            floor = cuts[-1] if cuts else offset
            while s0 > floor and raw_lines[s0 - 1].lstrip().startswith("#"):
                s0 -= 1
            cuts.extend((s0, (node.end_lineno or node.lineno) + offset))
    return cuts


def split_structural_units(body_lines: list[str], *, suffix: str = "", is_diff: bool = False) -> list[tuple[int, int]]:
    """Partition body_lines into contiguous, non-overlapping structural units (0 lines dropped)."""
    n = len(body_lines)
    if n == 0:
        return []
    if is_diff:
        return _cuts_to_units([i for i in range(1, n) if _DIFF_HUNK_RE.match(body_lines[i])], n)

    raw_lines = [_strip_line_prefix(ln) for ln in body_lines]
    suf = (suffix or "").lower()

    if suf == ".py":
        try:
            tree = ast.parse("\n".join(raw_lines))
            if (cuts := _python_node_cuts(raw_lines, list(tree.body))):
                return _cuts_to_units(cuts, n)
        except SyntaxError:
            pass
    elif suf in _MD_SUFFIXES:
        cuts, i, in_fence = [], 0, False
        while i < n:
            ln = raw_lines[i]
            if ln.strip().startswith(("```", "~~~")):
                cuts.append(i if not in_fence else i + 1)
                in_fence = not in_fence
            elif not in_fence:
                if _MD_HDR_RE.match(ln):
                    cuts.append(i)
                elif "|" in ln and (i + 1) < n and _MD_TABLE_SEP_RE.match(raw_lines[i + 1]):
                    cuts.append(i)
                    j = i + 2
                    while j < n and "|" in raw_lines[j] and raw_lines[j].strip():
                        j += 1
                    cuts.append(j)
                    i = j
                    continue
            i += 1
        if cuts:
            return _cuts_to_units(cuts, n)
    elif suf in _CFG_SUFFIXES:
        if (cuts := [i for i, ln in enumerate(raw_lines) if not ln.lstrip().startswith(("#", ";")) and _INI_SEC_RE.match(ln.strip())]):
            return _cuts_to_units(cuts, n)
    elif suf == ".json":
        if (cuts := [i for i, ln in enumerate(raw_lines) if _JSON_TOP_KEY_RE.match(ln)]):
            return _cuts_to_units(cuts, n)

    is_shell = suf in {".sh", ".bash", ".zsh"}
    if (sym_cuts := [i for i, ln in enumerate(raw_lines) if _GENERIC_SYM_RE.match(ln) or (is_shell and _SHELL_FN_RE.match(ln))]):
        return _cuts_to_units(sym_cuts, n)
    blank_cuts = [i + 1 for i in range(n - 1) if not raw_lines[i].strip() and raw_lines[i + 1].strip()]
    return _cuts_to_units(blank_cuts, n) if blank_cuts else [(0, n)]


def _subsplit_oversized_unit(
    body_lines: list[str], raw_lines: list[str], s: int, e: int, *, suffix: str, cap_bytes: int,
) -> list[tuple[int, int]]:
    """Refine one unit exceeding cap_bytes (class->methods -> blank lines -> lines; fail-closed on giant lines)."""
    if _utf8_line_bytes(body_lines[s:e]) <= cap_bytes:
        return [(s, e)]
    if suffix.lower() == ".py":
        try:
            tree = ast.parse("\n".join(raw_lines[s:e]))
            if len(tree.body) == 1 and isinstance(tree.body[0], ast.ClassDef):
                pts = sorted({s, e, *(c for c in _python_node_cuts(raw_lines, list(tree.body[0].body), offset=s) if s < c < e)})
                if len(pts) > 2:
                    out: list[tuple[int, int]] = []
                    for k in range(len(pts) - 1):
                        out.extend(_subsplit_oversized_unit(body_lines, raw_lines, pts[k], pts[k + 1], suffix="", cap_bytes=cap_bytes))
                    return out
        except SyntaxError:
            pass

    blank_pts = [s, *(i + 1 for i in range(s, e - 1) if not raw_lines[i].strip() and raw_lines[i + 1].strip()), e]
    pieces = [(blank_pts[k], blank_pts[k + 1]) for k in range(len(blank_pts) - 1) if blank_pts[k + 1] > blank_pts[k]] or [(s, e)]
    refined: list[tuple[int, int]] = []
    sub_cap = max(512, cap_bytes // 4)
    for ps, pe in pieces:
        if _utf8_line_bytes(body_lines[ps:pe]) <= cap_bytes:
            refined.append((ps, pe))
            continue
        cur, acc = ps, 0
        for i in range(ps, pe):
            lb = len(body_lines[i].encode("utf-8", errors="ignore")) + 1
            if lb > cap_bytes:
                raise ValueError(f"[UNSPLITTABLE_LINE] Single line exceeds chunk cap ({lb:,}B > {cap_bytes:,}B); use Wave 0 extract or handle natively.")
            if acc + lb > sub_cap and i > cur:
                refined.append((cur, i))
                cur, acc = i, lb
            else:
                acc += lb
        if cur < pe:
            refined.append((cur, pe))
    return refined


def _enclosing_scope_banner(
    raw_lines: list[str], eff_start: int, p_start: int, *, suffix: str, is_diff: bool = False,
) -> str:
    """Stateless upward scan on Chunk 2+: return non-numbered `# [in: ...]` only when primary line is mid-scope."""
    if is_diff or eff_start <= 0 or p_start >= len(raw_lines):
        return ""
    probe = next((k for k in range(p_start, len(raw_lines)) if raw_lines[k].strip()), len(raw_lines))
    if probe >= len(raw_lines):
        return ""
    suf = (suffix or "").lower()

    if suf in _MD_SUFFIXES:
        in_fence, last_h = False, None
        for k in range(probe):
            if raw_lines[k].strip().startswith(("```", "~~~")):
                in_fence = not in_fence
            elif not in_fence and (mh := _MD_HDR_RE.match(raw_lines[k])):
                last_h = (k, f"{mh.group(1)} {mh.group(2).strip()[:64]}")
        if in_fence:
            return "# [in: code fence]"
        parts: list[str] = []
        if not _MD_HDR_RE.match(raw_lines[probe]):
            if last_h and last_h[0] < eff_start:
                parts.append(last_h[1])
            if "|" in raw_lines[probe]:
                t_idx = probe
                while t_idx > 0 and "|" in raw_lines[t_idx - 1] and raw_lines[t_idx - 1].strip():
                    t_idx -= 1
                if t_idx < eff_start and (t_idx + 1) < len(raw_lines) and _MD_TABLE_SEP_RE.match(raw_lines[t_idx + 1]):
                    parts.append(f"table cols: {raw_lines[t_idx].strip()[:80]}")
        return f"# [in: {' | '.join(parts)[:130]}]" if parts else ""

    if suf in _CFG_SUFFIXES:
        if _INI_SEC_RE.match(raw_lines[probe].strip()):
            return ""
        for k in range(probe - 1, -1, -1):
            if not raw_lines[k].lstrip().startswith(("#", ";")) and (ms := _INI_SEC_RE.match(raw_lines[k].strip())):
                return f"# [in: [{ms.group(1).strip()[:120]}]]" if k < eff_start else ""
        return ""

    if suf in _CODE_SUFFIXES:
        min_ind = len(raw_lines[probe]) - len(raw_lines[probe].lstrip(" \t"))
        if min_ind <= 0:
            return ""
        hdr_re = _PY_HDR_RE if suf == ".py" else _GENERIC_SYM_RE
        is_sh = suf in {".sh", ".bash", ".zsh"}
        parents: list[str] = []
        for k in range(probe - 1, -1, -1):
            s_ln = raw_lines[k]
            if not s_ln.strip() or s_ln.lstrip().startswith("#"):
                continue
            ind = len(s_ln) - len(s_ln.lstrip(" \t"))
            if ind < min_ind and (hdr_re.match(s_ln) or (is_sh and _SHELL_FN_RE.match(s_ln))):
                min_ind = ind
                if k < eff_start:
                    parents.append(s_ln.strip().rstrip(":")[:72])
                    if len(parents) >= 2:
                        break
                if min_ind == 0:
                    break
        if parents:
            return f"# [in: {' > '.join(reversed(parents))[:130]}]"
    return ""


def pack_section_chunks(
    label: str, header: str, body_lines: list[str], *, suffix: str, is_diff: bool,
    chunk_tok_cap: int, fit_bpt: float, prompt_tok: int, overlap_lines: int = 6,
) -> list[ContextChunk]:
    """Pack one oversized section into structural chunks with same-file overlap & scope breadcrumbs."""
    if not body_lines:
        return []
    raw_lines = [_strip_line_prefix(ln) for ln in body_lines]
    cap_bytes_total = max(512, int(chunk_tok_cap * fit_bpt))
    hdr_bytes = len(header.encode("utf-8", errors="ignore")) + 1
    banner_reserve = 148 if not is_diff else 0
    body_cap_bytes = max(256, cap_bytes_total - hdr_bytes - banner_reserve)

    units = split_structural_units(body_lines, suffix=suffix, is_diff=is_diff)
    flat: list[tuple[int, int]] = []
    for s, e in units:
        flat.extend(_subsplit_oversized_unit(body_lines, raw_lines, s, e, suffix=suffix, cap_bytes=body_cap_bytes))

    out: list[ContextChunk] = []
    idx, prev_p_start = 0, -1
    max_ov_bytes = int(body_cap_bytes * 0.15)
    while idx < len(flat):
        p_start = flat[idx][0]
        eff_start = max(prev_p_start + 1, p_start - max(0, int(overlap_lines))) if out else p_start
        ov_bytes = _utf8_line_bytes(body_lines[eff_start:p_start])
        while eff_start < p_start and ov_bytes > max_ov_bytes:
            eff_start += 1
            ov_bytes = _utf8_line_bytes(body_lines[eff_start:p_start])

        banner = _enclosing_scope_banner(raw_lines, eff_start, p_start, suffix=suffix, is_diff=is_diff) if out else ""
        ban_bytes = (len(banner.encode("utf-8", errors="ignore")) + 1) if banner else 0
        eff_body_cap = max(256, cap_bytes_total - hdr_bytes - ban_bytes)

        cur_end = flat[idx][1]
        cur_bytes = ov_bytes + _utf8_line_bytes(body_lines[p_start:cur_end])
        while eff_start < p_start and cur_bytes > eff_body_cap:
            eff_start += 1
            cur_bytes = _utf8_line_bytes(body_lines[eff_start:cur_end])
        idx += 1
        while idx < len(flat):
            ns, ne = flat[idx]
            nb = _utf8_line_bytes(body_lines[ns:ne])
            if cur_bytes + nb <= eff_body_cap:
                cur_end = ne
                cur_bytes += nb
                idx += 1
            else:
                break

        part_body = body_lines[eff_start:cur_end]
        c_hdr = _chunk_header(header, part_body)
        chunk_lines = [c_hdr, *([banner] if banner else []), *part_body]
        c_text = "\n".join(chunk_lines)
        c_tok = prompt_tok + max(1, math.ceil(_utf8_line_bytes(chunk_lines) / fit_bpt))
        out.append(ContextChunk(0, c_text, c_tok, _utf8_line_bytes(part_body), [slice_label(label, part_body)]))
        prev_p_start = p_start
    return out
