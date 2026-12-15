"""Layer-0 zero-heavy-import structural syntax patterns, diff parsers & water-filling math.

Shared cleanly across `extractors`, `grounding`, `planner`, `read_pipeline`,
`validators`, `review_critic`, and `review_compound` with zero private-symbol coupling.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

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
