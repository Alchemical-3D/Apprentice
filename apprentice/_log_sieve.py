"""Layer-0 zero-heavy-import streaming log sieve (pure `re`, `collections`, `_text_safety`).

Extracted from `extractors.py` so `post_tool_sieve.py` (PostToolUse hook fast path)
never pulls `extractors`, `grounding`, `safety`, `ast`, `subprocess`, `shutil`, or `tempfile`.
"""
from __future__ import annotations

import re
from collections import Counter, deque
from typing import Any

from ._text_safety import (
    ANSI_ESCAPE_RE,
    PRIVKEY_BEGIN_RE,
    PRIVKEY_END_RE,
    redact_extended_secrets,
)

# Single-pass split: check hard errors first, then tiny warn pattern (avoids double scan of big alternation).
_LOG_HARD_RE = re.compile(
    r'(?i)(?:"(?:error|partial|timeout|needs_review|fail(?:ed)?)"'
    r"|(?:Error|Exception)s?\b"
    r"|\b(?:error|fail(?:ed|ure)?|traceback|fatal|critical|panic(?:ked)?|timeout|violation(?:s)?)\b"
    r"|undefined reference\b|ld returned \d+ exit status|cannot find -l|^\s*E\s{2,})"
)
_LOG_WARN_RE = re.compile(r"\bwarn(?:ing)?\b", re.IGNORECASE)
_LOG_CTX_TRIG_RE = re.compile(
    r"(?i)(?:traceback\b|\bFAIL\b|\b(?:fatal|panic(?:ked)?)\b|(?:Error|Exception)(?:\s*\[[A-Za-z0-9_]+\])?:)"
)
_LOG_ROUTINE_RECORD_RE = re.compile(
    r'^(?:'
    r'(?:\[?\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}[^\s\]]*\]?\s+|\[\d{2}:\d{2}:\d{2}[^\]]*\]\s+)?'
    r'\[?(?:INFO|DEBUG|TRACE|NOTICE)\]?(?:\s|:|\[)'
    r'|\{.*"(?:level|lvl|severity)"\s*:\s*"(?:info|debug|trace|notice)"'
    r')',
    re.IGNORECASE,
)
_LOG_STEP_RE = re.compile(
    r"^\s*(?:\[STEP\b|CI FINAL STATUS|SUMMARY:|Ran\s+\d+\s+tests?\b|FAILED\s*\(|Found\s+\d+\s+errors?\b|={3,}\s+\d+\s+failed\b|={6,}\s*$)"
)
_LOG_TS_RE = re.compile(r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}[^\s\"']*")
_LOG_HEX_RE = re.compile(r"[0-9a-f]{8,}", re.IGNORECASE)
_LOG_NUM_RE = re.compile(r"\b\d+(?:\.\d+)?(?=\b|[a-zA-Z%])")

_LOG_QUERY_STOP = frozenset({
    "the", "and", "for", "from", "with", "that", "this", "what", "which", "where",
    "when", "how", "all", "every", "each", "list", "show", "find", "check", "error",
    "errors", "warn", "warning", "warnings", "lines", "line", "file", "files", "logs",
})


def _extract_log_query_terms(query: str, *, exclude_file: str = "") -> list[str]:
    if not query:
        return []
    excl = exclude_file.lower()
    seen: list[str] = []
    for raw in re.findall(r"[A-Za-z0-9_.-]{4,}", query):
        low = raw.lower().strip(".-")
        if len(low) < 4 or low in _LOG_QUERY_STOP or (excl and low in excl):
            continue
        if low not in seen:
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
    head_lim, tail_lim = max(12, max_lines // 3), max(16, max_lines - max(12, max_lines // 3) - 6)
    hard_head, hard_tail, warns, q_hits, steps = [], deque(maxlen=tail_lim), [], [], []
    primary_head: list[str] = []
    primary_tail: deque[str] = deque(maxlen=tail_lim)
    ctx_lines: list[str] = []
    shapes: Counter[str] = Counter()
    primary_shapes: Counter[str] = Counter()
    samples: dict[str, str] = {}
    hard_total = primary_total = warn_total = line_cnt = ctx_left = 0

    def _push_hard(item: str, *, is_primary: bool = True) -> None:
        nonlocal hard_total, primary_total
        hard_total += 1
        (hard_head if len(hard_head) < head_lim else hard_tail).append(item)
        if is_primary:
            primary_total += 1
            sig_p = _LOG_NUM_RE.sub("<N>", _LOG_HEX_RE.sub("<HEX>", _LOG_TS_RE.sub("<TS>", item.split(": ", 1)[-1][:120])))
            p_cnt = primary_shapes[sig_p]
            primary_shapes[sig_p] = p_cnt + 1
            if p_cnt < 2:
                (primary_head if len(primary_head) < head_lim else primary_tail).append(item)
        elif len(ctx_lines) < max_lines:
            ctx_lines.append(item)

    in_pem = False
    pem_skipped = 0
    for raw_ln in line_iter:
        line_cnt += 1
        if isinstance(raw_ln, (bytes, bytearray)):
            s = raw_ln[:2048].decode("utf-8", errors="replace")
        else:
            s = str(raw_ln)[:2048]
        if strip_ansi and "\x1b" in s:
            s = ANSI_ESCAPE_RE.sub("", s)
        s = s.replace("\x00", "").strip()
        if not s:
            ctx_left = 0
            continue
        if "PRIVATE KEY-----" in s and PRIVKEY_BEGIN_RE.search(s):
            in_pem = True
            pem_skipped = 0
            s = "[REDACTED:PRIVATE_KEY_BLOCK]"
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

        lbl_l = f"{loc_pfx}{line_offset + line_cnt}"
        if _LOG_HARD_RE.search(s):
            _push_hard(redact_extended_secrets(f"{lbl_l}: {s[:220]}"))
            if _LOG_CTX_TRIG_RE.search(s):
                ctx_left = 6
        elif _LOG_WARN_RE.search(s):
            warn_total += 1
            if len(warns) < 12:
                warns.append(redact_extended_secrets(f"{lbl_l}: {s[:220]}"))
        elif ctx_left > 0:
            if _LOG_ROUTINE_RECORD_RE.match(s):
                ctx_left = 0
            else:
                _push_hard(redact_extended_secrets(f"{lbl_l}: {s[:220]}"), is_primary=False)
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
    tot_flag = primary_total + warn_total
    return {
        "file": rel,
        "lines": line_cnt,
        "raw_bytes": st_size,
        "tail_only": truncated,
        "coverage": "partial" if partial else "complete",
        "flagged_lines": tot_flag,
        "unique_shapes": len(shapes),
        "items": items[:max_lines],
        "hard_head": hard_head,
        "hard_tail": list(hard_tail),
        "primary_head": primary_head,
        "primary_tail": list(primary_tail),
        "ctx_lines": ctx_lines,
        "steps": steps,
        "top_shapes": top_shapes,
        "summary": (
            f"CPU log sieve of {rel} ({st_size:,}B, {line_cnt}L{' tail' if truncated else ''}): "
            f"{tot_flag} error/warn lines, {len(shapes)} unique shapes."
        ),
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
    return sieve_byte_lines(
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
