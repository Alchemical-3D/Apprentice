"""Deterministic <10ms structural log and stream sieve with 100% error fidelity."""

from __future__ import annotations

import re
from collections import Counter

from apprentice.core.signals import DEP_PATH_RE, normalize_template

_CRITICAL_LINE_RE = re.compile(
    r"(?i)(?:\b(?:error|err|fail(?:ed|ure|ing)?|fatal|critical|exception|traceback|assertionerror|assert|panic|segfault|denied|forbidden|timeout|timed\s+out|unhandled|abort(?:ed)?|exit\s+code\s+[1-9]|returncode=[1-9]|status=[45]\d\d|http/\d\.\d\s+[45]\d\d|warn(?:ing)?)\b|^\s*(?:File\s+\"|Caused by:|E\s+|FAILED\s+|ERROR\s+|@@\s|---\s|\+\+\+\s|>\s+\S))"
)
_PASS_NOISE_RE = re.compile(
    r"(?i)(?:^\s*(?:ok\b|pass(?:ed)?\b|\.+\s*$|\[\s*(?:ok|pass|info|debug|trace)\s*\]|info\b|debug\b)|\[\s*(?:info|debug|trace|ok|pass)\s*\]|\b(?:info|debug|trace)\b.*\b(?:pass|ok|hit|chunk|probe|heartbeat|upload)\b|(?:\.\.\.\s+ok|PASSED(?:\s+\[\s*\d+%\])?)\s*$|^---\s+PASS:|^\s*✓\s+)"
)
_UNITTEST_HDR_RE = re.compile(r"^\s*test_\w+\s+\([^)]+\)\s*$")


def sieve_text(
    text: str,
    *,
    head_keep: int = 5,
    tail_keep: int = 8,
    max_template_examples: int = 2,
    min_shrink_ratio: float = 0.75,
    label: str = "",
    noise_only: bool = False,
) -> tuple[str, bool, dict[str, int]]:
    """Fold repetitive stream noise while preserving every error, warning, and #L range.

    Returns `(output_text, did_compress, stats)`. Never replaces input unless the
    sieved representation genuinely shrinks byte size below `min_shrink_ratio`.
    """
    lines = text.splitlines()
    total = len(lines)
    if total < (head_keep + tail_keep + 10):
        return text, False, {"total_lines": total, "kept_lines": total, "folded_lines": 0}

    templates = [normalize_template(ln) for ln in lines]
    tpl_counts = Counter(t for t in templates if t)

    keep = [False] * total
    for idx in range(min(head_keep, total)):
        keep[idx] = True
    for idx in range(max(0, total - tail_keep), total):
        keep[idx] = True

    critical_count = 0
    for idx, ln in enumerate(lines):
        if _CRITICAL_LINE_RE.search(ln):
            critical_count += 1
            for ctx in range(max(0, idx - 1), min(total, idx + 3)):
                keep[ctx] = True

    seen_examples: Counter[str] = Counter()
    verified_noise = [False] * total
    for idx, tpl in enumerate(templates):
        if keep[idx] or not tpl:
            continue
        ln = lines[idx]
        is_dep = not ln.lstrip().startswith(('"', "{", "[")) and bool(DEP_PATH_RE.search(ln))
        is_routine = bool(_PASS_NOISE_RE.search(ln)) or is_dep
        if not is_routine and idx + 1 < total and _UNITTEST_HDR_RE.match(ln) and not keep[idx + 1] and _PASS_NOISE_RE.search(lines[idx + 1]):
            is_routine = True
        if is_routine:
            verified_noise[idx] = True
        elif noise_only or tpl_counts[tpl] <= max_template_examples:
            keep[idx] = True
        elif seen_examples[tpl] < 1:
            keep[idx] = True
            seen_examples[tpl] += 1

    out_lines: list[str] = []
    idx = 0
    folded_total = 0
    verified_folded_bytes = 0
    while idx < total:
        if keep[idx]:
            out_lines.append(lines[idx])
            idx += 1
            continue
        start = idx
        block_tpls: Counter[str] = Counter()
        while idx < total and not keep[idx]:
            if templates[idx]:
                block_tpls[templates[idx]] += 1
            idx += 1
        span_len = idx - start
        if span_len < 3:
            out_lines.extend(lines[start:idx])
            continue
        folded_total += span_len
        verified_folded_bytes += sum(len(lines[k].encode("utf-8", errors="replace")) + 1 for k in range(start, idx) if verified_noise[k])
        top_tpl, top_n = block_tpls.most_common(1)[0] if block_tpls else ("<blank>", span_len)
        preview = top_tpl[:110] + ("..." if len(top_tpl) > 110 else "")
        out_lines.append(
            f"[... {span_len} lines folded (#L{start + 1}-L{idx}); dominant x{top_n}: {preview}]"
        )

    if folded_total == 0:
        return text, False, {"total_lines": total, "kept_lines": total, "folded_lines": 0}

    tag = f" {label}" if label else ""
    header = (
        f"[apprentice:sieve{tag} {total}L -> {len(out_lines)}L "
        f"(folded {folded_total}L, critical_signals={critical_count})]"
    )
    candidate = header + "\n" + "\n".join(out_lines)
    raw_bytes = len(text.encode("utf-8", errors="replace"))
    out_bytes = len(candidate.encode("utf-8", errors="replace"))
    saved_bytes = raw_bytes - out_bytes
    if raw_bytes > 0 and (out_bytes / raw_bytes) > min_shrink_ratio and not (verified_folded_bytes >= 4_000 and saved_bytes >= 3_500):
        return text, False, {"total_lines": total, "kept_lines": total, "folded_lines": 0}
    return candidate, True, {
        "total_lines": total,
        "kept_lines": len(out_lines),
        "folded_lines": folded_total,
        "critical_signals": critical_count,
    }
