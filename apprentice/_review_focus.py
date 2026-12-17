"""Layer-0 zero-heavy-import `+`-delimited `apprentice_review(focus=...)` parser.

Extracted from `review_compound.py` so `hook.py` parses review focus tokens
without importing `review_compound.py` or `concurrent.futures`.
"""
from __future__ import annotations

from dataclasses import dataclass

GPU_FOCUS_ALIASES = frozenset({"gpu", "critic", "second-eyes", "second_eyes"})
TEST_RUNNERS = frozenset({"unittest", "pytest"})


@dataclass(frozen=True)
class ParsedReviewFocus:
    """Normalized representation of `apprentice_review(focus=...)`."""

    raw: str
    is_compound: bool
    sub_focuses: tuple[str, ...]
    wants_gpu: bool
    wants_tests: bool
    wants_validators: bool
    wants_diff: bool
    tests_focus: str | None
    validators_focus: str | None
    normalized_focus: str
    gpu_focus: str | None = None


def _strip_matching_quotes(text: str) -> str:
    """Strip matching outer single/double quotes from a focus payload (unescaping `\"`/`\\` in double quotes)."""
    s = text.strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in ("'", '"'):
        inner = s[1:-1]
        if s[0] == '"':
            inner = inner.replace('\\"', '"').replace("\\\\", "\\")
        return inner.strip()
    return s


def _split_unquoted_plus(text: str) -> list[str]:
    """Split `text` on `+` outside single/double quotes (preserving escaped `\"` inside double quotes)."""
    parts: list[str] = []
    buf: list[str] = []
    quote: str | None = None
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if quote is not None:
            if quote == '"' and ch == "\\" and (i + 1) < n and text[i + 1] in ('"', "\\"):
                buf.append(ch)
                buf.append(text[i + 1])
                i += 2
                continue
            buf.append(ch)
            if ch == quote:
                quote = None
        elif ch in ("'", '"'):
            quote = ch
            buf.append(ch)
        elif ch == "+":
            parts.append("".join(buf))
            buf.clear()
        else:
            buf.append(ch)
        i += 1
    parts.append("".join(buf))
    return parts


def _parse_single_focus_token(segment: str) -> tuple[str, str] | None:
    """Recognize one structured focus token (`gpu[:constraint]`, `tests[:...]`, `validators[:...]`, `diff`)."""
    s = segment.strip()
    if not s:
        return None
    low = s.lower()
    if low in GPU_FOCUS_ALIASES:
        return "gpu", "gpu"
    for alias in GPU_FOCUS_ALIASES:
        if low.startswith(alias + ":"):
            rest = _strip_matching_quotes(s.split(":", 1)[1].strip())
            return "gpu", (f"gpu:{rest}" if rest else "gpu")
    if low == "diff":
        return "diff", "diff"
    for prefix in ("tests", "validators"):
        if low == prefix:
            return prefix, prefix
        if low.startswith(prefix + ":"):
            rest = s.split(":", 1)[1].strip()
            if prefix == "validators":
                # Always preserve ':' so empty validator selections (`validators:` / `validators: , `) fail closed!
                return prefix, f"validators:{rest}"
            return prefix, (f"{prefix}:{rest}" if rest else prefix)
    return None


def _merge_test_targets(parts: list[str]) -> str:
    """Merge deduplicated `tests:<targets>` payloads without duplicating a leading runner name."""
    merged: list[str] = []
    seen: set[str] = set()
    lead_runner: str | None = None
    for raw_part in parts:
        part = raw_part.strip()
        if not part:
            continue
        toks = part.split(None, 1)
        if toks and toks[0].lower() in TEST_RUNNERS:
            runner = toks[0].lower()
            if lead_runner is None:
                lead_runner = runner
            elif runner == lead_runner and len(toks) > 1:
                part = toks[1].strip()
        if part and part not in seen:
            seen.add(part)
            merged.append(part)
    return f"tests:{' '.join(merged)}" if merged else "tests"


def parse_review_focus(focus: str, *, deep: bool = False) -> ParsedReviewFocus:
    """Parse single, free-text, or `+`-delimited compound `focus` strings safely."""
    f_clean = (focus or "").strip()
    if not f_clean:
        wants_gpu = bool(deep)
        return ParsedReviewFocus(
            raw=f_clean,
            is_compound=False,
            sub_focuses=("gpu",) if wants_gpu else (),
            wants_gpu=wants_gpu,
            wants_tests=False,
            wants_validators=False,
            wants_diff=False,
            tests_focus=None,
            validators_focus=None,
            normalized_focus="",
        )

    raw_parts = _split_unquoted_plus(f_clean)
    if len(raw_parts) > 1:
        non_empty = [p.strip() for p in raw_parts if p.strip()]
        parsed = [_parse_single_focus_token(p) for p in non_empty] if non_empty else []
        if parsed and all(item is not None for item in parsed):
            order: list[str] = []
            gpu_parts: list[str] = []
            tests_parts: list[str] = []
            val_names: list[str] = []
            tests_bare = val_bare = val_explicit_empty = False
            for item in parsed:
                assert item is not None
                kind, canonical = item
                if kind not in order:
                    order.append(kind)
                if kind == "gpu":
                    if ":" in canonical:
                        g_rest = canonical.split(":", 1)[1].strip()
                        if g_rest and g_rest not in gpu_parts:
                            gpu_parts.append(g_rest)
                elif kind == "tests":
                    if ":" in canonical:
                        tests_parts.append(canonical.split(":", 1)[1].strip())
                    else:
                        tests_bare = True
                elif kind == "validators":
                    if ":" in canonical:
                        names = [x.strip() for x in canonical.split(":", 1)[1].split(",") if x.strip()]
                        if not names:
                            val_explicit_empty = True
                        for vn in names:
                            if vn not in val_names:
                                val_names.append(vn)
                    else:
                        val_bare = True

            gpu_focus = "; ".join(gpu_parts) if ("gpu" in order and gpu_parts) else None
            tests_focus = (
                ("tests" if (tests_bare and not tests_parts) else _merge_test_targets(tests_parts))
                if "tests" in order
                else None
            )
            validators_focus = (
                (
                    "validators:"
                    if val_explicit_empty
                    else ("validators" if (val_bare or not val_names) else f"validators:{','.join(val_names)}")
                )
                if "validators" in order
                else None
            )
            norm_parts = [
                (f"gpu:{gpu_focus}" if gpu_focus else "gpu")
                if k == "gpu"
                else (
                    tests_focus
                    if (k == "tests" and tests_focus)
                    else (validators_focus if (k == "validators" and validators_focus) else k)
                )
                for k in order
            ]
            return ParsedReviewFocus(
                raw=f_clean,
                is_compound=(len(order) >= 2),
                sub_focuses=tuple(order),
                wants_gpu=("gpu" in order),
                wants_tests=("tests" in order),
                wants_validators=("validators" in order),
                wants_diff=("diff" in order),
                tests_focus=tests_focus,
                validators_focus=validators_focus,
                normalized_focus="+".join(norm_parts),
                gpu_focus=gpu_focus,
            )

    if (single := _parse_single_focus_token(f_clean)) is not None:
        kind, canonical = single
        gpu_focus = (canonical.split(":", 1)[1].strip() or None) if (kind == "gpu" and ":" in canonical) else None
        return ParsedReviewFocus(
            raw=f_clean,
            is_compound=False,
            sub_focuses=(kind,),
            wants_gpu=(kind == "gpu"),
            wants_tests=(kind == "tests"),
            wants_validators=(kind == "validators"),
            wants_diff=(kind == "diff"),
            tests_focus=canonical if kind == "tests" else None,
            validators_focus=canonical if kind == "validators" else None,
            normalized_focus=canonical,
            gpu_focus=gpu_focus,
        )

    return ParsedReviewFocus(
        raw=f_clean,
        is_compound=False,
        sub_focuses=(),
        wants_gpu=False,
        wants_tests=False,
        wants_validators=False,
        wants_diff=False,
        tests_focus=None,
        validators_focus=None,
        normalized_focus=f_clean,
    )
