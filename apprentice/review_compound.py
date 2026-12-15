"""Compound `+`-delimited `apprentice_review(focus=...)` parsing, concurrent execution & verdict aggregation.

Combines deterministic sub-focuses (`tests[:...]`, `validators[:...]`, `diff`)
with local GPU diff review (`gpu`) in one call with zero new MCP tools or parameters:
  - Zero heavy top-level imports so `hook.py` can lazily import `parse_review_focus`
    without pulling `grounding`, `sprint`, or `validators` into hook fast paths.
  - Concurrent CPU + GPU overlap via `ThreadPoolExecutor(max_workers=2)`.
  - Strict fail-closed verdict aggregation (`gpu_reviewed: bool`, `all_passed=False`
    whenever a requested GPU review did not complete or any sub-focus failed/alerted).
  - Deterministic UTF-8 wire-budget compaction (`<= 8,540 B` pre-MCP reserve -> `<= 8,800 B`
    final MCP wire) with multi-surface secret/PEM/BiDi/ANSI/injection-tag firewall.
  - 100% backward-compatible with all single-focus and free-text focus strings.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import time
from typing import Any, Callable

from ._text_safety import (
    INJECTION_TAG_RE as _INJECTION_TAG_RE,
    redact_extended_secrets as _redact_extended_secrets,
    sanitize_untrusted_label,
    strip_ansi_and_ctrl as _strip_ansi_and_ctrl,
    strip_bidi_and_invisible as _strip_bidi_and_invisible,
    strip_private_key_blocks_bytes as _strip_private_key_blocks,
)

_GPU_FOCUS_ALIASES = frozenset({"gpu", "critic", "second-eyes", "second_eyes"})
_TEST_RUNNERS = frozenset({"unittest", "pytest"})
_DEGRADED_GPU_STATUSES = frozenset({"degraded", "handoff_to_cloud", "wave_disabled"})

MAX_COMPOUND_WIRE_BYTES = 8800
MAX_COMPOUND_FINDINGS_WIRE = 16
MAX_COMPOUND_SUMMARY_CHARS = 220
MAX_COMPOUND_TEST_FAILURES_BYTES = 1800
MAX_COMPOUND_VAL_TAIL_BYTES = 800
MAX_COMPOUND_VAL_TOTAL_TAIL_BYTES = 1200
MAX_COMPOUND_DIFF_PREVIEW_CHARS = 2400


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
    """Recognize one structured focus token (`gpu`, `tests[:...]`, `validators[:...]`, `diff`)."""
    s = segment.strip()
    if not s:
        return None
    low = s.lower()
    if low in _GPU_FOCUS_ALIASES:
        return "gpu", "gpu"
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
        if toks and toks[0].lower() in _TEST_RUNNERS:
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
    """Parse single, free-text, or `+`-delimited compound `focus` strings safely.

    Structured compound mode activates ONLY when EVERY non-empty `+`-delimited
    segment matches a recognized token (`gpu`/`critic`/`second-eyes`, `tests[:...]`,
    `validators[:...]`, `diff`). Free-text strings containing `+` fall through
    untouched to single-focus CPU review.
    """
    f_clean = (focus or "").strip()
    if not f_clean:
        wants_gpu = bool(deep)
        return ParsedReviewFocus(
            raw=f_clean, is_compound=False,
            sub_focuses=("gpu",) if wants_gpu else (),
            wants_gpu=wants_gpu, wants_tests=False, wants_validators=False, wants_diff=False,
            tests_focus=None, validators_focus=None, normalized_focus="",
        )

    raw_parts = _split_unquoted_plus(f_clean)
    if len(raw_parts) > 1:
        non_empty = [p.strip() for p in raw_parts if p.strip()]
        parsed = [_parse_single_focus_token(p) for p in non_empty] if non_empty else []
        if parsed and all(item is not None for item in parsed):
            order: list[str] = []
            tests_parts: list[str] = []
            val_names: list[str] = []
            tests_bare = val_bare = val_explicit_empty = False
            for item in parsed:
                assert item is not None
                kind, canonical = item
                if kind not in order:
                    order.append(kind)
                if kind == "tests":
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

            tests_focus = (
                ("tests" if (tests_bare and not tests_parts) else _merge_test_targets(tests_parts))
                if "tests" in order else None
            )
            validators_focus = (
                (
                    "validators:"
                    if val_explicit_empty
                    else ("validators" if (val_bare or not val_names) else f"validators:{','.join(val_names)}")
                )
                if "validators" in order else None
            )
            norm_parts = [
                tests_focus if (k == "tests" and tests_focus)
                else (validators_focus if (k == "validators" and validators_focus) else k)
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
            )

    if (single := _parse_single_focus_token(f_clean)) is not None:
        kind, canonical = single
        return ParsedReviewFocus(
            raw=f_clean, is_compound=False, sub_focuses=(kind,),
            wants_gpu=(kind == "gpu"), wants_tests=(kind == "tests"),
            wants_validators=(kind == "validators"), wants_diff=(kind == "diff"),
            tests_focus=canonical if kind == "tests" else None,
            validators_focus=canonical if kind == "validators" else None,
            normalized_focus=canonical,
        )

    return ParsedReviewFocus(
        raw=f_clean, is_compound=False, sub_focuses=(),
        wants_gpu=False, wants_tests=False, wants_validators=False, wants_diff=False,
        tests_focus=None, validators_focus=None, normalized_focus=f_clean,
    )


def _clean_wire_text(text: str, *, keep_newlines: bool = False) -> str:
    """Strip ANSI/BiDi/control chars, scrub multiline PEM blocks & extended secrets, and strip injection tags."""
    raw = _strip_bidi_and_invisible(_strip_ansi_and_ctrl(str(text or ""), keep_newlines=True))
    if "PRIVATE KEY-----" in raw:
        raw = _strip_private_key_blocks(raw.encode("utf-8", errors="replace")).decode("utf-8", errors="replace")
    raw = _redact_extended_secrets(raw)
    raw = _INJECTION_TAG_RE.sub("[STRIPPED:TAG]", raw)
    if not keep_newlines:
        raw = raw.replace("\r", " ").replace("\n", " ")
    return raw


def _trim_text(text: str, max_chars: int = MAX_COMPOUND_SUMMARY_CHARS) -> str:
    clean = " ".join(_clean_wire_text(text, keep_newlines=False).split())
    if len(clean) <= max_chars:
        return clean
    return clean[: max(16, max_chars - 3)].rstrip() + "..."


def _cap_utf8_lines(lines: list[Any], max_bytes: int, *, min_lines: int = 1) -> list[str]:
    """Scrub line-split PEM blocks/secrets/BiDi/ANSI/tags and bound diagnostic lines strictly to `max_bytes` UTF-8."""
    str_lines = [str(ln) for ln in lines]
    if any("PRIVATE KEY-----" in ln for ln in str_lines):
        joined = _strip_bidi_and_invisible(_strip_ansi_and_ctrl("\n".join(str_lines), keep_newlines=True))
        scrubbed = _strip_private_key_blocks(joined.encode("utf-8", errors="replace")).decode("utf-8", errors="replace")
        str_lines = scrubbed.splitlines()
    kept: list[str] = []
    used = 0
    truncated = False
    for idx, line in enumerate(str_lines):
        s = _clean_wire_text(line, keep_newlines=False)
        raw = s.encode("utf-8", errors="ignore")
        if idx < min_lines and len(raw) > max_bytes:
            s = raw[: max(40, max_bytes - 20)].decode("utf-8", errors="ignore").rstrip() + "..."
            kept.append(s)
            truncated = True
            break
        b = len(raw) + 1
        if used + b > max_bytes:
            truncated = True
            break
        kept.append(s)
        used += b
    if truncated:
        kept.append("... [truncated]")
    return kept


def _cap_tail_str(text: str, max_bytes: int) -> str:
    clean = _clean_wire_text(str(text or ""), keep_newlines=True)
    raw = clean.encode("utf-8", errors="ignore")
    if len(raw) <= max_bytes:
        return clean
    keep_b = max(32, max_bytes - 18)
    return "... [truncated]\n" + raw[-keep_b:].decode("utf-8", errors="ignore")


def _compact_tests_for_compound(
    tests_res: dict[str, Any], *, max_failure_bytes: int = MAX_COMPOUND_TEST_FAILURES_BYTES,
) -> dict[str, Any]:
    """Return a non-mutating secret-redacted copy of `tests_res` with bounded failure tracebacks."""
    out = dict(tests_res)
    if isinstance(out.get("receipt"), str):
        out["receipt"] = _trim_text(out["receipt"], 250)
    failures = out.get("failures")
    if isinstance(failures, list) and failures:
        out["failures"] = _cap_utf8_lines(failures, max_failure_bytes, min_lines=1)
    return out


def _compact_validators_for_compound(
    val_res: dict[str, Any],
    *,
    per_row_bytes: int = MAX_COMPOUND_VAL_TAIL_BYTES,
    total_tail_bytes: int = MAX_COMPOUND_VAL_TOTAL_TAIL_BYTES,
) -> dict[str, Any]:
    """Return a non-mutating secret-redacted copy of `val_res` with per-row and cumulative tail caps."""
    out = dict(val_res)
    if isinstance(out.get("error"), str):
        out["error"] = _trim_text(out["error"], 250)
    if isinstance(out.get("message"), str):
        out["message"] = _trim_text(out["message"], 220)
    rows = out.get("results")
    if isinstance(rows, list):
        slim_rows: list[dict[str, Any]] = []
        used_tail = 0
        for row in rows:
            if not isinstance(row, dict):
                continue
            r = dict(row)
            if isinstance(r.get("receipt"), str):
                r["receipt"] = _trim_text(r["receipt"], 220)
            if isinstance(r.get("tail"), str):
                rem = max(0, total_tail_bytes - used_tail)
                if rem < 48:
                    r["tail"] = "... [truncated]"
                else:
                    capped = _cap_tail_str(r["tail"], min(per_row_bytes, rem))
                    used_tail += len(capped.encode("utf-8", errors="ignore"))
                    r["tail"] = capped
            slim_rows.append(r)
        out["results"] = slim_rows
    return out


def _sanitize_gpu_review_for_compound(gpu_review: dict[str, Any]) -> dict[str, Any]:
    """Return a non-mutating copy of `gpu_review` with secrets redacted & untrusted directives neutralized."""
    out = dict(gpu_review)
    for k in ("summary", "reason", "error"):
        if isinstance(out.get(k), str):
            out[k] = sanitize_untrusted_label(out[k], max_chars=240)
    if isinstance(out.get("findings"), list):
        clean_f: list[Any] = []
        for f in out["findings"]:
            if not isinstance(f, dict):
                continue
            item = dict(f)
            if isinstance(item.get("file"), str):
                item["file"] = _clean_wire_text(item["file"], keep_newlines=False)[:200]
            if isinstance(item.get("quote"), str):
                item["quote"] = _clean_wire_text(item["quote"], keep_newlines=False)[:240]
            if isinstance(item.get("finding"), str):
                item["finding"] = sanitize_untrusted_label(item["finding"], max_chars=200)
            clean_f.append(item)
        out["findings"] = clean_f
    return out


def _build_validator_summary(val_res: dict[str, Any]) -> str:
    if val_res.get("error"):
        return _trim_text(f"FAIL: {val_res['error']}")
    if not val_res.get("configured"):
        return _trim_text(str(val_res.get("message") or "No user validators configured."))
    rows = [r for r in (val_res.get("results") or []) if isinstance(r, dict)]
    if not rows:
        return "PASS: 0 validators executed."
    failed = [r for r in rows if not r.get("ok")]
    chosen = failed if failed else rows
    parts = [str(r.get("receipt") or f"{'FAIL' if failed else 'PASS'} [{r.get('name', '?')}]") for r in chosen[:3]]
    more = f" (+{len(chosen) - 3} more)" if len(chosen) > 3 else ""
    prefix = f"{len(failed)}/{len(rows)} validator(s) failed: " if failed else ""
    return _trim_text(f"{prefix}{'; '.join(parts)}{more}")


def _build_gpu_summary(gpu_review: dict[str, Any]) -> str:
    st = str(gpu_review.get("status") or "error")
    for key in ("summary", "reason", "error"):
        if gpu_review.get(key):
            txt = str(gpu_review[key])
            return _trim_text(txt if key == "summary" else f"{st}: {txt}")
    return _trim_text(f"gpu_review: {st}")


def _build_diff_summary(cpu_checks: dict[str, Any]) -> str:
    gd = cpu_checks.get("git_diff") if isinstance(cpu_checks, dict) else None
    if not isinstance(gd, dict) or not gd.get("has_changes"):
        return "no_git_diff_changes"
    total_f = len(gd.get("files") or []) + int(gd.get("files_more") or 0)
    return _trim_text(f"{total_f} file(s) (+{int(gd.get('added_lines') or 0)}/-{int(gd.get('removed_lines') or 0)})")


def _build_merged_findings(
    *,
    cpu_checks: dict[str, Any],
    alerts: list[str],
    tests_res: dict[str, Any] | None,
    val_res: dict[str, Any] | None,
    gpu_review: dict[str, Any] | None,
) -> tuple[list[dict[str, Any]], int]:
    """Merge structured findings across all active sub-focuses with strict wire count capping."""
    merged: list[dict[str, Any]] = []

    if gpu_review:
        for f in gpu_review.get("findings") or []:
            if isinstance(f, dict):
                merged.append({
                    "source": "gpu",
                    "file": _clean_wire_text(str(f.get("file") or ""), keep_newlines=False)[:200],
                    "start_line": int(f.get("start_line") or 0),
                    "end_line": int(f.get("end_line") or 0),
                    "severity": str(f.get("severity") or "warn"),
                    "finding": sanitize_untrusted_label(str(f.get("finding") or ""), max_chars=180),
                })

    if isinstance(cpu_checks, dict) and not cpu_checks.get("ok"):
        for key, label in (("py_syntax_errors", "syntax_error"), ("json_errors", "json_error")):
            for err in (cpu_checks.get(key) or [])[:4]:
                merged.append({"source": "cpu_checks", "severity": "error", "finding": _trim_text(f"{label}: {err}", 180)})
        for hit in (cpu_checks.get("secret_hits") or [])[:4]:
            loc = f"{hit.get('file', '')}:L{hit.get('line', 0)}" if isinstance(hit, dict) else str(hit)
            merged.append({"source": "cpu_checks", "severity": "error", "finding": _trim_text(f"secret_hit: {loc}", 180)})

    if tests_res is not None and not tests_res.get("ok"):
        merged.append({"source": "tests", "severity": "error", "finding": _trim_text(str(tests_res.get("receipt") or "Tests failed."), 200)})

    if val_res is not None and not val_res.get("ok"):
        if val_res.get("error"):
            merged.append({"source": "validators", "severity": "error", "finding": _trim_text(str(val_res["error"]), 200)})
        else:
            for row in (val_res.get("results") or []):
                if isinstance(row, dict) and not row.get("ok"):
                    merged.append({
                        "source": "validators", "severity": "error",
                        "finding": _trim_text(str(row.get("receipt") or f"Validator {row.get('name', '?')} failed."), 200),
                    })

    for alert in alerts:
        merged.append({"source": "security", "severity": "warn", "finding": _trim_text(str(alert), 200)})

    if len(merged) <= MAX_COMPOUND_FINDINGS_WIRE:
        return merged, 0
    return merged[:MAX_COMPOUND_FINDINGS_WIRE], len(merged) - MAX_COMPOUND_FINDINGS_WIRE


def is_gpu_reviewed(gpu_review: dict[str, Any] | None) -> bool:
    """Return True strictly when a requested GPU diff review ran to completion (`status == 'ok'`)."""
    return isinstance(gpu_review, dict) and str(gpu_review.get("status") or "") == "ok"


def compute_compound_verdict(
    *,
    cpu_checks: dict[str, Any],
    alerts: list[str],
    tests_res: dict[str, Any] | None,
    val_res: dict[str, Any] | None,
    gpu_review: dict[str, Any] | None,
) -> tuple[str, bool, str, list[str]]:
    """Compute fail-closed `(verdict, all_passed, top_status, failure_reasons)` across all sub-focuses.

    Fail-closed honesty (`BUG-S1-03` / `TD-05`): whenever `gpu` was explicitly requested
    (`gpu_review is not None`) and did NOT complete review (`degraded`, `handoff_to_cloud`,
    `wave_disabled`, `skipped_0gpu`, `partial`, `busy`, `timeout`, `error`, or unknown status),
    `all_passed` is strictly `False` so an unreviewed risky diff is NEVER masked as cleared.
    Only `status == 'ok'` (clean) or `status == 'skipped'` (no risky code diff to review)
    can clear `all_passed=True`.
    """
    hard_failures: list[str] = []
    attention_reasons: list[str] = []
    gpu_state_note: str | None = None
    gpu_unreviewed_reason: str | None = None
    gpu_degraded_status = False

    if not bool(cpu_checks.get("ok")):
        hard_failures.append("cpu_checks:failed")
    if tests_res is not None and not bool(tests_res.get("ok")):
        hard_failures.append("tests:failed")
    if val_res is not None and not bool(val_res.get("ok")):
        hard_failures.append("validators:failed")
    if alerts:
        attention_reasons.append("security_alerts")

    if gpu_review is not None:
        gst = str(gpu_review.get("status") or "error")
        fnds = [f for f in (gpu_review.get("findings") or []) if isinstance(f, dict)]
        err_c = sum(1 for f in fnds if f.get("severity") == "error")
        warn_c = sum(1 for f in fnds if f.get("severity") == "warn")
        if err_c > 0:
            hard_failures.append(f"gpu:{err_c}_error_finding(s)")
        if gst in {"error", "timeout"}:
            hard_failures.append(f"gpu:{gst}")
            gpu_degraded_status = True
        elif gst in {"partial", "busy"}:
            attention_reasons.append(f"gpu:{gst}")
            gpu_degraded_status = True
        elif gst == "skipped_0gpu":
            gpu_state_note = "skipped_0gpu"
            gpu_unreviewed_reason = "gpu:skipped_0gpu"
            gpu_degraded_status = True
        elif gst in _DEGRADED_GPU_STATUSES:
            gpu_state_note = "degraded"
            gpu_unreviewed_reason = f"gpu:{gst}"
            gpu_degraded_status = True
        elif gst not in {"ok", "skipped"}:
            attention_reasons.append(f"gpu:unknown_status({gst[:32]})")
            gpu_degraded_status = True
        if warn_c > 0:
            attention_reasons.append(f"gpu:{warn_c}_warn_finding(s)")

    failure_reasons = [*hard_failures, *attention_reasons]
    if gpu_unreviewed_reason and gpu_unreviewed_reason not in failure_reasons:
        failure_reasons.append(gpu_unreviewed_reason)

    if hard_failures:
        return "failed", False, ("partial" if gpu_degraded_status else "ok"), failure_reasons
    if attention_reasons:
        return "needs_attention", False, ("partial" if gpu_degraded_status else "ok"), failure_reasons
    if gpu_state_note == "degraded":
        return "degraded", False, "partial", failure_reasons
    if gpu_state_note == "skipped_0gpu":
        return "passed_0gpu", False, "partial", failure_reasons
    return "passed", True, "ok", []


def _bound_cpu_diff_preview(
    cpu_checks: dict[str, Any], *, keep_preview: bool, max_chars: int = MAX_COMPOUND_DIFF_PREVIEW_CHARS,
) -> dict[str, Any]:
    """Redact secrets and strip or cap `cpu_checks.git_diff.sections` for compound wire safety."""
    if not isinstance(cpu_checks, dict):
        return cpu_checks
    from .validators import compact_cpu_checks_diff

    clean_cc = dict(cpu_checks)
    for err_k in ("py_syntax_errors", "json_errors"):
        if isinstance(clean_cc.get(err_k), list) and clean_cc[err_k]:
            clean_cc[err_k] = [_clean_wire_text(str(e), keep_newlines=False)[:220] for e in clean_cc[err_k][:10]]
    if not keep_preview:
        return compact_cpu_checks_diff(clean_cc)
    gd = clean_cc.get("git_diff")
    if not isinstance(gd, dict) or not isinstance(gd.get("sections"), list):
        return clean_cc
    kept_secs: list[dict[str, Any]] = []
    used = 0
    trunc = bool(gd.get("truncated"))
    for sec in gd["sections"]:
        if not isinstance(sec, dict):
            continue
        body = _clean_wire_text(str(sec.get("diff") or ""), keep_newlines=True)
        if used + len(body) > max_chars:
            room = max(0, max_chars - used)
            if room >= 120:
                kept_secs.append({**sec, "truncated": True, "diff": body[:room] + "\n... [diff preview truncated]"})
            trunc = True
            break
        used += len(body)
        kept_secs.append({**sec, "diff": body})
    return {**clean_cc, "git_diff": {**gd, "truncated": trunc, "sections": kept_secs}}


def _over_budget(resp: dict[str, Any], max_bytes: int) -> bool:
    from .grounding import serialized_utf8_bytes, slim_wire_dict

    return serialized_utf8_bytes(resp) > max_bytes or serialized_utf8_bytes(slim_wire_dict(resp)) > max_bytes


def enforce_compound_wire_budget(
    resp: dict[str, Any], *, max_bytes: int = MAX_COMPOUND_WIRE_BYTES,
) -> dict[str, Any]:
    """Progressively compact a compound review envelope so serialized UTF-8 JSON stays `<= max_bytes`.

    Never drops mandatory truth fields (`status`, `verdict`, `all_passed`, `gpu_reviewed`,
    `failure_reasons`, `security_alerts`, `tests.ok`, `validators.ok`) and always marks
    `wire_capped=True` with explicit omitted counts when trimming occurs.
    """
    from .grounding import measure_slim_wire_bytes, serialized_utf8_bytes, slim_wire_dict, trim_to_wire_budget
    from .validators import compact_cpu_checks_diff

    if not _over_budget(resp, max_bytes):
        return resp

    out = dict(resp)
    out["wire_capped"] = True
    cr = dict(out.get("compound_results") or {})
    cr["wire_capped"] = True
    out["compound_results"] = cr

    # Pass 1: Deduplicate GPU mirror in compound_results.findings & slim verbose multi-file metadata
    gr = dict(out["gpu_review"]) if isinstance(out.get("gpu_review"), dict) else None
    if gr is not None:
        if isinstance(gr.get("file_results"), list):
            non_ok = [r for r in gr["file_results"] if isinstance(r, dict) and r.get("status") != "ok"]
            if non_ok:
                gr["file_results"] = non_ok[:4]
            else:
                gr.pop("file_results", None)
        if isinstance(gr.get("skipped_files"), list) and len(gr["skipped_files"]) > 5:
            om = len(gr["skipped_files"]) - 5
            gr["skipped_files"] = gr["skipped_files"][:5]
            gr["skipped_files_more"] = int(gr.get("skipped_files_more") or 0) + om
        out["gpu_review"] = gr
        if isinstance(cr.get("findings"), list) and isinstance(gr.get("findings"), list) and gr["findings"]:
            non_gpu = [f for f in cr["findings"] if not (isinstance(f, dict) and f.get("source") == "gpu")]
            gpu_f = [f for f in cr["findings"] if isinstance(f, dict) and f.get("source") == "gpu"]
            kept_gpu = gpu_f[:3]
            dropped = len(gpu_f) - len(kept_gpu)
            if dropped > 0:
                cr["findings"] = [*kept_gpu, *non_gpu]
                cr["findings_more"] = int(cr.get("findings_more") or 0) + dropped
                out["compound_results"] = cr

    # Pass 2: Shrink or drop inline git_diff preview sections
    if _over_budget(out, max_bytes) and isinstance(out.get("cpu_checks"), dict):
        out["cpu_checks"] = _bound_cpu_diff_preview(out["cpu_checks"], keep_preview=True, max_chars=800)
    if _over_budget(out, max_bytes) and isinstance(out.get("cpu_checks"), dict):
        cc_slim = compact_cpu_checks_diff(out["cpu_checks"])
        if isinstance(cc_slim.get("git_diff"), dict):
            cc_slim["git_diff"] = {**cc_slim["git_diff"], "diff_preview_omitted": True}
        out["cpu_checks"] = cc_slim

    # Pass 3: Compact GPU finding quotes & prioritize error findings before trimming count
    if _over_budget(out, max_bytes) and isinstance(out.get("gpu_review"), dict):
        gr = dict(out["gpu_review"])
        fnds = [dict(f) for f in (gr.get("findings") or []) if isinstance(f, dict)]
        if fnds:
            for f in fnds:
                if isinstance(f.get("quote"), str) and len(f["quote"]) > 100:
                    f["quote"] = f["quote"][:97].rstrip() + "..."
                if isinstance(f.get("finding"), str) and len(f["finding"]) > 140:
                    f["finding"] = f["finding"][:137].rstrip() + "..."
            fnds.sort(key=lambda x: (0 if x.get("severity") == "error" else 1))
            gr["findings"] = fnds
            out["gpu_review"] = gr
            omitted_g = int(gr.get("findings_omitted") or 0)
            while _over_budget(out, max_bytes) and len(gr["findings"]) > 3:
                gr["findings"].pop()
                omitted_g += 1
                gr["findings_omitted"] = omitted_g
                out["gpu_review"] = gr

    # Pass 4: Proportionally tighten test tracebacks and validator tails
    for t_cap, v_cap in ((900, 350), (450, 180), (220, 96)):
        if not _over_budget(out, max_bytes):
            break
        if isinstance(out.get("tests"), dict):
            out["tests"] = _compact_tests_for_compound(out["tests"], max_failure_bytes=t_cap)
        if isinstance(out.get("validators"), dict):
            out["validators"] = _compact_validators_for_compound(
                out["validators"], per_row_bytes=v_cap, total_tail_bytes=v_cap * 2,
            )

    # Pass 5: Hard emergency floor on secondary finding mirrors, optional diff_stats & long alert strings
    if _over_budget(out, max_bytes):
        if isinstance(out.get("security_alerts"), list):
            out["security_alerts"] = [_trim_text(str(a), 180) for a in out["security_alerts"][:6]]
        if isinstance(out.get("gpu_review"), dict) and out["gpu_review"].get("diff_stats"):
            gr = dict(out["gpu_review"])
            gr.pop("diff_stats", None)
            out["gpu_review"] = gr
        cr = dict(out.get("compound_results") or {})
        if isinstance(cr.get("findings"), list):
            while _over_budget(out, max_bytes) and len(cr["findings"]) > 2:
                cr["findings"].pop()
                cr["findings_more"] = int(cr.get("findings_more") or 0) + 1
                out["compound_results"] = cr
        if isinstance(out.get("gpu_review"), dict):
            gr = dict(out["gpu_review"])
            if isinstance(gr.get("findings"), list):
                while _over_budget(out, max_bytes) and len(gr["findings"]) > 1:
                    gr["findings"].pop()
                    gr["findings_omitted"] = int(gr.get("findings_omitted") or 0) + 1
                    out["gpu_review"] = gr

    # Stamp metrics.wire_bytes BEFORE final C04 trim check so stamping itself never pushes over max_bytes!
    if isinstance(out.get("metrics"), dict):
        out["metrics"] = {**out["metrics"], "wire_bytes": measure_slim_wire_bytes(out)}

    if serialized_utf8_bytes(out) > max_bytes:
        out = trim_to_wire_budget(out, max_bytes=max_bytes, measure_slim=False)
    if serialized_utf8_bytes(slim_wire_dict(out)) > max_bytes:
        out = trim_to_wire_budget(out, max_bytes=max_bytes, measure_slim=True)

    if isinstance(out.get("metrics"), dict):
        out["metrics"] = {**out["metrics"], "wire_bytes": measure_slim_wire_bytes(out)}
    return out


def execute_compound_review(
    *,
    parsed: ParsedReviewFocus,
    wave: str,
    alerts: list[str],
    is_async: bool,
    deep: bool,
    run_cpu_checks_fn: Callable[[], dict[str, Any]],
    run_tests_fn: Callable[[], dict[str, Any]] | None,
    run_validators_fn: Callable[[], dict[str, Any]] | None,
    run_gpu_branch_fn: Callable[[], dict[str, Any]] | None,
) -> dict[str, Any]:
    """Run compound review sub-focuses (overlapping CPU tests/validators with GPU critic) and build compact response."""
    from .grounding import WIRE_ENVELOPE_CAP_BYTES, WIRE_ENVELOPE_RESERVE_BYTES, compute_quota_metrics
    from .sprint import record_telemetry_event

    t0 = time.perf_counter()
    tests_res: dict[str, Any] | None = None
    val_res: dict[str, Any] | None = None
    gpu_bundle: dict[str, Any] | None = None
    overlap_executed = False
    clean_alerts = [_trim_text(str(a), 240) for a in (alerts or [])]

    def _safe_cpu_checks() -> dict[str, Any]:
        try:
            cc = run_cpu_checks_fn()
            return cc if isinstance(cc, dict) else {"ok": False, "checked_files": 0}
        except Exception as exc:
            return {"ok": False, "checked_files": 0, "error": _trim_text(str(exc), 200)}

    def _safe_tests() -> dict[str, Any]:
        assert run_tests_fn is not None
        try:
            return run_tests_fn()
        except Exception as exc:
            msg = _trim_text(str(exc), 200)
            is_to = isinstance(exc, TimeoutError) or "timed out" in msg.lower() or "timeout" in msg.lower()
            pfx = "FAIL (tests, timeout): " if is_to else "FAIL (tests): "
            return {"ok": False, "runner": "unittest", "ran": False, "returncode": -1, "receipt": f"{pfx}{msg}"[:250], "failures": [msg]}

    def _safe_validators() -> dict[str, Any]:
        assert run_validators_fn is not None
        try:
            return run_validators_fn()
        except Exception as exc:
            return {"ok": False, "configured": False, "error": _trim_text(str(exc), 200), "results": []}

    def _run_deterministic_pair() -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
        return (
            _safe_tests() if run_tests_fn is not None else None,
            _safe_validators() if run_validators_fn is not None else None,
        )

    def _safe_gpu_branch() -> dict[str, Any]:
        assert run_gpu_branch_fn is not None
        try:
            return run_gpu_branch_fn()
        except Exception as exc:
            err_s = _trim_text(str(exc), 240)
            st = "timeout" if (isinstance(exc, TimeoutError) or "timed out" in err_s.lower() or "timeout" in err_s.lower()) else "error"
            return {
                "tier": "0-GPU",
                "cpu_checks": _safe_cpu_checks(),
                "gpu_review": {"status": st, "error": err_s, "findings": []},
                "raw_diff_bytes": 0,
                "gpu_elapsed_s": 0.0,
            }

    if run_gpu_branch_fn is not None and (run_tests_fn is not None or run_validators_fn is not None):
        overlap_executed = True
        with ThreadPoolExecutor(max_workers=2, thread_name_prefix="apprentice-compound") as pool:
            det_fut = pool.submit(_run_deterministic_pair)
            gpu_fut = pool.submit(_safe_gpu_branch)
            gpu_bundle = gpu_fut.result()
            tests_res, val_res = det_fut.result()
        cpu_checks = gpu_bundle.get("cpu_checks") if isinstance(gpu_bundle, dict) else _safe_cpu_checks()
    elif run_gpu_branch_fn is not None:
        gpu_bundle = _safe_gpu_branch()
        cpu_checks = gpu_bundle.get("cpu_checks") if isinstance(gpu_bundle, dict) else _safe_cpu_checks()
    elif run_tests_fn is not None and run_validators_fn is not None:
        overlap_executed = True
        cpu_checks = _safe_cpu_checks()
        with ThreadPoolExecutor(max_workers=2, thread_name_prefix="apprentice-compound") as pool:
            t_fut = pool.submit(_safe_tests)
            v_fut = pool.submit(_safe_validators)
            tests_res = t_fut.result()
            val_res = v_fut.result()
    else:
        cpu_checks = _safe_cpu_checks()
        tests_res, val_res = _run_deterministic_pair()

    if not isinstance(cpu_checks, dict):
        cpu_checks = {"ok": False, "checked_files": 0}

    tests_wire = _compact_tests_for_compound(tests_res) if tests_res is not None else None
    val_wire = _compact_validators_for_compound(val_res) if val_res is not None else None
    raw_gpu_review = gpu_bundle.get("gpu_review") if isinstance(gpu_bundle, dict) else None
    gpu_review = _sanitize_gpu_review_for_compound(raw_gpu_review) if isinstance(raw_gpu_review, dict) else None
    gpu_tier = str((gpu_bundle or {}).get("tier") or "0-GPU")
    gpu_model_id = (gpu_bundle or {}).get("model_id")
    grounding = (gpu_bundle or {}).get("grounding")
    gpu_elapsed_s = round(float((gpu_bundle or {}).get("gpu_elapsed_s") or 0.0), 3)
    gpu_raw_b = int((gpu_bundle or {}).get("raw_diff_bytes") or 0)
    prompt_tok = int((gpu_bundle or {}).get("prompt_tokens") or 0)
    comp_tok = int((gpu_bundle or {}).get("completion_tokens") or 0)

    gpu_reviewed = is_gpu_reviewed(gpu_review)
    verdict, all_passed, top_status, failure_reasons = compute_compound_verdict(
        cpu_checks=cpu_checks, alerts=clean_alerts, tests_res=tests_wire, val_res=val_wire, gpu_review=gpu_review,
    )
    merged_findings, findings_more = _build_merged_findings(
        cpu_checks=cpu_checks, alerts=clean_alerts, tests_res=tests_wire, val_res=val_wire, gpu_review=gpu_review,
    )

    gpu_st = str((gpu_review or {}).get("status") or "")
    keep_diff_preview = (
        parsed.wants_diff
        or (gpu_review is not None and gpu_st not in {"ok", "skipped"})
        or (gpu_review is None and isinstance(cpu_checks.get("git_diff"), dict) and bool(cpu_checks["git_diff"].get("sections")))
    )
    out_cpu_checks = _bound_cpu_diff_preview(cpu_checks, keep_preview=keep_diff_preview)

    compound_results: dict[str, Any] = {
        "verdict": verdict,
        "gpu_reviewed": gpu_reviewed,
        "sub_focuses": list(parsed.sub_focuses),
        "findings": merged_findings,
        **({"findings_more": findings_more} if findings_more else {}),
        **({"test_summary": _trim_text(str(tests_wire.get("receipt") or ""))} if tests_wire is not None else {}),
        **({"validator_summary": _build_validator_summary(val_wire)} if val_wire is not None else {}),
        **({"gpu_summary": _build_gpu_summary(gpu_review)} if gpu_review is not None else {}),
        **({"diff_summary": _build_diff_summary(cpu_checks)} if parsed.wants_diff else {}),
    }

    elapsed_s = round(time.perf_counter() - t0, 4)
    gd_secs = ((cpu_checks.get("git_diff") or {}).get("sections") or [])
    raw_b = (
        int((tests_res or {}).get("raw_output_bytes") or 0)
        + sum(int(r.get("raw_output_bytes") or 0) for r in ((val_res or {}).get("results") or []) if isinstance(r, dict))
        + (gpu_raw_b if gpu_raw_b > 0 else sum(int(s.get("bytes") or 0) for s in gd_secs if isinstance(s, dict)))
    )

    resp: dict[str, Any] = {
        "status": top_status,
        "mode": "compound",
        "focus": parsed.normalized_focus,
        "sub_focuses": list(parsed.sub_focuses),
        "wave": wave,
        "tier": gpu_tier,
        **({"model_id": gpu_model_id} if gpu_model_id else {}),
        "verdict": verdict,
        "all_passed": all_passed,
        "gpu_reviewed": gpu_reviewed,
        **({"failure_reasons": failure_reasons} if failure_reasons else {}),
        "cpu_checks": out_cpu_checks,
        **({"tests": tests_wire} if tests_wire is not None else {}),
        **({"validators": val_wire} if val_wire is not None else {}),
        **({"gpu_review": gpu_review} if gpu_review is not None else {}),
        **({"grounding": grounding} if isinstance(grounding, dict) else {}),
        "compound_results": compound_results,
        **({"security_alerts": clean_alerts} if clean_alerts else {}),
    }

    quota = compute_quota_metrics(raw_b, resp)
    resp["metrics"] = {
        "elapsed_s": elapsed_s,
        "gpu_elapsed_s": min(gpu_elapsed_s, elapsed_s),
        "raw_input_bytes": raw_b,
        "overlap_executed": overlap_executed,
        **({"prompt_tokens": prompt_tok, "completion_tokens": comp_tok} if (prompt_tok or comp_tok) else {}),
        **({"deep": True} if deep else {}),
        **({"async_job": True} if is_async else {}),
        **quota,
    }
    resp = enforce_compound_wire_budget(
        resp, max_bytes=max(1024, WIRE_ENVELOPE_CAP_BYTES - WIRE_ENVELOPE_RESERVE_BYTES),
    )
    quota = compute_quota_metrics(raw_b, resp)
    if isinstance(resp.get("metrics"), dict):
        resp["metrics"].update(quota)

    ver_c = int((grounding or {}).get("verified_count") or 0) if isinstance(grounding, dict) else (1 if all_passed else 0)
    flag_c = int((grounding or {}).get("flagged_count") or 0) if isinstance(grounding, dict) else 0
    record_telemetry_event({
        "tool": "review",
        "mode": "compound_gpu" if parsed.wants_gpu else "compound_cpu",
        "status": top_status,
        "verdict": verdict,
        "sub_focuses": list(parsed.sub_focuses),
        "wave": wave,
        "tier": gpu_tier,
        **({"model_id": gpu_model_id} if gpu_model_id else {}),
        "deep": bool(deep),
        "elapsed_s": elapsed_s,
        "gpu_elapsed_s": min(gpu_elapsed_s, elapsed_s),
        "verified_count": ver_c,
        "flagged_count": flag_c,
        "findings_count": len(merged_findings) + findings_more,
        **({"async_job": True} if is_async else {}),
        "net_tokens_saved": int(quota.get("net_tokens_saved") or 0),
        "weighted_tokens_saved": int(quota.get("weighted_tokens_saved") or 0),
        "native_baseline_tokens": int(quota.get("native_baseline_tokens") or 0),
    })
    return resp
