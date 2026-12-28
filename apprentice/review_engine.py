"""Consolidated review orchestrator, focus parser, and compound `gpu+tests+validators` engine.

Zero heavy top-level imports (`dataclasses`, `time`, `pathlib`, `typing` only) so
lightweight callers can import `parse_review_focus` without pulling `backends`,
`planner`, `review_critic`, `sprint`, `validators`, or `concurrent.futures`.
"""
from __future__ import annotations

from dataclasses import dataclass
import time
from pathlib import Path
from typing import Any, Callable

GPU_FOCUS_ALIASES = frozenset({"gpu", "critic", "second-eyes", "second_eyes"})
TEST_RUNNERS = frozenset({"unittest", "pytest"})

_DEGRADED_GPU_STATUSES = frozenset({"degraded", "handoff_to_cloud", "unsupported"})

MAX_COMPOUND_WIRE_BYTES = 16_000
MAX_COMPOUND_FINDINGS_WIRE = 16
MAX_COMPOUND_SUMMARY_CHARS = 220
MAX_COMPOUND_TEST_FAILURES_BYTES = 1800
MAX_COMPOUND_VAL_TAIL_BYTES = 800
MAX_COMPOUND_VAL_TOTAL_TAIL_BYTES = 1200
MAX_COMPOUND_DIFF_PREVIEW_CHARS = 2400


# ---------------------------------------------------------------------------
# 1. Zero-Heavy-Import `+`-Delimited Review Focus Parser
# ---------------------------------------------------------------------------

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
    unrecognized_focus: bool = False


def _strip_matching_quotes(text: str) -> str:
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
    i, n = 0, len(text)
    while i < n:
        ch = text[i]
        if quote is not None:
            if quote == '"' and ch == "\\" and (i + 1) < n and text[i + 1] in ('"', "\\"):
                buf.extend((ch, text[i + 1]))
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
                # Preserve ':' so empty validator selections (`validators:` / `validators: , `) fail closed.
                return prefix, f"validators:{rest}"
            return prefix, (f"{prefix}:{rest}" if rest else prefix)
    return None


def _merge_test_targets(parts: list[str]) -> str:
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
            raw=f_clean, is_compound=False, sub_focuses=("gpu",) if wants_gpu else (),
            wants_gpu=wants_gpu, wants_tests=False, wants_validators=False, wants_diff=False,
            tests_focus=None, validators_focus=None, normalized_focus="",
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
                if kind == "gpu" and ":" in canonical:
                    if (g_rest := canonical.split(":", 1)[1].strip()) and g_rest not in gpu_parts:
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
            tests_focus = ("tests" if (tests_bare and not tests_parts) else _merge_test_targets(tests_parts)) if "tests" in order else None
            validators_focus = (
                "validators:" if val_explicit_empty
                else ("validators" if (val_bare or not val_names) else f"validators:{','.join(val_names)}")
            ) if "validators" in order else None
            norm_map = {"gpu": f"gpu:{gpu_focus}" if gpu_focus else "gpu", "tests": tests_focus or "tests", "validators": validators_focus or "validators", "diff": "diff"}
            return ParsedReviewFocus(
                raw=f_clean, is_compound=(len(order) >= 2), sub_focuses=tuple(order),
                wants_gpu=("gpu" in order), wants_tests=("tests" in order),
                wants_validators=("validators" in order), wants_diff=("diff" in order),
                tests_focus=tests_focus, validators_focus=validators_focus,
                normalized_focus="+".join(norm_map[k] for k in order), gpu_focus=gpu_focus,
            )

    if (single := _parse_single_focus_token(f_clean)) is not None:
        kind, canonical = single
        gpu_focus = (canonical.split(":", 1)[1].strip() or None) if (kind == "gpu" and ":" in canonical) else None
        return ParsedReviewFocus(
            raw=f_clean, is_compound=False, sub_focuses=(kind,),
            wants_gpu=(kind == "gpu"), wants_tests=(kind == "tests"),
            wants_validators=(kind == "validators"), wants_diff=(kind == "diff"),
            tests_focus=canonical if kind == "tests" else None,
            validators_focus=canonical if kind == "validators" else None,
            normalized_focus=canonical, gpu_focus=gpu_focus,
        )

    return ParsedReviewFocus(
        raw=f_clean, is_compound=False, sub_focuses=(),
        wants_gpu=False, wants_tests=False, wants_validators=False, wants_diff=False,
        tests_focus=None, validators_focus=None, normalized_focus=f_clean,
        unrecognized_focus=True,
    )


def _sanitize_focus_echo(raw_focus: str) -> str:
    """Sanitize and bound a focus string before echoing it in warnings or errors."""
    from .safety import clean_wire_text

    cleaned = " ".join(clean_wire_text(raw_focus, keep_newlines=False).split())
    if len(cleaned) > 80:
        cleaned = cleaned[:77].rstrip() + "..."
    return cleaned


def _format_unrecognized_focus_warning(raw_focus: str) -> str:
    """Format a sanitized, wire-safe warning when a non-empty focus string is unrecognized."""
    cleaned = _sanitize_focus_echo(raw_focus)
    return (
        f"Unrecognized review focus '{cleaned}': ran 0-GPU CPU checks only "
        "(NO GPU diff critic, tests, or validators). Valid focus values: "
        "'', 'diff', 'gpu[:constraint]', 'tests[:path]', 'validators[:name]', "
        "or '+'-joined compounds (e.g. 'gpu+tests:tests/test_x.py+validators')."
    )


# ---------------------------------------------------------------------------
# 2. Compound Review Verdict, Sanitization, Portable Wire Budget & Execution
# ---------------------------------------------------------------------------

def _trim_text(text: str, max_chars: int = MAX_COMPOUND_SUMMARY_CHARS) -> str:
    from .safety import clean_wire_text

    clean = " ".join(clean_wire_text(text, keep_newlines=False).split())
    return clean if len(clean) <= max_chars else clean[: max(16, max_chars - 3)].rstrip() + "..."


def _cap_utf8_lines(lines: list[Any], max_bytes: int, *, min_lines: int = 1) -> list[str]:
    from .safety import clean_wire_text

    str_lines = [str(ln) for ln in lines]
    if any("PRIVATE KEY-----" in ln for ln in str_lines):
        str_lines = clean_wire_text("\n".join(str_lines), keep_newlines=True).splitlines()
    kept: list[str] = []
    used, truncated = 0, False
    for idx, line in enumerate(str_lines):
        s = clean_wire_text(line, keep_newlines=False)
        raw = s.encode("utf-8", errors="ignore")
        if idx < min_lines and len(raw) > max_bytes:
            kept.append(raw[: max(40, max_bytes - 20)].decode("utf-8", errors="ignore").rstrip() + "...")
            truncated = True
            break
        if used + len(raw) + 1 > max_bytes:
            truncated = True
            break
        kept.append(s)
        used += len(raw) + 1
    if truncated:
        kept.append("... [truncated]")
    return kept


def _cap_tail_str(text: str, max_bytes: int) -> str:
    from .safety import clean_wire_text

    clean = clean_wire_text(str(text or ""), keep_newlines=True)
    raw = clean.encode("utf-8", errors="ignore")
    if len(raw) <= max_bytes:
        return clean
    return "... [truncated]\n" + raw[-max(32, max_bytes - 18) :].decode("utf-8", errors="ignore")


def _compact_tests_for_compound(tests_res: dict[str, Any], *, max_failure_bytes: int = MAX_COMPOUND_TEST_FAILURES_BYTES) -> dict[str, Any]:
    out = dict(tests_res)
    if isinstance(out.get("receipt"), str):
        out["receipt"] = _trim_text(out["receipt"], 250)
    if isinstance(out.get("failures"), list) and out["failures"]:
        out["failures"] = _cap_utf8_lines(out["failures"], max_failure_bytes, min_lines=1)
    return out


def _compact_validators_for_compound(
    val_res: dict[str, Any], *, per_row_bytes: int = MAX_COMPOUND_VAL_TAIL_BYTES, total_tail_bytes: int = MAX_COMPOUND_VAL_TOTAL_TAIL_BYTES,
) -> dict[str, Any]:
    out = dict(val_res)
    if isinstance(out.get("error"), str):
        out["error"] = _trim_text(out["error"], 250)
    if isinstance(out.get("message"), str):
        out["message"] = _trim_text(out["message"], 220)
    if isinstance(out.get("results"), list):
        slim_rows: list[dict[str, Any]] = []
        used_tail = 0
        for row in out["results"]:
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
    from .safety import clean_wire_text, sanitize_untrusted_label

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
                item["file"] = clean_wire_text(item["file"], keep_newlines=False)[:200]
            if isinstance(item.get("quote"), str):
                item["quote"] = clean_wire_text(item["quote"], keep_newlines=False)[:240]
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
    chosen = failed or rows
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
    *, cpu_checks: dict[str, Any], alerts: list[str],
    tests_res: dict[str, Any] | None, val_res: dict[str, Any] | None, gpu_review: dict[str, Any] | None,
) -> tuple[list[dict[str, Any]], int]:
    """Merge findings across sub-focuses with strict error-first ordering before wire count capping."""
    from .safety import clean_wire_text, sanitize_untrusted_label

    merged: list[dict[str, Any]] = []
    if gpu_review:
        gpu_items = [f for f in (gpu_review.get("findings") or []) if isinstance(f, dict)]
        # Error findings strictly precede warnings so wire compaction never drops a file:L error ahead of a warn.
        gpu_items.sort(key=lambda x: (0 if str(x.get("severity") or "").lower() == "error" else 1))
        for f in gpu_items:
            merged.append({
                "source": "gpu",
                "file": clean_wire_text(str(f.get("file") or ""), keep_newlines=False)[:200],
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
                    merged.append({"source": "validators", "severity": "error", "finding": _trim_text(str(row.get("receipt") or f"Validator {row.get('name', '?')} failed."), 200)})
    for alert in alerts:
        merged.append({"source": "security", "severity": "warn", "finding": _trim_text(str(alert), 200)})

    if len(merged) <= MAX_COMPOUND_FINDINGS_WIRE:
        return merged, 0
    return merged[:MAX_COMPOUND_FINDINGS_WIRE], len(merged) - MAX_COMPOUND_FINDINGS_WIRE


def is_gpu_reviewed(gpu_review: dict[str, Any] | None) -> bool:
    """Return True strictly when a requested GPU diff review ran to completion (`status == 'ok'`)."""
    return isinstance(gpu_review, dict) and str(gpu_review.get("status") or "") == "ok"


def compute_compound_verdict(
    *, cpu_checks: dict[str, Any], alerts: list[str],
    tests_res: dict[str, Any] | None, val_res: dict[str, Any] | None, gpu_review: dict[str, Any] | None,
) -> tuple[str, bool, str, list[str]]:
    """Compute fail-closed `(verdict, all_passed, top_status, failure_reasons)` across all sub-focuses."""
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
            gpu_state_note, gpu_unreviewed_reason, gpu_degraded_status = "skipped_0gpu", "gpu:skipped_0gpu", True
        elif gst in _DEGRADED_GPU_STATUSES:
            gpu_state_note, gpu_unreviewed_reason, gpu_degraded_status = "degraded", f"gpu:{gst}", True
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
    if not isinstance(cpu_checks, dict):
        return cpu_checks
    from .review_critic import compact_cpu_checks_diff
    from .safety import clean_wire_text

    clean_cc = dict(cpu_checks)
    for err_k in ("py_syntax_errors", "json_errors"):
        if isinstance(clean_cc.get(err_k), list) and clean_cc[err_k]:
            clean_cc[err_k] = [clean_wire_text(str(e), keep_newlines=False)[:220] for e in clean_cc[err_k][:10]]
    if not keep_preview:
        return compact_cpu_checks_diff(clean_cc)
    gd = clean_cc.get("git_diff")
    if not isinstance(gd, dict) or not isinstance(gd.get("sections"), list):
        return clean_cc
    kept_secs, used, trunc = [], 0, bool(gd.get("truncated"))
    for sec in gd["sections"]:
        if not isinstance(sec, dict):
            continue
        body = clean_wire_text(str(sec.get("diff") or ""), keep_newlines=True)
        if used + len(body) > max_chars:
            if (room := max(0, max_chars - used)) >= 120:
                kept_secs.append({**sec, "truncated": True, "diff": body[:room] + "\n... [diff preview truncated]"})
            trunc = True
            break
        used += len(body)
        kept_secs.append({**sec, "diff": body})
    return {**clean_cc, "git_diff": {**gd, "truncated": trunc, "sections": kept_secs}}


def _pop_lowest_priority_merged(items: list[dict[str, Any]]) -> bool:
    """Drop the lowest-priority merged finding (preferring warnings/security over error/test/validator findings)."""
    for idx in range(len(items) - 1, -1, -1):
        if str(items[idx].get("severity") or "").lower() != "error":
            items.pop(idx)
            return True
    if items:
        items.pop()
        return True
    return False


def enforce_compound_wire_budget(
    resp: dict[str, Any], *, max_bytes: int = MAX_COMPOUND_WIRE_BYTES,
) -> dict[str, Any]:
    """Progressively compact a compound review envelope to `<= max_bytes` UTF-8 JSON.

    Never drops mandatory truth fields (`status`, `verdict`, `all_passed`, `gpu_reviewed`,
    `failure_reasons`, `security_alerts`, `tests.ok`, `validators.ok`) and prioritizes
    critical `file:L` error defects and failing test/validator diagnostics ahead of warnings.
    """
    from .review_critic import compact_cpu_checks_diff
    from .wire_budget import measure_slim_wire_bytes, serialized_utf8_bytes, slim_wire_dict, trim_to_wire_budget

    def _over(d: dict[str, Any]) -> bool:
        return serialized_utf8_bytes(d) > max_bytes or serialized_utf8_bytes(slim_wire_dict(d)) > max_bytes

    if not _over(resp):
        return resp

    out = dict(resp)
    out["wire_capped"] = True
    cr = {**(out.get("compound_results") or {}), "wire_capped": True}
    out["compound_results"] = cr

    # Pass 1: Slim multi-file metadata & deduplicate GPU mirror (error-first) in compound_results.findings
    gr = dict(out["gpu_review"]) if isinstance(out.get("gpu_review"), dict) else None
    if gr is not None:
        if isinstance(gr.get("file_results"), list):
            non_ok = [r for r in gr["file_results"] if isinstance(r, dict) and r.get("status") != "ok"]
            if non_ok:
                gr["file_results"] = non_ok[:4]
            else:
                gr.pop("file_results", None)
        if isinstance(gr.get("skipped_files"), list) and len(gr["skipped_files"]) > 5:
            gr["skipped_files_more"] = int(gr.get("skipped_files_more") or 0) + (len(gr["skipped_files"]) - 5)
            gr["skipped_files"] = gr["skipped_files"][:5]
        out["gpu_review"] = gr
        if isinstance(cr.get("findings"), list) and isinstance(gr.get("findings"), list) and gr["findings"]:
            non_gpu = [f for f in cr["findings"] if not (isinstance(f, dict) and f.get("source") == "gpu")]
            gpu_f = [f for f in cr["findings"] if isinstance(f, dict) and f.get("source") == "gpu"]
            gpu_f.sort(key=lambda x: (0 if str(x.get("severity") or "").lower() == "error" else 1))
            if (dropped := len(gpu_f) - min(3, len(gpu_f))) > 0:
                cr["findings"] = [*gpu_f[:3], *non_gpu]
                cr["findings_more"] = int(cr.get("findings_more") or 0) + dropped
                out["compound_results"] = cr

    # Pass 2: Shrink or drop inline git_diff preview sections
    if _over(out) and isinstance(out.get("cpu_checks"), dict):
        out["cpu_checks"] = _bound_cpu_diff_preview(out["cpu_checks"], keep_preview=True, max_chars=800)
    if _over(out) and isinstance(out.get("cpu_checks"), dict):
        cc_slim = compact_cpu_checks_diff(out["cpu_checks"])
        if isinstance(cc_slim.get("git_diff"), dict):
            cc_slim["git_diff"] = {**cc_slim["git_diff"], "diff_preview_omitted": True}
        out["cpu_checks"] = cc_slim

    # Pass 3: Compact GPU finding quotes & sort strictly error-first before trimming excess count
    if _over(out) and isinstance(out.get("gpu_review"), dict):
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
            while _over(out) and len(gr["findings"]) > 3:
                gr["findings"].pop()
                omitted_g += 1
                gr["findings_omitted"] = omitted_g
                out["gpu_review"] = gr

    # Pass 4: Proportionally tighten test tracebacks and validator tails
    for t_cap, v_cap in ((900, 350), (450, 180), (220, 96)):
        if not _over(out):
            break
        if isinstance(out.get("tests"), dict):
            out["tests"] = _compact_tests_for_compound(out["tests"], max_failure_bytes=t_cap)
        if isinstance(out.get("validators"), dict):
            out["validators"] = _compact_validators_for_compound(out["validators"], per_row_bytes=v_cap, total_tail_bytes=v_cap * 2)

    # Pass 5: Emergency floor on secondary finding mirrors (warnings first!), optional diff_stats & alerts
    if _over(out):
        if isinstance(out.get("security_alerts"), list):
            out["security_alerts"] = [_trim_text(str(a), 180) for a in out["security_alerts"][:6]]
        if isinstance(out.get("gpu_review"), dict) and out["gpu_review"].get("diff_stats"):
            gr = dict(out["gpu_review"])
            gr.pop("diff_stats", None)
            out["gpu_review"] = gr
        cr = dict(out.get("compound_results") or {})
        if isinstance(cr.get("findings"), list):
            cr_f = list(cr["findings"])
            while _over(out) and len(cr_f) > 2:
                _pop_lowest_priority_merged(cr_f)
                cr["findings"] = cr_f
                cr["findings_more"] = int(cr.get("findings_more") or 0) + 1
                out["compound_results"] = cr
        if isinstance(out.get("gpu_review"), dict):
            gr = dict(out["gpu_review"])
            if isinstance(gr.get("findings"), list):
                while _over(out) and len(gr["findings"]) > 1:
                    gr["findings"].pop()
                    gr["findings_omitted"] = int(gr.get("findings_omitted") or 0) + 1
                    out["gpu_review"] = gr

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
    *, parsed: ParsedReviewFocus, alerts: list[str], is_async: bool, deep: bool,
    run_cpu_checks_fn: Callable[[], dict[str, Any]],
    run_tests_fn: Callable[[], dict[str, Any]] | None,
    run_validators_fn: Callable[[], dict[str, Any]] | None,
    run_gpu_branch_fn: Callable[[], dict[str, Any]] | None,
) -> dict[str, Any]:
    """Run compound review sub-focuses (overlapping CPU tests/validators with GPU critic) and enforce wire budget."""
    from concurrent.futures import ThreadPoolExecutor
    from .sprint import record_telemetry_event
    from .wire_budget import WIRE_ENVELOPE_RESERVE_BYTES, compute_quota_metrics, effective_wire_cap_bytes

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

    def _safe_gpu_branch() -> dict[str, Any]:
        assert run_gpu_branch_fn is not None
        try:
            return run_gpu_branch_fn()
        except Exception as exc:
            err_s = _trim_text(str(exc), 240)
            st = "timeout" if (isinstance(exc, TimeoutError) or "timed out" in err_s.lower() or "timeout" in err_s.lower()) else "error"
            return {"tier": "0-GPU", "cpu_checks": _safe_cpu_checks(), "gpu_review": {"status": st, "error": err_s, "findings": []}, "raw_diff_bytes": 0, "gpu_elapsed_s": 0.0}

    active_runners = [fn for fn in (run_gpu_branch_fn, run_tests_fn, run_validators_fn) if fn is not None]
    if len(active_runners) >= 2:
        overlap_executed = True
        if run_gpu_branch_fn is None:
            cpu_checks = _safe_cpu_checks()
            with ThreadPoolExecutor(max_workers=2, thread_name_prefix="apprentice-compound") as pool:
                t_fut, v_fut = pool.submit(_safe_tests), pool.submit(_safe_validators)
                tests_res, val_res = t_fut.result(), v_fut.result()
        else:
            with ThreadPoolExecutor(max_workers=len(active_runners), thread_name_prefix="apprentice-compound") as pool:
                g_fut = pool.submit(_safe_gpu_branch)
                t_fut = pool.submit(_safe_tests) if run_tests_fn is not None else None
                v_fut = pool.submit(_safe_validators) if run_validators_fn is not None else None
                gpu_bundle = g_fut.result()
                tests_res = t_fut.result() if t_fut is not None else None
                val_res = v_fut.result() if v_fut is not None else None
            cpu_checks = gpu_bundle.get("cpu_checks") if isinstance(gpu_bundle, dict) else _safe_cpu_checks()
    elif run_gpu_branch_fn is not None:
        gpu_bundle = _safe_gpu_branch()
        cpu_checks = gpu_bundle.get("cpu_checks") if isinstance(gpu_bundle, dict) else _safe_cpu_checks()
    else:
        cpu_checks = _safe_cpu_checks()
        tests_res = _safe_tests() if run_tests_fn is not None else None
        val_res = _safe_validators() if run_validators_fn is not None else None

    if not isinstance(cpu_checks, dict):
        cpu_checks = {"ok": False, "checked_files": 0}

    tests_wire = _compact_tests_for_compound(tests_res) if tests_res is not None else None
    val_wire = _compact_validators_for_compound(val_res) if val_res is not None else None
    raw_gr = gpu_bundle.get("gpu_review") if isinstance(gpu_bundle, dict) else None
    gpu_review = _sanitize_gpu_review_for_compound(raw_gr) if isinstance(raw_gr, dict) else None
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
        "verdict": verdict, "gpu_reviewed": gpu_reviewed, "sub_focuses": list(parsed.sub_focuses),
        "findings": merged_findings,
        **({"findings_more": findings_more} if findings_more else {}),
        **({"test_summary": _trim_text(str(tests_wire.get("receipt") or ""))} if tests_wire is not None else {}),
        **({"validator_summary": _build_validator_summary(val_wire)} if val_wire is not None else {}),
        **({"gpu_summary": _build_gpu_summary(gpu_review)} if gpu_review is not None else {}),
        **({"diff_summary": _build_diff_summary(cpu_checks)} if parsed.wants_diff else {}),
    }

    elapsed_s = round(time.perf_counter() - t0, 4)
    gd_secs = (cpu_checks.get("git_diff") or {}).get("sections") or []
    raw_b = (
        int((tests_res or {}).get("raw_output_bytes") or 0)
        + sum(int(r.get("raw_output_bytes") or 0) for r in ((val_res or {}).get("results") or []) if isinstance(r, dict))
        + (gpu_raw_b if gpu_raw_b > 0 else sum(int(s.get("bytes") or 0) for s in gd_secs if isinstance(s, dict)))
    )
    resp: dict[str, Any] = {
        "status": top_status, "mode": "compound", "focus": _trim_text(parsed.normalized_focus, 280),
        "sub_focuses": list(parsed.sub_focuses), "tier": gpu_tier,
        **({"model_id": gpu_model_id} if gpu_model_id else {}),
        "verdict": verdict, "all_passed": all_passed, "gpu_reviewed": gpu_reviewed,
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
        "elapsed_s": elapsed_s, "gpu_elapsed_s": min(gpu_elapsed_s, elapsed_s),
        "raw_input_bytes": raw_b, "overlap_executed": overlap_executed,
        **({"prompt_tokens": prompt_tok, "completion_tokens": comp_tok} if (prompt_tok or comp_tok) else {}),
        **({"deep": True} if deep else {}), **({"async_job": True} if is_async else {}), **quota,
    }
    resp = enforce_compound_wire_budget(resp, max_bytes=max(1024, effective_wire_cap_bytes(resp) - WIRE_ENVELOPE_RESERVE_BYTES))
    quota = compute_quota_metrics(raw_b, resp)
    if isinstance(resp.get("metrics"), dict):
        resp["metrics"].update(quota)

    ver_c = int((grounding or {}).get("verified_count") or 0) if isinstance(grounding, dict) else (1 if all_passed else 0)
    flag_c = int((grounding or {}).get("flagged_count") or 0) if isinstance(grounding, dict) else 0
    record_telemetry_event({
        "tool": "review", "mode": "compound_gpu" if parsed.wants_gpu else "compound_cpu",
        "status": top_status, "verdict": verdict, "sub_focuses": list(parsed.sub_focuses),
        "tier": gpu_tier, **({"model_id": gpu_model_id} if gpu_model_id else {}),
        "deep": bool(deep), "elapsed_s": elapsed_s, "gpu_elapsed_s": min(gpu_elapsed_s, elapsed_s),
        "verified_count": ver_c, "flagged_count": flag_c,
        "findings_count": len(merged_findings) + findings_more,
        **({"async_job": True} if is_async else {}),
        "net_tokens_saved": int(quota.get("net_tokens_saved") or 0),
        "weighted_tokens_saved": int(quota.get("weighted_tokens_saved") or 0),
        "native_baseline_tokens": int(quota.get("native_baseline_tokens") or 0),
    })
    return resp


# ---------------------------------------------------------------------------
# 3. Review Orchestrator (0-GPU Checks, Single/Multi-File/Deep GPU & Compound)
# ---------------------------------------------------------------------------

def repo_validator_alerts(repo_root: Path) -> list[str]:
    from .validators import has_untrusted_repo_validators

    if not has_untrusted_repo_validators(repo_root):
        return []
    return ["[REPO_VALIDATOR_BLOCKED] Ignored untrusted 'validators' in repo .apprentice.json; configure user-owned ~/.config/apprentice/validators.json instead."]


def _append_explicit_untracked_diffs(
    repo_root: Path, target_paths: list[Path], diff_secs: list[tuple[str, list[str], int]], pre_skipped: list[dict[str, Any]],
) -> list[tuple[str, int]]:
    from .git_diff import classify_path_diff_skip, git_porcelain_lines
    from .review_critic import MAX_DIFF_CAPTURE_BYTES
    from .safety import detect_text_encoding, redact_secrets

    if not (repo_root / ".git").exists():
        return []
    untracked = {ln[3:].strip().strip('"') for ln in git_porcelain_lines(repo_root) if ln.startswith("?? ")}
    seen_rels, r_res, oversized = {s[0] for s in diff_secs}, repo_root.resolve(strict=False), []
    for p in target_paths:
        try:
            rel = p.resolve(strict=False).relative_to(r_res).as_posix()
        except ValueError:
            continue
        if rel not in untracked or rel in seen_rels or not p.is_file():
            continue
        enc = detect_text_encoding(p)
        if enc is None:
            pre_skipped.append({"file": rel, "reason": "non_code_diff:binary", "changed_lines": 0})
            continue
        if (pskip := classify_path_diff_skip(rel)) is not None:
            pre_skipped.append({"file": rel, "reason": f"non_code_diff:{pskip}", "changed_lines": 0})
            continue
        if (sz := p.stat().st_size) > MAX_DIFF_CAPTURE_BYTES:
            oversized.append((rel, sz))
            continue
        raw_lns = redact_secrets(p.read_text(encoding=enc, errors="replace")).splitlines()
        if raw_lns:
            sec = [f"=== FILE: {rel} ===", f"# @@ +1,{len(raw_lns)} @@", *(f"{i}: +{l}" for i, l in enumerate(raw_lns, 1))]
            diff_secs.append((rel, sec, len("\n".join(sec).encode("utf-8"))))
            seen_rels.add(rel)
    return oversized


def _triage_review_diff_sections(
    repo_root: Path, diff_secs: list[tuple[str, list[str], int]], pre_skipped: list[dict[str, Any]],
) -> tuple[list[tuple[str, Path, list[str], int, set[int], int]], list[dict[str, Any]]]:
    from .review_critic import classify_diff_risk

    risky_items: list[tuple[str, Path, list[str], int, set[int], int]] = []
    skipped_files = list(pre_skipped)
    for rel, sec_lines, sec_bytes in diff_secs:
        is_risky, triage_reason, chg_cnt, chg_lines = classify_diff_risk(rel, sec_lines)
        if not is_risky:
            skipped_files.append({"file": rel, "reason": f"non_code_diff:{triage_reason}", "changed_lines": chg_cnt})
            continue
        cand_p = (repo_root / rel).resolve(strict=False)
        if not cand_p.is_file():
            skipped_files.append({"file": rel, "reason": "deleted_file", "changed_lines": chg_cnt})
            continue
        risky_items.append((rel, cand_p, sec_lines, sec_bytes, chg_lines, chg_cnt))
    return risky_items, skipped_files


def _prepare_gpu_review_plan(
    *, repo_root: Path, target_paths: list[Path], explicit_files: bool,
    capture_diff_fn: Callable[..., str], max_diff_chars: int = 4000,
) -> dict[str, Any]:
    """Shared diff-triage, capture, CPU-check, and scope plan for single & compound GPU review."""
    from .git_diff import format_diff_with_real_lines, triage_diff_manifest
    from .review_critic import MAX_DIFF_CAPTURE_BYTES, pack_skipped_files
    from .validators import run_builtin_cpu_checks

    base_targets = list(target_paths)
    code_diff_paths, _doc_paths, pre_skipped, had_manifest = triage_diff_manifest(
        repo_root, paths=(base_targets if explicit_files else None),
    )
    cpu_targets = list(dict.fromkeys([*base_targets, *code_diff_paths]))
    if code_diff_paths:
        diff_txt = capture_diff_fn(repo_root, max_bytes=MAX_DIFF_CAPTURE_BYTES, paths=code_diff_paths, context_lines=5)
    elif not had_manifest:
        diff_txt = capture_diff_fn(repo_root, max_bytes=MAX_DIFF_CAPTURE_BYTES, paths=(base_targets if explicit_files else None), context_lines=5)
    else:
        diff_txt = ""

    cc = run_builtin_cpu_checks(
        repo_root, cpu_targets, include_git_diff=True, include_diff_preview=True,
        max_diff_chars=max_diff_chars, scope_diff_to_targets=explicit_files, precomputed_diff=diff_txt,
    )
    if "\n... [diff truncated at " in diff_txt:
        trunc_mf = (len(code_diff_paths) > 1) if had_manifest else (explicit_files and len(base_targets) > 1)
        return {
            "outcome": "early", "status": "handoff_to_cloud", "mode": ("gpu_multifile" if trunc_mf else "gpu_1file"),
            "cpu_checks": cc,
            "gpu_review": {"status": "handoff_to_cloud", "reason": "Code git diff exceeded 320 KB capture limit and was truncated; inspect natively or narrow file.", "findings": []},
            "extra": {"reason": "Git diff truncated; refusing partial diff review."},
        }

    diff_secs = format_diff_with_real_lines(diff_txt) if diff_txt.strip() else []
    oversized_untracked = _append_explicit_untracked_diffs(repo_root, base_targets, diff_secs, pre_skipped) if explicit_files else []
    if oversized_untracked:
        ov_lbl = ", ".join(f"{r} ({sz:,} B)" for r, sz in oversized_untracked)
        msg = f"Untracked code file(s) exceeded {MAX_DIFF_CAPTURE_BYTES // 1024} KB capture limit: {ov_lbl}; inspect natively or narrow scope."
        return {
            "outcome": "early", "status": "handoff_to_cloud",
            "mode": ("gpu_multifile" if len(oversized_untracked) + len(diff_secs) > 1 else "gpu_1file"),
            "cpu_checks": cc,
            "gpu_review": {"status": "handoff_to_cloud", "reason": msg, "findings": []},
            "extra": {"reason": msg, "oversized_files": [r for r, _ in oversized_untracked]},
        }
    if not diff_secs and not pre_skipped:
        return {
            "outcome": "early", "status": "ok", "instant_async": True, "cpu_checks": cc,
            "gpu_review": {"status": "skipped", "reason": "no_git_diff_changes", "findings": []},
        }

    risky_items, skipped_files = _triage_review_diff_sections(repo_root, diff_secs, pre_skipped)
    if not risky_items:
        single_skip = skipped_files[0] if len(skipped_files) == 1 else None
        gr_skip = (
            {"status": "skipped", "file": single_skip["file"], "reason": single_skip["reason"], "changed_lines": single_skip["changed_lines"], "findings": []}
            if single_skip
            else {"status": "skipped", "reason": "non_code_diff:all_skipped", **pack_skipped_files(skipped_files), "findings": []}
        )
        return {"outcome": "early", "status": "ok", "instant_async": True, "compact_cpu": True, "cpu_checks": cc, "gpu_review": gr_skip}

    return {
        "outcome": "ready", "cpu_checks": cc, "risky_items": risky_items, "skipped_files": skipped_files,
        "req_cap": ("review.gpu" if len(risky_items) > 1 else "review.gpu_1file"),
        "risky_scope": ({"file": risky_items[0][0]} if len(risky_items) == 1 else {"files": [r[0] for r in risky_items]}),
    }


def _run_gpu_dispatch(
    *, mgr: Any, prof: Any, label: str, fn: Callable[..., dict[str, Any]], kw: dict[str, Any],
    max_slots: int, scope_meta: dict[str, Any], async_job: bool, execute_inline_as_async: bool,
    deep: bool, t0: float,
) -> dict[str, Any]:
    """Unified sync / inline-async / managed-background GPU critic dispatcher."""
    if async_job and not execute_inline_as_async:
        sub = mgr.submit_gpu_managed(label, lambda: fn(**kw, is_async=True, t0=time.perf_counter()), max_slots=max_slots)
        return {**sub, "tier": prof.tier, "focus": "gpu", **scope_meta, **({"deep": True} if deep else {})}
    if execute_inline_as_async:
        return fn(**kw, is_async=True, t0=t0)
    with mgr.track_gpu_job():
        return fn(**kw, is_async=False, t0=t0)


def _dispatch_gpu_review_items(
    *, prof: Any, repo_root: Path, risky_items: list[tuple[str, Path, list[str], int, set[int], int]],
    skipped_files: list[dict[str, Any]], cpu_checks: dict[str, Any], alerts: list[str],
    async_job: bool, mgr: Any, t0: float, inline_return: Any, sync_turn_budget_s: float,
    build_plan_fn: Callable[..., Any], chat_fn: Callable[..., Any],
    estimate_gate_wait_fn: Callable[..., float], effective_deep_input_cap_fn: Callable[..., int],
    deep: bool = False, emit_telemetry: bool = True, execute_inline_as_async: bool = False,
    gpu_focus: str | None = None,
) -> dict[str, Any]:
    """Validate context-aware tier diff ceilings, plan single-shot chunks, and dispatch 1-file/multifile/deep critic."""
    from .backends import tier_effective_slots
    from .planner import compute_effective_chunk_cap
    from .review_critic import (
        MAX_REVIEW_GPU_FILES,
        check_tier_diff_ceiling,
        review_max_out_tokens,
        run_gpu_1file_critic,
        run_gpu_crossfile_deep_critic,
        run_gpu_multifile_critic,
        select_review_concurrency_slots,
    )
    from .tiers import get_tier_profile

    spec = get_tier_profile(prof.tier)
    risky_diff_b = sum(r[3] for r in risky_items)
    ok_tier_b, raw_tier_cap = check_tier_diff_ceiling(prof.tier, risky_diff_b)
    ok_diff_b, eff_diff_cap = check_tier_diff_ceiling(prof.tier, risky_diff_b, prof=prof, n_files=len(risky_items))
    tier_diff_cap = raw_tier_cap if not ok_tier_b else eff_diff_cap
    max_rev_files = int(spec.review_max_gpu_files or MAX_REVIEW_GPU_FILES)
    file_rels = [r[0] for r in risky_items]

    if len(risky_items) > max_rev_files:
        msg = f"Diff spans {len(risky_items)} code files (Tier {prof.tier} cap={max_rev_files}); narrow `files` or inspect inline cpu_checks/diff."
        return inline_return(
            "handoff_to_cloud", tier=prof.tier,
            gpu_review={"status": "handoff_to_cloud", "files": file_rels, "reason": msg, "findings": []},
            extra={"reason": msg, "risky_files": len(risky_items), "max_files": max_rev_files},
        )

    rev_max_out = review_max_out_tokens(spec, deep)
    deep_in_cap = effective_deep_input_cap_fn(prof, spec) if deep else 0

    # --- 1-file path ---
    if len(risky_items) == 1:
        target_rel, target_path, sec_lines, sec_bytes, chg_lines, chg_cnt = risky_items[0]
        over_lines = bool(spec.review_1file_max_lines > 0 and chg_cnt > spec.review_1file_max_lines)
        over_1file_b = bool(spec.review_1file_max_bytes > 0 and sec_bytes > spec.review_1file_max_bytes)
        if not ok_diff_b or over_lines or over_1file_b:
            eff_cap_b = min(tier_diff_cap, spec.review_1file_max_bytes) if spec.review_1file_max_bytes > 0 else tier_diff_cap
            msg = (
                f"Diff ({chg_cnt} changed lines, {sec_bytes:,} B) exceeds Tier {prof.tier} 1-file critic scope "
                f"(<={spec.review_1file_max_lines}L / <={eff_cap_b:,} B); inspect inline cpu_checks/diff natively."
                if (over_lines or over_1file_b)
                else f"Risky code diff ({risky_diff_b:,} B) exceeds Tier {prof.tier} review ceiling ({tier_diff_cap:,} B); inspect inline cpu_checks/diff natively."
            )
            return inline_return(
                "handoff_to_cloud", tier=prof.tier,
                gpu_review={"status": "handoff_to_cloud", "file": target_rel, "reason": msg, "findings": []},
                extra={"reason": msg, "diff_bytes": risky_diff_b, "changed_lines": chg_cnt, "tier_diff_cap": eff_cap_b},
            )
        plan = build_plan_fn(
            prof, prompt=f"Review 1-file diff for {target_rel}", context_items=[], repo_root=repo_root,
            include_git_diff=False,
            preformatted_sections=[(target_rel, sec_lines, sec_bytes, Path(target_rel).suffix.lower(), True)],
            deep=bool(deep), single_shot=True, max_output_tokens=rev_max_out, max_chunks=1,
        )
        if not plan.allowed:
            reason = plan.handoff_reason or "Diff exceeds 1-chunk single-shot budget."
            return inline_return("handoff_to_cloud", tier=prof.tier, gpu_review={"status": "handoff_to_cloud", "file": target_rel, "reason": reason, "findings": []}, extra={"reason": reason})
        if deep and plan.est_input_tokens > deep_in_cap:
            msg = f"Deep review diff ({plan.est_input_tokens:,} tok) exceeds Tier {prof.tier} deep input ceiling ({deep_in_cap:,} tok); narrow `files` or review with deep=False."
            return inline_return(
                "handoff_to_cloud", tier=prof.tier,
                gpu_review={"status": "handoff_to_cloud", "file": target_rel, "reason": msg, "findings": []},
                extra={"capability": "deep", "reason": msg, "est_input_tokens": plan.est_input_tokens, "max_input_tokens": deep_in_cap},
            )
        rev_eff_slots = 1 if deep else tier_effective_slots(prof, spec.max_slots)
        if rev_eff_slots > 1:
            two_slot_cap = compute_effective_chunk_cap(
                prof, input_budget=plan.single_shot_input_budget, deep=False, multi_slot=True,
                single_shot=False, max_output_tokens=plan.max_output_tokens,
            )
            if plan.est_input_tokens > two_slot_cap:
                rev_eff_slots = 1
        kw_1f = {
            "prof": prof, "repo_root": repo_root, "target_path": target_path, "target_rel": target_rel,
            "diff_lines": sec_lines, "diff_bytes": sec_bytes, "changed_lines": chg_lines,
            "cpu_checks": cpu_checks, "alerts": alerts, "sync_budget_s": sync_turn_budget_s,
            "error_only": bool(spec.review_error_only), "chat_fn": chat_fn, "mgr": mgr,
            "gate_wait_s": estimate_gate_wait_fn(prof, max(256, sec_bytes // 3), out_tokens=250.0),
            "max_slots": rev_eff_slots, "skipped_files": (skipped_files or None),
            "deep": bool(deep), "emit_telemetry": emit_telemetry, "gpu_focus": gpu_focus,
        }
        return _run_gpu_dispatch(
            mgr=mgr, prof=prof, label=("review[deep]" if deep else "review"), fn=run_gpu_1file_critic,
            kw=kw_1f, max_slots=rev_eff_slots, scope_meta={"file": target_rel},
            async_job=async_job, execute_inline_as_async=execute_inline_as_async, deep=bool(deep), t0=t0,
        )

    # --- Multi-file & cross-file deep path ---
    if not ok_diff_b:
        msg = f"Multi-file code diff ({risky_diff_b:,} B) exceeds Tier {prof.tier} review ceiling ({tier_diff_cap:,} B); narrow `files` or inspect inline cpu_checks/diff."
        return inline_return(
            "handoff_to_cloud", tier=prof.tier,
            gpu_review={"status": "handoff_to_cloud", "files": file_rels, "reason": msg, "findings": []},
            extra={"reason": msg, "diff_bytes": risky_diff_b, "tier_diff_cap": tier_diff_cap},
        )
    if deep and len(risky_items) > 4:
        msg = f"Deep review spans {len(risky_items)} code files (deep cap=4); narrow `files` to the highest-risk files or run with deep=False."
        return inline_return(
            "handoff_to_cloud", tier=prof.tier,
            gpu_review={"status": "handoff_to_cloud", "files": file_rels, "reason": msg, "findings": []},
            extra={"capability": "deep", "reason": msg, "risky_files": len(risky_items), "max_files": 4},
        )

    mf_items = [(r[0], r[1], r[2], r[3], r[4]) for r in risky_items]
    if deep and bool(getattr(spec, "review_crossfile_deep", False)) and 2 <= len(risky_items) <= 4:
        comb_secs = [(r[0], r[2], r[3], Path(r[0]).suffix.lower(), True) for r in risky_items]
        p_comb = build_plan_fn(
            prof, prompt=f"Review combined {len(risky_items)}-file deep diff", context_items=[], repo_root=repo_root,
            include_git_diff=False, preformatted_sections=comb_secs, deep=True, single_shot=True,
            multi_slot=False, max_output_tokens=rev_max_out, max_chunks=1,
        )
        if p_comb.allowed and p_comb.est_input_tokens <= deep_in_cap:
            kw_cf = {
                "prof": prof, "repo_root": repo_root, "risky_items": mf_items, "skipped_files": skipped_files,
                "cpu_checks": cpu_checks, "alerts": alerts, "sync_budget_s": sync_turn_budget_s,
                "error_only": bool(spec.review_error_only), "chat_fn": chat_fn, "mgr": mgr,
                "gate_wait_s": estimate_gate_wait_fn(prof, max(256, risky_diff_b // 3), out_tokens=400.0),
                "emit_telemetry": emit_telemetry, "gpu_focus": gpu_focus,
            }
            return _run_gpu_dispatch(
                mgr=mgr, prof=prof, label="review[deep]", fn=run_gpu_crossfile_deep_critic,
                kw=kw_cf, max_slots=1, scope_meta={"files": file_rels},
                async_job=async_job, execute_inline_as_async=execute_inline_as_async, deep=True, t0=t0,
            )

    # Workload-aware concurrency routing (Sub-Phase 3.5 ST2: prevents unified-KV prefill collapse on heavy bursts)
    eff_slots = select_review_concurrency_slots(prof, risky_items, max_tier_slots=spec.max_slots, deep=bool(deep))
    for rel, _fp, sec_lines, sec_bytes, _chg, _cnt in risky_items:
        sec_tuple = [(rel, sec_lines, sec_bytes, Path(rel).suffix.lower(), True)]
        p_one = build_plan_fn(
            prof, prompt=f"Review 1-file diff for {rel}", context_items=[], repo_root=repo_root,
            include_git_diff=False, preformatted_sections=sec_tuple, deep=bool(deep), single_shot=True,
            multi_slot=(not deep and eff_slots > 1), max_output_tokens=rev_max_out, max_chunks=1,
        )
        if not p_one.allowed and not deep and eff_slots > 1:
            p_single = build_plan_fn(
                prof, prompt=f"Review 1-file diff for {rel}", context_items=[], repo_root=repo_root,
                include_git_diff=False, preformatted_sections=sec_tuple, deep=False, single_shot=True,
                multi_slot=False, max_output_tokens=rev_max_out, max_chunks=1,
            )
            if p_single.allowed:
                eff_slots, p_one = 1, p_single
        if not p_one.allowed:
            msg = p_one.handoff_reason or f"Diff for {rel} exceeds single-shot budget."
            return inline_return("handoff_to_cloud", tier=prof.tier, gpu_review={"status": "handoff_to_cloud", "file": rel, "files": file_rels, "reason": msg, "findings": []}, extra={"reason": msg})
        if deep and p_one.est_input_tokens > deep_in_cap:
            msg = f"Deep review diff for {rel} ({p_one.est_input_tokens:,} tok) exceeds Tier {prof.tier} deep input ceiling ({deep_in_cap:,} tok); narrow `files` or review with deep=False."
            return inline_return(
                "handoff_to_cloud", tier=prof.tier,
                gpu_review={"status": "handoff_to_cloud", "file": rel, "files": file_rels, "reason": msg, "findings": []},
                extra={"capability": "deep", "reason": msg, "est_input_tokens": p_one.est_input_tokens, "max_input_tokens": deep_in_cap},
            )

    max_sec_b = max((r[3] for r in risky_items), default=1024)
    kw_mf = {
        "prof": prof, "repo_root": repo_root, "risky_items": mf_items, "skipped_files": skipped_files,
        "cpu_checks": cpu_checks, "alerts": alerts, "eff_slots": eff_slots,
        "sync_budget_s": sync_turn_budget_s, "error_only": bool(spec.review_error_only),
        "chat_fn": chat_fn, "mgr": mgr,
        "gate_wait_s": estimate_gate_wait_fn(prof, max(256, max_sec_b // 3), out_tokens=250.0),
        "deep": bool(deep), "emit_telemetry": emit_telemetry, "gpu_focus": gpu_focus,
    }
    return _run_gpu_dispatch(
        mgr=mgr, prof=prof, label=("review[deep]" if deep else "review[gpu]"), fn=run_gpu_multifile_critic,
        kw=kw_mf, max_slots=eff_slots, scope_meta={"files": file_rels},
        async_job=async_job, execute_inline_as_async=execute_inline_as_async, deep=bool(deep), t0=t0,
    )


def execute_review(
    *,
    repo: str,
    files: list[str] | None = None,
    include_git_diff: bool = True,
    focus: str = "",
    deep: bool = False,
    async_job: bool = False,
    api_url: str | None = None,
    gpu_allowed: bool | None = None,
    sync_turn_budget_s: float = 90.0,
    resolve_repo_fn: Callable[..., Path | None],
    finalize_0gpu_fn: Callable[..., dict[str, Any]],
    gpu_gate_handoff_fn: Callable[..., dict[str, Any]],
    reject_sync_deep_fn: Callable[..., dict[str, Any]],
    effective_deep_input_cap_fn: Callable[..., int],
    estimate_gate_wait_fn: Callable[..., float],
    discover_backend_fn: Callable[..., Any] | None = None,
    chat_fn: Callable[..., Any] | None = None,
    capture_diff_fn: Callable[..., str] | None = None,
    build_plan_fn: Callable[..., Any] | None = None,
    get_sprint_manager_fn: Callable[..., Any] | None = None,
    run_test_distiller_fn: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """0-GPU CPU verification + hardened 1-file/multi-file/deep GPU diff critic + compound review."""
    if deep and not async_job:
        return reject_sync_deep_fn("apprentice_review")
    parsed = parse_review_focus(focus, deep=deep)
    f_clean = parsed.raw
    f_low = parsed.normalized_focus.lower()
    if deep and not parsed.wants_gpu:
        safe_f = _sanitize_focus_echo(f_clean)
        return {
            "status": "invalid_request", "capability": "deep", "focus": safe_f,
            "reason": f"deep=True is only supported for GPU diff review (focus='gpu' or ''), not focus='{safe_f}'.",
            **({"unrecognized_focus": True, "focus_warning": _format_unrecognized_focus_warning(f_clean)} if parsed.unrecognized_focus else {}),
        }

    from .backends import chat_completion, discover_backend, tier_effective_slots
    from .git_diff import capture_git_diff, discover_changed_files
    from .planner import build_execution_plan
    from .review_critic import compact_cpu_checks_diff
    from .safety import SafetyFirewallError, clean_wire_text, resolve_context_items
    from .sprint import get_sprint_manager, is_session_gpu_allowed
    from .tiers import check_allowed, get_tier_profile
    from .validators import run_builtin_cpu_checks, run_test_distiller, run_user_validators

    _discover = discover_backend_fn or discover_backend
    _chat = chat_fn or chat_completion
    _capture_diff = capture_diff_fn or capture_git_diff
    _build_plan = build_plan_fn or build_execution_plan
    _get_mgr = get_sprint_manager_fn or get_sprint_manager
    _run_tests = run_test_distiller_fn or run_test_distiller

    repo_root = resolve_repo_fn(repo, files)
    if repo_root is None:
        raise SafetyFirewallError("[MISSING_REPO] `repo` is required for apprentice_review.")

    explicit_files = bool(files)
    context_items = resolve_context_items(files or [], repo_root=repo_root, require_exists=True)
    target_paths = [p for p, _ in context_items] or discover_changed_files(repo_root)
    mgr = _get_mgr()

    def _preflight_and_dispatch_gpu(
        *, is_compound: bool, is_async_run: bool, alerts_in: list[str], t0: float,
        inline_return: Any, max_diff_chars: int,
    ) -> dict[str, Any]:
        plan = _prepare_gpu_review_plan(
            repo_root=repo_root, target_paths=list(target_paths), explicit_files=explicit_files,
            capture_diff_fn=_capture_diff, max_diff_chars=max_diff_chars,
        )
        cc = plan["cpu_checks"]
        if plan["outcome"] == "early":
            if is_compound:
                gr_early = dict(plan["gpu_review"])
                if gr_early.get("status") == "handoff_to_cloud":
                    gr_early["status"] = "degraded"
                return {"tier": "0-GPU", "cpu_checks": cc, "raw_diff_bytes": 0, "gpu_elapsed_s": 0.0, "gpu_review": gr_early}
            resp_early = inline_return(
                plan["status"], tier="0-GPU", gpu_review=plan["gpu_review"], extra=plan.get("extra"),
                cpu_override=(compact_cpu_checks_diff(cc) if plan.get("compact_cpu") else cc), mode=plan.get("mode"),
            )
            if plan.get("instant_async") and async_job:
                return {**mgr.register_instant_job("review", resp_early), "tier": "0-GPU", "focus": "gpu"}
            return resp_early

        risky_items, skipped_files = plan["risky_items"], plan["skipped_files"]
        req_cap, risky_scope = plan["req_cap"], plan["risky_scope"]
        eff_gpu_ok = is_session_gpu_allowed(mgr.session_id, via_mcp=False) if gpu_allowed is None else bool(gpu_allowed)
        if not eff_gpu_ok:
            ho = gpu_gate_handoff_fn("deep" if deep else req_cap)
            if is_compound:
                return {"tier": "0-GPU", "cpu_checks": cc, "raw_diff_bytes": 0, "gpu_elapsed_s": 0.0, "gpu_review": {"status": "skipped_0gpu", **risky_scope, "reason": ho["reason"], "findings": []}}
            return inline_return(
                "handoff_to_cloud", tier="0-GPU", cpu_override=cc,
                gpu_review={"status": "handoff_to_cloud", **risky_scope, "reason": ho["reason"], "findings": []},
                extra={k: v for k, v in ho.items() if k not in {"status", "tier"}},
            )

        prof = _discover(api_url=api_url)
        if is_compound and prof.state != "ONLINE_READY":
            return {"tier": "0-GPU", "cpu_checks": cc, "raw_diff_bytes": 0, "gpu_elapsed_s": 0.0, "gpu_review": {"status": "skipped_0gpu", **risky_scope, "reason": f"Local GPU backend is {prof.state}; deterministic checks completed on 0-GPU.", "findings": []}}
        eff_tier = prof.tier if prof.state == "ONLINE_READY" else "0-GPU"
        for cap_chk in (("deep", req_cap) if deep else (req_cap,)):
            ok_cap, rej_cap = check_allowed(cap_chk, tier=eff_tier, vram_regime=prof.vram_regime)
            if not ok_cap:
                if is_compound:
                    return {"tier": eff_tier, "cpu_checks": cc, "raw_diff_bytes": 0, "gpu_elapsed_s": 0.0, "gpu_review": {"status": "degraded", **risky_scope, "reason": str((rej_cap or {}).get("reason") or f"Capability '{cap_chk}' unavailable."), "findings": []}}
                rej_d = dict(rej_cap or {"status": "handoff_to_cloud", "capability": cap_chk})
                st_out = str(rej_d.pop("status", "handoff_to_cloud"))
                return inline_return(
                    st_out, tier=eff_tier, cpu_override=cc,
                    gpu_review={"status": st_out, **risky_scope, "reason": rej_d.get("reason", ""), "findings": []},
                    extra={**rej_d, "backend_state": prof.state, "vram_regime": prof.vram_regime},
                )

        def _comp_inline(status_in: str, *, tier: str, gpu_review: dict[str, Any], extra: dict[str, Any] | None = None, cpu_override: dict[str, Any] | None = None, mode: str | None = None) -> dict[str, Any]:
            gr_copy = dict(gpu_review)
            for k, v in (extra or {}).items():
                gr_copy.setdefault(k, v)
            if status_in in {"handoff_to_cloud", "unsupported"}:
                gr_copy["status"] = "degraded"
            return {"tier": tier, "cpu_checks": (cpu_override if cpu_override is not None else cc), "gpu_review": gr_copy, "raw_diff_bytes": 0, "gpu_elapsed_s": 0.0}

        g_res = _dispatch_gpu_review_items(
            prof=prof, repo_root=repo_root, risky_items=risky_items, skipped_files=skipped_files,
            cpu_checks=cc, alerts=alerts_in, async_job=(False if is_compound else async_job),
            mgr=mgr, t0=t0, inline_return=(_comp_inline if is_compound else (lambda st, **kw: inline_return(st, cpu_override=cc, **kw))),
            sync_turn_budget_s=sync_turn_budget_s, build_plan_fn=_build_plan, chat_fn=_chat,
            estimate_gate_wait_fn=estimate_gate_wait_fn, effective_deep_input_cap_fn=effective_deep_input_cap_fn,
            deep=deep, emit_telemetry=(not is_compound), execute_inline_as_async=(is_async_run if is_compound else False),
            gpu_focus=parsed.gpu_focus,
        )
        if not is_compound:
            return g_res
        g_met = g_res.get("metrics") or {}
        return {
            "tier": str(g_res.get("tier") or prof.tier), "model_id": g_res.get("model_id"),
            "cpu_checks": g_res.get("cpu_checks") or cc,
            "gpu_review": g_res.get("gpu_review") or {"status": str(g_res.get("status") or "error"), "findings": []},
            "grounding": g_res.get("grounding"),
            "raw_diff_bytes": int(g_met.get("raw_input_bytes") or sum(r[3] for r in risky_items)),
            "gpu_elapsed_s": float(g_met.get("gpu_elapsed_s") or 0.0),
            "prompt_tokens": int(g_met.get("prompt_tokens") or 0),
            "completion_tokens": int(g_met.get("completion_tokens") or 0),
        }

    # --- Compound review path ---
    if parsed.is_compound:
        def _run_compound(is_async_run: bool) -> dict[str, Any]:
            c_alerts = repo_validator_alerts(repo_root)
            test_to = min(300.0, max(120.0, sync_turn_budget_s * 3.0)) if is_async_run else sync_turn_budget_s
            keep_prev = parsed.wants_diff or (explicit_files and include_git_diff and not parsed.wants_gpu)
            return execute_compound_review(
                parsed=parsed, alerts=c_alerts, is_async=is_async_run, deep=bool(deep),
                run_cpu_checks_fn=lambda: run_builtin_cpu_checks(
                    repo_root, list(target_paths), include_git_diff=(include_git_diff or parsed.wants_diff),
                    include_diff_preview=keep_prev, max_diff_chars=MAX_COMPOUND_DIFF_PREVIEW_CHARS,
                    scope_diff_to_targets=explicit_files,
                ),
                run_tests_fn=(lambda: _run_tests(repo_root, focus=parsed.tests_focus or "tests", timeout_s=test_to)) if parsed.wants_tests else None,
                run_validators_fn=(lambda: run_user_validators(repo_root, list(target_paths), focus=parsed.validators_focus or "validators")) if parsed.wants_validators else None,
                run_gpu_branch_fn=(lambda: _preflight_and_dispatch_gpu(
                    is_compound=True, is_async_run=is_async_run, alerts_in=c_alerts, t0=time.perf_counter(),
                    inline_return=None, max_diff_chars=MAX_COMPOUND_DIFF_PREVIEW_CHARS,
                )) if parsed.wants_gpu else None,
            )

        if async_job:
            eff_gpu_ok = is_session_gpu_allowed(mgr.session_id, via_mcp=False) if gpu_allowed is None else bool(gpu_allowed)
            safe_focus = " ".join(clean_wire_text(parsed.normalized_focus, keep_newlines=False).split())[:280]
            if parsed.wants_gpu and eff_gpu_ok:
                async_slots = 1
                if not deep:
                    cached_p = _discover(api_url=api_url)
                    if cached_p.state == "ONLINE_READY":
                        async_slots = tier_effective_slots(cached_p, get_tier_profile(cached_p.tier).max_slots)
                sub = mgr.submit_gpu_managed("review[deep+compound]" if deep else "review[compound]", lambda: _run_compound(True), max_slots=async_slots)
                return {**sub, "mode": "compound", "focus": safe_focus, "sub_focuses": list(parsed.sub_focuses), **({"deep": True} if deep else {})}
            sub = mgr.submit_cpu("review[compound]", lambda: _run_compound(True))
            return {**sub, "tier": "0-GPU", "mode": "compound", "focus": safe_focus, "sub_focuses": list(parsed.sub_focuses)}
        return _run_compound(False)

    # --- 0-GPU single-focus path ---
    if not parsed.wants_gpu:
        focus_warn = _format_unrecognized_focus_warning(f_clean) if parsed.unrecognized_focus else None

        def _run_cpu_only() -> dict[str, Any]:
            t0 = time.perf_counter()
            alerts = repo_validator_alerts(repo_root)
            is_focused = parsed.wants_tests or parsed.wants_validators
            cpu_checks = run_builtin_cpu_checks(
                repo_root, target_paths, include_git_diff=include_git_diff,
                include_diff_preview=(not is_focused or (explicit_files and include_git_diff)),
                scope_diff_to_targets=explicit_files,
            )
            test_to = min(300.0, max(120.0, sync_turn_budget_s * 3.0)) if async_job else sync_turn_budget_s
            tests_res = _run_tests(repo_root, focus=parsed.tests_focus or f_clean, timeout_s=test_to) if parsed.wants_tests else None
            val_res = run_user_validators(repo_root, target_paths, focus=parsed.validators_focus or f_clean) if parsed.wants_validators else None
            all_passed = bool(cpu_checks.get("ok")) and (tests_res is None or bool(tests_res.get("ok"))) and (val_res is None or bool(val_res.get("ok")))
            elapsed_s = round(time.perf_counter() - t0, 4)
            if is_focused:
                raw_b = int((tests_res or {}).get("raw_output_bytes") or 0) + sum(int(r.get("raw_output_bytes") or 0) for r in ((val_res or {}).get("results") or []))
            else:
                gd_secs = (cpu_checks.get("git_diff") or {}).get("sections") or []
                diff_b = sum(int(s.get("bytes") or 0) for s in gd_secs)
                raw_b = diff_b if diff_b > 0 else (sum((p.stat().st_size for p in target_paths if p.is_file()), 0) if explicit_files else 0)
            resp: dict[str, Any] = {
                "status": "ok", "tier": "0-GPU", "all_passed": all_passed, "cpu_checks": cpu_checks,
                **({"unrecognized_focus": True, "gpu_reviewed": False, "focus_warning": focus_warn} if focus_warn else {}),
                **({"tests": tests_res} if tests_res is not None else {}),
                **({"validators": val_res} if val_res is not None else {}),
                **({"security_alerts": alerts} if alerts else {}),
            }
            eff_mode = "cpu" if parsed.unrecognized_focus else (f_low.split(":", 1)[0] or "cpu")
            return finalize_0gpu_fn(
                resp, tool="review", mode=eff_mode, status="ok", tier="0-GPU",
                raw_bytes=raw_b, elapsed_s=elapsed_s, verified_count=1 if all_passed else 0,
            )

        if async_job:
            safe_focus = "cpu" if parsed.unrecognized_focus else (f_low or "cpu")
            return {
                **mgr.submit_cpu("review", _run_cpu_only), "tier": "0-GPU", "focus": safe_focus,
                **({"unrecognized_focus": True, "gpu_reviewed": False, "focus_warning": focus_warn} if focus_warn else {}),
            }
        return _run_cpu_only()

    # --- Single-focus GPU critic path ---
    t0 = time.perf_counter()
    alerts = repo_validator_alerts(repo_root)

    def _inline_return(
        status: str, *, tier: str, gpu_review: dict[str, Any], extra: dict[str, Any] | None = None,
        cpu_override: dict[str, Any] | None = None, mode: str | None = None,
    ) -> dict[str, Any]:
        eff_cpu = cpu_override if cpu_override is not None else {}
        gd_secs_in = (eff_cpu.get("git_diff") or {}).get("sections") or []
        eff_mode = mode or ("gpu_skipped" if gpu_review.get("status") == "skipped" else ("gpu_multifile" if any(isinstance(v := gpu_review.get(k), (list, tuple, set)) and len(v) > 1 for k in ("files", "changed_files", "skipped_files")) else "gpu_1file"))
        resp: dict[str, Any] = {
            "status": status, "tier": tier, "all_passed": bool(eff_cpu.get("ok")),
            "cpu_checks": eff_cpu, "gpu_review": gpu_review,
            **({"security_alerts": alerts} if alerts else {}),
            **(extra or {}),
        }
        return finalize_0gpu_fn(
            resp, tool="review", mode=eff_mode, status=status, tier=tier,
            raw_bytes=sum(int(s.get("bytes") or 0) for s in gd_secs_in),
            elapsed_s=round(time.perf_counter() - t0, 4),
            verified_count=1 if resp["all_passed"] else 0,
        )

    return _preflight_and_dispatch_gpu(
        is_compound=False, is_async_run=False, alerts_in=alerts, t0=t0,
        inline_return=_inline_return, max_diff_chars=4000,
    )
