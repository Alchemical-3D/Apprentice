"""Lossless MCP wire slimmer, hard UTF-8 JSON envelope budgeting, and quota metrics.

Extracted from `grounding.py` into a Layer-1 leaf module so MCP stdio, read, review,
draft, and sprint modules share one canonical wire-budget engine without pulling in
source-grounding or subprocess validation logic.
"""
from __future__ import annotations

import bisect
import copy
import json
import math
import re
from typing import Any

from ._text_safety import redact_extended_secrets, redact_secrets

WIRE_ENVELOPE_CAP_BYTES = 12_000
WIRE_ENVELOPE_MULTIFILE_STEP_BYTES = 3_000
WIRE_ENVELOPE_MAX_CAP_BYTES = 24_000
WIRE_ENVELOPE_COMPOUND_MAX_BYTES = 16_000
WIRE_ENVELOPE_RESERVE_BYTES = 260
# Antigravity inline MCP spill cliff is empirically 10,240 B (10 KiB); target <=9,600 B on 1-2 file reads
# (640 B safety buffer for session_id + ledger + escaping) while preserving LL-044 12-24 KB for 3-5+ file traces.
INLINE_SOFT_TARGET_BYTES = 9_600
_WIRE_CAP_SUFFIX = "\n... [wire-capped]"
_WIRE_KEEP_METRIC_KEYS = frozenset({"elapsed_s", "net_tokens_saved", "cached"})
_MIRROR_ITEM_RE = re.compile(
    r"^(?:[^#]+#)?L\d+(?:-\d+)?: \[(?:func|method|class|const|def|literal_hit|table|alert:[A-Z]+|matched_lines)\] "
)
_WIRE_SKIPPED_SAMPLE_CAP = 5
_SMOKE_UT_RAN_RE = re.compile(r"Ran\s+(\d+)\s+tests?\s+in\s+[\d.]+s")
_SMOKE_UT_OK_RE = re.compile(r"(?m)^OK(?:\s*\([^)\n]{1,40}\))?$")
_SMOKE_PYTEST_RE = re.compile(r"\b(\d+)\s+(?:passed|failed|skipped)\b[^\n=]*")
_SMOKE_OUTPUT_TAIL_MAX_BYTES = 400


def _compact_smoke_summary(smoke: dict[str, Any]) -> str:
    """Extract a redacted 1-line pass receipt (<=120 chars) from smoke stdout/stderr."""
    comb = "\n".join(p for p in (str(smoke.get("stderr") or ""), str(smoke.get("stdout") or "")) if p).strip()
    if m_ut := _SMOKE_UT_RAN_RE.search(comb):
        m_ok = _SMOKE_UT_OK_RE.search(comb)
        return redact_extended_secrets(f"{m_ut.group(0)} {m_ok.group(0).strip()}" if m_ok else m_ut.group(0))[:120]
    if m_pt := _SMOKE_PYTEST_RE.search(comb):
        return redact_extended_secrets(m_pt.group(0).strip("= "))[:120]
    for ln in reversed(comb.splitlines()):
        if (t := ln.strip()) and not set(t) <= {"-", "=", "."}:
            return redact_extended_secrets(t)[:120]
    return ""


def _extract_smoke_test_count(smoke: dict[str, Any]) -> int | None:
    """Extract executed test count from unittest/pytest smoke output when present."""
    comb = "\n".join(p for p in (str(smoke.get("stderr") or ""), str(smoke.get("stdout") or "")) if p).strip()
    if m_ut := _SMOKE_UT_RAN_RE.search(comb):
        return int(m_ut.group(1))
    if m_pt := re.search(r"\b(\d+)\s+passed\b", comb):
        return int(m_pt.group(1))
    return None


def _compact_smoke_output_tail(smoke: dict[str, Any], *, max_bytes: int = _SMOKE_OUTPUT_TAIL_MAX_BYTES) -> str:
    """Return redacted last <=max_bytes of combined smoke stderr/stdout for high-confidence pass receipts."""
    comb = "\n".join(p for p in (str(smoke.get("stderr") or ""), str(smoke.get("stdout") or "")) if p).strip()
    if not comb:
        return ""
    clean = redact_extended_secrets(comb)
    raw = clean.encode("utf-8", errors="ignore")
    if len(raw) <= max_bytes:
        return clean
    tail = raw[-max(64, max_bytes - 4):].decode("utf-8", errors="ignore").lstrip("\n")
    return "...\n" + tail


def soft_read_char_budget(
    mode: str,
    n_items: int,
    *,
    raw_input_bytes: int = 0,
    base_budget: int = 4_800,
) -> int:
    """Two-regime soft payload budget: inline-first (<=9.6 KB wire) for 1-2 items, LL-044 completeness for 3-5+ items."""
    n = max(1, int(n_items))
    if mode == "slice":
        if n <= 2:
            return 8_800
        if n == 3:
            return 11_400
        return min(21_000, 11_400 + 3_200 * (n - 3))
    if mode == "extract":
        if n <= 2:
            return 8_600
        if n == 3:
            return 11_400
        return min(21_000, 11_400 + 4_500 * (n - 3))
    # mode == "answer"
    if n == 1:
        if base_budget >= 4_000 and raw_input_bytes > 20_480:
            extra_b = int(((raw_input_bytes - 20_480) / 16_384.0) * 1_600)
            return min(8_400, max(base_budget, 5_600) + extra_b)
        return base_budget
    if n == 2 and base_budget >= 4_000:
        return max(base_budget, 8_400)
    if base_budget >= 4_000:
        return min(21_600, max(base_budget, 6_400) + 3_200 * (n - 1))
    return base_budget


def inline_soft_wire_cap_bytes(payload: Any) -> int:
    """Return 9,600 B inline ceiling for 1-2 file extract/slice & 1-file answer; preserve LL-044 12-24 KB for 3-5+ files/tasks/reviews."""
    hard = effective_wire_cap_bytes(payload)
    if not isinstance(payload, dict) or _is_review_container(payload):
        return hard
    mode = str(payload.get("mode") or "")
    if mode not in {"slice", "extract", "answer"}:
        return hard
    if int(payload.get("expanded_files_count") or 0) > 2:
        return hard
    files_v = payload.get("files")
    n_files = len(files_v) if isinstance(files_v, list) and files_v else (1 if payload.get("file") else 0)
    if mode == "answer":
        return min(hard, INLINE_SOFT_TARGET_BYTES) if n_files <= 2 else hard
    n_slices = len(payload["slices"]) if (mode == "slice" and isinstance(payload.get("slices"), list)) else 0
    scope = max(1, n_files, n_slices)
    return min(hard, INLINE_SOFT_TARGET_BYTES) if scope <= 2 else hard


def effective_wire_cap_bytes(payload: Any) -> int:
    """Scale wire envelope cap by workload scope (12 KB single-file -> up to 24 KB multi-file/tasks; 12-16 KB review)."""
    if not isinstance(payload, dict):
        return WIRE_ENVELOPE_CAP_BYTES
    if _is_review_container(payload):
        if payload.get("mode") == "compound":
            subs = payload.get("sub_focuses")
            n_sub = len(subs) if isinstance(subs, list) and subs else 1
            return min(WIRE_ENVELOPE_COMPOUND_MAX_BYTES, WIRE_ENVELOPE_CAP_BYTES + 2_000 * max(0, n_sub - 1))
        return WIRE_ENVELOPE_CAP_BYTES

    n_scope = 1
    if payload.get("mode") == "tasks" and isinstance(payload.get("results"), list):
        n_tasks = max(len(payload["results"]), int(payload.get("task_count") or 0))
        sub_files: set[str] = set()
        for r in payload["results"]:
            if not isinstance(r, dict):
                continue
            if isinstance(r.get("file"), str) and r["file"]:
                sub_files.add(r["file"])
            if isinstance(r.get("files"), list):
                sub_files.update(str(f) for f in r["files"] if f)
        n_scope = max(1, n_tasks, len(sub_files))
    else:
        files_v = payload.get("files")
        n_files = len(files_v) if isinstance(files_v, list) and files_v else 0
        blk_files: set[str] = set()
        for fld in ("blocks", "slices", "diff_blocks"):
            seq = payload.get(fld)
            if isinstance(seq, list):
                for entry in seq:
                    if isinstance(entry, dict) and entry.get("file"):
                        blk_files.add(str(entry["file"]))
        exp_cnt = int(payload.get("expanded_files_count") or 0)
        n_exp = min(3, exp_cnt) if exp_cnt > 1 else 0
        n_slices = len(payload["slices"]) if (payload.get("mode") == "slice" and isinstance(payload.get("slices"), list)) else 0
        n_scope = max(1, n_files, len(blk_files), n_exp, n_slices)

    return min(
        WIRE_ENVELOPE_MAX_CAP_BYTES,
        WIRE_ENVELOPE_CAP_BYTES + WIRE_ENVELOPE_MULTIFILE_STEP_BYTES * max(0, n_scope - 1),
    )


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
        out["slices"] = [
            {k: v for k, v in s.items() if not (k == "file" and v == top_f)} if isinstance(s, dict) else s
            for s in out["slices"]
        ]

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
                s_cnt = _extract_smoke_test_count(val["smoke"])
                s_tail = _compact_smoke_output_tail(val["smoke"])
                val["smoke"] = {
                    "ok": True,
                    "elapsed_s": val["smoke"].get("elapsed_s", 0.0),
                    **({"test_count": s_cnt} if s_cnt is not None else {}),
                    **({"summary": s_sum} if s_sum else {}),
                    **({"output_tail": s_tail} if s_tail else {}),
                }
            out["validation"] = val
            if out.get("healed") is False:
                out.pop("healed", None)
            if out.get("written_path"):
                out.pop("staged_path", None)
            if isinstance(out.get("outline"), list) and (out.get("imports") or out.get("test_methods")):
                tm_set = {str(t) for t in (out.get("test_methods") or []) if t}
                dedup_ol: list[Any] = []
                for it in out["outline"]:
                    if not isinstance(it, str):
                        dedup_ol.append(it)
                        continue
                    if it.startswith("imports: ") or any(f"def {tm}(" in it for tm in tm_set):
                        continue
                    if ": class " in it and any(f"{tm}(" in it for tm in tm_set):
                        it = it.split(": class ", 1)[0] + ": class " + it.split(": class ", 1)[1].split(":", 1)[0]
                    dedup_ol.append(it)
                if dedup_ol:
                    out["outline"] = dedup_ol
                else:
                    out.pop("outline", None)

    gpu_rev_st = out["gpu_review"].get("status") if isinstance(out.get("gpu_review"), dict) else None
    if isinstance(out.get("cpu_checks"), dict):
        cc = dict(out["cpu_checks"])
        if cc.get("ok") is True:
            stripped = False
            for empty_k in ("py_syntax_errors", "json_errors", "secret_hits"):
                if cc.get(empty_k) == []:
                    cc.pop(empty_k, None)
                    stripped = True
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

    if out.get("mode") == "compound":
        if isinstance(out.get("tests"), dict) and out["tests"].get("ok") is True:
            out["tests"] = {
                k: v for k, v in out["tests"].items()
                if k not in {"ran", "returncode", "raw_output_bytes"}
            }
        if isinstance(out.get("validators"), dict) and isinstance(out["validators"].get("results"), list):
            slim_vrows = []
            for vr in out["validators"]["results"]:
                if not isinstance(vr, dict):
                    slim_vrows.append(vr)
                    continue
                if vr.get("ok") is True:
                    slim_vrows.append({k: v for k, v in vr.items() if k not in {"returncode", "raw_output_bytes"}})
                else:
                    slim_vrows.append({k: v for k, v in vr.items() if k != "raw_output_bytes"})
            out["validators"] = {**out["validators"], "results": slim_vrows}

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


def _sanitize_str_surrogates(text: str) -> str:
    """Replace lone UTF-16 surrogates with U+FFFD (zero allocation on clean UTF-8 strings)."""
    try:
        text.encode("utf-8")
        return text
    except UnicodeEncodeError:
        return text.encode("utf-8", errors="replace").decode("utf-8")


def _sanitize_surrogates(obj: Any) -> Any:
    """Recursively replace lone UTF-16 surrogates in nested JSON-like containers."""
    if isinstance(obj, str):
        return _sanitize_str_surrogates(obj)
    if isinstance(obj, list):
        return [_sanitize_surrogates(x) for x in obj]
    if isinstance(obj, tuple):
        return tuple(_sanitize_surrogates(x) for x in obj)
    if isinstance(obj, dict):
        return {
            (_sanitize_str_surrogates(k) if isinstance(k, str) else k): _sanitize_surrogates(v)
            for k, v in obj.items()
        }
    return obj


def serialized_utf8_bytes(obj: Any) -> int:
    """Return exact compact JSON UTF-8 byte length matching MCP wire serialization."""
    return len(json.dumps(obj, separators=(",", ":"), ensure_ascii=False).encode("utf-8", errors="replace"))


def json_str_bytes(text: str) -> int:
    """Return exact UTF-8 byte length of a JSON-serialized string (including quotes & escapes)."""
    return len(json.dumps(text, ensure_ascii=False).encode("utf-8", errors="replace"))


def truncate_text_to_json_budget(text: str, max_json_bytes: int, suffix: str = _WIRE_CAP_SUFFIX) -> str:
    """Truncate text to fit within max_json_bytes of UTF-8 JSON without splitting codepoints or corrupting escapes."""
    if not text:
        return text
    text = _sanitize_str_surrogates(text)
    if json_str_bytes(text) <= max_json_bytes:
        return text
    if max_json_bytes <= 2:
        return ""
    suf_b = json_str_bytes(suffix) if suffix else 2
    eff_suffix = suffix if suf_b <= max_json_bytes else ""
    eff_suf_inner = (suf_b - 2) if eff_suffix else 0
    # Available inner JSON bytes excluding outer quotes (2B) and eff_suffix inner bytes.
    avail_inner = max_json_bytes - 2 - eff_suf_inner
    if "\n" in text and avail_inner >= 0:
        lines = text.split("\n")
        # Prefix-sum of exact JSON-encoded byte widths (line body + 2B for '\n' escape between lines).
        cum: list[int] = []
        acc = 0
        for i, ln in enumerate(lines):
            if i > 0:
                acc += 2  # JSON escape "\\n"
            acc += json_str_bytes(ln) - 2
            cum.append(acc)
            if acc > avail_inner:
                break
        fit_n = bisect.bisect_right(cum, avail_inner)
        if fit_n >= 1:
            return "\n".join(lines[:fit_n]) + eff_suffix
    # Narrow upper bound: every character encodes to at least 1 byte in UTF-8 JSON.
    lo, hi = 0, min(len(text), max(0, avail_inner))
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if json_str_bytes(text[:mid] + eff_suffix) <= max_json_bytes:
            lo = mid
        else:
            hi = mid - 1
    if lo == 0:
        return eff_suffix if (eff_suffix and json_str_bytes(eff_suffix) <= max_json_bytes) else ""
    return text[:lo] + eff_suffix


def _wire_containers(out: dict[str, Any]) -> list[dict[str, Any]]:
    if out.get("mode") == "tasks" and isinstance(out.get("results"), list):
        return [r for r in out["results"] if isinstance(r, dict)]
    return [out]


def _is_review_container(container: dict[str, Any]) -> bool:
    return any(
        isinstance(container.get(k), dict)
        for k in ("gpu_review", "cpu_checks", "tests", "validators", "compound_results")
    )


def _is_map_container(container: dict[str, Any]) -> bool:
    if container.get("mode") != "map":
        return False
    files_v = container.get("files")
    return isinstance(files_v, list) and any(isinstance(f, dict) for f in files_v)


def _mark_wire_partial(container: dict[str, Any]) -> None:
    if (not _is_review_container(container)) or ("coverage" in container):
        container["coverage"] = "partial"
    reasons = list(container.get("partial_reasons") or [])
    if "wire_envelope_capped" not in reasons:
        reasons.append("wire_envelope_capped")
    container["partial_reasons"] = reasons


def _trim_map_container(
    out: dict[str, Any],
    cont: dict[str, Any],
    ci: int,
    max_bytes: int,
    measure_fn: Any,
    modified_containers: set[int],
) -> int:
    """Compact a mode='map' container while preserving every file record, entrypoints, and dependency_order."""
    omitted_inc = 0
    if measure_fn(out) <= max_bytes:
        return omitted_inc

    edges = cont.get("edges")
    imp_edges: list[Any] = []
    other_edges: list[Any] = []
    if isinstance(edges, list) and edges:
        imp_edges = [e for e in edges if isinstance(e, dict) and e.get("kind") == "import"]
        other_edges = [e for e in edges if not (isinstance(e, dict) and e.get("kind") == "import")]
        if len(other_edges) > 12:
            drop_n = len(other_edges) - 12
            other_edges = other_edges[:12]
            cont["edges"] = imp_edges + other_edges
            cont["edges_omitted"] = int(cont.get("edges_omitted") or 0) + drop_n
            omitted_inc += drop_n
            modified_containers.add(ci)

    files_list = cont.get("files")
    if isinstance(files_list, list) and files_list and measure_fn(out) > max_bytes:
        while measure_fn(out) > max_bytes:
            longest_idx, longest_len = -1, 2
            for fi, f_entry in enumerate(files_list):
                if isinstance(f_entry, dict) and isinstance(f_entry.get("symbols"), list):
                    slen = len(f_entry["symbols"])
                    if slen > longest_len:
                        longest_len = slen
                        longest_idx = fi
            if longest_idx == -1:
                break
            f_entry = files_list[longest_idx]
            drop_n = max(1, (longest_len - 2) // 2)
            f_entry["symbols"] = f_entry["symbols"][:-drop_n]
            f_entry["symbols_omitted"] = int(f_entry.get("symbols_omitted") or 0) + drop_n
            omitted_inc += drop_n
            modified_containers.add(ci)

    if imp_edges and measure_fn(out) > max_bytes:
        for ed in imp_edges:
            if isinstance(ed, dict) and isinstance(ed.get("symbols"), list) and len(ed["symbols"]) > 3:
                extra = len(ed["symbols"]) - 3
                ed["symbols"] = [*ed["symbols"][:3], f"+{extra}"]
                modified_containers.add(ci)
    if other_edges and measure_fn(out) > max_bytes:
        while other_edges and measure_fn(out) > max_bytes:
            step = max(1, len(other_edges) // 2)
            other_edges = other_edges[:-step]
            cont["edges"] = imp_edges + other_edges
            cont["edges_omitted"] = int(cont.get("edges_omitted") or 0) + step
            omitted_inc += step
            modified_containers.add(ci)

    if measure_fn(out) > max_bytes and "synthesis" in cont:
        syn = cont.get("synthesis")
        if isinstance(syn, list):
            while syn and measure_fn(out) > max_bytes:
                syn.pop()
                omitted_inc += 1
                modified_containers.add(ci)
        elif isinstance(syn, str) and json_str_bytes(syn) > 120:
            over = measure_fn(out) - max_bytes
            cur_sz = json_str_bytes(syn)
            cont["synthesis"] = truncate_text_to_json_budget(syn, max(120, cur_sz - over - 24), suffix="...")
            modified_containers.add(ci)

    if imp_edges and measure_fn(out) > max_bytes:
        while imp_edges and measure_fn(out) > max_bytes:
            step = max(1, len(imp_edges) // 2)
            imp_edges = imp_edges[:-step]
            cont["edges"] = imp_edges
            cont["edges_omitted"] = int(cont.get("edges_omitted") or 0) + step
            omitted_inc += step
            modified_containers.add(ci)
    if isinstance(files_list, list) and measure_fn(out) > max_bytes:
        while (cur_b := measure_fn(out)) > max_bytes:
            est_b = cur_b
            popped_any = False
            while est_b > max_bytes:
                longest_idx, longest_len = -1, 0
                for fi, f_entry in enumerate(files_list):
                    if isinstance(f_entry, dict) and isinstance(f_entry.get("symbols"), list):
                        slen = len(f_entry["symbols"])
                        if slen > longest_len:
                            longest_len = slen
                            longest_idx = fi
                if longest_idx == -1:
                    break
                f_entry = files_list[longest_idx]
                ev = f_entry["symbols"].pop()
                est_b -= serialized_utf8_bytes(ev) + 1
                f_entry["symbols_omitted"] = int(f_entry.get("symbols_omitted") or 0) + 1
                omitted_inc += 1
                modified_containers.add(ci)
                popped_any = True
            if not popped_any:
                break
    return omitted_inc


def _shrink_dict_str_fields(
    targets: list[tuple[dict[str, Any], str, int]],
    out: dict[str, Any],
    max_bytes: int,
    measure_fn: Any,
) -> bool:
    """Water-fill shrink string fields across review sub-objects while respecting per-field floors."""
    changed = False
    for _ in range(6):
        cur_b = measure_fn(out)
        if cur_b <= max_bytes:
            break
        over = cur_b - max_bytes
        active: list[tuple[int, dict[str, Any], str, int]] = []
        for obj, key, floor_b in targets:
            val = obj.get(key)
            if isinstance(val, str):
                sz = json_str_bytes(val)
                if sz > floor_b:
                    active.append((sz, obj, key, floor_b))
        if not active:
            break
        total_excess = sum(sz - fl for sz, _, _, fl in active)
        if total_excess <= 0:
            break
        target_cut = min(total_excess, over + 24 * len(active))
        step_changed = False
        for sz, obj, key, fl in sorted(active, key=lambda x: -(x[0] - x[3])):
            excess = sz - fl
            cut = max(1, int(round(target_cut * (excess / total_excess))))
            new_cap = max(fl, sz - cut)
            new_val = truncate_text_to_json_budget(obj[key], new_cap, suffix="...")
            if new_val != obj[key]:
                obj[key] = new_val
                changed = True
                step_changed = True
        if not step_changed:
            break
    return changed


def _trim_review_container(
    out: dict[str, Any],
    cont: dict[str, Any],
    ci: int,
    max_bytes: int,
    measure_fn: Any,
    modified_containers: set[int],
) -> int:
    """Compact an apprentice_review (single-focus or compound) container while preserving verdicts & security alerts."""
    omitted_inc = 0
    if measure_fn(out) <= max_bytes:
        return omitted_inc

    cc = cont.get("cpu_checks")
    if isinstance(cc, dict):
        gd = cc.get("git_diff")
        if isinstance(gd, dict):
            for dk in ("preview", "diff_preview", "diff"):
                if isinstance(gd.get(dk), str) and json_str_bytes(gd[dk]) > 320 and measure_fn(out) > max_bytes:
                    gd[dk] = truncate_text_to_json_budget(gd[dk], 320, suffix="\n... [wire-capped]")
                    modified_containers.add(ci)
            secs = gd.get("sections")
            if isinstance(secs, list) and measure_fn(out) > max_bytes:
                for sec in secs:
                    if isinstance(sec, dict):
                        for sk in ("diff", "text", "preview", "hunk"):
                            if isinstance(sec.get(sk), str) and json_str_bytes(sec[sk]) > 200:
                                sec[sk] = truncate_text_to_json_budget(sec[sk], 200, suffix="...")
                                modified_containers.add(ci)
                while len(secs) > 4 and measure_fn(out) > max_bytes:
                    secs.pop()
                    omitted_inc += 1
                    modified_containers.add(ci)

    gr = cont.get("gpu_review")
    if isinstance(gr, dict) and measure_fn(out) > max_bytes:
        sk_list = gr.get("skipped_files")
        if isinstance(sk_list, list) and len(sk_list) > 6:
            extra = len(sk_list) - 6
            gr["skipped_files"] = sk_list[:6]
            gr["skipped_files_more"] = int(gr.get("skipped_files_more") or 0) + extra
            omitted_inc += extra
            modified_containers.add(ci)
        fres = gr.get("file_results")
        if isinstance(fres, list) and measure_fn(out) > max_bytes:
            kept_fr = [r for r in fres if not (isinstance(r, dict) and r.get("status") == "ok" and not r.get("findings"))]
            if len(kept_fr) < len(fres):
                gr["file_results"] = kept_fr
                modified_containers.add(ci)

    if measure_fn(out) > max_bytes:
        str_targets: list[tuple[dict[str, Any], str, int]] = []
        tests_obj = cont.get("tests")
        if isinstance(tests_obj, dict):
            for tk in ("traceback", "output_tail", "failure_excerpt", "output", "stderr_tail", "stdout_tail", "receipt"):
                if isinstance(tests_obj.get(tk), str):
                    str_targets.append((tests_obj, tk, 160))
        val_obj = cont.get("validators")
        if isinstance(val_obj, dict) and isinstance(val_obj.get("results"), list):
            for vr in val_obj["results"]:
                if isinstance(vr, dict):
                    for vk in ("tail", "output_tail", "stdout_tail", "stderr_tail", "output", "excerpt", "receipt"):
                        if isinstance(vr.get(vk), str):
                            str_targets.append((vr, vk, 120))
        cr = cont.get("compound_results")
        if isinstance(cr, dict):
            for ck in ("diff_summary", "test_summary", "validator_summary", "gpu_summary"):
                if isinstance(cr.get(ck), str):
                    str_targets.append((cr, ck, 120))
        if isinstance(gr, dict) and isinstance(gr.get("summary"), str):
            str_targets.append((gr, "summary", 120))
        if isinstance(cc, dict) and isinstance(cc.get("git_diff"), dict):
            for dk in ("preview", "diff_preview", "diff"):
                if isinstance(cc["git_diff"].get(dk), str):
                    str_targets.append((cc["git_diff"], dk, 80))
        if str_targets and _shrink_dict_str_fields(str_targets, out, max_bytes, measure_fn):
            modified_containers.add(ci)

    sev_rank = {"info": 0, "note": 0, "low": 0, "warn": 1, "warning": 1, "medium": 1, "error": 2, "high": 2, "critical": 3}
    finding_holders: list[dict[str, Any]] = []
    if isinstance(gr, dict) and isinstance(gr.get("findings"), list):
        finding_holders.append(gr)
    if isinstance(cont.get("compound_results"), dict) and isinstance(cont["compound_results"].get("findings"), list):
        finding_holders.append(cont["compound_results"])

    if finding_holders and measure_fn(out) > max_bytes:
        f_targets: list[tuple[dict[str, Any], str, int]] = []
        for holder in finding_holders:
            for f_item in holder["findings"]:
                if isinstance(f_item, dict):
                    for fk in ("finding", "issue", "quote", "fix", "detail", "message", "snippet", "description"):
                        if isinstance(f_item.get(fk), str):
                            f_targets.append((f_item, fk, 120))
        if f_targets and _shrink_dict_str_fields(f_targets, out, max_bytes, measure_fn):
            modified_containers.add(ci)

    if finding_holders and measure_fn(out) > max_bytes:
        while (cur_b := measure_fn(out)) > max_bytes:
            est_b = cur_b
            dropped_one = False
            while est_b > max_bytes:
                step_dropped = False
                for holder in sorted(finding_holders, key=lambda h: -len(h["findings"])):
                    flist = holder["findings"]
                    if not flist:
                        continue
                    drop_idx = max(
                        range(len(flist)),
                        key=lambda idx: (
                            -sev_rank.get(str((flist[idx] or {}).get("severity") or "warn").lower(), 1)
                            if isinstance(flist[idx], dict) else 0,
                            idx,
                        ),
                    )
                    ev = flist.pop(drop_idx)
                    est_b -= serialized_utf8_bytes(ev) + 1
                    holder["findings_more"] = int(holder.get("findings_more") or 0) + 1
                    omitted_inc += 1
                    modified_containers.add(ci)
                    dropped_one = True
                    step_dropped = True
                    if est_b <= max_bytes:
                        break
                if not step_dropped:
                    break
            if not dropped_one:
                break

    if measure_fn(out) > max_bytes and isinstance(cc, dict):
        for err_k in ("py_syntax_errors", "json_errors", "secret_hits"):
            elist = cc.get(err_k)
            if isinstance(elist, list) and len(elist) > 3 and measure_fn(out) > max_bytes:
                extra = len(elist) - 3
                cc[err_k] = elist[:3]
                cc[f"{err_k}_more"] = int(cc.get(f"{err_k}_more") or 0) + extra
                omitted_inc += extra
                modified_containers.add(ci)
    if measure_fn(out) > max_bytes and isinstance(cont.get("tests"), dict):
        t_fails = cont["tests"].get("failures")
        while isinstance(t_fails, list) and len(t_fails) > 1 and measure_fn(out) > max_bytes:
            t_fails.pop()
            omitted_inc += 1
            modified_containers.add(ci)
        if isinstance(t_fails, list) and len(t_fails) == 1 and isinstance(t_fails[0], str) and measure_fn(out) > max_bytes:
            over = measure_fn(out) - max_bytes
            cur_sz = json_str_bytes(t_fails[0])
            if cur_sz > 120:
                t_fails[0] = truncate_text_to_json_budget(t_fails[0], max(120, cur_sz - over - 24), suffix="...")
                modified_containers.add(ci)
    if measure_fn(out) > max_bytes and isinstance(cont.get("validators"), dict):
        v_rows = cont["validators"].get("results")
        while isinstance(v_rows, list) and len(v_rows) > 1 and measure_fn(out) > max_bytes:
            v_rows.pop()
            omitted_inc += 1
            modified_containers.add(ci)
    return omitted_inc


def _compact_envelope_metadata(
    target: dict[str, Any],
    *,
    aggressive: bool = False,
) -> bool:
    """Compact oversized envelope metadata (`warnings`, `warning`, `summary`, `ready_jobs`) to protect file floors."""
    changed = False
    max_sum = 64 if aggressive else 160
    max_warn_str = 64 if aggressive else 140
    max_warn_items = 0 if aggressive else 3

    if isinstance(target.get("summary"), str) and json_str_bytes(target["summary"]) > max_sum:
        target["summary"] = truncate_text_to_json_budget(target["summary"], max_sum, suffix="...")
        changed = True
    if aggressive:
        for k in ("reason", "error"):
            if isinstance(target.get(k), str) and json_str_bytes(target[k]) > 64:
                target[k] = truncate_text_to_json_budget(target[k], 64, suffix="...")
                changed = True
    if isinstance(target.get("warning"), str) and json_str_bytes(target["warning"]) > max_warn_str:
        if aggressive:
            target.pop("warning", None)
        else:
            target["warning"] = truncate_text_to_json_budget(target["warning"], max_warn_str, suffix="...")
        changed = True
    warns = target.get("warnings")
    if isinstance(warns, list) and warns:
        if aggressive:
            target.pop("warnings", None)
            target.pop("warnings_more", None)
            changed = True
        else:
            new_w: list[Any] = []
            for w in warns[:max_warn_items]:
                if isinstance(w, str) and json_str_bytes(w) > max_warn_str:
                    new_w.append(truncate_text_to_json_budget(w, max_warn_str, suffix="..."))
                    changed = True
                elif isinstance(w, dict):
                    wd = dict(w)
                    for wk, wv in list(wd.items()):
                        if isinstance(wv, str) and json_str_bytes(wv) > max_warn_str:
                            wd[wk] = truncate_text_to_json_budget(wv, max_warn_str, suffix="...")
                            changed = True
                    new_w.append(wd)
                else:
                    new_w.append(w)
            if len(warns) > max_warn_items:
                target["warnings_more"] = int(target.get("warnings_more") or 0) + (len(warns) - max_warn_items)
                changed = True
            if changed:
                target["warnings"] = new_w
    elif isinstance(warns, str) and json_str_bytes(warns) > max_warn_str:
        if aggressive:
            target.pop("warnings", None)
        else:
            target["warnings"] = truncate_text_to_json_budget(warns, max_warn_str, suffix="...")
        changed = True

    rjobs = target.get("ready_jobs")
    if isinstance(rjobs, list) and rjobs:
        if aggressive:
            target.pop("ready_jobs", None)
            changed = True
        elif serialized_utf8_bytes(rjobs) > 280:
            compact_rj = [
                {k: rj[k] for k in ("job_id", "kind", "status") if k in rj}
                if isinstance(rj, dict) else rj
                for rj in rjobs[:3]
            ]
            if compact_rj != rjobs:
                target["ready_jobs"] = compact_rj
                changed = True
    return changed


def trim_to_wire_budget(
    payload: dict[str, Any],
    *,
    max_bytes: int = WIRE_ENVELOPE_CAP_BYTES,
    measure_slim: bool = False,
    envelope_overhead: int = 0,
    extra_trimmers: Any = None,
) -> dict[str, Any]:
    """Enforce a hard UTF-8 serialized JSON wire-envelope cap across read, review, and map payloads."""
    if not isinstance(payload, dict) or max_bytes <= 0:
        return payload

    def _measure_with_surrogate_check(obj: dict[str, Any]) -> tuple[int, bool]:
        cand = slim_wire_dict(obj) if measure_slim else obj
        raw = json.dumps(cand, separators=(",", ":"), ensure_ascii=False)
        try:
            return len(raw.encode("utf-8")) + envelope_overhead, False
        except UnicodeEncodeError:
            return len(raw.encode("utf-8", errors="replace")) + envelope_overhead, True

    def _measure(obj: dict[str, Any]) -> int:
        cand = slim_wire_dict(obj) if measure_slim else obj
        return serialized_utf8_bytes(cand) + envelope_overhead

    init_b, had_surrogates = _measure_with_surrogate_check(payload)
    if init_b <= max_bytes and not had_surrogates:
        return payload

    out = _sanitize_surrogates(copy.deepcopy(payload)) if had_surrogates else copy.deepcopy(payload)
    if had_surrogates and _measure(out) <= max_bytes:
        return out

    containers = _wire_containers(out)
    omitted_blocks = int(out.get("omitted_blocks_count") or 0)
    modified_containers: set[int] = set()

    def _stamp_meta() -> None:
        out["wire_capped"] = True
        out["omitted_blocks_count"] = omitted_blocks
        if out.get("mode") != "tasks":
            _mark_wire_partial(out)
        else:
            for ci in modified_containers:
                if 0 <= ci < len(containers):
                    _mark_wire_partial(containers[ci])

    _stamp_meta()

    if extra_trimmers and _measure(out) > max_bytes:
        for trimmer in extra_trimmers:
            if _measure(out) <= max_bytes:
                break
            delta = trimmer(out, max_bytes)
            if isinstance(delta, int) and delta > 0:
                omitted_blocks += delta
            _stamp_meta()

    if _measure(out) > max_bytes and _compact_envelope_metadata(out, aggressive=False):
        if out.get("mode") != "tasks":
            modified_containers.add(0)
    for ci, cont in enumerate(containers):
        if _measure(out) <= max_bytes:
            break
        if cont is not out and _compact_envelope_metadata(cont, aggressive=False):
            modified_containers.add(ci)
        if _measure(out) <= max_bytes:
            break
        if cont.get("outline_anchors"):
            cont.pop("outline_anchors", None)
            modified_containers.add(ci)
        if _measure(out) <= max_bytes:
            break
        has_verbatim = bool(cont.get("blocks") or cont.get("slices") or cont.get("diff_blocks"))
        if has_verbatim and isinstance(cont.get("items"), list) and cont["items"]:
            cont.pop("items", None)
            modified_containers.add(ci)
        if _measure(out) <= max_bytes:
            break
        if has_verbatim and isinstance(cont.get("summary"), str) and json_str_bytes(cont["summary"]) > 160:
            cont["summary"] = truncate_text_to_json_budget(cont["summary"], 160, suffix="...")
            modified_containers.add(ci)
    _stamp_meta()

    if _measure(out) > max_bytes:
        for ci, cont in enumerate(containers):
            if _measure(out) <= max_bytes:
                break
            if _is_map_container(cont):
                omitted_blocks += _trim_map_container(out, cont, ci, max_bytes, _measure, modified_containers)
                _stamp_meta()
            elif _is_review_container(cont):
                omitted_blocks += _trim_review_container(out, cont, ci, max_bytes, _measure, modified_containers)
                _stamp_meta()

    def _drop_excess_from_field(field_name: str, *, key_fn: Any) -> None:
        nonlocal omitted_blocks
        for _ in range(4):
            cur_b = _measure(out)
            if cur_b <= max_bytes:
                return
            groups: dict[tuple[int, str], list[tuple[int, int, int]]] = {}
            totals: dict[tuple[int, str], int] = {}
            for ci, cont in enumerate(containers):
                seq = cont.get(field_name)
                if not isinstance(seq, list):
                    continue
                for bi, entry in enumerate(seq):
                    fkey = key_fn(cont, entry)
                    if fkey is None:
                        continue
                    gk = (ci, fkey)
                    sz = serialized_utf8_bytes(entry) + 1
                    groups.setdefault(gk, []).append((ci, bi, sz))
                    totals[gk] = totals.get(gk, 0) + sz
            droppable_keys = [gk for gk, grp in groups.items() if len(grp) > 1]
            if not droppable_keys:
                return
            est_b = cur_b
            to_drop: dict[int, set[int]] = {}
            while est_b > max_bytes:
                best_gk = None
                best_tot = -1
                for gk in droppable_keys:
                    if len(groups[gk]) > 1:
                        t = totals[gk]
                        if t > best_tot or (t == best_tot and best_gk is not None and gk < best_gk):
                            best_tot = t
                            best_gk = gk
                if best_gk is None:
                    break
                ci_drop, bi_drop, sz_drop = groups[best_gk].pop()
                totals[best_gk] -= sz_drop
                est_b -= sz_drop
                to_drop.setdefault(ci_drop, set()).add(bi_drop)
                omitted_blocks += 1
                modified_containers.add(ci_drop)
            if not to_drop:
                return
            for ci_d, idx_set in to_drop.items():
                containers[ci_d][field_name] = [
                    entry for idx_i, entry in enumerate(containers[ci_d][field_name]) if idx_i not in idx_set
                ]
            _stamp_meta()

    def _block_key(cont: dict[str, Any], entry: Any) -> str | None:
        return str(entry.get("file") or cont.get("file") or "") if isinstance(entry, dict) else None

    def _item_key(cont: dict[str, Any], it: Any) -> str:
        if isinstance(it, str):
            if "#" in it:
                return it.split("#", 1)[0]
            if " (" in it:
                return it.split(" (", 1)[0]
            return str(cont.get("file") or "")
        if isinstance(it, dict):
            return str(it.get("file") or cont.get("file") or "")
        return str(cont.get("file") or "")

    for fld in ("blocks", "slices", "diff_blocks"):
        if _measure(out) <= max_bytes:
            break
        _drop_excess_from_field(fld, key_fn=_block_key)
    if _measure(out) > max_bytes:
        _drop_excess_from_field("items", key_fn=_item_key)
    if _measure(out) > max_bytes:
        for ci, cont in enumerate(containers):
            if cont.get("markers") and _measure(out) > max_bytes:
                cont.pop("markers", None)
                modified_containers.add(ci)
                _stamp_meta()

    if _measure(out) > max_bytes:
        wf_slots: list[tuple[str, int, Any, int | None]] = []
        for ci, cont in enumerate(containers):
            for fld in ("blocks", "slices", "diff_blocks"):
                seq = cont.get(fld)
                if isinstance(seq, list):
                    for entry in seq:
                        if isinstance(entry, dict) and isinstance(entry.get("text"), str):
                            wf_slots.append(("block", ci, entry, None))
            iseq = cont.get("items")
            if isinstance(iseq, list):
                for ii, it in enumerate(iseq):
                    if isinstance(it, str) and json_str_bytes(it) > 24:
                        wf_slots.append(("item", ci, iseq, ii))
        for pass_idx in range(8):
            cur_b = _measure(out)
            if cur_b <= max_bytes or not wf_slots:
                break
            over = cur_b - max_bytes
            t_sizes = [
                json_str_bytes(holder["text"] if kind == "block" else holder[idx_i])
                for kind, _, holder, idx_i in wf_slots
            ]
            total_t = sum(t_sizes)
            if total_t <= 0:
                break
            unmarked = sum(1 for kind, _, holder, _ in wf_slots if kind == "block" and not holder.get("truncated"))
            pad_b = 18 * unmarked if pass_idx == 0 else 24
            target_t = max(0, total_t - over - pad_b)
            rem_b, rem_n = target_t, len(wf_slots)
            caps: dict[int, int] = {}
            for idx_e, sz in sorted(enumerate(t_sizes), key=lambda p: p[1]):
                share = rem_b // rem_n if rem_n > 0 else 0
                alloc = min(sz, share)
                caps[idx_e] = alloc
                rem_b, rem_n = max(0, rem_b - alloc), rem_n - 1
            shrunk_any = False
            for idx_e, (kind, ci, holder, idx_i) in enumerate(wf_slots):
                cap_e = caps[idx_e]
                if t_sizes[idx_e] > cap_e:
                    if kind == "block":
                        new_txt = truncate_text_to_json_budget(holder["text"], cap_e)
                        if new_txt != holder["text"]:
                            holder["text"] = new_txt
                            holder["truncated"] = True
                            modified_containers.add(ci)
                            shrunk_any = True
                    else:
                        old_s = holder[idx_i]
                        new_s = truncate_text_to_json_budget(old_s, max(24, cap_e), suffix="...")
                        if new_s != old_s:
                            holder[idx_i] = new_s
                            modified_containers.add(ci)
                            shrunk_any = True
            _stamp_meta()
            if not shrunk_any:
                break

    if _measure(out) > max_bytes:
        _compact_envelope_metadata(out, aggressive=True)
        for ci, cont in enumerate(containers):
            if cont is not out and _compact_envelope_metadata(cont, aggressive=True):
                modified_containers.add(ci)
        _stamp_meta()
    if _measure(out) > max_bytes:
        evict_fields = ("blocks", "slices", "diff_blocks", "items")
        while (cur_b := _measure(out)) > max_bytes:
            est_b = cur_b
            evicted_any = False
            while est_b > max_bytes:
                best: tuple[int, int, str] | None = None
                best_len = 0
                for ci, cont in enumerate(containers):
                    for fld in evict_fields:
                        seq = cont.get(fld)
                        if isinstance(seq, list) and len(seq) > best_len:
                            best_len = len(seq)
                            best = (ci, best_len, fld)
                if best is None:
                    break
                ci_ev, _, fld_ev = best
                cont_ev = containers[ci_ev]
                evicted = cont_ev[fld_ev].pop()
                est_b -= serialized_utf8_bytes(evicted) + 1
                omitted_blocks += 1
                modified_containers.add(ci_ev)
                evicted_any = True
                if isinstance(evicted, dict) and fld_ev in {"blocks", "slices", "diff_blocks"}:
                    ef = str(evicted.get("file") or "")
                    if ef and not any(
                        isinstance(b, dict) and str(b.get("file") or cont_ev.get("file") or "") == ef
                        for k_f in ("blocks", "slices", "diff_blocks")
                        for b in (cont_ev.get(k_f) or [])
                    ):
                        unrep = list(cont_ev.get("unrepresented_files") or [])
                        if ef not in unrep:
                            unrep.append(ef)
                            cont_ev["unrepresented_files"] = sorted(unrep)
                            est_b += json_str_bytes(ef) + 2
                        prs = list(cont_ev.get("partial_reasons") or [])
                        if "unrepresented_files" not in prs:
                            prs.append("unrepresented_files")
                            cont_ev["partial_reasons"] = prs
            _stamp_meta()
            if not evicted_any:
                break
    return out


def measure_slim_wire_bytes(resp_wire_obj: dict[str, Any]) -> int:
    """Measure canonical post-slim JSON wire payload bytes (+130 B MCP envelope overhead)."""
    slim_obj = slim_wire_dict(resp_wire_obj)
    return serialized_utf8_bytes(slim_obj) + 130


def compute_quota_metrics(raw_bytes: int, resp_wire_obj: dict[str, Any]) -> dict[str, Any]:
    """Compute honest post-slim wire byte & net token savings metrics (shared across read & review)."""
    native_base = int(raw_bytes / 3.5) + 45 if raw_bytes > 0 else 0
    wire_bytes = measure_slim_wire_bytes(resp_wire_obj)
    net_tok = (native_base - (math.ceil(wire_bytes / 3.4) + 40)) if native_base > 0 else 0
    return {
        "native_baseline_tokens": native_base,
        "wire_bytes": wire_bytes,
        "net_tokens_saved": net_tok,
        "weighted_tokens_saved": net_tok,
        "net_savings_pct": round(100.0 * net_tok / native_base, 1) if native_base > 0 else None,
    }
