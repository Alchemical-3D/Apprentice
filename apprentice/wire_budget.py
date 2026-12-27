"""Portable dynamic wire budgeting, lossless MCP wire slimmer, and quota metrics.

Layer-1 leaf module (`[.foundation, .safety]`): shared across MCP stdio, read,
review, draft, and sprint without pulling in grounding or subprocess logic.
Zero host-specific spill thresholds; override globally via `APPRENTICE_WIRE_CAP_BYTES`.
"""
from __future__ import annotations

import bisect
import copy
import json
import math
import os
import re
from typing import Any

from .safety import redact_extended_secrets

WIRE_CAP_ENV_VAR = "APPRENTICE_WIRE_CAP_BYTES"
MIN_WIRE_CAP_BYTES = 4_096
MAX_ENV_WIRE_CAP_BYTES = 65_536

WIRE_ENVELOPE_CAP_BYTES = 12_000
WIRE_ENVELOPE_MULTIFILE_STEP_BYTES = 3_000
WIRE_ENVELOPE_MAX_CAP_BYTES = 24_000
WIRE_ENVELOPE_COMPOUND_MAX_BYTES = 16_000
WIRE_ENVELOPE_RESERVE_BYTES = 260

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
_SEV_RANK = {"info": 0, "note": 0, "low": 0, "warn": 1, "warning": 1, "medium": 1, "error": 2, "high": 2, "critical": 3}
_BLOCK_FIELDS = ("blocks", "slices", "diff_blocks")


def configured_wire_cap_bytes() -> int | None:
    """Return validated `APPRENTICE_WIRE_CAP_BYTES` override (clamped 4 KB..64 KB), or None if unset."""
    raw = os.environ.get(WIRE_CAP_ENV_VAR, "").strip()
    if not raw:
        return None
    try:
        val = int(raw)
    except ValueError:
        return None
    if val <= 0:
        return None
    return max(MIN_WIRE_CAP_BYTES, min(MAX_ENV_WIRE_CAP_BYTES, val))


def _is_review_container(container: dict[str, Any]) -> bool:
    return any(isinstance(container.get(k), dict) for k in ("gpu_review", "cpu_checks", "tests", "validators", "compound_results"))


def effective_wire_cap_bytes(payload: Any) -> int:
    """Portable dynamic wire envelope cap: env override, else 12 KB..24 KB by scope (12-16 KB compound review)."""
    if (env_cap := configured_wire_cap_bytes()) is not None:
        return env_cap
    if not isinstance(payload, dict):
        return WIRE_ENVELOPE_CAP_BYTES
    if _is_review_container(payload):
        if payload.get("mode") == "compound":
            subs = payload.get("sub_focuses")
            n_sub = len(subs) if isinstance(subs, list) and subs else 1
            return min(WIRE_ENVELOPE_COMPOUND_MAX_BYTES, WIRE_ENVELOPE_CAP_BYTES + 2_000 * max(0, n_sub - 1))
        return WIRE_ENVELOPE_CAP_BYTES

    if payload.get("mode") == "tasks" and isinstance(payload.get("results"), list):
        sub_files: set[str] = set()
        for r in payload["results"]:
            if not isinstance(r, dict):
                continue
            if isinstance(r.get("file"), str) and r["file"]:
                sub_files.add(r["file"])
            if isinstance(r.get("files"), list):
                sub_files.update(str(f) for f in r["files"] if f)
        n_scope = max(1, len(payload["results"]), int(payload.get("task_count") or 0), len(sub_files))
    else:
        files_v = payload.get("files")
        n_files = len(files_v) if isinstance(files_v, list) and files_v else 0
        blk_files = {
            str(entry["file"])
            for fld in _BLOCK_FIELDS
            for entry in (payload.get(fld) or [])
            if isinstance(entry, dict) and entry.get("file")
        }
        exp_cnt = int(payload.get("expanded_files_count") or 0)
        n_exp = min(3, exp_cnt) if exp_cnt > 1 else 0
        n_slices = len(payload["slices"]) if (payload.get("mode") == "slice" and isinstance(payload.get("slices"), list)) else 0
        n_scope = max(1, n_files, len(blk_files), n_exp, n_slices)

    return min(WIRE_ENVELOPE_MAX_CAP_BYTES, WIRE_ENVELOPE_CAP_BYTES + WIRE_ENVELOPE_MULTIFILE_STEP_BYTES * max(0, n_scope - 1))


def soft_read_char_budget(
    mode: str,
    n_items: int,
    *,
    raw_input_bytes: int = 0,
    base_budget: int = 4_800,
) -> int:
    """Continuous portable soft body budget derived from the dynamic wire envelope (no host-specific cliffs)."""
    n = max(1, int(n_items))
    wire_cap = configured_wire_cap_bytes()
    if wire_cap is None:
        wire_cap = min(WIRE_ENVELOPE_MAX_CAP_BYTES, WIRE_ENVELOPE_CAP_BYTES + WIRE_ENVELOPE_MULTIFILE_STEP_BYTES * (n - 1))
    body_cap = max(2_000, wire_cap - 1_800)
    if mode in {"slice", "extract"}:
        return body_cap
    if base_budget < 4_000:
        return min(base_budget, body_cap)
    if n == 1:
        if raw_input_bytes > 16_384:
            extra_b = int(((raw_input_bytes - 16_384) / 16_384.0) * 1_800)
            return min(body_cap, max(base_budget, 5_600) + extra_b)
        return min(base_budget, body_cap)
    return min(body_cap, max(base_budget, 6_400) + 3_200 * (n - 1))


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
    """Return redacted last <=max_bytes of combined smoke stderr/stdout."""
    comb = "\n".join(p for p in (str(smoke.get("stderr") or ""), str(smoke.get("stdout") or "")) if p).strip()
    if not comb:
        return ""
    clean = redact_extended_secrets(comb)
    raw = clean.encode("utf-8", errors="ignore")
    if len(raw) <= max_bytes:
        return clean
    return "...\n" + raw[-max(64, max_bytes - 4):].decode("utf-8", errors="ignore").lstrip("\n")


def _compact_skipped_entry(item: Any) -> Any:
    if not isinstance(item, dict):
        return item
    fname = str(item.get("file") or "")
    reason = str(item.get("reason") or "skipped").removeprefix("non_code_diff:")
    chg = int(item.get("changed_lines") or 0)
    return f"{fname} ({reason}, {chg}L)" if chg > 0 else f"{fname} ({reason})"


def _slim_blocks(seq: list[Any], top_f: Any, *, drop_line_ints: bool = False) -> list[Any]:
    out = []
    for b in seq:
        if not isinstance(b, dict):
            out.append(b)
            continue
        has_lines = drop_line_ints and bool(b.get("lines"))
        out.append({
            k: v for k, v in b.items()
            if not (top_f and k == "file" and v == top_f)
            and not (has_lines and k in {"start_line", "end_line"})
            and not (k == "truncated" and v is False)
        })
    return out


def slim_wire_dict(obj: Any) -> Any:
    """Lossless MCP wire slimmer: removes boilerplate/tautologies while preserving verbatim blocks, diffs, errors & fallbacks."""
    if not isinstance(obj, dict):
        return obj
    out = dict(obj)
    orig_prov, is_clean_ok = out.get("provenance"), (out.get("status") == "ok")

    if isinstance(out.get("metrics"), dict):
        m = {k: v for k, v in out["metrics"].items() if k in _WIRE_KEEP_METRIC_KEYS}
        if float(out["metrics"].get("gpu_elapsed_s") or 0.0) > 0.0:
            m["gpu_elapsed_s"] = out["metrics"]["gpu_elapsed_s"]
        out["metrics"] = m

    if isinstance(out.get("grounding"), dict):
        grd = out["grounding"]
        if int(grd.get("flagged_count") or 0) == 0:
            if out.get("tier") == "0-GPU" and orig_prov in {"disk_verbatim", "structural_ast"}:
                out.pop("grounding", None)
            else:
                out["grounding"] = {k: v for k, v in grd.items() if k not in {"flagged_count", "verify_ms"}}

    top_f = out.get("file")
    if isinstance(out.get("blocks"), list) and out["blocks"]:
        if isinstance(out.get("items"), list) and out["items"]:
            kept_items = [x for x in out["items"] if not (isinstance(x, str) and _MIRROR_ITEM_RE.match(x))]
            if kept_items:
                out["items"] = kept_items
            else:
                out.pop("items", None)
        out["blocks"] = _slim_blocks(out["blocks"], top_f, drop_line_ints=True)

    if isinstance(out.get("diff_blocks"), list) and out["diff_blocks"]:
        out["diff_blocks"] = _slim_blocks(out["diff_blocks"], top_f)
        if out.get("blocks") == []:
            out.pop("blocks", None)

    if isinstance(out.get("slices"), list) and top_f:
        out["slices"] = [
            {k: v for k, v in s.items() if not (k == "file" and v == top_f)} if isinstance(s, dict) else s
            for s in out["slices"]
        ]

    has_verbatim = bool(out.get("blocks") or out.get("diff_blocks") or out.get("slices"))
    is_multifile_answer = isinstance(out.get("files"), list) and len(out["files"]) > 1
    if is_clean_ok:
        if out.get("mode") == "answer" and (out.get("blocks") or out.get("diff_blocks")) and not is_multifile_answer:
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
                s_sum, s_cnt, s_tail = _compact_smoke_summary(val["smoke"]), _extract_smoke_test_count(val["smoke"]), _compact_smoke_output_tail(val["smoke"])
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
                    elif it.startswith("imports: ") or any(f"def {tm}(" in it for tm in tm_set):
                        continue
                    elif ": class " in it and any(f"{tm}(" in it for tm in tm_set):
                        dedup_ol.append(it.split(": class ", 1)[0] + ": class " + it.split(": class ", 1)[1].split(":", 1)[0])
                    else:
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
        if gr.get("status") == "ok" and isinstance(gr.get("file_results"), list) and all(isinstance(fr, dict) and fr.get("status") == "ok" for fr in gr["file_results"]):
            gr.pop("file_results", None)
        if isinstance(gr.get("findings"), list):
            gr["findings"] = [
                {k: v for k, v in f.items() if not (k == "verified" and v is True) and not (k == "verify_note" and v in {"", "EXACT_ANCHOR_AND_QUOTE"})}
                if isinstance(f, dict) else f
                for f in gr["findings"]
            ]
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
            out["tests"] = {k: v for k, v in out["tests"].items() if k not in {"ran", "returncode", "raw_output_bytes"}}
        if isinstance(out.get("validators"), dict) and isinstance(out["validators"].get("results"), list):
            out["validators"] = {
                **out["validators"],
                "results": [
                    {k: v for k, v in vr.items() if k not in ({"returncode", "raw_output_bytes"} if vr.get("ok") is True else {"raw_output_bytes"})}
                    if isinstance(vr, dict) else vr
                    for vr in out["validators"]["results"]
                ],
            }

    if isinstance(out.get("results"), list):
        parent_tier, parent_model, is_tasks = out.get("tier"), out.get("model_id"), (out.get("mode") == "tasks")
        slim_res = []
        for it in out["results"]:
            sub = slim_wire_dict(it)
            if is_tasks and isinstance(sub, dict):
                if parent_tier is not None and sub.get("tier") == parent_tier:
                    sub.pop("tier", None)
                if parent_model is not None and sub.get("model_id") == parent_model:
                    sub.pop("model_id", None)
                if sub.get("status") == "ok":
                    if is_clean_ok:
                        sub.pop("status", None)
                    sub.pop("metrics", None)
                    if isinstance(sub.get("grounding"), dict) and int(sub["grounding"].get("flagged_count") or 0) == 0:
                        sub.pop("grounding", None)
            slim_res.append(sub)
        out["results"] = slim_res
    elif isinstance(out.get("results"), dict):
        out["results"] = {k: slim_wire_dict(v) for k, v in out["results"].items()}
    return out


def _sanitize_str_surrogates(text: str) -> str:
    try:
        text.encode("utf-8")
        return text
    except UnicodeEncodeError:
        return text.encode("utf-8", errors="replace").decode("utf-8")


def _sanitize_surrogates(obj: Any) -> Any:
    if isinstance(obj, str):
        return _sanitize_str_surrogates(obj)
    if isinstance(obj, list):
        return [_sanitize_surrogates(x) for x in obj]
    if isinstance(obj, tuple):
        return tuple(_sanitize_surrogates(x) for x in obj)
    if isinstance(obj, dict):
        return {(_sanitize_str_surrogates(k) if isinstance(k, str) else k): _sanitize_surrogates(v) for k, v in obj.items()}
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
    avail_inner = max_json_bytes - 2 - ((suf_b - 2) if eff_suffix else 0)
    if "\n" in text and avail_inner >= 0:
        lines, cum, acc = text.split("\n"), [], 0
        for i, ln in enumerate(lines):
            acc += (2 if i > 0 else 0) + json_str_bytes(ln) - 2
            cum.append(acc)
            if acc > avail_inner:
                break
        if (fit_n := bisect.bisect_right(cum, avail_inner)) >= 1:
            return "\n".join(lines[:fit_n]) + eff_suffix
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


def _mark_wire_partial(container: dict[str, Any]) -> None:
    if (not _is_review_container(container)) or ("coverage" in container):
        container["coverage"] = "partial"
    reasons = list(container.get("partial_reasons") or [])
    if "wire_envelope_capped" not in reasons:
        reasons.append("wire_envelope_capped")
    container["partial_reasons"] = reasons


def _shrink_dict_str_fields(targets: list[tuple[dict[str, Any], str, int]], out: dict[str, Any], max_bytes: int, measure_fn: Any) -> bool:
    """Water-fill shrink string fields across sub-objects while respecting per-field floors."""
    changed = False
    for _ in range(6):
        if (cur_b := measure_fn(out)) <= max_bytes:
            break
        active = [(sz, obj, key, fl) for obj, key, fl in targets if isinstance(obj.get(key), str) and (sz := json_str_bytes(obj[key])) > fl]
        total_excess = sum(sz - fl for sz, _, _, fl in active)
        if total_excess <= 0:
            break
        target_cut = min(total_excess, (cur_b - max_bytes) + 24 * len(active))
        step_changed = False
        for sz, obj, key, fl in sorted(active, key=lambda x: -(x[0] - x[3])):
            cut = max(1, int(round(target_cut * ((sz - fl) / total_excess))))
            if (new_val := truncate_text_to_json_budget(obj[key], max(fl, sz - cut), suffix="...")) != obj[key]:
                obj[key] = new_val
                changed = step_changed = True
        if not step_changed:
            break
    return changed


def _trim_review_container(out: dict[str, Any], cont: dict[str, Any], ci: int, max_bytes: int, measure_fn: Any, modified: set[int]) -> int:
    """Compact an apprentice_review container while preserving verdicts, security alerts, and high-severity findings."""
    omitted = 0
    if measure_fn(out) <= max_bytes:
        return 0
    cc, gr, cr = cont.get("cpu_checks"), cont.get("gpu_review"), cont.get("compound_results")
    if isinstance(cc, dict) and isinstance(cc.get("git_diff"), dict):
        gd = cc["git_diff"]
        for dk in ("preview", "diff_preview", "diff"):
            if isinstance(gd.get(dk), str) and json_str_bytes(gd[dk]) > 320 and measure_fn(out) > max_bytes:
                gd[dk] = truncate_text_to_json_budget(gd[dk], 320, suffix=_WIRE_CAP_SUFFIX)
                modified.add(ci)
        if isinstance(gd.get("sections"), list) and measure_fn(out) > max_bytes:
            for sec in gd["sections"]:
                if isinstance(sec, dict):
                    for sk in ("diff", "text", "preview", "hunk"):
                        if isinstance(sec.get(sk), str) and json_str_bytes(sec[sk]) > 200:
                            sec[sk] = truncate_text_to_json_budget(sec[sk], 200, suffix="...")
                            modified.add(ci)
            while len(gd["sections"]) > 4 and measure_fn(out) > max_bytes:
                gd["sections"].pop()
                omitted += 1
                modified.add(ci)

    if isinstance(gr, dict) and measure_fn(out) > max_bytes:
        if isinstance(gr.get("skipped_files"), list) and len(gr["skipped_files"]) > 6:
            extra = len(gr["skipped_files"]) - 6
            gr["skipped_files"], gr["skipped_files_more"] = gr["skipped_files"][:6], int(gr.get("skipped_files_more") or 0) + extra
            omitted += extra
            modified.add(ci)
        if isinstance(gr.get("file_results"), list) and measure_fn(out) > max_bytes:
            kept_fr = [r for r in gr["file_results"] if not (isinstance(r, dict) and r.get("status") == "ok" and not r.get("findings"))]
            if len(kept_fr) < len(gr["file_results"]):
                gr["file_results"] = kept_fr
                modified.add(ci)

    if measure_fn(out) > max_bytes:
        str_targets: list[tuple[dict[str, Any], str, int]] = []
        for obj, keys, fl in (
            (cont.get("tests"), ("traceback", "output_tail", "failure_excerpt", "output", "stderr_tail", "stdout_tail", "receipt"), 160),
            (cr, ("diff_summary", "test_summary", "validator_summary", "gpu_summary"), 120),
            (gr, ("summary",), 120),
            (cc.get("git_diff") if isinstance(cc, dict) else None, ("preview", "diff_preview", "diff"), 80),
        ):
            if isinstance(obj, dict):
                str_targets.extend((obj, k, fl) for k in keys if isinstance(obj.get(k), str))
        if isinstance(cont.get("validators"), dict) and isinstance(cont["validators"].get("results"), list):
            for vr in cont["validators"]["results"]:
                if isinstance(vr, dict):
                    str_targets.extend((vr, vk, 120) for vk in ("tail", "output_tail", "stdout_tail", "stderr_tail", "output", "excerpt", "receipt") if isinstance(vr.get(vk), str))
        if str_targets and _shrink_dict_str_fields(str_targets, out, max_bytes, measure_fn):
            modified.add(ci)

    holders = [h for h in (gr, cr) if isinstance(h, dict) and isinstance(h.get("findings"), list)]
    if holders and measure_fn(out) > max_bytes:
        f_targets = [
            (fi, fk, 120) for h in holders for fi in h["findings"] if isinstance(fi, dict)
            for fk in ("finding", "issue", "quote", "fix", "detail", "message", "snippet", "description") if isinstance(fi.get(fk), str)
        ]
        if f_targets and _shrink_dict_str_fields(f_targets, out, max_bytes, measure_fn):
            modified.add(ci)

    while holders and (cur_b := measure_fn(out)) > max_bytes:
        est_b, dropped = cur_b, False
        while est_b > max_bytes:
            step = False
            for h in sorted(holders, key=lambda x: -len(x["findings"])):
                flist = h["findings"]
                if not flist:
                    continue
                drop_idx = max(range(len(flist)), key=lambda i: (-_SEV_RANK.get(str((flist[i] or {}).get("severity") or "warn").lower(), 1) if isinstance(flist[i], dict) else 0, i))
                est_b -= serialized_utf8_bytes(flist.pop(drop_idx)) + 1
                h["findings_more"] = int(h.get("findings_more") or 0) + 1
                omitted += 1
                modified.add(ci)
                dropped = step = True
                if est_b <= max_bytes:
                    break
            if not step:
                break
        if not dropped:
            break

    if measure_fn(out) > max_bytes and isinstance(cc, dict):
        for err_k in ("py_syntax_errors", "json_errors", "secret_hits"):
            elist = cc.get(err_k)
            if isinstance(elist, list) and len(elist) > 3 and measure_fn(out) > max_bytes:
                extra = len(elist) - 3
                cc[err_k], cc[f"{err_k}_more"] = elist[:3], int(cc.get(f"{err_k}_more") or 0) + extra
                omitted += extra
                modified.add(ci)
    if measure_fn(out) > max_bytes and isinstance(cont.get("tests"), dict) and isinstance(cont["tests"].get("failures"), list):
        t_fails = cont["tests"]["failures"]
        while len(t_fails) > 1 and measure_fn(out) > max_bytes:
            t_fails.pop()
            omitted += 1
            modified.add(ci)
        if len(t_fails) == 1 and isinstance(t_fails[0], str) and measure_fn(out) > max_bytes and (cur_sz := json_str_bytes(t_fails[0])) > 120:
            t_fails[0] = truncate_text_to_json_budget(t_fails[0], max(120, cur_sz - (measure_fn(out) - max_bytes) - 24), suffix="...")
            modified.add(ci)
    if measure_fn(out) > max_bytes and isinstance(cont.get("validators"), dict) and isinstance(cont["validators"].get("results"), list):
        while len(cont["validators"]["results"]) > 1 and measure_fn(out) > max_bytes:
            cont["validators"]["results"].pop()
            omitted += 1
            modified.add(ci)
    return omitted


def _compact_envelope_metadata(target: dict[str, Any], *, aggressive: bool = False) -> bool:
    """Compact oversized envelope metadata (`warnings`, `warning`, `summary`, `ready_jobs`) to protect file floors."""
    changed = False
    max_sum, max_w = (64, 64) if aggressive else (160, 140)
    for k in (("summary", "reason", "error") if aggressive else ("summary",)):
        if isinstance(target.get(k), str) and json_str_bytes(target[k]) > max_sum:
            target[k] = truncate_text_to_json_budget(target[k], max_sum, suffix="...")
            changed = True
    if isinstance(target.get("warning"), str) and json_str_bytes(target["warning"]) > max_w:
        if aggressive:
            target.pop("warning", None)
        else:
            target["warning"] = truncate_text_to_json_budget(target["warning"], max_w, suffix="...")
        changed = True
    warns = target.get("warnings")
    if isinstance(warns, list) and warns:
        if aggressive:
            target.pop("warnings", None)
            target.pop("warnings_more", None)
            changed = True
        else:
            new_w = []
            for w in warns[:3]:
                if isinstance(w, str) and json_str_bytes(w) > max_w:
                    new_w.append(truncate_text_to_json_budget(w, max_w, suffix="..."))
                    changed = True
                elif isinstance(w, dict):
                    wd = dict(w)
                    for wk, wv in list(wd.items()):
                        if isinstance(wv, str) and json_str_bytes(wv) > max_w:
                            wd[wk] = truncate_text_to_json_budget(wv, max_w, suffix="...")
                            changed = True
                    new_w.append(wd)
                else:
                    new_w.append(w)
            if len(warns) > 3:
                target["warnings_more"] = int(target.get("warnings_more") or 0) + (len(warns) - 3)
                changed = True
            if changed:
                target["warnings"] = new_w
    elif isinstance(warns, str) and json_str_bytes(warns) > max_w:
        if aggressive:
            target.pop("warnings", None)
        else:
            target["warnings"] = truncate_text_to_json_budget(warns, max_w, suffix="...")
        changed = True
    if isinstance(target.get("ready_jobs"), list) and target["ready_jobs"]:
        if aggressive:
            target.pop("ready_jobs", None)
            changed = True
        elif serialized_utf8_bytes(target["ready_jobs"]) > 280:
            compact_rj = [{k: rj[k] for k in ("job_id", "kind", "status") if k in rj} if isinstance(rj, dict) else rj for rj in target["ready_jobs"][:3]]
            if compact_rj != target["ready_jobs"]:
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
    """Enforce a hard UTF-8 serialized JSON wire-envelope cap across read and review payloads."""
    if not isinstance(payload, dict) or max_bytes <= 0:
        return payload

    def _measure_check(obj: dict[str, Any]) -> tuple[int, bool]:
        raw = json.dumps(slim_wire_dict(obj) if measure_slim else obj, separators=(",", ":"), ensure_ascii=False)
        try:
            return len(raw.encode("utf-8")) + envelope_overhead, False
        except UnicodeEncodeError:
            return len(raw.encode("utf-8", errors="replace")) + envelope_overhead, True

    def _measure(obj: dict[str, Any]) -> int:
        return serialized_utf8_bytes(slim_wire_dict(obj) if measure_slim else obj) + envelope_overhead

    init_b, had_surrogates = _measure_check(payload)
    if init_b <= max_bytes and not had_surrogates:
        return payload

    out = _sanitize_surrogates(copy.deepcopy(payload)) if had_surrogates else copy.deepcopy(payload)
    if had_surrogates and _measure(out) <= max_bytes:
        return out

    containers = [r for r in out["results"] if isinstance(r, dict)] if (out.get("mode") == "tasks" and isinstance(out.get("results"), list)) else [out]
    omitted_blocks = int(out.get("omitted_blocks_count") or 0)
    modified: set[int] = set()

    def _stamp() -> None:
        out["wire_capped"] = True
        out["omitted_blocks_count"] = omitted_blocks
        if out.get("mode") != "tasks":
            _mark_wire_partial(out)
        else:
            for ci in modified:
                if 0 <= ci < len(containers):
                    _mark_wire_partial(containers[ci])

    _stamp()
    for trimmer in (extra_trimmers or ()):
        if _measure(out) <= max_bytes:
            break
        if isinstance((delta := trimmer(out, max_bytes)), int) and delta > 0:
            omitted_blocks += delta
        _stamp()

    if _measure(out) > max_bytes and _compact_envelope_metadata(out, aggressive=False) and out.get("mode") != "tasks":
        modified.add(0)
    for ci, cont in enumerate(containers):
        if _measure(out) <= max_bytes:
            break
        if cont is not out and _compact_envelope_metadata(cont, aggressive=False):
            modified.add(ci)
        if _measure(out) > max_bytes and cont.get("outline_anchors"):
            cont.pop("outline_anchors", None)
            modified.add(ci)
        has_v = bool(cont.get("blocks") or cont.get("slices") or cont.get("diff_blocks"))
        if _measure(out) > max_bytes and has_v and isinstance(cont.get("items"), list) and cont["items"]:
            cont.pop("items", None)
            modified.add(ci)
        if _measure(out) > max_bytes and has_v and isinstance(cont.get("summary"), str) and json_str_bytes(cont["summary"]) > 160:
            cont["summary"] = truncate_text_to_json_budget(cont["summary"], 160, suffix="...")
            modified.add(ci)
    _stamp()

    if _measure(out) > max_bytes:
        for ci, cont in enumerate(containers):
            if _measure(out) <= max_bytes:
                break
            if _is_review_container(cont):
                omitted_blocks += _trim_review_container(out, cont, ci, max_bytes, _measure, modified)
                _stamp()

    def _drop_excess(field_name: str, key_fn: Any) -> None:
        nonlocal omitted_blocks
        for _ in range(4):
            if (cur_b := _measure(out)) <= max_bytes:
                return
            groups: dict[tuple[int, str], list[tuple[int, int, int]]] = {}
            totals: dict[tuple[int, str], int] = {}
            for ci, cont in enumerate(containers):
                if not isinstance(seq := cont.get(field_name), list):
                    continue
                for bi, entry in enumerate(seq):
                    if (fkey := key_fn(cont, entry)) is None:
                        continue
                    gk = (ci, fkey)
                    sz = serialized_utf8_bytes(entry) + 1
                    groups.setdefault(gk, []).append((ci, bi, sz))
                    totals[gk] = totals.get(gk, 0) + sz
            droppable = [gk for gk, grp in groups.items() if len(grp) > 1]
            if not droppable:
                return
            est_b, to_drop = cur_b, {}
            while est_b > max_bytes:
                best_gk = max((gk for gk in droppable if len(groups[gk]) > 1), key=lambda gk: (totals[gk], -gk[0]), default=None)
                if best_gk is None:
                    break
                # Drop largest non-first block in best_gk so one oversized middle block never triggers mass tail eviction.
                grp = groups[best_gk]
                pick_pos = max(range(1, len(grp)), key=lambda idx: (grp[idx][2], idx))
                ci_d, bi_d, sz_d = grp.pop(pick_pos)
                totals[best_gk] -= sz_d
                est_b -= sz_d
                to_drop.setdefault(ci_d, set()).add(bi_d)
                omitted_blocks += 1
                modified.add(ci_d)
            if not to_drop:
                return
            for ci_d, idx_set in to_drop.items():
                containers[ci_d][field_name] = [e for i, e in enumerate(containers[ci_d][field_name]) if i not in idx_set]
            _stamp()

    _blk_key = lambda c, e: str(e.get("file") or c.get("file") or "") if isinstance(e, dict) else None
    _it_key = lambda c, it: (it.split("#", 1)[0] if "#" in it else (it.split(" (", 1)[0] if " (" in it else str(c.get("file") or ""))) if isinstance(it, str) else str((it.get("file") if isinstance(it, dict) else "") or c.get("file") or "")
    for fld in _BLOCK_FIELDS:
        if _measure(out) > max_bytes:
            _drop_excess(fld, _blk_key)
    if _measure(out) > max_bytes:
        _drop_excess("items", _it_key)
    if _measure(out) > max_bytes:
        for ci, cont in enumerate(containers):
            if cont.get("markers") and _measure(out) > max_bytes:
                cont.pop("markers", None)
                modified.add(ci)
                _stamp()

    if _measure(out) > max_bytes:
        wf_slots: list[tuple[str, int, Any, int | None]] = [
            ("block", ci, e, None)
            for ci, cont in enumerate(containers) for fld in _BLOCK_FIELDS
            for e in (cont.get(fld) if isinstance(cont.get(fld), list) else ())
            if isinstance(e, dict) and isinstance(e.get("text"), str)
        ] + [
            ("item", ci, cont["items"], ii)
            for ci, cont in enumerate(containers) if isinstance(cont.get("items"), list)
            for ii, it in enumerate(cont["items"]) if isinstance(it, str) and json_str_bytes(it) > 24
        ]
        for pass_idx in range(8):
            if (cur_b := _measure(out)) <= max_bytes or not wf_slots:
                break
            t_sizes = [json_str_bytes(h["text"] if k == "block" else h[idx_i]) for k, _, h, idx_i in wf_slots]
            if (total_t := sum(t_sizes)) <= 0:
                break
            unmarked = sum(1 for k, _, h, _ in wf_slots if k == "block" and not h.get("truncated"))
            rem_b, rem_n = max(0, total_t - (cur_b - max_bytes) - (18 * unmarked if pass_idx == 0 else 24)), len(wf_slots)
            caps: dict[int, int] = {}
            for idx_e, sz in sorted(enumerate(t_sizes), key=lambda p: p[1]):
                alloc = min(sz, rem_b // rem_n if rem_n > 0 else 0)
                caps[idx_e], rem_b, rem_n = alloc, max(0, rem_b - alloc), rem_n - 1
            shrunk = False
            for idx_e, (k, ci, h, idx_i) in enumerate(wf_slots):
                if t_sizes[idx_e] > caps[idx_e]:
                    if k == "block":
                        if (nt := truncate_text_to_json_budget(h["text"], caps[idx_e])) != h["text"]:
                            h["text"], h["truncated"], shrunk = nt, True, True
                            modified.add(ci)
                    elif (ns := truncate_text_to_json_budget(h[idx_i], max(24, caps[idx_e]), suffix="...")) != h[idx_i]:
                        h[idx_i], shrunk = ns, True
                        modified.add(ci)
            _stamp()
            if not shrunk:
                break

    if _measure(out) > max_bytes:
        _compact_envelope_metadata(out, aggressive=True)
        for ci, cont in enumerate(containers):
            if cont is not out and _compact_envelope_metadata(cont, aggressive=True):
                modified.add(ci)
        _stamp()

    while (cur_b := _measure(out)) > max_bytes:
        est_b, evicted_any = cur_b, False
        while est_b > max_bytes:
            best = max(
                ((len(cont[fld]), ci, fld) for ci, cont in enumerate(containers) for fld in (*_BLOCK_FIELDS, "items") if isinstance(cont.get(fld), list) and cont[fld]),
                default=None,
            )
            if best is None:
                break
            _, ci_ev, fld_ev = best
            cont_ev = containers[ci_ev]
            evicted = cont_ev[fld_ev].pop()
            est_b -= serialized_utf8_bytes(evicted) + 1
            omitted_blocks += 1
            modified.add(ci_ev)
            evicted_any = True
            if isinstance(evicted, dict) and fld_ev in _BLOCK_FIELDS and (ef := str(evicted.get("file") or "")):
                if not any(isinstance(b, dict) and str(b.get("file") or cont_ev.get("file") or "") == ef for kf in _BLOCK_FIELDS for b in (cont_ev.get(kf) or [])):
                    unrep = list(cont_ev.get("unrepresented_files") or [])
                    if ef not in unrep:
                        cont_ev["unrepresented_files"] = sorted([*unrep, ef])
                        est_b += json_str_bytes(ef) + 2
                    prs = list(cont_ev.get("partial_reasons") or [])
                    if "unrepresented_files" not in prs:
                        cont_ev["partial_reasons"] = [*prs, "unrepresented_files"]
        _stamp()
        if not evicted_any:
            break
    return out


def measure_slim_wire_bytes(resp_wire_obj: dict[str, Any]) -> int:
    """Measure canonical post-slim JSON wire payload bytes (+130 B MCP envelope overhead)."""
    return serialized_utf8_bytes(slim_wire_dict(resp_wire_obj)) + 130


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
