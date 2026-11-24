"""Modular tier-governed GPU diff critic (`S`/`M`/`L`, Wave 2 1-file -> Wave 3A per-file fan-out -> Wave 4).

Separates Class-2 un-oracled diff critique cleanly from `core.py` so every tier
(`S` scoped `<=80L/8KB`, `M` `<=160KB`, `L` `<=320KB`) shares deterministic
quote verification (<1 ms), +-3L hunk-proximity filtering, and secret redaction.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

from .backends import chat_completion, record_profile_timeout
from .capabilities import TIER_PROFILES, build_review_1file_system, get_tier_profile
from .grounding import _quote_matches_in_order, _normalize_ws, parse_structured_response, sanitize_untrusted_label, verify_grounded_items
from .sprint import record_telemetry_event

REVIEW_CRITIC_MAX_OUTPUT_TOKENS = TIER_PROFILES["M"].review_max_out
REVIEW_HUNK_PROXIMITY_LINES = 3
TIER_S_REVIEW_MAX_CHANGED_LINES = TIER_PROFILES["S"].review_1file_max_lines
TIER_S_REVIEW_MAX_DIFF_BYTES = TIER_PROFILES["S"].review_1file_max_bytes
MAX_DIFF_CAPTURE_BYTES = TIER_PROFILES["L"].review_diff_bytes  # 327,680 B (Tier L max pre-triage capture)
REVIEW_1FILE_SYSTEM = build_review_1file_system("M")


def check_tier_diff_ceiling(tier: str, diff_bytes: int) -> tuple[bool, int]:
    """Enforce exact post-discovery tier diff byte cap (S: 64KB, M: 160KB, L: 320KB)."""
    cap = get_tier_profile(tier).review_diff_bytes or TIER_PROFILES["M"].review_diff_bytes
    return (int(diff_bytes) <= cap), cap


def build_review_1file_schema(*, error_only: bool = False) -> dict[str, Any]:
    """Strict 1-file diff critic JSON schema (omits `file` for deterministic binding; optional grammar error-only)."""
    sev_enum = ["error"] if error_only else ["warn", "error"]
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "review_1file_critic",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": {
                    "summary": {"type": "string"},
                    "items": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "start_line": {"type": "integer"},
                                "end_line": {"type": "integer"},
                                "quote": {"type": "string"},
                                "finding": {"type": "string"},
                                "severity": {"type": "string", "enum": sev_enum},
                            },
                            "required": ["start_line", "end_line", "quote", "finding", "severity"],
                            "additionalProperties": False,
                        },
                    },
                },
                "required": ["summary", "items"],
                "additionalProperties": False,
            },
        },
    }


def filter_hunk_proximity(
    verified_items: list[dict[str, Any]],
    changed_lines: set[int],
    *,
    radius: int = REVIEW_HUNK_PROXIMITY_LINES,
    error_only: bool = False,
    source_lines: list[str] | None = None,
) -> tuple[list[dict[str, Any]], int, int]:
    """Keep verified warn|error findings anchored within +-radius lines of a changed diff hunk (<0.2 ms)."""
    kept: list[dict[str, Any]] = []
    dropped_hunk = dropped_sev = 0
    for it in verified_items:
        if not it.get("verified"):
            continue
        sev = str(it.get("severity") or "warn").lower()
        if sev not in {"warn", "error"} or (error_only and sev != "error"):
            dropped_sev += 1
            continue
        s_ln, e_ln = int(it.get("start_line") or 0), int(it.get("end_line") or 0)
        if changed_lines and not any((s_ln - radius) <= cl <= (e_ln + radius) for cl in changed_lines):
            dropped_hunk += 1
            continue
        if source_lines and 1 <= s_ln <= e_ln <= len(source_lines):
            span_lns = [source_lines[i - 1].lstrip() for i in range(s_ln, e_ln + 1) if source_lines[i - 1].strip()]
            if span_lns and all(ln.startswith(("#", "//", "/*", "*")) for ln in span_lns):
                dropped_hunk += 1
                continue
        kept.append({
            "file": it["file"], "start_line": s_ln, "end_line": e_ln,
            "severity": sev, "quote": it["quote"], "finding": sanitize_untrusted_label(str(it["finding"]), max_chars=200),
            "verified": True, "verify_note": it.get("verify_note", ""),
        })
    return kept, dropped_hunk, dropped_sev


def _review_quota_metrics(raw_bytes: int, resp_wire_obj: dict[str, Any]) -> dict[str, Any]:
    native_base = int(raw_bytes / 3.5) + 45 if raw_bytes > 0 else 0
    wire_bytes = len(json.dumps(resp_wire_obj, separators=(",", ":"), ensure_ascii=False).encode("utf-8")) + 240
    net_tok = (native_base - (math.ceil(wire_bytes / 3.4) + 60)) if native_base > 0 else 0
    return {
        "native_baseline_tokens": native_base, "wire_bytes": wire_bytes, "net_tokens_saved": net_tok,
        "weighted_tokens_saved": net_tok, "net_savings_pct": round(100.0 * net_tok / native_base, 1) if native_base > 0 else None,
    }


def _extract_diff_removed_by_anchor(diff_lines: list[str]) -> list[tuple[int, str]]:
    """Map each `-: -...` removed diff line to its nearest new-file target line number (<0.1 ms)."""
    anchored: list[tuple[int, str]] = []
    pending: list[str] = []
    last_ln = 1
    for ln in diff_lines:
        if ln.startswith(("=== FILE:", "# @@ ")):
            for rem in pending:
                anchored.append((last_ln, rem))
            pending.clear()
            continue
        if ln.startswith("-: -"):
            pending.append(ln[4:])
            continue
        if ":" in ln:
            pfx = ln.split(":", 1)[0].strip()
            if pfx.isdigit():
                cur_ln = int(pfx)
                for rem in pending:
                    anchored.append((cur_ln, rem))
                pending.clear()
                last_ln = cur_ln
    for rem in pending:
        anchored.append((last_ln, rem))
    return anchored


def _ground_diff_removed_fallbacks(
    vrf: dict[str, Any], diff_lines: list[str], *, radius: int = REVIEW_HUNK_PROXIMITY_LINES,
) -> dict[str, Any]:
    """Deterministically verify flagged QUOTE_MISMATCH items that quote verbatim `-:` removed lines at that hunk."""
    if not vrf.get("flagged_count"):
        return vrf
    rem_anchors = _extract_diff_removed_by_anchor(diff_lines)
    if not rem_anchors:
        return vrf
    ver_c, flag_c = int(vrf["verified_count"]), int(vrf["flagged_count"])
    for it in vrf.get("items") or []:
        if it.get("verified") or it.get("verify_note") != "QUOTE_MISMATCH":
            continue
        s_ln, e_ln = int(it.get("start_line") or 0), int(it.get("end_line") or 0)
        q_txt = str(it.get("quote") or "").strip()
        if q_txt.startswith("-:"):
            q_txt = q_txt[2:].strip()
        near_rem = [txt for anc, txt in rem_anchors if (s_ln - radius) <= anc <= (e_ln + radius)]
        if near_rem and _quote_matches_in_order(q_txt, _normalize_ws("\n".join(near_rem)), normalize_quotes=True)[0]:
            it["verified"] = True
            it["verify_note"] = "EXACT_DIFF_REMOVED_QUOTE"
            ver_c += 1
            flag_c = max(0, flag_c - 1)
    tot = ver_c + flag_c
    return {**vrf, "verified_count": ver_c, "flagged_count": flag_c, "verified_pct": round(100.0 * ver_c / tot, 1) if tot > 0 else None}


def run_gpu_1file_critic(
    *, prof: Any, repo_root: Path, target_path: Path, target_rel: str, diff_lines: list[str],
    diff_bytes: int, changed_lines: set[int], cpu_checks: dict[str, Any], alerts: list[str],
    wave: str, is_async: bool, t0: float, sync_budget_s: float = 65.0, error_only: bool = False,
    chat_fn: Any = None, mgr: Any = None, gate_wait_s: float = 15.0,
) -> dict[str, Any]:
    """Execute 1-file diff-only GPU critic (per-call GPU slot), verify quotes (<1 ms) + +-3L hunk proximity."""
    diff_payload = "\n".join(diff_lines)
    timeout_s = 60.0 if is_async else min(45.0, sync_budget_s)
    user_p = f"Review the following single-file git diff for `{target_rel}`:\n\n{diff_payload}"
    spec = get_tier_profile(prof.tier)
    eff_error_only = bool(error_only or spec.review_error_only)
    sys_p = build_review_1file_system(prof.tier)
    max_out = spec.review_max_out or REVIEW_CRITIC_MAX_OUTPUT_TOKENS
    ch_t0 = time.perf_counter()
    _chat = chat_fn if chat_fn is not None else chat_completion
    if mgr is not None:
        slot_cm = mgr.gpu_slot(priority=(1 if is_async else 0), is_deep=False, timeout_s=(300.0 if is_async else gate_wait_s), max_slots=1)
    else:
        from contextlib import nullcontext
        slot_cm = nullcontext((True, None))
    with slot_cm as (acquired, owner):
        if not acquired:
            return {
                "status": "busy", "wave": wave, "tier": prof.tier, "all_passed": bool(cpu_checks.get("ok")),
                "cpu_checks": cpu_checks, "owner": owner,
                "gpu_review": {"status": "busy", "file": target_rel, "owner": owner, "reason": f"Local GPU gate busy ({owner}).", "findings": []},
                "reason": f"Local GPU gate busy ({owner}); retry shortly or inspect inline cpu_checks/git_diff.",
                **({"security_alerts": alerts} if alerts else {}),
            }
        try:
            res = _chat(
                prof, system_prompt=sys_p, user_prompt=user_p, max_tokens=max_out,
                deep=False, temperature=0.1, timeout_s=timeout_s, workers=1,
                response_format=build_review_1file_schema(error_only=eff_error_only),
            )
        except RuntimeError as exc:
            dt = round(time.perf_counter() - ch_t0, 3)
            err_s = str(exc)
            is_to = "timed out" in err_s.lower() or "timeout" in err_s.lower()
            if is_to:
                record_profile_timeout(prof, prompt_tokens=max(256, diff_bytes // 3), elapsed_s=dt, workers=1)
            st = "timeout" if is_to else "error"
            record_telemetry_event({
                "tool": "review", "mode": "gpu_1file", "status": st, "wave": wave, "tier": prof.tier,
                "model_id": prof.model_id, "deep": False, "elapsed_s": round(time.perf_counter() - t0, 4),
                "gpu_elapsed_s": dt, **({"async_job": True} if is_async else {}),
            })
            return {
                "status": st, "wave": wave, "tier": prof.tier, "model_id": prof.model_id,
                "all_passed": bool(cpu_checks.get("ok")), "cpu_checks": cpu_checks,
                "gpu_review": {"status": st, "file": target_rel, "error": err_s[:240], "findings": []},
                **({"security_alerts": alerts} if alerts else {}),
            }

    parsed = parse_structured_response(str(res.get("content") or ""))
    # Clamp slight end_line overshoot (<=4L) caused by deleted lines shrinking the new file
    src_lines: list[str] = []
    if target_path.is_file():
        try:
            src_lines = target_path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            src_lines = []
    max_file_ln = len(src_lines)
    raw_items: list[dict[str, Any]] = []
    for it in (parsed.get("items") or []):
        if not isinstance(it, dict):
            continue
        item = {**it, "file": target_rel}
        try:
            s_ln = int(item.get("start_line") or 0)
            e_ln = int(item.get("end_line") or s_ln)
            if max_file_ln > 0 and 1 <= s_ln <= max_file_ln and max_file_ln < e_ln <= (max_file_ln + 4):
                item["end_line"] = max_file_ln
        except (TypeError, ValueError):
            pass
        raw_items.append(item)
    vrf = verify_grounded_items(raw_items, source_paths=[target_path], repo_root=repo_root)
    vrf = _ground_diff_removed_fallbacks(vrf, diff_lines)
    kept, dropped_hunk, dropped_sev = filter_hunk_proximity(vrf["items"], changed_lines, error_only=eff_error_only, source_lines=src_lines)
    ver_c, flag_c = int(vrf["verified_count"]), int(vrf["flagged_count"])
    truncated = bool(res.get("context_truncated_by_server"))
    is_partial = (not parsed.get("parsed_json")) or truncated or (flag_c > 0 and ver_c == 0)
    status = "partial" if is_partial else "ok"
    err_c = sum(1 for f in kept if f["severity"] == "error")
    summary_txt = f"No concrete defects found in {target_rel}." if not kept else f"{len(kept)} verified finding(s) in {target_rel} ({err_c} error, {len(kept) - err_c} warn)."
    all_passed = bool(cpu_checks.get("ok")) and err_c == 0
    elapsed_s = round(time.perf_counter() - t0, 4)
    gpu_s = round(float(res.get("elapsed_s") or 0.0), 3)
    raw_b = (target_path.stat().st_size if target_path.is_file() else 0) + diff_bytes
    resp: dict[str, Any] = {
        "status": status, "wave": wave, "tier": prof.tier, "model_id": prof.model_id,
        "all_passed": all_passed, "cpu_checks": cpu_checks,
        "gpu_review": {
            "status": status, "file": target_rel, "summary": summary_txt, "findings": kept,
            "dropped_out_of_hunk": dropped_hunk, **({"dropped_severity": dropped_sev} if dropped_sev else {}),
        },
        "grounding": {
            "verified_count": ver_c, "flagged_count": flag_c,
            "verified_pct": vrf["verified_pct"], "verify_ms": vrf["elapsed_ms"],
        },
        **({"security_alerts": alerts} if alerts else {}),
    }
    quota = _review_quota_metrics(raw_b, resp)
    resp["metrics"] = {
        "elapsed_s": elapsed_s, "gpu_elapsed_s": gpu_s, "raw_input_bytes": raw_b,
        "prompt_tokens": int(res.get("prompt_tokens") or 0), "completion_tokens": int(res.get("completion_tokens") or 0),
        "wave": wave, "tier": prof.tier, **({"async_job": True} if is_async else {}), **quota,
    }
    record_telemetry_event({
        "tool": "review", "mode": "gpu_1file", "status": status, "wave": wave, "tier": prof.tier,
        "model_id": prof.model_id, "deep": False, "elapsed_s": elapsed_s, "gpu_elapsed_s": gpu_s,
        "verified_count": ver_c, "flagged_count": flag_c, "findings_count": len(kept),
        "dropped_out_of_hunk": dropped_hunk, **({"async_job": True} if is_async else {}),
        "net_tokens_saved": int(quota.get("net_tokens_saved") or 0),
        "weighted_tokens_saved": int(quota.get("weighted_tokens_saved") or 0),
        "native_baseline_tokens": int(quota.get("native_baseline_tokens") or 0),
    })
    return resp
