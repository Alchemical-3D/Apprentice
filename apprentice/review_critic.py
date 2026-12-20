"""Consolidated GPU diff critic & diff risk triage (`S`/`M`/`L`: 1-file, parallel multi-file & Tier L cross-file deep).

Unifies Stage-2 diff risk classification, intent-scoped focus sanitization,
hunk-proximity filtering, context-aware diff ceilings, workload-aware concurrency
slot selection (`planner.recommended_concurrency_slots`), and deterministic
grounded quote verification across all GPU review modes.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import re
import time
from pathlib import Path
from typing import Any

from .backends import chat_completion, record_profile_timeout
from .foundation import ctx_safety_margin
from .git_diff import (
    classify_path_diff_skip,
    count_diff_lines,
    triage_diff_manifest,
)
from .grounding import (
    extract_diff_removed_by_anchor,
    ground_diff_removed_fallbacks,
    parse_structured_response,
    verify_grounded_items,
)
from .planner import (
    compute_call_timeout_s,
    estimate_tokens,
    recommended_concurrency_slots,
)
from .safety import (
    INJECTION_TAG_RE,
    has_prompt_injection,
    redact_extended_secrets,
    sanitize_untrusted_label,
    strip_ansi_and_ctrl,
    strip_bidi_and_invisible,
    strip_private_key_blocks_bytes,
)
from .sprint import record_telemetry_event
from .tiers import TIER_PROFILES, get_tier_profile, get_tier_strategy
from .wire_budget import compute_quota_metrics

REVIEW_CRITIC_MAX_OUTPUT_TOKENS = TIER_PROFILES["M"].review_max_out
REVIEW_HUNK_PROXIMITY_LINES = 3
MAX_REVIEW_GPU_FILES = 8
MAX_SKIPPED_FILES_WIRE = 20
MAX_GPU_FOCUS_CHARS = 240
MAX_DIFF_CAPTURE_BYTES = TIER_PROFILES["L"].review_diff_bytes  # 327,680 B (Tier L max pre-triage capture)

_HASH_COMMENT_SUFFIXES = frozenset({".py", ".sh", ".bash", ".zsh", ".cfg", ".ini", ".toml", ".yaml", ".yml"})
_SLASH_COMMENT_SUFFIXES = frozenset({".js", ".ts", ".tsx", ".jsx", ".c", ".cc", ".cpp", ".h", ".hpp", ".go", ".rs", ".java"})
_ADDED_DIFF_LINE_RE = re.compile(r"^(\d+):\s*\+(.*)$")
_NUMBERED_DIFF_LINE_RE = re.compile(r"^(\d+):\s?(.*)$")
_NON_DEFECT_FINDING_RE = re.compile(
    r"\b(?:not a (?:defect|bug)|no (?:concrete )?(?:defect|bug|issue)s?\b|logic (?:is )?preserved|behavior (?:is )?preserved|intentional guard|correct here)\b",
    re.IGNORECASE,
)
_FOCUS_FENCE_RE = re.compile(r"(?:<<<|>>>|```|</?SYSTEM_MESSAGE>|\[/?UNTRUSTED[^\]]*\])", re.IGNORECASE)

_ground_diff_removed_fallbacks = ground_diff_removed_fallbacks


# ---------------------------------------------------------------------------
# Diff Risk Triage, CPU-Diff Compaction & Context-Aware Ceilings
# ---------------------------------------------------------------------------

def classify_diff_risk(fname: str, diff_section_lines: list[str]) -> tuple[bool, str, int, set[int]]:
    """Stage-2 0-GPU risk triage (<1 ms): skip empty/doc/lockfile/whitespace/comment diffs & extract changed line anchors."""
    body = diff_section_lines[1:] if (diff_section_lines and diff_section_lines[0].startswith("=== FILE:")) else list(diff_section_lines)
    changed_texts: list[str] = []
    changed_lines: set[int] = set()
    pending_del = False
    last_ln: int | None = None
    for ln in body:
        if ln.startswith("# @@ "):
            if pending_del and last_ln is not None:
                changed_lines.add(last_ln)
            pending_del = False
            continue
        if ln.startswith("-: -"):
            changed_texts.append(ln[4:])
            pending_del = True
            continue
        if (m_add := _ADDED_DIFF_LINE_RE.match(ln)):
            ln_no = int(m_add.group(1))
            changed_lines.add(ln_no)
            changed_texts.append(m_add.group(2))
            last_ln, pending_del = ln_no, False
            continue
        if (m_num := _NUMBERED_DIFF_LINE_RE.match(ln)):
            ln_no = int(m_num.group(1))
            if pending_del:
                changed_lines.add(ln_no)
                pending_del = False
            last_ln = ln_no
    if pending_del and last_ln is not None:
        changed_lines.add(last_ln)

    chg_cnt = len(changed_texts)
    if chg_cnt == 0:
        return False, "empty_diff", 0, set()
    if (path_skip := classify_path_diff_skip(fname)) is not None:
        return False, path_skip, chg_cnt, changed_lines
    suf = Path(fname).suffix.lower()
    non_blank = [t.strip() for t in changed_texts if t.strip()]
    if not non_blank:
        return False, "whitespace_only", chg_cnt, changed_lines
    if suf in _HASH_COMMENT_SUFFIXES and all(t.startswith(("#", ";")) if suf in {".ini", ".cfg"} else t.startswith("#") for t in non_blank):
        return False, "comment_only", chg_cnt, changed_lines
    if suf in _SLASH_COMMENT_SUFFIXES and all(t.startswith(("//", "/*", "*", "*/")) for t in non_blank):
        return False, "comment_only", chg_cnt, changed_lines
    return True, "code_or_config", chg_cnt, changed_lines


def compact_cpu_checks_diff(cpu_checks: dict[str, Any]) -> dict[str, Any]:
    """Return non-mutating copy of `cpu_checks` with `git_diff` reduced to compact summary (no raw `sections`)."""
    if not isinstance(cpu_checks, dict):
        return cpu_checks
    gd = cpu_checks.get("git_diff")
    if not isinstance(gd, dict) or ("sections" not in gd and "truncated" not in gd):
        return cpu_checks
    return {**cpu_checks, "git_diff": {k: v for k, v in gd.items() if k not in {"sections", "truncated"}}}


def check_tier_diff_ceiling(
    tier: str, diff_bytes: int, *, prof: Any = None, n_files: int = 1,
) -> tuple[bool, int]:
    """Enforce tier diff byte ceiling (S: 64 KB, M: 160 KB, L: 320 KB), clamped to live 1-file context when `prof` is supplied."""
    spec = get_tier_profile(tier)
    cap = int(spec.review_diff_bytes or TIER_PROFILES["M"].review_diff_bytes)
    if prof is not None and int(n_files) <= 1:
        live_ctx = int(getattr(prof, "context_length", 0) or 0)
        if live_ctx > 0:
            max_out = int(spec.review_max_out or REVIEW_CRITIC_MAX_OUTPUT_TOKENS)
            bpt = max(1.5, float(getattr(prof, "bytes_per_token", 3.1) or 3.1))
            avail_tok = max(1024, live_ctx - ctx_safety_margin(live_ctx) - max_out)
            cap = min(cap, int(avail_tok * bpt))
    return (int(diff_bytes) <= cap), cap


def select_review_concurrency_slots(
    prof: Any,
    risky_items: list[tuple[Any, ...]],
    *,
    max_tier_slots: int | None = None,
    deep: bool = False,
) -> int:
    """Select workload-aware GPU critic slots via `planner.recommended_concurrency_slots` (prevents unified-KV prefill collapse)."""
    if deep or len(risky_items) <= 1:
        return 1
    bpt = float(getattr(prof, "bytes_per_token", 3.1) or 3.1)
    per_file_tokens = [
        estimate_tokens("\n".join(it[2]), code_heavy=True, bytes_per_token=bpt)
        for it in risky_items
    ]
    return recommended_concurrency_slots(
        prof, per_file_tokens, est_out_tokens=250.0, max_tier_slots=max_tier_slots,
    )


# ---------------------------------------------------------------------------
# Intent-Scoped Focus Sanitization, Skipped Packing & Hunk Proximity Filter
# ---------------------------------------------------------------------------

def _clean_gpu_focus(focus: str | None, *, max_chars: int = MAX_GPU_FOCUS_CHARS) -> tuple[str, bool]:
    """Single-pass focus sanitizer returning `(clean_focus, dropped_injection)`."""
    if not isinstance(focus, str) or not focus.strip():
        return "", False
    s = strip_bidi_and_invisible(strip_ansi_and_ctrl(focus, keep_newlines=True, replace_with=" "))
    if "PRIVATE KEY-----" in s:
        s = strip_private_key_blocks_bytes(s.encode("utf-8", errors="replace")).decode("utf-8", errors="replace")
    s = " ".join(redact_extended_secrets(s).split())
    if not s:
        return "", False
    if has_prompt_injection(s):
        return "", True
    s = " ".join(_FOCUS_FENCE_RE.sub("", INJECTION_TAG_RE.sub("", s)).split())
    return (s[:max(1, int(max_chars))] if s else ""), False


def sanitize_gpu_focus(focus: str | None, *, max_chars: int = MAX_GPU_FOCUS_CHARS) -> str:
    """Sanitize optional `focus='gpu:<constraint>'` payload (single-line, redacted, fail-closed on injection)."""
    return _clean_gpu_focus(focus, max_chars=max_chars)[0]


def _resolve_gpu_focus_with_alerts(gpu_focus: str | None, alerts: list[str]) -> tuple[str, list[str]]:
    clean_focus, dropped_inj = _clean_gpu_focus(gpu_focus)
    if dropped_inj:
        note = "Dropped untrusted directive in gpu focus constraint."
        return "", (alerts if note in alerts else [*alerts, note])
    return clean_focus, alerts


def _focus_clause(clean_focus: str) -> str:
    return (
        f"\nFocus constraint (report concrete violations in changed hunks only; if none, return items: []): {clean_focus}"
        if clean_focus
        else ""
    )


def pack_skipped_files(skipped_files: list[dict[str, Any]] | None) -> dict[str, Any]:
    """Bound `skipped_files` on the wire (<=20 verbatim; >20 adds `skipped_files_more` + reason counts)."""
    if not skipped_files:
        return {}
    if len(skipped_files) <= MAX_SKIPPED_FILES_WIRE:
        return {"skipped_files": skipped_files}
    summary: dict[str, int] = {}
    for s in skipped_files:
        r = str(s.get("reason") or "skipped")
        summary[r] = summary.get(r, 0) + 1
    return {
        "skipped_files": skipped_files[:MAX_SKIPPED_FILES_WIRE],
        "skipped_files_more": len(skipped_files) - MAX_SKIPPED_FILES_WIRE,
        "skipped_summary": summary,
    }


def _should_keep_small_diff_preview(
    cpu_checks: dict[str, Any], *, findings: list[Any], dropped_sev: int,
) -> bool:
    """Keep compact secret-redacted `git_diff.sections` inline on clean small diffs to prevent cloud chase turns."""
    if findings or not isinstance(cpu_checks, dict):
        return False
    gd = cpu_checks.get("git_diff")
    if not isinstance(gd, dict) or gd.get("truncated"):
        return False
    secs = gd.get("sections")
    if not isinstance(secs, list) or not secs:
        return False
    cap = 2500 if dropped_sev > 0 else 1500
    changed = int(gd.get("added_lines") or 0) + int(gd.get("removed_lines") or 0)
    if changed > (40 if dropped_sev > 0 else 25):
        return False
    return sum(len(str(s.get("diff") or "")) for s in secs if isinstance(s, dict)) <= cap


def filter_hunk_proximity(
    verified_items: list[dict[str, Any]],
    changed_lines: set[int],
    *,
    radius: int = REVIEW_HUNK_PROXIMITY_LINES,
    error_only: bool = False,
    source_lines: list[str] | None = None,
    deletion_anchors: set[int] | None = None,
) -> tuple[list[dict[str, Any]], int, int]:
    """Keep verified findings anchored on changed lines (or within +-radius of deletion anchors; <0.2 ms)."""
    kept: list[dict[str, Any]] = []
    dropped_hunk = dropped_sev = 0
    for it in verified_items:
        if not it.get("verified"):
            continue
        s_ln, e_ln = int(it.get("start_line") or 0), int(it.get("end_line") or 0)
        if changed_lines:
            if deletion_anchors is None:
                in_hunk = any((s_ln - radius) <= cl <= (e_ln + radius) for cl in changed_lines)
            else:
                in_hunk = any(s_ln <= cl <= e_ln for cl in changed_lines) or any(
                    (s_ln - radius) <= dl <= (e_ln + radius) for dl in deletion_anchors
                )
            if not in_hunk:
                dropped_hunk += 1
                continue
        if source_lines and 1 <= s_ln <= e_ln <= len(source_lines):
            span_lns = [source_lines[i - 1].lstrip() for i in range(s_ln, e_ln + 1) if source_lines[i - 1].strip()]
            if span_lns and all(ln.startswith(("#", "//", "/*", "*")) for ln in span_lns):
                dropped_hunk += 1
                continue
        sev = str(it.get("severity") or "warn").lower()
        finding_txt = sanitize_untrusted_label(str(it["finding"]), max_chars=200)
        if sev not in {"warn", "error"} or (error_only and sev != "error") or _NON_DEFECT_FINDING_RE.search(finding_txt):
            dropped_sev += 1
            continue
        kept.append({
            "file": it["file"], "start_line": s_ln, "end_line": e_ln,
            "severity": sev, "quote": it["quote"],
            "finding": finding_txt,
            "verified": True, "verify_note": it.get("verify_note", ""),
        })
    return kept, dropped_hunk, dropped_sev


def _verify_file_critic_items(
    raw_items: list[dict[str, Any]],
    *,
    target_path: Path,
    repo_root: Path,
    diff_lines: list[str],
    changed_lines: set[int],
    error_only: bool,
    allow_hunk_context: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any], int, int]:
    """Clamp <=4L end-line overshoot, verify quotes/deleted-line fallbacks, and filter +-3L hunk proximity."""
    src_lines: list[str] = []
    if target_path.is_file():
        try:
            src_lines = target_path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            src_lines = []
    max_file_ln = len(src_lines)
    clamped: list[dict[str, Any]] = []
    for it in raw_items:
        item = dict(it)
        try:
            s_ln, e_ln = int(item.get("start_line") or 0), int(item.get("end_line") or item.get("start_line") or 0)
            if max_file_ln > 0 and 1 <= s_ln <= max_file_ln and max_file_ln < e_ln <= (max_file_ln + 4):
                item["end_line"] = max_file_ln
        except (TypeError, ValueError):
            pass
        clamped.append(item)
    vrf = verify_grounded_items(clamped, source_paths=[target_path], repo_root=repo_root)
    vrf = ground_diff_removed_fallbacks(vrf, diff_lines, radius=REVIEW_HUNK_PROXIMITY_LINES)
    del_anchors = None if allow_hunk_context else {anc for anc, _ in extract_diff_removed_by_anchor(diff_lines)}
    kept, dropped_hunk, dropped_sev = filter_hunk_proximity(
        vrf["items"], changed_lines, error_only=error_only, source_lines=src_lines, deletion_anchors=del_anchors,
    )
    return kept, vrf, dropped_hunk, dropped_sev


def review_max_out_tokens(spec: Any, deep: bool = False) -> int:
    return int((spec.deep_review_max_out or 4096) if deep else (spec.review_max_out or REVIEW_CRITIC_MAX_OUTPUT_TOKENS))


# ---------------------------------------------------------------------------
# Shared GPU Critic Invocation & Envelope Finalization
# ---------------------------------------------------------------------------

def _invoke_critic_chat(
    *, prof: Any, sys_p: str, user_p: str, max_out: int, response_format: dict[str, Any],
    scope: dict[str, Any], diff_bytes: int, cpu_checks: dict[str, Any], eff_alerts: list[str],
    mode: str, is_async: bool, deep: bool, t0: float, timeout_s: float,
    chat_fn: Any, mgr: Any, gate_wait_s: float, max_slots: int, workers: int, emit_telemetry: bool,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Acquire GPU slot, execute critic chat call, and return `(res, None)` or `(None, busy/error_resp)`."""
    _chat = chat_fn if chat_fn is not None else chat_completion
    eff_slots = 1 if deep else max(1, int(max_slots))
    eff_workers = 1 if deep else max(1, int(workers))
    slot_cm = (
        mgr.gpu_slot(priority=(1 if is_async else 0), is_deep=bool(deep), timeout_s=(300.0 if is_async else gate_wait_s), max_slots=eff_slots)
        if mgr is not None
        else nullcontext((True, None))
    )
    with slot_cm as (acquired, owner):
        if not acquired:
            return None, {
                "status": "busy", "tier": prof.tier, "all_passed": bool(cpu_checks.get("ok")),
                "cpu_checks": cpu_checks, "owner": owner,
                "gpu_review": {"status": "busy", **scope, "owner": owner, "reason": f"Local GPU gate busy ({owner}).", "findings": []},
                "reason": f"Local GPU gate busy ({owner}); retry shortly or inspect inline cpu_checks/git_diff.",
                **({"security_alerts": eff_alerts} if eff_alerts else {}),
            }
        ch_t0 = time.perf_counter()
        try:
            # Keep ["warn", "error"] in schema so low-confidence hunches do not force-upgrade into "error".
            return _chat(
                prof, system_prompt=sys_p, user_prompt=user_p, max_tokens=max_out,
                deep=bool(deep), temperature=0.1, timeout_s=timeout_s, workers=eff_workers,
                response_format=response_format,
            ), None
        except RuntimeError as exc:
            dt = round(time.perf_counter() - ch_t0, 3)
            err_s = str(exc)
            is_to = "timed out" in err_s.lower() or "timeout" in err_s.lower()
            if is_to:
                record_profile_timeout(prof, prompt_tokens=max(256, diff_bytes // 3), elapsed_s=dt, workers=eff_workers)
            st = "timeout" if is_to else "error"
            if emit_telemetry:
                record_telemetry_event({
                    "tool": "review", "mode": mode, "status": st, "tier": prof.tier,
                    "model_id": prof.model_id, "deep": bool(deep), "elapsed_s": round(time.perf_counter() - t0, 4),
                    "gpu_elapsed_s": dt, **({"async_job": True} if is_async else {}),
                })
            return None, {
                "status": st, "tier": prof.tier, "model_id": prof.model_id,
                "all_passed": bool(cpu_checks.get("ok")), "cpu_checks": cpu_checks,
                "gpu_review": {"status": st, **scope, "error": err_s[:240], "findings": []},
                **({"security_alerts": eff_alerts} if eff_alerts else {}),
            }


def _finalize_critic_response(
    *, prof: Any, mode: str, status: str, findings: list[dict[str, Any]],
    gpu_review_extra: dict[str, Any], skipped_files: list[dict[str, Any]] | None,
    cpu_checks: dict[str, Any], eff_alerts: list[str],
    is_async: bool, deep: bool, t0: float, gpu_elapsed_s: float,
    ver_c: int, flag_c: int, verify_ms: float, dropped_hunk: int, dropped_sev: int,
    raw_b: int, prompt_tok: int, comp_tok: int, emit_telemetry: bool,
    metrics_extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble grounded 1-file or multi-file GPU critic envelope, quota metrics, and telemetry."""
    err_c = sum(1 for f in findings if f.get("severity") == "error")
    all_passed = bool(cpu_checks.get("ok")) and err_c == 0
    elapsed_s = round(time.perf_counter() - t0, 4)
    tot_v = ver_c + flag_c
    keep_prev = _should_keep_small_diff_preview(cpu_checks, findings=findings, dropped_sev=dropped_sev)
    out_cpu_checks = cpu_checks if (status != "ok" or keep_prev) else compact_cpu_checks_diff(cpu_checks)
    resp: dict[str, Any] = {
        "status": status, "tier": prof.tier, "model_id": prof.model_id,
        "all_passed": all_passed, "cpu_checks": out_cpu_checks,
        "gpu_review": {
            "status": status, **gpu_review_extra, "findings": findings,
            "dropped_out_of_hunk": dropped_hunk,
            **({"dropped_severity": dropped_sev} if dropped_sev else {}),
            **pack_skipped_files(skipped_files),
        },
        "grounding": {
            "verified_count": ver_c, "flagged_count": flag_c,
            "verified_pct": round(100.0 * ver_c / tot_v, 1) if tot_v > 0 else None,
            "verify_ms": round(verify_ms, 2),
        },
        **({"security_alerts": eff_alerts} if eff_alerts else {}),
    }
    quota = compute_quota_metrics(raw_b, resp) if emit_telemetry else {}
    sk_chg_lns = sum(int(s.get("changed_lines") or 0) for s in (skipped_files or []))
    resp["metrics"] = {
        "elapsed_s": elapsed_s, "gpu_elapsed_s": gpu_elapsed_s,
        **(metrics_extra or {}),
        **({"files_skipped": len(skipped_files), "skipped_changed_lines": sk_chg_lns} if skipped_files else {}),
        "raw_input_bytes": raw_b, "prompt_tokens": prompt_tok, "completion_tokens": comp_tok,
        **({"deep": True} if deep else {}), **({"async_job": True} if is_async else {}), **quota,
    }
    if emit_telemetry:
        record_telemetry_event({
            "tool": "review", "mode": mode, "status": status, "tier": prof.tier,
            "model_id": prof.model_id, "deep": bool(deep), "elapsed_s": elapsed_s, "gpu_elapsed_s": gpu_elapsed_s,
            "verified_count": ver_c, "flagged_count": flag_c, "findings_count": len(findings),
            "dropped_out_of_hunk": dropped_hunk, **({"async_job": True} if is_async else {}),
            "net_tokens_saved": int(quota.get("net_tokens_saved") or 0),
            "weighted_tokens_saved": int(quota.get("weighted_tokens_saved") or 0),
            "native_baseline_tokens": int(quota.get("native_baseline_tokens") or 0),
        })
    return resp


# ---------------------------------------------------------------------------
# 1-File, Multi-File Parallel & Cross-File Deep GPU Diff Critics
# ---------------------------------------------------------------------------

def run_gpu_1file_critic(
    *, prof: Any, repo_root: Path, target_path: Path, target_rel: str, diff_lines: list[str],
    diff_bytes: int, changed_lines: set[int], cpu_checks: dict[str, Any], alerts: list[str],
    is_async: bool, t0: float, sync_budget_s: float = 65.0, error_only: bool = False,
    chat_fn: Any = None, mgr: Any = None, gate_wait_s: float = 15.0,
    max_slots: int = 1, workers: int = 1, emit_telemetry: bool = True,
    skipped_files: list[dict[str, Any]] | None = None, deep: bool = False,
    gpu_focus: str | None = None,
) -> dict[str, Any]:
    """Execute 1-file diff-only GPU critic (per-call GPU slot), verify quotes (<1 ms) + +-3L hunk proximity."""
    diff_payload = "\n".join(diff_lines)
    strat = get_tier_strategy(prof.tier)
    spec = strat.spec
    max_out = review_max_out_tokens(spec, deep)
    diff_tok = estimate_tokens(diff_payload, code_heavy=True, bytes_per_token=float(getattr(prof, "bytes_per_token", 3.1) or 3.1))
    timeout_s = compute_call_timeout_s(
        prof, in_tokens=diff_tok, max_output_tokens=max_out, workers=workers,
        is_async=is_async, deep=deep, rem_budget_s=(None if is_async else sync_budget_s),
    )
    clean_focus, eff_alerts = _resolve_gpu_focus_with_alerts(gpu_focus, alerts)
    user_p = f"Review the following single-file git diff for `{target_rel}`:{_focus_clause(clean_focus)} Return {{\"items\": []}} if no concrete defect was introduced.\n\n{diff_payload}"
    res, err_resp = _invoke_critic_chat(
        prof=prof, sys_p=strat.build_review_1file_system(), user_p=user_p,
        max_out=max_out, response_format=strat.build_review_1file_schema(error_only=False),
        scope={"file": target_rel}, diff_bytes=diff_bytes, cpu_checks=cpu_checks, eff_alerts=eff_alerts,
        mode="gpu_1file", is_async=is_async, deep=deep, t0=t0, timeout_s=timeout_s,
        chat_fn=chat_fn, mgr=mgr, gate_wait_s=gate_wait_s, max_slots=max_slots, workers=workers, emit_telemetry=emit_telemetry,
    )
    if err_resp is not None or res is None:
        return err_resp or {}

    parsed = parse_structured_response(str(res.get("content") or ""))
    raw_items = [{**it, "file": target_rel} for it in (parsed.get("items") or []) if isinstance(it, dict)]
    kept, vrf, dropped_hunk, dropped_sev = _verify_file_critic_items(
        raw_items, target_path=target_path, repo_root=repo_root,
        diff_lines=diff_lines, changed_lines=changed_lines, error_only=bool(error_only or spec.review_error_only),
    )
    ver_c, flag_c = int(vrf["verified_count"]), int(vrf["flagged_count"])
    status = "partial" if ((not parsed.get("parsed_json")) or bool(res.get("context_truncated_by_server")) or (flag_c > 0 and ver_c == 0)) else "ok"
    err_c = sum(1 for f in kept if f["severity"] == "error")
    summary_txt = f"No concrete defects found in {target_rel}." if not kept else f"{len(kept)} verified finding(s) in {target_rel} ({err_c} error, {len(kept) - err_c} warn)."
    add_n, rem_n = count_diff_lines(diff_lines)
    return _finalize_critic_response(
        prof=prof, mode="gpu_1file", status=status, findings=kept,
        gpu_review_extra={
            "file": target_rel, "summary": summary_txt,
            **({"clean_files": [target_rel]} if (status == "ok" and not kept) else {}),
            "diff_stats": {target_rel: f"+{add_n}/-{rem_n}"},
        },
        skipped_files=skipped_files, cpu_checks=cpu_checks, eff_alerts=eff_alerts,
        is_async=is_async, deep=deep, t0=t0, gpu_elapsed_s=round(float(res.get("elapsed_s") or 0.0), 3),
        ver_c=ver_c, flag_c=flag_c, verify_ms=float(vrf["elapsed_ms"]),
        dropped_hunk=dropped_hunk, dropped_sev=dropped_sev, raw_b=max(0, int(diff_bytes)),
        prompt_tok=int(res.get("prompt_tokens") or 0), comp_tok=int(res.get("completion_tokens") or 0),
        emit_telemetry=emit_telemetry,
    )


def _multifile_summary(file_rels: list[str], findings: list[dict[str, Any]], clean_files: list[str]) -> str:
    if not findings:
        return f"No concrete defects found across {len(file_rels)} code file(s)."
    err_c = sum(1 for f in findings if f.get("severity") == "error")
    clean_sfx = f"; {len(clean_files)} clean" if clean_files else ""
    return f"{len(findings)} verified finding(s) across {len(file_rels)} code file(s) ({err_c} error, {len(findings) - err_c} warn{clean_sfx})."


def run_gpu_multifile_critic(
    *, prof: Any, repo_root: Path, risky_items: list[tuple[str, Path, list[str], int, set[int]]],
    skipped_files: list[dict[str, Any]], cpu_checks: dict[str, Any], alerts: list[str],
    is_async: bool, t0: float, eff_slots: int | None = None, sync_budget_s: float = 65.0,
    error_only: bool = False, chat_fn: Any = None, mgr: Any = None, gate_wait_s: float = 15.0, deep: bool = False,
    emit_telemetry: bool = True, gpu_focus: str | None = None,
) -> dict[str, Any]:
    """Tier M/L multi-file diff critic: fans out verified 1-file critics across workload-aware slots."""
    if eff_slots is None:
        slots = select_review_concurrency_slots(prof, risky_items, deep=deep)
    else:
        slots = 1 if deep else max(1, min(int(eff_slots), len(risky_items)))
    clean_focus, eff_alerts = _resolve_gpu_focus_with_alerts(gpu_focus, alerts)
    gpu_t0 = time.perf_counter()

    def _run_one(item: tuple[str, Path, list[str], int, set[int]]) -> dict[str, Any]:
        rel, fpath, d_lines, d_bytes, chg = item
        batch_t0 = t0 if t0 > 0.0 else gpu_t0
        rem_raw = sync_budget_s - (time.perf_counter() - batch_t0)
        if not is_async and rem_raw < 10.0:
            return {
                "status": "timeout", "tier": prof.tier, "model_id": prof.model_id,
                "all_passed": bool(cpu_checks.get("ok")), "cpu_checks": cpu_checks,
                "gpu_review": {"status": "timeout", "file": rel, "error": f"Sync review budget ({sync_budget_s:.0f}s) exhausted before `{rel}`.", "findings": []},
            }
        rem_b = max(12.0, rem_raw)
        eff_gw = min(gate_wait_s, max(5.0, rem_b - 8.0)) if not is_async else gate_wait_s
        return run_gpu_1file_critic(
            prof=prof, repo_root=repo_root, target_path=fpath, target_rel=rel,
            diff_lines=d_lines, diff_bytes=d_bytes, changed_lines=chg,
            cpu_checks=cpu_checks, alerts=eff_alerts, is_async=is_async,
            t0=batch_t0, sync_budget_s=rem_b, error_only=error_only,
            chat_fn=chat_fn, mgr=mgr, gate_wait_s=eff_gw,
            max_slots=slots, workers=slots, emit_telemetry=False, deep=deep, gpu_focus=clean_focus or None,
        )

    if slots > 1:
        dispatch = sorted(enumerate(risky_items), key=lambda pair: -pair[1][3])
        with ThreadPoolExecutor(max_workers=slots, thread_name_prefix="apprentice-rev") as pool:
            by_idx = dict(pool.map(lambda pair: (pair[0], _run_one(pair[1])), dispatch))
        per_file = [by_idx[i] for i in range(len(risky_items))]
    else:
        per_file = [_run_one(it) for it in risky_items]
    wall_gpu_s = round(time.perf_counter() - gpu_t0, 3)

    findings: list[dict[str, Any]] = []
    file_results: list[dict[str, Any]] = []
    clean_files: list[str] = []
    diff_stats: dict[str, str] = {}
    ver_c = flag_c = dropped_hunk = dropped_sev = prompt_tok = comp_tok = raw_b = 0
    verify_ms = 0.0
    statuses: list[str] = []
    for (rel, _fp, d_lines, _db, _chg), r in zip(risky_items, per_file):
        st = str(r.get("status") or "error")
        statuses.append(st)
        gr, grd, met = (r.get("gpu_review") or {}), (r.get("grounding") or {}), (r.get("metrics") or {})
        fnds = gr.get("findings") or []
        findings.extend(fnds)
        add_n, rem_n = count_diff_lines(d_lines)
        diff_stats[rel] = f"+{add_n}/-{rem_n}"
        if st == "ok" and not fnds:
            clean_files.append(rel)
        dropped_hunk += int(gr.get("dropped_out_of_hunk") or 0)
        dropped_sev += int(gr.get("dropped_severity") or 0)
        ver_c += int(grd.get("verified_count") or 0)
        flag_c += int(grd.get("flagged_count") or 0)
        verify_ms += float(grd.get("verify_ms") or 0.0)
        prompt_tok += int(met.get("prompt_tokens") or 0)
        comp_tok += int(met.get("completion_tokens") or 0)
        raw_b += int(met.get("raw_input_bytes") or 0)
        file_results.append({
            "file": rel, "status": st, "findings_count": len(fnds),
            "added_lines": add_n, "removed_lines": rem_n,
            "gpu_s": float(met.get("gpu_elapsed_s") or 0.0),
            **({"error": gr["error"]} if gr.get("error") else {}),
            **({"reason": gr["reason"]} if gr.get("reason") and st != "ok" else {}),
        })

    findings.sort(key=lambda f: (str(f.get("file") or ""), int(f.get("start_line") or 0)))
    ok_n = sum(1 for s in statuses if s == "ok")
    agg_status = "ok" if ok_n == len(statuses) else ("partial" if (ok_n > 0 or any(s == "partial" for s in statuses)) else (statuses[0] if statuses else "error"))
    file_rels = [it[0] for it in risky_items]
    elapsed_now = round(time.perf_counter() - t0, 4)
    return _finalize_critic_response(
        prof=prof, mode="gpu_multifile", status=agg_status, findings=findings,
        gpu_review_extra={
            "files": file_rels, "summary": _multifile_summary(file_rels, findings, clean_files),
            **({"clean_files": clean_files} if clean_files else {}),
            "diff_stats": diff_stats, "file_results": file_results,
        },
        skipped_files=skipped_files, cpu_checks=cpu_checks, eff_alerts=eff_alerts,
        is_async=is_async, deep=deep, t0=t0, gpu_elapsed_s=min(wall_gpu_s, elapsed_now),
        ver_c=ver_c, flag_c=flag_c, verify_ms=verify_ms,
        dropped_hunk=dropped_hunk, dropped_sev=dropped_sev, raw_b=raw_b,
        prompt_tok=prompt_tok, comp_tok=comp_tok, emit_telemetry=emit_telemetry,
        metrics_extra={"slots_used": slots, "files_reviewed": len(file_rels), "files_skipped": len(skipped_files)},
    )


def run_gpu_crossfile_deep_critic(
    *, prof: Any, repo_root: Path, risky_items: list[tuple[str, Path, list[str], int, set[int]]],
    skipped_files: list[dict[str, Any]], cpu_checks: dict[str, Any], alerts: list[str],
    is_async: bool, t0: float, sync_budget_s: float = 65.0,
    error_only: bool = False, chat_fn: Any = None, mgr: Any = None, gate_wait_s: float = 15.0,
    emit_telemetry: bool = True, gpu_focus: str | None = None,
) -> dict[str, Any]:
    """Tier-L combined cross-file deep diff critic (2..4 files in 1 exclusive pass with strict per-file grounding)."""
    file_rels = [it[0] for it in risky_items]
    raw_b = sum(int(it[3]) for it in risky_items)
    diff_payload = "\n\n".join("\n".join(it[2]) for it in risky_items)
    strat = get_tier_strategy(prof.tier)
    spec = strat.spec
    max_out = review_max_out_tokens(spec, deep=True)
    diff_tok = estimate_tokens(diff_payload, code_heavy=True, bytes_per_token=float(getattr(prof, "bytes_per_token", 3.1) or 3.1))
    timeout_s = compute_call_timeout_s(
        prof, in_tokens=diff_tok, max_output_tokens=max_out, workers=1,
        is_async=is_async, deep=True, rem_budget_s=(None if is_async else sync_budget_s),
    )
    clean_focus, eff_alerts = _resolve_gpu_focus_with_alerts(gpu_focus, alerts)
    file_lbl = ", ".join(f"`{rel}`" for rel in file_rels)
    user_p = (
        f"Review the following combined {len(file_rels)}-file git diff ({file_lbl}) "
        f"for concrete per-file defects AND cross-file contract, signature, or schema mismatches:{_focus_clause(clean_focus)}\n\n{diff_payload}"
    )
    res, err_resp = _invoke_critic_chat(
        prof=prof, sys_p=strat.build_review_multifile_system(), user_p=user_p,
        max_out=max_out, response_format=strat.build_review_multifile_schema(file_rels, error_only=False),
        scope={"files": file_rels}, diff_bytes=raw_b, cpu_checks=cpu_checks, eff_alerts=eff_alerts,
        mode="gpu_multifile", is_async=is_async, deep=True, t0=t0, timeout_s=timeout_s,
        chat_fn=chat_fn, mgr=mgr, gate_wait_s=gate_wait_s, max_slots=1, workers=1, emit_telemetry=emit_telemetry,
    )
    if err_resp is not None or res is None:
        return err_resp or {}

    parsed = parse_structured_response(str(res.get("content") or ""))
    by_rel: dict[str, list[dict[str, Any]]] = {rel: [] for rel in file_rels}
    unknown_flagged = 0
    for it in (parsed.get("items") or []):
        if not isinstance(it, dict):
            continue
        f_rel = str(it.get("file") or "").strip().replace("\\", "/")
        f_rel = f_rel[2:] if f_rel.startswith("./") else f_rel
        if f_rel in by_rel:
            by_rel[f_rel].append({**it, "file": f_rel})
        else:
            unknown_flagged += 1

    eff_error_only = bool(error_only or spec.review_error_only)
    findings: list[dict[str, Any]] = []
    file_results: list[dict[str, Any]] = []
    clean_files: list[str] = []
    diff_stats: dict[str, str] = {}
    ver_c, flag_c = 0, unknown_flagged
    dropped_hunk = dropped_sev = 0
    verify_ms = 0.0
    gpu_s = round(float(res.get("elapsed_s") or 0.0), 3)
    per_file_gpu_s = round(gpu_s / max(1, len(risky_items)), 3)

    for rel, fpath, d_lines, _db, chg in risky_items:
        kept, vrf, dh, ds = _verify_file_critic_items(
            by_rel[rel], target_path=fpath, repo_root=repo_root,
            diff_lines=d_lines, changed_lines=chg, error_only=eff_error_only, allow_hunk_context=True,
        )
        findings.extend(kept)
        dropped_hunk += dh
        dropped_sev += ds
        f_ver, f_flg = int(vrf["verified_count"]), int(vrf["flagged_count"])
        ver_c += f_ver
        flag_c += f_flg
        verify_ms += float(vrf["elapsed_ms"])
        add_n, rem_n = count_diff_lines(d_lines)
        diff_stats[rel] = f"+{add_n}/-{rem_n}"
        f_st = "partial" if (f_flg > 0 and f_ver == 0) else "ok"
        if f_st == "ok" and not kept:
            clean_files.append(rel)
        file_results.append({
            "file": rel, "status": f_st, "findings_count": len(kept),
            "added_lines": add_n, "removed_lines": rem_n, "gpu_s": per_file_gpu_s,
        })

    findings.sort(key=lambda f: (str(f.get("file") or ""), int(f.get("start_line") or 0)))
    is_partial = (not parsed.get("parsed_json")) or bool(res.get("context_truncated_by_server")) or (flag_c > 0 and ver_c == 0)
    agg_status = "partial" if is_partial else "ok"
    if agg_status != "ok":
        clean_files = []
        for fr in file_results:
            fr["status"] = agg_status
    return _finalize_critic_response(
        prof=prof, mode="gpu_multifile", status=agg_status, findings=findings,
        gpu_review_extra={
            "files": file_rels, "summary": _multifile_summary(file_rels, findings, clean_files),
            **({"clean_files": clean_files} if clean_files else {}),
            "diff_stats": diff_stats, "file_results": file_results, "crossfile_deep": True,
        },
        skipped_files=skipped_files, cpu_checks=cpu_checks, eff_alerts=eff_alerts,
        is_async=is_async, deep=True, t0=t0, gpu_elapsed_s=gpu_s,
        ver_c=ver_c, flag_c=flag_c, verify_ms=verify_ms,
        dropped_hunk=dropped_hunk, dropped_sev=dropped_sev, raw_b=raw_b,
        prompt_tok=int(res.get("prompt_tokens") or 0), comp_tok=int(res.get("completion_tokens") or 0),
        emit_telemetry=emit_telemetry,
        metrics_extra={"slots_used": 1, "files_reviewed": len(file_rels), "files_skipped": len(skipped_files)},
    )
