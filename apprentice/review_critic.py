"""Modular tier-governed GPU diff critic (`S`/`M`/`L`, Wave 2 1-file -> Wave 3A per-file fan-out -> Wave 4).

Separates Class-2 un-oracled diff critique cleanly from `core.py` so every tier
(`S` scoped `<=80L/8KB`, `M` `<=160KB`, `L` `<=320KB`) shares deterministic
quote verification (<1 ms), +-3L hunk-proximity filtering, and secret redaction.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import re
import time
from pathlib import Path
from typing import Any

from .backends import chat_completion, record_profile_timeout
from .capabilities import TIER_PROFILES, get_tier_profile, get_tier_strategy
from .grounding import _quote_matches_in_order, _normalize_ws, compute_quota_metrics, parse_structured_response, redact_secrets, sanitize_untrusted_label, verify_grounded_items
from .sprint import record_telemetry_event
from .validators import compact_cpu_checks_diff, count_diff_lines

REVIEW_CRITIC_MAX_OUTPUT_TOKENS = TIER_PROFILES["M"].review_max_out
REVIEW_HUNK_PROXIMITY_LINES = 3
MAX_REVIEW_GPU_FILES = 8
MAX_SKIPPED_FILES_WIRE = 20
MAX_DIFF_CAPTURE_BYTES = TIER_PROFILES["L"].review_diff_bytes  # 327,680 B (Tier L max pre-triage capture)


def _pack_skipped_files(skipped_files: list[dict[str, Any]] | None) -> dict[str, Any]:
    """Bound skipped_files on the wire (<=20 verbatim; >20 adds skipped_files_more + reason counts)."""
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


def check_tier_diff_ceiling(tier: str, diff_bytes: int) -> tuple[bool, int]:
    """Enforce exact post-discovery tier diff byte cap (S: 64KB, M: 160KB, L: 320KB)."""
    cap = get_tier_profile(tier).review_diff_bytes or TIER_PROFILES["M"].review_diff_bytes
    return (int(diff_bytes) <= cap), cap


def filter_hunk_proximity(
    verified_items: list[dict[str, Any]],
    changed_lines: set[int],
    *,
    radius: int = REVIEW_HUNK_PROXIMITY_LINES,
    error_only: bool = False,
    source_lines: list[str] | None = None,
    deletion_anchors: set[int] | None = None,
) -> tuple[list[dict[str, Any]], int, int]:
    """Keep verified findings anchored on changed lines (or within +-radius of deletion anchors when supplied; <0.2 ms)."""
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
        if sev not in {"warn", "error"} or (error_only and sev != "error"):
            dropped_sev += 1
            continue
        kept.append({
            "file": it["file"], "start_line": s_ln, "end_line": e_ln,
            "severity": sev, "quote": it["quote"], "finding": sanitize_untrusted_label(str(it["finding"]), max_chars=200),
            "verified": True, "verify_note": it.get("verify_note", ""),
        })
    return kept, dropped_hunk, dropped_sev


_DIFF_FILE_HDR_RE = re.compile(r"^=== FILE:\s+(.+?)(?:\s+\(git diff\))?\s+===$")
_DIFF_REM_PFX_RE = re.compile(r"^\s*(?:-:\s*)?-\s?")


_diff_line_counts = count_diff_lines


def _extract_diff_removed_by_file(diff_lines: list[str]) -> dict[str, list[tuple[int, str]]]:
    """Map each file's `-: -...` removed diff lines to their nearest new-file line anchor (<0.1 ms)."""
    by_file: dict[str, list[tuple[int, str]]] = {}
    cur_file = ""
    pending: list[str] = []
    last_ln = 1

    def _flush() -> None:
        if pending:
            bucket = by_file.setdefault(cur_file, [])
            for rem in pending:
                bucket.append((last_ln, rem))
            pending.clear()

    for ln in diff_lines:
        if (m := _DIFF_FILE_HDR_RE.match(ln)):
            _flush()
            cur_file = m.group(1).strip()
            last_ln = 1
            continue
        if ln.startswith("# @@ "):
            _flush()
            continue
        if ln.startswith("-: -"):
            pending.append(ln[4:])
            continue
        if ":" in ln:
            pfx = ln.split(":", 1)[0].strip()
            if pfx.isdigit():
                cur_ln = int(pfx)
                if pending:
                    bucket = by_file.setdefault(cur_file, [])
                    for rem in pending:
                        bucket.append((cur_ln, rem))
                    pending.clear()
                last_ln = cur_ln
    _flush()
    return by_file


def _extract_diff_removed_by_anchor(diff_lines: list[str]) -> list[tuple[int, str]]:
    """Flat list of `(anchor_line, removed_text)` across `diff_lines` (single-file helper)."""
    return [pair for pairs in _extract_diff_removed_by_file(diff_lines).values() for pair in pairs]


def _ground_diff_removed_fallbacks(
    vrf: dict[str, Any], diff_lines: list[str], *, radius: int = REVIEW_HUNK_PROXIMITY_LINES,
) -> dict[str, Any]:
    """Deterministically verify flagged QUOTE_MISMATCH / shrunk-file OUT_OF_BOUNDS items quoting `-:` removed lines."""
    if not vrf.get("flagged_count"):
        return vrf
    rem_by_file = _extract_diff_removed_by_file(diff_lines)
    if not rem_by_file:
        return vrf
    ver_c, flag_c = int(vrf["verified_count"]), int(vrf["flagged_count"])
    for it in vrf.get("items") or []:
        note = str(it.get("verify_note") or "")
        is_oob = note.startswith("OUT_OF_BOUNDS:")
        if it.get("verified") or (note != "QUOTE_MISMATCH" and not is_oob):
            continue
        f_key = str(it.get("file") or "").strip()
        file_rems = rem_by_file.get(f_key)
        if file_rems is None and len(rem_by_file) == 1:
            only_k, only_v = next(iter(rem_by_file.items()))
            if not only_k or only_k == f_key or Path(only_k).name == Path(f_key).name:
                file_rems = only_v
        if not file_rems:
            continue
        s_ln, e_ln = int(it.get("start_line") or 0), int(it.get("end_line") or 0)
        q_raw = str(it.get("quote") or "").strip()
        q_stripped = "\n".join(_DIFF_REM_PFX_RE.sub("", ln, count=1) for ln in q_raw.splitlines()).strip()
        cands = [c for c in (q_stripped, q_raw) if len(c.strip()) >= 3]
        if not cands:
            continue
        oob_slack = max(radius, len(file_rems) + 2) if is_oob else radius
        near_pairs = [
            (anc, txt) for anc, txt in file_rems
            if ((s_ln - radius) <= anc <= (e_ln + radius)) or (is_oob and anc <= e_ln and (s_ln - anc) <= oob_slack)
        ]
        if not near_pairs:
            continue
        hay = _normalize_ws("\n".join(txt for _, txt in near_pairs))
        if any(_quote_matches_in_order(c, hay, normalize_quotes=True)[0] for c in cands):
            it["verified"] = True
            it["verify_note"] = "EXACT_DIFF_REMOVED_QUOTE"
            if is_oob:
                anc_ln = near_pairs[0][0]
                it["start_line"] = anc_ln
                it["end_line"] = anc_ln
            ver_c += 1
            flag_c = max(0, flag_c - 1)
    tot = ver_c + flag_c
    return {**vrf, "verified_count": ver_c, "flagged_count": flag_c, "verified_pct": round(100.0 * ver_c / tot, 1) if tot > 0 else None}


def build_verbatim_diff_blocks(
    diff_lines: list[str], vrf: dict[str, Any], *, max_bytes: int = 3200, radius: int = 15,
) -> list[dict[str, Any]]:
    """Extract deterministic secret-redacted verbatim diff hunks matching verified spans (<=max_bytes)."""
    if not diff_lines:
        return []
    # Split diff_lines into (file, hunk_lines, line_numbers)
    hunks: list[tuple[str, list[str], set[int]]] = []
    cur_file = ""
    cur_hunk: list[str] = []
    cur_lns: set[int] = set()

    def _push() -> None:
        if cur_hunk:
            hunks.append((cur_file, list(cur_hunk), set(cur_lns)))
            cur_hunk.clear()
            cur_lns.clear()

    for ln in diff_lines:
        if (m := _DIFF_FILE_HDR_RE.match(ln)):
            _push()
            cur_file = m.group(1).strip()
            continue
        if ln.startswith("# @@ "):
            _push()
            cur_hunk.append(ln)
            continue
        cur_hunk.append(ln)
        if ":" in ln:
            pfx = ln.split(":", 1)[0].strip()
            if pfx.isdigit():
                cur_lns.add(int(pfx))
    _push()
    if not hunks:
        return []

    ver_spans = [
        (str(it.get("file") or "").strip(), int(it.get("start_line") or 0), int(it.get("end_line") or 0))
        for it in (vrf.get("items") or []) if it.get("verified")
    ]
    selected = [
        (f, hl) for f, hl, lns in hunks
        if any(
            (vf == f or Path(vf).name == Path(f).name)
            and (not lns or any((s - radius) <= n <= (e + radius) for n in lns))
            for vf, s, e in ver_spans
        )
    ] if ver_spans else []
    chosen = selected or [(f, hl) for f, hl, _ in hunks]

    out: list[dict[str, Any]] = []
    used = 0
    for f, hl in chosen:
        if used >= max_bytes:
            break
        txt = redact_secrets("\n".join(hl))
        raw_b = txt.encode("utf-8", errors="ignore")
        rem = max_bytes - used
        trunc = len(raw_b) > rem
        if trunc:
            txt = raw_b[: max(120, rem)].decode("utf-8", errors="ignore").rstrip() + "\n... [diff truncated]"
        used += len(txt.encode("utf-8", errors="ignore"))
        out.append({"file": f, "text": txt, "truncated": trunc})
    return out


def review_max_out_tokens(spec: Any, deep: bool = False) -> int:
    return int((spec.deep_review_max_out or 4096) if deep else (spec.review_max_out or REVIEW_CRITIC_MAX_OUTPUT_TOKENS))


def run_gpu_1file_critic(
    *, prof: Any, repo_root: Path, target_path: Path, target_rel: str, diff_lines: list[str],
    diff_bytes: int, changed_lines: set[int], cpu_checks: dict[str, Any], alerts: list[str],
    wave: str, is_async: bool, t0: float, sync_budget_s: float = 65.0, error_only: bool = False,
    chat_fn: Any = None, mgr: Any = None, gate_wait_s: float = 15.0,
    max_slots: int = 1, workers: int = 1, emit_telemetry: bool = True,
    skipped_files: list[dict[str, Any]] | None = None, deep: bool = False,
) -> dict[str, Any]:
    """Execute 1-file diff-only GPU critic (per-call GPU slot), verify quotes (<1 ms) + +-3L hunk proximity."""
    diff_payload = "\n".join(diff_lines)
    timeout_s = (180.0 if deep else 60.0) if is_async else min(45.0, sync_budget_s)
    user_p = f"Review the following single-file git diff for `{target_rel}`:\n\n{diff_payload}"
    strat = get_tier_strategy(prof.tier)
    spec = strat.spec
    eff_error_only = bool(error_only or spec.review_error_only)
    sys_p = strat.build_review_1file_system()
    max_out = review_max_out_tokens(spec, deep)
    _chat = chat_fn if chat_fn is not None else chat_completion
    if mgr is not None:
        slot_cm = mgr.gpu_slot(priority=(1 if is_async else 0), is_deep=bool(deep), timeout_s=(300.0 if is_async else gate_wait_s), max_slots=(1 if deep else max(1, int(max_slots))))
    else:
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
        ch_t0 = time.perf_counter()
        try:
            # Keep ["warn", "error"] in schema as a low-confidence outlet so weak hunches do not force-upgrade into "error".
            res = _chat(
                prof, system_prompt=sys_p, user_prompt=user_p, max_tokens=max_out,
                deep=bool(deep), temperature=0.1, timeout_s=timeout_s, workers=(1 if deep else max(1, int(workers))),
                response_format=strat.build_review_1file_schema(error_only=False),
            )
        except RuntimeError as exc:
            dt = round(time.perf_counter() - ch_t0, 3)
            err_s = str(exc)
            is_to = "timed out" in err_s.lower() or "timeout" in err_s.lower()
            if is_to:
                record_profile_timeout(prof, prompt_tokens=max(256, diff_bytes // 3), elapsed_s=dt, workers=max(1, int(workers)))
            st = "timeout" if is_to else "error"
            if emit_telemetry:
                record_telemetry_event({
                    "tool": "review", "mode": "gpu_1file", "status": st, "wave": wave, "tier": prof.tier,
                    "model_id": prof.model_id, "deep": bool(deep), "elapsed_s": round(time.perf_counter() - t0, 4),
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
    del_anchors = {anc for anc, _ in _extract_diff_removed_by_anchor(diff_lines)}
    kept, dropped_hunk, dropped_sev = filter_hunk_proximity(
        vrf["items"], changed_lines, error_only=eff_error_only, source_lines=src_lines, deletion_anchors=del_anchors,
    )
    ver_c, flag_c = int(vrf["verified_count"]), int(vrf["flagged_count"])
    truncated = bool(res.get("context_truncated_by_server"))
    is_partial = (not parsed.get("parsed_json")) or truncated or (flag_c > 0 and ver_c == 0)
    status = "partial" if is_partial else "ok"
    err_c = sum(1 for f in kept if f["severity"] == "error")
    summary_txt = f"No concrete defects found in {target_rel}." if not kept else f"{len(kept)} verified finding(s) in {target_rel} ({err_c} error, {len(kept) - err_c} warn)."
    all_passed = bool(cpu_checks.get("ok")) and err_c == 0
    elapsed_s = round(time.perf_counter() - t0, 4)
    gpu_s = round(float(res.get("elapsed_s") or 0.0), 3)
    raw_b = max(0, int(diff_bytes))
    keep_prev = _should_keep_small_diff_preview(cpu_checks, findings=kept, dropped_sev=dropped_sev)
    out_cpu_checks = cpu_checks if (status != "ok" or keep_prev) else compact_cpu_checks_diff(cpu_checks)
    add_n, rem_n = _diff_line_counts(diff_lines)
    resp: dict[str, Any] = {
        "status": status, "wave": wave, "tier": prof.tier, "model_id": prof.model_id,
        "all_passed": all_passed, "cpu_checks": out_cpu_checks,
        "gpu_review": {
            "status": status, "file": target_rel, "summary": summary_txt, "findings": kept,
            **({"clean_files": [target_rel]} if (status == "ok" and not kept) else {}),
            "diff_stats": {target_rel: f"+{add_n}/-{rem_n}"},
            "dropped_out_of_hunk": dropped_hunk, **({"dropped_severity": dropped_sev} if dropped_sev else {}),
            **_pack_skipped_files(skipped_files),
        },
        "grounding": {
            "verified_count": ver_c, "flagged_count": flag_c,
            "verified_pct": vrf["verified_pct"], "verify_ms": vrf["elapsed_ms"],
        },
        **({"security_alerts": alerts} if alerts else {}),
    }
    quota = compute_quota_metrics(raw_b, resp) if emit_telemetry else {}
    sk_chg_lns = sum(int(s.get("changed_lines") or 0) for s in (skipped_files or []))
    resp["metrics"] = {
        "elapsed_s": elapsed_s, "gpu_elapsed_s": gpu_s, "raw_input_bytes": raw_b,
        **({"files_skipped": len(skipped_files), "skipped_changed_lines": sk_chg_lns} if skipped_files else {}),
        "prompt_tokens": int(res.get("prompt_tokens") or 0), "completion_tokens": int(res.get("completion_tokens") or 0),
        **({"deep": True} if deep else {}), **({"async_job": True} if is_async else {}), **quota,
    }
    if emit_telemetry:
        record_telemetry_event({
            "tool": "review", "mode": "gpu_1file", "status": status, "wave": wave, "tier": prof.tier,
            "model_id": prof.model_id, "deep": bool(deep), "elapsed_s": elapsed_s, "gpu_elapsed_s": gpu_s,
            "verified_count": ver_c, "flagged_count": flag_c, "findings_count": len(kept),
            "dropped_out_of_hunk": dropped_hunk, **({"async_job": True} if is_async else {}),
            "net_tokens_saved": int(quota.get("net_tokens_saved") or 0),
            "weighted_tokens_saved": int(quota.get("weighted_tokens_saved") or 0),
            "native_baseline_tokens": int(quota.get("native_baseline_tokens") or 0),
        })
    return resp


def run_gpu_multifile_critic(
    *, prof: Any, repo_root: Path, risky_items: list[tuple[str, Path, list[str], int, set[int]]],
    skipped_files: list[dict[str, Any]], cpu_checks: dict[str, Any], alerts: list[str],
    wave: str, is_async: bool, t0: float, eff_slots: int = 2, sync_budget_s: float = 65.0,
    error_only: bool = False, chat_fn: Any = None, mgr: Any = None, gate_wait_s: float = 15.0, deep: bool = False,
    emit_telemetry: bool = True,
) -> dict[str, Any]:
    """Wave 3A/4 Tier M/L multi-file diff critic: fans out verified 1-file critics across `eff_slots` (serial exclusive when deep)."""
    slots = 1 if deep else max(1, min(int(eff_slots), len(risky_items)))
    gpu_t0 = time.perf_counter()

    def _run_one(item: tuple[str, Path, list[str], int, set[int]]) -> dict[str, Any]:
        rel, fpath, d_lines, d_bytes, chg = item
        batch_t0 = t0 if t0 > 0.0 else gpu_t0
        rem_raw = sync_budget_s - (time.perf_counter() - batch_t0)
        if not is_async and rem_raw < 10.0:
            return {
                "status": "timeout", "wave": wave, "tier": prof.tier, "model_id": prof.model_id,
                "all_passed": bool(cpu_checks.get("ok")), "cpu_checks": cpu_checks,
                "gpu_review": {"status": "timeout", "file": rel, "error": f"Sync review budget ({sync_budget_s:.0f}s) exhausted before `{rel}`.", "findings": []},
            }
        rem_b = max(12.0, rem_raw)
        eff_gw = min(gate_wait_s, max(5.0, rem_b - 8.0)) if not is_async else gate_wait_s
        return run_gpu_1file_critic(
            prof=prof, repo_root=repo_root, target_path=fpath, target_rel=rel,
            diff_lines=d_lines, diff_bytes=d_bytes, changed_lines=chg,
            cpu_checks=cpu_checks, alerts=alerts, wave=wave, is_async=is_async,
            t0=batch_t0, sync_budget_s=rem_b, error_only=error_only,
            chat_fn=chat_fn, mgr=mgr, gate_wait_s=eff_gw,
            max_slots=slots, workers=slots, emit_telemetry=False, deep=deep,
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
        gr = r.get("gpu_review") or {}
        fnds = gr.get("findings") or []
        findings.extend(fnds)
        add_n, rem_n = _diff_line_counts(d_lines)
        diff_stats[rel] = f"+{add_n}/-{rem_n}"
        if st == "ok" and not fnds:
            clean_files.append(rel)
        dropped_hunk += int(gr.get("dropped_out_of_hunk") or 0)
        dropped_sev += int(gr.get("dropped_severity") or 0)
        grd = r.get("grounding") or {}
        ver_c += int(grd.get("verified_count") or 0)
        flag_c += int(grd.get("flagged_count") or 0)
        verify_ms += float(grd.get("verify_ms") or 0.0)
        met = r.get("metrics") or {}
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
    if ok_n == len(statuses):
        agg_status = "ok"
    elif ok_n > 0 or any(s == "partial" for s in statuses):
        agg_status = "partial"
    else:
        agg_status = statuses[0] if statuses else "error"

    err_c = sum(1 for f in findings if f.get("severity") == "error")
    clean_sfx = f"; {len(clean_files)} clean" if (clean_files and findings) else ""
    summary_txt = (
        f"No concrete defects found across {len(risky_items)} code file(s)."
        if not findings
        else f"{len(findings)} verified finding(s) across {len(risky_items)} code file(s) ({err_c} error, {len(findings) - err_c} warn{clean_sfx})."
    )
    all_passed = bool(cpu_checks.get("ok")) and err_c == 0
    elapsed_s = round(time.perf_counter() - t0, 4)
    tot_v = ver_c + flag_c
    keep_prev = _should_keep_small_diff_preview(cpu_checks, findings=findings, dropped_sev=dropped_sev)
    out_cpu_checks = cpu_checks if (agg_status != "ok" or keep_prev) else compact_cpu_checks_diff(cpu_checks)
    resp: dict[str, Any] = {
        "status": agg_status, "wave": wave, "tier": prof.tier, "model_id": prof.model_id,
        "all_passed": all_passed, "cpu_checks": out_cpu_checks,
        "gpu_review": {
            "status": agg_status, "files": [it[0] for it in risky_items], "summary": summary_txt,
            "findings": findings, **({"clean_files": clean_files} if clean_files else {}),
            "diff_stats": diff_stats, "file_results": file_results,
            "dropped_out_of_hunk": dropped_hunk, **({"dropped_severity": dropped_sev} if dropped_sev else {}),
            **_pack_skipped_files(skipped_files),
        },
        "grounding": {
            "verified_count": ver_c, "flagged_count": flag_c,
            "verified_pct": round(100.0 * ver_c / tot_v, 1) if tot_v > 0 else None,
            "verify_ms": round(verify_ms, 2),
        },
        **({"security_alerts": alerts} if alerts else {}),
    }
    quota = compute_quota_metrics(raw_b, resp) if emit_telemetry else {}
    sk_chg_lns = sum(int(s.get("changed_lines") or 0) for s in (skipped_files or []))
    resp["metrics"] = {
        "elapsed_s": elapsed_s, "gpu_elapsed_s": min(wall_gpu_s, elapsed_s), "slots_used": slots,
        "files_reviewed": len(risky_items), "files_skipped": len(skipped_files),
        **({"skipped_changed_lines": sk_chg_lns} if skipped_files else {}),
        "raw_input_bytes": raw_b, "prompt_tokens": prompt_tok, "completion_tokens": comp_tok,
        **({"deep": True} if deep else {}), **({"async_job": True} if is_async else {}), **quota,
    }
    if emit_telemetry:
        record_telemetry_event({
            "tool": "review", "mode": "gpu_multifile", "status": agg_status, "wave": wave, "tier": prof.tier,
            "model_id": prof.model_id, "deep": bool(deep), "elapsed_s": elapsed_s, "gpu_elapsed_s": min(wall_gpu_s, elapsed_s),
            "verified_count": ver_c, "flagged_count": flag_c, "findings_count": len(findings),
            "dropped_out_of_hunk": dropped_hunk, **({"async_job": True} if is_async else {}),
            "net_tokens_saved": int(quota.get("net_tokens_saved") or 0),
            "weighted_tokens_saved": int(quota.get("weighted_tokens_saved") or 0),
            "native_baseline_tokens": int(quota.get("native_baseline_tokens") or 0),
        })
    return resp
