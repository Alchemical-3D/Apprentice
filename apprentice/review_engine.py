"""Wave 0..4 review orchestration engine (CPU checks, tests, validators, 1-file/multifile/deep GPU critic & compound).

Extracted from `core.py` so `apprentice_review` routing and GPU diff-critic planning
live in one dedicated module while `core.run_review` stays the stable public facade.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable

from ._text_safety import clean_wire_text, redact_secrets
from .backends import (
    chat_completion as _default_chat_completion,
    discover_backend as _default_discover_backend,
    tier_effective_slots,
)
from .capabilities import check_allowed, get_active_wave, get_tier_profile, is_wave_enabled
from .diff_triage import (
    classify_diff_risk,
    classify_path_diff_skip,
    compact_cpu_checks_diff,
    triage_diff_manifest,
)
from .git_diff import (
    capture_git_diff as _default_capture_git_diff,
    discover_changed_files,
    format_diff_with_real_lines,
    git_porcelain_lines,
)
from .planner import (
    build_execution_plan as _default_build_execution_plan,
    compute_effective_chunk_cap,
)
from .review_compound import MAX_COMPOUND_DIFF_PREVIEW_CHARS, execute_compound_review, parse_review_focus
from .review_critic import (
    MAX_DIFF_CAPTURE_BYTES,
    MAX_REVIEW_GPU_FILES,
    check_tier_diff_ceiling,
    pack_skipped_files,
    review_max_out_tokens,
    run_gpu_1file_critic,
    run_gpu_crossfile_deep_critic,
    run_gpu_multifile_critic,
)
from .safety import SafetyFirewallError, detect_text_encoding, resolve_context_items
from .sprint import get_sprint_manager as _default_get_sprint_manager, is_session_gpu_allowed
from .validators import (
    has_untrusted_repo_validators,
    run_builtin_cpu_checks,
    run_test_distiller as _default_run_test_distiller,
    run_user_validators,
)


def repo_validator_alerts(repo_root: Path) -> list[str]:
    if not has_untrusted_repo_validators(repo_root):
        return []
    return ["[REPO_VALIDATOR_BLOCKED] Ignored untrusted 'validators' in repo .apprentice.json; configure user-owned ~/.config/apprentice/validators.json instead."]


def _append_explicit_untracked_diffs(
    repo_root: Path, target_paths: list[Path], diff_secs: list[tuple[str, list[str], int]], pre_skipped: list[dict[str, Any]],
) -> list[tuple[str, int]]:
    """Tightened P2: inside Git repos, synthesize pre-redacted '+' diff sections for explicitly named untracked code files."""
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
    """Stage-1 0-GPU risk triage: partition captured diff sections into risky code items vs skipped non-code/deleted files."""
    risky_items: list[tuple[str, Path, list[str], int, set[int], int]] = []
    skipped_files: list[dict[str, Any]] = list(pre_skipped)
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


def _dispatch_gpu_review_1file(
    *, prof: Any, spec: Any, repo_root: Path, risky_item: tuple[str, Path, list[str], int, set[int], int],
    risky_diff_b: int, ok_diff_b: bool, tier_diff_cap: int, skipped_files: list[dict[str, Any]],
    cpu_checks: dict[str, Any], alerts: list[str], wave: str, async_job: bool,
    mgr: Any, t0: float, inline_return: Any, sync_turn_budget_s: float,
    build_plan_fn: Callable[..., Any], chat_fn: Callable[..., Any],
    estimate_gate_wait_fn: Callable[..., float], effective_deep_input_cap_fn: Callable[..., int],
    deep: bool = False, emit_telemetry: bool = True, execute_inline_as_async: bool = False,
    gpu_focus: str | None = None,
) -> dict[str, Any]:
    """Enforce 1-file critic ceilings, plan single-shot diff, and dispatch sync/async 1-file GPU critic."""
    target_rel, target_path, sec_lines, sec_bytes, chg_lines, chg_cnt = risky_item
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
    rev_max_out = review_max_out_tokens(spec, deep)
    plan = build_plan_fn(
        prof, prompt=f"Review 1-file diff for {target_rel}", context_items=[], repo_root=repo_root,
        include_git_diff=False,
        preformatted_sections=[(target_rel, sec_lines, sec_bytes, Path(target_rel).suffix.lower(), True)],
        deep=bool(deep), single_shot=True, max_output_tokens=rev_max_out, max_chunks=1,
    )
    if not plan.allowed:
        return inline_return(
            "handoff_to_cloud", tier=prof.tier,
            gpu_review={"status": "handoff_to_cloud", "file": target_rel, "reason": plan.handoff_reason or "Diff exceeds 1-chunk single-shot budget.", "findings": []},
            extra={"reason": plan.handoff_reason or "Diff exceeds 1-chunk single-shot budget."},
        )
    if deep and plan.est_input_tokens > (deep_in_cap := effective_deep_input_cap_fn(prof, spec)):
        msg = f"Deep review diff ({plan.est_input_tokens:,} tok) exceeds Tier {prof.tier} deep input ceiling ({deep_in_cap:,} tok); narrow `files` or review with deep=False."
        return inline_return(
            "handoff_to_cloud", tier=prof.tier,
            gpu_review={"status": "handoff_to_cloud", "file": target_rel, "reason": msg, "findings": []},
            extra={"capability": "deep", "reason": msg, "est_input_tokens": plan.est_input_tokens, "max_input_tokens": deep_in_cap},
        )
    gate_wait_s = estimate_gate_wait_fn(prof, max(256, sec_bytes // 3), out_tokens=250.0)
    rev_eff_slots = 1 if deep else (tier_effective_slots(prof, spec.max_slots) if is_wave_enabled("3A", wave=wave) else 1)
    if rev_eff_slots > 1:
        two_slot_cap = compute_effective_chunk_cap(
            prof, input_budget=plan.single_shot_input_budget, deep=False, multi_slot=True,
            single_shot=False, max_output_tokens=plan.max_output_tokens,
        )
        if plan.est_input_tokens > two_slot_cap:
            rev_eff_slots = 1
    critic_kw: dict[str, Any] = {
        "prof": prof, "repo_root": repo_root, "target_path": target_path, "target_rel": target_rel,
        "diff_lines": sec_lines, "diff_bytes": sec_bytes, "changed_lines": chg_lines,
        "cpu_checks": cpu_checks, "alerts": alerts, "wave": wave,
        "sync_budget_s": sync_turn_budget_s, "error_only": bool(spec.review_error_only),
        "chat_fn": chat_fn, "mgr": mgr, "gate_wait_s": gate_wait_s,
        "max_slots": rev_eff_slots, "skipped_files": (skipped_files or None), "deep": bool(deep),
        "emit_telemetry": emit_telemetry, "gpu_focus": gpu_focus,
    }
    if async_job and not execute_inline_as_async:
        sub = mgr.submit_gpu_managed("review[deep]" if deep else "review", lambda: run_gpu_1file_critic(**critic_kw, is_async=True, t0=time.perf_counter()), max_slots=rev_eff_slots)
        return {**sub, "wave": wave, "tier": prof.tier, "focus": "gpu", "file": target_rel, **({"deep": True} if deep else {})}
    if execute_inline_as_async:
        return run_gpu_1file_critic(**critic_kw, is_async=True, t0=t0)
    with mgr.track_gpu_job():
        return run_gpu_1file_critic(**critic_kw, is_async=False, t0=t0)


def _dispatch_gpu_review_multifile(
    *, prof: Any, spec: Any, repo_root: Path, risky_items: list[tuple[str, Path, list[str], int, set[int], int]],
    risky_diff_b: int, ok_diff_b: bool, tier_diff_cap: int, skipped_files: list[dict[str, Any]],
    cpu_checks: dict[str, Any], alerts: list[str], wave: str, async_job: bool,
    mgr: Any, t0: float, inline_return: Any, sync_turn_budget_s: float,
    build_plan_fn: Callable[..., Any], chat_fn: Callable[..., Any],
    estimate_gate_wait_fn: Callable[..., float], effective_deep_input_cap_fn: Callable[..., int],
    deep: bool = False, emit_telemetry: bool = True, execute_inline_as_async: bool = False,
    gpu_focus: str | None = None,
) -> dict[str, Any]:
    """Wave 3A/4 Tier M/L multi-file diff critic: validate per-file single-shot plans & fan out across slots (serial exclusive when deep)."""
    if not ok_diff_b:
        msg = f"Multi-file code diff ({risky_diff_b:,} B) exceeds Tier {prof.tier} review ceiling ({tier_diff_cap:,} B); narrow `files` or inspect inline cpu_checks/diff."
        return inline_return(
            "handoff_to_cloud", tier=prof.tier,
            gpu_review={"status": "handoff_to_cloud", "files": [r[0] for r in risky_items], "reason": msg, "findings": []},
            extra={"reason": msg, "diff_bytes": risky_diff_b, "tier_diff_cap": tier_diff_cap},
        )
    if deep and len(risky_items) > 4:
        msg = f"Deep review spans {len(risky_items)} code files (deep cap=4); narrow `files` to the highest-risk files or run with deep=False."
        return inline_return(
            "handoff_to_cloud", tier=prof.tier,
            gpu_review={"status": "handoff_to_cloud", "files": [r[0] for r in risky_items], "reason": msg, "findings": []},
            extra={"capability": "deep", "reason": msg, "risky_files": len(risky_items), "max_files": 4},
        )
    eff_slots = 1 if deep else tier_effective_slots(prof, spec.max_slots)
    rev_max_out = review_max_out_tokens(spec, deep)
    deep_in_cap = effective_deep_input_cap_fn(prof, spec) if deep else 0
    if deep and bool(getattr(spec, "review_crossfile_deep", False)) and 2 <= len(risky_items) <= 4:
        comb_secs = [(r[0], r[2], r[3], Path(r[0]).suffix.lower(), True) for r in risky_items]
        p_comb = build_plan_fn(
            prof, prompt=f"Review combined {len(risky_items)}-file deep diff", context_items=[], repo_root=repo_root,
            include_git_diff=False, preformatted_sections=comb_secs, deep=True, single_shot=True,
            multi_slot=False, max_output_tokens=rev_max_out, max_chunks=1,
        )
        if p_comb.allowed and p_comb.est_input_tokens <= deep_in_cap:
            comb_gw = estimate_gate_wait_fn(prof, max(256, risky_diff_b // 3), out_tokens=400.0)
            cf_items = [(r[0], r[1], r[2], r[3], r[4]) for r in risky_items]
            cf_kw: dict[str, Any] = {
                "prof": prof, "repo_root": repo_root, "risky_items": cf_items, "skipped_files": skipped_files,
                "cpu_checks": cpu_checks, "alerts": alerts, "wave": wave,
                "sync_budget_s": sync_turn_budget_s, "error_only": bool(spec.review_error_only),
                "chat_fn": chat_fn, "mgr": mgr, "gate_wait_s": comb_gw, "emit_telemetry": emit_telemetry,
                "gpu_focus": gpu_focus,
            }
            if async_job and not execute_inline_as_async:
                sub = mgr.submit_gpu_managed("review[deep]", lambda: run_gpu_crossfile_deep_critic(**cf_kw, is_async=True, t0=time.perf_counter()), max_slots=1)
                return {**sub, "wave": wave, "tier": prof.tier, "focus": "gpu", "files": [r[0] for r in risky_items], "deep": True}
            if execute_inline_as_async:
                return run_gpu_crossfile_deep_critic(**cf_kw, is_async=True, t0=t0)
            with mgr.track_gpu_job():
                return run_gpu_crossfile_deep_critic(**cf_kw, is_async=False, t0=t0)
    for rel, _fpath, sec_lines, sec_bytes, _chg, _cnt in risky_items:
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
                eff_slots = 1
                p_one = p_single
        if not p_one.allowed:
            msg = p_one.handoff_reason or f"Diff for {rel} exceeds single-shot budget."
            return inline_return(
                "handoff_to_cloud", tier=prof.tier,
                gpu_review={"status": "handoff_to_cloud", "file": rel, "files": [r[0] for r in risky_items], "reason": msg, "findings": []},
                extra={"reason": msg},
            )
        if deep and p_one.est_input_tokens > deep_in_cap:
            msg = f"Deep review diff for {rel} ({p_one.est_input_tokens:,} tok) exceeds Tier {prof.tier} deep input ceiling ({deep_in_cap:,} tok); narrow `files` or review with deep=False."
            return inline_return(
                "handoff_to_cloud", tier=prof.tier,
                gpu_review={"status": "handoff_to_cloud", "file": rel, "files": [r[0] for r in risky_items], "reason": msg, "findings": []},
                extra={"capability": "deep", "reason": msg, "est_input_tokens": p_one.est_input_tokens, "max_input_tokens": deep_in_cap},
            )
    max_sec_b = max((r[3] for r in risky_items), default=1024)
    gate_wait_s = estimate_gate_wait_fn(prof, max(256, max_sec_b // 3), out_tokens=250.0)
    mf_items = [(r[0], r[1], r[2], r[3], r[4]) for r in risky_items]
    mf_kw: dict[str, Any] = {
        "prof": prof, "repo_root": repo_root, "risky_items": mf_items, "skipped_files": skipped_files,
        "cpu_checks": cpu_checks, "alerts": alerts, "wave": wave, "eff_slots": eff_slots,
        "sync_budget_s": sync_turn_budget_s, "error_only": bool(spec.review_error_only),
        "chat_fn": chat_fn, "mgr": mgr, "gate_wait_s": gate_wait_s, "deep": bool(deep),
        "emit_telemetry": emit_telemetry, "gpu_focus": gpu_focus,
    }
    if async_job and not execute_inline_as_async:
        sub = mgr.submit_gpu_managed("review[deep]" if deep else "review[gpu]", lambda: run_gpu_multifile_critic(**mf_kw, is_async=True, t0=time.perf_counter()), max_slots=eff_slots)
        return {**sub, "wave": wave, "tier": prof.tier, "focus": "gpu", "files": [r[0] for r in risky_items], **({"deep": True} if deep else {})}
    if execute_inline_as_async:
        return run_gpu_multifile_critic(**mf_kw, is_async=True, t0=t0)
    with mgr.track_gpu_job():
        return run_gpu_multifile_critic(**mf_kw, is_async=False, t0=t0)


def _prepare_gpu_review_plan(
    *,
    repo_root: Path,
    target_paths: list[Path],
    explicit_files: bool,
    wave: str,
    capture_diff_fn: Callable[..., str],
    max_diff_chars: int = 4000,
) -> dict[str, Any]:
    """Shared diff-triage, capture, CPU-check, and Wave-3A scope plan for single & compound GPU review."""
    base_targets = list(target_paths)
    if explicit_files and len(base_targets) > 1 and not is_wave_enabled("3A", wave=wave):
        cc = run_builtin_cpu_checks(
            repo_root, base_targets, include_git_diff=True, include_diff_preview=True,
            max_diff_chars=max_diff_chars, scope_diff_to_targets=True,
        )
        _, rej_mf = check_allowed("review.gpu", tier="M", wave=wave)
        return {
            "outcome": "early", "status": "wave_disabled", "mode": "gpu_multifile", "cpu_checks": cc,
            "gpu_review": {"status": "wave_disabled", "reason": "Multi-file GPU diff review requires Wave 3A; pass 1 file in `files`.", "findings": []},
            "extra": {k: v for k, v in (rej_mf or {}).items() if k != "status"},
        }

    code_diff_paths, _doc_diff_paths, pre_skipped, had_manifest = triage_diff_manifest(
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
    if len(diff_secs) > 1 and not is_wave_enabled("3A", wave=wave):
        _, rej_mf = check_allowed("review.gpu", tier="M", wave=wave)
        return {
            "outcome": "early", "status": "wave_disabled", "cpu_checks": cc,
            "gpu_review": {
                "status": "wave_disabled",
                "reason": f"Working tree code diff spans {len(diff_secs)} files (Wave 2 GPU critic is 1-file only); pass 1 file in `files`.",
                "changed_files": [s[0] for s in diff_secs], "findings": [],
            },
            "extra": {k: v for k, v in (rej_mf or {}).items() if k != "status"},
        }

    risky_items, skipped_files = _triage_review_diff_sections(repo_root, diff_secs, pre_skipped)
    if not risky_items:
        single_skip = skipped_files[0] if len(skipped_files) == 1 else None
        gr_skip = (
            {"status": "skipped", "file": single_skip["file"], "reason": single_skip["reason"], "changed_lines": single_skip["changed_lines"], "findings": []}
            if single_skip
            else {"status": "skipped", "reason": "non_code_diff:all_skipped", **pack_skipped_files(skipped_files), "findings": []}
        )
        return {
            "outcome": "early", "status": "ok", "instant_async": True, "compact_cpu": True,
            "cpu_checks": cc, "gpu_review": gr_skip,
        }
    return {
        "outcome": "ready", "cpu_checks": cc, "risky_items": risky_items, "skipped_files": skipped_files,
        "req_cap": ("review.gpu" if len(risky_items) > 1 else "review.gpu_1file"),
        "risky_scope": ({"file": risky_items[0][0]} if len(risky_items) == 1 else {"files": [r[0] for r in risky_items]}),
    }


def _dispatch_gpu_review_items(
    *,
    prof: Any, repo_root: Path, risky_items: list[tuple[str, Path, list[str], int, set[int], int]],
    skipped_files: list[dict[str, Any]], cpu_checks: dict[str, Any], alerts: list[str],
    wave: str, async_job: bool, mgr: Any, t0: float, inline_return: Any, sync_turn_budget_s: float,
    build_plan_fn: Callable[..., Any], chat_fn: Callable[..., Any],
    estimate_gate_wait_fn: Callable[..., float], effective_deep_input_cap_fn: Callable[..., int],
    deep: bool = False, emit_telemetry: bool = True, execute_inline_as_async: bool = False,
    gpu_focus: str | None = None,
) -> dict[str, Any]:
    """Check tier file/byte ceilings and dispatch to 1-file or multi-file GPU critic."""
    spec = get_tier_profile(prof.tier)
    risky_diff_b = sum(r[3] for r in risky_items)
    ok_diff_b, tier_diff_cap = check_tier_diff_ceiling(prof.tier, risky_diff_b)
    max_rev_files = int(spec.review_max_gpu_files or MAX_REVIEW_GPU_FILES)
    if len(risky_items) > max_rev_files:
        msg = f"Diff spans {len(risky_items)} code files (Tier {prof.tier} cap={max_rev_files}); narrow `files` or inspect inline cpu_checks/diff."
        return inline_return(
            "handoff_to_cloud", tier=prof.tier,
            gpu_review={"status": "handoff_to_cloud", "files": [r[0] for r in risky_items], "reason": msg, "findings": []},
            extra={"reason": msg, "risky_files": len(risky_items), "max_files": max_rev_files},
        )
    common_kw: dict[str, Any] = {
        "prof": prof, "spec": spec, "repo_root": repo_root, "risky_diff_b": risky_diff_b,
        "ok_diff_b": ok_diff_b, "tier_diff_cap": tier_diff_cap, "skipped_files": skipped_files,
        "cpu_checks": cpu_checks, "alerts": alerts, "wave": wave, "async_job": async_job,
        "mgr": mgr, "t0": t0, "inline_return": inline_return, "sync_turn_budget_s": sync_turn_budget_s,
        "build_plan_fn": build_plan_fn, "chat_fn": chat_fn,
        "estimate_gate_wait_fn": estimate_gate_wait_fn, "effective_deep_input_cap_fn": effective_deep_input_cap_fn,
        "deep": deep, "emit_telemetry": emit_telemetry, "execute_inline_as_async": execute_inline_as_async,
        "gpu_focus": gpu_focus,
    }
    if len(risky_items) == 1:
        return _dispatch_gpu_review_1file(risky_item=risky_items[0], **common_kw)
    return _dispatch_gpu_review_multifile(risky_items=risky_items, **common_kw)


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
    finalize_wave0_fn: Callable[..., dict[str, Any]],
    gpu_gate_handoff_fn: Callable[..., dict[str, Any]],
    reject_sync_deep_fn: Callable[..., dict[str, Any]],
    effective_deep_input_cap_fn: Callable[..., int],
    estimate_gate_wait_fn: Callable[..., float],
    discover_backend_fn: Callable[..., Any] = _default_discover_backend,
    chat_fn: Callable[..., Any] = _default_chat_completion,
    capture_diff_fn: Callable[..., str] = _default_capture_git_diff,
    build_plan_fn: Callable[..., Any] = _default_build_execution_plan,
    get_sprint_manager_fn: Callable[..., Any] = _default_get_sprint_manager,
    run_test_distiller_fn: Callable[..., dict[str, Any]] = _default_run_test_distiller,
) -> dict[str, Any]:
    """Wave 0 CPU verification + Wave 2/3A/4 hardened 1-file & multi-file diff GPU critic & CPU/GPU async jobs."""
    wave = get_active_wave()
    if deep and not is_wave_enabled("4", wave=wave):
        _, rej = check_allowed("deep", tier="0-GPU", wave=wave)
        return rej  # type: ignore[return-value]
    if async_job:
        ok, rej = check_allowed("runtime.async_pool", tier="0-GPU", wave=wave)
        if not ok:
            return rej  # type: ignore[return-value]
    if deep and not async_job:
        return reject_sync_deep_fn("apprentice_review", wave)
    parsed = parse_review_focus(focus, deep=deep)
    f_clean = parsed.raw
    f_low = parsed.normalized_focus.lower()
    wants_gpu_critic = parsed.wants_gpu
    if deep and not wants_gpu_critic:
        return {
            "status": "invalid_request", "capability": "deep", "active_wave": wave, "focus": f_clean,
            "reason": f"deep=True is only supported for GPU diff review (focus='gpu' or ''), not focus='{f_clean}'.",
        }
    if wants_gpu_critic and not parsed.is_compound and not is_wave_enabled("2", wave=wave):
        _, rej = check_allowed("review.gpu_1file", tier="0-GPU", wave=wave)
        return rej  # type: ignore[return-value]

    repo_root = resolve_repo_fn(repo, files)
    if repo_root is None:
        raise SafetyFirewallError("[MISSING_REPO] `repo` is required for apprentice_review.")

    explicit_files = bool(files)
    context_items = resolve_context_items(files or [], repo_root=repo_root, require_exists=True)
    target_paths = [p for p, _ in context_items] or discover_changed_files(repo_root)
    mgr = get_sprint_manager_fn()

    if parsed.is_compound:
        def _compound_cpu_checks() -> dict[str, Any]:
            keep_prev = parsed.wants_diff or (explicit_files and include_git_diff and not parsed.wants_gpu)
            return run_builtin_cpu_checks(
                repo_root, list(target_paths), include_git_diff=(include_git_diff or parsed.wants_diff),
                include_diff_preview=keep_prev, max_diff_chars=MAX_COMPOUND_DIFF_PREVIEW_CHARS,
                scope_diff_to_targets=explicit_files,
            )

        def _compound_gpu_branch(is_async_run: bool, alerts_in: list[str]) -> dict[str, Any]:
            gpu_t0 = time.perf_counter()
            if not is_wave_enabled("2", wave=wave):
                cc = run_builtin_cpu_checks(
                    repo_root, list(target_paths), include_git_diff=(include_git_diff or parsed.wants_diff),
                    include_diff_preview=True, max_diff_chars=MAX_COMPOUND_DIFF_PREVIEW_CHARS,
                    scope_diff_to_targets=explicit_files,
                )
                return {
                    "tier": "0-GPU", "cpu_checks": cc, "raw_diff_bytes": 0, "gpu_elapsed_s": 0.0,
                    "gpu_review": {"status": "skipped_0gpu", "reason": f"GPU diff review requires Wave 2 (active: Wave {wave}); deterministic checks completed.", "findings": []},
                }

            plan = _prepare_gpu_review_plan(
                repo_root=repo_root, target_paths=list(target_paths), explicit_files=explicit_files,
                wave=wave, capture_diff_fn=capture_diff_fn, max_diff_chars=MAX_COMPOUND_DIFF_PREVIEW_CHARS,
            )
            cc = plan["cpu_checks"]
            if plan["outcome"] == "early":
                gr_early = dict(plan["gpu_review"])
                if gr_early.get("status") == "handoff_to_cloud":
                    gr_early["status"] = "degraded"
                return {"tier": "0-GPU", "cpu_checks": cc, "raw_diff_bytes": 0, "gpu_elapsed_s": 0.0, "gpu_review": gr_early}

            risky_items, skipped_files = plan["risky_items"], plan["skipped_files"]
            req_cap, risky_scope = plan["req_cap"], plan["risky_scope"]
            eff_gpu_ok = is_session_gpu_allowed(mgr.session_id, via_mcp=False) if gpu_allowed is None else bool(gpu_allowed)
            if not eff_gpu_ok:
                ho = gpu_gate_handoff_fn("deep" if deep else req_cap, wave=wave)
                return {
                    "tier": "0-GPU", "cpu_checks": cc, "raw_diff_bytes": 0, "gpu_elapsed_s": 0.0,
                    "gpu_review": {"status": "skipped_0gpu", **risky_scope, "reason": ho["reason"], "findings": []},
                }

            prof = discover_backend_fn(api_url=api_url)
            if prof.state != "ONLINE_READY":
                return {
                    "tier": "0-GPU", "cpu_checks": cc, "raw_diff_bytes": 0, "gpu_elapsed_s": 0.0,
                    "gpu_review": {"status": "skipped_0gpu", **risky_scope, "reason": f"Local GPU backend is {prof.state}; deterministic checks completed on 0-GPU.", "findings": []},
                }
            eff_tier = prof.tier
            for cap_chk in (("deep", req_cap) if deep else (req_cap,)):
                ok_cap, rej_cap = check_allowed(cap_chk, tier=eff_tier, wave=wave, vram_regime=prof.vram_regime)
                if not ok_cap:
                    return {
                        "tier": eff_tier, "cpu_checks": cc, "raw_diff_bytes": 0, "gpu_elapsed_s": 0.0,
                        "gpu_review": {"status": "degraded", **risky_scope, "reason": str((rej_cap or {}).get("reason") or f"Capability '{cap_chk}' unavailable."), "findings": []},
                    }

            def _compound_inline_return(
                status_in: str, *, tier: str, gpu_review: dict[str, Any], extra: dict[str, Any] | None = None,
                cpu_override: dict[str, Any] | None = None, mode: str | None = None,
            ) -> dict[str, Any]:
                gr_copy = dict(gpu_review)
                if extra:
                    for k, v in extra.items():
                        gr_copy.setdefault(k, v)
                if status_in in {"handoff_to_cloud", "wave_disabled"}:
                    gr_copy["status"] = "degraded"
                return {
                    "tier": tier, "cpu_checks": (cpu_override if cpu_override is not None else cc),
                    "gpu_review": gr_copy, "raw_diff_bytes": 0, "gpu_elapsed_s": 0.0,
                }

            g_res = _dispatch_gpu_review_items(
                prof=prof, repo_root=repo_root, risky_items=risky_items, skipped_files=skipped_files,
                cpu_checks=cc, alerts=alerts_in, wave=wave, async_job=False, mgr=mgr, t0=gpu_t0,
                inline_return=_compound_inline_return, sync_turn_budget_s=sync_turn_budget_s,
                build_plan_fn=build_plan_fn, chat_fn=chat_fn,
                estimate_gate_wait_fn=estimate_gate_wait_fn, effective_deep_input_cap_fn=effective_deep_input_cap_fn,
                deep=deep, emit_telemetry=False, execute_inline_as_async=is_async_run,
                gpu_focus=parsed.gpu_focus,
            )
            g_met = g_res.get("metrics") or {}
            return {
                "tier": str(g_res.get("tier") or prof.tier),
                "model_id": g_res.get("model_id"),
                "cpu_checks": g_res.get("cpu_checks") or cc,
                "gpu_review": g_res.get("gpu_review") or {"status": str(g_res.get("status") or "error"), "findings": []},
                "grounding": g_res.get("grounding"),
                "raw_diff_bytes": int(g_met.get("raw_input_bytes") or sum(r[3] for r in risky_items)),
                "gpu_elapsed_s": float(g_met.get("gpu_elapsed_s") or 0.0),
                "prompt_tokens": int(g_met.get("prompt_tokens") or 0),
                "completion_tokens": int(g_met.get("completion_tokens") or 0),
            }

        def _run_compound(is_async_run: bool) -> dict[str, Any]:
            c_alerts = repo_validator_alerts(repo_root)
            test_to = min(300.0, max(120.0, sync_turn_budget_s * 3.0)) if is_async_run else sync_turn_budget_s
            return execute_compound_review(
                parsed=parsed, wave=wave, alerts=c_alerts, is_async=is_async_run, deep=bool(deep),
                run_cpu_checks_fn=_compound_cpu_checks,
                run_tests_fn=(lambda: run_test_distiller_fn(repo_root, focus=parsed.tests_focus or "tests", timeout_s=test_to)) if parsed.wants_tests else None,
                run_validators_fn=(lambda: run_user_validators(repo_root, list(target_paths), focus=parsed.validators_focus or "validators")) if parsed.wants_validators else None,
                run_gpu_branch_fn=(lambda: _compound_gpu_branch(is_async_run, c_alerts)) if parsed.wants_gpu else None,
            )

        if async_job:
            eff_gpu_ok = is_session_gpu_allowed(mgr.session_id, via_mcp=False) if gpu_allowed is None else bool(gpu_allowed)
            safe_focus = " ".join(clean_wire_text(parsed.normalized_focus, keep_newlines=False).split())[:280]
            if parsed.wants_gpu and eff_gpu_ok and is_wave_enabled("2", wave=wave):
                async_slots = 1
                if not deep and is_wave_enabled("3A", wave=wave):
                    cached_p = discover_backend_fn(api_url=api_url)
                    if cached_p.state == "ONLINE_READY":
                        async_slots = tier_effective_slots(cached_p, get_tier_profile(cached_p.tier).max_slots)
                sub = mgr.submit_gpu_managed("review[deep+compound]" if deep else "review[compound]", lambda: _run_compound(True), max_slots=async_slots)
                return {
                    **sub, "wave": wave, "mode": "compound", "focus": safe_focus,
                    "sub_focuses": list(parsed.sub_focuses), **({"deep": True} if deep else {}),
                }
            sub = mgr.submit_cpu("review[compound]", lambda: _run_compound(True))
            return {
                **sub, "wave": wave, "tier": "0-GPU", "mode": "compound", "focus": safe_focus,
                "sub_focuses": list(parsed.sub_focuses),
            }
        return _run_compound(False)

    def _run_cpu_only() -> dict[str, Any]:
        t0 = time.perf_counter()
        alerts = repo_validator_alerts(repo_root)
        is_focused_run = parsed.wants_tests or parsed.wants_validators
        cpu_checks = run_builtin_cpu_checks(
            repo_root, target_paths, include_git_diff=include_git_diff,
            include_diff_preview=(not is_focused_run or (explicit_files and include_git_diff)),
            scope_diff_to_targets=explicit_files,
        )
        test_timeout_s = min(300.0, max(120.0, sync_turn_budget_s * 3.0)) if async_job else sync_turn_budget_s
        tests_res = run_test_distiller_fn(repo_root, focus=parsed.tests_focus or f_clean, timeout_s=test_timeout_s) if parsed.wants_tests else None
        val_res = run_user_validators(repo_root, target_paths, focus=parsed.validators_focus or f_clean) if parsed.wants_validators else None
        all_passed = bool(cpu_checks.get("ok")) and (tests_res is None or bool(tests_res.get("ok"))) and (val_res is None or bool(val_res.get("ok")))
        elapsed_s = round(time.perf_counter() - t0, 4)
        if is_focused_run:
            raw_b = int((tests_res or {}).get("raw_output_bytes") or 0) + sum(int(r.get("raw_output_bytes") or 0) for r in ((val_res or {}).get("results") or []))
        else:
            gd_secs = ((cpu_checks.get("git_diff") or {}).get("sections") or [])
            diff_b = sum(int(s.get("bytes") or 0) for s in gd_secs)
            raw_b = diff_b if diff_b > 0 else (sum((p.stat().st_size for p in target_paths if p.is_file()), 0) if explicit_files else 0)
        resp: dict[str, Any] = {
            "status": "ok", "wave": wave, "tier": "0-GPU", "all_passed": all_passed, "cpu_checks": cpu_checks,
            **({"tests": tests_res} if tests_res is not None else {}),
            **({"validators": val_res} if val_res is not None else {}),
            **({"security_alerts": alerts} if alerts else {}),
        }
        return finalize_wave0_fn(
            resp, tool="review", mode=(f_low.split(":", 1)[0] or "cpu"), status="ok", wave=wave, tier="0-GPU",
            raw_bytes=raw_b, elapsed_s=elapsed_s, verified_count=1 if all_passed else 0,
        )

    if not wants_gpu_critic:
        if async_job:
            sub = mgr.submit_cpu("review", _run_cpu_only)
            return {**sub, "wave": wave, "tier": "0-GPU", "focus": f_low or "cpu"}
        return _run_cpu_only()

    t0 = time.perf_counter()
    alerts = repo_validator_alerts(repo_root)
    cpu_checks: dict[str, Any] = {}

    def _inline_return(
        status: str, *, tier: str, gpu_review: dict[str, Any], extra: dict[str, Any] | None = None,
        cpu_override: dict[str, Any] | None = None, mode: str | None = None,
    ) -> dict[str, Any]:
        elapsed_s = round(time.perf_counter() - t0, 4)
        eff_cpu = cpu_override if cpu_override is not None else cpu_checks
        gd_secs_in = ((eff_cpu.get("git_diff") or {}).get("sections") or [])
        raw_b = sum(int(s.get("bytes") or 0) for s in gd_secs_in)
        eff_mode = mode or ("gpu_skipped" if gpu_review.get("status") == "skipped" else ("gpu_multifile" if any(isinstance(v := gpu_review.get(k), (list, tuple, set)) and len(v) > 1 for k in ("files", "changed_files", "skipped_files")) else "gpu_1file"))
        resp: dict[str, Any] = {
            "status": status, "wave": wave, "tier": tier, "all_passed": bool(eff_cpu.get("ok")),
            "cpu_checks": eff_cpu, "gpu_review": gpu_review,
            **({"security_alerts": alerts} if alerts else {}),
            **(extra or {}),
        }
        return finalize_wave0_fn(
            resp, tool="review", mode=eff_mode, status=status, wave=wave, tier=tier,
            raw_bytes=raw_b, elapsed_s=elapsed_s, verified_count=1 if resp["all_passed"] else 0,
        )

    plan = _prepare_gpu_review_plan(
        repo_root=repo_root, target_paths=list(target_paths), explicit_files=explicit_files,
        wave=wave, capture_diff_fn=capture_diff_fn,
    )
    cpu_checks = plan["cpu_checks"]
    if plan["outcome"] == "early":
        resp_early = _inline_return(
            plan["status"], tier="0-GPU", gpu_review=plan["gpu_review"],
            extra=plan.get("extra"),
            cpu_override=(compact_cpu_checks_diff(cpu_checks) if plan.get("compact_cpu") else None),
            mode=plan.get("mode"),
        )
        if plan.get("instant_async") and async_job:
            return {**mgr.register_instant_job("review", resp_early), "wave": wave, "tier": "0-GPU", "focus": "gpu"}
        return resp_early

    risky_items, skipped_files = plan["risky_items"], plan["skipped_files"]
    req_cap, risky_scope = plan["req_cap"], plan["risky_scope"]
    eff_gpu_ok = is_session_gpu_allowed(mgr.session_id, via_mcp=False) if gpu_allowed is None else bool(gpu_allowed)
    if not eff_gpu_ok:
        ho = gpu_gate_handoff_fn("deep" if deep else req_cap, wave=wave)
        return _inline_return(
            "handoff_to_cloud", tier="0-GPU",
            gpu_review={"status": "handoff_to_cloud", **risky_scope, "reason": ho["reason"], "findings": []},
            extra={k: v for k, v in ho.items() if k not in {"status", "tier"}},
        )

    prof = discover_backend_fn(api_url=api_url)
    eff_tier = prof.tier if prof.state == "ONLINE_READY" else "0-GPU"
    for cap_chk in (("deep", req_cap) if deep else (req_cap,)):
        ok_cap, rej_cap = check_allowed(cap_chk, tier=eff_tier, wave=wave, vram_regime=prof.vram_regime)
        if not ok_cap:
            rej_d = dict(rej_cap or {"status": "handoff_to_cloud", "capability": cap_chk})
            st_out = str(rej_d.pop("status", "handoff_to_cloud"))
            return _inline_return(
                st_out, tier=eff_tier,
                gpu_review={"status": st_out, **risky_scope, "reason": rej_d.get("reason", ""), "findings": []},
                extra={**rej_d, "backend_state": prof.state, "vram_regime": prof.vram_regime},
            )

    return _dispatch_gpu_review_items(
        prof=prof, repo_root=repo_root, risky_items=risky_items, skipped_files=skipped_files,
        cpu_checks=cpu_checks, alerts=alerts, wave=wave, async_job=async_job, mgr=mgr, t0=t0,
        inline_return=_inline_return, sync_turn_budget_s=sync_turn_budget_s,
        build_plan_fn=build_plan_fn, chat_fn=chat_fn,
        estimate_gate_wait_fn=estimate_gate_wait_fn, effective_deep_input_cap_fn=effective_deep_input_cap_fn,
        deep=deep, gpu_focus=parsed.gpu_focus,
    )
