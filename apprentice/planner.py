"""Dynamic %-of-context execution planner, empirical ETA/timeout/concurrency budgeter, and line-numbered slicing.

Git diff capture/formatting lives in `git_diff.py` and structural-boundary chunking
lives in `chunking.py` (re-exported cleanly here for callers).
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .backends import ModelProfile, STEPDOWN_COOLDOWN_S, get_effective_slots, tier_effective_slots
from .chunking import (
    ContextChunk,
    estimate_tokens,
    pack_section_chunks,
    section_fit_bpt,
    slice_label as _slice_label,
    split_structural_units,
    stable_fit_bpt,
)
from .extractors import MAX_FILE_READ_BYTES
from .foundation import ctx_safety_margin, rel_posix_label as _rel_label, unified_slot_cap
from .git_diff import (
    capture_git_diff,
    discover_changed_files,
    discover_diff_manifest,
    format_diff_with_real_lines,
    git_porcelain_lines,
)
from .safety import BINARY_EXTENSIONS, detect_text_encoding, detect_text_encoding_from_bytes, redact_secrets
from .tiers import get_tier_profile

# Empirical attention-length prefill decay knee (tokens) measured across 4KB..240KB on unified-KV backends.
UNIFIED_KV_ATTN_DECAY_KNEE_TOK = 110_000.0

__all__ = [
    "ContextChunk",
    "ExecutionPlan",
    "MAX_FILE_READ_BYTES",
    "UNIFIED_KV_ATTN_DECAY_KNEE_TOK",
    "build_execution_plan",
    "capture_git_diff",
    "compute_call_timeout_s",
    "compute_context_budgets",
    "compute_effective_chunk_cap",
    "compute_gate_wait_s",
    "discover_changed_files",
    "discover_diff_manifest",
    "estimate_call_eta_s",
    "estimate_tokens",
    "evaluate_sync_tasks_budget",
    "format_diff_with_real_lines",
    "format_line_numbered_block",
    "git_porcelain_lines",
    "pack_section_chunks",
    "recommended_concurrency_slots",
    "section_fit_bpt",
    "split_structural_units",
    "stable_fit_bpt",
]


@dataclass
class ExecutionPlan:
    """Budget & capability verdict for a requested Apprentice operation."""

    allowed: bool
    handoff_reason: str | None
    deep: bool
    tier: str
    max_output_tokens: int
    single_shot_input_budget: int
    est_input_tokens: int
    chunks: list[ContextChunk]
    raw_input_bytes: int
    chunk_token_cap: int = 0


def compute_context_budgets(profile: ModelProfile, *, deep: bool, system_prompt_tokens: int = 320) -> tuple[int, int, int]:
    """Compute (max_output_tokens, single_shot_input_budget, safety_margin) from live ctx."""
    live_ctx = max(2048, int(profile.context_length))
    safety_margin = ctx_safety_margin(live_ctx)
    max_out = min(8192, max(2048, int(live_ctx * 0.22))) if deep else min(2048, max(512 if live_ctx < 8192 else 1024, int(live_ctx * 0.18)))
    return max_out, max(1024, live_ctx - max_out - safety_margin - system_prompt_tokens), safety_margin


def estimate_call_eta_s(
    profile: ModelProfile,
    in_tokens: float,
    out_tokens: float = 300.0,
    *,
    workers: int = 1,
    deep: bool = False,
) -> float:
    """Predict local GPU wall-clock seconds using calibrated pp/tg, unified-KV attention decay, and slot contention."""
    pp = max(50.0, float(getattr(profile, "pp_tok_s", 1000.0) or 1000.0))
    tg = max(5.0, float(getattr(profile, "tg_tok_s", 50.0) or 50.0))
    tok_in = max(0.0, float(in_tokens))
    tok_out = max(0.0, float(out_tokens))
    eff_w = 1 if deep else max(1, int(workers))
    kv_unified = bool(getattr(profile, "kv_is_unified", True))
    attn_decay = (1.0 + (tok_in / UNIFIED_KV_ATTN_DECAY_KNEE_TOK)) if kv_unified else 1.0
    slot_div = (1.0 + 0.5 * (eff_w - 1)) if eff_w > 1 else 1.0
    eff_pp = pp / (attn_decay * slot_div)
    eff_tg = tg / (1.0 + 0.15 * (eff_w - 1)) if eff_w > 1 else tg
    overhead = 1.5 if deep else 0.5
    return round((tok_in / eff_pp) + (tok_out / eff_tg) + overhead, 2)


def compute_call_timeout_s(
    profile: ModelProfile,
    *,
    in_tokens: float,
    max_output_tokens: int = 512,
    expected_out_tokens: float | None = None,
    workers: int = 1,
    is_async: bool = False,
    deep: bool = False,
    rem_budget_s: float | None = None,
) -> float:
    """Profiler-derived dynamic HTTP call timeout bounded by portable floor/ceiling safety rails.

    Empirically calibrated (Sub-Phase 3.3 Soft Target 3): cuts dead-socket hang time by ~60% on fast
    Tier-L light calls while giving slow Tier-S / heavy payloads sufficient headroom to avoid premature kills.
    """
    if expected_out_tokens is not None:
        out_est = max(0.0, float(expected_out_tokens))
    elif deep:
        spec = get_tier_profile(getattr(profile, "tier", "L"))
        deep_cap = int(getattr(spec, "deep_expected_out_tokens", 0) or 1800)
        out_est = float(min(max(64, int(max_output_tokens)), deep_cap))
    else:
        out_est = float(min(max(64, int(max_output_tokens)), 600))
    eta_s = estimate_call_eta_s(profile, in_tokens, out_est, workers=workers, deep=deep)
    if deep:
        dyn = max(60.0, min(300.0, round(eta_s * 2.8 + 30.0, 1)))
    elif is_async:
        dyn = max(30.0, min(180.0, round(eta_s * 2.5 + 20.0, 1)))
    else:
        dyn = max(20.0, min(90.0, round(eta_s * 2.5 + 15.0, 1)))
    if rem_budget_s is not None:
        return max(12.0, min(dyn, round(float(rem_budget_s), 1)))
    return dyn


def compute_gate_wait_s(
    profile: ModelProfile,
    in_tokens: float,
    *,
    out_tokens: float = 350.0,
    is_async: bool = False,
    rem_budget_s: float | None = None,
) -> float:
    """Compute GPU slot-gate queue wait timeout from live profiler ETA."""
    if is_async:
        return min(300.0, max(15.0, round(float(rem_budget_s), 1))) if rem_budget_s is not None else 300.0
    est = estimate_call_eta_s(profile, in_tokens, out_tokens)
    wait_s = max(15.0, min(35.0, round(2.0 * est, 1)))
    return min(wait_s, max(5.0, round(float(rem_budget_s), 1))) if rem_budget_s is not None else wait_s


def evaluate_sync_tasks_budget(
    profile: ModelProfile,
    *,
    total_bytes: int,
    n_gpu_tasks: int,
    sync_turn_budget_s: float = 90.0,
) -> dict[str, Any]:
    """Dynamically route multi-task GPU `tasks=[]` between sync and async using KV budget + calibrated ETA.

    Replaces static `80 KB / 160 KB` byte cliffs with a hardware-adaptive 2-Law gate:
      1. KV Context Law: total batch tokens <= 65% of live unified KV (or per-slot KV * eff_slots).
      2. Profiler ETA Law: predicted burst wall-clock <= tier-fraction of `sync_turn_budget_s`.
    """
    spec = get_tier_profile(getattr(profile, "tier", "M"))
    bpt = max(2.2, float(getattr(profile, "bytes_per_token", 3.1) or 3.1))
    pp = max(50.0, float(getattr(profile, "pp_tok_s", 1000.0) or 1000.0))
    tg = max(5.0, float(getattr(profile, "tg_tok_s", 50.0) or 50.0))
    n_tasks = max(1, int(n_gpu_tasks))
    eff_slots = max(1, tier_effective_slots(profile, spec.max_slots))
    live_ctx = max(2048, int(getattr(profile, "context_length", 8192) or 8192))
    kv_unified = bool(getattr(profile, "kv_is_unified", True))

    kv_max_tok = int(live_ctx * 0.65) if kv_unified else int(live_ctx * eff_slots * 0.65)
    kv_cap_bytes = max(16_000, int(kv_max_tok * bpt))

    eta_frac = float(getattr(spec, "tasks_sync_eta_fraction", 0.40) or 0.40)
    eta_limit_s = round(max(15.0, min(sync_turn_budget_s * 0.85, sync_turn_budget_s * eta_frac)), 1)

    est_tot_tok = max(0.0, float(total_bytes)) / bpt
    attn_div = (1.0 + (est_tot_tok / UNIFIED_KV_ATTN_DECAY_KNEE_TOK)) if kv_unified else (1.0 + ((est_tot_tok / n_tasks) / UNIFIED_KV_ATTN_DECAY_KNEE_TOK))
    dec_s = (n_tasks * 220.0) / tg
    pred_eta_s = round((est_tot_tok / (pp / attn_div)) + dec_s + 0.6, 2)

    avail_pf_s = max(5.0, eta_limit_s - dec_s - 0.6)
    if kv_unified:
        max_eta_tok = (-1.0 + math.sqrt(1.0 + (4.0 * avail_pf_s * pp) / UNIFIED_KV_ATTN_DECAY_KNEE_TOK)) * (UNIFIED_KV_ATTN_DECAY_KNEE_TOK / 2.0)
    else:
        max_eta_tok = avail_pf_s * pp
    eta_cap_bytes = max(16_000, int(max_eta_tok * bpt))
    effective_byte_cap = min(kv_cap_bytes, eta_cap_bytes)

    over_kv = est_tot_tok > kv_max_tok
    over_eta = pred_eta_s > eta_limit_s
    allowed_sync = not (over_kv or over_eta)
    recommend_async = (not allowed_sync) or (pred_eta_s > min(30.0, eta_limit_s * 0.75))

    reason: str | None = None
    if not allowed_sync:
        cap_kb = max(16, effective_byte_cap // 1000)
        reason = (
            f"Sync multi-task GPU batch ({int(total_bytes):,} B, pred ETA {pred_eta_s:.1f}s vs {eta_limit_s:.0f}s budget, "
            f"dynamic cap ~{cap_kb}KB on Tier {profile.tier}) risks sync timeout; "
            "for exhaustive/full-file audits use native read_file directly (do NOT split into separate apprentice_read calls), "
            "or pass async_job=True / narrow #L slices."
        )

    return {
        "allowed_sync": allowed_sync,
        "recommend_async": recommend_async,
        "pred_eta_s": pred_eta_s,
        "eta_limit_s": eta_limit_s,
        "est_tokens": int(round(est_tot_tok)),
        "kv_max_tokens": kv_max_tok,
        "effective_byte_cap": effective_byte_cap,
        "reason": reason,
    }


def recommended_concurrency_slots(
    profile: ModelProfile,
    chunk_tokens: list[int],
    *,
    est_out_tokens: float = 250.0,
    max_tier_slots: int | None = None,
) -> int:
    """Select workload-aware GPU concurrency slots preventing unified-KV prefill thrash & oversubscription.

    Empirically proven (Sub-Phase 3.3 Soft Target 2):
      - Never oversubscribe past server/tier effective_slots (k=4 > 3 adds 0 throughput, spikes max latency).
      - On unified-KV backends, heavy prefill-bound bursts (>=3 items, avg >=12K tok, prefill >=3x decode)
        serialize cleanly to 1 slot (preventing -41% wall-time collapse and 6.5x per-request latency spike).
      - Decode-meaningful and small/medium payloads retain full 2-3 slot sharing for parallel speedup.
    """
    n_items = len(chunk_tokens)
    if n_items <= 1:
        return 1
    spec = get_tier_profile(getattr(profile, "tier", "M"))
    cap = spec.max_slots if max_tier_slots is None else int(max_tier_slots)
    eff = max(1, min(tier_effective_slots(profile, cap), n_items))
    if eff <= 1:
        return 1
    if n_items >= 3 and bool(getattr(profile, "kv_is_unified", True)):
        avg_tok = sum(max(0, int(t)) for t in chunk_tokens) / float(n_items)
        pp = max(50.0, float(getattr(profile, "pp_tok_s", 1000.0) or 1000.0))
        tg = max(5.0, float(getattr(profile, "tg_tok_s", 50.0) or 50.0))
        pf_s = avg_tok / pp
        dec_s = max(1.0, float(est_out_tokens)) / tg
        if avg_tok >= 12_000.0 and pf_s >= (3.0 * dec_s):
            return 1
    return eff


def compute_effective_chunk_cap(
    profile: ModelProfile, *, input_budget: int, deep: bool, multi_slot: bool = False,
    concurrent_chunks: bool = True, single_shot: bool = False, is_async: bool = False,
    max_output_tokens: int | None = None, now: float | None = None,
) -> int:
    """Scale-invariant 2-Law chunk cap: min(Memory/KV Law, Prefill-Time Law, Reactive Timeout Guard)."""
    if deep:
        return input_budget
    ts = now if now is not None else time.time()
    active_ceil = profile.timeout_ceiling if (profile.timeout_ceiling > 0 and (ts - float(profile.timeout_ceiling_at or 0.0)) < STEPDOWN_COOLDOWN_S) else 0
    eff_slots = max(1, get_effective_slots(profile, deep=False, now=ts))
    mem_cap = input_budget
    if multi_slot and bool(getattr(profile, "kv_is_unified", True)) and eff_slots > 1:
        max_out, std_in_b, _ = compute_context_budgets(profile, deep=False)
        eff_out = min(max_out, int(max_output_tokens)) if (max_output_tokens and max_output_tokens > 0) else max_out
        mem_cap = min(input_budget, unified_slot_cap(profile.context_length, eff_slots, eff_out, 320 + max(0, std_in_b + (max_out - eff_out) - input_budget)))
    if single_shot:
        cap = min(mem_cap, max(2048, int(profile.pp_tok_s * 30.0)))
        return max(min(2048, mem_cap), min(cap, active_ceil) if active_ceil else cap)
    slot_div = (1.0 + 0.5 * (eff_slots - 1)) if (multi_slot and concurrent_chunks and eff_slots > 1) else 1.0
    pf_window_s = 20.0
    if is_async:
        spec = get_tier_profile(getattr(profile, "tier", "M"))
        pf_window_s = max(20.0, float(getattr(spec, "async_chunk_prefill_window_s", 0.0) or 0.0))
    cap = min(mem_cap, max(2048, int((profile.pp_tok_s / slot_div) * pf_window_s)))
    if profile.safe_chunk_tokens > 0:
        cap = min(cap, int(profile.safe_chunk_tokens / slot_div) if (slot_div > 1.0) else profile.safe_chunk_tokens)
    if active_ceil:
        cap = min(cap, active_ceil)
    return max(min(2048, mem_cap), min(mem_cap, cap))


def format_line_numbered_block(
    path: Path, *, repo_root: Path | None = None, line_slice: tuple[int, int] | None = None, max_file_bytes: int | None = None,
) -> tuple[str, list[str], int]:
    """Read a text file (or #L slice) with `N: <line>` prefixes and per-line secret redaction (single open)."""
    cap_bytes = max_file_bytes if max_file_bytes is not None else MAX_FILE_READ_BYTES
    rel_label = _rel_label(path, repo_root)
    if path.suffix.lower() in BINARY_EXTENSIONS:
        raise ValueError(f"[BINARY_FILE] {rel_label} is binary and cannot be sent to the local model.")
    st_size = path.stat().st_size
    if line_slice is None and st_size > cap_bytes:
        raise ValueError(f"[FILE_TOO_LARGE] {rel_label} is {st_size:,} bytes (limit {cap_bytes:,} bytes); pass #L slices.")

    if line_slice is not None and st_size > cap_bytes:
        enc = detect_text_encoding(path)
        if enc is None:
            raise ValueError(f"[BINARY_FILE] {rel_label} is binary and cannot be sent to the local model.")
        s_line, e_line = max(1, line_slice[0]), max(1, line_slice[1])
        selected: list[str] = []
        sel_bytes = total = 0
        with path.open("r", encoding=enc, errors="replace") as fh:
            for idx, ln in enumerate(fh, start=1):
                total = idx
                if idx < s_line:
                    continue
                if idx > e_line:
                    break
                clean = ln.rstrip("\r\n")
                sel_bytes += len(clean.encode("utf-8", errors="ignore")) + 1
                if sel_bytes > cap_bytes:
                    raise ValueError(f"[FILE_TOO_LARGE] Slice {rel_label}#L{s_line}-L{e_line} exceeds {cap_bytes:,} bytes.")
                selected.append(clean)
        e_eff, tot_lbl = (s_line + len(selected) - 1 if selected else s_line), f">={total}"
    else:
        raw_bytes = path.read_bytes()
        enc = detect_text_encoding_from_bytes(raw_bytes, suffix=path.suffix)
        if enc is None:
            raise ValueError(f"[BINARY_FILE] {rel_label} is binary and cannot be sent to the local model.")
        all_lines = raw_bytes.decode(enc, errors="replace").splitlines()
        total = len(all_lines)
        s_line = max(1, line_slice[0]) if line_slice is not None else 1
        e_eff = (min(total, line_slice[1]) if total > 0 else s_line) if line_slice is not None else total
        selected = all_lines[s_line - 1 : e_eff] if total > 0 else []
        tot_lbl = str(total)

    redacted = [redact_secrets(ln) for ln in selected]
    numbered = [f"{idx}: {ln}" for idx, ln in enumerate(redacted, start=s_line)]
    header = f"=== FILE: {rel_label} (lines {s_line}-{max(s_line, e_eff)} of {tot_lbl}) ==="
    return rel_label, [header, *numbered], len("\n".join(redacted).encode("utf-8", errors="ignore"))


def build_execution_plan(
    profile: ModelProfile, *, prompt: str, context_items: list[tuple[Path, tuple[int, int] | None]],
    repo_root: Path | None = None, include_git_diff: bool = False, deep: bool = False,
    system_prompt_tokens: int = 320, precomputed_diff: str | None = None,
    preformatted_sections: list[tuple[str, list[str], int, str, bool]] | None = None,
    multi_slot: bool = False,
    concurrent_chunks: bool = True, single_shot: bool = False, is_async: bool = False, max_output_tokens: int | None = None,
    overlap_lines: int = 6, max_chunks: int = 32,
) -> ExecutionPlan:
    """Build a dynamically sized, Tier-governed execution plan with structural-boundary chunking."""
    def _reject(reason: str, *, max_out: int = 0, in_b: int = 0, est_in: int = 0, chs: list[ContextChunk] | None = None, raw_b: int = 0) -> ExecutionPlan:
        return ExecutionPlan(False, reason, deep, profile.tier, max_out, in_b, est_in, chs or [], raw_b)

    if profile.state != "ONLINE_READY":
        return _reject(f"Local backend '{profile.backend}' is {profile.state}; use 0-GPU tools or handle natively.")

    if deep and not profile.allow_deep:
        return _reject(
            f"Active model '{profile.model_id}' is Tier {profile.tier} (ctx={profile.context_length}). "
            "Deep cross-file reasoning is enabled on Tier L models only; handle natively on cloud or re-run with deep=False."
        )

    max_out, input_budget, _margin = compute_context_budgets(profile, deep=deep, system_prompt_tokens=system_prompt_tokens)
    if max_output_tokens and 0 < int(max_output_tokens) < max_out:
        input_budget += max_out - int(max_output_tokens)
        max_out = int(max_output_tokens)
    prompt_tok = estimate_tokens(prompt)
    payload_budget = input_budget - prompt_tok - 128
    if payload_budget < 512:
        return _reject(
            f"[PROMPT_TOO_LARGE] Prompt ({prompt_tok} tok) leaves <512 payload tokens in input_budget={input_budget}; shorten prompt or handle natively.",
            max_out=max_out, in_b=input_budget, est_in=prompt_tok,
        )

    sections: list[tuple[str, list[str], int, str, bool]] = []
    total_raw_bytes = 0
    for fpath, lslice in context_items:
        try:
            label, lines, rbytes = format_line_numbered_block(fpath, repo_root=repo_root, line_slice=lslice)
        except ValueError as exc:
            if "[FILE_TOO_LARGE]" in str(exc) or "[BINARY_FILE]" in str(exc):
                return _reject(str(exc), max_out=max_out, in_b=input_budget)
            raise
        sections.append((label, lines, rbytes, fpath.suffix.lower(), False))
        total_raw_bytes += rbytes

    if preformatted_sections:
        for sec in preformatted_sections:
            sections.append(sec)
            total_raw_bytes += int(sec[2])
    elif include_git_diff and repo_root is not None:
        diff_txt = precomputed_diff if precomputed_diff is not None else capture_git_diff(repo_root, tier=profile.tier)
        if diff_txt.strip():
            diff_secs = format_diff_with_real_lines(diff_txt)
            if diff_secs:
                for ds in diff_secs:
                    sections.append((ds[0], ds[1], ds[2], Path(ds[0]).suffix.lower(), True))
                    total_raw_bytes += ds[2]
            else:
                d_lines = [f"{i}: {redact_secrets(ln)}" for i, ln in enumerate(diff_txt.splitlines(), start=1)]
                d_bytes = len(diff_txt.encode("utf-8", errors="ignore"))
                sections.append(("working_tree.patch", [f"=== FILE: working_tree.patch (lines 1-{len(d_lines)}) ===", *d_lines], d_bytes, ".patch", True))
                total_raw_bytes += d_bytes

    full_text = "\n\n".join("\n".join(lines) for _, lines, _, _, _ in sections)
    fit_bpt = stable_fit_bpt(profile)
    sec_bpts = [section_fit_bpt(fit_bpt, lns[1:]) for _, lns, _, _, _ in sections]
    eff_full_bpt = min(sec_bpts) if sec_bpts else fit_bpt
    est_in_tok = prompt_tok + estimate_tokens(full_text, code_heavy=True, bytes_per_token=eff_full_bpt)
    tier_slots = get_tier_profile(getattr(profile, "tier", "M")).max_slots
    eff_tier_slots = tier_effective_slots(profile, tier_slots, deep=deep)
    base_cap = compute_effective_chunk_cap(
        profile, input_budget=payload_budget, deep=deep, multi_slot=bool(multi_slot),
        concurrent_chunks=concurrent_chunks, single_shot=single_shot, is_async=is_async, max_output_tokens=max_out,
    )
    will_split = est_in_tok > base_cap and bool(sections)
    eff_cap = compute_effective_chunk_cap(
        profile, input_budget=payload_budget, deep=deep,
        multi_slot=(bool(multi_slot) or (not single_shot and will_split and eff_tier_slots > 1)),
        concurrent_chunks=concurrent_chunks, single_shot=single_shot, is_async=is_async, max_output_tokens=max_out,
    )

    chunk_tok_cap = max(512, min(int(payload_budget * 0.85), eff_cap) if deep else min(payload_budget, eff_cap))
    chunks: list[ContextChunk] = []
    if not will_split:
        all_slices = [_slice_label(lbl, lns[1:]) for lbl, lns, _, _, _ in sections]
        chunks.append(ContextChunk(1, full_text, est_in_tok, total_raw_bytes, all_slices))
    else:
        cur_blocks: list[str] = []
        cur_slices: list[str] = []
        cur_tok = cur_bytes = 0

        def _flush() -> None:
            nonlocal cur_blocks, cur_slices, cur_tok, cur_bytes
            if not cur_blocks:
                return
            chunks.append(ContextChunk(0, "\n\n".join(cur_blocks), prompt_tok + cur_tok, cur_bytes, list(cur_slices)))
            cur_blocks, cur_slices, cur_tok, cur_bytes = [], [], 0, 0

        for (label, lines, rbytes, suf, is_diff), sec_bpt in zip(sections, sec_bpts):
            header, body_lines = lines[0], lines[1:]
            sec_text = "\n".join(lines)
            sec_tok = estimate_tokens(sec_text, code_heavy=True, bytes_per_token=sec_bpt)
            if sec_tok <= chunk_tok_cap:
                if cur_tok + sec_tok > chunk_tok_cap and cur_blocks:
                    _flush()
                cur_blocks.append(sec_text)
                cur_slices.append(_slice_label(label, body_lines))
                cur_tok, cur_bytes = cur_tok + sec_tok, cur_bytes + rbytes
                continue

            _flush()
            try:
                sec_chunks = pack_section_chunks(
                    label, header, body_lines, suffix=suf, is_diff=is_diff,
                    chunk_tok_cap=chunk_tok_cap, fit_bpt=sec_bpt, prompt_tok=prompt_tok,
                    overlap_lines=overlap_lines,
                )
            except ValueError as exc:
                if "[UNSPLITTABLE_LINE]" in str(exc):
                    return _reject(str(exc), max_out=max_out, in_b=input_budget, est_in=est_in_tok, raw_b=total_raw_bytes)
                raise
            chunks.extend(sec_chunks)
        _flush()
        for c in chunks:
            c.total_chunks = len(chunks)

    eff_max_chunks = max(1, int(max_chunks))
    if len(chunks) > eff_max_chunks:
        return _reject(
            f"Payload requires {len(chunks)} chunks (cap={eff_max_chunks}). Narrow `files` or pass #L slices.",
            max_out=max_out, in_b=input_budget, est_in=est_in_tok, chs=chunks, raw_b=total_raw_bytes,
        )
    return ExecutionPlan(True, None, deep, profile.tier, max_out, input_budget, est_in_tok, chunks, total_raw_bytes, chunk_tok_cap)
