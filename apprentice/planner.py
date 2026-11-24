"""Dynamic %-of-context planning, line-numbered slicing, real-line git diffs, and Tier S/M/L guardrails.

Every budget (max_output_tokens, single-shot input ceiling, chunk size) is
computed dynamically from the active model's discovered `context_length` and
rolling EMA speed — zero hardcoded single-model constants.
"""
from __future__ import annotations

import math
import re
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .backends import ModelProfile, ctx_safety_margin, get_effective_slots, unified_slot_cap
from .extractors import LOG_EXTENSIONS, MAX_FILE_READ_BYTES, OUTLINE_EXTENSIONS, _rel_label, build_code_outline, extract_surgical_hunk, sieve_log_text
from .safety import inspect_path_security, is_path_within, load_forbidden_segments, safe_subprocess_cwd

__all__ = [
    "ContextChunk", "ExecutionPlan", "LOG_EXTENSIONS", "MAX_FILE_READ_BYTES", "OUTLINE_EXTENSIONS",
    "build_code_outline", "build_execution_plan", "capture_git_diff", "compute_context_budgets",
    "compute_effective_chunk_cap", "discover_changed_files", "discover_untracked_files",
    "estimate_tokens", "extract_surgical_hunk", "format_diff_with_real_lines",
    "format_line_numbered_block", "sieve_log_text",
]


@dataclass
class ContextChunk:
    """One line-numbered, bounded text payload ready for a single inference call."""
    chunk_index: int
    total_chunks: int
    text: str
    est_tokens: int
    raw_bytes: int
    slices: list[str] = field(default_factory=list)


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
    predicted_eta_s: float
    chunks: list[ContextChunk]
    raw_input_bytes: int


def estimate_tokens(text: str, *, code_heavy: bool = False, bytes_per_token: float | None = None) -> int:
    """Calibrated token estimate (optional EMA bytes_per_token; default ~2.75 B/tok code, ~3.4 B/tok prose)."""
    if not text:
        return 0
    b_per_tok = float(bytes_per_token) if (bytes_per_token and bytes_per_token > 0) else (2.75 if code_heavy else 3.4)
    return max(1, math.ceil(len(text.encode("utf-8", errors="ignore")) / b_per_tok))


def compute_context_budgets(profile: ModelProfile, *, deep: bool, system_prompt_tokens: int = 320) -> tuple[int, int, int]:
    """Compute (max_output_tokens, single_shot_input_budget, safety_margin) from live ctx."""
    live_ctx = max(2048, int(profile.context_length))
    safety_margin = ctx_safety_margin(live_ctx)
    max_out = min(8192, max(2048, int(live_ctx * 0.22))) if deep else min(2048, max(512 if live_ctx < 8192 else 1024, int(live_ctx * 0.18)))
    return max_out, max(1024, live_ctx - max_out - safety_margin - system_prompt_tokens), safety_margin


def compute_effective_chunk_cap(
    profile: ModelProfile, *, input_budget: int, deep: bool, multi_slot: bool = False,
    single_shot: bool = False, max_output_tokens: int | None = None, now: float | None = None,
) -> int:
    """Scale-invariant 2-Law chunk cap: min(Memory/KV Law, Prefill-Time Law, Reactive Timeout Guard)."""
    if deep:
        return input_budget
    ts = now if now is not None else time.time()
    active_ceil = profile.timeout_ceiling if (profile.timeout_ceiling > 0 and (ts - float(profile.timeout_ceiling_at or 0.0)) < 900.0) else 0
    if single_shot:
        cap = min(input_budget, max(2048, int(profile.pp_tok_s * 30.0)))
        return max(min(2048, input_budget), min(cap, active_ceil) if active_ceil else cap)
    eff_slots = max(1, get_effective_slots(profile, deep=False, now=ts))
    mem_cap = input_budget
    if multi_slot and bool(getattr(profile, "kv_is_unified", True)) and eff_slots > 1:
        max_out, std_in_b, _ = compute_context_budgets(profile, deep=False)
        eff_out = min(max_out, int(max_output_tokens)) if (max_output_tokens and max_output_tokens > 0) else max_out
        mem_cap = min(input_budget, unified_slot_cap(profile.context_length, eff_slots, eff_out, 320 + max(0, std_in_b + (max_out - eff_out) - input_budget)))
    slot_div = (1.0 + 0.5 * (eff_slots - 1)) if (multi_slot and eff_slots > 1) else 1.0
    cap = min(mem_cap, max(2048, int((profile.pp_tok_s / slot_div) * 20.0)))
    if profile.safe_chunk_tokens > 0:
        cap = min(cap, int(profile.safe_chunk_tokens / slot_div) if (multi_slot and eff_slots > 1) else profile.safe_chunk_tokens)
    if active_ceil:
        cap = min(cap, active_ceil)
    return max(min(2048, mem_cap), min(mem_cap, cap))


def format_line_numbered_block(
    path: Path, *, repo_root: Path | None = None, line_slice: tuple[int, int] | None = None, max_file_bytes: int | None = None,
) -> tuple[str, list[str], int]:
    """Read a file (or #L slice) with explicit `N: <line>` prefixes after stat() size guard."""
    cap_bytes = max_file_bytes if max_file_bytes is not None else MAX_FILE_READ_BYTES
    rel_label = _rel_label(path, repo_root)
    st_size = path.stat().st_size
    if line_slice is None and st_size > cap_bytes:
        raise ValueError(f"[FILE_TOO_LARGE] {rel_label} is {st_size:,} bytes (limit {cap_bytes:,} bytes); pass #L slices.")

    if line_slice is not None and st_size > cap_bytes:
        s_line, e_line = max(1, line_slice[0]), max(1, line_slice[1])
        selected: list[str] = []
        sel_bytes = total = 0
        with path.open("r", encoding="utf-8", errors="replace") as fh:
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
        all_lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        total = len(all_lines)
        s_line = max(1, line_slice[0]) if line_slice is not None else 1
        e_eff = (min(total, line_slice[1]) if total > 0 else s_line) if line_slice is not None else total
        selected = all_lines[s_line - 1 : e_eff] if total > 0 else []
        tot_lbl = str(total)

    numbered = [f"{idx}: {ln}" for idx, ln in enumerate(selected, start=s_line)]
    header = f"=== FILE: {rel_label} (lines {s_line}-{max(s_line, e_eff)} of {tot_lbl}) ==="
    return rel_label, [header, *numbered], len("\n".join(selected).encode("utf-8", errors="ignore"))


def _git_porcelain_lines(repo_root: Path) -> list[str]:
    """Return `git status --porcelain -uall` lines safely (empty on non-git or error)."""
    if not (repo_root / ".git").exists():
        return []
    try:
        proc = subprocess.run(
            ["git", "--no-optional-locks", "-C", str(repo_root), "status", "--porcelain", "-uall"],
            cwd=safe_subprocess_cwd(repo_root), capture_output=True, text=True, timeout=10, check=False,
        )
    except Exception:
        return []
    return proc.stdout.splitlines() if proc.returncode == 0 else []


_TIER_REVIEW_BUDGETS: dict[str, tuple[int, int, int]] = {
    "S": (16_384, 49_152, 65_536),
    "M": (32_768, 131_072, 163_840),
    "L": (65_536, 262_144, 327_680),
}


def discover_untracked_files(
    repo_root: Path, *, max_files: int = 16, max_file_bytes: int | None = None,
    max_total_bytes: int | None = None, tier: str | None = None,
) -> tuple[list[Path], list[str]]:
    """Return tier-scaled, size-capped untracked repo files plus any skipped relative paths."""
    tb = _TIER_REVIEW_BUDGETS.get((tier or "").upper())
    eff_file_b = max_file_bytes if max_file_bytes is not None else (tb[0] if tb else 16_384)
    eff_total_b = max_total_bytes if max_total_bytes is not None else (tb[1] if tb else 65_536)
    if not (lines := _git_porcelain_lines(repo_root)):
        return [], []
    forbid, included, skipped, tot_b = load_forbidden_segments(repo_root), [], [], 0
    for ln in lines:
        if not ln.startswith("?? "):
            continue
        rel = ln[3:].strip().strip('"')
        p = (repo_root / rel).resolve(strict=False)
        if not p.is_file() or not is_path_within(p, repo_root) or inspect_path_security(p, forbidden_segments=forbid) is not None:
            continue
        try:
            sz = p.stat().st_size
        except OSError:
            continue
        if len(included) < max_files and sz <= eff_file_b and (tot_b + sz) <= eff_total_b:
            included.append(p); tot_b += sz
        else:
            skipped.append(rel)
    return included, skipped


def discover_changed_files(repo_root: Path, *, max_files: int = 64) -> list[Path]:
    """Discover staged, modified, and untracked repo files safely (works on unborn HEAD)."""
    if not (lines := _git_porcelain_lines(repo_root)):
        return []
    forbid, out = load_forbidden_segments(repo_root), []
    for ln in lines:
        if len(ln) < 4 or "D" in ln[:2]:
            continue
        rel = ln[3:].strip().split(" -> ", 1)[-1].strip().strip('"')
        p = (repo_root / rel).resolve(strict=False)
        if p.is_file() and is_path_within(p, repo_root) and inspect_path_security(p, forbidden_segments=forbid) is None:
            out.append(p)
            if len(out) >= max_files:
                break
    return out


def capture_git_diff(repo_root: Path, *, max_bytes: int | None = None, tier: str | None = None) -> str:
    """Capture tier-scaled staged + unstaged git diff (unborn HEAD safe) filtering sensitive/CAD paths."""
    tb = _TIER_REVIEW_BUDGETS.get((tier or "").upper())
    eff_max_b = max_bytes if max_bytes is not None else (tb[2] if tb else 120_000)
    if not (repo_root / ".git").exists():
        return ""
    diff = ""
    for git_args in (["diff", "HEAD"], ["diff", "--cached"], ["diff"]):
        try:
            proc = subprocess.run(["git", "--no-optional-locks", "-C", str(repo_root), *git_args], cwd=safe_subprocess_cwd(repo_root), capture_output=True, text=True, timeout=10, check=False)
            if proc.returncode == 0 and proc.stdout.strip():
                diff = proc.stdout; break
        except Exception:
            continue
    if not diff:
        return ""
    forbid, kept, cur, allowed = load_forbidden_segments(repo_root), [], [], True
    for ln in diff.splitlines():
        if ln.startswith("diff --git "):
            if cur and allowed:
                kept.append("\n".join(cur))
            cur = [ln]
            m = re.match(r"^diff --git a/(.+?) b/(.+)$", ln)
            allowed = True if not m else (is_path_within((cand := (repo_root / m.group(2).strip('"')).resolve(strict=False)), repo_root) and inspect_path_security(cand, forbidden_segments=forbid) is None)
        else:
            cur.append(ln)
    if cur and allowed:
        kept.append("\n".join(cur))
    filtered = "\n".join(kept)
    raw = filtered.encode("utf-8", errors="replace")
    return raw[:eff_max_b].decode("utf-8", errors="ignore") + f"\n... [diff truncated at {eff_max_b} bytes]" if len(raw) > eff_max_b else filtered


def format_diff_with_real_lines(diff_txt: str) -> list[tuple[str, list[str], int]]:
    """Split unified diff into per-file sections using actual target line numbers (`@@ +new @@`)."""
    sections, cur_file, cur_lines, new_ln = [], None, [], 0

    def _flush() -> None:
        if cur_file and cur_lines:
            sections.append((cur_file, [f"=== FILE: {cur_file} (git diff) ===", *cur_lines], len("\n".join(cur_lines).encode("utf-8", errors="ignore"))))

    for ln in diff_txt.splitlines():
        if ln.startswith("diff --git "):
            _flush()
            m = re.match(r"^diff --git a/(.+?) b/(.+)$", ln)
            cur_file, cur_lines, new_ln = (m.group(2).strip('"') if m else "working_tree.patch"), [], 0
        elif ln.startswith("@@ "):
            m = re.search(r"\+(\d+)", ln)
            new_ln = int(m.group(1)) if m else 1
            cur_lines.append(f"# {ln}")
        elif ln.startswith(("+++ ", "--- ", "index ", "new file ", "deleted file ", "old mode ", "new mode ", "\\ ")):
            continue
        elif cur_file is not None and new_ln > 0:
            if ln.startswith("-"):
                cur_lines.append(f"-: {ln}")
            else:
                cur_lines.append(f"{new_ln}: {ln}"); new_ln += 1
    _flush()
    return sections


def build_execution_plan(
    profile: ModelProfile, *, prompt: str, context_items: list[tuple[Path, tuple[int, int] | None]],
    repo_root: Path | None = None, include_git_diff: bool = False, deep: bool = False,
    system_prompt_tokens: int = 320, precomputed_diff: str | None = None, multi_slot: bool = False,
    single_shot: bool = False, max_output_tokens: int | None = None,
) -> ExecutionPlan:
    """Build a dynamically sized, Tier-governed execution plan with prefill-aware chunking."""
    def _reject(reason: str, *, max_out: int = 0, in_b: int = 0, est_in: int = 0, chs: list[ContextChunk] | None = None, raw_b: int = 0) -> ExecutionPlan:
        return ExecutionPlan(False, reason, deep, profile.tier, max_out, in_b, est_in, 0.0, chs or [], raw_b)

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
    payload_budget = max(768, input_budget - prompt_tok - 128)

    sections: list[tuple[str, list[str], int]] = []
    total_raw_bytes = 0
    for fpath, lslice in context_items:
        try:
            label, lines, rbytes = format_line_numbered_block(fpath, repo_root=repo_root, line_slice=lslice)
        except ValueError as exc:
            if "[FILE_TOO_LARGE]" in str(exc):
                return _reject(str(exc), max_out=max_out, in_b=input_budget)
            raise
        sections.append((label, lines, rbytes))
        total_raw_bytes += rbytes

    if include_git_diff and repo_root is not None:
        diff_txt = precomputed_diff if precomputed_diff is not None else capture_git_diff(repo_root, tier=profile.tier)
        if diff_txt.strip():
            diff_secs = format_diff_with_real_lines(diff_txt)
            if diff_secs:
                for ds in diff_secs:
                    sections.append(ds)
                    total_raw_bytes += ds[2]
            else:
                d_lines = [f"{i}: {ln}" for i, ln in enumerate(diff_txt.splitlines(), start=1)]
                d_bytes = len(diff_txt.encode("utf-8", errors="ignore"))
                sections.append(("working_tree.patch", [f"=== FILE: working_tree.patch (lines 1-{len(d_lines)}) ===", *d_lines], d_bytes))
                total_raw_bytes += d_bytes

    full_text = "\n\n".join("\n".join(lines) for _, lines, _ in sections)
    fit_bpt = max(2.4, min(3.4, float(getattr(profile, "bytes_per_token", 3.1) or 3.1) * 0.90))
    est_in_tok = prompt_tok + estimate_tokens(full_text, code_heavy=True, bytes_per_token=fit_bpt)
    base_cap = compute_effective_chunk_cap(
        profile, input_budget=payload_budget, deep=deep, multi_slot=(multi_slot and not single_shot),
        single_shot=single_shot, max_output_tokens=max_out,
    )
    will_split = est_in_tok > base_cap and bool(sections)
    eff_cap = compute_effective_chunk_cap(
        profile, input_budget=payload_budget, deep=deep,
        multi_slot=(not single_shot and (multi_slot or (will_split and get_effective_slots(profile, deep=deep) > 1))),
        single_shot=single_shot, max_output_tokens=max_out,
    )

    chunks: list[ContextChunk] = []
    if not will_split:
        all_slices = [f"{lbl}#L1-L{max(1, len(lns) - 1)}" for lbl, lns, _ in sections]
        chunks.append(ContextChunk(1, 1, full_text, est_in_tok, total_raw_bytes, all_slices))
    else:
        chunk_tok_cap = max(768, min(int(payload_budget * 0.85), eff_cap) if deep else eff_cap)
        cur_blocks, cur_slices, cur_tok, cur_bytes = [], [], 0, 0

        def _flush() -> None:
            nonlocal cur_blocks, cur_slices, cur_tok, cur_bytes
            if not cur_blocks:
                return
            chunks.append(ContextChunk(len(chunks) + 1, 0, "\n\n".join(cur_blocks), prompt_tok + cur_tok, cur_bytes, list(cur_slices)))
            cur_blocks, cur_slices, cur_tok, cur_bytes = [], [], 0, 0

        for label, lines, rbytes in sections:
            header, body_lines = lines[0], lines[1:]
            sec_text = "\n".join(lines)
            sec_tok = estimate_tokens(sec_text, code_heavy=True, bytes_per_token=fit_bpt)
            if sec_tok <= chunk_tok_cap:
                if cur_tok + sec_tok > chunk_tok_cap and cur_blocks:
                    _flush()
                cur_blocks.append(sec_text)
                cur_slices.append(f"{label}#L1-L{max(1, len(body_lines))}")
                cur_tok, cur_bytes = cur_tok + sec_tok, cur_bytes + rbytes
                continue

            _flush()
            hdr_tok = estimate_tokens(header, code_heavy=True, bytes_per_token=fit_bpt)
            part_lines, part_tok, part_bytes, part_start = [header], hdr_tok, 0, 1
            for idx_ln, ln in enumerate(body_lines, start=1):
                ln_tok = estimate_tokens(ln + "\n", code_heavy=True, bytes_per_token=fit_bpt)
                if part_tok + ln_tok > chunk_tok_cap and len(part_lines) > 1:
                    cur_blocks.append("\n".join(part_lines))
                    cur_slices.append(f"{label}#L{part_start}-L{idx_ln - 1}")
                    cur_tok, cur_bytes = cur_tok + part_tok, cur_bytes + part_bytes
                    _flush()
                    part_lines, part_tok, part_bytes, part_start = [header], hdr_tok, 0, idx_ln
                part_lines.append(ln)
                part_tok += ln_tok
                part_bytes += len(ln.encode("utf-8", errors="ignore")) + 1
            if len(part_lines) > 1:
                cur_blocks.append("\n".join(part_lines))
                cur_slices.append(f"{label}#L{part_start}-L{max(part_start, len(body_lines))}")
                cur_tok, cur_bytes = cur_tok + part_tok, cur_bytes + part_bytes
                _flush()
        _flush()
        for c in chunks:
            c.total_chunks = len(chunks)

    if len(chunks) > 32:
        return _reject(f"Payload requires {len(chunks)} chunks (sanity cap=32). Narrow `files` or pass #L slices.", max_out=max_out, in_b=input_budget, est_in=est_in_tok, chs=chunks, raw_b=total_raw_bytes)
    est_out = min(max_out, 2400 if deep else 500)
    conc = 1 if deep else max(1, min(get_effective_slots(profile, deep=deep), len(chunks)))
    predicted_eta = round((sum(c.est_tokens for c in chunks) / max(50.0, profile.pp_tok_s)) + ((est_out * len(chunks)) / max(5.0, profile.tg_tok_s)) / (1.0 + 0.5 * (conc - 1)) + 0.5, 2)
    return ExecutionPlan(True, None, deep, profile.tier, max_out, input_budget, est_in_tok, predicted_eta, chunks, total_raw_bytes)
