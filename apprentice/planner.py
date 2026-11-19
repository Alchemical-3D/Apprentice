"""Dynamic %-of-context planning, line-numbered slicing, and Tier S/M/L guardrails.

Every budget (max_output_tokens, single-shot input ceiling, chunk size) is
computed dynamically from the active model's discovered `context_length` and
rolling EMA speed — zero hardcoded single-model constants.
"""
from __future__ import annotations

import math
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .backends import ModelProfile
from .safety import is_path_within, safe_subprocess_cwd

CODE_EXTENSIONS = frozenset(
    {".py", ".js", ".ts", ".tsx", ".c", ".cpp", ".h", ".rs", ".go", ".sh", ".json", ".yaml", ".yml", ".toml", ".cfg"}
)

SOFT_ETA_STANDARD_S = 45.0
SOFT_ETA_DEEP_S = 150.0


@dataclass
class ContextChunk:
    """One line-numbered, bounded text payload ready for a single inference call."""

    chunk_index: int
    total_chunks: int
    text: str
    est_tokens: int
    raw_bytes: int
    files_included: list[str]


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
    soft_eta_s: float
    chunks: list[ContextChunk]
    raw_input_bytes: int


def estimate_tokens(text: str, *, code_heavy: bool = False) -> int:
    """Fast token estimate calibrated for prose (~3.6 B/tok) vs code (~3.0 B/tok)."""
    if not text:
        return 0
    b_per_tok = 3.0 if code_heavy else 3.6
    return max(1, math.ceil(len(text.encode("utf-8", errors="ignore")) / b_per_tok))


def compute_context_budgets(
    profile: ModelProfile,
    *,
    deep: bool,
    system_prompt_tokens: int = 320,
) -> tuple[int, int, int]:
    """Compute (max_output_tokens, single_shot_input_budget, safety_margin) from live ctx."""
    live_ctx = max(2048, int(profile.context_length))
    safety_margin = max(512, int(live_ctx * 0.10))

    if deep:
        max_out = min(8192, max(2048, int(live_ctx * 0.22)))
    else:
        max_out = min(3072, max(512, int(live_ctx * 0.18)))

    input_budget = max(1024, live_ctx - max_out - safety_margin - system_prompt_tokens)
    return max_out, input_budget, safety_margin


def format_line_numbered_block(
    path: Path,
    *,
    repo_root: Path | None = None,
    line_slice: tuple[int, int] | None = None,
) -> tuple[str, list[str], int, bool]:
    """Read a file (or #L slice) with explicit `N: <line>` prefixes for exact grounding."""
    raw_text = path.read_text(encoding="utf-8", errors="replace")
    all_lines = raw_text.splitlines()
    total = len(all_lines)
    if line_slice is not None:
        s_line = max(1, line_slice[0])
        e_line = min(total, line_slice[1]) if total > 0 else s_line
    else:
        s_line = 1
        e_line = total

    rel_label = (
        path.relative_to(repo_root.resolve(strict=False)).as_posix()
        if (repo_root is not None and is_path_within(path, repo_root))
        else path.name
    )
    selected = all_lines[s_line - 1 : e_line] if total > 0 else []
    numbered = [f"{idx}: {ln}" for idx, ln in enumerate(selected, start=s_line)]
    header = f"=== FILE: {rel_label} (lines {s_line}-{max(s_line, e_line)} of {total}) ==="
    block = header + "\n" + "\n".join(numbered)
    raw_bytes = len("\n".join(selected).encode("utf-8", errors="ignore"))
    is_code = path.suffix.lower() in CODE_EXTENSIONS
    return rel_label, [header, *numbered], raw_bytes, is_code


def capture_git_diff(repo_root: Path, *, max_bytes: int = 120_000) -> str:
    """Capture staged + unstaged git diff for a repository safely."""
    if not (repo_root / ".git").exists():
        return ""
    try:
        proc = subprocess.run(
            ["git", "--no-optional-locks", "-C", str(repo_root), "diff", "HEAD"],
            cwd=safe_subprocess_cwd(repo_root),
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        diff = proc.stdout if proc.returncode == 0 else ""
        if not diff:
            # Handle unborn HEAD (initial repo before first commit)
            p2 = subprocess.run(
                ["git", "--no-optional-locks", "-C", str(repo_root), "diff"],
                cwd=safe_subprocess_cwd(repo_root),
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            diff = p2.stdout if p2.returncode == 0 else ""
    except Exception:
        return ""

    raw = diff.encode("utf-8", errors="replace")
    if len(raw) > max_bytes:
        trimmed = raw[:max_bytes].decode("utf-8", errors="ignore")
        return trimmed + f"\n... [diff truncated at {max_bytes} bytes]"
    return diff


def build_execution_plan(
    profile: ModelProfile,
    *,
    prompt: str,
    context_items: list[tuple[Path, tuple[int, int] | None]],
    repo_root: Path | None = None,
    include_git_diff: bool = False,
    deep: bool = False,
    system_prompt_tokens: int = 320,
) -> ExecutionPlan:
    """Build a dynamically sized, Tier-governed execution plan with optional chunking."""
    if deep and not profile.allow_deep:
        return ExecutionPlan(
            allowed=False,
            handoff_reason=(
                f"Active model '{profile.model_id}' is Tier {profile.tier} "
                f"(ctx={profile.context_length}). Deep cross-file reasoning is disabled on "
                "Tier S compact models; handle natively on cloud or re-run with deep=False."
            ),
            deep=True,
            tier=profile.tier,
            max_output_tokens=0,
            single_shot_input_budget=0,
            est_input_tokens=0,
            predicted_eta_s=0.0,
            soft_eta_s=SOFT_ETA_DEEP_S,
            chunks=[],
            raw_input_bytes=0,
        )

    max_out, input_budget, _margin = compute_context_budgets(
        profile, deep=deep, system_prompt_tokens=system_prompt_tokens
    )
    prompt_tok = estimate_tokens(prompt)
    payload_budget = max(768, input_budget - prompt_tok - 128)

    sections: list[tuple[str, list[str], int, bool]] = []
    total_raw_bytes = 0
    any_code = False

    for fpath, lslice in context_items:
        label, lines, rbytes, is_code = format_line_numbered_block(
            fpath, repo_root=repo_root, line_slice=lslice
        )
        sections.append((label, lines, rbytes, is_code))
        total_raw_bytes += rbytes
        any_code = any_code or is_code

    if include_git_diff and repo_root is not None:
        diff_txt = capture_git_diff(repo_root)
        if diff_txt.strip():
            diff_lines = [
                f"{idx}: {ln}" for idx, ln in enumerate(diff_txt.splitlines(), start=1)
            ]
            d_header = f"=== FILE: working_tree.patch (lines 1-{len(diff_lines)}) ==="
            d_bytes = len(diff_txt.encode("utf-8", errors="ignore"))
            sections.append(("working_tree.patch", [d_header, *diff_lines], d_bytes, True))
            total_raw_bytes += d_bytes
            any_code = True

    full_text = "\n\n".join("\n".join(lines) for _, lines, _, _ in sections)
    est_in_tok = prompt_tok + estimate_tokens(full_text, code_heavy=any_code)

    chunks: list[ContextChunk] = []
    if est_in_tok <= input_budget or not sections:
        chunks.append(
            ContextChunk(
                chunk_index=1,
                total_chunks=1,
                text=full_text,
                est_tokens=est_in_tok,
                raw_bytes=total_raw_bytes,
                files_included=[lbl for lbl, _, _, _ in sections],
            )
        )
    else:
        # Line-preserving chunk packing capped at 65% of live payload budget
        chunk_tok_cap = max(768, int(payload_budget * 0.65))
        cur_blocks: list[str] = []
        cur_files: list[str] = []
        cur_tok = 0
        cur_bytes = 0

        def _flush() -> None:
            nonlocal cur_blocks, cur_files, cur_tok, cur_bytes
            if not cur_blocks:
                return
            chunks.append(
                ContextChunk(
                    chunk_index=len(chunks) + 1,
                    total_chunks=0,
                    text="\n\n".join(cur_blocks),
                    est_tokens=prompt_tok + cur_tok,
                    raw_bytes=cur_bytes,
                    files_included=list(dict.fromkeys(cur_files)),
                )
            )
            cur_blocks, cur_files, cur_tok, cur_bytes = [], [], 0, 0

        for label, lines, rbytes, is_code in sections:
            header = lines[0]
            body_lines = lines[1:]
            sec_text = "\n".join(lines)
            sec_tok = estimate_tokens(sec_text, code_heavy=is_code)

            if sec_tok <= chunk_tok_cap:
                if cur_tok + sec_tok > chunk_tok_cap and cur_blocks:
                    _flush()
                cur_blocks.append(sec_text)
                cur_files.append(label)
                cur_tok += sec_tok
                cur_bytes += rbytes
                continue

            # Split large individual file strictly on line boundaries preserving header
            _flush()
            part_lines: list[str] = [header]
            part_tok = estimate_tokens(header, code_heavy=is_code)
            part_bytes = 0
            for ln in body_lines:
                ln_tok = estimate_tokens(ln + "\n", code_heavy=is_code)
                if part_tok + ln_tok > chunk_tok_cap and len(part_lines) > 1:
                    cur_blocks.append("\n".join(part_lines))
                    cur_files.append(label)
                    cur_tok += part_tok
                    cur_bytes += part_bytes
                    _flush()
                    part_lines = [header]
                    part_tok = estimate_tokens(header, code_heavy=is_code)
                    part_bytes = 0
                part_lines.append(ln)
                part_tok += ln_tok
                part_bytes += len(ln.encode("utf-8", errors="ignore")) + 1
            if len(part_lines) > 1:
                cur_blocks.append("\n".join(part_lines))
                cur_files.append(label)
                cur_tok += part_tok
                cur_bytes += part_bytes
                _flush()
        _flush()

        for c in chunks:
            c.total_chunks = len(chunks)

    # Tier S hard cap against excessive multi-chunk fan-out
    max_chunks = 4 if profile.tier == "S" else (8 if profile.tier == "M" else 12)
    if len(chunks) > max_chunks:
        return ExecutionPlan(
            allowed=False,
            handoff_reason=(
                f"Payload requires {len(chunks)} chunks on Tier {profile.tier} "
                f"(cap={max_chunks} at ctx={profile.context_length}). Narrow `files` or pass #L slices."
            ),
            deep=deep,
            tier=profile.tier,
            max_output_tokens=max_out,
            single_shot_input_budget=input_budget,
            est_input_tokens=est_in_tok,
            predicted_eta_s=0.0,
            soft_eta_s=SOFT_ETA_DEEP_S if deep else SOFT_ETA_STANDARD_S,
            chunks=chunks,
            raw_input_bytes=total_raw_bytes,
        )

    # Simple, transparent ETA from rolling EMA speeds
    est_out_per_chunk = min(max_out, 2400 if deep else 450)
    total_prefill = sum(c.est_tokens for c in chunks) / max(50.0, profile.pp_tok_s)
    total_decode = (est_out_per_chunk * len(chunks)) / max(5.0, profile.tg_tok_s)
    # Account for parallel slots across chunks when not deep
    waves = math.ceil(len(chunks) / (1 if deep else max(1, profile.max_slots)))
    wave_scale = waves / max(1, len(chunks))
    predicted_eta = round((total_prefill + total_decode) * wave_scale + 0.5, 2)
    soft_eta = SOFT_ETA_DEEP_S if deep else SOFT_ETA_STANDARD_S

    return ExecutionPlan(
        allowed=True,
        handoff_reason=None,
        deep=deep,
        tier=profile.tier,
        max_output_tokens=max_out,
        single_shot_input_budget=input_budget,
        est_input_tokens=est_in_tok,
        predicted_eta_s=predicted_eta,
        soft_eta_s=soft_eta,
        chunks=chunks,
        raw_input_bytes=total_raw_bytes,
    )
