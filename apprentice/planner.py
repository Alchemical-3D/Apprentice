"""Dynamic %-of-context planning, line-numbered slicing, and Tier S/M/L guardrails.

Every budget (max_output_tokens, single-shot input ceiling, chunk size) is
computed dynamically from the active model's discovered `context_length` and
rolling EMA speed — zero hardcoded single-model constants.
"""
from __future__ import annotations

import ast
import math
import re
import subprocess
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .backends import ModelProfile, ctx_safety_margin, get_effective_slots, unified_slot_cap
from .safety import env_int, inspect_path_security, is_path_within, load_forbidden_segments, safe_subprocess_cwd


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
    """Calibrated token estimate (optional EMA bytes_per_token; default ~2.8 B/tok fit, ~3.4 B/tok prose)."""
    if not text:
        return 0
    b_per_tok = float(bytes_per_token) if (bytes_per_token and bytes_per_token > 0) else (2.75 if code_heavy else 3.4)
    return max(1, math.ceil(len(text.encode("utf-8", errors="ignore")) / b_per_tok))


LOG_EXTENSIONS = frozenset({".log", ".jsonl", ".out", ".trace", ".err"})
OUTLINE_EXTENSIONS = frozenset({".py", ".md", ".json", ".cfg", ".ini", ".toml", ".js", ".ts", ".tsx", ".rs", ".go", ".sh"})
_GENERIC_SYM_RE = re.compile(
    r"^\s*(?:export\s+)?(?:async\s+)?(?:def|class|function|fn|func|struct|impl|interface|type)\s+([A-Za-z_][A-Za-z0-9_]*)"
)
_MD_HDR_RE = re.compile(r"^(#{1,3})\s+(.+?)\s*$")
_INI_SEC_RE = re.compile(r"^\[([^\]]+)\]\s*$")
_LOG_FLAG_RE = re.compile(
    r'(?i)(?:"(?:error|partial|timeout|needs_review|fail(?:ed)?)"'
    r'|[A-Za-z_]*(?:Error|Exception)\b|\b(?:fail(?:ed|ure)?|traceback|fatal|critical|panic|warn(?:ing)?|violation(?:s)?)\b)'
)
_LOG_CTX_TRIG_RE = re.compile(r"(?i)(?:traceback\b|\bFAIL\b|[A-Za-z_]*(?:Error|Exception):)")
_LOG_STEP_RE = re.compile(r"^\s*(?:\[STEP\b|CI FINAL STATUS|SUMMARY:|={6,}\s*$)")
_LOG_TS_RE = re.compile(r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}[^\s\"']*")
_LOG_HEX_RE = re.compile(r"[0-9a-f]{8,}", re.IGNORECASE)
_LOG_NUM_RE = re.compile(r"\b\d+(?:\.\d+)?(?=\b|[a-zA-Z%])")
_INDEXED_OUTLINE_RE = re.compile(
    r"^L(\d+)(?:-(\d+))?:\s*((?:(?:def|class|function|fn|func|struct|impl|interface|type)\s+)|\[|)"
    r"([A-Za-z_][A-Za-z0-9_]{2,}[A-Za-z_])(\d+)(?:\(|:(?:\s|$)|\]$|\s*—|\s*$)"
)


def _collapse_indexed_runs(items: list[str], min_run: int = 4) -> list[str]:
    """Collapse >=min_run consecutive indexed symbol families into one exact line-range anchor."""
    out: list[str] = []
    run: list[tuple[str, int, int, str, str, str]] = []

    def _flush() -> None:
        if len(run) >= min_run:
            first, last = run[0], run[-1]
            rng = f"L{first[1]}-{last[2]}" if last[2] > first[1] else f"L{first[1]}"
            sfx = "]" if first[3] == "[" else ""
            out.append(f"{rng}: {first[3]}{first[4]}{first[5]}..{last[5]}{sfx} ({len(run)} similar)")
        else:
            out.extend(r[0] for r in run)
        run.clear()

    for ln in items:
        m = _INDEXED_OUTLINE_RE.match(ln)
        if m and ((m.group(3) == "[") == ln.endswith("]")):
            entry = (ln, int(m.group(1)), int(m.group(2) or m.group(1)), m.group(3), m.group(4), m.group(5))
            if run and (run[0][3], run[0][4]) == (entry[3], entry[4]):
                run.append(entry)
                continue
            _flush()
            run.append(entry)
            continue
        _flush()
        out.append(ln)
    _flush()
    return out


def _rel_label(path: Path, repo_root: Path | None) -> str:
    if repo_root is not None and is_path_within(path, repo_root):
        return path.resolve(strict=False).relative_to(repo_root.resolve(strict=False)).as_posix()
    return path.name


def build_code_outline(path: Path, repo_root: Path | None = None, *, include_doc: bool = True) -> dict[str, Any]:
    """Pure-Python (<2ms, 0 GPU) structural symbol/heading map with exact line ranges."""
    rel = _rel_label(path, repo_root)
    st_size = path.stat().st_size
    if st_size > MAX_FILE_READ_BYTES:
        raise ValueError(f"[FILE_TOO_LARGE] {rel} ({st_size:,} bytes > {MAX_FILE_READ_BYTES:,} limit).")
    raw = path.read_text(encoding="utf-8", errors="replace")
    lines = raw.splitlines()
    raw_bytes = len(raw.encode("utf-8", errors="ignore"))
    out: list[str] = []
    suf = path.suffix.lower()

    if suf == ".py":
        try:
            tree = ast.parse(raw, filename=rel)
            for node in tree.body:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    args = [a.arg for a in node.args.args[:5]]
                    doc = (ast.get_docstring(node) or "").splitlines() if include_doc else []
                    d_sfx = f" — {doc[0][:60]}" if doc and doc[0].strip() else ""
                    out.append(f"L{node.lineno}-{node.end_lineno}: def {node.name}({', '.join(args)}){d_sfx}")
                elif isinstance(node, ast.ClassDef):
                    ms = [f"{m.name}(L{m.lineno}-{m.end_lineno})" for m in node.body if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))]
                    m_sfx = f": {', '.join(ms[:10])}" + (f" (+{len(ms)-10})" if len(ms) > 10 else "") if ms else ""
                    out.append(f"L{node.lineno}-{node.end_lineno}: class {node.name}{m_sfx}")
                elif isinstance(node, ast.Assign):
                    for t in node.targets:
                        if isinstance(t, ast.Name) and t.id.isupper() and len(t.id) >= 3:
                            out.append(f"L{node.lineno}: {t.id}")
        except SyntaxError as exc:
            out.append(f"L{exc.lineno or 1}: [SyntaxError] {exc.msg}")
    elif suf == ".json":
        import json as _json
        try:
            obj = _json.loads(raw)
        except _json.JSONDecodeError as exc:
            out.append(f"L{exc.lineno or 1}: [JSONError] {exc.msg}")
            obj = None
        if isinstance(obj, dict):
            key_ln = {}
            for idx, ln in enumerate(lines, start=1):
                if (m_k := re.match(r'^\s{1,4}"([^"]+)"\s*:', ln)) and m_k.group(1) not in key_ln:
                    key_ln[m_k.group(1)] = idx
            for k, v in obj.items():
                ln_no = key_ln.get(k, 1)
                if isinstance(v, dict):
                    ks = list(v.keys())
                    sub = f", item_keys={list(v[ks[0]].keys())[:10]}" if (ks and isinstance(v[ks[0]], dict)) else ""
                    out.append(f'L{ln_no}: "{k}": object({len(v)} keys, sample={ks[:4]}{sub})')
                elif isinstance(v, list):
                    sub = f", item_keys={list(v[0].keys())[:10]}" if (v and isinstance(v[0], dict)) else ""
                    out.append(f'L{ln_no}: "{k}": array({len(v)}{sub})')
                else:
                    out.append(f'L{ln_no}: "{k}": {type(v).__name__}={str(v)[:60]!r}')
        elif isinstance(obj, list):
            sub = f", item_keys={list(obj[0].keys())[:10]}" if (obj and isinstance(obj[0], dict)) else ""
            out.append(f"L1: root=array({len(obj)}{sub})")
    else:
        for idx, ln in enumerate(lines, start=1):
            if suf == ".md":
                if (m_h := _MD_HDR_RE.match(ln)):
                    out.append(f"L{idx}: {m_h.group(1)} {m_h.group(2)[:70]}")
            elif suf in {".cfg", ".ini", ".toml"}:
                if (m_i := _INI_SEC_RE.match(ln.strip())):
                    out.append(f"L{idx}: [{m_i.group(1)}]")
            elif _GENERIC_SYM_RE.match(ln):
                out.append(f"L{idx}: {ln.strip()[:80]}")

    raw_cnt = len(out)
    out = _collapse_indexed_runs(out)
    cnt_lbl = f"{raw_cnt} symbols ({len(out)} groups)" if len(out) < raw_cnt else f"{len(out)} symbol/section anchors"
    return {
        "file": rel, "lines": len(lines), "raw_bytes": raw_bytes, "items": out[:48], "more": max(0, len(out) - 48),
        "summary": f"CPU outline of {rel} ({len(lines)}L, {raw_bytes:,}B): {cnt_lbl}.",
    }


def sieve_log_text(path: Path, repo_root: Path | None = None, *, max_lines: int = 44) -> dict[str, Any]:
    """Pure-Python (<5ms, 0 GPU) streaming log/JSONL deduplicator & high-recall error/traceback extractor."""
    rel, st_size, tail_cap = _rel_label(path, repo_root), path.stat().st_size, 256 * 1024
    truncated, line_offset, loc_pfx = st_size > tail_cap, 0, "L"
    with path.open("rb") as fh:
        if truncated:
            fh.seek(st_size - tail_cap)
            fh.readline()
            tail_start = fh.tell()
            if st_size <= 32 * 1024 * 1024:
                fh.seek(0)
                rem = tail_start
                while rem > 0 and (chunk := fh.read(min(65536, rem))):
                    line_offset += chunk.count(b"\n")
                    rem -= len(chunk)
            else:
                loc_pfx = "tail+L"
            fh.seek(tail_start)
        raw_bytes_read = fh.read()
    lines = raw_bytes_read.decode("utf-8", errors="replace").splitlines()
    flagged, steps, shapes, samples = [], [], Counter(), {}
    ctx_left = 0
    for idx, ln in enumerate(lines, start=1):
        s = ln.strip()
        if not s:
            ctx_left = 0
            continue
        lbl_l = f"{loc_pfx}{line_offset + idx}"
        is_flag = bool(_LOG_FLAG_RE.search(s))
        if is_flag:
            if len(flagged) < max_lines:
                flagged.append(f"{lbl_l}: {s[:220]}")
            if _LOG_CTX_TRIG_RE.search(s):
                ctx_left = 6
        elif ctx_left > 0:
            if len(flagged) < max_lines:
                flagged.append(f"{lbl_l}: {s[:220]}")
            ctx_left -= 1
        elif _LOG_STEP_RE.match(s) and not s.startswith("======") and len(steps) < 16:
            steps.append(f"{lbl_l}: {s[:160]}")
        sig = _LOG_NUM_RE.sub("<N>", _LOG_HEX_RE.sub("<HEX>", _LOG_TS_RE.sub("<TS>", s)))
        shapes[sig] += 1
        if sig not in samples:
            samples[sig] = f"{lbl_l}: {s[:120]}"
    top_shapes = [f"[x{cnt}] {samples[sig]}" for sig, cnt in shapes.most_common(6)]
    step_room = max(0, max_lines - min(len(flagged), max(16, max_lines - 14)) - len(top_shapes))
    items = flagged[: max(16, max_lines - len(top_shapes) - min(len(steps), step_room))] + steps[:step_room] + top_shapes
    return {
        "file": rel, "lines": len(lines), "raw_bytes": st_size, "tail_only": truncated,
        "flagged_lines": len(flagged), "unique_shapes": len(shapes), "items": items[:max_lines],
        "summary": (
            f"CPU log sieve of {rel} ({st_size:,}B, {len(lines)}L{' tail' if truncated else ''}): "
            f"{len(flagged)} error/warn lines, {len(shapes)} unique shapes."
        ),
    }


def extract_surgical_hunk(path: Path, start_line: int, end_line: int, *, max_lines: int = 30) -> str:
    """Deterministically stream verbatim `N: <line>` snippet (<=max_lines) for zero-zoom return."""
    if start_line < 1 or end_line < start_line or (end_line - start_line + 1) > max_lines:
        return ""
    out: list[str] = []
    try:
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            for idx, ln in enumerate(fh, start=1):
                if idx > end_line:
                    break
                if idx >= start_line:
                    out.append(f"{idx}: {ln.rstrip(chr(10)).rstrip(chr(13))}")
    except OSError:
        return ""
    return "\n".join(out) if len(out) == (end_line - start_line + 1) else ""


def compute_context_budgets(
    profile: ModelProfile,
    *,
    deep: bool,
    system_prompt_tokens: int = 320,
) -> tuple[int, int, int]:
    """Compute (max_output_tokens, single_shot_input_budget, safety_margin) from live ctx."""
    live_ctx = max(2048, int(profile.context_length))
    safety_margin = ctx_safety_margin(live_ctx)
    if deep:
        max_out = min(8192, max(2048, int(live_ctx * 0.22)))
    else:
        floor = 512 if live_ctx < 8192 else 1024
        max_out = min(2048, max(floor, int(live_ctx * 0.18)))
    input_budget = max(1024, live_ctx - max_out - safety_margin - system_prompt_tokens)
    return max_out, input_budget, safety_margin


def compute_effective_chunk_cap(
    profile: ModelProfile,
    *,
    input_budget: int,
    deep: bool,
    multi_slot: bool = False,
    single_shot: bool = False,
    max_output_tokens: int | None = None,
    now: float | None = None,
) -> int:
    """Scale-invariant 2-Law chunk cap: min(Memory/KV Law, Prefill-Time Law, Reactive Timeout Guard)."""
    if deep:
        return input_budget

    ts = now if now is not None else time.time()
    tc_at = float(profile.timeout_ceiling_at or 0.0)
    active_ceil = (
        profile.timeout_ceiling
        if (profile.timeout_ceiling > 0 and (ts - tc_at) < 900.0)
        else 0
    )

    if single_shot:
        # Law 2 (single-slot 30s prefill ceiling) bounded by Law 1 (input_budget) and active timeout guard
        time_cap = max(2048, int(profile.pp_tok_s * 30.0))
        cap = min(input_budget, time_cap)
        if active_ceil:
            cap = min(cap, active_ceil)
        return max(min(2048, input_budget), cap)

    eff_slots = max(1, get_effective_slots(profile, deep=False, now=ts))
    kv_unified = bool(getattr(profile, "kv_is_unified", True))

    # Law 1 (Memory / KV): full input_budget when 1-slot or non-unified KV; exact per-slot share on unified KV
    mem_cap = input_budget
    if multi_slot and kv_unified and eff_slots > 1:
        max_out, std_in_b, _margin = compute_context_budgets(profile, deep=False)
        eff_out = min(max_out, int(max_output_tokens)) if (max_output_tokens and max_output_tokens > 0) else max_out
        prompt_extra = max(0, std_in_b + (max_out - eff_out) - input_budget)
        mem_cap = min(input_budget, unified_slot_cap(profile.context_length, eff_slots, eff_out, 320 + prompt_extra))

    # Law 2 (Time / Compute): smooth across all contexts (shared compute divides pp_tok_s across concurrent slots)
    slot_div = (1.0 + 0.5 * (eff_slots - 1)) if (multi_slot and eff_slots > 1) else 1.0
    time_cap = max(2048, int((profile.pp_tok_s / slot_div) * 20.0))

    # Law 3 (Reactive Fault Guard): downward-only safe_chunk_tokens / active timeout_ceiling
    cap = min(mem_cap, time_cap)
    if profile.safe_chunk_tokens > 0:
        cap = min(cap, int(profile.safe_chunk_tokens / slot_div) if (multi_slot and eff_slots > 1) else profile.safe_chunk_tokens)
    if active_ceil:
        cap = min(cap, active_ceil)
    min_floor = min(2048, mem_cap)
    return max(min_floor, min(mem_cap, cap))


MAX_FILE_READ_BYTES = env_int("APPRENTICE_MAX_FILE_BYTES", 4 * 1024 * 1024, minimum=65536)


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
    # tier: (untracked_file_bytes, untracked_total_bytes, git_diff_max_bytes)
    "S": (16_384, 49_152, 65_536),
    "M": (32_768, 131_072, 163_840),
    "L": (65_536, 262_144, 327_680),
}


def discover_untracked_files(
    repo_root: Path,
    *,
    max_files: int = 16,
    max_file_bytes: int | None = None,
    max_total_bytes: int | None = None,
    tier: str | None = None,
) -> tuple[list[Path], list[str]]:
    """Return tier-scaled, size-capped untracked repo files for review critic plus any skipped relative paths."""
    tb = _TIER_REVIEW_BUDGETS.get((tier or "").upper())
    eff_file_b = max_file_bytes if max_file_bytes is not None else (tb[0] if tb else 16_384)
    eff_total_b = max_total_bytes if max_total_bytes is not None else (tb[1] if tb else 65_536)
    lines = _git_porcelain_lines(repo_root)
    if not lines:
        return [], []
    forbid = load_forbidden_segments(repo_root)
    included, skipped, tot_b = [], [], 0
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
            included.append(p)
            tot_b += sz
        else:
            skipped.append(rel)
    return included, skipped


def discover_changed_files(repo_root: Path, *, max_files: int = 64) -> list[Path]:
    """Discover staged, modified, and untracked repo files safely (works on unborn HEAD)."""
    lines = _git_porcelain_lines(repo_root)
    if not lines:
        return []
    forbid = load_forbidden_segments(repo_root)
    out: list[Path] = []
    for ln in lines:
        if len(ln) < 4 or "D" in ln[:2]:
            continue
        rel = ln[3:].strip()
        if " -> " in rel:
            rel = rel.split(" -> ", 1)[1].strip()
        p = (repo_root / rel.strip('"')).resolve(strict=False)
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
            proc = subprocess.run(
                ["git", "--no-optional-locks", "-C", str(repo_root), *git_args],
                cwd=safe_subprocess_cwd(repo_root), capture_output=True, text=True, timeout=10, check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                diff = proc.stdout
                break
        except Exception:
            continue
    if not diff:
        return ""

    forbid = load_forbidden_segments(repo_root)
    kept: list[str] = []
    cur: list[str] = []
    allowed = True
    for ln in diff.splitlines():
        if ln.startswith("diff --git "):
            if cur and allowed:
                kept.append("\n".join(cur))
            cur = [ln]
            m = re.match(r"^diff --git a/(.+?) b/(.+)$", ln)
            if m:
                cand = (repo_root / m.group(2).strip('"')).resolve(strict=False)
                allowed = is_path_within(cand, repo_root) and inspect_path_security(cand, forbidden_segments=forbid) is None
            else:
                allowed = True
        else:
            cur.append(ln)
    if cur and allowed:
        kept.append("\n".join(cur))
    filtered = "\n".join(kept)
    raw = filtered.encode("utf-8", errors="replace")
    if len(raw) > eff_max_b:
        return raw[:eff_max_b].decode("utf-8", errors="ignore") + f"\n... [diff truncated at {eff_max_b} bytes]"
    return filtered


def format_diff_with_real_lines(diff_txt: str) -> list[tuple[str, list[str], int]]:
    """Split unified diff into per-file sections using actual target line numbers (`@@ +new @@`)."""
    sections: list[tuple[str, list[str], int]] = []
    cur_file: str | None = None
    cur_lines: list[str] = []
    new_ln = 0

    def _flush() -> None:
        if cur_file and cur_lines:
            hdr = f"=== FILE: {cur_file} (git diff) ==="
            body = "\n".join(cur_lines)
            sections.append((cur_file, [hdr, *cur_lines], len(body.encode("utf-8", errors="ignore"))))

    for ln in diff_txt.splitlines():
        if ln.startswith("diff --git "):
            _flush()
            m = re.match(r"^diff --git a/(.+?) b/(.+)$", ln)
            cur_file = m.group(2).strip('"') if m else "working_tree.patch"
            cur_lines, new_ln = [], 0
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
                cur_lines.append(f"{new_ln}: {ln}")
                new_ln += 1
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
            "Deep cross-file reasoning is disabled on Tier S compact models; handle natively on cloud or re-run with deep=False."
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

    # High sanity guard only (never narrow intake with small Tier S/M byte walls!)
    if len(chunks) > 32:
        return _reject(
            f"Payload requires {len(chunks)} chunks (sanity cap=32). Narrow `files` or pass #L slices.",
            max_out=max_out, in_b=input_budget, est_in=est_in_tok, chs=chunks, raw_b=total_raw_bytes,
        )

    est_out_per_chunk = min(max_out, 2400 if deep else 500)
    total_prefill = sum(c.est_tokens for c in chunks) / max(50.0, profile.pp_tok_s)
    total_decode = (est_out_per_chunk * len(chunks)) / max(5.0, profile.tg_tok_s)
    eff_slots = get_effective_slots(profile, deep=deep)
    conc = 1 if deep else max(1, min(eff_slots, len(chunks)))
    dec_speedup = 1.0 + 0.5 * (conc - 1)
    predicted_eta = round(total_prefill + (total_decode / dec_speedup) + 0.5, 2)
    return ExecutionPlan(True, None, deep, profile.tier, max_out, input_budget, est_in_tok, predicted_eta, chunks, total_raw_bytes)
