"""Dynamic %-of-context planning, line-numbered slicing, real-line git diffs, and Tier S/M/L guardrails.

Every budget (max_output_tokens, single-shot input ceiling, chunk size) is
computed dynamically from the active model's discovered `context_length` and
rolling EMA speed — zero hardcoded single-model constants.
"""
from __future__ import annotations

import ast, math, re, subprocess, time
from dataclasses import dataclass, field
from pathlib import Path

from .backends import ModelProfile, ctx_safety_margin, get_effective_slots, unified_slot_cap
from .capabilities import TIER_PROFILES
from .extractors import MAX_FILE_READ_BYTES, _GENERIC_SYM_RE, _INI_SEC_RE, _MD_HDR_RE, _MD_TABLE_SEP_RE, _SHELL_FN_RE, _rel_label
from .grounding import redact_secrets
from .safety import detect_text_encoding, inspect_path_security, is_binary_file, is_path_within, load_forbidden_segments, safe_subprocess_cwd

__all__ = [
    "ContextChunk", "ExecutionPlan", "MAX_FILE_READ_BYTES",
    "build_execution_plan", "capture_git_diff", "compute_context_budgets",
    "compute_effective_chunk_cap", "discover_changed_files", "discover_diff_manifest", "discover_untracked_files",
    "estimate_tokens", "format_diff_with_real_lines",
    "format_line_numbered_block", "split_structural_units", "stable_fit_bpt",
]

_LINE_NUM_RE = re.compile(r"^(\d+): (.*)$")
_JSON_TOP_KEY_RE = re.compile(r'^\s{1,4}"[^"]+"\s*:')
_DIFF_HUNK_RE = re.compile(r"^# @@ ")
_PY_HDR_RE = re.compile(r"^\s*(?:async\s+)?(?:def|class)\s+[A-Za-z_]")
_BPE_ATOM_RE = re.compile(r"[A-Za-z_]{1,8}|[0-9]|[^\sA-Za-z0-9_]|\n| {2,4}")
_FILE_HDR_LINES_RE = re.compile(r"^(=== FILE: .+? )\(lines \d+-\d+ of ([^)]+)\)( ===)$")
_CODE_SUFFIXES = frozenset({".py", ".js", ".ts", ".tsx", ".jsx", ".rs", ".go", ".sh", ".bash", ".zsh", ".ps1", ".c", ".cc", ".cpp", ".h", ".hpp", ".java"})
_MD_SUFFIXES = frozenset({".md", ".mdx", ".rst"})
_CFG_SUFFIXES = frozenset({".toml", ".ini", ".cfg", ".conf"})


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
    chunk_token_cap: int = 0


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
    concurrent_chunks: bool = True, single_shot: bool = False,
    max_output_tokens: int | None = None, now: float | None = None,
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
    slot_div = (1.0 + 0.5 * (eff_slots - 1)) if (multi_slot and concurrent_chunks and eff_slots > 1) else 1.0
    cap = min(mem_cap, max(2048, int((profile.pp_tok_s / slot_div) * 20.0)))
    if profile.safe_chunk_tokens > 0:
        cap = min(cap, int(profile.safe_chunk_tokens / slot_div) if (slot_div > 1.0) else profile.safe_chunk_tokens)
    if active_ceil:
        cap = min(cap, active_ceil)
    return max(min(2048, mem_cap), min(mem_cap, cap))


def format_line_numbered_block(
    path: Path, *, repo_root: Path | None = None, line_slice: tuple[int, int] | None = None, max_file_bytes: int | None = None,
) -> tuple[str, list[str], int]:
    """Read a text file (or #L slice) with `N: <line>` prefixes and per-line secret redaction."""
    cap_bytes = max_file_bytes if max_file_bytes is not None else MAX_FILE_READ_BYTES
    rel_label = _rel_label(path, repo_root)
    enc = detect_text_encoding(path)
    if enc is None:
        raise ValueError(f"[BINARY_FILE] {rel_label} is binary and cannot be sent to the local model.")
    st_size = path.stat().st_size
    if line_slice is None and st_size > cap_bytes:
        raise ValueError(f"[FILE_TOO_LARGE] {rel_label} is {st_size:,} bytes (limit {cap_bytes:,} bytes); pass #L slices.")

    if line_slice is not None and st_size > cap_bytes:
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
        all_lines = path.read_text(encoding=enc, errors="replace").splitlines()
        total = len(all_lines)
        s_line = max(1, line_slice[0]) if line_slice is not None else 1
        e_eff = (min(total, line_slice[1]) if total > 0 else s_line) if line_slice is not None else total
        selected = all_lines[s_line - 1 : e_eff] if total > 0 else []
        tot_lbl = str(total)

    redacted = [redact_secrets(ln) for ln in selected]
    numbered = [f"{idx}: {ln}" for idx, ln in enumerate(redacted, start=s_line)]
    header = f"=== FILE: {rel_label} (lines {s_line}-{max(s_line, e_eff)} of {tot_lbl}) ==="
    return rel_label, [header, *numbered], len("\n".join(redacted).encode("utf-8", errors="ignore"))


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
    t: (s.review_untracked_file_bytes, s.review_untracked_total_bytes, s.review_diff_bytes)
    for t, s in TIER_PROFILES.items()
    if t != "0-GPU"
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
        if not p.is_file() or not is_path_within(p, repo_root) or inspect_path_security(p, forbidden_segments=forbid) is not None or is_binary_file(p):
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
        if p.is_file() and is_path_within(p, repo_root) and inspect_path_security(p, forbidden_segments=forbid) is None and not is_binary_file(p):
            out.append(p)
            if len(out) >= max_files:
                break
    return out


def discover_diff_manifest(
    repo_root: Path, *, paths: list[Path] | None = None,
) -> list[dict[str, Any]]:
    """Fast (<3 ms) NUL-safe `git diff -z --numstat --no-renames` manifest with line counts, binary & existence flags."""
    if not (repo_root / ".git").exists():
        return []
    forbid = load_forbidden_segments(repo_root)
    r_res = repo_root.resolve(strict=False)
    path_args: list[str] = []
    if paths:
        rels: list[str] = []
        for p in paths:
            p_res = p.resolve(strict=False)
            if is_path_within(p_res, r_res) and inspect_path_security(p_res, forbidden_segments=forbid) is None:
                rels.append(p_res.relative_to(r_res).as_posix())
        if not rels:
            return []
        path_args = ["--", *rels]
    raw = ""
    for git_args in (
        ["diff", "HEAD", "-z", "--numstat", "--no-renames", *path_args],
        ["diff", "--cached", "-z", "--numstat", "--no-renames", *path_args],
        ["diff", "-z", "--numstat", "--no-renames", *path_args],
    ):
        try:
            proc = subprocess.run(
                ["git", "--no-optional-locks", "-C", str(repo_root), *git_args],
                cwd=safe_subprocess_cwd(repo_root), capture_output=True, text=True, timeout=10, check=False,
            )
            if proc.returncode == 0 and proc.stdout:
                raw = proc.stdout
                break
        except Exception:
            continue
    if not raw:
        return []
    out: list[dict[str, Any]] = []
    for rec in raw.split("\0"):
        if not rec or "\t" not in rec:
            continue
        parts = rec.split("\t", 2)
        if len(parts) != 3:
            continue
        add_s, del_s, rel = parts[0].strip(), parts[1].strip(), parts[2].strip()
        if not rel:
            continue
        cand = (repo_root / rel).resolve(strict=False)
        if not is_path_within(cand, r_res) or inspect_path_security(cand, forbidden_segments=forbid) is not None:
            continue
        is_bin = (add_s == "-" or del_s == "-")
        chg_lines = 0 if is_bin else ((int(add_s) if add_s.isdigit() else 0) + (int(del_s) if del_s.isdigit() else 0))
        out.append({"file": rel, "path": cand, "changed_lines": chg_lines, "is_binary": is_bin, "exists": cand.is_file()})
    return out


def capture_git_diff(
    repo_root: Path, *, max_bytes: int | None = None, tier: str | None = None,
    paths: list[Path] | None = None, context_lines: int = 3,
) -> str:
    """Capture tier-scaled staged + unstaged git diff (unborn HEAD safe) filtering sensitive/CAD paths."""
    tb = _TIER_REVIEW_BUDGETS.get((tier or "").upper())
    eff_max_b = max_bytes if max_bytes is not None else (tb[2] if tb else 120_000)
    if not (repo_root / ".git").exists():
        return ""
    forbid = load_forbidden_segments(repo_root)
    path_args: list[str] = []
    if paths:
        r_res = repo_root.resolve(strict=False)
        rels: list[str] = []
        for p in paths:
            p_res = p.resolve(strict=False)
            if is_path_within(p_res, r_res) and inspect_path_security(p_res, forbidden_segments=forbid) is None:
                rels.append(p_res.relative_to(r_res).as_posix())
        if not rels:
            return ""
        path_args = ["--", *rels]
    diff = ""
    ctx_flag = [f"-U{max(0, int(context_lines))}"] if context_lines != 3 else []
    for git_args in (["diff", *ctx_flag, "HEAD", *path_args], ["diff", *ctx_flag, "--cached", *path_args], ["diff", *ctx_flag, *path_args]):
        try:
            proc = subprocess.run(["git", "--no-optional-locks", "-C", str(repo_root), *git_args], cwd=safe_subprocess_cwd(repo_root), capture_output=True, text=True, timeout=10, check=False)
            if proc.returncode == 0 and proc.stdout.strip():
                diff = proc.stdout; break
        except Exception:
            continue
    if not diff:
        return ""
    kept, cur, allowed = [], [], True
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
                cur_lines.append(f"-: {redact_secrets(ln)}")
            else:
                cur_lines.append(f"{new_ln}: {redact_secrets(ln)}"); new_ln += 1
    _flush()
    return sections


def _strip_line_prefix(ln: str) -> str:
    return m.group(2) if (m := _LINE_NUM_RE.match(ln)) else ln


def _line_range_bounds(part_lines: list[str]) -> tuple[int, int] | None:
    nums = [int(m.group(1)) for ln in part_lines if (m := _LINE_NUM_RE.match(ln))]
    return (nums[0], nums[-1]) if nums else None


def _slice_label(label: str, part_lines: list[str]) -> str:
    b = _line_range_bounds(part_lines)
    return f"{label}#L{b[0]}-L{b[1]}" if b else f"{label}#L1-L{max(1, len(part_lines))}"


def _chunk_header(header: str, part_lines: list[str]) -> str:
    b = _line_range_bounds(part_lines)
    m = _FILE_HDR_LINES_RE.match(header) if b else None
    return f"{m.group(1)}(lines {b[0]}-{b[1]} of {m.group(2)}){m.group(3)}" if (b and m) else header


def _utf8_line_bytes(lines: list[str]) -> int:
    return sum(len(ln.encode("utf-8", errors="ignore")) + 1 for ln in lines)


def stable_fit_bpt(profile: ModelProfile) -> float:
    """Coarse-bucketed conservative B/tok ratio so minor EMA jitter never shifts chunk cuts or busts KV prefix caches."""
    raw = float(getattr(profile, "bytes_per_token", 3.1) or 3.1) * 0.90
    if raw < 2.40:
        return 2.30
    if raw < 3.14:
        return 2.60
    return 3.00


def _section_fit_bpt(base_fit_bpt: float, body_lines: list[str]) -> float:
    """Lower B/tok conservatively on BPE-dense JSON, Unicode, or digit/pipe-heavy tables."""
    sample = "\n".join(body_lines[:200])[:16000]
    if len(sample) < 128:
        return base_fit_bpt
    bpt = base_fit_bpt
    atoms = len(_BPE_ATOM_RE.findall(sample))
    if atoms > 0:
        atom_bpt = len(sample.encode("utf-8", errors="ignore")) / atoms
        if atom_bpt < 2.18:
            bpt = min(bpt, max(1.40, atom_bpt * 0.92))
    if (sum(1 for ch in sample if ch.isdigit() or ch == "|") / len(sample)) >= 0.16:
        bpt = min(bpt, 2.15)
    return bpt


def _cuts_to_units(cuts: list[int], total: int) -> list[tuple[int, int]]:
    pts = sorted({0, total, *(c for c in cuts if 0 < c < total)})
    return [(pts[i], pts[i + 1]) for i in range(len(pts) - 1) if pts[i + 1] > pts[i]]


def _python_node_cuts(raw_lines: list[str], nodes: list[ast.AST], offset: int = 0) -> list[int]:
    cuts: list[int] = []
    for node in nodes:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            s0 = min([node.lineno, *(d.lineno for d in node.decorator_list)]) - 1 + offset
            floor = cuts[-1] if cuts else offset
            while s0 > floor and raw_lines[s0 - 1].lstrip().startswith("#"):
                s0 -= 1
            cuts.extend((s0, (node.end_lineno or node.lineno) + offset))
    return cuts


def split_structural_units(body_lines: list[str], *, suffix: str = "", is_diff: bool = False) -> list[tuple[int, int]]:
    """Partition body_lines into contiguous, non-overlapping structural units (0 lines dropped)."""
    n = len(body_lines)
    if n == 0:
        return []
    if is_diff:
        return _cuts_to_units([i for i in range(1, n) if _DIFF_HUNK_RE.match(body_lines[i])], n)

    raw_lines = [_strip_line_prefix(ln) for ln in body_lines]
    suf = (suffix or "").lower()

    if suf == ".py":
        try:
            tree = ast.parse("\n".join(raw_lines))
            if (cuts := _python_node_cuts(raw_lines, list(tree.body))):
                return _cuts_to_units(cuts, n)
        except SyntaxError:
            pass
    elif suf in _MD_SUFFIXES:
        cuts, i, in_fence = [], 0, False
        while i < n:
            ln = raw_lines[i]
            if ln.strip().startswith(("```", "~~~")):
                cuts.append(i if not in_fence else i + 1)
                in_fence = not in_fence
            elif not in_fence:
                if _MD_HDR_RE.match(ln):
                    cuts.append(i)
                elif "|" in ln and (i + 1) < n and _MD_TABLE_SEP_RE.match(raw_lines[i + 1]):
                    cuts.append(i)
                    j = i + 2
                    while j < n and "|" in raw_lines[j] and raw_lines[j].strip():
                        j += 1
                    cuts.append(j)
                    i = j
                    continue
            i += 1
        if cuts:
            return _cuts_to_units(cuts, n)
    elif suf in _CFG_SUFFIXES:
        if (cuts := [i for i, ln in enumerate(raw_lines) if not ln.lstrip().startswith(("#", ";")) and _INI_SEC_RE.match(ln.strip())]):
            return _cuts_to_units(cuts, n)
    elif suf == ".json":
        if (cuts := [i for i, ln in enumerate(raw_lines) if _JSON_TOP_KEY_RE.match(ln)]):
            return _cuts_to_units(cuts, n)

    is_shell = suf in {".sh", ".bash", ".zsh"}
    if (sym_cuts := [i for i, ln in enumerate(raw_lines) if _GENERIC_SYM_RE.match(ln) or (is_shell and _SHELL_FN_RE.match(ln))]):
        return _cuts_to_units(sym_cuts, n)
    blank_cuts = [i + 1 for i in range(n - 1) if not raw_lines[i].strip() and raw_lines[i + 1].strip()]
    return _cuts_to_units(blank_cuts, n) if blank_cuts else [(0, n)]


def _subsplit_oversized_unit(
    body_lines: list[str], raw_lines: list[str], s: int, e: int, *, suffix: str, cap_bytes: int,
) -> list[tuple[int, int]]:
    """Refine one unit exceeding cap_bytes (class->methods -> blank lines -> lines; fail-closed on giant lines)."""
    if _utf8_line_bytes(body_lines[s:e]) <= cap_bytes:
        return [(s, e)]
    if suffix.lower() == ".py":
        try:
            tree = ast.parse("\n".join(raw_lines[s:e]))
            if len(tree.body) == 1 and isinstance(tree.body[0], ast.ClassDef):
                pts = sorted({s, e, *(c for c in _python_node_cuts(raw_lines, list(tree.body[0].body), offset=s) if s < c < e)})
                if len(pts) > 2:
                    out: list[tuple[int, int]] = []
                    for k in range(len(pts) - 1):
                        out.extend(_subsplit_oversized_unit(body_lines, raw_lines, pts[k], pts[k + 1], suffix="", cap_bytes=cap_bytes))
                    return out
        except SyntaxError:
            pass

    blank_pts = [s, *(i + 1 for i in range(s, e - 1) if not raw_lines[i].strip() and raw_lines[i + 1].strip()), e]
    pieces = [(blank_pts[k], blank_pts[k + 1]) for k in range(len(blank_pts) - 1) if blank_pts[k + 1] > blank_pts[k]] or [(s, e)]
    refined: list[tuple[int, int]] = []
    sub_cap = max(512, cap_bytes // 4)
    for ps, pe in pieces:
        if _utf8_line_bytes(body_lines[ps:pe]) <= cap_bytes:
            refined.append((ps, pe))
            continue
        cur, acc = ps, 0
        for i in range(ps, pe):
            lb = len(body_lines[i].encode("utf-8", errors="ignore")) + 1
            if lb > cap_bytes:
                raise ValueError(f"[UNSPLITTABLE_LINE] Single line exceeds chunk cap ({lb:,}B > {cap_bytes:,}B); use Wave 0 extract or handle natively.")
            if acc + lb > sub_cap and i > cur:
                refined.append((cur, i))
                cur, acc = i, lb
            else:
                acc += lb
        if cur < pe:
            refined.append((cur, pe))
    return refined


def _enclosing_scope_banner(
    raw_lines: list[str], eff_start: int, p_start: int, *, suffix: str, is_diff: bool = False,
) -> str:
    """Stateless upward scan on Chunk 2+: return non-numbered `# [in: ...]` only when primary line is mid-scope."""
    if is_diff or eff_start <= 0 or p_start >= len(raw_lines):
        return ""
    probe = next((k for k in range(p_start, len(raw_lines)) if raw_lines[k].strip()), len(raw_lines))
    if probe >= len(raw_lines):
        return ""
    suf = (suffix or "").lower()

    if suf in _MD_SUFFIXES:
        in_fence, last_h = False, None
        for k in range(probe):
            if raw_lines[k].strip().startswith(("```", "~~~")):
                in_fence = not in_fence
            elif not in_fence and (mh := _MD_HDR_RE.match(raw_lines[k])):
                last_h = (k, f"{mh.group(1)} {mh.group(2).strip()[:64]}")
        if in_fence:
            return "# [in: code fence]"
        parts: list[str] = []
        if not _MD_HDR_RE.match(raw_lines[probe]):
            if last_h and last_h[0] < eff_start:
                parts.append(last_h[1])
            if "|" in raw_lines[probe]:
                t_idx = probe
                while t_idx > 0 and "|" in raw_lines[t_idx - 1] and raw_lines[t_idx - 1].strip():
                    t_idx -= 1
                if t_idx < eff_start and (t_idx + 1) < len(raw_lines) and _MD_TABLE_SEP_RE.match(raw_lines[t_idx + 1]):
                    parts.append(f"table cols: {raw_lines[t_idx].strip()[:80]}")
        return f"# [in: {' | '.join(parts)[:130]}]" if parts else ""

    if suf in _CFG_SUFFIXES:
        if _INI_SEC_RE.match(raw_lines[probe].strip()):
            return ""
        for k in range(probe - 1, -1, -1):
            if not raw_lines[k].lstrip().startswith(("#", ";")) and (ms := _INI_SEC_RE.match(raw_lines[k].strip())):
                return f"# [in: [{ms.group(1).strip()[:120]}]]" if k < eff_start else ""
        return ""

    if suf in _CODE_SUFFIXES:
        min_ind = len(raw_lines[probe]) - len(raw_lines[probe].lstrip(" \t"))
        if min_ind <= 0:
            return ""
        hdr_re = _PY_HDR_RE if suf == ".py" else _GENERIC_SYM_RE
        is_sh = suf in {".sh", ".bash", ".zsh"}
        parents: list[str] = []
        for k in range(probe - 1, -1, -1):
            s_ln = raw_lines[k]
            if not s_ln.strip() or s_ln.lstrip().startswith("#"):
                continue
            ind = len(s_ln) - len(s_ln.lstrip(" \t"))
            if ind < min_ind and (hdr_re.match(s_ln) or (is_sh and _SHELL_FN_RE.match(s_ln))):
                min_ind = ind
                if k < eff_start:
                    parents.append(s_ln.strip().rstrip(":")[:72])
                    if len(parents) >= 2:
                        break
                if min_ind == 0:
                    break
        if parents:
            return f"# [in: {' > '.join(reversed(parents))[:130]}]"
    return ""


def _pack_section_chunks(
    label: str, header: str, body_lines: list[str], *, suffix: str, is_diff: bool,
    chunk_tok_cap: int, fit_bpt: float, prompt_tok: int, overlap_lines: int = 6,
) -> list[ContextChunk]:
    """Pack one oversized section into structural chunks with same-file overlap & scope breadcrumbs."""
    if not body_lines:
        return []
    raw_lines = [_strip_line_prefix(ln) for ln in body_lines]
    cap_bytes_total = max(512, int(chunk_tok_cap * fit_bpt))
    hdr_bytes = len(header.encode("utf-8", errors="ignore")) + 1
    banner_reserve = 148 if not is_diff else 0
    body_cap_bytes = max(256, cap_bytes_total - hdr_bytes - banner_reserve)

    units = split_structural_units(body_lines, suffix=suffix, is_diff=is_diff)
    flat: list[tuple[int, int]] = []
    for s, e in units:
        flat.extend(_subsplit_oversized_unit(body_lines, raw_lines, s, e, suffix=suffix, cap_bytes=body_cap_bytes))

    out: list[ContextChunk] = []
    idx, prev_p_start = 0, -1
    max_ov_bytes = int(body_cap_bytes * 0.15)
    while idx < len(flat):
        p_start = flat[idx][0]
        eff_start = max(prev_p_start + 1, p_start - max(0, int(overlap_lines))) if out else p_start
        ov_bytes = _utf8_line_bytes(body_lines[eff_start:p_start])
        while eff_start < p_start and ov_bytes > max_ov_bytes:
            eff_start += 1
            ov_bytes = _utf8_line_bytes(body_lines[eff_start:p_start])

        banner = _enclosing_scope_banner(raw_lines, eff_start, p_start, suffix=suffix, is_diff=is_diff) if out else ""
        ban_bytes = (len(banner.encode("utf-8", errors="ignore")) + 1) if banner else 0
        eff_body_cap = max(256, cap_bytes_total - hdr_bytes - ban_bytes)

        cur_end = flat[idx][1]
        cur_bytes = ov_bytes + _utf8_line_bytes(body_lines[p_start:cur_end])
        while eff_start < p_start and cur_bytes > eff_body_cap:
            eff_start += 1
            cur_bytes = _utf8_line_bytes(body_lines[eff_start:cur_end])
        idx += 1
        while idx < len(flat):
            ns, ne = flat[idx]
            nb = _utf8_line_bytes(body_lines[ns:ne])
            if cur_bytes + nb <= eff_body_cap:
                cur_end = ne
                cur_bytes += nb
                idx += 1
            else:
                break

        part_body = body_lines[eff_start:cur_end]
        c_hdr = _chunk_header(header, part_body)
        chunk_lines = [c_hdr, *([banner] if banner else []), *part_body]
        c_text = "\n".join(chunk_lines)
        c_tok = prompt_tok + max(1, math.ceil(_utf8_line_bytes(chunk_lines) / fit_bpt))
        out.append(ContextChunk(0, 0, c_text, c_tok, _utf8_line_bytes(part_body), [_slice_label(label, part_body)]))
        prev_p_start = p_start
    return out


def build_execution_plan(
    profile: ModelProfile, *, prompt: str, context_items: list[tuple[Path, tuple[int, int] | None]],
    repo_root: Path | None = None, include_git_diff: bool = False, deep: bool = False,
    system_prompt_tokens: int = 320, precomputed_diff: str | None = None, multi_slot: bool = False,
    concurrent_chunks: bool = True, single_shot: bool = False, max_output_tokens: int | None = None,
    overlap_lines: int = 6, max_chunks: int = 32,
) -> ExecutionPlan:
    """Build a dynamically sized, Tier-governed execution plan with structural-boundary chunking."""
    def _reject(reason: str, *, max_out: int = 0, in_b: int = 0, est_in: int = 0, chs: list[ContextChunk] | None = None, raw_b: int = 0) -> ExecutionPlan:
        return ExecutionPlan(False, reason, deep, profile.tier, max_out, in_b, est_in, 0.0, chs or [], raw_b)

    if profile.state != "ONLINE_READY":
        return _reject(f"Local backend '{profile.backend}' is {profile.state}; use Wave 0 0-GPU tools or handle natively.")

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
    raw_payload_budget = input_budget - prompt_tok - 128
    if raw_payload_budget < 512:
        return _reject(
            f"[PROMPT_TOO_LARGE] Prompt ({prompt_tok} tok) leaves <512 payload tokens in input_budget={input_budget}; shorten prompt or handle natively.",
            max_out=max_out, in_b=input_budget, est_in=prompt_tok,
        )
    payload_budget = max(768, raw_payload_budget) if raw_payload_budget >= 768 else raw_payload_budget

    # Each section tuple: (label, lines, raw_bytes, suffix, is_diff)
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

    if include_git_diff and repo_root is not None:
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
    sec_bpts = [_section_fit_bpt(fit_bpt, lns[1:]) for _, lns, _, _, _ in sections]
    eff_full_bpt = min(sec_bpts) if sec_bpts else fit_bpt
    est_in_tok = prompt_tok + estimate_tokens(full_text, code_heavy=True, bytes_per_token=eff_full_bpt)
    base_cap = compute_effective_chunk_cap(
        profile, input_budget=payload_budget, deep=deep, multi_slot=(multi_slot and not single_shot),
        concurrent_chunks=concurrent_chunks, single_shot=single_shot, max_output_tokens=max_out,
    )
    will_split = est_in_tok > base_cap and bool(sections)
    eff_cap = compute_effective_chunk_cap(
        profile, input_budget=payload_budget, deep=deep,
        multi_slot=(not single_shot and (multi_slot or (will_split and get_effective_slots(profile, deep=deep) > 1))),
        concurrent_chunks=concurrent_chunks, single_shot=single_shot, max_output_tokens=max_out,
    )

    chunk_tok_cap = max(512, min(int(payload_budget * 0.85), eff_cap) if deep else min(payload_budget, eff_cap))
    chunks: list[ContextChunk] = []
    if not will_split:
        all_slices = [_slice_label(lbl, lns[1:]) for lbl, lns, _, _, _ in sections]
        chunks.append(ContextChunk(1, 1, full_text, est_in_tok, total_raw_bytes, all_slices))
    else:
        cur_blocks: list[str] = []
        cur_slices: list[str] = []
        cur_tok = cur_bytes = 0

        def _flush() -> None:
            nonlocal cur_blocks, cur_slices, cur_tok, cur_bytes
            if not cur_blocks:
                return
            chunks.append(ContextChunk(len(chunks) + 1, 0, "\n\n".join(cur_blocks), prompt_tok + cur_tok, cur_bytes, list(cur_slices)))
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
                sec_chunks = _pack_section_chunks(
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
        for ci, c in enumerate(chunks, start=1):
            c.chunk_index = ci
            c.total_chunks = len(chunks)

    eff_max_chunks = max(1, int(max_chunks))
    if len(chunks) > eff_max_chunks:
        return _reject(
            f"Payload requires {len(chunks)} chunks (cap={eff_max_chunks}). Narrow `files` or pass #L slices.",
            max_out=max_out, in_b=input_budget, est_in=est_in_tok, chs=chunks, raw_b=total_raw_bytes,
        )
    est_out = min(max_out, 2400 if deep else 500)
    conc = 1 if deep else max(1, min(get_effective_slots(profile, deep=deep), len(chunks)))
    predicted_eta = round((sum(c.est_tokens for c in chunks) / max(50.0, profile.pp_tok_s)) + ((est_out * len(chunks)) / max(5.0, profile.tg_tok_s)) / (1.0 + 0.5 * (conc - 1)) + 0.5, 2)
    return ExecutionPlan(True, None, deep, profile.tier, max_out, input_budget, est_in_tok, predicted_eta, chunks, total_raw_bytes, chunk_tok_cap)
