"""Core orchestration for Apprentice v3.0's 4 orthogonal tools.

  1. `run_read`    — Map, extract, or sieve files/slices/diffs (single OR parallel sprint `tasks=[...]`).
  2. `run_draft`   — Draft isolated scratch code/tests/snippets with syntax + optional smoke check.
  3. `run_review`  — Second-Eyes verification: CPU truth checks first (<250ms) + fast STANDARD critic.
  4. `run_runtime` — Auto-discover backend/Tier, calibrate speed, collect async sprints, optional lifecycle.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import threading
import time
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable

from .backends import (
    ModelProfile, calibrate_profile, chat_completion, ctx_safety_margin, discover_backend,
    get_effective_slots, record_profile_timeout, run_lifecycle_action, unified_slot_cap,
)
from .grounding import (
    extract_fenced_code, parse_structured_response, redact_secrets,
    run_deterministic_review_checks, validate_staged_file, verify_grounded_items,
)
from .planner import (
    LOG_EXTENSIONS, OUTLINE_EXTENSIONS, ExecutionPlan, build_code_outline, build_execution_plan,
    capture_git_diff, compute_context_budgets, discover_changed_files, discover_untracked_files,
    estimate_tokens, extract_surgical_hunk, sieve_log_text,
)
from .safety import (
    CONTEXT_SLICE_RE, SafetyFirewallError, _has_unsafe_symlink_component, env_float,
    inspect_path_security, is_path_within, load_forbidden_segments, resolve_context_items,
    resolve_staging_dir, strip_dot_slash,
)
from .sprint import (
    format_conversation_ledger, format_ledger_status_line, get_session_control,
    get_sprint_manager, record_telemetry_event, set_session_control, summarize_goal_metrics,
)

SYNC_TURN_BUDGET_S = env_float("APPRENTICE_SYNC_BUDGET_S", 65.0, minimum=15.0)
CPU_FAST_FLOOR_BYTES = 4096
GPU_SINGLE_FILE_FLOOR_BYTES = 10240
_VALID_READ_MODES = frozenset({"auto", "answer", "map", "outline", "sieve"})
_OUTLINE_HINT_RE = re.compile(r"\b(?:outline|symbols?|functions?|classes|methods?|sections?|headings?|toc|table of contents|structure|signatures?|schemas?|keys?|manifests?)\b", re.I)
_SEMANTIC_BLOCK_RE = re.compile(r"\b(?:why|bug|defect|error|fail|security|audit|review|explain|how|compare|diff|trace|contract|fix|issue|risk|leak|race|bypass)\b", re.I)
_ANSWER_HINT_RE = re.compile(r"(?:^(?:where|what|which|when|is|are|does|do|find|locate|check|get|return|show)\b|\?)", re.I)
_EXHAUSTIVE_RE = re.compile(r"\b(?:all|every|each|list|enumerate|cross-check)\b", re.I)
_MARKER_QUERY_RE = re.compile(r"\b(TBD|TODO|FIXME|CONFLICT)\b", re.I)
_READ_CACHE_LOCK = threading.Lock()
_READ_CACHE: dict[str, dict[str, Any]] = {}
_READ_CACHE_MAX = 64

READ_SYSTEM_PROMPT = (
    "You are Apprentice, a precise local engineering extraction sidecar. "
    "Output ONLY one compact minified single-line JSON object (no indentation/markdown fence) matching:\n"
    '{"summary":"<1-2 crisp sentences>","items":[{"file":"<exact label from === FILE:>",'
    '"start_line":<int>,"end_line":<int>,'
    '"quote":"<ONE single verbatim line (10-80 chars), NO newlines, NO ellipses, NO line-number prefix>",'
    '"finding":"<concise fact/answer (<=24 words)>","severity":"info|warn|error"}],'
    '"open_questions":["[TBD: <missing detail>]"]}\n'
    "Rules: Honor the stated item LIMIT strictly. Cite ONLY visible `N: ...` lines with tight start_line<=end_line around the quoted line (never 1..EOF). Never invent values. "
    "On CHUNK X/Y extract only visible lines and omit `[TBD: not in this chunk]` filler."
)

DRAFT_SYSTEM_PROMPT = (
    "You are Apprentice, a fast local engineering drafting sidecar. "
    "Return ONLY ONE complete fenced code block (```python ... ``` or ````markdown ... ```` for .md containing code blocks) "
    "with zero extra prose outside the fence. "
    "Use ONLY imports, symbols, facts, and dates verified in TASK or REFERENCE CONTEXT (never invent dates like 2024-xx-xx; use [TBD: date] if omitted; no emojis unless requested). "
    "Honor requested minimum line counts; keep code compact (~90-140L unless more is required; omit test method docstrings and filler). "
    "Resolve target repo paths via Path(os.environ.get('APPRENTICE_REPO_ROOT') or Path(__file__).resolve().parent.parent) (with Path.cwd() fallback for data files) so staged -m unittest and direct smoke runs both locate repo targets cleanly. "
    "Follow stated framework, isolation constraints, and acceptance cases strictly; never add real wall-clock sleeps."
)

REVIEW_SYSTEM_PROMPT = (
    "You are Apprentice Second-Eyes, a high-precision engineering defect critic. "
    "Report ONLY concrete 'warn' or 'error' defects: logic bugs, safety/security hazards, "
    "contract/schema mismatches, or broken edge cases. Omit style praise and 'info' commentary. "
    "Output ONLY one compact minified single-line JSON object (no indentation/markdown fence) matching:\n"
    '{"summary":"<1-2 crisp sentences>","items":[{"file":"<exact label>","start_line":<int>,"end_line":<int>,'
    '"quote":"<ONE single verbatim line (10-80 chars), NO newlines, NO ellipses, NO line-number prefix>",'
    '"finding":"<concrete defect or risk (<=18 words)>","severity":"warn|error"}],'
    '"open_questions":["[TBD: <item>]"]}\n'
    "Rules: Return at most 6 concrete defects. Cite ONLY visible `N: ...` lines with tight start_line<=end_line around the quoted line. "
    "On CHUNK X/Y omit `[TBD: not in this chunk]` filler. If no real defects exist, return \"items\":[]."
)

RETRY_HINT = (
    "Keep any completed findings; retry only remaining items/uncovered_slices with narrower #L slices "
    "or async_job=True (check apprentice_runtime(action='status') if repeated)."
)


_READ_SYSTEM_PROMPT_SINGLE = READ_SYSTEM_PROMPT.replace('"file":"<exact label from === FILE:>",', "")
_REVIEW_SYSTEM_PROMPT_SINGLE = REVIEW_SYSTEM_PROMPT.replace('"file":"<exact label>",', "")


def _extract_chunk_files(slices: list[str]) -> list[str]:
    """Extract ordered unique canonical file labels from chunk slices (safe for '#L' in dir names)."""
    out: list[str] = []
    seen: set[str] = set()
    for s in slices or []:
        m = CONTEXT_SLICE_RE.match(s)
        f = strip_dot_slash(m.group("path") if m else s)
        if f and f not in seen:
            seen.add(f)
            out.append(f)
    return out


def _bind_chunk_file(raw_file: Any, chunk_files: list[str]) -> str:
    """Closed-world chunk file binding strictly against known `chunk_files` (zero regexes, fail-closed)."""
    raw = str(raw_file or "").strip()
    if not raw:
        return chunk_files[0] if len(chunk_files) == 1 else ""
    if not chunk_files:
        return raw
    probe = raw.strip("`\"'")
    if probe.upper().startswith("=== FILE:"):
        probe = probe[9:].strip()
        if probe.endswith("==="):
            probe = probe[:-3].strip()
    probe = strip_dot_slash(probe)
    p_low = probe.lower()
    for cf in chunk_files:
        if p_low == cf.lower():
            return cf
    cands = [cf for cf in chunk_files if p_low.startswith(cf.lower() + " (") or p_low.startswith(cf.lower() + "#l")]
    return cands[0] if len(cands) == 1 else raw


def _structured_schema(
    severities: list[str], *, allowed_files: list[str] | None = None, omit_file: bool = False,
) -> dict[str, Any]:
    """OpenAI-standard strict json_schema for grammar-constrained read/review output (deep=False)."""
    item_props: dict[str, Any] = {} if omit_file else {"file": {"type": "string", **({"enum": list(allowed_files)} if allowed_files else {})}}
    item_props.update({"start_line": {"type": "integer"}, "end_line": {"type": "integer"}, "quote": {"type": "string"}, "finding": {"type": "string"}, "severity": {"type": "string", "enum": severities}})
    req = ([] if omit_file else ["file"]) + ["start_line", "end_line", "quote", "finding", "severity"]
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "apprentice_structured", "strict": True,
            "schema": {
                "type": "object", "required": ["summary", "items", "open_questions"], "additionalProperties": False,
                "properties": {
                    "summary": {"type": "string"},
                    "items": {"type": "array", "items": {"type": "object", "properties": item_props, "required": req, "additionalProperties": False}},
                    "open_questions": {"type": "array", "items": {"type": "string"}},
                },
            },
        },
    }


def _plan_structured_contract(
    plan: ExecutionPlan, *, base_prompt: str, single_prompt: str, severities: list[str],
) -> tuple[str, Callable[[int], dict[str, Any]]]:
    """Build plan-level prompt and per-chunk strict schema (omits redundant `file` on 1-file plans)."""
    plan_files = _extract_chunk_files([s for ch in plan.chunks for s in ch.slices])
    single_plan = len(plan_files) == 1
    sys_prompt = single_prompt if single_plan else base_prompt

    def _schema_for(idx: int) -> dict[str, Any]:
        cf = _extract_chunk_files(plan.chunks[idx].slices) if 0 <= idx < len(plan.chunks) else plan_files
        return _structured_schema(severities, allowed_files=cf if cf else None, omit_file=single_plan)

    return sys_prompt, _schema_for


_TELEMETRY_QUOTA_KEYS = ("net_tokens_saved", "weighted_tokens_saved", "native_baseline_tokens", "cloud_tokens_saved_est", "cloud_baseline_tokens_est")


def _single_file_label(items: list[dict[str, Any]]) -> str | None:
    uniq = {str(it.get("file") or "") for it in items if it.get("file")}
    return next(iter(uniq)) if len(uniq) == 1 else None


def _offline_resp(profile: ModelProfile) -> dict[str, Any]:
    return {"status": profile.state.lower(), "error": profile.error or f"Backend is {profile.state}", "profile": asdict(profile)}


def _handoff_resp(profile: ModelProfile, reason: str | None) -> dict[str, Any]:
    return {"status": "handoff_to_cloud", "reason": reason, "profile": {"model_id": profile.model_id, "tier": profile.tier, "context_length": profile.context_length}}


def _is_draft_truncated(finish_reason: str, comp_tok: int, max_out: int) -> bool:
    return finish_reason == "length" or comp_tok >= max(64, max_out - 8)


def _emit_tool_telemetry(
    tool: str, profile: ModelProfile, *, status: str, deep: bool, elapsed_s: float,
    gpu_elapsed_s: float, verified_count: int, flagged_count: int,
    quota: dict[str, Any] | None = None, **extra: Any,
) -> None:
    q = quota or {k: 0 for k in _TELEMETRY_QUOTA_KEYS}
    record_telemetry_event({
        "tool": tool, "status": status, "deep": deep, "tier": profile.tier, "model_id": profile.model_id,
        "elapsed_s": elapsed_s, "gpu_elapsed_s": gpu_elapsed_s, "verified_count": verified_count, "flagged_count": flagged_count,
        **{k: q[k] for k in _TELEMETRY_QUOTA_KEYS}, **extra,
    })


def clear_read_cache() -> None:
    with _READ_CACHE_LOCK:
        _READ_CACHE.clear()


def _read_cache_key(
    profile: ModelProfile, eff_mode: str, deep: bool, task: str,
    context_items: list[tuple[Path, tuple[int, int] | None]], repo_root: Path | None,
) -> str | None:
    if not context_items:
        return None
    sig_files: list[list[Any]] = []
    for p, sl in context_items:
        try:
            st = p.stat()
        except OSError:
            return None
        sig_files.append([str(p), st.st_mtime_ns, st.st_size, list(sl) if sl else []])
    raw = json.dumps([eff_mode, deep, profile.cache_key(), str(repo_root or ""), task.strip(), sorted(sig_files)], separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _cache_get(key: str | None) -> dict[str, Any] | None:
    if not key:
        return None
    with _READ_CACHE_LOCK:
        if (hit := _READ_CACHE.pop(key, None)) is not None:
            _READ_CACHE[key] = hit
            return json.loads(json.dumps(hit))
    return None


def _cache_put(key: str | None, val: dict[str, Any]) -> None:
    if not key:
        return
    with _READ_CACHE_LOCK:
        _READ_CACHE.pop(key, None); _READ_CACHE[key] = json.loads(json.dumps(val))
        while len(_READ_CACHE) > _READ_CACHE_MAX:
            _READ_CACHE.pop(next(iter(_READ_CACHE)))


def _resolve_read_mode(
    mode: str, task: str, context_items: list[tuple[Path, tuple[int, int] | None]],
    include_git_diff: bool, deep: bool,
) -> str:
    m = (mode or "auto").strip().lower()
    if m not in _VALID_READ_MODES:
        raise ValueError(f"Unknown mode '{mode}'. Use: auto, answer, map, outline, sieve.")
    if m != "auto":
        return m
    if deep or include_git_diff or not context_items:
        return "map"
    if all(p.suffix.lower() in LOG_EXTENSIONS for p, _ in context_items):
        return "sieve"
    if all(sl is None and p.suffix.lower() in OUTLINE_EXTENSIONS for p, sl in context_items):
        tot_sz = 0
        for p, _ in context_items:
            try:
                tot_sz += p.stat().st_size
            except OSError:
                pass
        if tot_sz >= CPU_FAST_FLOOR_BYTES and _OUTLINE_HINT_RE.search(task) and not _SEMANTIC_BLOCK_RE.search(task):
            return "outline"
    if _ANSWER_HINT_RE.search(task.strip()) and not re.search(r"\b(?:all|every|each|list|enumerate)\b", task, re.I):
        return "answer"
    return "map"


def _adaptive_read_budget(
    chunk_bytes: int, eff_mode: str, deep: bool, plan_max_out: int, *, total_chunks: int = 1, fast_vram: bool = False,
    file_count: int = 1, exhaustive: bool = False,
) -> tuple[int, int]:
    """Return (max_items, max_output_tokens) sized per chunk & file count with truncation-safe ceilings."""
    if deep:
        return 10, plan_max_out
    if eff_mode == "answer":
        if file_count >= 2 or exhaustive:
            return min(14, max(6 if fast_vram else 5, file_count * 3)), min(plan_max_out, 1792 if fast_vram else 1280)
        return (4, min(plan_max_out, 1280)) if fast_vram else (2, min(plan_max_out, 768))
    if fast_vram:
        items, tok = (6, 1408) if chunk_bytes <= 15360 else ((8, 1792) if chunk_bytes <= 36864 else (10, 2048))
        if file_count >= 2:
            items, tok = max(items, min(14, file_count * 3)), max(tok, 1792)
        return (max(4, min(items, 7)) if total_chunks >= 2 else items), min(plan_max_out, tok)
    items, tok = (5, 1152) if chunk_bytes <= 15360 else ((7, 1536) if chunk_bytes <= 36864 else (8, 2048))
    if file_count >= 2:
        items, tok = max(items, min(12, file_count * 3)), max(tok, 1408)
    return (max(3, min(items, 5)) if total_chunks >= 2 else items), min(plan_max_out, tok)


def _compact_items(items: list[dict[str, Any]], *, single_file: str | None) -> list[Any]:
    """Serialize verified items as crisp anchored strings; keep flagged items explicit."""
    out: list[Any] = []
    for it in items:
        s, e = int(it.get("start_line") or 0), int(it.get("end_line") or 0)
        rng = f"L{s}" if (s == e and s > 0) else f"L{s}-{e}"
        loc = rng if single_file else f"{it.get('file', '')}#{rng}"
        raw_sev = str(it.get("severity") or "info").lower()
        sev = "warn" if raw_sev == "warning" else ("error" if raw_sev in {"critical", "high"} else raw_sev)
        sev_pfx = f"[{sev}] " if sev in {"warn", "error"} else ""
        finding = str(it.get("finding") or "").strip()
        if it.get("verified"):
            out.append(f"{loc}: {sev_pfx}{finding}")
        else:
            note = str(it.get("verify_note") or it.get("flag") or "UNVERIFIED")
            row: dict[str, Any] = {"loc": loc, "finding": finding, "quote": str(it.get("quote") or ""), "flag": note, "verified": False}
            if sev in {"warn", "error"}:
                row["severity"] = sev
            out.append(row)
    return out


def _extract_top_snippet(
    grounding_items: list[dict[str, Any]], context_items: list[tuple[Path, tuple[int, int] | None]],
    repo_root: Path | None, *, eff_mode: str, raw_bytes: int = 0,
) -> dict[str, Any] | None:
    """Attach a <=24L / <=1600-char verbatim surgical snippet for answer or <=2-item targeted reads."""
    verified = [it for it in grounding_items if it.get("verified")]
    if not verified or not (eff_mode == "answer" or len(verified) <= 2):
        return None
    hunks = _extract_multi_snippets(verified, context_items, repo_root, max_hunks=1, max_chars=1600, max_lines=24)
    return hunks[0] if hunks else None


_PF_STOP = frozenset({
    "this", "that", "with", "from", "what", "does", "each", "every", "list", "find", "show", "into", "have", "used",
    "using", "exact", "line", "lines", "file", "files", "code", "script", "scripts", "check", "checks", "return",
    "returns", "extract", "explain", "describe", "document", "inspect", "audit", "report", "their", "about", "when", "where", "which",
})


def _prefilter_plan_chunks(plan: ExecutionPlan, task: str, eff_mode: str) -> str | None:
    """0-GPU query-relevance filter dropping irrelevant chunks on >=3-chunk targeted reads."""
    orig = len(plan.chunks)
    if orig < 3 or not task.strip():
        return None
    terms = {t for t in re.findall(r"[a-z_][a-z0-9_-]{3,}", task.lower()) if t not in _PF_STOP}
    if terms & {"flag", "flags", "option", "options", "argument", "arguments"} or re.search(r"\bcli\b", task, re.I):
        terms.update({"add_argument", "argparse"})
    if terms & {"exit", "returncode", "codes"}:
        terms.add("sys.exit")
    if not terms:
        return None
    scored = [(sum(1 for t in terms if t in ch.text.lower()), sum(ch.text.lower().count(t) for t in terms), i, ch) for i, ch in enumerate(plan.chunks)]
    pos = [row for row in scored if row[1] > 0]
    if not pos:
        return None
    kept_rows: list[tuple[int, int, int, Any]] = []
    if eff_mode == "answer" and len(pos) > 2:
        by_rank = sorted(pos, key=lambda r: (r[0], r[1]), reverse=True)
        if (by_rank[0][1] + by_rank[1][1]) >= 0.80 * sum(r[1] for r in pos):
            kept_rows = sorted(by_rank[:2], key=lambda r: r[2])
    if not kept_rows and len(pos) < orig and len(pos) <= max(2, orig // 2):
        kept_rows = pos
    if not kept_rows:
        return None
    plan.chunks = [ch for _, _, _, ch in kept_rows]
    for idx, ch in enumerate(plan.chunks, start=1):
        ch.chunk_index, ch.total_chunks = idx, len(plan.chunks)
    return f"{len(plan.chunks)}/{orig}"


def _extract_multi_snippets(
    grounding_items: list[dict[str, Any]], context_items: list[tuple[Path, tuple[int, int] | None]],
    repo_root: Path | None, *, max_hunks: int | None = None, max_chars: int = 3200, max_lines: int = 18,
) -> list[dict[str, Any]]:
    """Extract per-file round-robin <=max_lines verbatim hunks (0 GPU) with wide-span quote fallback."""
    verified = [it for it in grounding_items if it.get("verified")]
    if not verified:
        return []
    cap_hunks = max_hunks if max_hunks is not None else min(5, max(3, len(context_items)))
    rr = repo_root.resolve(strict=False) if repo_root is not None else None
    by_lbl = {p.name: p for p, _ in context_items}
    if rr is not None:
        by_lbl.update({p.resolve(strict=False).relative_to(rr).as_posix(): p for p, _ in context_items if is_path_within(p, rr)})
    by_file: dict[str, list[dict[str, Any]]] = {}
    for it in verified:
        by_file.setdefault(str(it.get("file") or ""), []).append(it)
    ordered, buckets = [], list(by_file.values())
    while buckets:
        ordered.extend(b.pop(0) for b in buckets)
        buckets = [b for b in buckets if b]
    out, seen_spans, used_chars = [], [], 0
    for it in ordered:
        if len(out) >= cap_hunks:
            break
        s, e, lbl = int(it.get("start_line") or 0), int(it.get("end_line") or 0), str(it.get("file") or "")
        fp = by_lbl.get(lbl)
        if not fp or s < 1 or e < s:
            continue
        if (e - s + 1) > max_lines:
            e = min(e, s + max(10, max_lines - 4))
        if any(fl == lbl and not (e + 2 < ps or s - 2 > pe) for fl, ps, pe in seen_spans):
            continue
        hs, hunk, he = max(1, s - 2), "", e
        for cs, ce in ((hs, e + 2), (hs, e), (s, e)):
            if (ce - cs + 1) <= max_lines and (txt := extract_surgical_hunk(fp, cs, ce, max_lines=max_lines)):
                hs, he, hunk = cs, ce, redact_secrets(txt)
                break
        if hunk and len(hunk) <= min(1600, max_chars) and (used_chars + len(hunk)) <= max_chars:
            out.append({"file": lbl, "lines": f"L{hs}-L{he}", "text": hunk})
            seen_spans.append((lbl, hs, he))
            used_chars += len(hunk)
    return out


def _scan_query_markers(task: str, context_items: list[tuple[Path, tuple[int, int] | None]], repo_root: Path | None) -> list[str]:
    """0-GPU deterministic 100%-recall scan when task asks for literal TBD/TODO/FIXME/CONFLICT markers."""
    wanted = {m.upper() for m in _MARKER_QUERY_RE.findall(task or "")}
    if not wanted or not context_items:
        return []
    tok_alt = "|".join(sorted(wanted))
    pat = re.compile(rf"(?:\[(?:{tok_alt})|\b(?:{tok_alt})\b)", re.I)
    rr = repo_root.resolve(strict=False) if repo_root is not None else None
    out, used = [], 0
    for p, lslice in context_items:
        lbl = p.resolve(strict=False).relative_to(rr).as_posix() if (rr and is_path_within(p, rr)) else p.name
        try:
            lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        sl, el = lslice if lslice is not None else (1, len(lines))
        for idx in range(max(1, sl), min(len(lines), el) + 1):
            if (ln := lines[idx - 1].strip()) and pat.search(ln):
                entry = redact_secrets(f"{lbl}#L{idx}: {ln[:130]}")
                if len(out) >= 24 or used + len(entry) > 1800:
                    return out
                out.append(entry); used += len(entry)
    return out


def _compute_honest_read_metrics(
    raw_bytes: int, *, parsed_chunks: int, tot_cnt: int, resp_wire_obj: dict[str, Any], eff_mode: str,
    has_snippet: bool, is_async: bool, files_covered: int = 1, total_files: int = 1,
) -> dict[str, Any]:
    """Honest net & quota-weighted accounting (3.5 B/tok baseline minus wire, call overhead, & expected zoom)."""
    frac_bytes = int(raw_bytes * (parsed_chunks / max(1, tot_cnt))) if parsed_chunks > 0 else 0
    native_base = (int(frac_bytes / 3.5) + 45) if parsed_chunks > 0 else 0
    wire_bytes = len(json.dumps(resp_wire_obj, separators=(",", ":"), ensure_ascii=False).encode("utf-8")) + 320
    wire_tok = math.ceil(wire_bytes / 3.4) + (380 if is_async else 75)
    uncov_frac = max(0.0, (total_files - files_covered) / max(1, total_files)) if total_files > 1 else 0.0
    zoom_tok = 0 if (eff_mode in {"sieve", "outline", "review"} or (has_snippet and uncov_frac == 0.0)) else min(native_base, int(450 + uncov_frac * native_base * 0.5))
    net_tok = (native_base - wire_tok - zoom_tok) if parsed_chunks > 0 else 0
    net_pct = round(100.0 * net_tok / native_base, 1) if native_base > 0 else None
    return {
        "native_baseline_tokens": native_base, "wire_bytes": wire_bytes, "net_tokens_saved": net_tok,
        "weighted_tokens_saved": net_tok, "net_savings_pct": net_pct,
        "cloud_tokens_saved_est": max(0, net_tok), "cloud_baseline_tokens_est": native_base, "offload_savings_pct": net_pct,
    }


def _execute_cpu_fast_read(
    profile: ModelProfile, *, eff_mode: str, context_items: list[tuple[Path, tuple[int, int] | None]],
    repo_root: Path | None, is_async: bool, emit_telemetry: bool,
) -> dict[str, Any]:
    """Pure-Python (<5ms, 0 GPU) outline or log sieve path with secret redaction & honest metrics."""
    t0 = time.perf_counter()
    items_out, summaries, seen_files, total_raw = [], [], [], 0
    for p, lslice in context_items:
        try:
            res = build_code_outline(p, repo_root=repo_root, include_doc=(len(context_items) < 3)) if eff_mode == "outline" else sieve_log_text(p, repo_root=repo_root)
        except ValueError as exc:
            if "[FILE_TOO_LARGE]" in str(exc):
                if emit_telemetry:
                    record_telemetry_event({"tool": "read", "mode": eff_mode, "status": "handoff_to_cloud", "deep": False, "tier": profile.tier})
                return _handoff_resp(profile, str(exc))
            raise
        total_raw += int(res["raw_bytes"])
        lbl = str(res["file"])
        seen_files.append(lbl)
        summaries.append(redact_secrets(str(res["summary"])))
        raw_items = [redact_secrets(x) for x in res["items"]]
        if eff_mode == "outline" and lslice is not None:
            sl, el = lslice
            raw_items = [x for x in raw_items if (m := re.match(r"^L(\d+)(?:-(\d+))?", x)) and int(m.group(2) or m.group(1)) >= sl and int(m.group(1)) <= el]
        items_out.extend(raw_items if len(context_items) == 1 else (f"{lbl}#{x}" for x in raw_items))
    single_file = seen_files[0] if len(set(seen_files)) == 1 else None
    elapsed_s = round(time.perf_counter() - t0, 4)
    resp: dict[str, Any] = {
        "status": "ok", "mode": eff_mode, "summary": " ".join(summaries).strip(),
        **({"file": single_file} if single_file else {}), "items": items_out, "open_questions": [],
        "grounding": {"parsed_json": True, "verified_count": len(items_out), "flagged_count": 0, "verified_pct": 100.0 if items_out else None, "verify_ms": round(elapsed_s * 1000.0, 2)},
    }
    honest = _compute_honest_read_metrics(total_raw, parsed_chunks=1, tot_cnt=1, resp_wire_obj=resp, eff_mode=eff_mode, has_snippet=False, is_async=is_async)
    resp["metrics"] = {"elapsed_s": elapsed_s, "gpu_elapsed_s": 0.0, "chunks": 1, "chunks_done": 1, "raw_input_bytes": total_raw, "prompt_tokens": 0, "completion_tokens": 0, "saw_thinking": False, "mode": eff_mode, "model_id": profile.model_id, "tier": profile.tier, "deep": False, **honest}
    if emit_telemetry:
        _emit_tool_telemetry("read", profile, status="ok", deep=False, elapsed_s=elapsed_s, gpu_elapsed_s=0.0, verified_count=len(items_out), flagged_count=0, quota=honest, mode=eff_mode, chunks=1, completed_chunks=1, prompt_tokens=0, completion_tokens=0)
    return resp


def _sync_budget_s() -> float:
    return env_float("APPRENTICE_SYNC_BUDGET_S", SYNC_TURN_BUDGET_S, minimum=15.0)


def _quota_dict(net_tok: int, wtok: int, base_tok: int) -> dict[str, int]:
    """Standard 5-key honest quota telemetry dict."""
    return {
        "net_tokens_saved": net_tok, "weighted_tokens_saved": wtok, "native_baseline_tokens": base_tok,
        "cloud_tokens_saved_est": max(0, net_tok), "cloud_baseline_tokens_est": base_tok,
    }


def _kv_slot_limit(profile: ModelProfile, *, max_output_tokens: int | None = None) -> int | None:
    """Per-slot unified-KV input ceiling when >1 concurrent slot shares VRAM (None on non-unified backends)."""
    eff_slots = get_effective_slots(profile, deep=False)
    if not getattr(profile, "kv_is_unified", True) or eff_slots <= 1:
        return None
    max_out, _in_b, _margin = compute_context_budgets(profile, deep=False)
    eff_out = min(max_out, int(max_output_tokens)) if (max_output_tokens and max_output_tokens > 0) else max_out
    return unified_slot_cap(profile.context_length, eff_slots, eff_out)


def _plan_kv_safe(
    profile: ModelProfile, *, prompt: str, context_items: list[tuple[Path, tuple[int, int] | None]],
    repo_root: Path | None, include_git_diff: bool, deep: bool, precomputed_diff: str,
    multi_slot: bool = False, max_output_tokens: int | None = None,
) -> ExecutionPlan:
    """Build ExecutionPlan and automatically re-split if a single chunk exceeds shared unified-KV slot share."""
    kw = dict(prompt=prompt, context_items=context_items, repo_root=repo_root, include_git_diff=include_git_diff, deep=deep, precomputed_diff=precomputed_diff, max_output_tokens=max_output_tokens)
    plan = build_execution_plan(profile, multi_slot=multi_slot, **kw)
    kv_lim = None if deep else _kv_slot_limit(profile, max_output_tokens=max_output_tokens)
    if plan.allowed and kv_lim and len(plan.chunks) == 1 and plan.chunks[0].est_tokens > kv_lim:
        plan = build_execution_plan(profile, multi_slot=True, **kw)
    return plan


def _turn_budget_margin(latencies: list[float], *, default_s: float = 22.0) -> float:
    """Remaining-budget margin before starting another sync chunk/subtask (6s..22s)."""
    avg_s = (sum(latencies) / len(latencies)) if latencies else float(default_s)
    return max(6.0, min(22.0, avg_s * 0.75))


def _with_sync_gpu_gate(
    deep: bool, fn: Callable[[], dict[str, Any]], *, max_slots: int = 1, turn_deadline: float | None = None,
) -> dict[str, Any]:
    """Acquire foreground GPU slot permit (shared <=max_slots for STANDARD; exclusive for deep) within end-to-end budget."""
    mgr = get_sprint_manager()
    wait_cap = max(25.0, min(45.0, _sync_budget_s() * 0.60))
    if turn_deadline is not None:
        wait_cap = min(wait_cap, max(5.0, turn_deadline - time.perf_counter() - 5.0))
    slot_cap = 1 if deep else max(1, int(max_slots))
    ok, owner = mgr.acquire_gpu_batch(priority=0, is_deep=deep, timeout_s=wait_cap, slots=1, max_slots=slot_cap)
    if not ok:
        record_telemetry_event({"tool": "gate", "status": "busy", "deep": deep})
        return {
            "status": "busy", "error": f"Local GPU gate occupied by active {owner} job past {wait_cap:.0f}s wait cap.",
            "active_jobs": mgr.list_jobs(),
            "retry_hint": "Pass async_job=True to queue behind the active job, or call apprentice_runtime(action='collect').",
        }
    try:
        return fn()
    finally:
        mgr.release_gpu_batch(slots=1, is_deep=deep)


def _run_bounded_pool(
    count: int, workers: int, fn: Callable[[int], dict[str, Any]], *, deep: bool,
    deadline: float | None, get_lat: Callable[[dict[str, Any]], float],
    on_err: Callable[[int, Exception], dict[str, Any] | None],
    default_margin_s: float = 22.0, slot_mgr: Any = None, slot_cap: int = 1, slot_priority: int = 0,
) -> tuple[dict[int, dict[str, Any]], int, str | None]:
    """FIRST_COMPLETED sliding-window worker pool with turn-budget guard, dynamic slot permits, and partial-safe collection."""
    results: dict[int, dict[str, Any]] = {}
    completed_lat: list[float] = []
    next_idx, stop_reason = 0, None
    use_permits = slot_mgr is not None and not deep and workers > 1
    base_free = True
    extra_held = 0
    try:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            in_flight: dict[Future[dict[str, Any]], tuple[int, bool]] = {}

            def _launch() -> None:
                nonlocal next_idx, stop_reason, base_free, extra_held
                while next_idx < count and len(in_flight) < workers:
                    if deadline is not None and not deep and len(results) >= 1:
                        if (deadline - time.perf_counter()) < _turn_budget_margin(completed_lat, default_s=default_margin_s):
                            stop_reason = "turn_budget"
                            return
                    used_extra = False
                    if use_permits:
                        if base_free:
                            base_free = False
                        elif slot_mgr.try_acquire_gpu_slot(max_slots=slot_cap, priority=slot_priority):
                            used_extra = True
                            extra_held += 1
                        else:
                            return
                    idx = next_idx
                    next_idx += 1
                    in_flight[ex.submit(fn, idx)] = (idx, used_extra)

            _launch()
            while in_flight:
                done, _ = wait(list(in_flight.keys()), return_when=FIRST_COMPLETED)
                for fut in done:
                    idx, used_extra = in_flight.pop(fut)
                    if use_permits:
                        if used_extra:
                            extra_held = max(0, extra_held - 1)
                            slot_mgr.release_gpu_batch(slots=1, is_deep=False)
                        else:
                            base_free = True
                    try:
                        res = fut.result()
                        results[idx] = res
                        completed_lat.append(get_lat(res))
                    except Exception as exc:
                        fb = on_err(idx, exc)
                        if fb is not None:
                            results[idx] = fb
                _launch()
    finally:
        while extra_held > 0 and slot_mgr is not None:
            extra_held -= 1
            slot_mgr.release_gpu_batch(slots=1, is_deep=False)
    return results, next_idx, stop_reason


def _run_chunks_bounded(
    profile: ModelProfile, plan: ExecutionPlan, *, system_prompt: str, build_user_msg: Callable[[int], str],
    deep: bool, workers: int, turn_deadline: float | None = None, ema_workers: int = 1,
    response_format: dict[str, Any] | Callable[[int], dict[str, Any] | None] | None = None,
    slot_priority: int = 0,
) -> dict[str, Any]:
    """Execute planned chunks via FIRST_COMPLETED dispatch gate with partial-safe collection."""
    n = len(plan.chunks)
    eff_w = 1 if (deep or n <= 1) else max(1, min(workers, n))
    per_req_to = max(90.0, min(240.0, plan.predicted_eta_s * 2.0 + 30.0)) if deep else max(25.0, min(90.0, plan.predicted_eta_s * 2.2 + 15.0))
    errors, uncovered = [], []
    mgr = get_sprint_manager()

    def _one(idx: int) -> dict[str, Any]:
        req_to = max(15.0, min(per_req_to, turn_deadline - time.perf_counter() + 5.0)) if (turn_deadline is not None and not deep) else per_req_to
        rf = response_format(idx) if callable(response_format) else response_format
        kw = {"response_format": rf} if (rf is not None and not deep) else {}
        live_w = max(eff_w, ema_workers, mgr.active_slots())
        cr = chat_completion(
            profile, system_prompt=system_prompt, user_prompt=build_user_msg(idx),
            max_tokens=plan.max_output_tokens, deep=deep, timeout_s=req_to, workers=live_w, **kw,
        )
        return {**cr, "chunk_idx": idx}

    def _on_err(idx: int, exc: Exception) -> None:
        err_s = str(exc)
        is_to = "timed out" in err_s.lower()
        errors.append({"chunk": idx + 1, "status": "timeout" if is_to else "error", "error": err_s})
        uncovered.extend(plan.chunks[idx].slices)
        if is_to:
            record_profile_timeout(profile, prompt_tokens=plan.chunks[idx].est_tokens, elapsed_s=per_req_to, workers=max(eff_w, ema_workers, mgr.active_slots()))
        return None

    use_slot_mgr = mgr if (eff_w > 1 and not deep and ema_workers <= 1) else None
    results, next_idx, stop_reason = _run_bounded_pool(
        n, eff_w, _one, deep=deep, deadline=turn_deadline,
        get_lat=lambda cr: float(cr.get("elapsed_s") or 20.0), on_err=_on_err,
        default_margin_s=plan.predicted_eta_s or 22.0, slot_mgr=use_slot_mgr, slot_cap=workers, slot_priority=slot_priority,
    )
    for rem_i in range(next_idx, n):
        uncovered.extend(plan.chunks[rem_i].slices)
    return {
        "results": [results[i] for i in sorted(results)], "chunks_done": len(results), "chunks_total": n,
        "errors": errors, "uncovered_slices": list(dict.fromkeys(uncovered)),
        "stop_reason": stop_reason or (errors[0]["status"] if errors else None),
    }


def _resolve_repo(repo: str | None, files: list[str] | None = None) -> Path | None:
    if not repo or not repo.strip():
        return None
    raw, inferred = repo.strip(), None
    if raw in {".", "./"} and files:
        for f in files:
            fp = Path(str(f).split("#", 1)[0]).expanduser()
            if fp.is_absolute():
                cur = fp.parent.resolve(strict=False)
                inferred = next((a for a in (cur, *cur.parents) if (a / ".git").exists()), cur)
                break
    p = inferred if inferred is not None else Path(raw).expanduser().resolve(strict=False)
    if sec := inspect_path_security(p):
        raise SafetyFirewallError(f"[SAFETY_FIREWALL] {sec}")
    if not p.is_dir():
        raise SafetyFirewallError(f"[MISSING_REPO] Repository directory not found: {p}")
    if inferred is None and raw in {".", "./"} and (p / "plugin.json").is_file() and files:
        if any(not (p / str(f).split("#", 1)[0]).exists() for f in files):
            raise SafetyFirewallError("[MISSING_REPO] repo='.' resolves to Apprentice plugin dir; pass the absolute workspace path.")
    return p


def _collect_structured_chunks(
    plan: ExecutionPlan,
    run_out: dict[str, Any],
    *,
    source_paths: list[Path],
    repo_root: Path | None,
    diff_txt: str,
) -> dict[str, Any]:
    """Parse, verify, and score chunk outputs without masking invalid JSON as `ok`."""
    all_items: list[Any] = []
    summaries: list[str] = []
    open_qs: list[str] = []
    raw_fallbacks: list[str] = []
    errors = list(run_out["errors"])
    uncovered = list(run_out["uncovered_slices"])
    total_prompt_tok = total_comp_tok = parsed_chunks = 0
    parse_ok = True
    ctx_truncated = False

    for pos, cr in enumerate(run_out["results"]):
        cidx = int(cr.get("chunk_idx", pos))
        total_prompt_tok += cr["prompt_tokens"]
        total_comp_tok += cr["completion_tokens"]
        if cr.get("context_truncated_by_server"):
            ctx_truncated = True
            parse_ok = False
            errors.append({
                "chunk": cidx + 1, "status": "context_truncated_by_server",
                "error": f"Server truncated prompt to {cr['prompt_tokens']} tokens; refusing hallucinated anchors.",
            })
            if 0 <= cidx < len(plan.chunks):
                uncovered.extend(plan.chunks[cidx].slices)
            continue
        parsed = parse_structured_response(cr["content"])
        if parsed["parsed_json"]:
            parsed_chunks += 1
            if parsed["summary"]:
                summaries.append(parsed["summary"])
            chunk_files = _extract_chunk_files(plan.chunks[cidx].slices) if 0 <= cidx < len(plan.chunks) else []
            for it in parsed["items"]:
                if isinstance(it, dict):
                    bound_f = _bind_chunk_file(it.get("file"), chunk_files)
                    all_items.append({**it, "file": bound_f} if bound_f != it.get("file") else it)
                else:
                    all_items.append(it)
            open_qs.extend(str(q) for q in parsed["open_questions"] if q)
        else:
            parse_ok = False
            fr = str(cr.get("finish_reason") or "unknown")
            err_msg = "Output truncated before valid JSON completion." if fr == "length" else "Model response was not valid structured JSON."
            errors.append({"chunk": cidx + 1, "status": "invalid_json", "finish_reason": fr, "error": err_msg})
            if 0 <= cidx < len(plan.chunks):
                uncovered.extend(plan.chunks[cidx].slices)
            if parsed.get("raw_fallback"):
                raw_fallbacks.append(parsed["raw_fallback"])

    dedup_items, seen_item_keys = [], set()
    for it in all_items:
        if isinstance(it, dict):
            k = (str(it.get("file") or ""), int(it.get("start_line") or 0), int(it.get("end_line") or 0), str(it.get("finding") or "").strip().lower())
            if k in seen_item_keys:
                continue
            seen_item_keys.add(k)
        dedup_items.append(it)
    virtual_sources = {"working_tree.patch": diff_txt.splitlines()} if diff_txt.strip() else {}
    grounding = verify_grounded_items(
        dedup_items, source_paths=source_paths, repo_root=repo_root, virtual_sources=virtual_sources
    )
    done_cnt, tot_cnt = run_out["chunks_done"], run_out["chunks_total"]
    fail_reason = "context_truncated_by_server" if ctx_truncated else "invalid_json"
    if done_cnt == tot_cnt and not run_out["errors"] and parse_ok:
        status, stop_reason = "ok", None
    elif parsed_chunks > 0:
        status, stop_reason = "partial", run_out["stop_reason"] or (fail_reason if not parse_ok else "partial")
    else:
        stop_reason = run_out["stop_reason"] or (fail_reason if not parse_ok else "error")
        status = stop_reason if (done_cnt == 0 and run_out["errors"]) else "error"
    summary_txt = redact_secrets(" ".join(summaries).strip() or (
        "Server silently truncated prompt context." if ctx_truncated
        else ("Model output was not valid structured JSON." if not parse_ok else "")
    ))
    clean_qs = [redact_secrets(q) for q in open_qs if q.strip().lower() not in {"none", "n/a", "[tbd: none]", "[tbd: n/a]"}]
    return {
        "status": status, "stop_reason": stop_reason, "summary": summary_txt, "grounding": grounding,
        "parse_ok": parse_ok, "parsed_chunks": parsed_chunks, "context_truncated_by_server": ctx_truncated,
        "open_questions": list(dict.fromkeys(clean_qs)),
        "raw_fallback": redact_secrets("\n---\n".join(raw_fallbacks)[:2400]) if raw_fallbacks else None,
        "errors": errors, "uncovered_slices": list(dict.fromkeys(uncovered)),
        "done_cnt": done_cnt, "tot_cnt": tot_cnt, "prompt_tokens": total_prompt_tok,
        "completion_tokens": total_comp_tok,
    }


def _attach_chunk_errors(target: dict[str, Any], col: dict[str, Any]) -> None:
    """Attach standardized stop_reason, uncovered_slices, errors, retry_hint, and raw_fallback."""
    if col["status"] != "ok":
        target["stop_reason"] = col["stop_reason"]
        if col["uncovered_slices"]:
            target["uncovered_slices"] = col["uncovered_slices"]
        if col["errors"]:
            target["errors"] = col["errors"]
        target["retry_hint"] = RETRY_HINT
    if col["raw_fallback"]:
        target["raw_fallback"] = col["raw_fallback"]


def _execute_single_read(
    profile: ModelProfile, *, task: str, mode: str = "auto", files: list[str] | None = None,
    repo: str | None = None, include_git_diff: bool = False, deep: bool = False,
    is_async: bool = False, inner_workers: int | None = None, ema_workers: int = 1,
    turn_deadline: float | None = None, emit_telemetry: bool = True,
) -> dict[str, Any]:
    repo_root = _resolve_repo(repo, files)
    context_items = resolve_context_items(files or [], repo_root=repo_root, require_exists=True)
    eff_mode = _resolve_read_mode(mode, task, context_items, include_git_diff, deep)

    cache_key = None if include_git_diff else _read_cache_key(profile, eff_mode, deep, task, context_items, repo_root)
    cached = _cache_get(cache_key)
    if cached is not None:
        cached["cached"] = True
        if isinstance(cached.get("metrics"), dict):
            cached["metrics"].update({"elapsed_s": 0.0, "gpu_elapsed_s": 0.0, "cached": True})
        if emit_telemetry:
            g = cached.get("grounding") or {}
            _emit_tool_telemetry(
                "read", profile, status="ok", deep=deep, elapsed_s=0.0, gpu_elapsed_s=0.0,
                verified_count=g.get("verified_count", 0), flagged_count=g.get("flagged_count", 0),
                mode=eff_mode, cached=True,
            )
        return cached

    if eff_mode in {"outline", "sieve"} and context_items and not include_git_diff:
        fast_resp = _execute_cpu_fast_read(
            profile, eff_mode=eff_mode, context_items=context_items, repo_root=repo_root,
            is_async=is_async, emit_telemetry=emit_telemetry,
        )
        _cache_put(cache_key, fast_resp)
        return fast_resp

    diff_txt = capture_git_diff(repo_root, tier=profile.tier) if (include_git_diff and repo_root is not None) else ""
    eff_slots = inner_workers if inner_workers is not None else get_effective_slots(profile, deep=deep)
    fast_vram = (not deep) and (profile.tier in {"M", "L"}) and float(getattr(profile, "tg_tok_s", 0.0) or 0.0) >= 35.0
    mode_out = (1280 if fast_vram else 768) if (eff_mode == "answer" and not deep) else None
    plan = _plan_kv_safe(
        profile, prompt=task, context_items=context_items, repo_root=repo_root,
        include_git_diff=include_git_diff, deep=deep, precomputed_diff=diff_txt,
        multi_slot=(ema_workers > 1), max_output_tokens=mode_out,
    )
    if not plan.allowed:
        if emit_telemetry:
            record_telemetry_event({"tool": "read", "mode": eff_mode, "status": "handoff_to_cloud", "deep": deep, "tier": profile.tier})
        return _handoff_resp(profile, plan.handoff_reason)

    prefiltered = None if (deep or include_git_diff) else _prefilter_plan_chunks(plan, task, eff_mode)
    chunk_bytes = max((ch.raw_bytes for ch in plan.chunks), default=plan.raw_input_bytes)
    n_files = max(1, len({p for p, _ in context_items}))
    max_items, plan.max_output_tokens = _adaptive_read_budget(
        chunk_bytes, eff_mode, deep, plan.max_output_tokens, total_chunks=len(plan.chunks),
        fast_vram=fast_vram, file_count=n_files, exhaustive=bool(_EXHAUSTIVE_RE.search(task)),
    )
    t0 = time.perf_counter()

    def _msg(i: int) -> str:
        ch = plan.chunks[i]
        src = f"SOURCE CONTEXT:\n{ch.text}\n\n" if ch.text else ""
        chk = f"CHUNK: {ch.chunk_index}/{ch.total_chunks}\n" if ch.total_chunks > 1 else ""
        cov = " Cover EVERY file in === FILE: ===." if len(_extract_chunk_files(ch.slices)) >= 2 else ""
        return f"{src}{chk}LIMIT: Return at most {max_items} concise highest-signal items.{cov}\nTASK: {task}\n"

    sys_prompt, rf_for_chunk = _plan_structured_contract(plan, base_prompt=READ_SYSTEM_PROMPT, single_prompt=_READ_SYSTEM_PROMPT_SINGLE, severities=["info", "warn", "error"])
    run_out = _run_chunks_bounded(profile, plan, system_prompt=sys_prompt, build_user_msg=_msg, deep=deep, workers=eff_slots, turn_deadline=turn_deadline, ema_workers=ema_workers, response_format=rf_for_chunk, slot_priority=(1 if is_async else 0))
    col = _collect_structured_chunks(plan, run_out, source_paths=[p for p, _ in context_items], repo_root=repo_root, diff_txt=diff_txt)
    elapsed_s = round(time.perf_counter() - t0, 3)
    grounding = col["grounding"]
    raw_items = grounding["items"]
    single_file = _single_file_label(raw_items)
    if col["status"] in {"ok", "partial"}:
        hunks = _extract_multi_snippets(raw_items, context_items, repo_root) if fast_vram else ([s] if (s := _extract_top_snippet(raw_items, context_items, repo_root, eff_mode=eff_mode, raw_bytes=plan.raw_input_bytes)) else [])
    else:
        hunks = []
    markers = _scan_query_markers(task, context_items, repo_root)

    resp: dict[str, Any] = {
        "status": col["status"], "mode": eff_mode, "summary": col["summary"],
        **({"file": single_file} if single_file else {}),
        "items": _compact_items(raw_items, single_file=single_file), "open_questions": col["open_questions"],
        **({"markers": markers} if markers else {}),
        **({"snippet": hunks[0]} if hunks else {}),
        **({"snippets": hunks[1:]} if len(hunks) >= 2 else {}),
        **({"prefiltered_chunks": prefiltered} if prefiltered else {}),
        "grounding": {"parsed_json": col["parse_ok"], "verified_count": grounding["verified_count"], "flagged_count": grounding["flagged_count"], "verified_pct": grounding["verified_pct"], "verify_ms": grounding["elapsed_ms"]},
    }
    _attach_chunk_errors(resp, col)
    if not include_git_diff and len(context_items) == 1 and plan.raw_input_bytes < GPU_SINGLE_FILE_FLOOR_BYTES:
        resp["hint"] = "native_cheaper"

    f_cov = len({str(it.get("file") or "") for it in raw_items if it.get("verified")})
    honest = _compute_honest_read_metrics(plan.raw_input_bytes, parsed_chunks=col["parsed_chunks"], tot_cnt=col["tot_cnt"], resp_wire_obj=resp, eff_mode=eff_mode, has_snippet=bool(hunks), is_async=is_async, files_covered=f_cov, total_files=n_files)
    resp["metrics"] = {"elapsed_s": elapsed_s, "gpu_elapsed_s": elapsed_s, "chunks": col["tot_cnt"], "chunks_done": col["done_cnt"], "raw_input_bytes": plan.raw_input_bytes, "prompt_tokens": col["prompt_tokens"], "completion_tokens": col["completion_tokens"], "saw_thinking": any(cr.get("saw_thinking") for cr in run_out["results"]), "mode": eff_mode, "model_id": profile.model_id, "tier": profile.tier, "deep": deep, **honest}
    if emit_telemetry:
        _emit_tool_telemetry("read", profile, status=col["status"], deep=deep, elapsed_s=elapsed_s, gpu_elapsed_s=elapsed_s, verified_count=grounding["verified_count"], flagged_count=grounding["flagged_count"], quota=honest, mode=eff_mode, chunks=col["tot_cnt"], completed_chunks=col["done_cnt"], prompt_tokens=col["prompt_tokens"], completion_tokens=col["completion_tokens"])
    if col["status"] == "ok":
        _cache_put(cache_key, resp)
    return resp


def _try_cpu_fast_mode(
    task: str, mode: str, files: list[str] | None, repo: str | None, include_git_diff: bool, deep: bool,
) -> str | None:
    """Return 'outline' or 'sieve' if request resolves to a 0-GPU CPU fast-path, else None."""
    if not files or include_git_diff or deep:
        return None
    rr = _resolve_repo(repo, files)
    ci = resolve_context_items(files, repo_root=rr, require_exists=True)
    pre_m = _resolve_read_mode(mode, task or "", ci, False, False)
    return pre_m if pre_m in {"outline", "sieve"} else None


def _norm_subtask(
    it: dict[str, Any], task: str, mode: str, files: list[str] | None, repo: str | None, include_git_diff: bool, deep: bool,
) -> tuple[str, str, list[str] | None, str | None, bool, bool]:
    return (
        str(it.get("task") or task).strip(), str(it.get("mode") or mode),
        it.get("files") if it.get("files") is not None else files, it.get("repo") or repo,
        bool(it.get("include_git_diff", include_git_diff)), bool(it.get("deep", deep)),
    )


def run_read(
    *, task: str = "", mode: str = "auto", tasks: list[dict[str, Any]] | None = None,
    files: list[str] | None = None, repo: str | None = None, include_git_diff: bool = False,
    deep: bool = False, async_job: bool = False, api_url: str | None = None,
) -> dict[str, Any]:
    """Map, extract, or sieve files/slices/diffs — supports CPU fast-paths & 1-turn Agile-Sprint `tasks=[...]`."""
    m_norm = (mode or "auto").strip().lower()
    if m_norm not in _VALID_READ_MODES:
        raise ValueError(f"Unknown mode '{mode}'. Use: auto, answer, map, outline, sieve.")

    # Pure-CPU outline/sieve (single OR tasks=[...], sync OR async) bypasses GPU gate and works OFFLINE
    if not tasks:
        pre_m = _try_cpu_fast_mode(task, m_norm, files, repo, include_git_diff, deep)
        if pre_m:
            prof_cpu = discover_backend(api_url=api_url, timeout_s=0.15)
            res_cpu = _execute_single_read(prof_cpu, task=task or pre_m, mode=pre_m, files=files, repo=repo, include_git_diff=False, deep=False, is_async=async_job)
            return get_sprint_manager().register_instant_job("read", res_cpu) if async_job else res_cpu

    norm_tasks = [_norm_subtask(it, task, m_norm, files, repo, include_git_diff, deep) for it in tasks] if tasks else []
    if norm_tasks:
        cpu_modes = [_try_cpu_fast_mode(*nt) for nt in norm_tasks]
        if all(cm is not None for cm in cpu_modes):
            t0 = time.perf_counter()
            prof_cpu = discover_backend(api_url=api_url, timeout_s=0.15)
            ordered = [
                _execute_single_read(prof_cpu, task=st or str(cm), mode=str(cm), files=sf, repo=sr, include_git_diff=False, deep=False, is_async=async_job, emit_telemetry=False)
                for (st, _sm, sf, sr, _sd, _sdp), cm in zip(norm_tasks, cpu_modes)
            ]
            elapsed_s = round(time.perf_counter() - t0, 4)
            ok_cnt = sum(1 for r in ordered if r.get("status") == "ok")
            net_tok = sum(int((r.get("metrics") or {}).get("net_tokens_saved") or 0) for r in ordered)
            nat_base = sum(int((r.get("metrics") or {}).get("native_baseline_tokens") or 0) for r in ordered)
            _emit_tool_telemetry("read", prof_cpu, status="ok" if ok_cnt == len(norm_tasks) else "partial", deep=False, elapsed_s=elapsed_s, gpu_elapsed_s=0.0, verified_count=sum(int((r.get("grounding") or {}).get("verified_count") or 0) for r in ordered), flagged_count=0, quota=_quota_dict(net_tok, net_tok, nat_base), mode=m_norm, subtasks=len(norm_tasks), completed=ok_cnt)
            if async_job:
                mgr_cpu = get_sprint_manager()
                subs_cpu = [mgr_cpu.register_instant_job(f"read[{idx}]", r) for idx, r in enumerate(ordered, start=1)]
                return {"status": "sprint_submitted", "job_ids": [j["job_id"] for j in subs_cpu], "jobs": subs_cpu, "max_slots": 0, "tier": prof_cpu.tier, "cpu_instant": True}
            return {"status": "ok" if ok_cnt == len(norm_tasks) else "partial", "sprint_count": len(ordered), "total_tasks": len(norm_tasks), "parallel_slots": 0, "elapsed_s": elapsed_s, "results": ordered}

    profile = discover_backend(api_url=api_url)
    if profile.state != "ONLINE_READY":
        return _offline_resp(profile)
    mgr, eff_slots = get_sprint_manager(), get_effective_slots(profile, deep=deep)
    if norm_tasks:
        if async_job:
            batch_items = [(f"read[{idx}]", lambda ow, st=st, sm=sm, sf=sf, sr=sr, sd=sd, sdp=sdp: _execute_single_read(profile, task=st, mode=sm, files=sf, repo=sr, include_git_diff=sd, deep=sdp, is_async=True, inner_workers=(1 if ow > 1 else None), ema_workers=ow), sdp) for idx, (st, sm, sf, sr, sd, sdp) in enumerate(norm_tasks, start=1)]
            submitted = mgr.submit_batch(batch_items, max_slots=eff_slots, get_slots=lambda d: get_effective_slots(profile, deep=d))
            return {"status": "sprint_submitted", "job_ids": [j["job_id"] for j in submitted], "jobs": submitted, "max_slots": eff_slots, "tier": profile.tier}

        any_deep = deep or any(sdp for *_, sdp in norm_tasks)
        t0, deadline = time.perf_counter(), time.perf_counter() + _sync_budget_s()

        def _sync_fanout() -> dict[str, Any]:
            workers = 1 if any_deep else max(1, min(eff_slots, len(norm_tasks)))
            def _exec(i: int) -> dict[str, Any]:
                st, sm, sf, sr, sd, sdp = norm_tasks[i]
                return _execute_single_read(profile, task=st, mode=sm, files=sf, repo=sr, include_git_diff=sd, deep=sdp, is_async=False, inner_workers=(1 if workers > 1 else None), ema_workers=workers, turn_deadline=deadline, emit_telemetry=False)
            results, next_i, stop_reason = _run_bounded_pool(len(norm_tasks), workers, _exec, deep=any_deep, deadline=deadline, get_lat=lambda r: float((r.get("metrics") or {}).get("elapsed_s") or 20.0), on_err=lambda _i, exc: {"status": "timeout" if "timed out" in str(exc).lower() else "error", "error": str(exc), "retry_hint": RETRY_HINT}, slot_mgr=(mgr if (workers > 1 and not any_deep) else None), slot_cap=eff_slots, slot_priority=0)
            ordered = [results[i] for i in sorted(results)]
            ok_cnt, part_cnt = sum(1 for r in ordered if r.get("status") == "ok"), sum(1 for r in ordered if r.get("status") == "partial")
            remaining = sorted(set(list(range(next_i, len(norm_tasks))) + [i for i, r in results.items() if r.get("status") != "ok"]))
            status = "ok" if (ok_cnt == len(norm_tasks) and not remaining) else ("partial" if (ok_cnt + part_cnt) > 0 else (ordered[0].get("status", "error") if ordered else "error"))
            elapsed_s = round(time.perf_counter() - t0, 3)
            net_tok = sum(int((r.get("metrics") or {}).get("net_tokens_saved") or 0) for r in ordered)
            wtok = sum(int((r.get("metrics") or {}).get("weighted_tokens_saved") or 0) for r in ordered)
            nat_base = sum(int((r.get("metrics") or {}).get("native_baseline_tokens") or 0) for r in ordered)
            gpu_s = elapsed_s if any(float((r.get("metrics") or {}).get("gpu_elapsed_s") or 0.0) > 0.0 for r in ordered) else 0.0
            _emit_tool_telemetry("read", profile, status=status, deep=any_deep, elapsed_s=elapsed_s, gpu_elapsed_s=gpu_s, verified_count=sum(int((r.get("grounding") or {}).get("verified_count") or 0) for r in ordered), flagged_count=sum(int((r.get("grounding") or {}).get("flagged_count") or 0) for r in ordered), quota=_quota_dict(net_tok, wtok, nat_base), mode=m_norm, subtasks=len(norm_tasks), completed=ok_cnt)
            out: dict[str, Any] = {"status": status, "sprint_count": len(ordered), "total_tasks": len(norm_tasks), "parallel_slots": workers, "elapsed_s": elapsed_s, "results": ordered}
            if remaining:
                out.update({"remaining_tasks": remaining, "stop_reason": stop_reason or status, "retry_hint": RETRY_HINT})
            return out

        return _with_sync_gpu_gate(any_deep, _sync_fanout, max_slots=eff_slots, turn_deadline=deadline)

    if not task.strip():
        raise ValueError("Either `task` or `tasks` must be provided to apprentice_read.")
    if async_job:
        return mgr.submit("read", lambda: _execute_single_read(profile, task=task, mode=m_norm, files=files, repo=repo, include_git_diff=include_git_diff, deep=deep, is_async=True), max_slots=eff_slots, exclusive=deep)
    turn_deadline = time.perf_counter() + _sync_budget_s()
    return _with_sync_gpu_gate(deep, lambda: _execute_single_read(profile, task=task, mode=m_norm, files=files, repo=repo, include_git_diff=include_git_diff, deep=deep, is_async=False, turn_deadline=turn_deadline), max_slots=eff_slots, turn_deadline=turn_deadline)


def _draft_tier_out_cap(profile: ModelProfile) -> int:
    """Target draft output ceiling by capability tier & context (removes 0.10*ctx starvation)."""
    if profile.tier in {"M", "L"}:
        return 3584
    return 3072 if profile.context_length >= 16384 else 2048


def _compute_draft_max_out(profile: ModelProfile, in_tok: int, *, shared_slot: bool) -> tuple[int, int]:
    """Compute (draft_max_out, eff_ctx_budget) honoring actual chunk input & unified-KV slot share."""
    eff_slots = max(1, get_effective_slots(profile, deep=False))
    kv_unified = bool(getattr(profile, "kv_is_unified", True))
    eff_ctx = int(profile.context_length / eff_slots) if (shared_slot and kv_unified and eff_slots > 1) else max(2048, int(profile.context_length))
    avail_out = max(512, eff_ctx - in_tok - ctx_safety_margin(eff_ctx) - 320)
    return min(_draft_tier_out_cap(profile), avail_out), eff_ctx


def _try_promote_new_target(repo_root: Path | None, target_file: str, code_text: str) -> tuple[str | None, str | None]:
    """Fail-closed promotion of a validated ok draft to a BRAND-NEW path inside repo_root (never overwrites)."""
    if repo_root is None or not target_file.strip():
        return None, None
    raw = Path(target_file)
    dst = raw.resolve(strict=False) if raw.is_absolute() else (repo_root / raw).resolve(strict=False)
    if not is_path_within(dst, repo_root) or ".git" in dst.parts or _has_unsafe_symlink_component(dst):
        return None, "unsafe_target_path"
    if inspect_path_security(dst, forbidden_segments=load_forbidden_segments(repo_root)):
        return None, "safety_blocked"
    if dst.exists():
        return None, "target_exists"
    try:
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(code_text, encoding="utf-8")
        return str(dst), None
    except OSError as exc:
        return None, f"write_failed:{exc.errno}"


def _execute_draft(
    profile: ModelProfile, *, target_file: str, prompt: str, context_files: list[str] | None = None,
    repo: str | None = None, staging_dir: str | None = None, smoke_cmd: list[str] | str | None = None,
    is_async: bool = False, shared_slot: bool = False, apply_on_ok: bool = False,
) -> dict[str, Any]:
    repo_root = _resolve_repo(repo)
    stage_root = resolve_staging_dir(staging_dir, repo_root=repo_root)
    safe_name = Path(target_file).name
    if not safe_name or safe_name in {".", ".."}:
        raise SafetyFirewallError(f"[STAGING_UNSAFE] Invalid target_file: {target_file!r}")
    out_path = (stage_root / safe_name).resolve(strict=False)
    if not is_path_within(out_path, stage_root):
        raise SafetyFirewallError(f"[STAGING_UNSAFE] Staged output escapes staging_dir: {target_file!r}")
    if sec := inspect_path_security(out_path):
        raise SafetyFirewallError(f"[SAFETY_FIREWALL] {sec}")
    context_items = resolve_context_items(context_files or [], repo_root=repo_root, require_exists=True)
    plan = build_execution_plan(profile, prompt=prompt, context_items=context_items, repo_root=repo_root, include_git_diff=False, deep=False, single_shot=True)
    if not plan.allowed:
        return {"status": "handoff_to_cloud", "reason": plan.handoff_reason}
    t0 = time.perf_counter()
    dropped_slices = [s for ch in plan.chunks[1:] for s in ch.slices] if len(plan.chunks) > 1 else []
    user_msg = f"TARGET FILE: {safe_name}\nTASK: {prompt}\n" + (f"\nREFERENCE CONTEXT:\n{plan.chunks[0].text}\n" if (plan.chunks and plan.chunks[0].text) else "")
    in_tok = plan.chunks[0].est_tokens if plan.chunks else plan.est_input_tokens
    draft_max_out, eff_ctx = _compute_draft_max_out(profile, in_tok, shared_slot=shared_slot)
    draft_to = max(60.0, min(210.0, (in_tok / max(50.0, profile.pp_tok_s)) + (draft_max_out / max(5.0, profile.tg_tok_s)) * 1.35 + 20.0))
    try:
        comp = chat_completion(profile, system_prompt=DRAFT_SYSTEM_PROMPT, user_prompt=user_msg, max_tokens=draft_max_out, deep=False, timeout_s=draft_to, workers=max(1, get_sprint_manager().active_slots()))
    except Exception as exc:
        st = "timeout" if "timed out" in str(exc).lower() else "error"
        record_telemetry_event({"tool": "draft", "status": st, "deep": False, "tier": profile.tier, "model_id": profile.model_id})
        return {"status": st, "error": str(exc), "retry_hint": RETRY_HINT}
    last_comp_tok, last_finish = int(comp.get("completion_tokens") or 0), str(comp.get("finish_reason") or "")
    code_text = extract_fenced_code(comp["content"])
    out_path.write_text(code_text, encoding="utf-8")
    validation = validate_staged_file(out_path, smoke_cmd=smoke_cmd, repo_root=repo_root, target_rel=target_file)
    healed, heal_err = False, ""
    was_trunc = _is_draft_truncated(last_finish, last_comp_tok, draft_max_out)
    m_min = re.search(r"(?:>=|at least)\s*(\d{2,3})\s*[-]?\s*lines?", prompt, re.I)
    min_req = min(250, int(m_min.group(1))) if m_min else 0
    too_short = bool(min_req >= 40 and len(code_text.splitlines()) < min_req)
    if was_trunc or too_short or not validation["syntax_ok"] or (validation["smoke"] and validation["smoke"].get("ran") and not validation["smoke"]["ok"]):
        sm = validation["smoke"] or {}
        err_detail = validation["syntax_error"] or "\n".join(p for p in (sm.get("stderr"), sm.get("stdout")) if p)[-2200:] or "smoke failed"
        fit_ctx = bool(plan.chunks and plan.chunks[0].text and (plan.chunks[0].est_tokens + (0 if was_trunc else estimate_tokens(code_text, code_heavy=True)) + draft_max_out + 512) <= eff_ctx)
        ctx_ref = f"\nREFERENCE CONTEXT:\n{plan.chunks[0].text}\n" if fit_ctx else "\n"
        if was_trunc:
            fix_prompt = f"Previous draft of `{safe_name}` was TRUNCATED at {len(code_text.splitlines())} lines (max_tokens limit). Rewrite the COMPLETE file concisely in <=140 lines (no test docstrings, compact assertions, keep all required cases).\nORIGINAL TASK: {prompt}{ctx_ref}"
        elif too_short and validation["syntax_ok"] and (not validation["smoke"] or validation["smoke"]["ok"]):
            fix_prompt = f"Previous draft of `{safe_name}` has {len(code_text.splitlines())} lines, below requested >= {min_req} lines. Expand into ONE complete fenced block >= {min_req} lines using ONLY verified facts, tables, and exact #L citations.\nORIGINAL TASK: {prompt}{ctx_ref}PREVIOUS DRAFT:\n````\n{code_text}\n````"
        else:
            fix_prompt = f"Fix the error in `{safe_name}` and return ONLY ONE complete fenced code block. Resolve repo paths via Path(os.environ.get('APPRENTICE_REPO_ROOT') or Path(__file__).resolve().parent.parent) and use only verified return keys/signatures from REFERENCE CONTEXT.\nORIGINAL TASK: {prompt}\nERROR:\n{err_detail}{ctx_ref}PREVIOUS CODE:\n```\n{code_text}\n```"
        try:
            comp2 = chat_completion(profile, system_prompt=DRAFT_SYSTEM_PROMPT, user_prompt=fix_prompt, max_tokens=draft_max_out, deep=False, timeout_s=draft_to, workers=max(1, get_sprint_manager().active_slots()))
            last_comp_tok, last_finish = int(comp2.get("completion_tokens") or 0), str(comp2.get("finish_reason") or "")
            code_text = extract_fenced_code(comp2["content"])
            out_path.write_text(code_text, encoding="utf-8")
            validation = validate_staged_file(out_path, smoke_cmd=smoke_cmd, repo_root=repo_root, target_rel=target_file)
            healed = bool(validation["syntax_ok"] and (not validation["smoke"] or validation["smoke"]["ok"]))
        except Exception as exc:
            heal_err = str(exc)
    elapsed_s = round(time.perf_counter() - t0, 3)
    draft_ok = bool(validation["syntax_ok"] and (not validation["smoke"] or validation["smoke"]["ok"]))
    written_path, apply_skip = _try_promote_new_target(repo_root, target_file, code_text) if (draft_ok and apply_on_ok) else (None, None)
    code_bytes = len(code_text.encode("utf-8"))
    outline = build_code_outline(out_path, repo_root=stage_root)["items"][:16] if (draft_ok and code_bytes > 0) else []
    code_tok, ctx_tok = (math.ceil(code_bytes / 3.5) if code_bytes > 0 else 0), int(plan.raw_input_bytes / 3.5)
    base_tok = code_tok + ctx_tok
    if draft_ok:
        wire_tok = math.ceil((len(prompt.encode("utf-8")) + len(json.dumps(outline, separators=(",", ":")))) / 3.4) + (160 if is_async else 75)
        net_tok, wtok = max(0, base_tok - wire_tok), max(0, (5 * code_tok) + ctx_tok - wire_tok)
    else:
        net_tok, wtok = 0, 0
    offload_pct = round(100.0 * net_tok / base_tok, 1) if (draft_ok and base_tok > 0) else (0.0 if not draft_ok else None)
    quota = _quota_dict(net_tok, wtok, base_tok)
    _emit_tool_telemetry("draft", profile, status="ok" if draft_ok else "needs_review", deep=False, elapsed_s=elapsed_s, gpu_elapsed_s=elapsed_s, verified_count=1 if draft_ok else 0, flagged_count=0 if draft_ok else 1, quota=quota)
    out: dict[str, Any] = {
        "status": "ok" if draft_ok else "needs_review", "staged_path": str(out_path),
        **({"written_path": written_path} if written_path else {}), **({"apply_skipped": apply_skip} if apply_skip else {}),
        "bytes": code_bytes, "lines": len(code_text.splitlines()), "healed": healed, "validation": validation,
        **({"outline": outline, "promote": f"Already written to '{written_path}'; verify & polish with surgical edit_file (never write_file rewrite)." if written_path else f"Promote via cp '{out_path}' '{target_file}' (+ surgical edit_file; never write_file rewrite)."} if draft_ok else {}),
        "metrics": {"elapsed_s": elapsed_s, "gpu_elapsed_s": elapsed_s, "net_savings_pct": offload_pct, "offload_savings_pct": offload_pct, "model_id": profile.model_id, "tier": profile.tier, **quota},
    }
    if heal_err:
        out["heal_error"] = heal_err
    if _is_draft_truncated(last_finish, last_comp_tok, draft_max_out):
        out["output_truncated"] = True
    if dropped_slices:
        out["context_truncated"], out["dropped_slices"] = True, dropped_slices
    return out


def _draft_needs_exclusive(
    profile: ModelProfile, prompt: str, context_files: list[str] | None, repo: str | None,
) -> bool:
    """Upgrade single-shot draft to exclusive GPU ownership if input + draft output exceeds unified-KV slot share."""
    eff_slots = get_effective_slots(profile, deep=False)
    if not getattr(profile, "kv_is_unified", True) or eff_slots <= 1:
        return False
    slot_lim = unified_slot_cap(profile.context_length, eff_slots, _draft_tier_out_cap(profile))
    est_bytes = 0
    if context_files:
        try:
            ci = resolve_context_items(context_files, repo_root=_resolve_repo(repo), require_exists=True)
        except SafetyFirewallError:
            ci = []
        for p, sl in ci:
            try:
                sz = p.stat().st_size
                est_bytes += min(sz, (sl[1] - sl[0] + 1) * 90) if sl is not None else sz
            except OSError:
                continue
    return (estimate_tokens(prompt) + int(est_bytes / 2.5) + 450) > slot_lim


def run_draft(
    *, target_file: str, prompt: str, context_files: list[str] | None = None, repo: str | None = None,
    staging_dir: str | None = None, smoke_cmd: list[str] | str | None = None, async_job: bool = True,
    apply_on_ok: bool = False, api_url: str | None = None,
) -> dict[str, Any]:
    """Draft isolated scratch code/tests/snippets with automatic syntax & smoke checks."""
    profile = discover_backend(api_url=api_url)
    if profile.state != "ONLINE_READY":
        return _offline_resp(profile)
    eff_slots = get_effective_slots(profile, deep=False)
    need_excl = _draft_needs_exclusive(profile, prompt, context_files, repo)
    shared = (eff_slots > 1) and not need_excl
    kw = dict(target_file=target_file, prompt=prompt, context_files=context_files, repo=repo, staging_dir=staging_dir, smoke_cmd=smoke_cmd, shared_slot=shared, apply_on_ok=apply_on_ok)
    if async_job:
        return get_sprint_manager().submit("draft", lambda: _execute_draft(profile, is_async=True, **kw), max_slots=eff_slots, exclusive=need_excl)
    turn_deadline = time.perf_counter() + _sync_budget_s()
    return _with_sync_gpu_gate(need_excl, lambda: _execute_draft(profile, is_async=False, **kw), max_slots=eff_slots, turn_deadline=turn_deadline)


def _execute_review(
    profile: ModelProfile, *, repo: str, files: list[str] | None = None, include_git_diff: bool = True,
    focus: str = "", deep: bool = False, is_async: bool = False, turn_deadline: float | None = None,
) -> dict[str, Any]:
    repo_root = _resolve_repo(repo)
    if repo_root is None:
        raise SafetyFirewallError("[MISSING_REPO] `repo` is required for apprentice_review.")
    context_items = resolve_context_items(files or [], repo_root=repo_root, require_exists=True)
    target_paths = [p for p, _ in context_items]
    unreviewed_files: list[str] = []
    if not target_paths and include_git_diff:
        target_paths = discover_changed_files(repo_root)
        untracked_inc, unreviewed_files = discover_untracked_files(repo_root, tier=profile.tier)
        context_items = [(p, None) for p in untracked_inc]

    # Step 1: Sub-second deterministic CPU truth checks ALWAYS run first
    cpu_checks = run_deterministic_review_checks(repo_root, target_paths)
    review_prompt = focus.strip() or "Review the working-tree diff and target files for logic defects, contract mismatches, safety hazards, or unhandled edge cases."
    diff_txt = capture_git_diff(repo_root, tier=profile.tier) if include_git_diff else ""
    diff_truncated = "\n... [diff truncated at " in diff_txt
    if diff_txt.strip() and not diff_truncated and context_items:
        rr = repo_root.resolve(strict=False)
        diff_files = set(re.findall(r"(?m)^\+\+\+ b/(.+)$", diff_txt))
        context_items = [(p, sl) for p, sl in context_items if sl is not None or not (is_path_within(p, rr) and p.resolve(strict=False).relative_to(rr).as_posix() in diff_files)]
    eff_slots = get_effective_slots(profile, deep=deep)
    plan = _plan_kv_safe(
        profile, prompt=review_prompt, context_items=context_items, repo_root=repo_root,
        include_git_diff=include_git_diff, deep=deep, precomputed_diff=diff_txt, multi_slot=False,
    )
    if not plan.allowed:
        record_telemetry_event({"tool": "review", "status": "handoff_to_cloud", "deep": deep, "tier": profile.tier})
        return {"status": "handoff_to_cloud", "reason": plan.handoff_reason, "cpu_checks": cpu_checks}

    t0 = time.perf_counter()

    def _msg(i: int) -> str:
        ch = plan.chunks[i]
        src = f"CONTEXT & DIFF:\n{ch.text}\n\n" if ch.text else ""
        chk = f"CHUNK: {ch.chunk_index}/{ch.total_chunks}\n" if ch.total_chunks > 1 else ""
        al = f"CPU CHECK ALERTS: syntax_errors={len(cpu_checks['py_syntax_errors'])}, secrets={len(cpu_checks['secret_hits'])}\n" if not cpu_checks["ok"] else ""
        return f"{src}{chk}{al}REVIEW FOCUS: {review_prompt}\n"

    sys_prompt, rf_for_chunk = _plan_structured_contract(plan, base_prompt=REVIEW_SYSTEM_PROMPT, single_prompt=_REVIEW_SYSTEM_PROMPT_SINGLE, severities=["warn", "error"])
    run_out = _run_chunks_bounded(profile, plan, system_prompt=sys_prompt, build_user_msg=_msg, deep=deep, workers=eff_slots, turn_deadline=turn_deadline, response_format=rf_for_chunk, slot_priority=(1 if is_async else 0))
    col = _collect_structured_chunks(plan, run_out, source_paths=target_paths, repo_root=repo_root, diff_txt=diff_txt)
    elapsed_s = round(time.perf_counter() - t0, 3)
    grounding = col["grounding"]
    raw_findings = grounding["items"]
    suppressed_info = sum(1 for it in raw_findings if str(it.get("severity") or "info").lower() == "info")
    kept = [it for it in raw_findings if str(it.get("severity") or "info").lower() != "info"]
    kept.sort(key=lambda it: (0 if str(it.get("severity") or "").lower() in {"error", "critical", "high"} else 1, 0 if it.get("verified") else 1))
    more_findings, kept = max(0, len(kept) - 6), kept[:6]
    vc_kept = sum(1 for it in kept if it.get("verified"))
    fc_kept, single_f = len(kept) - vc_kept, _single_file_label(kept)
    out: dict[str, Any] = {
        "status": col["status"], "cpu_checks": cpu_checks, "summary": col["summary"],
        **({"file": single_f} if single_f else {}),
        "findings": _compact_items(kept, single_file=single_f), "open_questions": col["open_questions"],
        **({"suppressed_info_count": suppressed_info} if suppressed_info else {}),
        **({"more_findings": more_findings} if more_findings else {}),
        "grounding": {"parsed_json": col["parse_ok"], "verified_count": vc_kept, "flagged_count": fc_kept, "verified_pct": round(100.0 * vc_kept / len(kept), 1) if kept else None, "verify_ms": grounding["elapsed_ms"]},
    }
    _attach_chunk_errors(out, col)
    if unreviewed_files:
        out["unreviewed_files"] = unreviewed_files
    if diff_truncated:
        out["diff_truncated"] = True
    honest = _compute_honest_read_metrics(plan.raw_input_bytes, parsed_chunks=col["parsed_chunks"], tot_cnt=col["tot_cnt"], resp_wire_obj=out, eff_mode="review", has_snippet=True, is_async=is_async)
    out["metrics"] = {"elapsed_s": elapsed_s, "gpu_elapsed_s": elapsed_s, "chunks": col["tot_cnt"], "chunks_done": col["done_cnt"], "prompt_tokens": col["prompt_tokens"], "completion_tokens": col["completion_tokens"], "saw_thinking": any(cr.get("saw_thinking") for cr in run_out["results"]), "model_id": profile.model_id, "tier": profile.tier, "deep": deep, **honest}
    _emit_tool_telemetry("review", profile, status=col["status"], deep=deep, elapsed_s=elapsed_s, gpu_elapsed_s=elapsed_s, verified_count=vc_kept, flagged_count=fc_kept, quota=honest, chunks=col["tot_cnt"], completed_chunks=col["done_cnt"], prompt_tokens=col["prompt_tokens"], completion_tokens=col["completion_tokens"])
    return out


def run_review(
    *, repo: str, files: list[str] | None = None, include_git_diff: bool = True, focus: str = "",
    deep: bool = False, async_job: bool = True, api_url: str | None = None,
) -> dict[str, Any]:
    """Second-Eyes verification: CPU checks first (<250ms) + fast STANDARD critic by default."""
    profile = discover_backend(api_url=api_url)
    if profile.state != "ONLINE_READY":
        repo_root = _resolve_repo(repo)
        if repo_root is None:
            raise SafetyFirewallError("[MISSING_REPO] `repo` is required for apprentice_review.")
        ctx = resolve_context_items(files or [], repo_root=repo_root, require_exists=True)
        targets = [p for p, _ in ctx] or (discover_changed_files(repo_root) if include_git_diff else [])
        return {
            "status": profile.state.lower(), "cpu_checks": run_deterministic_review_checks(repo_root, targets),
            "error": profile.error or f"Local model {profile.state}; CPU checks completed.",
        }
    eff_slots = get_effective_slots(profile, deep=deep)
    kw = dict(repo=repo, files=files, include_git_diff=include_git_diff, focus=focus, deep=deep)
    if async_job:
        return get_sprint_manager().submit("review", lambda: _execute_review(profile, is_async=True, **kw), max_slots=eff_slots, exclusive=deep)
    turn_deadline = time.perf_counter() + _sync_budget_s()
    return _with_sync_gpu_gate(deep, lambda: _execute_review(profile, is_async=False, turn_deadline=turn_deadline, **kw), max_slots=eff_slots, turn_deadline=turn_deadline)


def run_runtime(
    *, action: str = "status", job_ids: list[str] | None = None, wait_seconds: float = 60.0,
    profile_name: str = "", user_confirmed: bool = False, api_url: str | None = None,
    session_id: str | None = None,
) -> dict[str, Any]:
    """Engage/disengage session, discover backend/Tier, calibrate EMA speed, collect sprints, or run lifecycle."""
    act, mgr = (action or "status").strip().lower(), get_sprint_manager()
    target_sid = (session_id or "").strip() or mgr.session_id
    if act == "off":
        ctrl = set_session_control(target_sid, enabled=False, forced=False)
        return {
            "session_id": target_sid, "status": "ok", "enabled": False, "control": ctrl,
            "message": "Apprentice disabled for this session. Work natively.",
        }
    if act == "collect":
        return {"status": "ok", **mgr.collect(job_ids=job_ids, wait_seconds=wait_seconds)}
    if act == "jobs":
        return {"status": "ok", "jobs": mgr.list_jobs()}
    prof = discover_backend(api_url=api_url)
    metrics, sess_metrics = summarize_goal_metrics(), summarize_goal_metrics(session_id=target_sid)
    p_dict = asdict(prof)
    if act == "on":
        ctrl = set_session_control(target_sid, enabled=True, forced=bool(user_confirmed), declined=False)
        eff_slots = max(1, get_effective_slots(prof, deep=False))
        sync_s = "prefer sync (async_job=False) when blocked; async_job=True only to overlap parallel work" if float(getattr(prof, "tg_tok_s", 0.0) or 0.0) >= 35.0 else "async_job=True for multi-chunk"
        routing = (
            f"Tier {prof.tier} ({eff_slots} slots, {prof.state}): offload >=4KB logs/structural files (0-GPU outline/sieve) "
            f"& >=10KB single files or multi-file batches via apprentice_read(mode='auto') ({sync_s}); "
            ">=60L file-grounded tests/fixtures/templates/tools via apprentice_draft; wrap-up apprentice_review(async_job=False)."
        )
        return {
            "session_id": target_sid, "status": "ok", "enabled": True, "forced": bool(ctrl.get("forced")),
            "control": ctrl, "profile": p_dict, "routing": routing,
            "session_metrics": sess_metrics, "active_jobs": mgr.list_jobs(),
            "ledger_line": format_ledger_status_line(p_dict, metrics),
            "conversation_ledger": format_conversation_ledger(p_dict, sess_metrics),
        }
    if act == "status":
        return {
            "status": "ok", "profile": p_dict, "control": get_session_control(target_sid),
            "session_metrics": sess_metrics, "goal_metrics": metrics,
            "active_jobs": mgr.list_jobs(), "ledger_line": format_ledger_status_line(p_dict, metrics),
            "session_ledger_line": format_ledger_status_line(p_dict, sess_metrics, session_only=True),
            "conversation_ledger": format_conversation_ledger(p_dict, sess_metrics),
        }
    if act == "calibrate":
        return calibrate_profile(prof)
    if act in {"start", "load", "unload", "stop"}:
        res = run_lifecycle_action(act, profile_name=profile_name, user_confirmed=user_confirmed)
        refreshed = discover_backend(api_url=api_url) if res.get("ok") else prof
        return {**res, "profile": asdict(refreshed), "ledger_line": format_ledger_status_line(asdict(refreshed), metrics)}
    return {"status": "error", "error": f"Unknown runtime action '{action}'. Use: status, on, off, collect, jobs, calibrate, start, load, unload, stop."}
