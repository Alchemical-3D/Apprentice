"""Wave-gated core orchestration for Apprentice v5.0 (Wave 0: 0-GPU; Wave 1: Single-File Arch-C Read)."""
from __future__ import annotations

import hashlib, json, math, re, threading, time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .backends import calibrate_profile, chat_completion, discover_backend, get_effective_slots, record_profile_timeout, run_lifecycle_action, validate_lifecycle_request
from .capabilities import CAPABILITY_MATRIX, MIN_READ_FLOOR_BYTES, TIER_PROFILES, active_runtime_actions, build_arch_c_system, build_inline_contract, check_allowed, get_active_wave, get_tier_profile, get_tier_strategy, is_wave_enabled
from .draft_engine import execute_bounded_draft, prepare_draft_request, validate_draft_inputs
from .extractors import LOG_EXTENSIONS, MAX_FILE_READ_BYTES, _MARKER_QUERY_RE, build_code_outline, extract_from_file, scan_markers, sieve_log_text, slice_files
from .grounding import _RECALL_CALLSITE_RE, _extract_recall_terms, _is_definition_line, _term_pattern, build_verbatim_hunks, parse_structured_response, redact_secrets, slim_wire_dict, verify_grounded_items
from .planner import ContextChunk, _git_porcelain_lines, _pack_section_chunks, _section_fit_bpt, build_execution_plan, capture_git_diff, compute_effective_chunk_cap, discover_changed_files, discover_diff_manifest, estimate_tokens, format_diff_with_real_lines, format_line_numbered_block, stable_fit_bpt
from .review_critic import MAX_DIFF_CAPTURE_BYTES, MAX_REVIEW_GPU_FILES, REVIEW_CRITIC_MAX_OUTPUT_TOKENS, REVIEW_HUNK_PROXIMITY_LINES, TIER_S_REVIEW_MAX_CHANGED_LINES, TIER_S_REVIEW_MAX_DIFF_BYTES, _ground_diff_removed_fallbacks, _pack_skipped_files, build_verbatim_diff_blocks, check_tier_diff_ceiling, filter_hunk_proximity as _filter_hunk_proximity, run_gpu_1file_critic, run_gpu_multifile_critic
from .safety import SafetyFirewallError, detect_text_encoding, env_float, has_untrusted_repo_validators, inspect_path_security, is_binary_file, resolve_context_items
from .sprint import format_conversation_ledger, format_ledger_status_line, get_session_control, get_sprint_manager, record_telemetry_event, set_session_control, summarize_goal_metrics
from .validators import classify_diff_risk, classify_path_diff_skip, compact_cpu_checks_diff, list_registered_validators, run_builtin_cpu_checks, run_test_distiller, run_user_validators, triage_diff_manifest

SYNC_TURN_BUDGET_S = env_float("APPRENTICE_SYNC_BUDGET_S", 65.0, minimum=15.0)
ASYNC_JOB_BUDGET_S = env_float("APPRENTICE_ASYNC_BUDGET_S", 180.0, minimum=30.0)
ARCH_C_MAX_OUTPUT_TOKENS = TIER_PROFILES["M"].arch_c_max_out
ARCH_C_SYSTEM = build_arch_c_system("M")
_AST_OUTLINE_SUFFIXES = frozenset({".py", ".js", ".ts", ".tsx", ".jsx", ".rs", ".go", ".json", ".toml", ".ini", ".cfg"})
_ALL_CAPS_REF_RE = re.compile(r"\b([A-Z][A-Z0-9_]{3,})\b")
_ALL_CAPS_DEF_RE = re.compile(r"^\s*\d+:\s*([A-Z][A-Z0-9_]{3,})\s*(?::[^=]+)?=(?!=)")

_READ_MODE_TO_CAP: dict[str, str] = {
    "outline": "read.outline", "extract": "read.extract", "sieve": "read.sieve", "slice": "read.slice",
    "answer": "read.answer", "auto": "read.auto", "map": "read.map",
}

_READ_CACHE_LOCK = threading.Lock()
_READ_CACHE: dict[str, dict[str, Any]] = {}
_READ_CACHE_MAX = 64


def clear_read_cache() -> None:
    with _READ_CACHE_LOCK:
        _READ_CACHE.clear()


def _read_cache_key(
    wave: str, mode: str, task: str, context_items: list[tuple[Path, tuple[int, int] | None]], repo_root: Path | None,
    *, include_git_diff: bool = False, diff_sha: str = "", backend_key: str = "0-GPU",
) -> str | None:
    if not context_items:
        return None
    sig_files = []
    for p, sl in context_items:
        try:
            st = p.stat()
        except OSError:
            return None
        sig_files.append([str(p), st.st_mtime_ns, st.st_size, list(sl) if sl else []])
    payload = [wave, mode, str(repo_root or ""), task.strip(), bool(include_git_diff), diff_sha, backend_key, sorted(sig_files)]
    return hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode("utf-8")).hexdigest()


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
        _READ_CACHE.pop(key, None)
        _READ_CACHE[key] = json.loads(json.dumps(val))
        while len(_READ_CACHE) > _READ_CACHE_MAX:
            _READ_CACHE.pop(next(iter(_READ_CACHE)))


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


def _compute_wave0_metrics(raw_bytes: int, resp_wire_obj: dict[str, Any]) -> dict[str, Any]:
    native_base = int(raw_bytes / 3.5) + 45 if raw_bytes > 0 else 0
    slim_obj = slim_wire_dict(resp_wire_obj)
    wire_bytes = len(json.dumps(slim_obj, separators=(",", ":"), ensure_ascii=False).encode("utf-8")) + 130
    net_tok = (native_base - (math.ceil(wire_bytes / 3.4) + 40)) if native_base > 0 else 0
    return {
        "native_baseline_tokens": native_base, "wire_bytes": wire_bytes, "net_tokens_saved": net_tok,
        "weighted_tokens_saved": net_tok, "net_savings_pct": round(100.0 * net_tok / native_base, 1) if native_base > 0 else None,
    }


def _emit_wave0_telemetry(tool: str, *, mode: str, status: str, elapsed_s: float, verified_count: int, quota: dict[str, Any], **extra: Any) -> None:
    record_telemetry_event({
        "tool": tool, "mode": mode, "status": status, "wave": get_active_wave(), "tier": "0-GPU",
        "model_id": "0-gpu-python", "deep": False, "elapsed_s": elapsed_s, "gpu_elapsed_s": 0.0,
        "verified_count": verified_count, "flagged_count": 0,
        "net_tokens_saved": int(quota.get("net_tokens_saved") or 0),
        "weighted_tokens_saved": int(quota.get("weighted_tokens_saved") or 0),
        "native_baseline_tokens": int(quota.get("native_baseline_tokens") or 0),
        **extra,
    })


def _execute_wave0_read(
    *, eff_mode: str, task: str, context_items: list[tuple[Path, tuple[int, int] | None]], repo_root: Path | None,
    emit_telemetry: bool = True, max_wire_chars: int | None = None,
) -> dict[str, Any]:
    t0, wave = time.perf_counter(), get_active_wave()
    if eff_mode == "slice":
        try:
            sl_res = slice_files(context_items, repo_root=repo_root, max_total_chars=max_wire_chars or 7400)
        except ValueError as exc:
            if "[FILE_TOO_LARGE]" in str(exc) or "[BINARY_FILE]" in str(exc):
                return {"status": "handoff_to_cloud", "reason": str(exc), "wave": wave, "tier": "0-GPU"}
            raise
        elapsed_s, s_list = round(time.perf_counter() - t0, 4), sl_res["slices"]
        single_file = s_list[0]["file"] if len({x["file"] for x in s_list}) == 1 else None
        resp: dict[str, Any] = {
            "status": "ok", "mode": "slice", "wave": wave, "tier": "0-GPU", "provenance": "disk_verbatim",
            "coverage": sl_res["coverage"], "summary": sl_res["summary"], **({"file": single_file} if single_file else {}),
            "slices": s_list, "grounding": {"verified_count": len(s_list), "flagged_count": 0, "verified_pct": 100.0 if s_list else None, "verify_ms": round(elapsed_s * 1000.0, 2)},
        }
        quota = _compute_wave0_metrics(int(sl_res["raw_bytes"]), resp)
        resp["metrics"] = {"elapsed_s": elapsed_s, "gpu_elapsed_s": 0.0, "raw_input_bytes": int(sl_res["raw_bytes"]), "prompt_tokens": 0, "completion_tokens": 0, "mode": "slice", "wave": wave, "tier": "0-GPU", **quota}
        if emit_telemetry:
            _emit_wave0_telemetry("read", mode="slice", status="ok", elapsed_s=elapsed_s, verified_count=len(s_list), quota=quota)
        return resp

    items_out, blocks_out, summaries, seen_files, total_raw, total_more, any_partial = [], [], [], [], 0, 0, False
    per_ex = max(1800, (max_wire_chars or 7000) // len(context_items)) if (eff_mode == "extract" and (max_wire_chars or len(context_items) > 1)) else None
    for p, lslice in context_items:
        try:
            if eff_mode == "outline":
                res = build_code_outline(p, repo_root=repo_root, include_doc=(len(context_items) < 3), line_slice=lslice, query=task)
            elif eff_mode == "sieve":
                res = sieve_log_text(p, repo_root=repo_root, query=task)
            else:
                res = extract_from_file(p, repo_root=repo_root, task=task, line_slice=lslice, max_chars=per_ex)
        except ValueError as exc:
            if "[FILE_TOO_LARGE]" in str(exc) or "[BINARY_FILE]" in str(exc):
                return {"status": "handoff_to_cloud", "reason": str(exc), "wave": wave, "tier": "0-GPU"}
            raise
        total_raw += int(res["raw_bytes"]); total_more += int(res.get("more") or 0)
        any_partial = any_partial or (res.get("coverage") == "partial")
        lbl = str(res["file"]); seen_files.append(lbl)
        summaries.append(redact_secrets(str(res["summary"])))
        raw_items = [redact_secrets(x) for x in res["items"]]
        items_out.extend(raw_items if len(context_items) == 1 else (f"{lbl}#{x}" for x in raw_items))
        if res.get("blocks"):
            blocks_out.extend(res["blocks"])

    markers = scan_markers(context_items, repo_root=repo_root, task=task) if (eff_mode == "extract" and _MARKER_QUERY_RE.search(task or "")) else []
    single_file = seen_files[0] if len(set(seen_files)) == 1 else None
    elapsed_s, ver_cnt = round(time.perf_counter() - t0, 4), len(items_out) + len(blocks_out) + len(markers)
    resp = {
        "status": "ok", "mode": eff_mode, "wave": wave, "tier": "0-GPU",
        "provenance": "disk_verbatim" if (eff_mode in {"extract", "sieve"} or blocks_out) else "structural_ast",
        "coverage": "partial" if (any_partial or total_more > 0) else "complete",
        "summary": " ".join(summaries).strip(), **({"file": single_file} if single_file else {}),
        "items": items_out, **({"blocks": blocks_out} if blocks_out else {}),
        **({"markers": markers} if markers else {}), **({"more": total_more} if total_more > 0 else {}),
        "grounding": {"verified_count": ver_cnt, "flagged_count": 0, "verified_pct": 100.0 if ver_cnt else None, "verify_ms": round(elapsed_s * 1000.0, 2)},
    }
    quota = _compute_wave0_metrics(total_raw, resp)
    resp["metrics"] = {"elapsed_s": elapsed_s, "gpu_elapsed_s": 0.0, "raw_input_bytes": total_raw, "prompt_tokens": 0, "completion_tokens": 0, "mode": eff_mode, "wave": wave, "tier": "0-GPU", **quota}
    if emit_telemetry:
        _emit_wave0_telemetry("read", mode=eff_mode, status="ok", elapsed_s=elapsed_s, verified_count=ver_cnt, quota=quota)
    return resp


def _resolve_auto_route(
    context_items: list[tuple[Path, tuple[int, int] | None]], *, task: str, include_git_diff: bool = False,
) -> tuple[str, str]:
    """Strict Narrow-Aperture Arch-B router (0 English regexes, 0 speculative AST probes, ~0.00ms)."""
    if include_git_diff and (task or "").strip():
        return "answer", "in:arch_c_git_diff"
    raw_tot = sum(p.stat().st_size for p, _ in context_items)
    all_sliced = all(sl is not None for _, sl in context_items)
    if all_sliced:
        if not (task or "").strip():
            return "slice", "in:slice_small"
        sliced_tot = 0
        for p, sl in context_items:
            if p.stat().st_size > MAX_FILE_READ_BYTES:
                sliced_tot = MIN_READ_FLOOR_BYTES + 1
                break
            enc = detect_text_encoding(p)
            if enc is None:
                return "slice", "in:binary_handoff"
            lns = p.read_text(encoding=enc, errors="replace").splitlines()
            assert sl is not None
            s, e = max(1, sl[0]), min(len(lns), sl[1])
            sliced_tot += sum(len(ln.encode("utf-8", errors="ignore")) + 1 for ln in lns[s - 1 : e])
        if sliced_tot <= MIN_READ_FLOOR_BYTES:
            return "slice", "in:slice_small"
    if raw_tot <= MIN_READ_FLOOR_BYTES:
        return "slice", "in:<=4kb_pass"
    if all(p.suffix.lower() in LOG_EXTENSIONS for p, _ in context_items) and not any(sl is not None for _, sl in context_items):
        return "sieve", "in:log_ext"
    if not (task or "").strip():
        return "outline", "in:empty_task"
    return "answer", "in:arch_c_gpu"


def _build_arch_c_schema(files_in_chunk: list[str], *, include_summary: bool = True, max_items: int = 8, tier: str | None = None) -> dict[str, Any]:
    """Delegate strict Arch-C JSON schema to active TierStrategy (preserves legacy keyword overrides)."""
    strat = get_tier_strategy(tier or ("S" if include_summary else "M"))
    return strat.build_arch_c_schema(files_in_chunk, include_summary=include_summary, max_items=max_items)


_STRAY_UNIT_RE = re.compile(r"^\d+(?:\.\d+)?[a-zA-Z]{1,3}$")


def _is_stray_unit_prose_query(task: str, terms: list[str]) -> bool:
    """Return True only when a >=10-word prose bag matched a single numeric-unit token (e.g. '3mm'; never acronyms like 'CAD')."""
    return len(terms) == 1 and len((task or "").split()) >= 10 and bool(_STRAY_UNIT_RE.match(terms[0]))


def _chunk_required_targets(task: str, chunk_text: str, file_labels: list[str]) -> list[str]:
    """Return explicit technical literals from `task` that literally appear in `chunk_text` (<0.2 ms)."""
    terms = _extract_recall_terms(task, exclude_files=set(file_labels))
    return [t for t in terms if _term_pattern(t).search(chunk_text)][:10]


_COMPOUND_CLAUSE_RE = re.compile(r"\b(?:and|or)\b", re.IGNORECASE)


def _build_chunk_target_hint(task: str, chunk_text: str, file_labels: list[str]) -> str:
    """Build non-exclusive chunk target hint while suppressing single stray numeric units on multi-topic prose queries."""
    req_t = _chunk_required_targets(task, chunk_text, file_labels)
    if not req_t or _is_stray_unit_prose_query(task, req_t):
        if len((task or "").split()) >= 12 and _COMPOUND_CLAUSE_RE.search(task or ""):
            return (
                "\nCover EVERY distinct clause, condition, or mechanism in Task present in this chunk "
                "(do not stop after the first match; include both gate logic and lookup tables)."
            )
        return ""
    return f"\nCover ALL topics/questions in Task present in this chunk (including: {', '.join(req_t)})."


_LINE_NUM_PFX_RE = re.compile(r"^\s*\d+:\s?")
_MULTI_PART_SPLIT_RE = re.compile(r"(?:^|\n|\s+)(?:\d+[.)]|[-*])\s+")
_CONCEPT_CLAUSE_RE = re.compile(r"(?:;|\b(?:and|also)\s+(?=(?:explain|describe|how|why|whether|confirm)\b))", re.IGNORECASE)
_BROAD_SCOPE_RE = re.compile(r"\b(?:(?:every|all)\s+(?:related|other|associated)|related\s+(?:constants?|helpers?|functions?|methods?|paths?|logic)|involved\s+in)\b", re.IGNORECASE)


def _has_untargeted_subtask(task: str, exclude_files: set[str]) -> bool:
    """Return True when a multi-part, broad-scope, or compound conceptual prompt has a substantial part lacking recall terms."""
    t = task or ""
    if _BROAD_SCOPE_RE.search(t):
        return True
    parts = [seg.strip() for seg in _MULTI_PART_SPLIT_RE.split(t) if seg.strip()]
    if len(parts) >= 2:
        return any(len(seg) >= 8 and not _extract_recall_terms(seg, exclude_files=exclude_files) for seg in parts)
    clauses = [seg.strip() for seg in _CONCEPT_CLAUSE_RE.split(t) if seg.strip()]
    return len(clauses) >= 2 and any(len(seg) >= 36 and not _extract_recall_terms(seg, exclude_files=exclude_files) for seg in clauses[1:])


def _prefilter_chunks_for_targets(
    chunks: list[Any], task: str, exclude_files: list[str], *, min_chunks: int = 2,
) -> tuple[list[Any], int]:
    """0-GPU chunk prefilter on >=min_chunks targeted reads (LL-16 / P-1); falls back to all chunks safely."""
    if len(chunks) < max(2, int(min_chunks)) or not (task or "").strip():
        return chunks, 0
    excl = set(exclude_files)
    if _has_untargeted_subtask(task, excl):
        return chunks, 0
    terms = _extract_recall_terms(task, exclude_files=excl)
    if not terms or _is_stray_unit_prose_query(task, terms):
        return chunks, 0
    want_callsites = bool(_RECALL_CALLSITE_RE.search(task))
    keep_idxs: set[int] = set()
    chunk_lines = [
        [_LINE_NUM_PFX_RE.sub("", ln, count=1) for ln in ch.text.splitlines() if not ln.startswith(("=== FILE:", "# [in:"))]
        for ch in chunks
    ]
    for term in terms:
        pat = _term_pattern(term)
        def_idxs: list[int] = []
        code_idxs: list[int] = []
        any_idxs: list[int] = []
        for idx, lines in enumerate(chunk_lines):
            has_def = has_code = has_any = False
            for src in lines:
                if not pat.search(src):
                    continue
                has_any = True
                if not src.lstrip().startswith(("#", "//", "/*", "*")):
                    has_code = True
                    if _is_definition_line(src, term):
                        has_def = True
            if has_def:
                def_idxs.append(idx)
            if has_code:
                code_idxs.append(idx)
            if has_any:
                any_idxs.append(idx)
        chosen = (def_idxs if (not want_callsites and def_idxs) else (code_idxs or any_idxs))
        keep_idxs.update(chosen)
    if not keep_idxs:
        return chunks, 0
    for idx, ch in enumerate(chunks):
        if "(git diff) ===" in ch.text or "working_tree.patch" in ch.text:
            keep_idxs.add(idx)
    if len(keep_idxs) >= len(chunks):
        return chunks, 0
    kept = [ch for i, ch in enumerate(chunks) if i in keep_idxs]
    return kept, len(chunks) - len(kept)


_SLICE_LINE_RE = re.compile(r"#L(\d+)-L?(\d+)$")


def _repack_kept_chunks(
    kept: list[ContextChunk], *, cap_tok: int, prompt_tok: int, max_line_gap: int = 1000, allow_cross_file: bool = False,
) -> list[ContextChunk]:
    """Merge nearby kept micro-chunks up to tier `cap_tok` while splitting distant (>max_line_gap) jumps."""
    if len(kept) <= 1:
        return kept
    out, cur_texts, cur_slices, cur_tok, cur_bytes, prev_bnd = [], [], [], 0, 0, None
    for ch in kept:
        body_tok = max(1, ch.est_tokens - prompt_tok)
        pts = [(s.split("#", 1)[0], int(m.group(1)), int(m.group(2))) for s in ch.slices if (m := _SLICE_LINE_RE.search(s))]
        bnd = (pts[0][0], min(a for _, a, _ in pts), max(b for _, _, b in pts)) if pts else None
        far_jump = (not allow_cross_file) and prev_bnd is not None and bnd is not None and (bnd[0] != prev_bnd[0] or (bnd[1] - prev_bnd[2]) > max_line_gap)
        if cur_texts and (far_jump or (prompt_tok + cur_tok + body_tok) > cap_tok):
            out.append(ContextChunk(len(out) + 1, 0, "\n\n".join(cur_texts), prompt_tok + cur_tok, cur_bytes, list(cur_slices)))
            cur_texts, cur_slices, cur_tok, cur_bytes = [], [], 0, 0
        cur_texts.append(ch.text); cur_slices.extend(ch.slices); cur_tok += body_tok; cur_bytes += ch.raw_bytes; prev_bnd = bnd
    if cur_texts:
        out.append(ContextChunk(len(out) + 1, 0, "\n\n".join(cur_texts), prompt_tok + cur_tok, cur_bytes, list(cur_slices)))
    for i, c in enumerate(out, start=1):
        c.chunk_index, c.total_chunks = i, len(out)
    return out


def _hoist_diff_consts(path: Path, rel: str, diff_lines: list[str], *, max_lines: int = 16) -> str:
    """Hoist only module-level ALL_CAPS definitions referenced in diff_lines (0-GPU, bounded)."""
    if path.suffix.lower() not in _AST_OUTLINE_SUFFIXES:
        return ""
    ref_caps = set(_ALL_CAPS_REF_RE.findall("\n".join(diff_lines)))
    if not ref_caps:
        return ""
    def_in = {m.group(1) for ln in diff_lines if (m := _ALL_CAPS_DEF_RE.match(ln))}
    need = ref_caps - def_in
    if not need:
        return ""
    try:
        if path.stat().st_size > MAX_FILE_READ_BYTES:
            return ""
        src_lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return ""
    out: list[str] = []
    seen: set[str] = set()
    for idx, src in enumerate(src_lines, start=1):
        numbered = f"{idx}: {redact_secrets(src)}"
        if (m := _ALL_CAPS_DEF_RE.match(numbered)) and m.group(1) in need and m.group(1) not in seen:
            seen.add(m.group(1))
            out.append(numbered)
            if src.rstrip().endswith(("(", "[", "{")):
                for k in range(idx + 1, min(len(src_lines), idx + 7) + 1):
                    out.append(f"{k}: {redact_secrets(src_lines[k - 1])}")
                    if any(ch in src_lines[k - 1] for ch in (")", "]", "}")):
                        break
            if len(out) >= max_lines:
                break
    return f"=== FILE: {rel} (referenced module constants) ===\n" + "\n".join(out) if out else ""


def _micro_prefilter_and_repack(
    *, prof: Any, plan: Any, task: str, context_items: list[tuple[Path, tuple[int, int] | None]],
    repo_root: Path | None, exclude_names: list[str], has_targets: bool, include_git_diff: bool = False,
    diff_txt: str = "",
) -> tuple[list[Any], int]:
    """D-2c / Wave 3A: Granular ~4.5K-tok 0-GPU prefilter + per-file ALL_CAPS preservation + tier repack."""
    excl_set = set(exclude_names)
    # RC-2: Untargeted include_git_diff=True over large files scopes dirty files to diff + referenced ALL_CAPS
    # constants, preserves explicitly requested clean files, and cross-file bin-packs small diff sections.
    if (
        include_git_diff and diff_txt.strip() and not has_targets
        and plan.est_input_tokens > 3000 and all(sl is None for _, sl in context_items)
    ):
        diff_secs = format_diff_with_real_lines(diff_txt)
        if diff_secs:
            r_res = repo_root.resolve(strict=False) if repo_root is not None else None
            by_rel: dict[str, Path] = {}
            for p, _ in context_items:
                p_res = p.resolve(strict=False)
                rel = p_res.relative_to(r_res).as_posix() if (r_res is not None and p_res.is_relative_to(r_res)) else p.name
                by_rel[rel] = p
            diff_rels = {d_rel for d_rel, _, _ in diff_secs}
            prompt_tok = estimate_tokens(task)
            payload_b = max(1024, plan.single_shot_input_budget - prompt_tok - 128)
            fit_bpt = stable_fit_bpt(prof)
            scoped: list[ContextChunk] = []
            for d_rel, d_lns, _d_b in diff_secs:
                d_bpt = _section_fit_bpt(fit_bpt, d_lns[1:])
                d_ch = _pack_section_chunks(
                    d_rel, d_lns[0], d_lns[1:], suffix=Path(d_rel).suffix.lower(), is_diff=True,
                    chunk_tok_cap=payload_b, fit_bpt=d_bpt, prompt_tok=prompt_tok, overlap_lines=6,
                )
                if d_ch and d_rel in by_rel and (pre := _hoist_diff_consts(by_rel[d_rel], d_rel, d_lns[1:])):
                    pre_b = len(pre.encode("utf-8", errors="ignore"))
                    pre_tok = max(1, math.ceil(pre_b / d_bpt))
                    c0 = d_ch[0]
                    if (c0.est_tokens + pre_tok) <= payload_b:
                        d_ch[0] = ContextChunk(
                            c0.chunk_index, c0.total_chunks, pre + "\n\n" + c0.text,
                            c0.est_tokens + pre_tok, c0.raw_bytes + pre_b, list(c0.slices),
                        )
                scoped.extend(d_ch)
            for rel, p in by_rel.items():
                if rel in diff_rels:
                    continue
                try:
                    lbl, lns, _rb = format_line_numbered_block(p, repo_root=repo_root)
                    c_bpt = _section_fit_bpt(fit_bpt, lns[1:])
                    scoped.extend(
                        _pack_section_chunks(
                            lbl, lns[0], lns[1:], suffix=p.suffix.lower(), is_diff=False,
                            chunk_tok_cap=payload_b, fit_bpt=c_bpt, prompt_tok=prompt_tok, overlap_lines=6,
                        )
                    )
                except ValueError:
                    continue
            spec = get_tier_profile(prof.tier)
            repack_cap = max(2048, min(spec.repack_chunk_tokens or payload_b, payload_b))
            repacked = _repack_kept_chunks(scoped, cap_tok=repack_cap, prompt_tok=prompt_tok, allow_cross_file=True)
            if repacked and sum(c.est_tokens for c in repacked) < int(plan.est_input_tokens * 0.75):
                return repacked, max(1, len(plan.chunks))

    def _try_split_clean_files() -> list[ContextChunk] | None:
        eff_sl, spec = get_effective_slots(prof, deep=False), get_tier_profile(prof.tier)
        if not (len(plan.chunks) == 1 and not include_git_diff and 2 <= len(context_items) <= max(2, min(eff_sl, spec.max_slots or 1)) and plan.est_input_tokens > 8000 and all(sl is None for _, sl in context_items)):
            return None
        p_tok, f_bpt = estimate_tokens(task), stable_fit_bpt(prof)
        p_b = max(1024, plan.single_shot_input_budget - p_tok - 128)
        r_cap = max(2048, min(spec.repack_chunk_tokens or p_b, p_b))
        out_c: list[ContextChunk] = []
        try:
            for p, _ in context_items:
                lbl, lns, rb = format_line_numbered_block(p, repo_root=repo_root)
                s_txt = "\n".join(lns)
                s_tok = p_tok + max(1, math.ceil(len(s_txt.encode("utf-8", errors="ignore")) / _section_fit_bpt(f_bpt, lns[1:])))
                if s_tok > r_cap:
                    return None
                out_c.append(ContextChunk(len(out_c) + 1, len(context_items), s_txt, s_tok, rb, [f"{lbl}#L1-L{max(1, len(lns) - 1)}"]))
        except ValueError:
            return None
        return out_c

    if (
        has_targets and not _has_untargeted_subtask(task, excl_set)
        and plan.est_input_tokens > 4500 and all(sl is None for _, sl in context_items)
        and (not include_git_diff or bool(diff_txt.strip()))
    ):
        prompt_tok = estimate_tokens(task)
        payload_b = max(1024, plan.single_shot_input_budget - prompt_tok - 128)
        micro_cap = min(4500, payload_b)
        fit_bpt = stable_fit_bpt(prof)
        micro: list[ContextChunk] = []
        file_meta: dict[str, tuple[str, float]] = {}
        try:
            for p, _ in context_items:
                label, lines, rb = format_line_numbered_block(p, repo_root=repo_root)
                sec_bpt = _section_fit_bpt(fit_bpt, lines[1:])
                file_meta[label] = (p.suffix.lower(), sec_bpt)
                micro.extend(
                    _pack_section_chunks(
                        label, lines[0], lines[1:], suffix=p.suffix.lower(), is_diff=False,
                        chunk_tok_cap=micro_cap, fit_bpt=sec_bpt, prompt_tok=prompt_tok, overlap_lines=6,
                    )
                )
            if include_git_diff and diff_txt.strip():
                diff_secs = format_diff_with_real_lines(diff_txt)
                if diff_secs:
                    for d_rel, d_lns, _d_b in diff_secs:
                        d_bpt = _section_fit_bpt(fit_bpt, d_lns[1:])
                        micro.extend(
                            _pack_section_chunks(
                                d_rel, d_lns[0], d_lns[1:], suffix=Path(d_rel).suffix.lower(), is_diff=True,
                                chunk_tok_cap=micro_cap, fit_bpt=d_bpt, prompt_tok=prompt_tok, overlap_lines=6,
                            )
                        )
                else:
                    d_lines = [f"{i}: {redact_secrets(ln)}" for i, ln in enumerate(diff_txt.splitlines(), start=1)]
                    d_hdr = f"=== FILE: working_tree.patch (lines 1-{len(d_lines)}) ==="
                    micro.extend(
                        _pack_section_chunks(
                            "working_tree.patch", d_hdr, d_lines, suffix=".patch", is_diff=True,
                            chunk_tok_cap=micro_cap, fit_bpt=fit_bpt, prompt_tok=prompt_tok, overlap_lines=6,
                        )
                    )
        except ValueError:
            micro = []
        if len(micro) >= 2:
            kept, pf = _prefilter_chunks_for_targets(micro, task, exclude_names, min_chunks=2)
            if pf == 0:
                return (_try_split_clean_files() or list(plan.chunks)), 0
            if pf > 0 and kept:
                kept_ids = {id(c) for c in kept}
                by_file_kept: dict[str, list[int]] = {}
                for ki, c in enumerate(kept):
                    lbl = c.slices[0].split("#", 1)[0] if c.slices else ""
                    by_file_kept.setdefault(lbl, []).append(ki)
                for lbl, k_indices in by_file_kept.items():
                    suf, sec_bpt = file_meta.get(lbl, ("", fit_bpt))
                    if suf not in _AST_OUTLINE_SUFFIXES:
                        continue
                    kept_txt = "\n".join(kept[i].text for i in k_indices)
                    ref_caps = set(_ALL_CAPS_REF_RE.findall(kept_txt))
                    defined_in_kept = {m.group(1) for ln in kept_txt.splitlines() if (m := _ALL_CAPS_DEF_RE.match(ln))}
                    needed_caps = ref_caps - defined_in_kept
                    if not needed_caps:
                        continue
                    const_lines: list[str] = []
                    seen_c: set[str] = set()
                    for ch in micro:
                        ch_lbl = ch.slices[0].split("#", 1)[0] if ch.slices else ""
                        if ch_lbl != lbl or id(ch) in kept_ids:
                            continue
                        for ln in ch.text.splitlines():
                            if (m_d := _ALL_CAPS_DEF_RE.match(ln)) and m_d.group(1) in needed_caps and m_d.group(1) not in seen_c:
                                seen_c.add(m_d.group(1))
                                const_lines.append(ln)
                                if len(const_lines) >= 20:
                                    break
                        if len(const_lines) >= 20:
                            break
                    if const_lines:
                        hdr = f"=== FILE: {lbl} (referenced module constants) ==="
                        pre_txt = hdr + "\n" + "\n".join(const_lines)
                        pre_tok = max(1, math.ceil(len(pre_txt.encode("utf-8", errors="ignore")) / sec_bpt))
                        c0 = kept[k_indices[0]]
                        kept[k_indices[0]] = ContextChunk(
                            c0.chunk_index, c0.total_chunks, pre_txt + "\n\n" + c0.text,
                            c0.est_tokens + pre_tok, c0.raw_bytes + len(pre_txt.encode("utf-8", errors="ignore")), list(c0.slices),
                        )
            spec = get_tier_profile(prof.tier)
            repack_cap = max(2048, min(spec.repack_chunk_tokens or payload_b, payload_b))
            repacked = _repack_kept_chunks(kept, cap_tok=repack_cap, prompt_tok=prompt_tok)
            return repacked, pf
    if (split_c := _try_split_clean_files()) is not None:
        return split_c, 0
    return _prefilter_chunks_for_targets(list(plan.chunks), task, exclude_names, min_chunks=2)


def _run_arch_c_chunks(
    *, prof: Any, plan: Any, task: str, context_items: list[tuple[Path, tuple[int, int] | None]],
    repo_root: Path | None, wave: str, cache_key: str | None, routed_from: str | None,
    route_reason: str, turn_budget_s: float, is_async: bool, t0: float,
    pre_chunks: list[Any] | None = None, chunks_prefiltered: int = 0,
    mgr: Any = None, gate_wait_s: float = 15.0, has_targets: bool = True,
    eff_slots: int = 1, slot_cap: int | None = None, workers_hint: int | None = None,
    diff_lines_all: list[str] | None = None, emit_telemetry: bool = True, max_hunk_budget: int = 4800,
) -> dict[str, Any]:
    """Execute planned Arch-C chunks (per-chunk GPU slot; 2-slot parallel on Wave 3A M/L), verify grounding & build hunks."""
    if pre_chunks is not None:
        active_chunks = list(pre_chunks)
    else:
        exclude_names = [s.split("#", 1)[0] for ch in plan.chunks for s in ch.slices] + [p.name for p, _ in context_items]
        active_chunks, chunks_prefiltered = _prefilter_chunks_for_targets(list(plan.chunks), task, exclude_names)

    strat = get_tier_strategy(prof.tier)
    spec = strat.spec
    sys_prompt = strat.build_arch_c_system()
    max_out_tok = spec.arch_c_max_out or ARCH_C_MAX_OUTPUT_TOKENS
    turn_deadline = time.monotonic() + turn_budget_s
    per_chunk_cap = 60.0 if is_async else 45.0
    use_parallel = is_wave_enabled("3A", wave=wave) and eff_slots >= 2 and len(active_chunks) >= 2
    chunk_workers = min(eff_slots, len(active_chunks)) if use_parallel else 1
    gate_max_slots = max(1, int(slot_cap if slot_cap is not None else eff_slots))
    req_workers = max(chunk_workers, int(workers_hint or 1))

    def _run_single_chunk(idx: int, ch: Any) -> dict[str, Any]:
        rem_s = turn_deadline - time.monotonic()
        if idx > 0 and rem_s < 8.0:
            return {"status": "budget_skip", "err": f"{'Async' if is_async else 'Sync'} budget ({turn_budget_s:.0f}s) reached before chunk {idx + 1}/{len(active_chunks)}."}
        ch_files = sorted({s.split("#", 1)[0] for s in ch.slices}) or [context_items[0][0].name]
        t_line = _build_chunk_target_hint(task, ch.text, ch_files)
        user_p = f"Task: {task}{t_line}\n\nContext:\n{ch.text}"
        if mgr is not None:
            slot_cm = mgr.gpu_slot(
                priority=(1 if is_async else 0), is_deep=False,
                timeout_s=(min(300.0, max(15.0, rem_s)) if is_async else gate_wait_s), max_slots=gate_max_slots,
            )
        else:
            from contextlib import nullcontext
            slot_cm = nullcontext((True, None))
        with slot_cm as (acquired, owner):
            if not acquired:
                return {"status": "busy", "owner": owner, "err": f"Local GPU gate busy ({owner}) before chunk {idx + 1}/{len(active_chunks)}."}
            rem_exec = turn_deadline - time.monotonic()
            if idx > 0 and rem_exec < 8.0:
                return {"status": "budget_skip", "err": f"{'Async' if is_async else 'Sync'} budget ({turn_budget_s:.0f}s) reached after queue wait before chunk {idx + 1}/{len(active_chunks)}."}
            ch_t0 = time.perf_counter()
            try:
                res = chat_completion(
                    prof, system_prompt=sys_prompt, user_prompt=user_p, max_tokens=max_out_tok,
                    deep=False, temperature=0.1, timeout_s=max(12.0, min(per_chunk_cap, rem_exec)), workers=req_workers,
                    response_format=strat.build_arch_c_schema(ch_files),
                )
            except RuntimeError as exc:
                ch_dt = round(time.perf_counter() - ch_t0, 3)
                err_s = str(exc)
                is_to = "timed out" in err_s.lower() or "timeout" in err_s.lower()
                if is_to:
                    record_profile_timeout(prof, prompt_tokens=ch.est_tokens, elapsed_s=ch_dt, workers=req_workers)
                return {"status": "error", "err": err_s[:240], "timeout": is_to, "conn_fail": ("connection failed" in err_s.lower() and not is_to), "gpu_s": ch_dt}
        parsed = parse_structured_response(str(res.get("content") or ""))
        ch_items = [
            ({**it, "file": ch_files[0]} if (len(ch_files) == 1 and not it.get("file")) else it)
            for it in (parsed.get("items") or [])
            if isinstance(it, dict)
        ]
        return {
            "status": "ok", "items": ch_items, "parsed_json": bool(parsed.get("parsed_json")),
            "truncated": bool(res.get("context_truncated_by_server")),
            "gpu_s": float(res.get("elapsed_s") or 0.0),
            "prompt_tokens": int(res.get("prompt_tokens") or 0),
            "completion_tokens": int(res.get("completion_tokens") or 0),
        }

    raw_items: list[dict[str, Any]] = []
    gpu_elapsed_s = 0.0
    prompt_tok = comp_tok = chunks_done = chunks_failed = 0
    all_parsed_json = True
    last_err = ""
    had_timeout = False
    busy_owner: str | None = None

    if use_parallel:
        gpu_wall_t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=chunk_workers, thread_name_prefix="apprentice-ch") as pool:
            chunk_results = list(pool.map(lambda pair: _run_single_chunk(pair[0], pair[1]), enumerate(active_chunks)))
        wall_gpu_s = round(time.perf_counter() - gpu_wall_t0, 3)
        for cr in chunk_results:
            st_c = cr["status"]
            if st_c == "ok":
                chunks_done += 1
                prompt_tok += cr["prompt_tokens"]; comp_tok += cr["completion_tokens"]
                if cr["truncated"]:
                    chunks_failed += 1
                if not cr["parsed_json"]:
                    all_parsed_json = False
                raw_items.extend(cr["items"])
            else:
                chunks_failed += 1
                last_err = cr.get("err") or last_err
                if st_c == "busy" and busy_owner is None:
                    busy_owner = cr.get("owner")
                if cr.get("timeout"):
                    had_timeout = True
        gpu_elapsed_s = wall_gpu_s
    else:
        for idx, ch in enumerate(active_chunks):
            cr = _run_single_chunk(idx, ch)
            st_c = cr["status"]
            if st_c == "budget_skip":
                chunks_failed += len(active_chunks) - idx
                last_err = cr["err"]
                break
            if st_c == "busy":
                if chunks_done == 0:
                    if emit_telemetry:
                        record_telemetry_event({
                            "tool": "read", "mode": "answer", "status": "busy", "wave": wave, "tier": prof.tier,
                            "model_id": prof.model_id, "deep": False, "elapsed_s": round(time.perf_counter() - t0, 4),
                            "gpu_elapsed_s": 0.0, "route_reason": route_reason, **({"async_job": True} if is_async else {}),
                        })
                    return {
                        "status": "busy", "mode": "answer", "wave": wave, "tier": prof.tier, "owner": cr.get("owner"),
                        "reason": f"Local GPU gate busy ({cr.get('owner')}); retry shortly or read natively.",
                    }
                chunks_failed += len(active_chunks) - idx
                last_err = cr["err"]
                break
            if st_c == "error":
                gpu_elapsed_s += cr["gpu_s"]
                last_err = cr["err"]
                chunks_failed += 1
                if cr.get("timeout"):
                    had_timeout = True
                if cr.get("conn_fail"):
                    chunks_failed += max(0, len(active_chunks) - idx - 1)
                    break
                continue
            chunks_done += 1
            gpu_elapsed_s += cr["gpu_s"]
            prompt_tok += cr["prompt_tokens"]; comp_tok += cr["completion_tokens"]
            if cr["truncated"]:
                chunks_failed += 1
            if not cr["parsed_json"]:
                all_parsed_json = False
            raw_items.extend(cr["items"])

    elapsed_s = round(time.perf_counter() - t0, 4)
    gpu_elapsed_s = round(min(gpu_elapsed_s, elapsed_s) if use_parallel else gpu_elapsed_s, 3)
    if chunks_done == 0 and chunks_failed > 0:
        if busy_owner is not None and not had_timeout:
            return {
                "status": "busy", "mode": "answer", "wave": wave, "tier": prof.tier, "owner": busy_owner,
                "reason": f"Local GPU gate busy ({busy_owner}); retry shortly or read natively.",
            }
        st_fail = "timeout" if had_timeout else "error"
        if emit_telemetry:
            record_telemetry_event({
                "tool": "read", "mode": "answer", "status": st_fail, "wave": wave, "tier": prof.tier,
                "model_id": prof.model_id, "deep": False, "elapsed_s": elapsed_s, "gpu_elapsed_s": gpu_elapsed_s,
                "route_reason": route_reason, **({"async_job": True} if is_async else {}),
            })
        return {
            "status": st_fail, "mode": "answer", "wave": wave, "tier": prof.tier, "model_id": prof.model_id,
            "error": last_err, "reason": "Local GPU read failed; use Wave 0 mode='extract'|'outline' or read natively.",
        }

    source_paths = [p for p, _ in context_items]
    allowed_ranges: dict[str, list[tuple[int, int]]] = {}
    for p, sl in context_items:
        if sl is not None:
            rel_k = (
                p.resolve(strict=False).relative_to(repo_root.resolve(strict=False)).as_posix()
                if (repo_root is not None and p.resolve(strict=False).is_relative_to(repo_root.resolve(strict=False)))
                else p.name
            )
            allowed_ranges.setdefault(rel_k, []).append(sl)

    vrf = verify_grounded_items(raw_items, source_paths=source_paths, repo_root=repo_root)
    diff_blocks: list[dict[str, Any]] = []
    if diff_lines_all:
        vrf = _ground_diff_removed_fallbacks(vrf, diff_lines_all)
        diff_blocks = build_verbatim_diff_blocks(diff_lines_all, vrf)
    min_b = min(2400, int(plan.raw_input_bytes * 0.55)) if plan.raw_input_bytes < 8192 else 1500
    hunks = build_verbatim_hunks(
        vrf, source_paths=source_paths, repo_root=repo_root, raw_source_bytes=plan.raw_input_bytes,
        task=task, allowed_ranges=allowed_ranges or None, diff_blocks=diff_blocks or None,
        max_ratio=(0.55 if plan.raw_input_bytes <= 16384 else 0.35),
        min_budget=min(min_b, max_hunk_budget), max_budget=max_hunk_budget,
        chunks_failed=chunks_failed, chunks_skipped=0, all_parsed_json=all_parsed_json, auto_splice_missed=True,
    )
    ver_c, flag_c = int(vrf["verified_count"]), int(vrf["flagged_count"])
    is_partial_fault = (chunks_failed > 0) or (not all_parsed_json) or (flag_c > 0 and ver_c == 0)
    status = "partial" if is_partial_fault else "ok"
    all_file_labels = sorted({s.split("#", 1)[0] for ch in plan.chunks for s in ch.slices if s})
    single_file = all_file_labels[0] if (len(context_items) == 1 and len(all_file_labels) == 1) else None
    scope_lbl = single_file or f"{len(context_items)} file(s)"
    blk_cnt = len(hunks["blocks"]) + len(diff_blocks)
    summary_txt = (
        f"Located {ver_c} verified span(s) across {blk_cnt} verbatim block(s) in {scope_lbl} ({hunks['coverage']})."
        if ver_c > 0 else f"No matching spans located in {scope_lbl} across {len(active_chunks)} chunk(s) ({hunks['coverage']})."
    )

    # D-3 (3D): Zero-cost (<2ms) AST outline_anchors on partial single-file code reads or untargeted >=24KB (hard <8.8KB wire cap)
    outline_anchors: list[str] = []
    if (
        max_hunk_budget >= 4000 and len(context_items) == 1
        and context_items[0][0].suffix.lower() in _AST_OUTLINE_SUFFIXES
        and (hunks.get("coverage") != "complete" or (not has_targets and plan.raw_input_bytes >= 24_576))
    ):
        try:
            ol = build_code_outline(
                context_items[0][0], repo_root=repo_root, include_doc=False,
                line_slice=context_items[0][1], query="", public_only=(hunks.get("coverage") == "complete"),
            )
            raw_ol = list(ol.get("items") or [])
            approx_b = len(json.dumps(hunks["blocks"]).encode("utf-8")) + 900
            rem_ol_b = min(2200, max(0, 8800 - approx_b)) if has_targets else max(0, 8800 - approx_b)
            if raw_ol and rem_ol_b >= 120:
                if len(json.dumps(raw_ol).encode("utf-8")) <= rem_ol_b:
                    outline_anchors = raw_ol
                else:
                    blk_lns = [int(m.group(1)) for b in hunks["blocks"] if (m := re.match(r"^L(\d+)", str(b.get("lines") or "")))]
                    def _ol_dist(it: str) -> int:
                        ln0 = int(m.group(1)) if (m := re.match(r"^L(\d+)", it)) else 0
                        return min((abs(ln0 - bl) for bl in blk_lns), default=ln0)
                    picked, used_ol = [], 2
                    for it in sorted(raw_ol, key=_ol_dist):
                        add_b = len(it.encode("utf-8")) + 4
                        if used_ol + add_b > rem_ol_b:
                            continue
                        picked.append(it); used_ol += add_b
                    outline_anchors = sorted(picked, key=lambda x: int(m.group(1)) if (m := re.match(r"^L(\d+)", x)) else 0)
        except ValueError:
            outline_anchors = []

    resp: dict[str, Any] = {
        "status": status, "mode": "answer", "wave": wave, "tier": prof.tier, "model_id": prof.model_id,
        "provenance": "disk_verbatim", "coverage": hunks["coverage"], "summary": summary_txt,
        **({"file": single_file} if single_file else {"files": all_file_labels}), "blocks": hunks["blocks"],
        **({"diff_blocks": diff_blocks} if diff_blocks else {}), **({"items": hunks["items"]} if hunks["items"] else {}),
        **({"outline_anchors": outline_anchors} if outline_anchors else {}),
        **({"overflow_more": hunks["overflow_more"]} if hunks.get("overflow_more") else {}),
        **({"missed_task_terms": hunks["missed_task_terms"]} if hunks["missed_task_terms"] else {}),
        **({"partial_reasons": hunks["partial_reasons"]} if hunks["partial_reasons"] else {}),
        **({"routed_from": routed_from, "route_reason": route_reason} if routed_from else {}),
        "grounding": {"verified_count": ver_c, "flagged_count": flag_c, "verified_pct": vrf["verified_pct"], "verify_ms": vrf["elapsed_ms"]},
    }
    quota = _compute_wave0_metrics(plan.raw_input_bytes, resp)
    resp["metrics"] = {
        "elapsed_s": elapsed_s, "gpu_elapsed_s": gpu_elapsed_s, "raw_input_bytes": plan.raw_input_bytes,
        "prompt_tokens": prompt_tok, "completion_tokens": comp_tok, "chunks": len(active_chunks),
        "chunks_done": chunks_done, "chunks_failed": chunks_failed,
        **({"chunks_prefiltered": chunks_prefiltered} if chunks_prefiltered else {}),
        **({"slots_used": chunk_workers} if chunk_workers > 1 else {}), **({"async_job": True} if is_async else {}),
        "mode": "answer", "wave": wave, "tier": prof.tier, **quota,
    }
    if emit_telemetry:
        record_telemetry_event({
            "tool": "read", "mode": "answer", "status": status, "wave": wave, "tier": prof.tier, "model_id": prof.model_id,
            "deep": False, "elapsed_s": elapsed_s, "gpu_elapsed_s": gpu_elapsed_s, "verified_count": ver_c, "flagged_count": flag_c,
            "coverage": hunks["coverage"], "partial_reasons": hunks["partial_reasons"], "missed_task_terms_count": len(hunks["missed_task_terms"]),
            "route_reason": route_reason, **({"routed_from": routed_from} if routed_from else {}), **({"async_job": True} if is_async else {}),
            "net_tokens_saved": int(quota.get("net_tokens_saved") or 0), "weighted_tokens_saved": int(quota.get("weighted_tokens_saved") or 0),
            "native_baseline_tokens": int(quota.get("native_baseline_tokens") or 0),
        })
    if status == "ok" and chunks_failed == 0 and all_parsed_json:
        _cache_put(cache_key, resp)
    return resp


def _execute_wave1_arch_c_read(
    *, task: str, context_items: list[tuple[Path, tuple[int, int] | None]], repo_root: Path | None,
    wave: str, api_url: str | None, routed_from: str | None, route_reason: str, async_job: bool = False,
    include_git_diff: bool = False, pre_prof: Any = None, max_gpu_slots: int | None = None,
    slot_cap: int | None = None, workers_hint: int | None = None, multi_slot_hint: bool = False,
    emit_telemetry: bool = True, is_async_context: bool = False, max_hunk_budget: int = 4800,
) -> dict[str, Any]:
    """Wave 1/2 1-file & Wave 3A multi-file/git-diff Architecture C Span-Locator Read."""
    t0 = time.perf_counter()
    if len(context_items) > 1 and not is_wave_enabled("3A", wave=wave):
        _, rej_mf = check_allowed("read.multi_file_gpu", tier="M", wave=wave)
        return {
            **(rej_mf or {"status": "wave_disabled", "capability": "read.multi_file_gpu", "active_wave": wave, "required_wave": "3A"}),
            "reason": f"Capability 'read.multi_file_gpu' requires Wave 3A (active: Wave {wave}). Use Wave 0 mode='extract'|'outline'|'slice' for multi-file batches, or pass 1 file per mode='answer' call.",
        }
    if include_git_diff and repo_root is None:
        raise SafetyFirewallError("[MISSING_REPO] `repo` is required when `include_git_diff=True`.")

    mgr = get_sprint_manager()
    prof = pre_prof if pre_prof is not None else discover_backend(api_url=api_url)
    eff_tier = prof.tier if prof.state == "ONLINE_READY" else "0-GPU"
    if prof.state != "ONLINE_READY" or prof.vram_regime == "degraded_offload":
        if routed_from == "auto" and not include_git_diff:
            fb_reason = "fallback_degraded_offload" if (prof.state == "ONLINE_READY" and prof.vram_regime == "degraded_offload") else f"fallback_backend_{prof.state.lower()}"
            excl_fb = {p.name for p, _ in context_items}
            fb_has_t = bool(_extract_recall_terms(task, exclude_files=excl_fb))
            fb_mode = "extract" if (fb_has_t or not all(p.suffix.lower() in _AST_OUTLINE_SUFFIXES for p, _ in context_items)) else "outline"
            fb_key = _read_cache_key(wave, fb_mode, task, context_items, repo_root, backend_key=f"{prof.state}:{prof.vram_regime}:0-GPU")
            if (fb_hit := _cache_get(fb_key)) is not None:
                fb_hit["cached"] = True
                if isinstance(fb_hit.get("metrics"), dict):
                    fb_hit["metrics"].update({"elapsed_s": 0.0, "gpu_elapsed_s": 0.0, "cached": True})
                fb_resp = fb_hit
            else:
                fb_resp = _execute_wave0_read(eff_mode=fb_mode, task=("" if fb_mode == "outline" else task), context_items=context_items, repo_root=repo_root, emit_telemetry=emit_telemetry)
                fb_resp.update({"routed_from": "auto", "fallback_from": "answer", "route_reason": fb_reason, "backend_state": prof.state, "vram_regime": prof.vram_regime})
                if fb_resp.get("status") == "ok":
                    _cache_put(fb_key, fb_resp)
            return {**mgr.register_instant_job("read", fb_resp), "wave": wave, "mode": fb_mode, "routed_from": "auto", "fallback_from": "answer"} if async_job else fb_resp
        cap_fail = "read.git_diff" if include_git_diff else "read.answer"
        _, rej = check_allowed(cap_fail, tier=eff_tier, wave=wave, vram_regime=prof.vram_regime)
        return {**(rej or {"status": "handoff_to_cloud", "capability": cap_fail, "active_wave": wave}), "mode": "answer", "backend_state": prof.state, "vram_regime": prof.vram_regime}

    ok_ans, rej_ans = check_allowed("read.answer", tier=prof.tier, wave=wave, vram_regime=prof.vram_regime)
    if not ok_ans:
        return rej_ans  # type: ignore[return-value]
    if async_job:
        ok_as, rej_as = check_allowed("read.async", tier=prof.tier, wave=wave, vram_regime=prof.vram_regime)
        if not ok_as:
            return rej_as  # type: ignore[return-value]
    if include_git_diff:
        ok_gd, rej_gd = check_allowed("read.git_diff", tier=prof.tier, wave=wave, vram_regime=prof.vram_regime)
        if not ok_gd:
            return rej_gd  # type: ignore[return-value]
    if len(context_items) > 1:
        ok_mf, rej_mf = check_allowed("read.multi_file_gpu", tier=prof.tier, wave=wave, vram_regime=prof.vram_regime)
        if not ok_mf:
            if routed_from == "auto" and not include_git_diff and get_tier_profile(prof.tier).multi_file_auto_fallback:
                fb_resp = _execute_wave0_read(eff_mode="extract", task=task, context_items=context_items, repo_root=repo_root, emit_telemetry=emit_telemetry)
                fb_resp.update({"routed_from": "auto", "fallback_from": "answer", "route_reason": "fallback_tier_s_multi_file", "tier_attempted": prof.tier})
                return {**mgr.register_instant_job("read", fb_resp), "wave": wave, "mode": "extract", "routed_from": "auto", "fallback_from": "answer"} if async_job else fb_resp
            return rej_mf  # type: ignore[return-value]

    spec = get_tier_profile(prof.tier)
    diff_txt = ""
    diff_sha = ""
    diff_lines_all: list[str] = []
    if include_git_diff and repo_root is not None:
        diff_cap_b = spec.review_diff_bytes or 163_840
        diff_txt = capture_git_diff(repo_root, tier=prof.tier, max_bytes=diff_cap_b, paths=[p for p, _ in context_items])
        if "\n... [diff truncated at " in diff_txt:
            return {
                "status": "handoff_to_cloud", "mode": "answer", "wave": wave, "tier": prof.tier,
                "capability": "read.git_diff", "tier_diff_cap": diff_cap_b,
                "reason": f"Git diff exceeded Tier {prof.tier} limit ({diff_cap_b:,} B) and was truncated; narrow `files` or inspect natively.",
            }
        if diff_txt.strip():
            diff_sha = hashlib.sha256(diff_txt.encode("utf-8", errors="ignore")).hexdigest()[:16]
            for _rel, d_lns, _db in format_diff_with_real_lines(diff_txt):
                diff_lines_all.extend(d_lns)

    bkey = f"ONLINE:{prof.tier}:{prof.model_id}:{prof.context_length}"
    cache_key = _read_cache_key(wave, "answer", task, context_items, repo_root, include_git_diff=include_git_diff, diff_sha=diff_sha, backend_key=bkey)
    if (cached := _cache_get(cache_key)) is not None:
        cached["cached"] = True
        if routed_from:
            cached["routed_from"] = routed_from
            cached["route_reason"] = route_reason
        if isinstance(cached.get("metrics"), dict):
            cached["metrics"].update({"elapsed_s": 0.0, "gpu_elapsed_s": 0.0, "cached": True})
        if async_job:
            return {**mgr.register_instant_job("read", cached), "wave": wave, "mode": "answer", "cached": True}
        return cached

    # P-1 + D-2c + Wave 3A: Plan from declarative TIER_PROFILES, micro-prefilter + repack BEFORE tier caps!
    raw_cap = spec.max_raw_chunks or 32
    eff_slots = max(1, min(max_gpu_slots if max_gpu_slots is not None else get_effective_slots(prof, deep=False), spec.max_slots or 1)) if is_wave_enabled("3A", wave=wave) else 1
    plan = build_execution_plan(
        prof, prompt=task, context_items=context_items, repo_root=repo_root,
        include_git_diff=include_git_diff, precomputed_diff=(diff_txt if include_git_diff else None),
        multi_slot=(multi_slot_hint or (eff_slots > 1 and is_wave_enabled("3A", wave=wave))),
        deep=False, max_output_tokens=(spec.arch_c_max_out or ARCH_C_MAX_OUTPUT_TOKENS), max_chunks=raw_cap,
    )
    if not plan.allowed:
        return {
            "status": "handoff_to_cloud", "mode": "answer", "wave": wave, "tier": prof.tier,
            "reason": plan.handoff_reason or "Payload exceeds local execution plan bounds.",
            **({"chunks_needed": len(plan.chunks), "max_chunks": raw_cap} if plan.chunks else {}),
        }

    exclude_names = [s.split("#", 1)[0] for ch in plan.chunks for s in ch.slices] + [p.name for p, _ in context_items]
    raw_terms = _extract_recall_terms(task, exclude_files=set(exclude_names))
    has_targets = bool(raw_terms) and not _is_stray_unit_prose_query(task, raw_terms)
    active_chunks, chunks_prefiltered = _micro_prefilter_and_repack(
        prof=prof, plan=plan, task=task, context_items=context_items,
        repo_root=repo_root, exclude_names=exclude_names, has_targets=has_targets,
        include_git_diff=bool(include_git_diff and diff_txt.strip()),
        diff_txt=(diff_txt if include_git_diff else ""),
    )
    max_ch_post = (spec.max_post_pf_targeted if has_targets else spec.max_post_pf_untargeted) or 32
    est_post_s = (
        sum(c.est_tokens for c in active_chunks) / max(50.0, prof.pp_tok_s)
        + (350.0 * len(active_chunks)) / max(5.0, prof.tg_tok_s)
        + 0.35 * len(active_chunks)
    )
    eta_limit_s = 45.0 if (async_job or is_async_context) else 25.0
    over_chunks = len(active_chunks) > max_ch_post
    eta_exceeded = (not over_chunks) and (spec.eta_guard_enabled and len(active_chunks) > 1 and est_post_s > eta_limit_s)

    if over_chunks or eta_exceeded:
        fb_reason = "fallback_tier_s_eta_cap" if eta_exceeded else "fallback_tier_s_chunk_cap"
        # P-2: Zero-Turn-Loss mode='auto' fallback -> 0-GPU extract (targeted) or outline (untargeted) in ~2.5 ms!
        if routed_from == "auto" and not include_git_diff:
            fb_mode = "extract" if has_targets else "outline"
            fb_key = _read_cache_key(wave, fb_mode, task, context_items, repo_root, backend_key=f"{bkey}:{fb_reason}:0-GPU")
            if (fb_hit := _cache_get(fb_key)) is not None:
                fb_hit["cached"] = True
                if isinstance(fb_hit.get("metrics"), dict):
                    fb_hit["metrics"].update({"elapsed_s": 0.0, "gpu_elapsed_s": 0.0, "cached": True})
                fb_resp = fb_hit
            else:
                fb_task = "" if fb_mode == "outline" else task
                fb_resp = _execute_wave0_read(eff_mode=fb_mode, task=fb_task, context_items=context_items, repo_root=repo_root, emit_telemetry=emit_telemetry)
                fb_resp.update({
                    "routed_from": "auto", "fallback_from": "answer", "route_reason": fb_reason,
                    "tier_attempted": prof.tier, "chunks_needed": len(active_chunks), "max_chunks": max_ch_post,
                })
                if fb_resp.get("status") == "ok":
                    _cache_put(fb_key, fb_resp)
            if async_job:
                return {**mgr.register_instant_job("read", fb_resp), "wave": wave, "mode": fb_mode, "routed_from": "auto", "fallback_from": "answer"}
            return fb_resp
        reason_txt = (
            f"Tier S predicted GPU ETA ({est_post_s:.1f}s) exceeds {eta_limit_s:.0f}s bound across {len(active_chunks)} chunks."
            if eta_exceeded
            else f"Payload requires {len(active_chunks)} post-prefilter chunk(s) (Tier S cap={max_ch_post}; raw={len(plan.chunks)}). Narrow `files`, pass #L slices, or use mode='auto'|'extract'."
        )
        return {
            "status": "handoff_to_cloud", "mode": "answer", "wave": wave, "tier": prof.tier,
            "reason": reason_txt, "chunks_needed": len(active_chunks), "max_chunks": max_ch_post,
            **({"chunks_prefiltered": chunks_prefiltered} if chunks_prefiltered else {}),
        }

    # D-2a (2a-Arch-D): Inference-unit (per-chunk) GPU slot + adaptive 1-chunk sync floor + lifecycle job tracking!
    est_1ch_s = (max((c.est_tokens for c in active_chunks), default=2000) / max(50.0, prof.pp_tok_s)) + (350.0 / max(5.0, prof.tg_tok_s)) + 0.5
    gate_wait_s = max(15.0, min(30.0, round(2.0 * est_1ch_s, 1)))
    ch_kw: dict[str, Any] = {
        "prof": prof, "plan": plan, "task": task, "context_items": context_items, "repo_root": repo_root,
        "wave": wave, "cache_key": cache_key, "routed_from": routed_from, "route_reason": route_reason,
        "pre_chunks": active_chunks, "chunks_prefiltered": chunks_prefiltered,
        "mgr": mgr, "gate_wait_s": gate_wait_s, "has_targets": has_targets,
        "eff_slots": eff_slots, "slot_cap": slot_cap, "workers_hint": workers_hint,
        "diff_lines_all": (diff_lines_all or None), "emit_telemetry": emit_telemetry, "max_hunk_budget": max_hunk_budget,
    }
    if async_job:
        sub = mgr.submit_gpu_managed(
            "read",
            lambda: _run_arch_c_chunks(**ch_kw, turn_budget_s=ASYNC_JOB_BUDGET_S, is_async=True, t0=time.perf_counter()),
            max_slots=eff_slots,
        )
        return {**sub, "wave": wave, "mode": "answer", "tier": prof.tier, **({"routed_from": routed_from} if routed_from else {})}

    if is_async_context:
        return _run_arch_c_chunks(**ch_kw, turn_budget_s=ASYNC_JOB_BUDGET_S, is_async=True, t0=t0)

    with mgr.track_gpu_job():
        return _run_arch_c_chunks(**ch_kw, turn_budget_s=SYNC_TURN_BUDGET_S, is_async=False, t0=t0)


_MAX_TASKS_BATCH = 8


def _run_read_tasks_fanout(
    *, tasks: list[dict[str, Any]], default_repo: str | None, wave: str, async_job: bool, api_url: str | None,
) -> dict[str, Any]:
    """Wave 3A Tier M/L parallel sub-task fan-out (`<=eff_slots` sync GPU tasks, `<=8` async; 0-GPU tasks consume 0 slots)."""
    t0 = time.perf_counter()
    if not isinstance(tasks, list) or not tasks:
        raise ValueError("apprentice_read `tasks` must be a non-empty list of task objects.")
    if len(tasks) > _MAX_TASKS_BATCH:
        raise ValueError(f"apprentice_read `tasks` supports at most {_MAX_TASKS_BATCH} sub-tasks per call (got {len(tasks)}).")

    prepared: list[dict[str, Any]] = []
    for idx, raw_t in enumerate(tasks):
        if not isinstance(raw_t, dict):
            raise ValueError(f"Sub-task #{idx} must be a dict.")
        if raw_t.get("tasks") is not None:
            raise ValueError(f"Sub-task #{idx} cannot nest `tasks`.")
        if bool(raw_t.get("deep", False)):
            ok_d, rej_d = check_allowed("deep", tier="0-GPU", wave=wave)
            if not ok_d:
                return rej_d  # type: ignore[return-value]
        sub_mode = str(raw_t.get("mode") or "auto").strip().lower()
        cap = _READ_MODE_TO_CAP.get(sub_mode)
        if cap is None:
            raise ValueError(f"Sub-task #{idx} has unknown mode {sub_mode!r}.")
        if not is_wave_enabled(str(CAPABILITY_MATRIX[cap]["min_wave"]), wave=wave):
            _, rej_m = check_allowed(cap, tier="0-GPU", wave=wave)
            return rej_m  # type: ignore[return-value]
        if sub_mode not in {"outline", "extract", "sieve", "slice", "auto", "answer"}:
            return {"status": "wave_disabled", "capability": cap, "active_wave": wave, "reason": f"GPU read mode '{sub_mode}' not yet activated."}
        sub_task = str(raw_t.get("task") or "")
        sub_files = raw_t.get("files")
        sub_repo = str(raw_t.get("repo") or default_repo or "").strip() or None
        sub_diff = bool(raw_t.get("include_git_diff", False))
        sub_repo_root = _resolve_repo(sub_repo, sub_files)
        sub_ctx = resolve_context_items(sub_files or [], repo_root=sub_repo_root, require_exists=True)
        if not sub_ctx:
            raise ValueError(f"Sub-task #{idx} requires at least one existing file in `files`.")
        eff_m, r_from, r_reason = sub_mode, None, f"explicit:{sub_mode}"
        if sub_mode == "auto":
            r_from = "auto"
            eff_m, r_reason = _resolve_auto_route(sub_ctx, task=sub_task, include_git_diff=sub_diff)
        prepared.append({
            "idx": idx, "task": sub_task, "mode": sub_mode, "eff_mode": eff_m,
            "routed_from": r_from, "route_reason": r_reason, "repo_root": sub_repo_root,
            "context_items": sub_ctx, "include_git_diff": sub_diff,
        })

    mgr = get_sprint_manager()
    gpu_indices = [p["idx"] for p in prepared if p["eff_mode"] == "answer"]
    prof: Any = None
    if gpu_indices:
        prof = discover_backend(api_url=api_url)
        eff_tier = prof.tier if prof.state == "ONLINE_READY" else "0-GPU"
        ok_tk, rej_tk = check_allowed("read.tasks", tier=eff_tier, wave=wave, vram_regime=prof.vram_regime)
        if not ok_tk:
            return {**(rej_tk or {"status": "handoff_to_cloud", "capability": "read.tasks"}), "mode": "tasks", "backend_state": prof.state, "vram_regime": prof.vram_regime}
        spec = get_tier_profile(prof.tier)
        eff_slots = max(1, min(get_effective_slots(prof, deep=False), spec.max_slots or 1))
        if not async_job and len(gpu_indices) > eff_slots:
            return {
                "status": "handoff_to_cloud", "capability": "read.tasks", "mode": "tasks", "wave": wave, "tier": prof.tier,
                "gpu_tasks": len(gpu_indices), "max_sync_slots": eff_slots,
                "reason": f"Sync tasks=[...] accepts <={eff_slots} GPU sub-task(s) on Tier {prof.tier} (got {len(gpu_indices)}); split batch or pass async_job=True.",
            }
        batch_tier, batch_model = prof.tier, prof.model_id
    else:
        eff_slots, batch_tier, batch_model = 0, "0-GPU", "0-gpu-python"

    def _run_batch(run_t0: float, *, as_async: bool) -> dict[str, Any]:
        results: list[dict[str, Any] | None] = [None] * len(prepared)
        cpu_jobs = [p for p in prepared if p["eff_mode"] != "answer"]
        gpu_jobs = [p for p in prepared if p["eff_mode"] == "answer"]
        per_wire = max(1800, 7000 // len(prepared)) if len(prepared) > 1 else None

        def _exec_cpu(item: dict[str, Any]) -> dict[str, Any]:
            try:
                ck = _read_cache_key(wave, f"{item['eff_mode']}:{per_wire or 0}", item["task"], item["context_items"], item["repo_root"], backend_key="0-GPU")
                if (hit := _cache_get(ck)) is not None:
                    hit["cached"] = True
                    if isinstance(hit.get("metrics"), dict):
                        hit["metrics"].update({"elapsed_s": 0.0, "gpu_elapsed_s": 0.0, "cached": True})
                    return hit
                r0 = _execute_wave0_read(
                    eff_mode=item["eff_mode"], task=item["task"], context_items=item["context_items"],
                    repo_root=item["repo_root"], emit_telemetry=False, max_wire_chars=per_wire,
                )
                if item["routed_from"]:
                    r0["routed_from"], r0["route_reason"] = item["routed_from"], item["route_reason"]
                if r0.get("status") == "ok":
                    _cache_put(ck, r0)
                return r0
            except Exception as exc:
                return {"status": "error", "mode": item["eff_mode"], "wave": wave, "tier": "0-GPU", "error": str(exc)[:240]}

        gpu_workers = max(1, min(eff_slots, len(gpu_jobs))) if gpu_jobs else 0
        per_task_chunk_slots = 1 if len(gpu_jobs) > 1 else eff_slots

        def _exec_gpu(item: dict[str, Any]) -> dict[str, Any]:
            try:
                return _execute_wave1_arch_c_read(
                    task=item["task"], context_items=item["context_items"], repo_root=item["repo_root"],
                    wave=wave, api_url=api_url, routed_from=item["routed_from"], route_reason=item["route_reason"],
                    async_job=False, include_git_diff=item["include_git_diff"], pre_prof=prof,
                    max_gpu_slots=per_task_chunk_slots, slot_cap=eff_slots, workers_hint=gpu_workers,
                    multi_slot_hint=(len(gpu_jobs) > 1), emit_telemetry=False, is_async_context=as_async,
                    max_hunk_budget=per_wire or 4800,
                )
            except Exception as exc:
                return {"status": "error", "mode": "answer", "wave": wave, "tier": batch_tier, "error": str(exc)[:240]}

        # Overlap 0-GPU CPU sub-tasks concurrently with GPU sub-tasks & bracket gpu_t0 strictly around GPU work!
        cpu_pool: ThreadPoolExecutor | None = None
        cpu_futs: list[tuple[int, Any]] = []
        if cpu_jobs and (gpu_jobs or len(cpu_jobs) > 1):
            cpu_pool = ThreadPoolExecutor(max_workers=min(4, len(cpu_jobs)), thread_name_prefix="apprentice-cpu-t")
            cpu_futs = [(item["idx"], cpu_pool.submit(_exec_cpu, item)) for item in cpu_jobs]
        elif len(cpu_jobs) == 1:
            results[cpu_jobs[0]["idx"]] = _exec_cpu(cpu_jobs[0])
        try:
            wall_gpu_s = 0.0
            if gpu_jobs:
                gpu_t0 = time.perf_counter()
                with mgr.track_gpu_job():
                    if gpu_workers > 1:
                        with ThreadPoolExecutor(max_workers=gpu_workers, thread_name_prefix="apprentice-gpu-t") as gpool:
                            for item, r_gpu in zip(gpu_jobs, gpool.map(_exec_gpu, gpu_jobs)):
                                results[item["idx"]] = r_gpu
                    else:
                        for item in gpu_jobs:
                            results[item["idx"]] = _exec_gpu(item)
                wall_gpu_s = round(time.perf_counter() - gpu_t0, 3)
            for c_idx, fut in cpu_futs:
                results[c_idx] = fut.result()
        finally:
            if cpu_pool is not None:
                cpu_pool.shutdown(wait=True)

        final_res = [r or {"status": "error", "error": "Sub-task produced no result."} for r in results]
        ok_cnt = sum(1 for r in final_res if r.get("status") == "ok")
        fail_cnt = len(final_res) - ok_cnt
        agg_st = "ok" if ok_cnt == len(final_res) else ("partial" if ok_cnt > 0 else str(final_res[0].get("status") or "error"))
        elapsed_s = round(time.perf_counter() - run_t0, 4)
        raw_b = sum(int((r.get("metrics") or {}).get("raw_input_bytes") or 0) for r in final_res)
        ver_c = sum(int((r.get("grounding") or {}).get("verified_count") or 0) for r in final_res)
        flag_c = sum(int((r.get("grounding") or {}).get("flagged_count") or 0) for r in final_res)
        out_resp: dict[str, Any] = {
            "status": agg_st, "mode": "tasks", "wave": wave, "tier": batch_tier, "model_id": batch_model,
            "task_count": len(final_res), "ok_count": ok_cnt, "failed_count": fail_cnt,
            "results": final_res,
            "grounding": {"verified_count": ver_c, "flagged_count": flag_c, "verified_pct": round(100.0 * ver_c / (ver_c + flag_c), 1) if (ver_c + flag_c) > 0 else None},
        }
        quota = _compute_wave0_metrics(raw_b, out_resp)
        out_resp["metrics"] = {
            "elapsed_s": elapsed_s, "gpu_elapsed_s": min(wall_gpu_s, elapsed_s),
            "slots_used": gpu_workers, "raw_input_bytes": raw_b, "mode": "tasks", "wave": wave, "tier": batch_tier,
            **({"async_job": True} if as_async else {}), **quota,
        }
        record_telemetry_event({
            "tool": "read", "mode": "tasks", "status": agg_st, "wave": wave, "tier": batch_tier,
            "model_id": batch_model, "deep": False, "elapsed_s": elapsed_s, "gpu_elapsed_s": min(wall_gpu_s, elapsed_s),
            "verified_count": ver_c, "flagged_count": flag_c, **({"async_job": True} if as_async else {}),
            "net_tokens_saved": int(quota.get("net_tokens_saved") or 0),
            "weighted_tokens_saved": int(quota.get("weighted_tokens_saved") or 0),
            "native_baseline_tokens": int(quota.get("native_baseline_tokens") or 0),
        })
        return out_resp

    if async_job:
        if not gpu_indices:
            done_cpu = _run_batch(t0, as_async=True)
            return {**mgr.register_instant_job("read[tasks]", done_cpu), "wave": wave, "mode": "tasks", "tier": batch_tier, "task_count": len(prepared)}
        sub = mgr.submit_gpu_managed("read[tasks]", lambda: _run_batch(time.perf_counter(), as_async=True), max_slots=eff_slots)
        return {**sub, "wave": wave, "mode": "tasks", "tier": batch_tier, "task_count": len(prepared)}

    return _run_batch(t0, as_async=False)


def run_read(
    *, task: str = "", mode: str = "extract", tasks: list[dict[str, Any]] | None = None,
    files: list[str] | None = None, repo: str | None = None, include_git_diff: bool = False,
    deep: bool = False, async_job: bool = False, api_url: str | None = None,
) -> dict[str, Any]:
    """Wave-gated file reader: W0 0-GPU; W1 1-file Arch-C; W2 1-slot async; W3A 2-slot tasks, multi-file & git diff."""
    wave = get_active_wave()
    for flag, op in ((deep, "deep"), (tasks is not None, "read.tasks"), (include_git_diff, "read.git_diff")):
        if flag and not is_wave_enabled(str(CAPABILITY_MATRIX[op]["min_wave"]), wave=wave):
            _, rej = check_allowed(op, tier="0-GPU", wave=wave)
            return rej  # type: ignore[return-value]
    if async_job and not is_wave_enabled("2", wave=wave):
        _, rej = check_allowed("read.async", tier="0-GPU", wave=wave)
        return rej  # type: ignore[return-value]

    if tasks is not None:
        return _run_read_tasks_fanout(tasks=tasks, default_repo=repo, wave=wave, async_job=async_job, api_url=api_url)

    m_norm = (mode or ("auto" if is_wave_enabled("1", wave=wave) else "extract")).strip().lower()
    cap = _READ_MODE_TO_CAP.get(m_norm)
    if cap is None:
        allowed_m = "auto, answer, outline, extract, sieve, slice" if is_wave_enabled("1", wave=wave) else "outline, extract, sieve, slice"
        raise ValueError(f"Unknown mode '{mode}'. Use: {allowed_m}.")
    req_wave = str(CAPABILITY_MATRIX[cap]["min_wave"])
    if not is_wave_enabled(req_wave, wave=wave):
        _, rej = check_allowed(cap, tier="0-GPU", wave=wave)
        return rej  # type: ignore[return-value]
    if m_norm not in {"outline", "extract", "sieve", "slice", "auto", "answer"}:
        return {"status": "wave_disabled", "capability": cap, "active_wave": wave, "reason": f"GPU read mode '{m_norm}' not yet activated."}

    repo_root = _resolve_repo(repo, files)
    context_items = resolve_context_items(files or [], repo_root=repo_root, require_exists=True)
    if not context_items:
        raise ValueError("apprentice_read requires at least one existing file in `files`.")

    eff_mode, routed_from, route_reason = m_norm, None, f"explicit:{m_norm}"
    if m_norm == "auto":
        routed_from = "auto"
        eff_mode, route_reason = _resolve_auto_route(context_items, task=task, include_git_diff=include_git_diff)

    if eff_mode == "answer":
        return _execute_wave1_arch_c_read(
            task=task, context_items=context_items, repo_root=repo_root, wave=wave,
            api_url=api_url, routed_from=routed_from, route_reason=route_reason,
            async_job=async_job, include_git_diff=include_git_diff,
        )

    cache_key = _read_cache_key(wave, eff_mode, task, context_items, repo_root, backend_key="0-GPU")
    if (cached := _cache_get(cache_key)) is not None:
        cached["cached"] = True
        if routed_from:
            cached["routed_from"] = routed_from
            cached["route_reason"] = route_reason
        if isinstance(cached.get("metrics"), dict):
            cached["metrics"].update({"elapsed_s": 0.0, "gpu_elapsed_s": 0.0, "cached": True})
        if async_job:
            return {**get_sprint_manager().register_instant_job("read", cached), "wave": wave, "mode": eff_mode, "cached": True}
        return cached
    resp = _execute_wave0_read(eff_mode=eff_mode, task=task, context_items=context_items, repo_root=repo_root)
    if routed_from:
        resp["routed_from"] = routed_from
        resp["route_reason"] = route_reason
    if resp.get("status") == "ok":
        _cache_put(cache_key, resp)
    if async_job:
        return {**get_sprint_manager().register_instant_job("read", resp), "wave": wave, "mode": eff_mode, **({"routed_from": routed_from} if routed_from else {})}
    return resp


def run_draft(
    *, target_file: str = "", prompt: str = "", context_files: list[str] | None = None,
    repo: str | None = None, staging_dir: str | None = None, smoke_cmd: list[str] | str | None = None,
    async_job: bool = False, apply_on_ok: bool = True, api_url: str | None = None,
) -> dict[str, Any]:
    """Wave 3B Tier M/L bounded file-grounded draft engine (hard-rejected with 0 probes until Wave 3B)."""
    t0, wave = time.perf_counter(), get_active_wave()
    if not is_wave_enabled("3B", wave=wave):
        _, rej = check_allowed("draft.bounded", tier="0-GPU", wave=wave)
        return rej  # type: ignore[return-value]
    if async_job:
        ok_as, rej_as = check_allowed("runtime.async_pool", tier="0-GPU", wave=wave)
        if not ok_as:
            return rej_as  # type: ignore[return-value]

    repo_root = _resolve_repo(repo, context_files)
    validated = validate_draft_inputs(
        target_file=target_file, prompt=prompt, context_files=context_files,
        repo_root=repo_root, staging_dir=staging_dir,
    )
    prof = discover_backend(api_url=api_url)
    eff_tier = prof.tier if prof.state == "ONLINE_READY" else "0-GPU"
    if prof.state != "ONLINE_READY" or prof.vram_regime == "degraded_offload":
        _, rej = check_allowed("draft.bounded", tier=eff_tier, wave=wave, vram_regime=prof.vram_regime)
        return {
            **(rej or {"status": "handoff_to_cloud", "capability": "draft.bounded", "active_wave": wave}),
            "backend_state": prof.state, "vram_regime": prof.vram_regime,
        }
    ok_dr, rej_dr = check_allowed("draft.bounded", tier=prof.tier, wave=wave, vram_regime=prof.vram_regime)
    if not ok_dr:
        return rej_dr  # type: ignore[return-value]

    prepared, reject = prepare_draft_request(prof=prof, validated=validated)
    if reject is not None or prepared is None:
        return {**(reject or {"status": "handoff_to_cloud"}), "wave": wave}

    mgr = get_sprint_manager()
    dr_kw: dict[str, Any] = {
        "prof": prof, "prepared": prepared, "wave": wave, "smoke_cmd": smoke_cmd,
        "apply_on_ok": bool(apply_on_ok), "chat_fn": chat_completion, "mgr": mgr,
    }
    if async_job:
        sub = mgr.submit_gpu_managed(
            "draft",
            lambda: execute_bounded_draft(**dr_kw, is_async=True, turn_budget_s=ASYNC_JOB_BUDGET_S, t0=time.perf_counter()),
            max_slots=prepared["eff_slots"],
        )
        return {**sub, "wave": wave, "tier": prof.tier, "target_file": prepared["target_file"]}
    with mgr.track_gpu_job():
        return execute_bounded_draft(**dr_kw, is_async=False, turn_budget_s=SYNC_TURN_BUDGET_S, t0=t0)


def _repo_validator_alerts(repo_root: Path) -> list[str]:
    if not has_untrusted_repo_validators(repo_root):
        return []
    return ["[REPO_VALIDATOR_BLOCKED] Ignored untrusted 'validators' in repo .apprentice.json; configure user-owned ~/.config/apprentice/validators.json instead."]


def run_review(
    *, repo: str, files: list[str] | None = None, include_git_diff: bool = True, focus: str = "",
    deep: bool = False, async_job: bool = False, api_url: str | None = None,
    _allow_tier_s_scoped: bool = False, _error_only: bool = False,
) -> dict[str, Any]:
    """Wave 0 CPU verification + Wave 2 hardened 1-file diff GPU critic & CPU/GPU async jobs."""
    wave = get_active_wave()
    for flag, op in ((deep, "deep"), (async_job, "runtime.async_pool")):
        if flag:
            ok, rej = check_allowed(op, tier="0-GPU", wave=wave)
            if not ok:
                return rej  # type: ignore[return-value]
    f_clean = (focus or "").strip()
    f_low = f_clean.lower()
    wants_gpu_critic = f_low in {"gpu", "critic", "second-eyes", "second_eyes"}
    if wants_gpu_critic and not is_wave_enabled("2", wave=wave):
        _, rej = check_allowed("review.gpu_1file", tier="0-GPU", wave=wave)
        return rej  # type: ignore[return-value]

    repo_root = _resolve_repo(repo, files)
    if repo_root is None:
        raise SafetyFirewallError("[MISSING_REPO] `repo` is required for apprentice_review.")

    explicit_files = bool(files)
    context_items = resolve_context_items(files or [], repo_root=repo_root, require_exists=True)
    target_paths = [p for p, _ in context_items] or discover_changed_files(repo_root)

    def _run_cpu_only() -> dict[str, Any]:
        t0 = time.perf_counter()
        alerts = _repo_validator_alerts(repo_root)
        is_focused_run = f_low in {"tests", "validators"} or f_low.startswith(("tests:", "validators:"))
        cpu_checks = run_builtin_cpu_checks(
            repo_root, target_paths, include_git_diff=include_git_diff,
            include_diff_preview=(not is_focused_run or (explicit_files and include_git_diff)),
            scope_diff_to_targets=explicit_files,
        )
        tests_res = run_test_distiller(repo_root, focus=f_clean) if (f_low == "tests" or f_low.startswith("tests:")) else None
        val_res = run_user_validators(repo_root, target_paths, focus=f_clean) if (f_low == "validators" or f_low.startswith("validators:")) else None
        all_passed = bool(cpu_checks.get("ok")) and (tests_res is None or bool(tests_res.get("ok"))) and (val_res is None or bool(val_res.get("ok")))
        elapsed_s = round(time.perf_counter() - t0, 4)
        raw_b = sum((p.stat().st_size for p in target_paths if p.is_file()), 0) + int((tests_res or {}).get("raw_output_bytes") or 0) + sum(int(r.get("raw_output_bytes") or 0) for r in ((val_res or {}).get("results") or []))
        resp: dict[str, Any] = {
            "status": "ok", "wave": wave, "tier": "0-GPU", "all_passed": all_passed, "cpu_checks": cpu_checks,
            **({"tests": tests_res} if tests_res is not None else {}),
            **({"validators": val_res} if val_res is not None else {}),
            **({"security_alerts": alerts} if alerts else {}),
        }
        quota = _compute_wave0_metrics(raw_b, resp)
        resp["metrics"] = {"elapsed_s": elapsed_s, "gpu_elapsed_s": 0.0, "raw_input_bytes": raw_b, "wave": wave, "tier": "0-GPU", **quota}
        _emit_wave0_telemetry("review", mode=(f_low.split(":", 1)[0] or "cpu"), status="ok", elapsed_s=elapsed_s, verified_count=1 if all_passed else 0, quota=quota)
        return resp

    mgr = get_sprint_manager()
    if not wants_gpu_critic:
        if async_job:
            sub = mgr.submit_cpu("review", _run_cpu_only)
            return {**sub, "wave": wave, "tier": "0-GPU", "focus": f_low or "cpu"}
        return _run_cpu_only()

    # Wave 2+ Hardened Diff-Only GPU Critic: pre-triage manifest via `git diff -z --numstat` (skips docs/lockfiles/binaries/deleted BEFORE body capture!)
    t0 = time.perf_counter()
    alerts = _repo_validator_alerts(repo_root)

    # 1) Enforce Wave-2 explicit 1-file aperture BEFORE diff capture / GPU probe (0 ms)
    if explicit_files and len(target_paths) > 1 and not is_wave_enabled("3A", wave=wave):
        cpu_checks = run_builtin_cpu_checks(
            repo_root, target_paths, include_git_diff=True, include_diff_preview=True, scope_diff_to_targets=True,
        )
        _, rej_mf = check_allowed("review.gpu", tier="M", wave=wave)
        elapsed_s = round(time.perf_counter() - t0, 4)
        raw_b = sum((p.stat().st_size for p in target_paths if p.is_file()), 0)
        resp_w2: dict[str, Any] = {
            "status": "wave_disabled", "wave": wave, "tier": "0-GPU", "all_passed": bool(cpu_checks.get("ok")),
            "cpu_checks": cpu_checks,
            "gpu_review": {"status": "wave_disabled", "reason": "Multi-file GPU diff review requires Wave 3A; pass 1 file in `files`.", "findings": []},
            **({"security_alerts": alerts} if alerts else {}),
            **{k: v for k, v in (rej_mf or {}).items() if k != "status"},
        }
        quota = _compute_wave0_metrics(raw_b, resp_w2)
        resp_w2["metrics"] = {"elapsed_s": elapsed_s, "gpu_elapsed_s": 0.0, "raw_input_bytes": raw_b, "wave": wave, "tier": "0-GPU", **quota}
        _emit_wave0_telemetry("review", mode="gpu_1file", status="wave_disabled", elapsed_s=elapsed_s, verified_count=1 if resp_w2["all_passed"] else 0, quota=quota)
        return resp_w2

    # 2) Pre-diff 0-GPU manifest (<3 ms): shared single-source-of-truth triage across 0-GPU & GPU review!
    code_diff_paths, _doc_diff_paths, pre_skipped, had_manifest = triage_diff_manifest(
        repo_root, paths=(target_paths if explicit_files else None),
    )

    # Ensure AST/secret cpu_checks always cover every surviving code file (even past discover_changed_files 64-file cap!)
    cpu_targets = list(dict.fromkeys([*target_paths, *code_diff_paths]))
    # Capture diff body ONCE strictly for surviving code files (-U5 bridges <=10L intra-function gaps without merging distant blocks)
    if code_diff_paths:
        diff_txt = capture_git_diff(repo_root, max_bytes=MAX_DIFF_CAPTURE_BYTES, paths=code_diff_paths, context_lines=5)
    elif not had_manifest:
        diff_txt = capture_git_diff(repo_root, max_bytes=MAX_DIFF_CAPTURE_BYTES, paths=(target_paths if explicit_files else None), context_lines=5)
    else:
        diff_txt = ""

    cpu_checks = run_builtin_cpu_checks(
        repo_root, cpu_targets, include_git_diff=True, include_diff_preview=True,
        scope_diff_to_targets=explicit_files, precomputed_diff=diff_txt,
    )

    def _inline_return(
        status: str, *, tier: str, gpu_review: dict[str, Any], extra: dict[str, Any] | None = None,
        cpu_override: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        elapsed_s = round(time.perf_counter() - t0, 4)
        raw_b = sum((p.stat().st_size for p in cpu_targets if p.is_file()), 0)
        eff_cpu = cpu_override if cpu_override is not None else cpu_checks
        resp: dict[str, Any] = {
            "status": status, "wave": wave, "tier": tier, "all_passed": bool(eff_cpu.get("ok")),
            "cpu_checks": eff_cpu, "gpu_review": gpu_review,
            **({"security_alerts": alerts} if alerts else {}),
            **(extra or {}),
        }
        quota = _compute_wave0_metrics(raw_b, resp)
        resp["metrics"] = {"elapsed_s": elapsed_s, "gpu_elapsed_s": 0.0, "raw_input_bytes": raw_b, "wave": wave, "tier": tier, **quota}
        _emit_wave0_telemetry("review", mode="gpu_1file", status=status, elapsed_s=elapsed_s, verified_count=1 if resp["all_passed"] else 0, quota=quota)
        return resp

    if "\n... [diff truncated at " in diff_txt:
        return _inline_return(
            "handoff_to_cloud", tier="0-GPU",
            gpu_review={"status": "handoff_to_cloud", "reason": "Code git diff exceeded 320 KB capture limit and was truncated; inspect natively or narrow file.", "findings": []},
            extra={"reason": "Git diff truncated; refusing partial diff review."},
        )
    diff_secs = format_diff_with_real_lines(diff_txt) if diff_txt.strip() else []
    # Tightened P2: strictly inside Git repos when caller explicitly named untracked (`?? `) code files, synthesize pre-redacted '+' diff!
    if explicit_files and (repo_root / ".git").exists():
        untracked = {ln[3:].strip().strip('"') for ln in _git_porcelain_lines(repo_root) if ln.startswith("?? ")}
        seen_rels, r_res = {s[0] for s in diff_secs}, repo_root.resolve(strict=False)
        for p in target_paths:
            try:
                rel = p.resolve(strict=False).relative_to(r_res).as_posix()
            except ValueError:
                continue
            if rel not in untracked or rel in seen_rels or not p.is_file():
                continue
            if is_binary_file(p):
                pre_skipped.append({"file": rel, "reason": "non_code_diff:binary", "changed_lines": 0}); continue
            if (pskip := classify_path_diff_skip(rel)) is not None:
                pre_skipped.append({"file": rel, "reason": f"non_code_diff:{pskip}", "changed_lines": 0}); continue
            enc = detect_text_encoding(p)
            if enc is None or p.stat().st_size > MAX_DIFF_CAPTURE_BYTES:
                continue
            raw_lns = redact_secrets(p.read_text(encoding=enc, errors="replace")).splitlines()
            if raw_lns:
                sec = [f"=== FILE: {rel} ===", f"# @@ +1,{len(raw_lns)} @@", *(f"{i}: +{l}" for i, l in enumerate(raw_lns, 1))]
                diff_secs.append((rel, sec, len("\n".join(sec).encode("utf-8")))); seen_rels.add(rel)
    if not diff_secs and not pre_skipped:
        resp_skip = _inline_return("ok", tier="0-GPU", gpu_review={"status": "skipped", "reason": "no_git_diff_changes", "findings": []})
        return {**mgr.register_instant_job("review", resp_skip), "wave": wave, "tier": "0-GPU", "focus": "gpu"} if async_job else resp_skip

    if len(diff_secs) > 1 and not is_wave_enabled("3A", wave=wave):
        _, rej_mf = check_allowed("review.gpu", tier="M", wave=wave)
        return _inline_return(
            "wave_disabled", tier="0-GPU",
            gpu_review={"status": "wave_disabled", "reason": f"Working tree code diff spans {len(diff_secs)} files (Wave 2 GPU critic is 1-file only); pass 1 file in `files`.", "changed_files": [s[0] for s in diff_secs], "findings": []},
            extra={k: v for k, v in (rej_mf or {}).items() if k != "status"},
        )

    # 3) Stage-1 0-GPU Risk-Triage (<2 ms across captured code sections): catches comment-only / whitespace-only diffs!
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

    if not risky_items:
        single_skip = skipped_files[0] if len(skipped_files) == 1 else None
        gr_skip = (
            {"status": "skipped", "file": single_skip["file"], "reason": single_skip["reason"], "changed_lines": single_skip["changed_lines"], "findings": []}
            if single_skip
            else {"status": "skipped", "reason": "non_code_diff:all_skipped", **_pack_skipped_files(skipped_files), "findings": []}
        )
        resp_tri = _inline_return("ok", tier="0-GPU", gpu_review=gr_skip, cpu_override=compact_cpu_checks_diff(cpu_checks))
        return {**mgr.register_instant_job("review", resp_tri), "wave": wave, "tier": "0-GPU", "focus": "gpu"} if async_job else resp_tri

    # 4) Backend Discovery + Fail-Closed Tier/VRAM Gate (returns inline cpu_checks + diff -> 0 wasted turns!)
    prof = discover_backend(api_url=api_url)
    eff_tier = prof.tier if prof.state == "ONLINE_READY" else "0-GPU"
    wants_multifile = len(risky_items) > 1
    req_cap = "review.gpu" if wants_multifile else "review.gpu_1file"
    ok_cap, rej_cap = check_allowed(req_cap, tier=eff_tier, wave=wave, vram_regime=prof.vram_regime)
    if not ok_cap:
        rej_d = dict(rej_cap or {"status": "handoff_to_cloud", "capability": req_cap})
        st_out = str(rej_d.pop("status", "handoff_to_cloud"))
        gr_rej = (
            {"status": st_out, "file": risky_items[0][0], "reason": rej_d.get("reason", ""), "findings": []}
            if len(risky_items) == 1
            else {"status": st_out, "files": [r[0] for r in risky_items], "reason": rej_d.get("reason", ""), "findings": []}
        )
        return _inline_return(st_out, tier=eff_tier, gpu_review=gr_rej, extra={**rej_d, "backend_state": prof.state, "vram_regime": prof.vram_regime})

    # 5) Enforce exact post-triage Tier diff byte, line, and file-count ceilings strictly on risky code bytes!
    spec = get_tier_profile(prof.tier)
    risky_diff_b = sum(r[3] for r in risky_items)
    ok_diff_b, tier_diff_cap = check_tier_diff_ceiling(prof.tier, risky_diff_b)
    if len(risky_items) > MAX_REVIEW_GPU_FILES:
        msg = f"Diff spans {len(risky_items)} code files (Wave 3A cap={MAX_REVIEW_GPU_FILES}); narrow `files` or inspect inline cpu_checks/diff."
        return _inline_return(
            "handoff_to_cloud", tier=prof.tier,
            gpu_review={"status": "handoff_to_cloud", "files": [r[0] for r in risky_items], "reason": msg, "findings": []},
            extra={"reason": msg, "risky_files": len(risky_items), "max_files": MAX_REVIEW_GPU_FILES},
        )

    if len(risky_items) == 1:
        target_rel, target_path, sec_lines, sec_bytes, chg_lines, chg_cnt = risky_items[0]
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
            return _inline_return(
                "handoff_to_cloud", tier=prof.tier,
                gpu_review={"status": "handoff_to_cloud", "file": target_rel, "reason": msg, "findings": []},
                extra={"reason": msg, "diff_bytes": risky_diff_b, "changed_lines": chg_cnt, "tier_diff_cap": eff_cap_b},
            )
        plan = build_execution_plan(
            prof, prompt=f"Review 1-file diff for {target_rel}", context_items=[], repo_root=repo_root,
            include_git_diff=True, precomputed_diff="\n".join(sec_lines), deep=False, single_shot=True,
            max_output_tokens=(spec.review_max_out or REVIEW_CRITIC_MAX_OUTPUT_TOKENS), max_chunks=1,
        )
        if not plan.allowed:
            return _inline_return(
                "handoff_to_cloud", tier=prof.tier,
                gpu_review={"status": "handoff_to_cloud", "file": target_rel, "reason": plan.handoff_reason or "Diff exceeds 1-chunk single-shot budget.", "findings": []},
                extra={"reason": plan.handoff_reason or "Diff exceeds 1-chunk single-shot budget."},
            )
        est_rev_s = (max(256, sec_bytes // 3) / max(50.0, prof.pp_tok_s)) + (250.0 / max(5.0, prof.tg_tok_s)) + 0.5
        gate_wait_s = max(15.0, min(30.0, round(2.0 * est_rev_s, 1)))
        rev_eff_slots = max(1, min(get_effective_slots(prof, deep=False), spec.max_slots or 1)) if is_wave_enabled("3A", wave=wave) else 1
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
            "sync_budget_s": SYNC_TURN_BUDGET_S, "error_only": bool(_error_only or spec.review_error_only),
            "chat_fn": chat_completion, "mgr": mgr, "gate_wait_s": gate_wait_s,
            "max_slots": rev_eff_slots, "skipped_files": (skipped_files or None),
        }
        if async_job:
            sub = mgr.submit_gpu_managed("review", lambda: run_gpu_1file_critic(**critic_kw, is_async=True, t0=time.perf_counter()), max_slots=rev_eff_slots)
            return {**sub, "wave": wave, "tier": prof.tier, "focus": "gpu", "file": target_rel}
        with mgr.track_gpu_job():
            return run_gpu_1file_critic(**critic_kw, is_async=False, t0=t0)

    # Wave 3A Multi-File Diff Critic (Tier M/L: 2..3 slot parallel per-file fan-out)
    if not ok_diff_b:
        msg = f"Multi-file code diff ({risky_diff_b:,} B) exceeds Tier {prof.tier} review ceiling ({tier_diff_cap:,} B); narrow `files` or inspect inline cpu_checks/diff."
        return _inline_return(
            "handoff_to_cloud", tier=prof.tier,
            gpu_review={"status": "handoff_to_cloud", "files": [r[0] for r in risky_items], "reason": msg, "findings": []},
            extra={"reason": msg, "diff_bytes": risky_diff_b, "tier_diff_cap": tier_diff_cap},
        )
    eff_slots = max(1, min(get_effective_slots(prof, deep=False), spec.max_slots or 1))
    for rel, _fpath, sec_lines, _sb, _chg, _cnt in risky_items:
        p_one = build_execution_plan(
            prof, prompt=f"Review 1-file diff for {rel}", context_items=[], repo_root=repo_root,
            include_git_diff=True, precomputed_diff="\n".join(sec_lines), deep=False, single_shot=True,
            multi_slot=(eff_slots > 1), max_output_tokens=(spec.review_max_out or REVIEW_CRITIC_MAX_OUTPUT_TOKENS), max_chunks=1,
        )
        if not p_one.allowed:
            msg = p_one.handoff_reason or f"Diff for {rel} exceeds single-shot budget."
            return _inline_return(
                "handoff_to_cloud", tier=prof.tier,
                gpu_review={"status": "handoff_to_cloud", "file": rel, "files": [r[0] for r in risky_items], "reason": msg, "findings": []},
                extra={"reason": msg},
            )
    max_sec_b = max((r[3] for r in risky_items), default=1024)
    est_rev_s = (max(256, max_sec_b // 3) / max(50.0, prof.pp_tok_s)) + (250.0 / max(5.0, prof.tg_tok_s)) + 0.5
    gate_wait_s = max(15.0, min(30.0, round(2.0 * est_rev_s, 1)))
    mf_items = [(r[0], r[1], r[2], r[3], r[4]) for r in risky_items]
    mf_kw: dict[str, Any] = {
        "prof": prof, "repo_root": repo_root, "risky_items": mf_items, "skipped_files": skipped_files,
        "cpu_checks": cpu_checks, "alerts": alerts, "wave": wave, "eff_slots": eff_slots,
        "sync_budget_s": SYNC_TURN_BUDGET_S, "error_only": bool(_error_only or spec.review_error_only),
        "chat_fn": chat_completion, "mgr": mgr, "gate_wait_s": gate_wait_s,
    }
    if async_job:
        sub = mgr.submit_gpu_managed("review[gpu]", lambda: run_gpu_multifile_critic(**mf_kw, is_async=True, t0=time.perf_counter()), max_slots=eff_slots)
        return {**sub, "wave": wave, "tier": prof.tier, "focus": "gpu", "files": [r[0] for r in risky_items]}
    with mgr.track_gpu_job():
        return run_gpu_multifile_critic(**mf_kw, is_async=False, t0=t0)


def run_runtime(
    *, action: str = "status", job_ids: list[str] | None = None, wait_seconds: float = 60.0,
    profile_name: str = "", user_confirmed: bool = False, api_url: str | None = None, session_id: str | None = None,
) -> dict[str, Any]:
    """Engage/disengage session, return inline wave contract, or query status (gates Wave 1..4 actions)."""
    act, mgr = (action or "status").strip().lower(), get_sprint_manager()
    target_sid, wave = (session_id or "").strip() or mgr.session_id, get_active_wave()

    if act in {"collect", "jobs"}:
        ok, rej = check_allowed("runtime.async_pool", tier="0-GPU", wave=wave)
        if not ok:
            return rej  # type: ignore[return-value]
        return {"status": "ok", **mgr.collect(job_ids=job_ids, wait_seconds=wait_seconds)} if act == "collect" else {"status": "ok", "jobs": mgr.list_jobs()}
    if act == "calibrate":
        if not is_wave_enabled("1", wave=wave):
            _, rej = check_allowed("runtime.calibrate", tier="0-GPU", wave=wave)
            return rej  # type: ignore[return-value]
        prof = discover_backend(api_url=api_url)
        eff_t = prof.tier if prof.state == "ONLINE_READY" else "0-GPU"
        ok, rej = check_allowed("runtime.calibrate", tier=eff_t, wave=wave, vram_regime=prof.vram_regime)
        if not ok:
            return {**(rej or {"status": "handoff_to_cloud"}), "backend_state": prof.state}
        return calibrate_profile(prof)
    if act in {"start", "load", "unload", "stop"}:
        ok, rej = check_allowed("runtime.lifecycle", tier="0-GPU", wave=wave)
        if not ok:
            return rej  # type: ignore[return-value]
        cmd_args, err_res = validate_lifecycle_request(act, profile_name=profile_name, user_confirmed=user_confirmed)
        if err_res is not None or not cmd_args:
            return {**(err_res or {"status": "error", "ok": False}), "wave": wave}
        if mgr.has_running_gpu_jobs():
            cur_owner = "standard" if mgr.active_slots() > 0 else "running_gpu_job"
            return {
                "status": "busy", "ok": False, "action": act, "wave": wave, "owner": cur_owner,
                "active_jobs": mgr.list_jobs(),
                "reason": f"Local GPU job in-flight ({cur_owner}); collect or wait before '{act}'.",
            }
        acquired, owner = mgr.acquire_gpu_batch(priority=0, is_deep=True, timeout_s=0.1, slots=1, max_slots=1)
        if not acquired:
            return {
                "status": "busy", "ok": False, "action": act, "wave": wave, "owner": owner,
                "active_jobs": mgr.list_jobs(),
                "reason": f"Local GPU gate busy ({owner}); collect or wait for active jobs before '{act}'.",
            }
        try:
            res = run_lifecycle_action(act, profile_name=profile_name, user_confirmed=user_confirmed, prevalidated_argv=cmd_args)
        finally:
            mgr.release_gpu_batch(slots=1, is_deep=True)
        prof = discover_backend(api_url=api_url)
        eff_t = prof.tier if prof.state == "ONLINE_READY" else "0-GPU"
        return {
            **res, "wave": wave,
            "backend": {
                "state": prof.state, "backend": prof.backend, "model_id": prof.model_id,
                "tier": eff_t, "context_length": prof.context_length, "max_slots": prof.max_slots, "vram_regime": prof.vram_regime,
            },
            **({"contract": build_inline_contract(wave, eff_t)} if act in {"start", "load"} and prof.state == "ONLINE_READY" else {}),
        }
    if act == "off":
        ctrl = set_session_control(target_sid, enabled=False, forced=False)
        return {"session_id": target_sid, "status": "ok", "wave": wave, "enabled": False, "control": ctrl, "message": "Apprentice disabled for this session. Work natively."}
    if act not in {"on", "status"}:
        return {"status": "error", "error": f"Unknown runtime action '{action}'. Use: {', '.join(active_runtime_actions(wave))}."}

    reg_vals, val_err = list_registered_validators()
    sess_metrics = summarize_goal_metrics(session_id=target_sid)
    if is_wave_enabled("1", wave=wave):
        prof = discover_backend(api_url=api_url)
        tier_eff = prof.tier if prof.state == "ONLINE_READY" else "0-GPU"
        p_dict: dict[str, Any] = {**asdict(prof), "wave": wave}
    else:
        tier_eff = "0-GPU"
        p_dict = {"state": "WAVE_0_READY", "wave": "0", "tier": "0-GPU", "model_id": "0-gpu-python", "context_length": 0}

    if act == "on":
        ctrl = set_session_control(target_sid, enabled=True, forced=bool(user_confirmed), declined=False)
        return {
            "session_id": target_sid, "status": "ok", "wave": wave, "tier": tier_eff,
            "enabled": True, "forced": bool(ctrl.get("forced")),
            "contract": build_inline_contract(wave, tier_eff, validators=reg_vals),
            **({"validator_config_error": val_err} if val_err else {}),
            "ledger": format_conversation_ledger(p_dict, sess_metrics),
        }

    metrics = summarize_goal_metrics()
    return {
        "status": "ok", "wave": wave, "tier": tier_eff, "profile": p_dict, "control": get_session_control(target_sid),
        "registered_validators": reg_vals, **({"validator_config_error": val_err} if val_err else {}),
        "session_metrics": sess_metrics, "goal_metrics": metrics,
        **({"active_jobs": mgr.list_jobs()} if is_wave_enabled("2", wave=wave) else {}),
        "ledger_line": format_ledger_status_line(p_dict, metrics),
        "session_ledger_line": format_ledger_status_line(p_dict, sess_metrics, session_only=True),
        "conversation_ledger": format_conversation_ledger(p_dict, sess_metrics),
    }
