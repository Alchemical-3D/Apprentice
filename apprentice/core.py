"""Wave-gated core orchestration for Apprentice v5.0 (Wave 0: 0-GPU; Wave 1: Single-File Arch-C Read)."""
from __future__ import annotations

import hashlib
import json
import math
import re
import threading
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .backends import calibrate_profile, chat_completion, discover_backend, record_profile_timeout, run_lifecycle_action, validate_lifecycle_request
from .capabilities import (
    CAPABILITY_MATRIX, MIN_READ_FLOOR_BYTES, TIER_PROFILES, active_runtime_actions,
    build_arch_c_system, build_inline_contract, check_allowed, get_active_wave, get_tier_profile, is_wave_enabled,
)
from .extractors import LOG_EXTENSIONS, MAX_FILE_READ_BYTES, _MARKER_QUERY_RE, build_code_outline, extract_from_file, scan_markers, sieve_log_text, slice_files
from .grounding import (
    _RECALL_CALLSITE_RE, _extract_recall_terms, _is_definition_line, _term_pattern,
    build_verbatim_hunks, parse_structured_response, redact_secrets, verify_grounded_items,
)
from .planner import (
    ContextChunk, _pack_section_chunks, _section_fit_bpt, build_execution_plan, capture_git_diff,
    discover_changed_files, estimate_tokens, format_diff_with_real_lines, format_line_numbered_block,
)
from .review_critic import (
    MAX_DIFF_CAPTURE_BYTES, REVIEW_CRITIC_MAX_OUTPUT_TOKENS, REVIEW_HUNK_PROXIMITY_LINES,
    TIER_S_REVIEW_MAX_CHANGED_LINES, TIER_S_REVIEW_MAX_DIFF_BYTES,
    check_tier_diff_ceiling, filter_hunk_proximity as _filter_hunk_proximity, run_gpu_1file_critic,
)
from .safety import SafetyFirewallError, detect_text_encoding, env_float, has_untrusted_repo_validators, inspect_path_security, resolve_context_items
from .sprint import (
    format_conversation_ledger, format_ledger_status_line, get_session_control, get_sprint_manager,
    record_telemetry_event, set_session_control, summarize_goal_metrics,
)
from .validators import classify_diff_risk, list_registered_validators, run_builtin_cpu_checks, run_test_distiller, run_user_validators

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
    wire_bytes = len(json.dumps(resp_wire_obj, separators=(",", ":"), ensure_ascii=False).encode("utf-8")) + 240
    net_tok = (native_base - (math.ceil(wire_bytes / 3.4) + 60)) if native_base > 0 else 0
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


def _execute_wave0_read(*, eff_mode: str, task: str, context_items: list[tuple[Path, tuple[int, int] | None]], repo_root: Path | None) -> dict[str, Any]:
    t0, wave = time.perf_counter(), get_active_wave()
    if eff_mode == "slice":
        try:
            sl_res = slice_files(context_items, repo_root=repo_root)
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
        _emit_wave0_telemetry("read", mode="slice", status="ok", elapsed_s=elapsed_s, verified_count=len(s_list), quota=quota)
        return resp

    items_out, blocks_out, summaries, seen_files, total_raw, total_more, any_partial = [], [], [], [], 0, 0, False
    for p, lslice in context_items:
        try:
            if eff_mode == "outline":
                res = build_code_outline(p, repo_root=repo_root, include_doc=(len(context_items) < 3), line_slice=lslice, query=task)
            elif eff_mode == "sieve":
                res = sieve_log_text(p, repo_root=repo_root, query=task)
            else:
                res = extract_from_file(p, repo_root=repo_root, task=task, line_slice=lslice)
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
    _emit_wave0_telemetry("read", mode=eff_mode, status="ok", elapsed_s=elapsed_s, verified_count=ver_cnt, quota=quota)
    return resp


def _resolve_auto_route(
    context_items: list[tuple[Path, tuple[int, int] | None]], *, task: str,
) -> tuple[str, str]:
    """Strict Narrow-Aperture Arch-B router (0 English regexes, 0 speculative AST probes, ~0.00ms)."""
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


def _build_arch_c_schema(files_in_chunk: list[str], *, include_summary: bool = True, max_items: int = 8) -> dict[str, Any]:
    """Build strict JSON schema (1-file omits `file`; M/L omit dead `summary`; maxItems bounds repetition loops)."""
    props: dict[str, Any] = {"start_line": {"type": "integer"}, "end_line": {"type": "integer"}, "quote": {"type": "string"}, "finding": {"type": "string"}}
    req = ["start_line", "end_line", "quote", "finding"]
    if len(files_in_chunk) > 1:
        props["file"] = {"type": "string", "enum": list(files_in_chunk)}
        req = ["file", *req]
    top_props: dict[str, Any] = ({"summary": {"type": "string"}} if include_summary else {})
    top_props["items"] = {
        "type": "array", "maxItems": int(max_items),
        "items": {"type": "object", "properties": props, "required": req, "additionalProperties": False},
    }
    top_req = (["summary", "items"] if include_summary else ["items"])
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "arch_c_spans_1file" if len(files_in_chunk) == 1 else "arch_c_spans_multi",
            "strict": True,
            "schema": {"type": "object", "properties": top_props, "required": top_req, "additionalProperties": False},
        },
    }


_STRAY_UNIT_RE = re.compile(r"^\d+(?:\.\d+)?[a-zA-Z]{1,3}$")


def _is_stray_unit_prose_query(task: str, terms: list[str]) -> bool:
    """Return True only when a >=10-word prose bag matched a single numeric-unit token (e.g. '3mm'; never acronyms like 'CAD')."""
    return len(terms) == 1 and len((task or "").split()) >= 10 and bool(_STRAY_UNIT_RE.match(terms[0]))


def _chunk_required_targets(task: str, chunk_text: str, file_labels: list[str]) -> list[str]:
    """Return explicit technical literals from `task` that literally appear in `chunk_text` (<0.2 ms)."""
    terms = _extract_recall_terms(task, exclude_files=set(file_labels))
    return [t for t in terms if _term_pattern(t).search(chunk_text)][:10]


def _build_chunk_target_hint(task: str, chunk_text: str, file_labels: list[str]) -> str:
    """Build non-exclusive chunk target hint while suppressing single stray numeric units on multi-topic prose queries."""
    req_t = _chunk_required_targets(task, chunk_text, file_labels)
    if not req_t or _is_stray_unit_prose_query(task, req_t):
        return ""
    return f"\nCover ALL topics/questions in Task present in this chunk (including: {', '.join(req_t)})."


_LINE_NUM_PFX_RE = re.compile(r"^\s*\d+:\s?")
_MULTI_PART_SPLIT_RE = re.compile(r"(?:^|\n|\s+)(?:\d+[.)]|[-*])\s+")


def _has_untargeted_subtask(task: str, exclude_files: set[str]) -> bool:
    """Return True when a multi-part numbered/bulleted prompt has a conceptual part lacking recall terms."""
    parts = [seg.strip() for seg in _MULTI_PART_SPLIT_RE.split(task or "") if seg.strip()]
    if len(parts) < 2:
        return False
    return any(len(seg) >= 8 and not _extract_recall_terms(seg, exclude_files=exclude_files) for seg in parts)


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
    if not keep_idxs or len(keep_idxs) >= len(chunks):
        return chunks, 0
    kept = [ch for i, ch in enumerate(chunks) if i in keep_idxs]
    return kept, len(chunks) - len(kept)


_SLICE_LINE_RE = re.compile(r"#L(\d+)-L?(\d+)$")


def _repack_kept_chunks(kept: list[ContextChunk], *, cap_tok: int, prompt_tok: int, max_line_gap: int = 1000) -> list[ContextChunk]:
    """Merge nearby kept micro-chunks up to tier `cap_tok` while splitting distant (>max_line_gap) jumps."""
    if len(kept) <= 1:
        return kept
    out, cur_texts, cur_slices, cur_tok, cur_bytes, prev_bnd = [], [], [], 0, 0, None
    for ch in kept:
        body_tok = max(1, ch.est_tokens - prompt_tok)
        pts = [(s.split("#", 1)[0], int(m.group(1)), int(m.group(2))) for s in ch.slices if (m := _SLICE_LINE_RE.search(s))]
        bnd = (pts[0][0], min(a for _, a, _ in pts), max(b for _, _, b in pts)) if pts else None
        far_jump = prev_bnd is not None and bnd is not None and (bnd[0] != prev_bnd[0] or (bnd[1] - prev_bnd[2]) > max_line_gap)
        if cur_texts and (far_jump or (prompt_tok + cur_tok + body_tok) > cap_tok):
            out.append(ContextChunk(len(out) + 1, 0, "\n\n".join(cur_texts), prompt_tok + cur_tok, cur_bytes, list(cur_slices)))
            cur_texts, cur_slices, cur_tok, cur_bytes = [], [], 0, 0
        cur_texts.append(ch.text); cur_slices.extend(ch.slices); cur_tok += body_tok; cur_bytes += ch.raw_bytes; prev_bnd = bnd
    if cur_texts:
        out.append(ContextChunk(len(out) + 1, 0, "\n\n".join(cur_texts), prompt_tok + cur_tok, cur_bytes, list(cur_slices)))
    for i, c in enumerate(out, start=1):
        c.chunk_index, c.total_chunks = i, len(out)
    return out


def _micro_prefilter_and_repack(
    *, prof: Any, plan: Any, task: str, context_items: list[tuple[Path, tuple[int, int] | None]],
    repo_root: Path | None, exclude_names: list[str], has_targets: bool,
) -> tuple[list[Any], int]:
    """D-2c: Granular ~4.5K-tok 0-GPU prefilter + cross-chunk ALL_CAPS constant preservation + tier repack."""
    excl_set = set(exclude_names)
    if (
        len(context_items) == 1 and has_targets and not _has_untargeted_subtask(task, excl_set)
        and plan.est_input_tokens > 4500 and context_items[0][1] is None
    ):
        p = context_items[0][0]
        prompt_tok = estimate_tokens(task)
        payload_b = max(1024, plan.single_shot_input_budget - prompt_tok - 128)
        micro_cap = min(4500, payload_b)
        try:
            label, lines, _rb = format_line_numbered_block(p, repo_root=repo_root)
            fit_bpt = max(2.4, min(3.4, float(getattr(prof, "bytes_per_token", 3.1) or 3.1) * 0.90))
            sec_bpt = _section_fit_bpt(fit_bpt, lines[1:])
            micro = _pack_section_chunks(
                label, lines[0], lines[1:], suffix=p.suffix.lower(), is_diff=False,
                chunk_tok_cap=micro_cap, fit_bpt=sec_bpt, prompt_tok=prompt_tok, overlap_lines=6,
            )
        except ValueError:
            micro = []
        if len(micro) >= 2:
            kept, pf = _prefilter_chunks_for_targets(micro, task, exclude_names, min_chunks=2)
            if pf > 0 and kept and p.suffix.lower() in _AST_OUTLINE_SUFFIXES:
                kept_ids = {id(c) for c in kept}
                kept_txt = "\n".join(c.text for c in kept)
                ref_caps = set(_ALL_CAPS_REF_RE.findall(kept_txt))
                defined_in_kept = {m.group(1) for ln in kept_txt.splitlines() if (m := _ALL_CAPS_DEF_RE.match(ln))}
                needed_caps = ref_caps - defined_in_kept
                if needed_caps:
                    const_lines: list[str] = []
                    seen_c: set[str] = set()
                    for ch in micro:
                        if id(ch) in kept_ids:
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
                        hdr = f"=== FILE: {label} (referenced module constants) ==="
                        pre_txt = hdr + "\n" + "\n".join(const_lines)
                        pre_tok = max(1, math.ceil(len(pre_txt.encode("utf-8", errors="ignore")) / sec_bpt))
                        c0 = kept[0]
                        kept[0] = ContextChunk(
                            c0.chunk_index, c0.total_chunks, pre_txt + "\n\n" + c0.text,
                            c0.est_tokens + pre_tok, c0.raw_bytes + len(pre_txt.encode("utf-8", errors="ignore")), list(c0.slices),
                        )
            spec = get_tier_profile(prof.tier)
            repack_cap = max(2048, min(spec.repack_chunk_tokens or payload_b, payload_b))
            repacked = _repack_kept_chunks(kept, cap_tok=repack_cap, prompt_tok=prompt_tok)
            return repacked, pf
    return _prefilter_chunks_for_targets(list(plan.chunks), task, exclude_names, min_chunks=2)


def _run_arch_c_chunks(
    *, prof: Any, plan: Any, task: str, context_items: list[tuple[Path, tuple[int, int] | None]],
    repo_root: Path | None, wave: str, cache_key: str | None, routed_from: str | None,
    route_reason: str, turn_budget_s: float, is_async: bool, t0: float,
    pre_chunks: list[Any] | None = None, chunks_prefiltered: int = 0,
    mgr: Any = None, gate_wait_s: float = 15.0, has_targets: bool = True,
) -> dict[str, Any]:
    """Execute planned Arch-C chunks (per-chunk GPU slot!), verify grounding, and build verbatim hunks."""
    if pre_chunks is not None:
        active_chunks = list(pre_chunks)
    else:
        exclude_names = [s.split("#", 1)[0] for ch in plan.chunks for s in ch.slices] + [p.name for p, _ in context_items]
        active_chunks, chunks_prefiltered = _prefilter_chunks_for_targets(list(plan.chunks), task, exclude_names)

    spec = get_tier_profile(prof.tier)
    sys_prompt = build_arch_c_system(prof.tier)
    max_out_tok = spec.arch_c_max_out or ARCH_C_MAX_OUTPUT_TOKENS
    turn_deadline = time.monotonic() + turn_budget_s
    per_chunk_cap = 60.0 if is_async else 45.0
    raw_items: list[dict[str, Any]] = []
    gpu_elapsed_s = 0.0
    prompt_tok = comp_tok = chunks_done = chunks_failed = 0
    all_parsed_json = True
    last_err = ""
    had_timeout = False
    for idx, ch in enumerate(active_chunks):
        rem_s = turn_deadline - time.monotonic()
        if idx > 0 and rem_s < 8.0:
            chunks_failed += len(active_chunks) - idx
            last_err = f"{'Async' if is_async else 'Sync'} budget ({turn_budget_s:.0f}s) reached after {idx}/{len(active_chunks)} chunk(s)."
            break
        ch_files = sorted({s.split("#", 1)[0] for s in ch.slices}) or [context_items[0][0].name]
        t_line = _build_chunk_target_hint(task, ch.text, ch_files)
        user_p = f"Task: {task}{t_line}\n\nContext:\n{ch.text}"
        ch_t0 = time.perf_counter()
        if mgr is not None:
            slot_cm = mgr.gpu_slot(
                priority=(1 if is_async else 0), is_deep=False,
                timeout_s=(min(300.0, max(15.0, rem_s)) if is_async else gate_wait_s), max_slots=1,
            )
        else:
            from contextlib import nullcontext
            slot_cm = nullcontext((True, None))
        with slot_cm as (acquired, owner):
            if not acquired:
                if chunks_done == 0:
                    record_telemetry_event({
                        "tool": "read", "mode": "answer", "status": "busy", "wave": wave, "tier": prof.tier,
                        "model_id": prof.model_id, "deep": False, "elapsed_s": round(time.perf_counter() - t0, 4),
                        "gpu_elapsed_s": 0.0, "route_reason": route_reason, **({"async_job": True} if is_async else {}),
                    })
                    return {
                        "status": "busy", "mode": "answer", "wave": wave, "tier": prof.tier, "owner": owner,
                        "reason": f"Local GPU gate busy ({owner}); retry shortly or read natively.",
                    }
                chunks_failed += len(active_chunks) - idx
                last_err = f"Local GPU gate busy ({owner}) before chunk {idx + 1}/{len(active_chunks)}."
                break
            try:
                res = chat_completion(
                    prof, system_prompt=sys_prompt, user_prompt=user_p, max_tokens=max_out_tok,
                    deep=False, temperature=0.1, timeout_s=max(12.0, min(per_chunk_cap, rem_s)), workers=1,
                    response_format=_build_arch_c_schema(ch_files, include_summary=spec.schema_include_summary),
                )
            except RuntimeError as exc:
                ch_dt = round(time.perf_counter() - ch_t0, 3)
                gpu_elapsed_s += ch_dt
                err_s = str(exc)
                last_err = err_s[:240]
                chunks_failed += 1
                if "timed out" in err_s.lower() or "timeout" in err_s.lower():
                    had_timeout = True
                    record_profile_timeout(prof, prompt_tokens=ch.est_tokens, elapsed_s=ch_dt, workers=1)
                if "connection failed" in err_s.lower() and not had_timeout:
                    chunks_failed += max(0, len(active_chunks) - idx - 1)
                    break
                continue

        chunks_done += 1
        gpu_elapsed_s += float(res.get("elapsed_s") or 0.0)
        prompt_tok += int(res.get("prompt_tokens") or 0)
        comp_tok += int(res.get("completion_tokens") or 0)
        if res.get("context_truncated_by_server"):
            chunks_failed += 1
        parsed = parse_structured_response(str(res.get("content") or ""))
        if not parsed.get("parsed_json"):
            all_parsed_json = False
        ch_items = [it for it in (parsed.get("items") or []) if isinstance(it, dict)]
        for it in ch_items:
            if len(ch_files) == 1 and not it.get("file"):
                it = {**it, "file": ch_files[0]}
            raw_items.append(it)

    elapsed_s = round(time.perf_counter() - t0, 4)
    gpu_elapsed_s = round(gpu_elapsed_s, 3)
    if chunks_done == 0 and chunks_failed > 0:
        st_fail = "timeout" if had_timeout else "error"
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
    min_b = min(2400, int(plan.raw_input_bytes * 0.55)) if plan.raw_input_bytes < 8192 else 1500
    hunks = build_verbatim_hunks(
        vrf, source_paths=source_paths, repo_root=repo_root, raw_source_bytes=plan.raw_input_bytes,
        task=task, allowed_ranges=allowed_ranges or None, min_budget=min_b,
        chunks_failed=chunks_failed, chunks_skipped=0, all_parsed_json=all_parsed_json,
    )
    ver_c, flag_c = int(vrf["verified_count"]), int(vrf["flagged_count"])
    is_partial_fault = (chunks_failed > 0) or (not all_parsed_json) or (flag_c > 0 and ver_c == 0)
    status = "partial" if is_partial_fault else "ok"
    single_file = plan.chunks[0].slices[0].split("#", 1)[0] if (len(context_items) == 1 and plan.chunks and plan.chunks[0].slices) else None
    scope_lbl = single_file or f"{len(context_items)} file(s)"
    summary_txt = (
        f"Located {ver_c} verified span(s) across {len(hunks['blocks'])} verbatim block(s) in {scope_lbl} ({hunks['coverage']})."
        if ver_c > 0 else f"No matching spans located in {scope_lbl} across {len(active_chunks)} chunk(s) ({hunks['coverage']})."
    )

    # D-3 (3D): Zero-cost (<2ms) AST outline_anchors ONLY when untargeted code Arch-C is partial or >=24KB!
    outline_anchors: list[str] = []
    if (
        not has_targets and len(context_items) == 1
        and context_items[0][0].suffix.lower() in _AST_OUTLINE_SUFFIXES
        and (hunks.get("coverage") != "complete" or plan.raw_input_bytes >= 24_576)
    ):
        try:
            ol = build_code_outline(context_items[0][0], repo_root=repo_root, include_doc=False, line_slice=context_items[0][1], query="")
            outline_anchors = list(ol.get("items") or [])
        except ValueError:
            outline_anchors = []

    resp: dict[str, Any] = {
        "status": status, "mode": "answer", "wave": wave, "tier": prof.tier, "model_id": prof.model_id,
        "provenance": "disk_verbatim", "coverage": hunks["coverage"], "summary": summary_txt,
        **({"file": single_file} if single_file else {}),
        "blocks": hunks["blocks"],
        **({"items": hunks["items"]} if hunks["items"] else {}),
        **({"outline_anchors": outline_anchors} if outline_anchors else {}),
        **({"overflow_more": hunks["overflow_more"]} if hunks.get("overflow_more") else {}),
        **({"missed_task_terms": hunks["missed_task_terms"]} if hunks["missed_task_terms"] else {}),
        **({"partial_reasons": hunks["partial_reasons"]} if hunks["partial_reasons"] else {}),
        **({"routed_from": routed_from} if routed_from else {}),
        **({"route_reason": route_reason} if routed_from else {}),
        "grounding": {
            "verified_count": ver_c, "flagged_count": flag_c,
            "verified_pct": vrf["verified_pct"], "verify_ms": vrf["elapsed_ms"],
        },
    }
    quota = _compute_wave0_metrics(plan.raw_input_bytes, resp)
    resp["metrics"] = {
        "elapsed_s": elapsed_s, "gpu_elapsed_s": gpu_elapsed_s, "raw_input_bytes": plan.raw_input_bytes,
        "prompt_tokens": prompt_tok, "completion_tokens": comp_tok, "chunks": len(active_chunks),
        "chunks_done": chunks_done, "chunks_failed": chunks_failed,
        **({"chunks_prefiltered": chunks_prefiltered} if chunks_prefiltered else {}),
        **({"async_job": True} if is_async else {}),
        "mode": "answer", "wave": wave, "tier": prof.tier, **quota,
    }
    record_telemetry_event({
        "tool": "read", "mode": "answer", "status": status, "wave": wave, "tier": prof.tier,
        "model_id": prof.model_id, "deep": False, "elapsed_s": elapsed_s, "gpu_elapsed_s": gpu_elapsed_s,
        "verified_count": ver_c, "flagged_count": flag_c, "coverage": hunks["coverage"],
        "partial_reasons": hunks["partial_reasons"], "missed_task_terms_count": len(hunks["missed_task_terms"]),
        "route_reason": route_reason, **({"routed_from": routed_from} if routed_from else {}),
        **({"async_job": True} if is_async else {}),
        "net_tokens_saved": int(quota.get("net_tokens_saved") or 0),
        "weighted_tokens_saved": int(quota.get("weighted_tokens_saved") or 0),
        "native_baseline_tokens": int(quota.get("native_baseline_tokens") or 0),
    })
    if status == "ok" and chunks_failed == 0 and all_parsed_json:
        _cache_put(cache_key, resp)
    return resp


def _execute_wave1_arch_c_read(
    *, task: str, context_items: list[tuple[Path, tuple[int, int] | None]], repo_root: Path | None,
    wave: str, api_url: str | None, routed_from: str | None, route_reason: str, async_job: bool = False,
) -> dict[str, Any]:
    """Wave 1/2 Single-File Architecture C Span-Locator Read (sync or Wave 2 1-slot async)."""
    t0 = time.perf_counter()
    # Strict Wave-1/2 single-file aperture: multi-file GPU remains Wave 3A (`0 ms`, `0` backend probes!)
    if len(context_items) > 1 and not is_wave_enabled("3A", wave=wave):
        _, rej_mf = check_allowed("read.multi_file_gpu", tier="M", wave=wave)
        return {
            **(rej_mf or {"status": "wave_disabled", "capability": "read.multi_file_gpu", "active_wave": wave, "required_wave": "3A"}),
            "reason": (
                f"Capability 'read.multi_file_gpu' requires Wave 3A (active: Wave {wave}). "
                "Use Wave 0 mode='extract'|'outline'|'slice' for multi-file batches, or pass 1 file per mode='answer' call."
            ),
        }

    mgr = get_sprint_manager()
    prof = discover_backend(api_url=api_url)
    eff_tier = prof.tier if prof.state == "ONLINE_READY" else "0-GPU"
    if prof.state != "ONLINE_READY" or prof.vram_regime == "degraded_offload":
        if routed_from == "auto":
            fb_reason = (
                "fallback_degraded_offload"
                if (prof.state == "ONLINE_READY" and prof.vram_regime == "degraded_offload")
                else f"fallback_backend_{prof.state.lower()}"
            )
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
                fb_task = "" if fb_mode == "outline" else task
                fb_resp = _execute_wave0_read(eff_mode=fb_mode, task=fb_task, context_items=context_items, repo_root=repo_root)
                fb_resp.update({
                    "routed_from": "auto", "fallback_from": "answer", "route_reason": fb_reason,
                    "backend_state": prof.state, "vram_regime": prof.vram_regime,
                })
                if fb_resp.get("status") == "ok":
                    _cache_put(fb_key, fb_resp)
            if async_job:
                return {**mgr.register_instant_job("read", fb_resp), "wave": wave, "mode": fb_mode, "routed_from": "auto", "fallback_from": "answer"}
            return fb_resp
        _, rej = check_allowed("read.answer", tier=eff_tier, wave=wave, vram_regime=prof.vram_regime)
        return {
            **(rej or {"status": "handoff_to_cloud", "capability": "read.answer", "active_wave": wave}),
            "mode": "answer", "backend_state": prof.state, "vram_regime": prof.vram_regime,
        }

    ok_ans, rej_ans = check_allowed("read.answer", tier=prof.tier, wave=wave, vram_regime=prof.vram_regime)
    if not ok_ans:
        return rej_ans  # type: ignore[return-value]
    if async_job:
        ok_as, rej_as = check_allowed("read.async", tier=prof.tier, wave=wave, vram_regime=prof.vram_regime)
        if not ok_as:
            return rej_as  # type: ignore[return-value]
    if len(context_items) > 1:
        ok_mf, rej_mf = check_allowed("read.multi_file_gpu", tier=prof.tier, wave=wave, vram_regime=prof.vram_regime)
        if not ok_mf:
            if routed_from == "auto" and prof.tier == "S":
                fb_resp = _execute_wave0_read(eff_mode="extract", task=task, context_items=context_items, repo_root=repo_root)
                fb_resp.update({"routed_from": "auto", "fallback_from": "answer", "route_reason": "fallback_tier_s_multi_file", "tier_attempted": "S"})
                return {**mgr.register_instant_job("read", fb_resp), "wave": wave, "mode": "extract", "routed_from": "auto", "fallback_from": "answer"} if async_job else fb_resp
            return rej_mf  # type: ignore[return-value]

    bkey = f"ONLINE:{prof.tier}:{prof.model_id}:{prof.context_length}"
    cache_key = _read_cache_key(wave, "answer", task, context_items, repo_root, backend_key=bkey)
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

    # P-1 + D-2c: Plan from declarative TIER_PROFILES, run granular 0-GPU micro-prefilter + repack BEFORE tier caps!
    spec = get_tier_profile(prof.tier)
    raw_cap = spec.max_raw_chunks or 32
    plan = build_execution_plan(
        prof, prompt=task, context_items=context_items, repo_root=repo_root,
        include_git_diff=False, deep=False, max_output_tokens=(spec.arch_c_max_out or ARCH_C_MAX_OUTPUT_TOKENS), max_chunks=raw_cap,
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
    )
    max_ch_post = (spec.max_post_pf_targeted if has_targets else spec.max_post_pf_untargeted) or 32
    est_post_s = (
        sum(c.est_tokens for c in active_chunks) / max(50.0, prof.pp_tok_s)
        + (350.0 * len(active_chunks)) / max(5.0, prof.tg_tok_s)
        + 0.35 * len(active_chunks)
    )
    eta_limit_s = 45.0 if async_job else 25.0
    over_chunks = len(active_chunks) > max_ch_post
    eta_exceeded = (not over_chunks) and (prof.tier == "S" and len(active_chunks) > 1 and est_post_s > eta_limit_s)

    if over_chunks or eta_exceeded:
        fb_reason = "fallback_tier_s_eta_cap" if eta_exceeded else "fallback_tier_s_chunk_cap"
        # P-2: Zero-Turn-Loss mode='auto' fallback -> 0-GPU extract (targeted) or outline (untargeted) in ~2.5 ms!
        if routed_from == "auto":
            fb_mode = "extract" if has_targets else "outline"
            fb_key = _read_cache_key(wave, fb_mode, task, context_items, repo_root, backend_key=f"{bkey}:{fb_reason}:0-GPU")
            if (fb_hit := _cache_get(fb_key)) is not None:
                fb_hit["cached"] = True
                if isinstance(fb_hit.get("metrics"), dict):
                    fb_hit["metrics"].update({"elapsed_s": 0.0, "gpu_elapsed_s": 0.0, "cached": True})
                fb_resp = fb_hit
            else:
                fb_task = "" if fb_mode == "outline" else task
                fb_resp = _execute_wave0_read(eff_mode=fb_mode, task=fb_task, context_items=context_items, repo_root=repo_root)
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
    if async_job:
        sub = mgr.submit_gpu_managed(
            "read",
            lambda: _run_arch_c_chunks(
                prof=prof, plan=plan, task=task, context_items=context_items, repo_root=repo_root,
                wave=wave, cache_key=cache_key, routed_from=routed_from, route_reason=route_reason,
                turn_budget_s=ASYNC_JOB_BUDGET_S, is_async=True, t0=time.perf_counter(),
                pre_chunks=active_chunks, chunks_prefiltered=chunks_prefiltered,
                mgr=mgr, gate_wait_s=gate_wait_s, has_targets=has_targets,
            ),
            max_slots=1,
        )
        return {**sub, "wave": wave, "mode": "answer", "tier": prof.tier, **({"routed_from": routed_from} if routed_from else {})}

    with mgr.track_gpu_job():
        return _run_arch_c_chunks(
            prof=prof, plan=plan, task=task, context_items=context_items, repo_root=repo_root,
            wave=wave, cache_key=cache_key, routed_from=routed_from, route_reason=route_reason,
            turn_budget_s=SYNC_TURN_BUDGET_S, is_async=False, t0=t0,
            pre_chunks=active_chunks, chunks_prefiltered=chunks_prefiltered,
            mgr=mgr, gate_wait_s=gate_wait_s, has_targets=has_targets,
        )


def run_read(
    *, task: str = "", mode: str = "extract", tasks: list[dict[str, Any]] | None = None,
    files: list[str] | None = None, repo: str | None = None, include_git_diff: bool = False,
    deep: bool = False, async_job: bool = False, api_url: str | None = None,
) -> dict[str, Any]:
    """Wave-gated file reader: Wave 0 0-GPU; Wave 1 1-file Arch-C sync; Wave 2 adds 1-slot async_job."""
    wave = get_active_wave()
    for flag, op in ((deep, "deep"), (tasks is not None, "read.tasks"), (include_git_diff, "read.git_diff")):
        if flag:
            ok, rej = check_allowed(op, tier="0-GPU", wave=wave)
            if not ok:
                return rej  # type: ignore[return-value]
    if async_job and not is_wave_enabled("2", wave=wave):
        _, rej = check_allowed("read.async", tier="0-GPU", wave=wave)
        return rej  # type: ignore[return-value]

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
        eff_mode, route_reason = _resolve_auto_route(context_items, task=task)

    if eff_mode == "answer":
        return _execute_wave1_arch_c_read(
            task=task, context_items=context_items, repo_root=repo_root, wave=wave,
            api_url=api_url, routed_from=routed_from, route_reason=route_reason, async_job=async_job,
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


def run_draft(**_kw: Any) -> dict[str, Any]:
    """Wave-gated draft entrypoint — hard-rejected with status='wave_disabled' until Wave 3B."""
    wave = get_active_wave()
    ok, rej = check_allowed("draft.bounded", tier="0-GPU", wave=wave)
    if not ok:
        return rej  # type: ignore[return-value]
    return {"status": "wave_disabled", "capability": "draft.bounded", "active_wave": wave, "required_wave": "3B", "reason": "apprentice_draft is built and activated in Wave 3B."}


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
            repo_root, target_paths, include_git_diff=include_git_diff, include_diff_preview=not is_focused_run,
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

    # Wave 2+ Hardened 1-File Diff-Only GPU Critic (RV-F): ALWAYS run <250ms cpu_checks + scoped diff FIRST!
    t0 = time.perf_counter()
    alerts = _repo_validator_alerts(repo_root)
    cpu_checks = run_builtin_cpu_checks(
        repo_root, target_paths, include_git_diff=True, include_diff_preview=True, scope_diff_to_targets=explicit_files,
    )

    def _inline_return(
        status: str, *, tier: str, gpu_review: dict[str, Any], extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        elapsed_s = round(time.perf_counter() - t0, 4)
        raw_b = sum((p.stat().st_size for p in target_paths if p.is_file()), 0)
        resp: dict[str, Any] = {
            "status": status, "wave": wave, "tier": tier, "all_passed": bool(cpu_checks.get("ok")),
            "cpu_checks": cpu_checks, "gpu_review": gpu_review,
            **({"security_alerts": alerts} if alerts else {}),
            **(extra or {}),
        }
        quota = _compute_wave0_metrics(raw_b, resp)
        resp["metrics"] = {"elapsed_s": elapsed_s, "gpu_elapsed_s": 0.0, "raw_input_bytes": raw_b, "wave": wave, "tier": tier, **quota}
        _emit_wave0_telemetry("review", mode="gpu_1file", status=status, elapsed_s=elapsed_s, verified_count=1 if resp["all_passed"] else 0, quota=quota)
        return resp

    # 1) Enforce 1-file aperture BEFORE probing GPU (multi-file GPU review is Wave 3A!)
    if explicit_files and len(target_paths) > 1 and not is_wave_enabled("3A", wave=wave):
        _, rej_mf = check_allowed("review.gpu", tier="M", wave=wave)
        return _inline_return(
            "wave_disabled", tier="0-GPU",
            gpu_review={"status": "wave_disabled", "reason": "Multi-file GPU diff review requires Wave 3A; pass 1 file in `files`.", "findings": []},
            extra={k: v for k, v in (rej_mf or {}).items() if k != "status"},
        )

    # C-2: Capture up to Tier L max (320 KB) pre-triage so Stage-1 skips incur 0 probes while M/L diffs <=160/320KB aren't prematurely truncated!
    diff_txt = capture_git_diff(repo_root, max_bytes=MAX_DIFF_CAPTURE_BYTES, paths=(target_paths if explicit_files else None))
    if "\n... [diff truncated at " in diff_txt:
        return _inline_return(
            "handoff_to_cloud", tier="0-GPU",
            gpu_review={"status": "handoff_to_cloud", "reason": "Git diff exceeded 320 KB capture limit and was truncated; inspect natively or narrow file.", "findings": []},
            extra={"reason": "Git diff truncated; refusing partial diff review."},
        )
    diff_secs = format_diff_with_real_lines(diff_txt) if diff_txt.strip() else []
    if not diff_secs:
        resp_skip = _inline_return("ok", tier="0-GPU", gpu_review={"status": "skipped", "reason": "no_git_diff_changes", "findings": []})
        return {**mgr.register_instant_job("review", resp_skip), "wave": wave, "tier": "0-GPU", "focus": "gpu"} if async_job else resp_skip

    if len(diff_secs) > 1 and not is_wave_enabled("3A", wave=wave):
        _, rej_mf = check_allowed("review.gpu", tier="M", wave=wave)
        return _inline_return(
            "wave_disabled", tier="0-GPU",
            gpu_review={"status": "wave_disabled", "reason": f"Working tree diff spans {len(diff_secs)} files (Wave 2 GPU critic is 1-file only); pass 1 file in `files`.", "changed_files": [s[0] for s in diff_secs], "findings": []},
            extra={k: v for k, v in (rej_mf or {}).items() if k != "status"},
        )

    target_rel, sec_lines, sec_bytes = diff_secs[0]
    target_path = (repo_root / target_rel).resolve(strict=False)

    # 2) Stage-1 0-GPU Risk-Triage (<1 ms): skip GPU on empty/doc/whitespace/comment-only diffs across ALL tiers!
    is_risky, triage_reason, chg_cnt, chg_lines = classify_diff_risk(target_rel, sec_lines)
    if not is_risky:
        resp_tri = _inline_return(
            "ok", tier="0-GPU",
            gpu_review={"status": "skipped", "file": target_rel, "reason": f"non_code_diff:{triage_reason}", "changed_lines": chg_cnt, "findings": []},
        )
        return {**mgr.register_instant_job("review", resp_tri), "wave": wave, "tier": "0-GPU", "focus": "gpu"} if async_job else resp_tri

    # 3) Backend Discovery + Fail-Closed Tier/VRAM Gate (returns inline cpu_checks + diff -> 0 wasted turns!)
    prof = discover_backend(api_url=api_url)
    eff_tier = prof.tier if prof.state == "ONLINE_READY" else "0-GPU"
    ok_cap, rej_cap = check_allowed("review.gpu_1file", tier=eff_tier, wave=wave, vram_regime=prof.vram_regime)
    if not ok_cap:
        rej_d = dict(rej_cap or {"status": "handoff_to_cloud", "capability": "review.gpu_1file"})
        st_out = str(rej_d.pop("status", "handoff_to_cloud"))
        return _inline_return(
            st_out, tier=eff_tier,
            gpu_review={"status": st_out, "file": target_rel, "reason": rej_d.get("reason", ""), "findings": []},
            extra={**rej_d, "backend_state": prof.state, "vram_regime": prof.vram_regime},
        )

    # 4) Enforce exact post-discovery Tier diff byte & line ceilings from TIER_PROFILES (S: <=80L/8KB, M: <=160KB, L: <=320KB)
    spec = get_tier_profile(prof.tier)
    diff_raw_b = len(diff_txt.encode("utf-8", errors="ignore"))
    ok_diff_b, tier_diff_cap = check_tier_diff_ceiling(prof.tier, diff_raw_b)
    over_lines = bool(spec.review_1file_max_lines > 0 and chg_cnt > spec.review_1file_max_lines)
    over_1file_b = bool(spec.review_1file_max_bytes > 0 and sec_bytes > spec.review_1file_max_bytes)
    if not ok_diff_b or over_lines or over_1file_b:
        eff_cap_b = min(tier_diff_cap, spec.review_1file_max_bytes) if spec.review_1file_max_bytes > 0 else tier_diff_cap
        msg = (
            f"Diff ({chg_cnt} changed lines, {sec_bytes:,} B) exceeds Tier {prof.tier} 1-file critic scope "
            f"(<={spec.review_1file_max_lines}L / <={eff_cap_b:,} B); inspect inline cpu_checks/diff natively."
            if (over_lines or over_1file_b)
            else f"Diff ({diff_raw_b:,} B) exceeds Tier {prof.tier} review ceiling ({tier_diff_cap:,} B); inspect inline cpu_checks/diff natively."
        )
        return _inline_return(
            "handoff_to_cloud", tier=prof.tier,
            gpu_review={"status": "handoff_to_cloud", "file": target_rel, "reason": msg, "findings": []},
            extra={"reason": msg, "diff_bytes": diff_raw_b, "changed_lines": chg_cnt, "tier_diff_cap": eff_cap_b},
        )

    plan = build_execution_plan(
        prof, prompt=f"Review 1-file diff for {target_rel}", context_items=[], repo_root=repo_root,
        include_git_diff=True, precomputed_diff=diff_txt, deep=False, single_shot=True,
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
    critic_kw: dict[str, Any] = {
        "prof": prof, "repo_root": repo_root, "target_path": target_path, "target_rel": target_rel,
        "diff_lines": sec_lines, "diff_bytes": sec_bytes, "changed_lines": chg_lines,
        "cpu_checks": cpu_checks, "alerts": alerts, "wave": wave,
        "sync_budget_s": SYNC_TURN_BUDGET_S, "error_only": bool(_error_only or spec.review_error_only),
        "chat_fn": chat_completion, "mgr": mgr, "gate_wait_s": gate_wait_s,
    }
    if async_job:
        sub = mgr.submit_gpu_managed("review", lambda: run_gpu_1file_critic(**critic_kw, is_async=True, t0=time.perf_counter()), max_slots=1)
        return {**sub, "wave": wave, "tier": prof.tier, "focus": "gpu", "file": target_rel}

    with mgr.track_gpu_job():
        return run_gpu_1file_critic(**critic_kw, is_async=False, t0=t0)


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
