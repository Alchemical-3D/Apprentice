"""Core orchestration for Apprentice (0-GPU, Arch-C read, diff critic, bounded draft, Tier L deep & runtime)."""
from __future__ import annotations

import hashlib, json, time
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from typing import Any

from .backends import (
    RequestCancelledError,
    calibrate_profile,
    chat_completion,
    discover_backend,
    get_cancel_token,
    record_profile_timeout,
    reset_cancel_token,
    run_lifecycle_action,
    set_cancel_token,
    tier_effective_slots,
    validate_lifecycle_request,
)
from .tiers import MEDIUM_PLUS_TIERS, MIN_READ_FLOOR_BYTES, TIER_PROFILES, check_allowed, get_tier_profile, get_tier_strategy
from .draft_engine import execute_bounded_draft, prepare_draft_request, validate_draft_inputs
from .extractors import (
    AST_OUTLINE_SUFFIXES,
    DIR_STRUCTURAL_STOP as _DIR_STRUCTURAL_STOP,
    LOG_EXTENSIONS,
    MARKER_QUERY_RE as _MARKER_QUERY_RE,
    MAX_DIR_EXTRACT_WIRE_BYTES,
    MAX_DIR_OUTLINE_WIRE_BYTES,
    MAX_FILE_READ_BYTES,
    build_code_outline,
    build_directory_outline,
    expand_read_specs,
    extract_from_expanded_files,
    extract_from_file,
    extract_query_terms as _extract_query_terms,
    glob_static_base,
    has_glob_pattern,
    sanitize_dir_text as _sanitize_dir_text,
    scan_markers,
    sieve_log_text,
    slice_files,
)
from .foundation import (
    cache_get as _cache_get,
    cache_put as _cache_put,
    clear_read_cache as _clear_read_cache,
    env_float,
    read_cache_key as _read_cache_key,
    rel_posix_label as _rel_label,
    stamp_cache_hit as _stamp_cache_hit,
    strip_context_slice,
)
from .git_diff import capture_git_diff, format_diff_with_real_lines
from .grounding import (
    build_bounded_outline_anchors,
    build_chunk_target_hint as _build_chunk_target_hint,
    build_source_index,
    build_verbatim_diff_blocks,
    build_verbatim_hunks,
    extract_recall_terms as _extract_recall_terms,
    ground_diff_removed_fallbacks as _ground_diff_removed_fallbacks,
    is_stray_unit_prose_query as _is_stray_unit_prose_query,
    micro_prefilter_and_repack as _micro_prefilter_and_repack,
    parse_structured_response,
    verify_grounded_items,
)
from .planner import (
    build_execution_plan,
    compute_call_timeout_s,
    compute_gate_wait_s,
    evaluate_sync_tasks_budget,
    recommended_concurrency_slots,
)
from .review_engine import execute_review as _execute_review
from .safety import (
    SafetyFirewallError,
    cap_utf8_bytes,
    detect_text_encoding,
    inspect_path_security,
    redact_extended_secrets,
    redact_secrets,
    sanitize_untrusted_label,
)
from .sprint import execute_runtime as _execute_runtime, get_sprint_manager, is_session_gpu_allowed, record_telemetry_event, resolve_gpu_gate
from .validators import run_test_distiller
from .wire_budget import (
    WIRE_ENVELOPE_RESERVE_BYTES,
    compute_quota_metrics,
    effective_wire_cap_bytes,
    soft_read_char_budget,
    trim_to_wire_budget,
)

SYNC_TURN_BUDGET_S = env_float("APPRENTICE_SYNC_BUDGET_S", 90.0, minimum=15.0)
ASYNC_JOB_BUDGET_S = env_float("APPRENTICE_ASYNC_BUDGET_S", 180.0, minimum=30.0)
ARCH_C_MAX_OUTPUT_TOKENS = TIER_PROFILES["M"].arch_c_max_out

_READ_MODE_TO_CAP: dict[str, str] = {
    "outline": "read.outline", "extract": "read.extract", "sieve": "read.sieve", "slice": "read.slice",
    "answer": "read.answer", "auto": "read.auto", "map": "read.map",
}

def clear_read_cache() -> None:
    """Clear all cached read results (facade delegating to `foundation.clear_read_cache`)."""
    _clear_read_cache()


def _estimate_gate_wait_s(prof: Any, in_tokens: float, *, out_tokens: float = 350.0) -> float:
    return compute_gate_wait_s(prof, in_tokens, out_tokens=out_tokens, is_async=False)


def _resolve_repo(repo: str | None, files: list[str] | None = None) -> Path | None:
    if not repo or not repo.strip():
        return None
    raw, inferred = repo.strip(), None
    if raw in {".", "./"} and files:
        for f in files:
            fp = Path(strip_context_slice(str(f))).expanduser()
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
        def _spec_exists_in_p(f: str) -> bool:
            s = strip_context_slice(str(f))
            try:
                return (p / (glob_static_base(s) if has_glob_pattern(s) else s)).exists()
            except OSError:
                return False

        if any(not _spec_exists_in_p(f) for f in files):
            raise SafetyFirewallError("[MISSING_REPO] repo='.' resolves to Apprentice plugin dir; pass the absolute workspace path.")
    return p


def _emit_0gpu_telemetry(
    tool: str, *, mode: str, status: str, elapsed_s: float, verified_count: int, quota: dict[str, Any],
    tier: str = "0-GPU", model_id: str | None = None, **extra: Any,
) -> None:
    record_telemetry_event({
        "tool": tool, "mode": mode, "status": status, "tier": tier,
        "model_id": model_id or ("0-gpu-python" if tier == "0-GPU" else ""),
        "deep": False, "elapsed_s": elapsed_s, "gpu_elapsed_s": 0.0,
        "verified_count": verified_count, "flagged_count": 0,
        "net_tokens_saved": int(quota.get("net_tokens_saved") or 0),
        "weighted_tokens_saved": int(quota.get("weighted_tokens_saved") or 0),
        "native_baseline_tokens": int(quota.get("native_baseline_tokens") or 0),
        **extra,
    })


def _finalize_0gpu_response(
    resp: dict[str, Any], *, tool: str, mode: str, status: str, tier: str,
    raw_bytes: int, elapsed_s: float, verified_count: int,
    emit_telemetry: bool = True, include_zero_tokens: bool = False,
    expanded_wire_cap: int | None = None, model_id: str | None = None,
) -> dict[str, Any]:
    if expanded_wire_cap is not None:
        _enforce_expanded_wire_cap(resp, max_wire_bytes=expanded_wire_cap)
    if tool in {"read", "review"}:
        resp = trim_to_wire_budget(
            resp,
            max_bytes=effective_wire_cap_bytes(resp),
            measure_slim=True,
            envelope_overhead=WIRE_ENVELOPE_RESERVE_BYTES,
        )
    quota = compute_quota_metrics(raw_bytes, resp)
    resp["metrics"] = {
        "elapsed_s": elapsed_s, "gpu_elapsed_s": 0.0, "raw_input_bytes": raw_bytes,
        **({"prompt_tokens": 0, "completion_tokens": 0, "mode": mode} if include_zero_tokens else {}),
        "tier": tier, **quota,
    }
    if expanded_wire_cap is not None:
        _enforce_expanded_wire_cap(resp, max_wire_bytes=expanded_wire_cap)
    if emit_telemetry:
        _emit_0gpu_telemetry(
            tool, mode=mode, status=status, elapsed_s=elapsed_s, verified_count=verified_count,
            quota=quota, tier=tier, model_id=model_id,
        )
    return resp


def _dirglob_cache_tag(eff_mode: str, exp: dict[str, Any], *, per_wire: int | None = None) -> str:
    """Build collision-free cache mode tag distinguishing distinct dir/glob roots, counts, and caps."""
    roots_sig = ",".join(str(r) for r in (exp.get("roots") or []))
    wire_sfx = f":{per_wire or 0}" if per_wire is not None else ""
    return (
        f"{eff_mode}:dirglob:{exp['expanded_files_count']}:{exp['truncated_file_count']}:"
        f"{int(bool(exp.get('walk_capped')))}:{roots_sig}{wire_sfx}"
    )


def _enforce_expanded_wire_cap(resp: dict[str, Any], *, max_wire_bytes: int, mcp_headroom: int = 320) -> None:
    """Strictly bound serialized expanded-read responses under `max_wire_bytes` (including MCP wrapper headroom)."""
    cap = max(1200, int(max_wire_bytes) - int(mcp_headroom))

    def _wire_len() -> int:
        return len(json.dumps(resp, separators=(",", ":"), ensure_ascii=False).encode("utf-8", errors="replace"))

    if _wire_len() <= cap:
        return
    extra_dropped = 0
    while _wire_len() > cap and isinstance(resp.get("markers"), list) and resp["markers"]:
        resp["markers"].pop()
        extra_dropped += 1
    if isinstance(resp.get("markers"), list) and not resp["markers"]:
        resp.pop("markers", None)
    while _wire_len() > cap and isinstance(resp.get("items"), list) and len(resp["items"]) > 1:
        resp["items"].pop()
        extra_dropped += 1
    while _wire_len() > cap and isinstance(resp.get("blocks"), list) and len(resp["blocks"]) > 1:
        resp["blocks"].pop()
        extra_dropped += 1
    if _wire_len() > cap and isinstance(resp.get("blocks"), list) and len(resp["blocks"]) == 1:
        blk = resp["blocks"][0]
        if isinstance(blk, dict) and isinstance(blk.get("text"), str) and blk["text"]:
            over = _wire_len() - cap
            cur_b = len(blk["text"].encode("utf-8", errors="ignore"))
            target_b = max(96, cur_b - over - 32)
            blk["text"] = cap_utf8_bytes(blk["text"], target_b, suffix="\n... [wire cap]")
            resp["coverage"] = "partial"
    if extra_dropped > 0:
        resp["more"] = int(resp.get("more") or 0) + extra_dropped
        resp["coverage"] = "partial"


def _execute_0gpu_read(
    *, eff_mode: str, task: str, context_items: list[tuple[Path, tuple[int, int] | None]], repo_root: Path | None,
    emit_telemetry: bool = True, max_wire_chars: int | None = None, expansion: dict[str, Any] | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    was_expanded = bool(expansion and expansion.get("was_expanded"))
    exp_count = int(expansion.get("expanded_files_count") or 0) if was_expanded and expansion else 0
    trunc_count = int(expansion.get("truncated_file_count") or 0) if was_expanded and expansion else 0
    walk_capped = bool(expansion.get("walk_capped")) if was_expanded and expansion else False
    exp_roots = list(expansion.get("roots") or []) if was_expanded and expansion else []

    if was_expanded and not context_items:
        elapsed_s = round(time.perf_counter() - t0, 4)
        root_lbl = ", ".join(exp_roots[:3]) or "expanded path"
        empty_mode = eff_mode if eff_mode in {"outline", "extract", "sieve", "slice"} else "outline"
        resp_empty: dict[str, Any] = {
            "status": "ok", "mode": empty_mode, "tier": "0-GPU",
            "provenance": "structural_ast" if empty_mode == "outline" else "disk_verbatim",
            "coverage": "complete",
            "summary": _sanitize_dir_text(f"CPU {empty_mode} of {root_lbl}: 0 eligible text files matched."),
            "items": [],
            "expanded_files_count": 0,
            "truncated_file_count": trunc_count,
            "grounding": {"verified_count": 0, "flagged_count": 0, "verified_pct": None, "verify_ms": round(elapsed_s * 1000.0, 2)},
        }
        return _finalize_0gpu_response(
            resp_empty, tool="read", mode=empty_mode, status="ok", tier="0-GPU",
            raw_bytes=0, elapsed_s=elapsed_s, verified_count=0,
            emit_telemetry=emit_telemetry, include_zero_tokens=True,
        )

    if was_expanded and eff_mode == "outline":
        wire_cap = min(MAX_DIR_OUTLINE_WIRE_BYTES, max_wire_chars) if max_wire_chars else MAX_DIR_OUTLINE_WIRE_BYTES
        ol_res = build_directory_outline(
            context_items, repo_root=repo_root, task=task, roots=exp_roots,
            truncated_file_count=trunc_count, walk_capped=walk_capped, max_wire_bytes=wire_cap,
        )
        elapsed_s = round(time.perf_counter() - t0, 4)
        ver_cnt = len(ol_res["items"])
        resp_ol: dict[str, Any] = {
            "status": "ok", "mode": "outline", "tier": "0-GPU",
            "provenance": "structural_ast", "coverage": ol_res["coverage"],
            "summary": ol_res["summary"], "items": ol_res["items"],
            "expanded_files_count": exp_count, "truncated_file_count": trunc_count,
            **({"more": ol_res["more"]} if ol_res["more"] > 0 else {}),
            "grounding": {"verified_count": ver_cnt, "flagged_count": 0, "verified_pct": 100.0 if ver_cnt else None, "verify_ms": round(elapsed_s * 1000.0, 2)},
        }
        return _finalize_0gpu_response(
            resp_ol, tool="read", mode="outline", status="ok", tier="0-GPU",
            raw_bytes=int(ol_res["raw_bytes"]), elapsed_s=elapsed_s, verified_count=ver_cnt,
            emit_telemetry=emit_telemetry, include_zero_tokens=True, expanded_wire_cap=wire_cap,
        )

    if was_expanded and eff_mode == "extract":
        wire_cap = min(MAX_DIR_EXTRACT_WIRE_BYTES, max_wire_chars) if max_wire_chars else MAX_DIR_EXTRACT_WIRE_BYTES
        ex_res = extract_from_expanded_files(
            context_items, repo_root=repo_root, task=task, roots=exp_roots,
            truncated_file_count=trunc_count, walk_capped=walk_capped, max_wire_bytes=wire_cap,
        )
        elapsed_s = round(time.perf_counter() - t0, 4)
        ex_blocks = ex_res.get("blocks") or []
        ex_items = ex_res.get("items") or []
        ex_markers = ex_res.get("markers") or []
        ver_cnt = len(ex_items) + len(ex_blocks) + len(ex_markers)
        resp_ex: dict[str, Any] = {
            "status": "ok", "mode": "extract", "tier": "0-GPU",
            "provenance": "disk_verbatim", "coverage": ex_res["coverage"],
            "summary": ex_res["summary"], "items": ex_items,
            **({"blocks": ex_blocks} if ex_blocks else {}),
            **({"markers": ex_markers} if ex_markers else {}),
            "expanded_files_count": exp_count, "truncated_file_count": trunc_count,
            **({"more": ex_res["more"]} if int(ex_res.get("more") or 0) > 0 else {}),
            "grounding": {"verified_count": ver_cnt, "flagged_count": 0, "verified_pct": 100.0 if ver_cnt else None, "verify_ms": round(elapsed_s * 1000.0, 2)},
        }
        return _finalize_0gpu_response(
            resp_ex, tool="read", mode="extract", status="ok", tier="0-GPU",
            raw_bytes=int(ex_res["raw_bytes"]), elapsed_s=elapsed_s, verified_count=ver_cnt,
            emit_telemetry=emit_telemetry, include_zero_tokens=True, expanded_wire_cap=wire_cap,
        )

    if eff_mode == "slice":
        slice_cap = max_wire_chars or soft_read_char_budget("slice", len(context_items))
        try:
            sl_res = slice_files(context_items, repo_root=repo_root, max_total_chars=slice_cap)
        except ValueError as exc:
            if "[FILE_TOO_LARGE]" in str(exc) or "[BINARY_FILE]" in str(exc):
                return {"status": "handoff_to_cloud", "reason": str(exc), "tier": "0-GPU"}
            raise
        elapsed_s, s_list = round(time.perf_counter() - t0, 4), sl_res["slices"]
        uniq_files = sorted({x["file"] for x in s_list})
        single_file = uniq_files[0] if len(uniq_files) == 1 else None
        resp: dict[str, Any] = {
            "status": "ok", "mode": "slice", "tier": "0-GPU", "provenance": "disk_verbatim",
            "coverage": sl_res["coverage"], "summary": sl_res["summary"],
            **({"file": single_file} if single_file else ({"files": uniq_files} if len(uniq_files) > 1 else {})),
            "slices": s_list,
            **({"expanded_files_count": exp_count, "truncated_file_count": trunc_count} if was_expanded else {}),
            "grounding": {"verified_count": len(s_list), "flagged_count": 0, "verified_pct": 100.0 if s_list else None, "verify_ms": round(elapsed_s * 1000.0, 2)},
        }
        return _finalize_0gpu_response(
            resp, tool="read", mode="slice", status="ok", tier="0-GPU",
            raw_bytes=int(sl_res["raw_bytes"]), elapsed_s=elapsed_s, verified_count=len(s_list),
            emit_telemetry=emit_telemetry, include_zero_tokens=True,
        )

    items_out, blocks_out, summaries, seen_files, total_raw, total_more, any_partial = [], [], [], [], 0, 0, False
    if eff_mode == "extract" and (max_wire_chars or len(context_items) > 1):
        tot_ex_cap = max_wire_chars if max_wire_chars else soft_read_char_budget("extract", len(context_items))
        per_ex: int | None = max(1800 if max_wire_chars else 2400, tot_ex_cap // len(context_items))
    else:
        per_ex = None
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
                if was_expanded:
                    continue
                return {"status": "handoff_to_cloud", "reason": str(exc), "tier": "0-GPU"}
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
    uniq_seen = sorted(set(seen_files))
    single_file = uniq_seen[0] if len(uniq_seen) == 1 else None
    elapsed_s, ver_cnt = round(time.perf_counter() - t0, 4), len(items_out) + len(blocks_out) + len(markers)
    resp = {
        "status": "ok", "mode": eff_mode, "tier": "0-GPU",
        "provenance": "disk_verbatim" if (eff_mode in {"extract", "sieve"} or blocks_out) else "structural_ast",
        "coverage": "partial" if (any_partial or total_more > 0 or trunc_count > 0) else "complete",
        "summary": " ".join(summaries).strip(),
        **({"file": single_file} if single_file else ({"files": uniq_seen} if len(uniq_seen) > 1 else {})),
        "items": items_out, **({"blocks": blocks_out} if blocks_out else {}),
        **({"markers": markers} if markers else {}), **({"more": total_more} if total_more > 0 else {}),
        **({"expanded_files_count": exp_count, "truncated_file_count": trunc_count} if was_expanded else {}),
        "grounding": {"verified_count": ver_cnt, "flagged_count": 0, "verified_pct": 100.0 if ver_cnt else None, "verify_ms": round(elapsed_s * 1000.0, 2)},
    }
    return _finalize_0gpu_response(
        resp, tool="read", mode=eff_mode, status="ok", tier="0-GPU",
        raw_bytes=total_raw, elapsed_s=elapsed_s, verified_count=ver_cnt,
        emit_telemetry=emit_telemetry, include_zero_tokens=True,
    )


def _is_unsliced_log_batch(context_items: list[tuple[Path, tuple[int, int] | None]]) -> bool:
    return bool(context_items) and all(p.suffix.lower() in LOG_EXTENSIONS for p, _ in context_items) and not any(sl is not None for _, sl in context_items)


def _pick_0gpu_fallback_mode(task: str, context_items: list[tuple[Path, tuple[int, int] | None]]) -> str:
    if _is_unsliced_log_batch(context_items):
        return "sieve"
    excl = {p.name for p, _ in context_items}
    tok = (task or "").strip().strip("`'\"()")
    is_bare_sym = bool(tok) and (" " not in tok) and tok.replace("_", "").replace(".", "").isalnum() and not tok[0].isdigit()
    has_t = bool(_extract_recall_terms(task, exclude_files=excl)) or is_bare_sym
    return "extract" if (has_t or not all(p.suffix.lower() in AST_OUTLINE_SUFFIXES for p, _ in context_items)) else "outline"


def _maybe_stamp_0gpu_fallback(resp: dict[str, Any], *, eff_mode: str, route_reason: str) -> dict[str, Any]:
    if route_reason == "in:0gpu_mode" and resolve_gpu_gate() == "ask" and (eff_mode == "outline" or not resp.get("blocks")):
        return {**resp, "gpu_fallback": "GPU OFF (0-GPU outline/anchors only; Mid-Deep may ask 'Engage local GPU?' for conceptual synthesis)."}
    return resp


def _gpu_gate_handoff(capability: str, *, mode: str | None = None) -> dict[str, Any]:
    gate = resolve_gpu_gate()
    hint = (
        "APPRENTICE_GPU_GATE=off locks 0-GPU mode."
        if gate == "off"
        else "Call apprentice_runtime(action='on') after user confirmation to engage local GPU, or use 0-GPU extract/outline/sieve/slice."
    )
    return {
        "status": "handoff_to_cloud", "capability": capability, "tier": "0-GPU",
        "gpu_gate": gate, **({"mode": mode} if mode else {}),
        "reason": f"Local GPU is not engaged for this session (0-GPU mode active). {hint}",
    }


def _resolve_dir_glob_auto_route(
    context_items: list[tuple[Path, tuple[int, int] | None]],
    *,
    task: str,
    roots: list[str] | None = None,
) -> tuple[str, str]:
    """Deterministic 0-GPU router for expanded directory/glob queries (never dumps bulk globs onto local GPU)."""
    if context_items and all(p.suffix.lower() in LOG_EXTENSIONS for p, _ in context_items):
        return "sieve", "in:dir_glob_sieve"
    clean_task = (task or "").strip()
    if not clean_task:
        return "outline", "in:dir_glob_outline"
    root_tokens = {
        seg.lower()
        for r in (roots or [])
        for seg in r.replace("\\", "/").split("/")
        if seg and not has_glob_pattern(seg)
    }
    excl = {p.name for p, _ in context_items} | root_tokens
    if _MARKER_QUERY_RE.search(clean_task) or _extract_recall_terms(clean_task, exclude_files=excl):
        return "extract", "in:dir_glob_extract"
    tok = clean_task.strip("`'\"()")
    if tok and " " not in tok and tok.lower() not in _DIR_STRUCTURAL_STOP and tok.lower() not in root_tokens:
        return "extract", "in:dir_glob_extract"
    non_struct = [
        t for t in _extract_query_terms(clean_task)
        if t.lower() not in _DIR_STRUCTURAL_STOP and t.lower() not in root_tokens
    ]
    if not non_struct:
        return "outline", "in:dir_glob_outline"
    return "extract", "in:dir_glob_extract"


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
            assert sl is not None
            s, e = max(1, sl[0]), max(1, sl[1])
            with p.open("r", encoding=enc, errors="replace") as fh:
                for idx, ln in enumerate(fh, start=1):
                    if idx < s:
                        continue
                    if idx > e:
                        break
                    sliced_tot += len(ln.rstrip("\r\n").encode("utf-8", errors="ignore")) + 1
                    if sliced_tot > MIN_READ_FLOOR_BYTES:
                        break
            if sliced_tot > MIN_READ_FLOOR_BYTES:
                break
        if sliced_tot <= MIN_READ_FLOOR_BYTES:
            return "slice", "in:slice_small"
    if raw_tot <= MIN_READ_FLOOR_BYTES:
        return "slice", "in:<=4kb_pass"
    if _is_unsliced_log_batch(context_items):
        if not (task or "").strip():
            return "sieve", "in:log_ext"
        return "answer", "in:arch_c_gpu"
    if not (task or "").strip():
        return "outline", "in:empty_task"
    return "answer", "in:arch_c_gpu"


def _reject_sync_deep(tool_name: str) -> dict[str, Any]:
    return {
        "status": "async_required", "capability": "deep", "tool": tool_name,
        "reason": f"{tool_name}(deep=True) runs exclusive high-reasoning mode and requires async_job=True; re-call with async_job=True and collect via apprentice_runtime(action='collect').",
    }


def _effective_deep_input_cap(prof: Any, spec: Any) -> int:
    base = int(getattr(spec, "deep_max_input_tokens", 0) or 28_000)
    large = int(getattr(spec, "deep_max_input_tokens_large_ctx", 0) or 0)
    if large > base and int(getattr(prof, "context_length", 0) or 0) >= 196_608:
        base = large
    return min(base, max(4096, int(prof.context_length * 0.50)))


def _read_max_out(spec: Any, deep: bool = False) -> int:
    return int((spec.deep_read_max_out or 6144) if deep else (spec.arch_c_max_out or ARCH_C_MAX_OUTPUT_TOKENS))


def _exec_arch_c_chunk_batch(
    *, prof: Any, strat: Any, active_chunks: list[Any], task: str,
    context_items: list[tuple[Path, tuple[int, int] | None]], route_reason: str,
    turn_budget_s: float, is_async: bool, t0: float, mgr: Any, gate_wait_s: float,
    use_parallel: bool, chunk_workers: int, gate_max_slots: int, req_workers: int, emit_telemetry: bool,
    deep: bool = False,
) -> dict[str, Any]:
    """Execute planned Arch-C chunks (parallel or serial) with per-chunk GPU slot permits."""
    want_mf_summary = strat.allow_multifile_summary(
        context_length=int(getattr(prof, "context_length", 0) or 0),
        file_count=len(context_items),
    )
    sys_prompt = strat.build_arch_c_system(include_summary=(True if want_mf_summary else None))
    max_out_tok = _read_max_out(strat.spec, deep)
    turn_deadline = time.monotonic() + turn_budget_s
    cancel_token = get_cancel_token()

    def _run_single_chunk(idx: int, ch: Any, *, is_first: bool | None = None) -> dict[str, Any]:
        ctx_tok = set_cancel_token(cancel_token) if cancel_token is not None else None
        try:
            if cancel_token is not None and cancel_token.is_cancelled:
                return {"status": "cancelled", "err": "Request cancelled by client."}
            first_exec = (idx == 0) if is_first is None else is_first
            rem_s = turn_deadline - time.monotonic()
            if not first_exec and rem_s < 8.0:
                return {"status": "budget_skip", "err": f"{'Async' if is_async else 'Sync'} budget ({turn_budget_s:.0f}s) reached before chunk {idx + 1}/{len(active_chunks)}."}
            ch_files = sorted({s.split("#", 1)[0] for s in ch.slices}) or [context_items[0][0].name]
            t_line = _build_chunk_target_hint(task, ch.text, ch_files)
            mf_sum_clause = (
                " Put a crisp 1-2 sentence cross-file summary in `summary` grounded ONLY in the returned spans."
                if want_mf_summary
                else ""
            )
            mf_line = (
                f"\nMulti-file chunk ({len(ch_files)} files: {', '.join(ch_files)}): "
                f"emit verified spans from EVERY relevant file (do not spend all items on the first file).{mf_sum_clause}"
                if len(ch_files) > 1
                else (f"\n{mf_sum_clause.strip()}" if mf_sum_clause else "")
            )
            ch_max_items = (
                min(16, (strat.spec.arch_c_max_items or 8) + 2 * (len(ch_files) - 1))
                if len(ch_files) > 1
                else None
            )
            user_p = f"Task: {task}{t_line}{mf_line}\n\nContext:\n{ch.text}"
            if mgr is not None:
                slot_cm = mgr.gpu_slot(
                    priority=(1 if is_async else 0), is_deep=bool(deep),
                    timeout_s=(min(300.0, max(15.0, rem_s)) if is_async else gate_wait_s), max_slots=(1 if deep else gate_max_slots),
                )
            else:
                slot_cm = nullcontext((True, None))
            with slot_cm as (acquired, owner):
                if cancel_token is not None and cancel_token.is_cancelled:
                    return {"status": "cancelled", "err": "Request cancelled by client."}
                if not acquired:
                    return {"status": "busy", "owner": owner, "err": f"Local GPU gate busy ({owner}) before chunk {idx + 1}/{len(active_chunks)}."}
                rem_exec = turn_deadline - time.monotonic()
                if not first_exec and rem_exec < 8.0:
                    return {"status": "budget_skip", "err": f"{'Async' if is_async else 'Sync'} budget ({turn_budget_s:.0f}s) reached after queue wait before chunk {idx + 1}/{len(active_chunks)}."}
                ch_t0 = time.perf_counter()
                dyn_cap = compute_call_timeout_s(
                    prof, in_tokens=ch.est_tokens, max_output_tokens=max_out_tok,
                    workers=(1 if deep else req_workers), is_async=is_async, deep=bool(deep),
                )
                req_to = max(12.0, min(dyn_cap, rem_exec))
                try:
                    res = chat_completion(
                        prof, system_prompt=sys_prompt, user_prompt=user_p, max_tokens=max_out_tok,
                        deep=bool(deep), temperature=0.1, timeout_s=req_to, workers=(1 if deep else req_workers),
                        response_format=strat.build_arch_c_schema(
                            ch_files, include_summary=(True if want_mf_summary else None), max_items=ch_max_items,
                        ),
                    )
                except RequestCancelledError:
                    ch_dt = round(time.perf_counter() - ch_t0, 3)
                    return {"status": "cancelled", "err": "Request cancelled by client.", "gpu_s": ch_dt}
                except RuntimeError as exc:
                    ch_dt = round(time.perf_counter() - ch_t0, 3)
                    err_s = str(exc)
                    is_to = "timed out" in err_s.lower() or "timeout" in err_s.lower()
                    if is_to and req_to >= min(20.0, dyn_cap):
                        record_profile_timeout(prof, prompt_tokens=ch.est_tokens, elapsed_s=ch_dt, workers=req_workers)
                    return {"status": "error", "err": err_s[:240], "timeout": is_to, "conn_fail": ("connection failed" in err_s.lower() and not is_to), "gpu_s": ch_dt}
            parsed = parse_structured_response(str(res.get("content") or ""))
            ch_items = [
                ({**it, "file": ch_files[0]} if (len(ch_files) == 1 and not it.get("file")) else it)
                for it in (parsed.get("items") or [])
                if isinstance(it, dict)
            ]
            return {
                "status": "ok", "items": ch_items, "summary": str(parsed.get("summary") or "").strip(),
                "parsed_json": bool(parsed.get("parsed_json")),
                "truncated": bool(res.get("context_truncated_by_server")),
                "gpu_s": float(res.get("elapsed_s") or 0.0),
                "prompt_tokens": int(res.get("prompt_tokens") or 0),
                "completion_tokens": int(res.get("completion_tokens") or 0),
            }
        finally:
            if ctx_tok is not None:
                reset_cancel_token(ctx_tok)

    raw_items: list[dict[str, Any]] = []
    chunk_summaries: list[str] = []
    gpu_elapsed_s = 0.0
    prompt_tok = comp_tok = chunks_done = chunks_failed = 0
    all_parsed_json, last_err, had_timeout, busy_owner = True, "", False, None

    def _accumulate_ok(cr: dict[str, Any], *, add_gpu_s: bool) -> None:
        nonlocal chunks_done, chunks_failed, prompt_tok, comp_tok, all_parsed_json, gpu_elapsed_s
        chunks_done += 1
        if add_gpu_s:
            gpu_elapsed_s += cr["gpu_s"]
        prompt_tok += cr["prompt_tokens"]; comp_tok += cr["completion_tokens"]
        if cr["truncated"]:
            chunks_failed += 1
        if not cr["parsed_json"]:
            all_parsed_json = False
        raw_items.extend(cr["items"])
        if want_mf_summary and (ch_sum := str(cr.get("summary") or "").strip()) and ch_sum not in chunk_summaries:
            chunk_summaries.append(ch_sum)

    if use_parallel:
        gpu_wall_t0 = time.perf_counter()
        lpt_order = sorted(enumerate(active_chunks), key=lambda pair: -int(pair[1].est_tokens))
        ranked_lpt = [(rank, pair[0], pair[1]) for rank, pair in enumerate(lpt_order)]
        with ThreadPoolExecutor(max_workers=chunk_workers, thread_name_prefix="apprentice-ch") as pool:
            by_idx = dict(pool.map(lambda item: (item[1], _run_single_chunk(item[1], item[2], is_first=(item[0] == 0))), ranked_lpt))
        chunk_results = [by_idx[i] for i in range(len(active_chunks))]
        gpu_elapsed_s = round(time.perf_counter() - gpu_wall_t0, 3)
        for cr in chunk_results:
            st_c = cr["status"]
            if st_c == "ok":
                _accumulate_ok(cr, add_gpu_s=False)
            else:
                chunks_failed += 1
                last_err = cr.get("err") or last_err
                if st_c == "busy" and busy_owner is None:
                    busy_owner = cr.get("owner")
                if cr.get("timeout"):
                    had_timeout = True
    else:
        for idx, ch in enumerate(active_chunks):
            cr = _run_single_chunk(idx, ch)
            st_c = cr["status"]
            if st_c == "cancelled":
                gpu_elapsed_s += float(cr.get("gpu_s") or 0.0)
                chunks_failed += len(active_chunks) - idx
                last_err = cr["err"]
                break
            if st_c == "budget_skip":
                chunks_failed += len(active_chunks) - idx
                last_err = cr["err"]
                break
            if st_c == "busy":
                if chunks_done == 0:
                    if emit_telemetry:
                        record_telemetry_event({
                            "tool": "read", "mode": "answer", "status": "busy", "tier": prof.tier,
                            "model_id": prof.model_id, "deep": bool(deep), "elapsed_s": round(time.perf_counter() - t0, 4),
                            "gpu_elapsed_s": 0.0, "route_reason": route_reason, **({"async_job": True} if is_async else {}),
                        })
                    return {"early_resp": _make_busy_read_response(prof.tier, cr.get("owner"))}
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
            _accumulate_ok(cr, add_gpu_s=True)

    return {
        "raw_items": raw_items, "chunk_summaries": chunk_summaries, "gpu_elapsed_s": gpu_elapsed_s,
        "prompt_tok": prompt_tok, "comp_tok": comp_tok,
        "chunks_done": chunks_done, "chunks_failed": chunks_failed, "all_parsed_json": all_parsed_json,
        "last_err": last_err, "had_timeout": had_timeout, "busy_owner": busy_owner,
    }


def _assemble_arch_c_response(
    *, prof: Any, plan: Any, task: str, context_items: list[tuple[Path, tuple[int, int] | None]],
    repo_root: Path | None, cache_key: str | None, routed_from: str | None, route_reason: str,
    is_async: bool, active_chunks: list[Any], chunks_prefiltered: int, chunk_workers: int,
    has_targets: bool, diff_lines_all: list[str] | None, emit_telemetry: bool, max_hunk_budget: int,
    batch: dict[str, Any], elapsed_s: float, gpu_elapsed_s: float, deep: bool = False,
) -> dict[str, Any]:
    """Verify Arch-C items, build verbatim hunks + bounded outline anchors, compute quota, emit telemetry & cache."""
    source_paths = [p for p, _ in context_items]
    allowed_ranges: dict[str, list[tuple[int, int]]] = {}
    for p, sl in context_items:
        if sl is not None:
            allowed_ranges.setdefault(_rel_label(p, repo_root), []).append(sl)

    src_index = build_source_index(source_paths, repo_root)
    vrf = verify_grounded_items(batch["raw_items"], source_paths=source_paths, repo_root=repo_root, source_index=src_index)
    diff_blocks: list[dict[str, Any]] = []
    if diff_lines_all:
        vrf = _ground_diff_removed_fallbacks(vrf, diff_lines_all)
        diff_blocks = build_verbatim_diff_blocks(diff_lines_all, vrf)
    min_b = min(2400, int(plan.raw_input_bytes * 0.55)) if plan.raw_input_bytes < 8192 else 1500
    chunks_failed, all_parsed_json = batch["chunks_failed"], batch["all_parsed_json"]
    hunks = build_verbatim_hunks(
        vrf, source_paths=source_paths, repo_root=repo_root, source_index=src_index,
        raw_source_bytes=plan.raw_input_bytes,
        task=task, allowed_ranges=allowed_ranges or None, diff_blocks=diff_blocks or None,
        max_ratio=(0.55 if plan.raw_input_bytes <= 16384 else 0.35),
        min_budget=min(min_b, max_hunk_budget), max_budget=max_hunk_budget,
        chunks_failed=chunks_failed, all_parsed_json=all_parsed_json, auto_splice_missed=True,
    )
    if len(context_items) > 1 and hunks.get("unrepresented_files") and (task or "").strip():
        missed_set = set(hunks["unrepresented_files"])
        missed_ctx = [(p, sl) for p, sl in context_items if _rel_label(p, repo_root) in missed_set]
        if missed_ctx:
            used_b = int(hunks.get("used_bytes") or 0)
            bs_cap = max(0, min(4800, (max_hunk_budget + 3200) - used_b))
            if bs_cap >= 400:
                fb_r = _execute_0gpu_read(
                    eff_mode="extract", task=task, context_items=missed_ctx,
                    repo_root=repo_root, emit_telemetry=False, max_wire_chars=bs_cap,
                )
                spliced_files: set[str] = set()
                bs_used = 0
                if fb_r.get("status") == "ok" and fb_r.get("blocks"):
                    fb_single = str(fb_r.get("file") or "")
                    for fb_blk in fb_r["blocks"]:
                        if not isinstance(fb_blk, dict):
                            continue
                        b_file = str(fb_blk.get("file") or fb_single)
                        b_txt = str(fb_blk.get("text") or "")
                        if not b_file or b_file not in missed_set or not b_txt.strip():
                            continue
                        b_bytes = len(b_txt.encode("utf-8", errors="ignore"))
                        if bs_used + b_bytes > bs_cap and b_file in spliced_files:
                            continue
                        if bs_used + b_bytes > bs_cap + 400:
                            break
                        b_lines = str(fb_blk.get("lines") or "")
                        b_kind = str(fb_blk.get("kind") or "extract")
                        b_name = str(fb_blk.get("name") or "")
                        lbl = f"0-gpu-backstop:{b_kind}" + (f" ({b_name})" if b_name else "")
                        hunks["blocks"].append({
                            "file": b_file, "lines": b_lines,
                            "labels": [lbl[:120]], "truncated": bool(fb_blk.get("truncated", False)),
                            "text": b_txt,
                        })
                        spliced_files.add(b_file)
                        bs_used += b_bytes
                # Zero-drop backstop: if a requested small (<=4KB) unsliced code file had 0 extract hits (e.g. tier_m.py), pass it through verbatim
                still_missed = [(p, sl) for p, sl in missed_ctx if sl is None and p.suffix.lower() in AST_OUTLINE_SUFFIXES and _rel_label(p, repo_root) not in spliced_files]
                for mp, _msl in still_missed:
                    rem_cap = (bs_cap + 400) - bs_used
                    if rem_cap < 300:
                        break
                    m_rel = _rel_label(mp, repo_root)
                    try:
                        m_small = mp.stat().st_size <= 4096
                    except OSError:
                        m_small = False
                    if not m_small:
                        if (ol_cap := min(600, rem_cap)) >= 200:
                            fb_ol = _execute_0gpu_read(eff_mode="outline", task="", context_items=[(mp, None)], repo_root=repo_root, emit_telemetry=False, max_wire_chars=ol_cap)
                            ol_items = fb_ol.get("items") or []
                            if fb_ol.get("status") == "ok" and ol_items:
                                ol_txt = redact_secrets("\n".join(str(x) for x in ol_items[:12])[:ol_cap])
                                ob = len(ol_txt.encode("utf-8", errors="ignore"))
                                if ol_txt.strip() and bs_used + ob <= bs_cap + 800:
                                    hunks["blocks"].append({"file": m_rel, "lines": "outline", "labels": ["0-gpu-backstop:outline"], "truncated": len(ol_items) > 12, "text": ol_txt})
                                    spliced_files.add(m_rel); bs_used += ob
                        continue
                    fb2 = _execute_0gpu_read(
                        eff_mode="slice", task=task, context_items=[(mp, None)],
                        repo_root=repo_root, emit_telemetry=False, max_wire_chars=rem_cap,
                    )
                    items2 = fb2.get("slices")
                    if fb2.get("status") == "ok" and items2:
                        it2 = items2[0]
                        t2 = str(it2.get("text") or "")
                        if t2.strip():
                            b2 = len(t2.encode("utf-8", errors="ignore"))
                            if bs_used + b2 <= bs_cap + 800:
                                hunks["blocks"].append({
                                    "file": m_rel, "lines": str(it2.get("lines") or ""),
                                    "labels": ["0-gpu-backstop:passthrough"],
                                    "truncated": bool(it2.get("truncated", False)), "text": t2,
                                })
                                spliced_files.add(m_rel)
                                bs_used += b2
                if spliced_files:
                    hunks["used_bytes"] = used_b + bs_used
                    rem_unrep = [f for f in hunks["unrepresented_files"] if f not in spliced_files]
                    if rem_unrep:
                        hunks["unrepresented_files"] = rem_unrep
                    else:
                        hunks.pop("unrepresented_files", None)
                        hunks["partial_reasons"] = [r for r in hunks["partial_reasons"] if r != "unrepresented_files"]
                        hunks["coverage"] = "partial" if hunks["partial_reasons"] else "complete"
    if len(context_items) > 1 and hunks.get("blocks"):
        _expand_tiny_partial_blocks(hunks, context_items, repo_root, max_hunk_budget)
    ver_c, flag_c = int(vrf["verified_count"]), int(vrf["flagged_count"])
    is_partial_fault = (chunks_failed > 0) or (not all_parsed_json) or (flag_c > 0 and ver_c == 0)
    status = "partial" if is_partial_fault else "ok"
    all_file_labels = sorted({s.split("#", 1)[0] for ch in plan.chunks for s in ch.slices if s})
    single_file = all_file_labels[0] if (len(context_items) == 1 and len(all_file_labels) == 1) else None
    scope_lbl = single_file or f"{len(context_items)} file(s)"
    blk_cnt = len(hunks["blocks"]) + len(diff_blocks)
    clean_mf_sums = [
        cl for s in (batch.get("chunk_summaries") or [])
        if (cl := sanitize_untrusted_label(str(s), max_chars=240)) and cl != "[untrusted directive stripped]"
    ]
    if ver_c > 0 and len(context_items) > 1 and clean_mf_sums:
        joined_sum = " ".join(dict.fromkeys(clean_mf_sums)).strip()
        summary_txt = (joined_sum[:360].rstrip() + "...") if len(joined_sum) > 360 else joined_sum
    else:
        summary_txt = (
            f"Located {ver_c} verified span(s) across {blk_cnt} verbatim block(s) in {scope_lbl} ({hunks['coverage']})."
            if ver_c > 0 else f"No matching spans located in {scope_lbl} across {len(active_chunks)} chunk(s) ({hunks['coverage']})."
        )
    outline_anchors = build_bounded_outline_anchors(
        context_items=context_items, repo_root=repo_root, hunks=hunks,
        raw_input_bytes=plan.raw_input_bytes, has_targets=has_targets, max_hunk_budget=max_hunk_budget,
    )

    resp: dict[str, Any] = {
        "status": status, "mode": "answer", "tier": prof.tier, "model_id": prof.model_id,
        "provenance": "disk_verbatim", "coverage": hunks["coverage"], "summary": summary_txt,
        **({"file": single_file} if single_file else {"files": all_file_labels}), "blocks": hunks["blocks"],
        **({"diff_blocks": diff_blocks} if diff_blocks else {}), **({"items": hunks["items"]} if hunks["items"] else {}),
        **({"outline_anchors": outline_anchors} if outline_anchors else {}),
        **({"overflow_more": hunks["overflow_more"]} if hunks.get("overflow_more") else {}),
        **({"missed_task_terms": hunks["missed_task_terms"]} if hunks["missed_task_terms"] else {}),
        **({"unrepresented_files": hunks["unrepresented_files"]} if hunks.get("unrepresented_files") else {}),
        **({"partial_reasons": hunks["partial_reasons"]} if hunks["partial_reasons"] else {}),
        **({"routed_from": routed_from, "route_reason": route_reason} if routed_from else {}),
        "grounding": {"verified_count": ver_c, "flagged_count": flag_c, "verified_pct": vrf["verified_pct"], "verify_ms": vrf["elapsed_ms"]},
    }
    resp = trim_to_wire_budget(
        resp,
        max_bytes=effective_wire_cap_bytes(resp),
        measure_slim=True,
        envelope_overhead=WIRE_ENVELOPE_RESERVE_BYTES,
    )
    quota = compute_quota_metrics(plan.raw_input_bytes, resp)
    resp["metrics"] = {
        "elapsed_s": elapsed_s, "gpu_elapsed_s": gpu_elapsed_s, "raw_input_bytes": plan.raw_input_bytes,
        "prompt_tokens": batch["prompt_tok"], "completion_tokens": batch["comp_tok"], "chunks": len(active_chunks),
        "chunks_done": batch["chunks_done"], "chunks_failed": chunks_failed,
        **({"chunks_prefiltered": chunks_prefiltered} if chunks_prefiltered else {}),
        **({"slots_used": chunk_workers} if chunk_workers > 1 else {}), **({"deep": True} if deep else {}), **({"async_job": True} if is_async else {}),
        "mode": "answer", "tier": prof.tier, **quota,
    }
    if emit_telemetry:
        record_telemetry_event({
            "tool": "read", "mode": "answer", "status": status, "tier": prof.tier, "model_id": prof.model_id,
            "deep": bool(deep), "elapsed_s": elapsed_s, "gpu_elapsed_s": gpu_elapsed_s, "verified_count": ver_c, "flagged_count": flag_c,
            "coverage": hunks["coverage"], "partial_reasons": hunks["partial_reasons"], "missed_task_terms_count": len(hunks["missed_task_terms"]),
            "route_reason": route_reason, **({"routed_from": routed_from} if routed_from else {}), **({"async_job": True} if is_async else {}),
            "net_tokens_saved": int(quota.get("net_tokens_saved") or 0), "weighted_tokens_saved": int(quota.get("weighted_tokens_saved") or 0),
            "native_baseline_tokens": int(quota.get("native_baseline_tokens") or 0),
        })
    if status == "ok" and chunks_failed == 0 and all_parsed_json:
        _cache_put(cache_key, resp)
    return resp


_TINY_FULL_EXPAND_MAX_BYTES = 1536
_TINY_FULL_EXPAND_MAX_LINES = 40


def _expand_tiny_partial_blocks(
    hunks: dict[str, Any],
    context_items: list[tuple[Path, tuple[int, int] | None]],
    repo_root: Path | None,
    max_hunk_budget: int,
) -> None:
    """In multi-file answer results, expand partial spans of tiny (<=1.5KB, <=40L) unsliced files to full verbatim blocks."""
    blocks = hunks.get("blocks")
    if not isinstance(blocks, list) or not blocks:
        return
    tiny_by_rel: dict[str, Path] = {}
    for fp, sl in context_items:
        if sl is not None:
            continue
        try:
            sz = fp.stat().st_size
        except OSError:
            continue
        if 0 < sz <= _TINY_FULL_EXPAND_MAX_BYTES:
            tiny_by_rel[_rel_label(fp, repo_root)] = fp
    if not tiny_by_rel:
        return

    idxs_by_rel: dict[str, list[int]] = {}
    for i, blk in enumerate(blocks):
        if isinstance(blk, dict):
            bf = str(blk.get("file") or "")
            if bf in tiny_by_rel:
                idxs_by_rel.setdefault(bf, []).append(i)
    if not idxs_by_rel:
        return

    used_b = int(hunks.get("used_bytes") or 0)
    to_drop: set[int] = set()
    for rel, idxs in idxs_by_rel.items():
        tp = tiny_by_rel[rel]
        enc = detect_text_encoding(tp)
        if enc is None:
            continue
        try:
            raw_lines = tp.read_text(encoding=enc, errors="replace").splitlines()
        except OSError:
            continue
        if not raw_lines or len(raw_lines) > _TINY_FULL_EXPAND_MAX_LINES:
            continue
        full_range = f"L1-L{len(raw_lines)}"
        if len(idxs) == 1 and str(blocks[idxs[0]].get("lines") or "") == full_range:
            continue
        full_txt = redact_secrets("\n".join(f"{ln_no}: {ln}" for ln_no, ln in enumerate(raw_lines, start=1)))
        new_b = len(full_txt.encode("utf-8", errors="ignore"))
        old_b = sum(len(str(blocks[i].get("text") or "").encode("utf-8", errors="ignore")) for i in idxs)
        if used_b - old_b + new_b > max_hunk_budget + 800:
            continue
        labels: list[str] = []
        for i in idxs:
            for lb in (blocks[i].get("labels") or []):
                lbs = str(lb)
                if lbs and lbs not in labels:
                    labels.append(lbs)
        blocks[idxs[0]] = {
            "file": rel,
            "lines": full_range,
            "labels": labels[:6] or ["tiny-file:full"],
            "text": full_txt,
        }
        to_drop.update(idxs[1:])
        used_b = max(0, used_b - old_b + new_b)

    if to_drop:
        hunks["blocks"] = [b for i, b in enumerate(blocks) if i not in to_drop]
    hunks["used_bytes"] = used_b


def _run_arch_c_chunks(
    *, prof: Any, plan: Any, task: str, context_items: list[tuple[Path, tuple[int, int] | None]],
    repo_root: Path | None, cache_key: str | None, routed_from: str | None,
    route_reason: str, turn_budget_s: float, is_async: bool, t0: float,
    pre_chunks: list[Any] | None = None, chunks_prefiltered: int = 0,
    mgr: Any = None, gate_wait_s: float = 15.0, has_targets: bool = True,
    eff_slots: int = 1, slot_cap: int | None = None, workers_hint: int | None = None,
    diff_lines_all: list[str] | None = None, emit_telemetry: bool = True, max_hunk_budget: int = 4800,
    deep: bool = False, in_tasks_batch: bool = False,
) -> dict[str, Any]:
    """Execute planned Arch-C chunks (per-chunk GPU slot; multi-slot parallel on M/L; exclusive when deep)."""
    active_chunks = list(pre_chunks) if pre_chunks is not None else list(plan.chunks)

    strat = get_tier_strategy(prof.tier)
    use_parallel = (not deep) and eff_slots >= 2 and len(active_chunks) >= 2
    chunk_workers = min(eff_slots, len(active_chunks)) if use_parallel else 1
    if chunk_workers > 1:
        ch_toks = [int(c.est_tokens) for c in active_chunks]
        chunk_workers = min(chunk_workers, recommended_concurrency_slots(prof, ch_toks, est_out_tokens=250.0, max_tier_slots=eff_slots))
        top_toks = sorted(ch_toks, reverse=True)
        while chunk_workers > 1 and (sum(top_toks[:chunk_workers]) / max(50.0, prof.pp_tok_s)) > 18.0:
            chunk_workers -= 1
        use_parallel = chunk_workers >= 2
    gate_max_slots = 1 if deep else max(1, int(slot_cap if slot_cap is not None else eff_slots))
    req_workers = 1 if deep else max(chunk_workers, int(workers_hint or 1))

    batch = _exec_arch_c_chunk_batch(
        prof=prof, strat=strat, active_chunks=active_chunks, task=task, context_items=context_items,
        route_reason=route_reason, turn_budget_s=turn_budget_s, is_async=is_async, t0=t0,
        mgr=mgr, gate_wait_s=gate_wait_s, use_parallel=use_parallel, chunk_workers=chunk_workers,
        gate_max_slots=gate_max_slots, req_workers=req_workers, emit_telemetry=emit_telemetry, deep=deep,
    )
    def _busy_zero_loss(owner: Any) -> dict[str, Any] | None:
        if deep or routed_from != "auto" or diff_lines_all:
            return None
        fb_m = "sieve" if _is_unsliced_log_batch(context_items) else ("extract" if has_targets else "outline")
        fb_w = max_hunk_budget if (in_tasks_batch or max_hunk_budget < 4800) else None
        fb_r = _execute_0gpu_read(eff_mode=fb_m, task=("" if fb_m == "outline" else task), context_items=context_items, repo_root=repo_root, emit_telemetry=emit_telemetry, max_wire_chars=fb_w)
        if fb_r.get("status") != "ok":
            return None
        return {**fb_r, "routed_from": "auto", "fallback_from": "answer", "route_reason": "gpu_busy_zero_loss_fallback", "busy_owner": owner}

    if "early_resp" in batch:
        er = batch["early_resp"]
        return (zfb if (er.get("status") == "busy" and (zfb := _busy_zero_loss(er.get("owner"))) is not None) else er)

    elapsed_s = round(time.perf_counter() - t0, 4)
    gpu_elapsed_s = round(min(batch["gpu_elapsed_s"], elapsed_s) if use_parallel else batch["gpu_elapsed_s"], 3)
    if batch["chunks_done"] == 0 and batch["chunks_failed"] > 0:
        if batch["busy_owner"] is not None and not batch["had_timeout"]:
            if (zfb := _busy_zero_loss(batch["busy_owner"])) is not None:
                return zfb
            return _make_busy_read_response(prof.tier, batch["busy_owner"])
        st_fail = "timeout" if batch["had_timeout"] else "error"
        if emit_telemetry:
            record_telemetry_event({
                "tool": "read", "mode": "answer", "status": st_fail, "tier": prof.tier,
                "model_id": prof.model_id, "deep": bool(deep), "elapsed_s": elapsed_s, "gpu_elapsed_s": gpu_elapsed_s,
                "route_reason": route_reason, **({"async_job": True} if is_async else {}),
            })
        return {
            "status": st_fail, "mode": "answer", "tier": prof.tier, "model_id": prof.model_id,
            "error": batch["last_err"], "reason": "Local GPU read failed; use 0-GPU mode='extract'|'outline' or read natively.",
        }

    if in_tasks_batch:
        eff_hunk_budget = max_hunk_budget
    else:
        eff_hunk_budget = soft_read_char_budget(
            "answer", len(context_items), raw_input_bytes=plan.raw_input_bytes, base_budget=max_hunk_budget,
        )
    return _assemble_arch_c_response(
        prof=prof, plan=plan, task=task, context_items=context_items, repo_root=repo_root,
        cache_key=cache_key, routed_from=routed_from, route_reason=route_reason, is_async=is_async,
        active_chunks=active_chunks, chunks_prefiltered=chunks_prefiltered, chunk_workers=chunk_workers,
        has_targets=has_targets, diff_lines_all=diff_lines_all, emit_telemetry=emit_telemetry,
        max_hunk_budget=eff_hunk_budget, batch=batch, elapsed_s=elapsed_s, gpu_elapsed_s=gpu_elapsed_s, deep=deep,
    )


def _make_busy_read_response(tier: str, owner: Any) -> dict[str, Any]:
    return {
        "status": "busy", "mode": "answer", "tier": tier, "owner": owner,
        "reason": f"Local GPU gate busy ({owner}); retry shortly or read natively.",
    }


def _validate_read_mode(raw_mode: str, *, sub_idx: int | None = None) -> tuple[str, dict[str, Any] | None]:
    m_norm = raw_mode.strip().lower()
    cap = _READ_MODE_TO_CAP.get(m_norm)
    if cap is None:
        if sub_idx is not None:
            raise ValueError(f"Sub-task #{sub_idx} has unknown mode {m_norm!r}.")
        raise ValueError(f"Unknown mode '{raw_mode}'. Use: auto, answer, outline, extract, sieve, slice.")
    if m_norm not in {"outline", "extract", "sieve", "slice", "auto", "answer"}:
        _, rej = check_allowed(cap, tier="0-GPU")
        return m_norm, rej or {"status": "unsupported", "capability": cap, "reason": f"Read mode '{m_norm}' is not activated."}
    return m_norm, None


def _fallback_to_0gpu_read(
    *, mgr: Any, fb_mode: str, task: str, context_items: list[tuple[Path, tuple[int, int] | None]],
    repo_root: Path | None, route_reason: str, emit_telemetry: bool, async_job: bool,
    extra: dict[str, Any] | None = None, cache_backend_key: str | None = None,
) -> dict[str, Any]:
    fb_key = _read_cache_key(fb_mode, task, context_items, repo_root, backend_key=cache_backend_key) if cache_backend_key else None
    if fb_key and (fb_hit := _cache_get(fb_key)) is not None:
        fb_resp = _stamp_cache_hit(fb_hit)
    else:
        fb_resp = _execute_0gpu_read(eff_mode=fb_mode, task=("" if fb_mode == "outline" else task), context_items=context_items, repo_root=repo_root, emit_telemetry=emit_telemetry)
        fb_resp.update({"routed_from": "auto", "fallback_from": "answer", "route_reason": route_reason, **(extra or {})})
        if fb_key and fb_resp.get("status") == "ok":
            _cache_put(fb_key, fb_resp)
    return {**mgr.register_instant_job("read", fb_resp), "mode": fb_mode, "routed_from": "auto", "fallback_from": "answer"} if async_job else fb_resp


def _execute_arch_c_read(
    *, task: str, context_items: list[tuple[Path, tuple[int, int] | None]], repo_root: Path | None,
    api_url: str | None, routed_from: str | None, route_reason: str, async_job: bool = False,
    include_git_diff: bool = False, pre_prof: Any = None, max_gpu_slots: int | None = None,
    slot_cap: int | None = None, workers_hint: int | None = None, multi_slot_hint: bool = False,
    emit_telemetry: bool = True, is_async_context: bool = False, max_hunk_budget: int = 4800,
    deep: bool = False, in_tasks_batch: bool = False,
) -> dict[str, Any]:
    """Arch-C Span-Locator Read (single-file, multi-file/git-diff, and Tier L exclusive deep)."""
    t0 = time.perf_counter()
    if include_git_diff and repo_root is None:
        raise SafetyFirewallError("[MISSING_REPO] `repo` is required when `include_git_diff=True`.")

    mgr = get_sprint_manager()
    prof = pre_prof if pre_prof is not None else discover_backend(api_url=api_url)
    eff_tier = prof.tier if prof.state == "ONLINE_READY" else "0-GPU"
    if prof.state != "ONLINE_READY" or prof.vram_regime == "degraded_offload":
        if routed_from == "auto" and not include_git_diff and not deep:
            fb_reason = "fallback_degraded_offload" if (prof.state == "ONLINE_READY" and prof.vram_regime == "degraded_offload") else f"fallback_backend_{prof.state.lower()}"
            fb_extra: dict[str, Any] = {"backend_state": prof.state, "vram_regime": prof.vram_regime}
            if fb_reason == "fallback_degraded_offload":
                fb_extra["warning"] = prof.vram_warning or (
                    f"Local GPU backend degraded ({prof.pp_tok_s:.0f} pp / {prof.tg_tok_s:.1f} tg tok/s); "
                    "fell back to 0-GPU. Check runtime build version, GPU device selection, or partial VRAM offload."
                )
            return _fallback_to_0gpu_read(
                mgr=mgr, fb_mode=_pick_0gpu_fallback_mode(task, context_items), task=task,
                context_items=context_items, repo_root=repo_root, route_reason=fb_reason,
                emit_telemetry=emit_telemetry, async_job=async_job, extra=fb_extra,
                cache_backend_key=f"{prof.state}:{prof.vram_regime}:0-GPU",
            )
        cap_fail = "deep" if deep else ("read.git_diff" if include_git_diff else "read.answer")
        _, rej = check_allowed(cap_fail, tier=eff_tier, vram_regime=prof.vram_regime)
        return {**(rej or {"status": "handoff_to_cloud", "capability": cap_fail}), "mode": "answer", "backend_state": prof.state, "vram_regime": prof.vram_regime}

    ok_ans, rej_ans = check_allowed("read.answer", tier=prof.tier, vram_regime=prof.vram_regime)
    if not ok_ans:
        return rej_ans  # type: ignore[return-value]
    if deep:
        ok_d, rej_d = check_allowed("deep", tier=prof.tier, vram_regime=prof.vram_regime)
        if not ok_d:
            return rej_d  # type: ignore[return-value]
    if async_job:
        ok_as, rej_as = check_allowed("read.async", tier=prof.tier, vram_regime=prof.vram_regime)
        if not ok_as:
            return rej_as  # type: ignore[return-value]
    if include_git_diff:
        ok_gd, rej_gd = check_allowed("read.git_diff", tier=prof.tier, vram_regime=prof.vram_regime)
        if not ok_gd:
            return rej_gd  # type: ignore[return-value]
    spec = get_tier_profile(prof.tier)
    if routed_from == "auto" and not include_git_diff and not deep and _is_unsliced_log_batch(context_items) and prof.tier not in MEDIUM_PLUS_TIERS:
        return _fallback_to_0gpu_read(
            mgr=mgr, fb_mode="sieve", task=task, context_items=context_items, repo_root=repo_root,
            route_reason=f"fallback_tier_{spec.tier.lower()}_log_sieve", emit_telemetry=emit_telemetry,
            async_job=async_job, extra={"tier_attempted": spec.tier},
        )
    if len(context_items) > 1:
        ok_mf, rej_mf = check_allowed("read.multi_file_gpu", tier=prof.tier, vram_regime=prof.vram_regime)
        if not ok_mf:
            if routed_from == "auto" and not include_git_diff and spec.multi_file_auto_fallback:
                return _fallback_to_0gpu_read(
                    mgr=mgr, fb_mode=("sieve" if _is_unsliced_log_batch(context_items) else "extract"),
                    task=task, context_items=context_items, repo_root=repo_root,
                    route_reason=f"fallback_tier_{spec.tier.lower()}_multi_file", emit_telemetry=emit_telemetry,
                    async_job=async_job, extra={"tier_attempted": spec.tier},
                )
            return rej_mf  # type: ignore[return-value]
    diff_txt = ""
    diff_sha = ""
    diff_lines_all: list[str] = []
    if include_git_diff and repo_root is not None:
        diff_cap_b = spec.review_diff_bytes or 163_840
        diff_txt = capture_git_diff(repo_root, tier=prof.tier, max_bytes=diff_cap_b, paths=[p for p, _ in context_items])
        if "\n... [diff truncated at " in diff_txt:
            return {
                "status": "handoff_to_cloud", "mode": "answer", "tier": prof.tier,
                "capability": "read.git_diff", "tier_diff_cap": diff_cap_b,
                "reason": f"Git diff exceeded Tier {prof.tier} limit ({diff_cap_b:,} B) and was truncated; narrow `files` or inspect natively.",
            }
        if diff_txt.strip():
            diff_sha = hashlib.sha256(diff_txt.encode("utf-8", errors="ignore")).hexdigest()[:16]
            for _rel, d_lns, _db in format_diff_with_real_lines(diff_txt):
                diff_lines_all.extend(d_lns)

    bkey = f"ONLINE:{prof.tier}:{prof.model_id}:{prof.context_length}"
    base_m = "answer:deep" if deep else "answer"
    cache_key = _read_cache_key((base_m if max_hunk_budget == 4800 else f"{base_m}:{max_hunk_budget}"), task, context_items, repo_root, include_git_diff=include_git_diff, diff_sha=diff_sha, backend_key=bkey)
    if (cached := _cache_get(cache_key)) is not None:
        _stamp_cache_hit(cached, routed_from=routed_from, route_reason=route_reason)
        if async_job:
            return {**mgr.register_instant_job("read", cached), "mode": "answer", "cached": True}
        return cached

    # Plan from declarative TIER_PROFILES, micro-prefilter + repack BEFORE tier caps.
    raw_cap = spec.max_raw_chunks or 32
    eff_slots = 1 if deep else (max(1, min(max_gpu_slots, spec.max_slots or 1)) if max_gpu_slots is not None else tier_effective_slots(prof, spec.max_slots))
    plan_max_out = _read_max_out(spec, deep)
    plan = build_execution_plan(
        prof, prompt=task, context_items=context_items, repo_root=repo_root,
        include_git_diff=include_git_diff, precomputed_diff=(diff_txt if include_git_diff else None),
        multi_slot=(False if deep else (multi_slot_hint or eff_slots > 1)),
        deep=bool(deep), is_async=bool(async_job or is_async_context), max_output_tokens=plan_max_out, max_chunks=raw_cap,
    )
    if not plan.allowed:
        return {
            "status": "handoff_to_cloud", "mode": "answer", "tier": prof.tier,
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
    if eff_slots >= 2 and not multi_slot_hint and chunks_prefiltered == 0 and len(active_chunks) >= 3 and prof.safe_chunk_tokens == 0:
        top2 = sorted((int(c.est_tokens) for c in active_chunks), reverse=True)[:2]
        if (sum(top2) / max(50.0, prof.pp_tok_s)) > 18.0:
            ser_plan = build_execution_plan(
                prof, prompt=task, context_items=context_items, repo_root=repo_root,
                include_git_diff=include_git_diff, precomputed_diff=(diff_txt if include_git_diff else None),
                multi_slot=True, concurrent_chunks=False, deep=False, is_async=bool(async_job or is_async_context),
                max_output_tokens=(spec.arch_c_max_out or ARCH_C_MAX_OUTPUT_TOKENS), max_chunks=raw_cap,
            )
            if ser_plan.allowed and 0 < len(ser_plan.chunks) < len(active_chunks):
                plan, active_chunks = ser_plan, list(ser_plan.chunks)
    if deep:
        deep_in_cap = _effective_deep_input_cap(prof, spec)
        deep_tot_tok = sum(int(c.est_tokens) for c in active_chunks)
        if len(active_chunks) > 1 or deep_tot_tok > deep_in_cap:
            return {
                "status": "handoff_to_cloud", "mode": "answer", "tier": prof.tier,
                "capability": "deep", "est_input_tokens": deep_tot_tok, "max_input_tokens": deep_in_cap,
                "chunks_needed": len(active_chunks),
                "reason": f"Deep read payload ({deep_tot_tok:,} tok, {len(active_chunks)} chunk(s)) exceeds Tier {prof.tier} deep input ceiling ({deep_in_cap:,} tok) to prevent reasoning output starvation; narrow `files` or pass #L slices.",
            }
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
        fb_reason = f"fallback_tier_{spec.tier.lower()}_eta_cap" if eta_exceeded else f"fallback_tier_{spec.tier.lower()}_chunk_cap"
        # Zero-Turn-Loss mode='auto' fallback -> 0-GPU extract (targeted) or outline (untargeted) in ~2.5 ms!
        if routed_from == "auto" and not include_git_diff:
            return _fallback_to_0gpu_read(
                mgr=mgr, fb_mode=("sieve" if _is_unsliced_log_batch(context_items) else ("extract" if has_targets else "outline")), task=task,
                context_items=context_items, repo_root=repo_root, route_reason=fb_reason,
                emit_telemetry=emit_telemetry, async_job=async_job,
                extra={"tier_attempted": spec.tier, "chunks_needed": len(active_chunks), "max_chunks": max_ch_post},
                cache_backend_key=f"{bkey}:{fb_reason}:0-GPU",
            )
        reason_txt = (
            f"Tier {spec.tier} predicted GPU ETA ({est_post_s:.1f}s) exceeds {eta_limit_s:.0f}s bound across {len(active_chunks)} chunks."
            if eta_exceeded
            else f"Payload requires {len(active_chunks)} post-prefilter chunk(s) (Tier {spec.tier} cap={max_ch_post}; raw={len(plan.chunks)}). Narrow `files`, pass #L slices, or use mode='auto'|'extract'."
        )
        return {
            "status": "handoff_to_cloud", "mode": "answer", "tier": prof.tier,
            "reason": reason_txt, "chunks_needed": len(active_chunks), "max_chunks": max_ch_post,
            **({"chunks_prefiltered": chunks_prefiltered} if chunks_prefiltered else {}),
        }

    if (not async_job) and (not is_async_context) and routed_from == "auto" and (not include_git_diff) and has_targets and mgr.open_slots(slot_cap or eff_slots) == 0:
        fp_w = max_hunk_budget if (in_tasks_batch or multi_slot_hint or max_hunk_budget < 4800) else None
        fp_resp = _execute_0gpu_read(eff_mode="extract", task=task, context_items=context_items, repo_root=repo_root, emit_telemetry=emit_telemetry, max_wire_chars=fp_w)
        if fp_resp.get("status") == "ok" and fp_resp.get("blocks"):
            return {**fp_resp, "routed_from": "auto", "fallback_from": "answer", "route_reason": "gpu_busy_0gpu_fastpath", "tier_attempted": spec.tier}

    # Inference-unit (per-chunk) GPU slot + adaptive 1-chunk sync floor + lifecycle job tracking.
    gate_wait_s = _estimate_gate_wait_s(prof, max((c.est_tokens for c in active_chunks), default=2000), out_tokens=350.0)
    ch_kw: dict[str, Any] = {
        "prof": prof, "plan": plan, "task": task, "context_items": context_items, "repo_root": repo_root,
        "cache_key": cache_key, "routed_from": routed_from, "route_reason": route_reason,
        "pre_chunks": active_chunks, "chunks_prefiltered": chunks_prefiltered,
        "mgr": mgr, "gate_wait_s": gate_wait_s, "has_targets": has_targets,
        "eff_slots": eff_slots, "slot_cap": slot_cap, "workers_hint": workers_hint,
        "diff_lines_all": (diff_lines_all or None), "emit_telemetry": emit_telemetry, "max_hunk_budget": max_hunk_budget,
        "deep": bool(deep), "in_tasks_batch": bool(multi_slot_hint or in_tasks_batch),
    }
    async_budget_s = (
        max(ASYNC_JOB_BUDGET_S, float(getattr(spec, "deep_async_budget_s", 0.0) or 0.0))
        if deep
        else ASYNC_JOB_BUDGET_S
    )
    if async_job:
        sub = mgr.submit_gpu_managed(
            "read[deep]" if deep else "read",
            lambda: _run_arch_c_chunks(**ch_kw, turn_budget_s=async_budget_s, is_async=True, t0=time.perf_counter()),
            max_slots=(1 if deep else eff_slots),
        )
        return {**sub, "mode": "answer", "tier": prof.tier, **({"deep": True} if deep else {}), **({"routed_from": routed_from} if routed_from else {})}

    if is_async_context:
        return _run_arch_c_chunks(**ch_kw, turn_budget_s=async_budget_s, is_async=True, t0=t0)

    with mgr.track_gpu_job():
        return _run_arch_c_chunks(**ch_kw, turn_budget_s=SYNC_TURN_BUDGET_S, is_async=False, t0=t0)


_MAX_TASKS_BATCH = 8


def _run_read_tasks_fanout(
    *, tasks: list[dict[str, Any]], default_repo: str | None, async_job: bool, api_url: str | None,
    gpu_allowed: bool = True,
) -> dict[str, Any]:
    """Tier M/L parallel sub-task fan-out (`<=eff_slots` sync GPU tasks, `<=8` async; 0-GPU tasks consume 0 slots)."""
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
            raise ValueError(f"Sub-task #{idx} cannot set deep=True inside parallel `tasks`; call apprentice_read(deep=True, async_job=True) directly.")
        sub_mode, rej_m = _validate_read_mode(str(raw_t.get("mode") or "auto"), sub_idx=idx)
        if rej_m is not None:
            return rej_m
        sub_task = str(raw_t.get("task") or "")
        sub_files = raw_t.get("files")
        sub_repo = str(raw_t.get("repo") or default_repo or "").strip() or None
        sub_diff = bool(raw_t.get("include_git_diff", False))
        sub_repo_root = _resolve_repo(sub_repo, sub_files)
        try:
            sub_exp = expand_read_specs(sub_files or [], repo_root=sub_repo_root)
            sub_ctx = sub_exp["context_items"]
        except SafetyFirewallError as exc:
            if len(tasks) >= 2 and "[MISSING_FILE]" in str(exc):
                prepared.append({"idx": idx, "eff_mode": "error", "error": str(exc)[:240], "context_items": [], "expansion": None})
                continue
            raise
        sub_was_exp = bool(sub_exp["was_expanded"])
        if not sub_ctx and not sub_was_exp:
            raise ValueError(f"Sub-task #{idx} requires at least one existing file in `files`.")
        eff_m, r_from, r_reason = sub_mode, None, f"explicit:{sub_mode}"
        if sub_mode == "auto":
            r_from = "auto"
            if sub_was_exp and not sub_diff:
                eff_m, r_reason = _resolve_dir_glob_auto_route(sub_ctx, task=sub_task, roots=sub_exp.get("roots"))
            else:
                eff_m, r_reason = _resolve_auto_route(sub_ctx, task=sub_task, include_git_diff=sub_diff)
                if eff_m == "answer" and not gpu_allowed and not sub_diff:
                    eff_m = _pick_0gpu_fallback_mode(sub_task, sub_ctx)
                    r_reason = "in:0gpu_mode"
                    if eff_m == "outline":
                        sub_task = ""
        if sub_was_exp and not sub_ctx and eff_m == "answer":
            eff_m, r_reason = "outline", "in:dir_glob_empty"
        prepared.append({
            "idx": idx, "task": sub_task, "mode": sub_mode, "eff_mode": eff_m,
            "routed_from": r_from, "route_reason": r_reason, "repo_root": sub_repo_root,
            "context_items": sub_ctx, "include_git_diff": sub_diff,
            "expansion": sub_exp if sub_was_exp else None,
        })

    mgr = get_sprint_manager()
    gpu_indices = [p["idx"] for p in prepared if p["eff_mode"] == "answer"]
    prof: Any = None
    if gpu_indices:
        if not gpu_allowed:
            return _gpu_gate_handoff("read.tasks", mode="tasks")
        prof = discover_backend(api_url=api_url)
        eff_tier = prof.tier if prof.state == "ONLINE_READY" else "0-GPU"
        ok_tk, rej_tk = check_allowed("read.tasks", tier=eff_tier, vram_regime=prof.vram_regime)
        if not ok_tk:
            return {**(rej_tk or {"status": "handoff_to_cloud", "capability": "read.tasks"}), "mode": "tasks", "backend_state": prof.state, "vram_regime": prof.vram_regime}
        spec = get_tier_profile(prof.tier)
        eff_slots = tier_effective_slots(prof, spec.max_slots)
        max_sync_tasks = max(eff_slots, int(getattr(spec, "tasks_sync_min_batch", 0) or 0))
        if not async_job and len(gpu_indices) > max_sync_tasks:
            return {
                "status": "handoff_to_cloud", "capability": "read.tasks", "mode": "tasks", "tier": prof.tier,
                "gpu_tasks": len(gpu_indices), "max_sync_slots": max_sync_tasks,
                "reason": f"Sync tasks=[...] accepts <={max_sync_tasks} GPU sub-task(s) on Tier {prof.tier} (got {len(gpu_indices)}); split batch or pass async_job=True.",
            }
        tot_gpu_b = sum(
            (p_f.stat().st_size if sl is None else min(p_f.stat().st_size, max(0, sl[1] - sl[0] + 1) * 80))
            for gi in gpu_indices for p_f, sl in prepared[gi]["context_items"] if p_f.is_file()
        )
        sync_budget = evaluate_sync_tasks_budget(
            prof, total_bytes=tot_gpu_b, n_gpu_tasks=len(gpu_indices), sync_turn_budget_s=SYNC_TURN_BUDGET_S,
        )
        tasks_sync_cap = int(sync_budget["effective_byte_cap"])
        tasks_wire_cap = int(spec.tasks_wire_budget or 14_000)
        if not async_job and len(gpu_indices) >= 2 and not sync_budget["allowed_sync"]:
            return {
                "status": "handoff_to_cloud", "capability": "read.tasks", "mode": "tasks", "tier": prof.tier,
                "gpu_tasks": len(gpu_indices), "raw_input_bytes": tot_gpu_b,
                "pred_eta_s": sync_budget["pred_eta_s"], "eta_limit_s": sync_budget["eta_limit_s"],
                "effective_byte_cap": tasks_sync_cap,
                "reason": str(sync_budget["reason"] or ""),
            }
        batch_tier, batch_model = prof.tier, prof.model_id
    else:
        eff_slots, batch_tier, batch_model = 0, "0-GPU", "0-gpu-python"
        tasks_sync_cap, tasks_wire_cap = 80_000, 14_000

    def _run_batch(run_t0: float, *, as_async: bool) -> dict[str, Any]:
        results: list[dict[str, Any] | None] = [{"status": "error", "mode": "error", "tier": "0-GPU", "error": p["error"]} if p["eff_mode"] == "error" else None for p in prepared]
        cpu_jobs = [p for p in prepared if p["eff_mode"] not in {"answer", "error"}]
        gpu_jobs = [p for p in prepared if p["eff_mode"] == "answer"]
        per_wire = max(1800, tasks_wire_cap // len(prepared)) if len(prepared) > 1 else None
        gpu_wire = max(2400, tasks_wire_cap // len(gpu_jobs)) if len(gpu_jobs) > 1 else (4800 if len(prepared) > 1 else None)

        def _exec_cpu(item: dict[str, Any]) -> dict[str, Any]:
            try:
                sub_exp = item.get("expansion")
                mode_tag = (
                    _dirglob_cache_tag(item["eff_mode"], sub_exp, per_wire=per_wire)
                    if sub_exp
                    else f"{item['eff_mode']}:{per_wire or 0}"
                )
                ck = _read_cache_key(mode_tag, item["task"], item["context_items"], item["repo_root"], backend_key="0-GPU")
                if (hit := _cache_get(ck)) is not None:
                    return _maybe_stamp_0gpu_fallback(_stamp_cache_hit(hit, routed_from=item["routed_from"], route_reason=item["route_reason"]), eff_mode=item["eff_mode"], route_reason=item["route_reason"])
                r0 = _execute_0gpu_read(
                    eff_mode=item["eff_mode"], task=item["task"], context_items=item["context_items"],
                    repo_root=item["repo_root"], emit_telemetry=False, max_wire_chars=per_wire,
                    expansion=sub_exp,
                )
                if item["routed_from"]:
                    r0["routed_from"], r0["route_reason"] = item["routed_from"], item["route_reason"]
                if r0.get("status") == "ok":
                    _cache_put(ck, r0)
                return _maybe_stamp_0gpu_fallback(r0, eff_mode=item["eff_mode"], route_reason=item["route_reason"])
            except Exception as exc:
                return {"status": "error", "mode": item["eff_mode"], "tier": "0-GPU", "error": redact_extended_secrets(str(exc))[:240]}

        if gpu_jobs and prof is not None:
            bpt_est = max(2.2, float(getattr(prof, "bytes_per_token", 3.1) or 3.1))
            gpu_tok_list = [
                max(512, int(sum((pf.stat().st_size if pf.is_file() else 0) for pf, _ in it["context_items"]) / bpt_est))
                for it in gpu_jobs
            ]
            gpu_workers = max(1, recommended_concurrency_slots(prof, gpu_tok_list, est_out_tokens=220.0, max_tier_slots=eff_slots))
        else:
            gpu_workers = max(1, min(eff_slots, len(gpu_jobs))) if gpu_jobs else 0
        per_task_chunk_slots = 1 if len(gpu_jobs) > 1 else eff_slots

        def _exec_gpu(item: dict[str, Any]) -> dict[str, Any]:
            try:
                return _execute_arch_c_read(
                    task=item["task"], context_items=item["context_items"], repo_root=item["repo_root"],
                    api_url=api_url, routed_from=item["routed_from"], route_reason=item["route_reason"],
                    async_job=False, include_git_diff=item["include_git_diff"], pre_prof=prof,
                    max_gpu_slots=per_task_chunk_slots, slot_cap=eff_slots, workers_hint=gpu_workers,
                    multi_slot_hint=(gpu_workers > 1), emit_telemetry=False, is_async_context=as_async,
                    max_hunk_budget=gpu_wire or 4800, in_tasks_batch=(len(prepared) > 1),
                )
            except Exception as exc:
                return {"status": "error", "mode": "answer", "tier": batch_tier, "error": redact_extended_secrets(str(exc))[:240]}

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
                        lpt_jobs = sorted(gpu_jobs, key=lambda it: -sum((pf.stat().st_size if pf.is_file() else 0) for pf, _ in it["context_items"]))
                        with ThreadPoolExecutor(max_workers=gpu_workers, thread_name_prefix="apprentice-gpu-t") as gpool:
                            for item, r_gpu in zip(lpt_jobs, gpool.map(_exec_gpu, lpt_jobs)):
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
            "status": agg_st, "mode": "tasks", "tier": batch_tier, "model_id": batch_model,
            "task_count": len(final_res), "ok_count": ok_cnt, "failed_count": fail_cnt,
            "results": final_res,
            "grounding": {"verified_count": ver_c, "flagged_count": flag_c, "verified_pct": round(100.0 * ver_c / (ver_c + flag_c), 1) if (ver_c + flag_c) > 0 else None},
        }
        out_resp = trim_to_wire_budget(
            out_resp,
            max_bytes=effective_wire_cap_bytes(out_resp),
            measure_slim=True,
            envelope_overhead=WIRE_ENVELOPE_RESERVE_BYTES,
        )
        quota = compute_quota_metrics(raw_b, out_resp)
        out_resp["metrics"] = {
            "elapsed_s": elapsed_s, "gpu_elapsed_s": min(wall_gpu_s, elapsed_s),
            "slots_used": gpu_workers, "raw_input_bytes": raw_b, "mode": "tasks", "tier": batch_tier,
            **({"async_job": True} if as_async else {}), **quota,
        }
        record_telemetry_event({
            "tool": "read", "mode": "tasks", "status": agg_st, "tier": batch_tier,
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
            return {**mgr.register_instant_job("read[tasks]", done_cpu), "mode": "tasks", "tier": batch_tier, "task_count": len(prepared)}
        sub = mgr.submit_gpu_managed("read[tasks]", lambda: _run_batch(time.perf_counter(), as_async=True), max_slots=eff_slots)
        stall_hint = {"raw_input_bytes": tot_gpu_b, "hint": f"Large unsliced GPU batch ({tot_gpu_b:,} B > {tasks_sync_cap // 1000}KB) may exceed 60s collect(); prefer 0-GPU extract/outline + #L slices."} if tot_gpu_b > tasks_sync_cap else {}
        return {**sub, "mode": "tasks", "tier": batch_tier, "task_count": len(prepared), **stall_hint}

    return _run_batch(t0, as_async=False)


def run_read(
    *, task: str = "", mode: str = "auto", tasks: list[dict[str, Any]] | None = None,
    files: list[str] | None = None, repo: str | None = None, include_git_diff: bool = False,
    deep: bool = False, async_job: bool = False, api_url: str | None = None, gpu_allowed: bool | None = None,
) -> dict[str, Any]:
    """Unified file reader: 0-GPU extract/outline/sieve/slice, Arch-C grounded GPU read, multi-slot tasks, and Tier L exclusive deep."""
    if deep and not async_job:
        return _reject_sync_deep("apprentice_read")
    if deep and tasks is not None:
        return {
            "status": "invalid_request", "capability": "deep",
            "reason": "deep=True runs exclusive 1-slot reasoning and cannot be combined with parallel `tasks`; pass a focused single read with deep=True, async_job=True.",
        }

    eff_gpu_ok = is_session_gpu_allowed(get_sprint_manager().session_id, via_mcp=False) if gpu_allowed is None else bool(gpu_allowed)
    if tasks is not None:
        return _run_read_tasks_fanout(tasks=tasks, default_repo=repo, async_job=async_job, api_url=api_url, gpu_allowed=eff_gpu_ok)

    m_norm, rej_m = _validate_read_mode(mode or "auto")
    if rej_m is not None:
        return rej_m
    if deep and m_norm not in {"auto", "answer"}:
        return {
            "status": "invalid_request", "capability": "deep", "mode": m_norm,
            "reason": f"deep=True is only supported for GPU reasoning modes ('auto' or 'answer'), not 0-GPU mode='{m_norm}'.",
        }

    repo_root = _resolve_repo(repo, files)
    exp = expand_read_specs(files or [], repo_root=repo_root)
    context_items = exp["context_items"]
    was_expanded = bool(exp["was_expanded"])
    if not context_items and not was_expanded:
        raise ValueError("apprentice_read requires at least one existing file in `files`.")

    eff_mode, routed_from, route_reason = m_norm, None, f"explicit:{m_norm}"
    if m_norm == "auto":
        routed_from = "auto"
        if was_expanded and not context_items:
            eff_mode, route_reason = "outline", "in:dir_glob_empty"
        elif was_expanded and not include_git_diff and not deep:
            eff_mode, route_reason = _resolve_dir_glob_auto_route(context_items, task=task, roots=exp.get("roots"))
        else:
            eff_mode, route_reason = _resolve_auto_route(context_items, task=task, include_git_diff=include_git_diff)
            if deep and eff_mode != "answer":
                eff_mode, route_reason = "answer", "explicit:deep"

    if was_expanded and not context_items and eff_mode == "answer":
        eff_mode, route_reason = "outline", "in:dir_glob_empty"

    if eff_mode == "answer" and not eff_gpu_ok:
        if routed_from == "auto" and not include_git_diff and not deep:
            eff_mode = _pick_0gpu_fallback_mode(task, context_items)
            route_reason = "in:0gpu_mode"
            if eff_mode == "outline":
                task = ""
        else:
            return _gpu_gate_handoff("deep" if deep else ("read.git_diff" if include_git_diff else "read.answer"), mode="answer")

    if eff_mode == "answer":
        return _execute_arch_c_read(
            task=task, context_items=context_items, repo_root=repo_root,
            api_url=api_url, routed_from=routed_from, route_reason=route_reason,
            async_job=async_job, include_git_diff=include_git_diff, deep=deep,
        )

    cache_mode_tag = _dirglob_cache_tag(eff_mode, exp) if was_expanded else eff_mode
    cache_key = _read_cache_key(cache_mode_tag, task, context_items, repo_root, backend_key="0-GPU")
    if (cached := _cache_get(cache_key)) is not None:
        _stamp_cache_hit(cached, routed_from=routed_from, route_reason=route_reason)
        cached = _maybe_stamp_0gpu_fallback(cached, eff_mode=eff_mode, route_reason=route_reason)
        if async_job:
            return {**get_sprint_manager().register_instant_job("read", cached), "mode": eff_mode, "cached": True}
        return cached
    resp = _execute_0gpu_read(
        eff_mode=eff_mode, task=task, context_items=context_items, repo_root=repo_root,
        expansion=(exp if was_expanded else None),
    )
    if routed_from:
        resp["routed_from"] = routed_from
        resp["route_reason"] = route_reason
    if resp.get("status") == "ok":
        _cache_put(cache_key, resp)
    resp = _maybe_stamp_0gpu_fallback(resp, eff_mode=eff_mode, route_reason=route_reason)
    if async_job:
        return {**get_sprint_manager().register_instant_job("read", resp), "mode": eff_mode, **({"routed_from": routed_from} if routed_from else {})}
    return resp


def run_draft(
    *, target_file: str = "", prompt: str = "", context_files: list[str] | None = None,
    repo: str | None = None, staging_dir: str | None = None, smoke_cmd: list[str] | str | None = None,
    async_job: bool = False, apply_on_ok: bool = True, api_url: str | None = None, gpu_allowed: bool | None = None,
) -> dict[str, Any]:
    """Tier M/L bounded file-grounded draft engine."""
    t0 = time.perf_counter()
    repo_root = _resolve_repo(repo, context_files)
    validated = validate_draft_inputs(
        target_file=target_file, prompt=prompt, context_files=context_files,
        repo_root=repo_root, staging_dir=staging_dir,
    )
    eff_gpu_ok = is_session_gpu_allowed(get_sprint_manager().session_id, via_mcp=False) if gpu_allowed is None else bool(gpu_allowed)
    if not eff_gpu_ok:
        return _gpu_gate_handoff("draft.bounded")
    prof = discover_backend(api_url=api_url)
    eff_tier = prof.tier if prof.state == "ONLINE_READY" else "0-GPU"
    ok_dr, rej_dr = check_allowed("draft.bounded", tier=eff_tier, vram_regime=prof.vram_regime)
    if not ok_dr:
        out_rej = dict(rej_dr or {"status": "handoff_to_cloud", "capability": "draft.bounded"})
        if prof.state != "ONLINE_READY" or prof.vram_regime == "degraded_offload":
            out_rej.update({"backend_state": prof.state, "vram_regime": prof.vram_regime})
        return out_rej

    prepared, reject = prepare_draft_request(prof=prof, validated=validated)
    if reject is not None or prepared is None:
        return dict(reject or {"status": "handoff_to_cloud"})

    mgr = get_sprint_manager()
    dr_kw: dict[str, Any] = {
        "prof": prof, "prepared": prepared, "smoke_cmd": smoke_cmd,
        "apply_on_ok": bool(apply_on_ok), "chat_fn": chat_completion, "mgr": mgr,
    }
    if async_job:
        sub = mgr.submit_gpu_managed(
            "draft",
            lambda: execute_bounded_draft(**dr_kw, is_async=True, turn_budget_s=ASYNC_JOB_BUDGET_S, t0=time.perf_counter()),
            max_slots=prepared["eff_slots"],
        )
        return {**sub, "tier": prof.tier, "target_file": prepared["target_file"]}
    with mgr.track_gpu_job():
        return execute_bounded_draft(**dr_kw, is_async=False, turn_budget_s=SYNC_TURN_BUDGET_S, t0=t0)



def run_review(
    *, repo: str, files: list[str] | None = None, include_git_diff: bool = True, focus: str = "",
    deep: bool = False, async_job: bool = False, api_url: str | None = None,
    gpu_allowed: bool | None = None,
) -> dict[str, Any]:
    """0-GPU CPU verification + hardened 1-file & multi-file diff GPU critic & CPU/GPU async jobs."""
    return _execute_review(
        repo=repo, files=files, include_git_diff=include_git_diff, focus=focus,
        deep=deep, async_job=async_job, api_url=api_url, gpu_allowed=gpu_allowed,
        sync_turn_budget_s=SYNC_TURN_BUDGET_S,
        resolve_repo_fn=_resolve_repo,
        finalize_0gpu_fn=_finalize_0gpu_response,
        gpu_gate_handoff_fn=_gpu_gate_handoff,
        reject_sync_deep_fn=_reject_sync_deep,
        effective_deep_input_cap_fn=_effective_deep_input_cap,
        estimate_gate_wait_fn=_estimate_gate_wait_s,
        discover_backend_fn=discover_backend,
        chat_fn=chat_completion,
        capture_diff_fn=capture_git_diff,
        build_plan_fn=build_execution_plan,
        get_sprint_manager_fn=get_sprint_manager,
        run_test_distiller_fn=run_test_distiller,
    )


def run_runtime(
    *, action: str = "status", job_ids: list[str] | None = None, wait_seconds: float = 60.0,
    profile_name: str = "", user_confirmed: bool = False, api_url: str | None = None, session_id: str | None = None,
) -> dict[str, Any]:
    """Engage/disengage session, return inline tier contract, query status, calibrate, or run lifecycle."""
    return _execute_runtime(
        action=action, job_ids=job_ids, wait_seconds=wait_seconds,
        profile_name=profile_name, user_confirmed=user_confirmed, api_url=api_url, session_id=session_id,
        discover_backend_fn=discover_backend,
        calibrate_profile_fn=calibrate_profile,
        get_sprint_manager_fn=get_sprint_manager,
        validate_lifecycle_fn=validate_lifecycle_request,
        run_lifecycle_fn=run_lifecycle_action,
    )
