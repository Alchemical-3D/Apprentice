"""Wave-gated core orchestration for Apprentice (Waves 0-4: 0-GPU, Arch-C read, diff critic, bounded draft, Tier L deep & runtime)."""
from __future__ import annotations

import hashlib, json, os, threading, time
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path
from typing import Any

from ._text_safety import cap_utf8_bytes, redact_extended_secrets
from .backends import calibrate_profile, chat_completion, discover_backend, record_profile_timeout, run_lifecycle_action, tier_effective_slots, validate_lifecycle_request
from .capabilities import CAPABILITY_MATRIX, MIN_READ_FLOOR_BYTES, TIER_PROFILES, active_runtime_actions, build_inline_contract, check_allowed, get_active_wave, get_tier_profile, get_tier_strategy, is_wave_enabled, wave0_profile_dict
from .draft_engine import execute_bounded_draft, prepare_draft_request, validate_draft_inputs
from .extractors import (
    AST_OUTLINE_SUFFIXES,
    LOG_EXTENSIONS,
    MAX_DIR_EXTRACT_WIRE_BYTES,
    MAX_DIR_OUTLINE_WIRE_BYTES,
    MAX_FILE_READ_BYTES,
    _DIR_STRUCTURAL_STOP,
    _MARKER_QUERY_RE,
    _extract_query_terms,
    _rel_label,
    _sanitize_dir_text,
    build_code_outline,
    build_directory_outline,
    extract_from_expanded_files,
    extract_from_file,
    scan_markers,
    sieve_log_text,
    slice_files,
)
from .grounding import (
    WIRE_ENVELOPE_CAP_BYTES,
    WIRE_ENVELOPE_RESERVE_BYTES,
    _extract_recall_terms,
    build_verbatim_hunks,
    compute_quota_metrics,
    parse_structured_response,
    redact_secrets,
    trim_to_wire_budget,
    verify_grounded_items,
)
from .planner import _git_porcelain_lines, build_execution_plan, capture_git_diff, compute_effective_chunk_cap, discover_changed_files, format_diff_with_real_lines
from .read_pipeline import (
    _build_chunk_target_hint,
    _is_stray_unit_prose_query,
    _micro_prefilter_and_repack,
    build_bounded_outline_anchors,
)
from .review_compound import MAX_COMPOUND_DIFF_PREVIEW_CHARS, execute_compound_review, parse_review_focus
from .review_critic import MAX_DIFF_CAPTURE_BYTES, MAX_REVIEW_GPU_FILES, _ground_diff_removed_fallbacks, _pack_skipped_files, build_verbatim_diff_blocks, check_tier_diff_ceiling, review_max_out_tokens, run_gpu_1file_critic, run_gpu_multifile_critic
from .safety import (
    SafetyFirewallError,
    detect_text_encoding,
    env_float,
    expand_read_specs,
    glob_static_base,
    has_glob_pattern,
    has_untrusted_repo_validators,
    inspect_path_security,
    resolve_context_items,
    strip_context_slice,
)
from .sprint import format_conversation_ledger, format_ledger_status_line, get_session_control, get_sprint_manager, is_session_gpu_allowed, record_telemetry_event, resolve_gpu_gate, set_session_control, summarize_goal_metrics
from .validators import classify_diff_risk, classify_path_diff_skip, compact_cpu_checks_diff, list_registered_validators, run_builtin_cpu_checks, run_test_distiller, run_user_validators, triage_diff_manifest

SYNC_TURN_BUDGET_S = env_float("APPRENTICE_SYNC_BUDGET_S", 90.0, minimum=15.0)
ASYNC_JOB_BUDGET_S = env_float("APPRENTICE_ASYNC_BUDGET_S", 180.0, minimum=30.0)
ARCH_C_MAX_OUTPUT_TOKENS = TIER_PROFILES["M"].arch_c_max_out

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


def _stamp_cache_hit(hit: dict[str, Any], *, routed_from: str | None = None, route_reason: str = "") -> dict[str, Any]:
    hit["cached"] = True
    if routed_from:
        hit["routed_from"] = routed_from
        hit["route_reason"] = route_reason
    if isinstance(hit.get("metrics"), dict):
        hit["metrics"].update({"elapsed_s": 0.0, "gpu_elapsed_s": 0.0, "cached": True})
    return hit


def _estimate_gate_wait_s(prof: Any, in_tokens: float, *, out_tokens: float = 350.0) -> float:
    est_s = (in_tokens / max(50.0, prof.pp_tok_s)) + (out_tokens / max(5.0, prof.tg_tok_s)) + 0.5
    return max(15.0, min(30.0, round(2.0 * est_s, 1)))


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


def _emit_wave0_telemetry(
    tool: str, *, mode: str, status: str, elapsed_s: float, verified_count: int, quota: dict[str, Any],
    tier: str = "0-GPU", model_id: str | None = None, **extra: Any,
) -> None:
    record_telemetry_event({
        "tool": tool, "mode": mode, "status": status, "wave": get_active_wave(), "tier": tier,
        "model_id": model_id or ("0-gpu-python" if tier == "0-GPU" else ""),
        "deep": False, "elapsed_s": elapsed_s, "gpu_elapsed_s": 0.0,
        "verified_count": verified_count, "flagged_count": 0,
        "net_tokens_saved": int(quota.get("net_tokens_saved") or 0),
        "weighted_tokens_saved": int(quota.get("weighted_tokens_saved") or 0),
        "native_baseline_tokens": int(quota.get("native_baseline_tokens") or 0),
        **extra,
    })


def _finalize_wave0_response(
    resp: dict[str, Any], *, tool: str, mode: str, status: str, wave: str, tier: str,
    raw_bytes: int, elapsed_s: float, verified_count: int,
    emit_telemetry: bool = True, include_zero_tokens: bool = False,
    expanded_wire_cap: int | None = None, model_id: str | None = None,
) -> dict[str, Any]:
    if expanded_wire_cap is not None:
        _enforce_expanded_wire_cap(resp, max_wire_bytes=expanded_wire_cap)
    if tool in {"read", "review"}:
        resp = trim_to_wire_budget(
            resp,
            max_bytes=WIRE_ENVELOPE_CAP_BYTES,
            measure_slim=True,
            envelope_overhead=WIRE_ENVELOPE_RESERVE_BYTES,
        )
    quota = compute_quota_metrics(raw_bytes, resp)
    resp["metrics"] = {
        "elapsed_s": elapsed_s, "gpu_elapsed_s": 0.0, "raw_input_bytes": raw_bytes,
        **({"prompt_tokens": 0, "completion_tokens": 0, "mode": mode} if include_zero_tokens else {}),
        "wave": wave, "tier": tier, **quota,
    }
    if expanded_wire_cap is not None:
        _enforce_expanded_wire_cap(resp, max_wire_bytes=expanded_wire_cap)
    if emit_telemetry:
        _emit_wave0_telemetry(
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


def _execute_wave0_read(
    *, eff_mode: str, task: str, context_items: list[tuple[Path, tuple[int, int] | None]], repo_root: Path | None,
    emit_telemetry: bool = True, max_wire_chars: int | None = None, expansion: dict[str, Any] | None = None,
) -> dict[str, Any]:
    t0, wave = time.perf_counter(), get_active_wave()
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
            "status": "ok", "mode": empty_mode, "wave": wave, "tier": "0-GPU",
            "provenance": "structural_ast" if empty_mode == "outline" else "disk_verbatim",
            "coverage": "complete",
            "summary": _sanitize_dir_text(f"CPU {empty_mode} of {root_lbl}: 0 eligible text files matched."),
            "items": [],
            "expanded_files_count": 0,
            "truncated_file_count": trunc_count,
            "grounding": {"verified_count": 0, "flagged_count": 0, "verified_pct": None, "verify_ms": round(elapsed_s * 1000.0, 2)},
        }
        return _finalize_wave0_response(
            resp_empty, tool="read", mode=empty_mode, status="ok", wave=wave, tier="0-GPU",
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
            "status": "ok", "mode": "outline", "wave": wave, "tier": "0-GPU",
            "provenance": "structural_ast", "coverage": ol_res["coverage"],
            "summary": ol_res["summary"], "items": ol_res["items"],
            "expanded_files_count": exp_count, "truncated_file_count": trunc_count,
            **({"more": ol_res["more"]} if ol_res["more"] > 0 else {}),
            "grounding": {"verified_count": ver_cnt, "flagged_count": 0, "verified_pct": 100.0 if ver_cnt else None, "verify_ms": round(elapsed_s * 1000.0, 2)},
        }
        return _finalize_wave0_response(
            resp_ol, tool="read", mode="outline", status="ok", wave=wave, tier="0-GPU",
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
            "status": "ok", "mode": "extract", "wave": wave, "tier": "0-GPU",
            "provenance": "disk_verbatim", "coverage": ex_res["coverage"],
            "summary": ex_res["summary"], "items": ex_items,
            **({"blocks": ex_blocks} if ex_blocks else {}),
            **({"markers": ex_markers} if ex_markers else {}),
            "expanded_files_count": exp_count, "truncated_file_count": trunc_count,
            **({"more": ex_res["more"]} if int(ex_res.get("more") or 0) > 0 else {}),
            "grounding": {"verified_count": ver_cnt, "flagged_count": 0, "verified_pct": 100.0 if ver_cnt else None, "verify_ms": round(elapsed_s * 1000.0, 2)},
        }
        return _finalize_wave0_response(
            resp_ex, tool="read", mode="extract", status="ok", wave=wave, tier="0-GPU",
            raw_bytes=int(ex_res["raw_bytes"]), elapsed_s=elapsed_s, verified_count=ver_cnt,
            emit_telemetry=emit_telemetry, include_zero_tokens=True, expanded_wire_cap=wire_cap,
        )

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
            "slices": s_list,
            **({"expanded_files_count": exp_count, "truncated_file_count": trunc_count} if was_expanded else {}),
            "grounding": {"verified_count": len(s_list), "flagged_count": 0, "verified_pct": 100.0 if s_list else None, "verify_ms": round(elapsed_s * 1000.0, 2)},
        }
        return _finalize_wave0_response(
            resp, tool="read", mode="slice", status="ok", wave=wave, tier="0-GPU",
            raw_bytes=int(sl_res["raw_bytes"]), elapsed_s=elapsed_s, verified_count=len(s_list),
            emit_telemetry=emit_telemetry, include_zero_tokens=True,
        )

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
                if was_expanded:
                    continue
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
        "coverage": "partial" if (any_partial or total_more > 0 or trunc_count > 0) else "complete",
        "summary": " ".join(summaries).strip(), **({"file": single_file} if single_file else {}),
        "items": items_out, **({"blocks": blocks_out} if blocks_out else {}),
        **({"markers": markers} if markers else {}), **({"more": total_more} if total_more > 0 else {}),
        **({"expanded_files_count": exp_count, "truncated_file_count": trunc_count} if was_expanded else {}),
        "grounding": {"verified_count": ver_cnt, "flagged_count": 0, "verified_pct": 100.0 if ver_cnt else None, "verify_ms": round(elapsed_s * 1000.0, 2)},
    }
    return _finalize_wave0_response(
        resp, tool="read", mode=eff_mode, status="ok", wave=wave, tier="0-GPU",
        raw_bytes=total_raw, elapsed_s=elapsed_s, verified_count=ver_cnt,
        emit_telemetry=emit_telemetry, include_zero_tokens=True,
    )


def _pick_0gpu_fallback_mode(task: str, context_items: list[tuple[Path, tuple[int, int] | None]]) -> str:
    excl = {p.name for p, _ in context_items}
    tok = (task or "").strip().strip("`'\"()")
    is_bare_sym = bool(tok) and (" " not in tok) and tok.replace("_", "").replace(".", "").isalnum() and not tok[0].isdigit()
    has_t = bool(_extract_recall_terms(task, exclude_files=excl)) or is_bare_sym
    return "extract" if (has_t or not all(p.suffix.lower() in AST_OUTLINE_SUFFIXES for p, _ in context_items)) else "outline"


def _maybe_stamp_0gpu_fallback(resp: dict[str, Any], *, eff_mode: str, route_reason: str) -> dict[str, Any]:
    if route_reason == "in:0gpu_mode" and resolve_gpu_gate() == "ask" and (eff_mode == "outline" or not resp.get("blocks")):
        return {**resp, "gpu_fallback": "GPU OFF (0-GPU outline/anchors only; Mid-Deep may ask 'Engage local GPU?' for conceptual synthesis)."}
    return resp


def _gpu_gate_handoff(capability: str, *, wave: str, mode: str | None = None) -> dict[str, Any]:
    gate = resolve_gpu_gate()
    hint = (
        "APPRENTICE_GPU_GATE=off locks 0-GPU mode."
        if gate == "off"
        else "Call apprentice_runtime(action='on') after user confirmation to engage local GPU, or use 0-GPU extract/outline/sieve/slice."
    )
    return {
        "status": "handoff_to_cloud", "capability": capability, "active_wave": wave, "tier": "0-GPU",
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


def _reject_sync_deep(tool_name: str, wave: str) -> dict[str, Any]:
    return {
        "status": "async_required", "capability": "deep", "active_wave": wave, "tool": tool_name,
        "reason": f"{tool_name}(deep=True) runs exclusive high-reasoning mode and requires async_job=True; re-call with async_job=True and collect via apprentice_runtime(action='collect').",
    }


def _effective_deep_input_cap(prof: Any, spec: Any) -> int:
    base = int(getattr(spec, "deep_max_input_tokens", 0) or 28_000)
    return min(base, max(4096, int(prof.context_length * 0.50)))


def _read_max_out(spec: Any, deep: bool = False) -> int:
    return int((spec.deep_read_max_out or 6144) if deep else (spec.arch_c_max_out or ARCH_C_MAX_OUTPUT_TOKENS))


def _exec_arch_c_chunk_batch(
    *, prof: Any, strat: Any, active_chunks: list[Any], task: str,
    context_items: list[tuple[Path, tuple[int, int] | None]], wave: str, route_reason: str,
    turn_budget_s: float, is_async: bool, t0: float, mgr: Any, gate_wait_s: float,
    use_parallel: bool, chunk_workers: int, gate_max_slots: int, req_workers: int, emit_telemetry: bool,
    deep: bool = False,
) -> dict[str, Any]:
    """Execute planned Arch-C chunks (parallel or serial) with per-chunk GPU slot permits."""
    sys_prompt = strat.build_arch_c_system()
    max_out_tok = _read_max_out(strat.spec, deep)
    turn_deadline = time.monotonic() + turn_budget_s
    per_chunk_cap = ASYNC_JOB_BUDGET_S if (is_async and deep) else (75.0 if is_async else 55.0)

    def _run_single_chunk(idx: int, ch: Any, *, is_first: bool | None = None) -> dict[str, Any]:
        first_exec = (idx == 0) if is_first is None else is_first
        rem_s = turn_deadline - time.monotonic()
        if not first_exec and rem_s < 8.0:
            return {"status": "budget_skip", "err": f"{'Async' if is_async else 'Sync'} budget ({turn_budget_s:.0f}s) reached before chunk {idx + 1}/{len(active_chunks)}."}
        ch_files = sorted({s.split("#", 1)[0] for s in ch.slices}) or [context_items[0][0].name]
        t_line = _build_chunk_target_hint(task, ch.text, ch_files)
        mf_line = (
            f"\nMulti-file chunk ({len(ch_files)} files: {', '.join(ch_files)}): "
            "emit verified spans from EVERY relevant file (do not spend all items on the first file)."
            if len(ch_files) > 1
            else ""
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
            if not acquired:
                return {"status": "busy", "owner": owner, "err": f"Local GPU gate busy ({owner}) before chunk {idx + 1}/{len(active_chunks)}."}
            rem_exec = turn_deadline - time.monotonic()
            if not first_exec and rem_exec < 8.0:
                return {"status": "budget_skip", "err": f"{'Async' if is_async else 'Sync'} budget ({turn_budget_s:.0f}s) reached after queue wait before chunk {idx + 1}/{len(active_chunks)}."}
            ch_t0 = time.perf_counter()
            req_to = max(12.0, min(per_chunk_cap, rem_exec))
            try:
                res = chat_completion(
                    prof, system_prompt=sys_prompt, user_prompt=user_p, max_tokens=max_out_tok,
                    deep=bool(deep), temperature=0.1, timeout_s=req_to, workers=(1 if deep else req_workers),
                    response_format=strat.build_arch_c_schema(ch_files, max_items=ch_max_items),
                )
            except RuntimeError as exc:
                ch_dt = round(time.perf_counter() - ch_t0, 3)
                err_s = str(exc)
                is_to = "timed out" in err_s.lower() or "timeout" in err_s.lower()
                if is_to and req_to >= min(25.0, per_chunk_cap):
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
            if st_c == "budget_skip":
                chunks_failed += len(active_chunks) - idx
                last_err = cr["err"]
                break
            if st_c == "busy":
                if chunks_done == 0:
                    if emit_telemetry:
                        record_telemetry_event({
                            "tool": "read", "mode": "answer", "status": "busy", "wave": wave, "tier": prof.tier,
                            "model_id": prof.model_id, "deep": bool(deep), "elapsed_s": round(time.perf_counter() - t0, 4),
                            "gpu_elapsed_s": 0.0, "route_reason": route_reason, **({"async_job": True} if is_async else {}),
                        })
                    return {"early_resp": _make_busy_read_response(wave, prof.tier, cr.get("owner"))}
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
        "raw_items": raw_items, "gpu_elapsed_s": gpu_elapsed_s, "prompt_tok": prompt_tok, "comp_tok": comp_tok,
        "chunks_done": chunks_done, "chunks_failed": chunks_failed, "all_parsed_json": all_parsed_json,
        "last_err": last_err, "had_timeout": had_timeout, "busy_owner": busy_owner,
    }


def _assemble_arch_c_response(
    *, prof: Any, plan: Any, task: str, context_items: list[tuple[Path, tuple[int, int] | None]],
    repo_root: Path | None, wave: str, cache_key: str | None, routed_from: str | None, route_reason: str,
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

    vrf = verify_grounded_items(batch["raw_items"], source_paths=source_paths, repo_root=repo_root)
    diff_blocks: list[dict[str, Any]] = []
    if diff_lines_all:
        vrf = _ground_diff_removed_fallbacks(vrf, diff_lines_all)
        diff_blocks = build_verbatim_diff_blocks(diff_lines_all, vrf)
    min_b = min(2400, int(plan.raw_input_bytes * 0.55)) if plan.raw_input_bytes < 8192 else 1500
    chunks_failed, all_parsed_json = batch["chunks_failed"], batch["all_parsed_json"]
    hunks = build_verbatim_hunks(
        vrf, source_paths=source_paths, repo_root=repo_root, raw_source_bytes=plan.raw_input_bytes,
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
            bs_cap = max(0, min(3200, (max_hunk_budget + 2400) - used_b))
            if bs_cap >= 400:
                fb_r = _execute_wave0_read(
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
                            fb_ol = _execute_wave0_read(eff_mode="outline", task="", context_items=[(mp, None)], repo_root=repo_root, emit_telemetry=False, max_wire_chars=ol_cap)
                            ol_items = fb_ol.get("items") or []
                            if fb_ol.get("status") == "ok" and ol_items:
                                ol_txt = redact_secrets("\n".join(str(x) for x in ol_items[:12])[:ol_cap])
                                ob = len(ol_txt.encode("utf-8", errors="ignore"))
                                if ol_txt.strip() and bs_used + ob <= bs_cap + 800:
                                    hunks["blocks"].append({"file": m_rel, "lines": "outline", "labels": ["0-gpu-backstop:outline"], "truncated": len(ol_items) > 12, "text": ol_txt})
                                    spliced_files.add(m_rel); bs_used += ob
                        continue
                    fb2 = _execute_wave0_read(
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
    outline_anchors = build_bounded_outline_anchors(
        context_items=context_items, repo_root=repo_root, hunks=hunks,
        raw_input_bytes=plan.raw_input_bytes, has_targets=has_targets, max_hunk_budget=max_hunk_budget,
    )

    resp: dict[str, Any] = {
        "status": status, "mode": "answer", "wave": wave, "tier": prof.tier, "model_id": prof.model_id,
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
        max_bytes=WIRE_ENVELOPE_CAP_BYTES,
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
        "mode": "answer", "wave": wave, "tier": prof.tier, **quota,
    }
    if emit_telemetry:
        record_telemetry_event({
            "tool": "read", "mode": "answer", "status": status, "wave": wave, "tier": prof.tier, "model_id": prof.model_id,
            "deep": bool(deep), "elapsed_s": elapsed_s, "gpu_elapsed_s": gpu_elapsed_s, "verified_count": ver_c, "flagged_count": flag_c,
            "coverage": hunks["coverage"], "partial_reasons": hunks["partial_reasons"], "missed_task_terms_count": len(hunks["missed_task_terms"]),
            "route_reason": route_reason, **({"routed_from": routed_from} if routed_from else {}), **({"async_job": True} if is_async else {}),
            "net_tokens_saved": int(quota.get("net_tokens_saved") or 0), "weighted_tokens_saved": int(quota.get("weighted_tokens_saved") or 0),
            "native_baseline_tokens": int(quota.get("native_baseline_tokens") or 0),
        })
    if status == "ok" and chunks_failed == 0 and all_parsed_json:
        _cache_put(cache_key, resp)
    return resp


def _run_arch_c_chunks(
    *, prof: Any, plan: Any, task: str, context_items: list[tuple[Path, tuple[int, int] | None]],
    repo_root: Path | None, wave: str, cache_key: str | None, routed_from: str | None,
    route_reason: str, turn_budget_s: float, is_async: bool, t0: float,
    pre_chunks: list[Any] | None = None, chunks_prefiltered: int = 0,
    mgr: Any = None, gate_wait_s: float = 15.0, has_targets: bool = True,
    eff_slots: int = 1, slot_cap: int | None = None, workers_hint: int | None = None,
    diff_lines_all: list[str] | None = None, emit_telemetry: bool = True, max_hunk_budget: int = 4800,
    deep: bool = False, in_tasks_batch: bool = False,
) -> dict[str, Any]:
    """Execute planned Arch-C chunks (per-chunk GPU slot; 2-slot parallel on Wave 3A M/L; exclusive when deep)."""
    active_chunks = list(pre_chunks) if pre_chunks is not None else list(plan.chunks)

    strat = get_tier_strategy(prof.tier)
    use_parallel = (not deep) and is_wave_enabled("3A", wave=wave) and eff_slots >= 2 and len(active_chunks) >= 2
    chunk_workers = min(eff_slots, len(active_chunks)) if use_parallel else 1
    if chunk_workers > 1:
        top_toks = sorted((int(c.est_tokens) for c in active_chunks), reverse=True)
        while chunk_workers > 1 and (sum(top_toks[:chunk_workers]) / max(50.0, prof.pp_tok_s)) > 18.0:
            chunk_workers -= 1
        use_parallel = chunk_workers >= 2
    gate_max_slots = 1 if deep else max(1, int(slot_cap if slot_cap is not None else eff_slots))
    req_workers = 1 if deep else max(chunk_workers, int(workers_hint or 1))

    batch = _exec_arch_c_chunk_batch(
        prof=prof, strat=strat, active_chunks=active_chunks, task=task, context_items=context_items,
        wave=wave, route_reason=route_reason, turn_budget_s=turn_budget_s, is_async=is_async, t0=t0,
        mgr=mgr, gate_wait_s=gate_wait_s, use_parallel=use_parallel, chunk_workers=chunk_workers,
        gate_max_slots=gate_max_slots, req_workers=req_workers, emit_telemetry=emit_telemetry, deep=deep,
    )
    def _busy_zero_loss(owner: Any) -> dict[str, Any] | None:
        if deep or routed_from != "auto" or diff_lines_all:
            return None
        fb_m = "extract" if has_targets else "outline"
        fb_w = max_hunk_budget if max_hunk_budget < 4800 else None
        fb_r = _execute_wave0_read(eff_mode=fb_m, task=("" if fb_m == "outline" else task), context_items=context_items, repo_root=repo_root, emit_telemetry=emit_telemetry, max_wire_chars=fb_w)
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
            return _make_busy_read_response(wave, prof.tier, batch["busy_owner"])
        st_fail = "timeout" if batch["had_timeout"] else "error"
        if emit_telemetry:
            record_telemetry_event({
                "tool": "read", "mode": "answer", "status": st_fail, "wave": wave, "tier": prof.tier,
                "model_id": prof.model_id, "deep": bool(deep), "elapsed_s": elapsed_s, "gpu_elapsed_s": gpu_elapsed_s,
                "route_reason": route_reason, **({"async_job": True} if is_async else {}),
            })
        return {
            "status": st_fail, "mode": "answer", "wave": wave, "tier": prof.tier, "model_id": prof.model_id,
            "error": batch["last_err"], "reason": "Local GPU read failed; use Wave 0 mode='extract'|'outline' or read natively.",
        }

    if in_tasks_batch:
        eff_hunk_budget = max_hunk_budget
    elif len(context_items) > 1 and max_hunk_budget >= 4000:
        eff_hunk_budget = min(7_600, max_hunk_budget + 1_200 * (len(context_items) - 1))
    elif len(context_items) == 1 and max_hunk_budget >= 4000 and plan.raw_input_bytes > 20_480:
        extra_b = int(((plan.raw_input_bytes - 20_480) / 16_384.0) * 1_200)
        eff_hunk_budget = min(7_400, max_hunk_budget + extra_b)
    else:
        eff_hunk_budget = max_hunk_budget
    return _assemble_arch_c_response(
        prof=prof, plan=plan, task=task, context_items=context_items, repo_root=repo_root, wave=wave,
        cache_key=cache_key, routed_from=routed_from, route_reason=route_reason, is_async=is_async,
        active_chunks=active_chunks, chunks_prefiltered=chunks_prefiltered, chunk_workers=chunk_workers,
        has_targets=has_targets, diff_lines_all=diff_lines_all, emit_telemetry=emit_telemetry,
        max_hunk_budget=eff_hunk_budget, batch=batch, elapsed_s=elapsed_s, gpu_elapsed_s=gpu_elapsed_s, deep=deep,
    )


def _make_busy_read_response(wave: str, tier: str, owner: Any) -> dict[str, Any]:
    return {
        "status": "busy", "mode": "answer", "wave": wave, "tier": tier, "owner": owner,
        "reason": f"Local GPU gate busy ({owner}); retry shortly or read natively.",
    }


def _reject_multifile_before_w3a(wave: str) -> dict[str, Any]:
    _, rej_mf = check_allowed("read.multi_file_gpu", tier="M", wave=wave)
    return {
        **(rej_mf or {"status": "wave_disabled", "capability": "read.multi_file_gpu", "active_wave": wave, "required_wave": "3A"}),
        "reason": f"Capability 'read.multi_file_gpu' requires Wave 3A (active: Wave {wave}). Use Wave 0 mode='extract'|'outline'|'slice' for multi-file batches, or pass 1 file per mode='answer' call.",
    }


def _validate_read_mode(raw_mode: str, *, wave: str, sub_idx: int | None = None) -> tuple[str, dict[str, Any] | None]:
    m_norm = raw_mode.strip().lower()
    cap = _READ_MODE_TO_CAP.get(m_norm)
    if cap is None:
        if sub_idx is not None:
            raise ValueError(f"Sub-task #{sub_idx} has unknown mode {m_norm!r}.")
        allowed_m = "auto, answer, outline, extract, sieve, slice" if is_wave_enabled("1", wave=wave) else "outline, extract, sieve, slice"
        raise ValueError(f"Unknown mode '{raw_mode}'. Use: {allowed_m}.")
    if not is_wave_enabled(str(CAPABILITY_MATRIX[cap]["min_wave"]), wave=wave):
        _, rej = check_allowed(cap, tier="0-GPU", wave=wave)
        return m_norm, rej
    if m_norm not in {"outline", "extract", "sieve", "slice", "auto", "answer"}:
        return m_norm, {"status": "wave_disabled", "capability": cap, "active_wave": wave, "reason": f"GPU read mode '{m_norm}' not yet activated."}
    return m_norm, None


def _fallback_to_0gpu_read(
    *, mgr: Any, wave: str, fb_mode: str, task: str, context_items: list[tuple[Path, tuple[int, int] | None]],
    repo_root: Path | None, route_reason: str, emit_telemetry: bool, async_job: bool,
    extra: dict[str, Any] | None = None, cache_backend_key: str | None = None,
) -> dict[str, Any]:
    fb_key = _read_cache_key(wave, fb_mode, task, context_items, repo_root, backend_key=cache_backend_key) if cache_backend_key else None
    if fb_key and (fb_hit := _cache_get(fb_key)) is not None:
        fb_resp = _stamp_cache_hit(fb_hit)
    else:
        fb_resp = _execute_wave0_read(eff_mode=fb_mode, task=("" if fb_mode == "outline" else task), context_items=context_items, repo_root=repo_root, emit_telemetry=emit_telemetry)
        fb_resp.update({"routed_from": "auto", "fallback_from": "answer", "route_reason": route_reason, **(extra or {})})
        if fb_key and fb_resp.get("status") == "ok":
            _cache_put(fb_key, fb_resp)
    return {**mgr.register_instant_job("read", fb_resp), "wave": wave, "mode": fb_mode, "routed_from": "auto", "fallback_from": "answer"} if async_job else fb_resp


def _execute_wave1_arch_c_read(
    *, task: str, context_items: list[tuple[Path, tuple[int, int] | None]], repo_root: Path | None,
    wave: str, api_url: str | None, routed_from: str | None, route_reason: str, async_job: bool = False,
    include_git_diff: bool = False, pre_prof: Any = None, max_gpu_slots: int | None = None,
    slot_cap: int | None = None, workers_hint: int | None = None, multi_slot_hint: bool = False,
    emit_telemetry: bool = True, is_async_context: bool = False, max_hunk_budget: int = 4800,
    deep: bool = False, in_tasks_batch: bool = False,
) -> dict[str, Any]:
    """Wave 1/2 1-file, Wave 3A multi-file/git-diff, & Wave 4 Tier L exclusive deep Arch-C Span-Locator Read."""
    t0 = time.perf_counter()
    if len(context_items) > 1 and not is_wave_enabled("3A", wave=wave):
        return _reject_multifile_before_w3a(wave)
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
                mgr=mgr, wave=wave, fb_mode=_pick_0gpu_fallback_mode(task, context_items), task=task,
                context_items=context_items, repo_root=repo_root, route_reason=fb_reason,
                emit_telemetry=emit_telemetry, async_job=async_job, extra=fb_extra,
                cache_backend_key=f"{prof.state}:{prof.vram_regime}:0-GPU",
            )
        cap_fail = "deep" if deep else ("read.git_diff" if include_git_diff else "read.answer")
        _, rej = check_allowed(cap_fail, tier=eff_tier, wave=wave, vram_regime=prof.vram_regime)
        return {**(rej or {"status": "handoff_to_cloud", "capability": cap_fail, "active_wave": wave}), "mode": "answer", "backend_state": prof.state, "vram_regime": prof.vram_regime}

    ok_ans, rej_ans = check_allowed("read.answer", tier=prof.tier, wave=wave, vram_regime=prof.vram_regime)
    if not ok_ans:
        return rej_ans  # type: ignore[return-value]
    if deep:
        ok_d, rej_d = check_allowed("deep", tier=prof.tier, wave=wave, vram_regime=prof.vram_regime)
        if not ok_d:
            return rej_d  # type: ignore[return-value]
    if async_job:
        ok_as, rej_as = check_allowed("read.async", tier=prof.tier, wave=wave, vram_regime=prof.vram_regime)
        if not ok_as:
            return rej_as  # type: ignore[return-value]
    if include_git_diff:
        ok_gd, rej_gd = check_allowed("read.git_diff", tier=prof.tier, wave=wave, vram_regime=prof.vram_regime)
        if not ok_gd:
            return rej_gd  # type: ignore[return-value]
    spec = get_tier_profile(prof.tier)
    if len(context_items) > 1:
        ok_mf, rej_mf = check_allowed("read.multi_file_gpu", tier=prof.tier, wave=wave, vram_regime=prof.vram_regime)
        if not ok_mf:
            if routed_from == "auto" and not include_git_diff and spec.multi_file_auto_fallback:
                return _fallback_to_0gpu_read(
                    mgr=mgr, wave=wave, fb_mode="extract", task=task, context_items=context_items, repo_root=repo_root,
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
                "status": "handoff_to_cloud", "mode": "answer", "wave": wave, "tier": prof.tier,
                "capability": "read.git_diff", "tier_diff_cap": diff_cap_b,
                "reason": f"Git diff exceeded Tier {prof.tier} limit ({diff_cap_b:,} B) and was truncated; narrow `files` or inspect natively.",
            }
        if diff_txt.strip():
            diff_sha = hashlib.sha256(diff_txt.encode("utf-8", errors="ignore")).hexdigest()[:16]
            for _rel, d_lns, _db in format_diff_with_real_lines(diff_txt):
                diff_lines_all.extend(d_lns)

    bkey = f"ONLINE:{prof.tier}:{prof.model_id}:{prof.context_length}"
    base_m = "answer:deep" if deep else "answer"
    cache_key = _read_cache_key(wave, (base_m if max_hunk_budget == 4800 else f"{base_m}:{max_hunk_budget}"), task, context_items, repo_root, include_git_diff=include_git_diff, diff_sha=diff_sha, backend_key=bkey)
    if (cached := _cache_get(cache_key)) is not None:
        _stamp_cache_hit(cached, routed_from=routed_from, route_reason=route_reason)
        if async_job:
            return {**mgr.register_instant_job("read", cached), "wave": wave, "mode": "answer", "cached": True}
        return cached

    # P-1 + D-2c + Wave 3A/4: Plan from declarative TIER_PROFILES, micro-prefilter + repack BEFORE tier caps!
    raw_cap = spec.max_raw_chunks or 32
    eff_slots = 1 if deep else (max(1, min(max_gpu_slots, spec.max_slots or 1)) if (is_wave_enabled("3A", wave=wave) and max_gpu_slots is not None) else (tier_effective_slots(prof, spec.max_slots) if is_wave_enabled("3A", wave=wave) else 1))
    plan_max_out = _read_max_out(spec, deep)
    plan = build_execution_plan(
        prof, prompt=task, context_items=context_items, repo_root=repo_root,
        include_git_diff=include_git_diff, precomputed_diff=(diff_txt if include_git_diff else None),
        multi_slot=(False if deep else (multi_slot_hint or (eff_slots > 1 and is_wave_enabled("3A", wave=wave)))),
        deep=bool(deep), max_output_tokens=plan_max_out, max_chunks=raw_cap,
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
    if eff_slots >= 2 and is_wave_enabled("3A", wave=wave) and not multi_slot_hint and chunks_prefiltered == 0 and len(active_chunks) >= 3 and prof.safe_chunk_tokens == 0:
        top2 = sorted((int(c.est_tokens) for c in active_chunks), reverse=True)[:2]
        if (sum(top2) / max(50.0, prof.pp_tok_s)) > 18.0:
            ser_plan = build_execution_plan(
                prof, prompt=task, context_items=context_items, repo_root=repo_root,
                include_git_diff=include_git_diff, precomputed_diff=(diff_txt if include_git_diff else None),
                multi_slot=True, concurrent_chunks=False, deep=False,
                max_output_tokens=(spec.arch_c_max_out or ARCH_C_MAX_OUTPUT_TOKENS), max_chunks=raw_cap,
            )
            if ser_plan.allowed and 0 < len(ser_plan.chunks) < len(active_chunks):
                plan, active_chunks = ser_plan, list(ser_plan.chunks)
    if deep:
        deep_in_cap = _effective_deep_input_cap(prof, spec)
        deep_tot_tok = sum(int(c.est_tokens) for c in active_chunks)
        if len(active_chunks) > 1 or deep_tot_tok > deep_in_cap:
            return {
                "status": "handoff_to_cloud", "mode": "answer", "wave": wave, "tier": prof.tier,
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
        # P-2: Zero-Turn-Loss mode='auto' fallback -> 0-GPU extract (targeted) or outline (untargeted) in ~2.5 ms!
        if routed_from == "auto" and not include_git_diff:
            return _fallback_to_0gpu_read(
                mgr=mgr, wave=wave, fb_mode=("extract" if has_targets else "outline"), task=task,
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
            "status": "handoff_to_cloud", "mode": "answer", "wave": wave, "tier": prof.tier,
            "reason": reason_txt, "chunks_needed": len(active_chunks), "max_chunks": max_ch_post,
            **({"chunks_prefiltered": chunks_prefiltered} if chunks_prefiltered else {}),
        }

    if (not async_job) and (not is_async_context) and routed_from == "auto" and (not include_git_diff) and has_targets and mgr.open_slots(slot_cap or eff_slots) == 0:
        fp_w = max_hunk_budget if max_hunk_budget < 4800 else None
        fp_resp = _execute_wave0_read(eff_mode="extract", task=task, context_items=context_items, repo_root=repo_root, emit_telemetry=emit_telemetry, max_wire_chars=fp_w)
        if fp_resp.get("status") == "ok" and fp_resp.get("blocks"):
            return {**fp_resp, "routed_from": "auto", "fallback_from": "answer", "route_reason": "gpu_busy_0gpu_fastpath", "tier_attempted": spec.tier}

    # D-2a (2a-Arch-D): Inference-unit (per-chunk) GPU slot + adaptive 1-chunk sync floor + lifecycle job tracking!
    gate_wait_s = _estimate_gate_wait_s(prof, max((c.est_tokens for c in active_chunks), default=2000), out_tokens=350.0)
    ch_kw: dict[str, Any] = {
        "prof": prof, "plan": plan, "task": task, "context_items": context_items, "repo_root": repo_root,
        "wave": wave, "cache_key": cache_key, "routed_from": routed_from, "route_reason": route_reason,
        "pre_chunks": active_chunks, "chunks_prefiltered": chunks_prefiltered,
        "mgr": mgr, "gate_wait_s": gate_wait_s, "has_targets": has_targets,
        "eff_slots": eff_slots, "slot_cap": slot_cap, "workers_hint": workers_hint,
        "diff_lines_all": (diff_lines_all or None), "emit_telemetry": emit_telemetry, "max_hunk_budget": max_hunk_budget,
        "deep": bool(deep), "in_tasks_batch": bool(multi_slot_hint or in_tasks_batch),
    }
    if async_job:
        sub = mgr.submit_gpu_managed(
            "read[deep]" if deep else "read",
            lambda: _run_arch_c_chunks(**ch_kw, turn_budget_s=ASYNC_JOB_BUDGET_S, is_async=True, t0=time.perf_counter()),
            max_slots=(1 if deep else eff_slots),
        )
        return {**sub, "wave": wave, "mode": "answer", "tier": prof.tier, **({"deep": True} if deep else {}), **({"routed_from": routed_from} if routed_from else {})}

    if is_async_context:
        return _run_arch_c_chunks(**ch_kw, turn_budget_s=ASYNC_JOB_BUDGET_S, is_async=True, t0=t0)

    with mgr.track_gpu_job():
        return _run_arch_c_chunks(**ch_kw, turn_budget_s=SYNC_TURN_BUDGET_S, is_async=False, t0=t0)


_MAX_TASKS_BATCH = 8


def _run_read_tasks_fanout(
    *, tasks: list[dict[str, Any]], default_repo: str | None, wave: str, async_job: bool, api_url: str | None,
    gpu_allowed: bool = True,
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
            if not is_wave_enabled("4", wave=wave):
                _, rej_d = check_allowed("deep", tier="0-GPU", wave=wave)
                return rej_d  # type: ignore[return-value]
            raise ValueError(f"Sub-task #{idx} cannot set deep=True inside parallel `tasks`; call apprentice_read(deep=True, async_job=True) directly.")
        sub_mode, rej_m = _validate_read_mode(str(raw_t.get("mode") or "auto"), wave=wave, sub_idx=idx)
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
            return _gpu_gate_handoff("read.tasks", wave=wave, mode="tasks")
        prof = discover_backend(api_url=api_url)
        eff_tier = prof.tier if prof.state == "ONLINE_READY" else "0-GPU"
        ok_tk, rej_tk = check_allowed("read.tasks", tier=eff_tier, wave=wave, vram_regime=prof.vram_regime)
        if not ok_tk:
            return {**(rej_tk or {"status": "handoff_to_cloud", "capability": "read.tasks"}), "mode": "tasks", "backend_state": prof.state, "vram_regime": prof.vram_regime}
        spec = get_tier_profile(prof.tier)
        eff_slots = tier_effective_slots(prof, spec.max_slots)
        if not async_job and len(gpu_indices) > eff_slots:
            return {
                "status": "handoff_to_cloud", "capability": "read.tasks", "mode": "tasks", "wave": wave, "tier": prof.tier,
                "gpu_tasks": len(gpu_indices), "max_sync_slots": eff_slots,
                "reason": f"Sync tasks=[...] accepts <={eff_slots} GPU sub-task(s) on Tier {prof.tier} (got {len(gpu_indices)}); split batch or pass async_job=True.",
            }
        tot_gpu_b = sum(
            (p_f.stat().st_size if sl is None else min(p_f.stat().st_size, max(0, sl[1] - sl[0] + 1) * 80))
            for gi in gpu_indices for p_f, sl in prepared[gi]["context_items"] if p_f.is_file()
        )
        tasks_sync_cap = int(spec.tasks_sync_max_bytes or 80_000)
        tasks_wire_cap = int(spec.tasks_wire_budget or 7_000)
        if not async_job and len(gpu_indices) >= 2 and tot_gpu_b > tasks_sync_cap:
            return {
                "status": "handoff_to_cloud", "capability": "read.tasks", "mode": "tasks", "wave": wave, "tier": prof.tier,
                "gpu_tasks": len(gpu_indices), "raw_input_bytes": tot_gpu_b,
                "reason": (
                    f"Sync multi-task GPU batch ({tot_gpu_b:,} B > {tasks_sync_cap // 1000}KB) risks sync timeout; "
                    "for exhaustive/full-file audits use native read_file directly (do NOT split into separate apprentice_read calls), "
                    "or pass async_job=True / narrow #L slices."
                ),
            }
        batch_tier, batch_model = prof.tier, prof.model_id
    else:
        eff_slots, batch_tier, batch_model = 0, "0-GPU", "0-gpu-python"
        tasks_sync_cap, tasks_wire_cap = 80_000, 7_000

    def _run_batch(run_t0: float, *, as_async: bool) -> dict[str, Any]:
        results: list[dict[str, Any] | None] = [{"status": "error", "mode": "error", "wave": wave, "tier": "0-GPU", "error": p["error"]} if p["eff_mode"] == "error" else None for p in prepared]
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
                ck = _read_cache_key(wave, mode_tag, item["task"], item["context_items"], item["repo_root"], backend_key="0-GPU")
                if (hit := _cache_get(ck)) is not None:
                    return _maybe_stamp_0gpu_fallback(_stamp_cache_hit(hit, routed_from=item["routed_from"], route_reason=item["route_reason"]), eff_mode=item["eff_mode"], route_reason=item["route_reason"])
                r0 = _execute_wave0_read(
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
                return {"status": "error", "mode": item["eff_mode"], "wave": wave, "tier": "0-GPU", "error": redact_extended_secrets(str(exc))[:240]}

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
                    max_hunk_budget=gpu_wire or 4800, in_tasks_batch=(len(prepared) > 1),
                )
            except Exception as exc:
                return {"status": "error", "mode": "answer", "wave": wave, "tier": batch_tier, "error": redact_extended_secrets(str(exc))[:240]}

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
            "status": agg_st, "mode": "tasks", "wave": wave, "tier": batch_tier, "model_id": batch_model,
            "task_count": len(final_res), "ok_count": ok_cnt, "failed_count": fail_cnt,
            "results": final_res,
            "grounding": {"verified_count": ver_c, "flagged_count": flag_c, "verified_pct": round(100.0 * ver_c / (ver_c + flag_c), 1) if (ver_c + flag_c) > 0 else None},
        }
        out_resp = trim_to_wire_budget(
            out_resp,
            max_bytes=WIRE_ENVELOPE_CAP_BYTES,
            measure_slim=True,
            envelope_overhead=WIRE_ENVELOPE_RESERVE_BYTES,
        )
        quota = compute_quota_metrics(raw_b, out_resp)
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
        stall_hint = {"raw_input_bytes": tot_gpu_b, "hint": f"Large unsliced GPU batch ({tot_gpu_b:,} B > {tasks_sync_cap // 1000}KB) may exceed 60s collect(); prefer 0-GPU extract/outline + #L slices."} if tot_gpu_b > tasks_sync_cap else {}
        return {**sub, "wave": wave, "mode": "tasks", "tier": batch_tier, "task_count": len(prepared), **stall_hint}

    return _run_batch(t0, as_async=False)


def run_read(
    *, task: str = "", mode: str = "extract", tasks: list[dict[str, Any]] | None = None,
    files: list[str] | None = None, repo: str | None = None, include_git_diff: bool = False,
    deep: bool = False, async_job: bool = False, api_url: str | None = None, gpu_allowed: bool | None = None,
) -> dict[str, Any]:
    """Wave-gated file reader: W0 0-GPU; W1 1-file Arch-C; W2 1-slot async; W3A 2-slot tasks/multi-file/git-diff; W4 Tier L exclusive deep."""
    wave = get_active_wave()
    for flag, op in ((deep, "deep"), (tasks is not None, "read.tasks"), (include_git_diff, "read.git_diff")):
        if flag and not is_wave_enabled(str(CAPABILITY_MATRIX[op]["min_wave"]), wave=wave):
            _, rej = check_allowed(op, tier="0-GPU", wave=wave)
            return rej  # type: ignore[return-value]
    if async_job and not is_wave_enabled("2", wave=wave):
        _, rej = check_allowed("read.async", tier="0-GPU", wave=wave)
        return rej  # type: ignore[return-value]
    if deep and not async_job:
        return _reject_sync_deep("apprentice_read", wave)
    if deep and tasks is not None:
        return {
            "status": "invalid_request", "capability": "deep", "active_wave": wave,
            "reason": "deep=True runs exclusive 1-slot reasoning and cannot be combined with parallel `tasks`; pass a focused single read with deep=True, async_job=True.",
        }

    eff_gpu_ok = is_session_gpu_allowed(get_sprint_manager().session_id, via_mcp=False) if gpu_allowed is None else bool(gpu_allowed)
    if tasks is not None:
        return _run_read_tasks_fanout(tasks=tasks, default_repo=repo, wave=wave, async_job=async_job, api_url=api_url, gpu_allowed=eff_gpu_ok)

    m_norm, rej_m = _validate_read_mode(mode or ("auto" if is_wave_enabled("1", wave=wave) else "extract"), wave=wave)
    if rej_m is not None:
        return rej_m
    if deep and m_norm not in {"auto", "answer"}:
        return {
            "status": "invalid_request", "capability": "deep", "active_wave": wave, "mode": m_norm,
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

    if eff_mode == "answer" and len(context_items) > 1 and not is_wave_enabled("3A", wave=wave):
        return _reject_multifile_before_w3a(wave)
    if eff_mode == "answer" and not eff_gpu_ok:
        if routed_from == "auto" and not include_git_diff and not deep:
            eff_mode = _pick_0gpu_fallback_mode(task, context_items)
            route_reason = "in:0gpu_mode"
            if eff_mode == "outline":
                task = ""
        else:
            return _gpu_gate_handoff("deep" if deep else ("read.git_diff" if include_git_diff else "read.answer"), wave=wave, mode="answer")

    if eff_mode == "answer":
        return _execute_wave1_arch_c_read(
            task=task, context_items=context_items, repo_root=repo_root, wave=wave,
            api_url=api_url, routed_from=routed_from, route_reason=route_reason,
            async_job=async_job, include_git_diff=include_git_diff, deep=deep,
        )

    cache_mode_tag = _dirglob_cache_tag(eff_mode, exp) if was_expanded else eff_mode
    cache_key = _read_cache_key(wave, cache_mode_tag, task, context_items, repo_root, backend_key="0-GPU")
    if (cached := _cache_get(cache_key)) is not None:
        _stamp_cache_hit(cached, routed_from=routed_from, route_reason=route_reason)
        cached = _maybe_stamp_0gpu_fallback(cached, eff_mode=eff_mode, route_reason=route_reason)
        if async_job:
            return {**get_sprint_manager().register_instant_job("read", cached), "wave": wave, "mode": eff_mode, "cached": True}
        return cached
    resp = _execute_wave0_read(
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
        return {**get_sprint_manager().register_instant_job("read", resp), "wave": wave, "mode": eff_mode, **({"routed_from": routed_from} if routed_from else {})}
    return resp


def run_draft(
    *, target_file: str = "", prompt: str = "", context_files: list[str] | None = None,
    repo: str | None = None, staging_dir: str | None = None, smoke_cmd: list[str] | str | None = None,
    async_job: bool = False, apply_on_ok: bool = True, api_url: str | None = None, gpu_allowed: bool | None = None,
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
    eff_gpu_ok = is_session_gpu_allowed(get_sprint_manager().session_id, via_mcp=False) if gpu_allowed is None else bool(gpu_allowed)
    if not eff_gpu_ok:
        return _gpu_gate_handoff("draft.bounded", wave=wave)
    prof = discover_backend(api_url=api_url)
    eff_tier = prof.tier if prof.state == "ONLINE_READY" else "0-GPU"
    ok_dr, rej_dr = check_allowed("draft.bounded", tier=eff_tier, wave=wave, vram_regime=prof.vram_regime)
    if not ok_dr:
        out_rej = dict(rej_dr or {"status": "handoff_to_cloud", "capability": "draft.bounded", "active_wave": wave})
        if prof.state != "ONLINE_READY" or prof.vram_regime == "degraded_offload":
            out_rej.update({"backend_state": prof.state, "vram_regime": prof.vram_regime})
        return out_rej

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


def _append_explicit_untracked_diffs(
    repo_root: Path, target_paths: list[Path], diff_secs: list[tuple[str, list[str], int]], pre_skipped: list[dict[str, Any]],
) -> list[tuple[str, int]]:
    """Tightened P2: inside Git repos, synthesize pre-redacted '+' diff sections for explicitly named untracked code files."""
    if not (repo_root / ".git").exists():
        return []
    untracked = {ln[3:].strip().strip('"') for ln in _git_porcelain_lines(repo_root) if ln.startswith("?? ")}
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
            pre_skipped.append({"file": rel, "reason": "non_code_diff:binary", "changed_lines": 0}); continue
        if (pskip := classify_path_diff_skip(rel)) is not None:
            pre_skipped.append({"file": rel, "reason": f"non_code_diff:{pskip}", "changed_lines": 0}); continue
        if (sz := p.stat().st_size) > MAX_DIFF_CAPTURE_BYTES:
            oversized.append((rel, sz)); continue
        raw_lns = redact_secrets(p.read_text(encoding=enc, errors="replace")).splitlines()
        if raw_lns:
            sec = [f"=== FILE: {rel} ===", f"# @@ +1,{len(raw_lns)} @@", *(f"{i}: +{l}" for i, l in enumerate(raw_lns, 1))]
            diff_secs.append((rel, sec, len("\n".join(sec).encode("utf-8")))); seen_rels.add(rel)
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
    mgr: Any, t0: float, inline_return: Any, deep: bool = False,
    emit_telemetry: bool = True, execute_inline_as_async: bool = False,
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
    plan = build_execution_plan(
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
    if deep and plan.est_input_tokens > (deep_in_cap := _effective_deep_input_cap(prof, spec)):
        msg = f"Deep review diff ({plan.est_input_tokens:,} tok) exceeds Tier {prof.tier} deep input ceiling ({deep_in_cap:,} tok); narrow `files` or review with deep=False."
        return inline_return(
            "handoff_to_cloud", tier=prof.tier,
            gpu_review={"status": "handoff_to_cloud", "file": target_rel, "reason": msg, "findings": []},
            extra={"capability": "deep", "reason": msg, "est_input_tokens": plan.est_input_tokens, "max_input_tokens": deep_in_cap},
        )
    gate_wait_s = _estimate_gate_wait_s(prof, max(256, sec_bytes // 3), out_tokens=250.0)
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
        "sync_budget_s": SYNC_TURN_BUDGET_S, "error_only": bool(spec.review_error_only),
        "chat_fn": chat_completion, "mgr": mgr, "gate_wait_s": gate_wait_s,
        "max_slots": rev_eff_slots, "skipped_files": (skipped_files or None), "deep": bool(deep),
        "emit_telemetry": emit_telemetry,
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
    mgr: Any, t0: float, inline_return: Any, deep: bool = False,
    emit_telemetry: bool = True, execute_inline_as_async: bool = False,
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
    deep_in_cap = _effective_deep_input_cap(prof, spec) if deep else 0
    for rel, _fpath, sec_lines, sec_bytes, _chg, _cnt in risky_items:
        sec_tuple = [(rel, sec_lines, sec_bytes, Path(rel).suffix.lower(), True)]
        p_one = build_execution_plan(
            prof, prompt=f"Review 1-file diff for {rel}", context_items=[], repo_root=repo_root,
            include_git_diff=False, preformatted_sections=sec_tuple, deep=bool(deep), single_shot=True,
            multi_slot=(not deep and eff_slots > 1), max_output_tokens=rev_max_out, max_chunks=1,
        )
        if not p_one.allowed and not deep and eff_slots > 1:
            # Step down to single-slot if unified KV per-slot cap is exceeded while 1-slot still fits
            p_single = build_execution_plan(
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
    gate_wait_s = _estimate_gate_wait_s(prof, max(256, max_sec_b // 3), out_tokens=250.0)
    mf_items = [(r[0], r[1], r[2], r[3], r[4]) for r in risky_items]
    mf_kw: dict[str, Any] = {
        "prof": prof, "repo_root": repo_root, "risky_items": mf_items, "skipped_files": skipped_files,
        "cpu_checks": cpu_checks, "alerts": alerts, "wave": wave, "eff_slots": eff_slots,
        "sync_budget_s": SYNC_TURN_BUDGET_S, "error_only": bool(spec.review_error_only),
        "chat_fn": chat_completion, "mgr": mgr, "gate_wait_s": gate_wait_s, "deep": bool(deep),
        "emit_telemetry": emit_telemetry,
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
        diff_txt = capture_git_diff(repo_root, max_bytes=MAX_DIFF_CAPTURE_BYTES, paths=code_diff_paths, context_lines=5)
    elif not had_manifest:
        diff_txt = capture_git_diff(repo_root, max_bytes=MAX_DIFF_CAPTURE_BYTES, paths=(base_targets if explicit_files else None), context_lines=5)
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
            else {"status": "skipped", "reason": "non_code_diff:all_skipped", **_pack_skipped_files(skipped_files), "findings": []}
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
    wave: str, async_job: bool, mgr: Any, t0: float, inline_return: Any, deep: bool = False,
    emit_telemetry: bool = True, execute_inline_as_async: bool = False,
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
        "mgr": mgr, "t0": t0, "inline_return": inline_return, "deep": deep,
        "emit_telemetry": emit_telemetry, "execute_inline_as_async": execute_inline_as_async,
    }
    if len(risky_items) == 1:
        return _dispatch_gpu_review_1file(risky_item=risky_items[0], **common_kw)
    return _dispatch_gpu_review_multifile(risky_items=risky_items, **common_kw)


def run_review(
    *, repo: str, files: list[str] | None = None, include_git_diff: bool = True, focus: str = "",
    deep: bool = False, async_job: bool = False, api_url: str | None = None,
    gpu_allowed: bool | None = None,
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
        return _reject_sync_deep("apprentice_review", wave)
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

    repo_root = _resolve_repo(repo, files)
    if repo_root is None:
        raise SafetyFirewallError("[MISSING_REPO] `repo` is required for apprentice_review.")

    explicit_files = bool(files)
    context_items = resolve_context_items(files or [], repo_root=repo_root, require_exists=True)
    target_paths = [p for p, _ in context_items] or discover_changed_files(repo_root)
    mgr = get_sprint_manager()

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
                wave=wave, max_diff_chars=MAX_COMPOUND_DIFF_PREVIEW_CHARS,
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
                ho = _gpu_gate_handoff("deep" if deep else req_cap, wave=wave)
                return {
                    "tier": "0-GPU", "cpu_checks": cc, "raw_diff_bytes": 0, "gpu_elapsed_s": 0.0,
                    "gpu_review": {"status": "skipped_0gpu", **risky_scope, "reason": ho["reason"], "findings": []},
                }

            prof = discover_backend(api_url=api_url)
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
                inline_return=_compound_inline_return, deep=deep, emit_telemetry=False,
                execute_inline_as_async=is_async_run,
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
            c_alerts = _repo_validator_alerts(repo_root)
            test_to = min(300.0, max(120.0, SYNC_TURN_BUDGET_S * 3.0)) if is_async_run else SYNC_TURN_BUDGET_S
            return execute_compound_review(
                parsed=parsed,
                wave=wave,
                alerts=c_alerts,
                is_async=is_async_run,
                deep=bool(deep),
                run_cpu_checks_fn=_compound_cpu_checks,
                run_tests_fn=(lambda: run_test_distiller(repo_root, focus=parsed.tests_focus or "tests", timeout_s=test_to)) if parsed.wants_tests else None,
                run_validators_fn=(lambda: run_user_validators(repo_root, list(target_paths), focus=parsed.validators_focus or "validators")) if parsed.wants_validators else None,
                run_gpu_branch_fn=(lambda: _compound_gpu_branch(is_async_run, c_alerts)) if parsed.wants_gpu else None,
            )

        if async_job:
            eff_gpu_ok = is_session_gpu_allowed(mgr.session_id, via_mcp=False) if gpu_allowed is None else bool(gpu_allowed)
            if parsed.wants_gpu and eff_gpu_ok and is_wave_enabled("2", wave=wave):
                async_slots = 1
                if not deep and is_wave_enabled("3A", wave=wave):
                    cached_p = discover_backend(api_url=api_url)
                    if cached_p.state == "ONLINE_READY":
                        async_slots = tier_effective_slots(cached_p, get_tier_profile(cached_p.tier).max_slots)
                sub = mgr.submit_gpu_managed("review[deep+compound]" if deep else "review[compound]", lambda: _run_compound(True), max_slots=async_slots)
                return {
                    **sub, "wave": wave, "mode": "compound", "focus": parsed.normalized_focus,
                    "sub_focuses": list(parsed.sub_focuses), **({"deep": True} if deep else {}),
                }
            sub = mgr.submit_cpu("review[compound]", lambda: _run_compound(True))
            return {
                **sub, "wave": wave, "tier": "0-GPU", "mode": "compound", "focus": parsed.normalized_focus,
                "sub_focuses": list(parsed.sub_focuses),
            }
        return _run_compound(False)

    def _run_cpu_only() -> dict[str, Any]:
        t0 = time.perf_counter()
        alerts = _repo_validator_alerts(repo_root)
        is_focused_run = parsed.wants_tests or parsed.wants_validators
        cpu_checks = run_builtin_cpu_checks(
            repo_root, target_paths, include_git_diff=include_git_diff,
            include_diff_preview=(not is_focused_run or (explicit_files and include_git_diff)),
            scope_diff_to_targets=explicit_files,
        )
        test_timeout_s = min(300.0, max(120.0, SYNC_TURN_BUDGET_S * 3.0)) if async_job else SYNC_TURN_BUDGET_S
        tests_res = run_test_distiller(repo_root, focus=parsed.tests_focus or f_clean, timeout_s=test_timeout_s) if parsed.wants_tests else None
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
        return _finalize_wave0_response(
            resp, tool="review", mode=(f_low.split(":", 1)[0] or "cpu"), status="ok", wave=wave, tier="0-GPU",
            raw_bytes=raw_b, elapsed_s=elapsed_s, verified_count=1 if all_passed else 0,
        )

    if not wants_gpu_critic:
        if async_job:
            sub = mgr.submit_cpu("review", _run_cpu_only)
            return {**sub, "wave": wave, "tier": "0-GPU", "focus": f_low or "cpu"}
        return _run_cpu_only()

    t0 = time.perf_counter()
    alerts = _repo_validator_alerts(repo_root)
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
        return _finalize_wave0_response(
            resp, tool="review", mode=eff_mode, status=status, wave=wave, tier=tier,
            raw_bytes=raw_b, elapsed_s=elapsed_s, verified_count=1 if resp["all_passed"] else 0,
        )

    # GPU critic is architecturally diff-only; intentionally keep include_git_diff=True to avoid LLM retry turns.
    plan = _prepare_gpu_review_plan(
        repo_root=repo_root, target_paths=list(target_paths), explicit_files=explicit_files, wave=wave,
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
        ho = _gpu_gate_handoff("deep" if deep else req_cap, wave=wave)
        return _inline_return(
            "handoff_to_cloud", tier="0-GPU",
            gpu_review={"status": "handoff_to_cloud", **risky_scope, "reason": ho["reason"], "findings": []},
            extra={k: v for k, v in ho.items() if k not in {"status", "tier"}},
        )

    prof = discover_backend(api_url=api_url)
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
        inline_return=_inline_return, deep=deep,
    )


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
            **({"contract": build_inline_contract(wave, eff_t, vram_regime=prof.vram_regime)} if act in {"start", "load"} and prof.state == "ONLINE_READY" else {}),
        }
    if act == "0gpu":
        if not is_wave_enabled("1", wave=wave):
            return {"status": "error", "error": f"Unknown runtime action '{action}'. Use: {', '.join(active_runtime_actions(wave))}."}
        ctrl = set_session_control(target_sid, enabled=True, gpu_enabled=False, forced=False, declined=True)
        return {
            "session_id": target_sid, "status": "ok", "wave": wave, "tier": "0-GPU",
            "enabled": True, "gpu_enabled": False, "control": ctrl,
            "message": "Local GPU paused for this session; 0-GPU tools remain active.",
        }
    if act == "off":
        ctrl = set_session_control(target_sid, enabled=False, gpu_enabled=False, forced=False, declined=True)
        return {
            "session_id": target_sid, "status": "ok", "wave": wave,
            "enabled": False, "gpu_enabled": False, "control": ctrl,
            "message": "Apprentice disabled for this session. Work natively.",
        }
    if act not in {"on", "status"}:
        return {"status": "error", "error": f"Unknown runtime action '{action}'. Use: {', '.join(active_runtime_actions(wave))}."}

    reg_vals, val_err = list_registered_validators()
    sess_metrics = summarize_goal_metrics(session_id=target_sid)
    gate = resolve_gpu_gate()
    if is_wave_enabled("1", wave=wave) and gate != "off":
        prof = discover_backend(api_url=api_url)
        tier_eff, vram_eff = (prof.tier if prof.state == "ONLINE_READY" else "0-GPU"), prof.vram_regime
        p_dict: dict[str, Any] = {**asdict(prof), "wave": wave}
    else:
        tier_eff, vram_eff = "0-GPU", "full_vram"
        p_dict = wave0_profile_dict(wave)

    if act == "on":
        allow_g = (gate != "off") and is_wave_enabled("1", wave=wave)
        own_pid = os.getpid() if not (session_id or "").strip() else None
        ctrl = set_session_control(target_sid, enabled=True, gpu_enabled=allow_g, forced=bool(user_confirmed) and allow_g, declined=False, pid=own_pid)
        return {
            "session_id": target_sid, "status": "ok", "wave": wave, "tier": tier_eff,
            **({"vram_regime": vram_eff} if vram_eff == "degraded_offload" and tier_eff != "0-GPU" else {}),
            "enabled": True, "gpu_enabled": allow_g, "gpu_gate": gate, "forced": bool(ctrl.get("forced")),
            "contract": build_inline_contract(wave, tier_eff, validators=reg_vals, vram_regime=vram_eff),
            **({"validator_config_error": val_err} if val_err else {}),
            "ledger": format_conversation_ledger(p_dict, sess_metrics),
        }

    metrics = summarize_goal_metrics()
    return {
        "status": "ok", "wave": wave, "tier": tier_eff, "gpu_gate": gate,
        "gpu_enabled": is_session_gpu_allowed(target_sid, via_mcp=True),
        "profile": p_dict, "control": get_session_control(target_sid),
        "registered_validators": reg_vals, **({"validator_config_error": val_err} if val_err else {}),
        "session_metrics": sess_metrics, "goal_metrics": metrics,
        **({"active_jobs": mgr.list_jobs()} if is_wave_enabled("2", wave=wave) else {}),
        "ledger_line": format_ledger_status_line(p_dict, metrics),
        "session_ledger_line": format_ledger_status_line(p_dict, sess_metrics, session_only=True),
        "conversation_ledger": format_conversation_ledger(p_dict, sess_metrics),
    }
