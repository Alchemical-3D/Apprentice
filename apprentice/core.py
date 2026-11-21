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
import os
import re
import threading
import time
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable

from .backends import (
    ModelProfile,
    calibrate_profile,
    chat_completion,
    discover_backend,
    get_effective_slots,
    record_profile_timeout,
    run_lifecycle_action,
)
from .grounding import (
    extract_fenced_code,
    parse_structured_response,
    redact_secrets,
    run_deterministic_review_checks,
    validate_staged_file,
    verify_grounded_items,
)
from .planner import (
    LOG_EXTENSIONS,
    OUTLINE_EXTENSIONS,
    ExecutionPlan,
    build_code_outline,
    build_execution_plan,
    capture_git_diff,
    discover_changed_files,
    discover_untracked_files,
    estimate_tokens,
    extract_surgical_hunk,
    sieve_log_text,
)
from .safety import (
    SafetyFirewallError,
    inspect_path_security,
    is_path_within,
    resolve_context_items,
    resolve_staging_dir,
)
from .sprint import (
    format_conversation_ledger,
    format_ledger_status_line,
    get_sprint_manager,
    record_telemetry_event,
    summarize_goal_metrics,
)

SYNC_TURN_BUDGET_S = float(os.environ.get("APPRENTICE_SYNC_BUDGET_S", "65.0") or "65.0")
_VALID_READ_MODES = frozenset({"auto", "answer", "map", "outline", "sieve"})
_OUTLINE_HINT_RE = re.compile(r"\b(?:outline|symbols?|functions?|classes|methods?|sections?|headings?|toc|table of contents|structure|signatures?)\b", re.I)
_SEMANTIC_BLOCK_RE = re.compile(r"\b(?:why|bug|defect|error|fail|security|audit|review|explain|how|compare|diff|trace|contract|fix|issue|risk|leak|race|bypass)\b", re.I)
_ANSWER_HINT_RE = re.compile(r"(?:^(?:where|what|which|when|is|are|does|do|find|locate|check|get|return|show)\b|\?)", re.I)
_READ_CACHE_LOCK = threading.Lock()
_READ_CACHE: dict[str, dict[str, Any]] = {}
_READ_CACHE_MAX = 64

READ_SYSTEM_PROMPT = (
    "You are Apprentice, a precise local engineering extraction sidecar. "
    "Output ONLY one compact minified single-line JSON object (no indentation/markdown fence) matching:\n"
    '{"summary":"<1-2 crisp sentences>","items":[{"file":"<exact label from === FILE:>",'
    '"start_line":<int>,"end_line":<int>,'
    '"quote":"<short contiguous verbatim substring (<=80 chars), NO ellipses, NO line-number prefix>",'
    '"finding":"<concise fact/answer (<=18 words)>","severity":"info|warn|error"}],'
    '"open_questions":["[TBD: <missing detail>]"]}\n'
    "Rules: Honor the stated item LIMIT strictly. Cite ONLY visible `N: ...` line numbers. Never invent values. "
    "On CHUNK X/Y extract only visible lines and omit `[TBD: not in this chunk]` filler."
)

DRAFT_SYSTEM_PROMPT = (
    "You are Apprentice, a fast local engineering drafting sidecar. "
    "Return ONLY ONE complete fenced code block (```python ... ``` or matching target file type) "
    "with zero extra prose outside the fence. "
    "Use ONLY imports, symbols, and signatures verified in the provided context or Python stdlib; "
    "never invent missing classes or keyword arguments. "
    "Keep code compact and dense (~90-140 lines unless more is explicitly required; omit test method docstrings and verbose filler). "
    "When reading repo data files (e.g. config/*.yaml), resolve via Path.cwd() first (falling back to Path(__file__).resolve().parent) so staged smoke tests work cleanly. "
    "Follow stated framework, isolation constraints, and acceptance cases strictly; never add real wall-clock sleeps."
)

REVIEW_SYSTEM_PROMPT = (
    "You are Apprentice Second-Eyes, a high-precision engineering defect critic. "
    "Report ONLY concrete 'warn' or 'error' defects: logic bugs, safety/security hazards, "
    "contract/schema mismatches, or broken edge cases. Omit style praise and 'info' commentary. "
    "Output ONLY one compact minified single-line JSON object (no indentation/markdown fence) matching:\n"
    '{"summary":"<1-2 crisp sentences>","items":[{"file":"<exact label>","start_line":<int>,"end_line":<int>,'
    '"quote":"<short contiguous verbatim substring (<=80 chars), NO ellipses, NO line-number prefix>",'
    '"finding":"<concrete defect or risk (<=18 words)>","severity":"warn|error"}],'
    '"open_questions":["[TBD: <item>]"]}\n'
    "Rules: Return at most 6 concrete defects. Cite ONLY visible `N: ...` lines. "
    "On CHUNK X/Y omit `[TBD: not in this chunk]` filler. If no real defects exist, return \"items\":[]."
)

RETRY_HINT = (
    "Keep any completed findings; retry only remaining items/uncovered_slices with narrower #L slices "
    "or async_job=True (check apprentice_runtime(action='status') if repeated)."
)


def clear_read_cache() -> None:
    with _READ_CACHE_LOCK:
        _READ_CACHE.clear()


def _read_cache_key(
    profile: ModelProfile, eff_mode: str, deep: bool, task: str,
    context_items: list[tuple[Path, tuple[int, int] | None]], repo_root: Path | None, is_async: bool = False,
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
    raw = json.dumps([eff_mode, deep, is_async, profile.cache_key(), str(repo_root or ""), task.strip(), sorted(sig_files)], separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _cache_get(key: str | None) -> dict[str, Any] | None:
    if not key:
        return None
    with _READ_CACHE_LOCK:
        hit = _READ_CACHE.pop(key, None)
        if hit is not None:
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
    if len(context_items) == 1:
        p0, sl0 = context_items[0]
        try:
            sz = p0.stat().st_size
        except OSError:
            sz = 0
        if (
            sl0 is None and p0.suffix.lower() in OUTLINE_EXTENSIONS and 4096 <= sz <= 10240
            and _OUTLINE_HINT_RE.search(task) and not _SEMANTIC_BLOCK_RE.search(task)
        ):
            return "outline"
    if _ANSWER_HINT_RE.search(task.strip()) and not re.search(r"\b(?:all|every|each|list|enumerate)\b", task, re.I):
        return "answer"
    return "map"


def _adaptive_read_budget(raw_bytes: int, eff_mode: str, deep: bool, plan_max_out: int) -> tuple[int, int]:
    """Return (max_items, max_output_tokens) with prompt item caps + truncation-safe JSON ceilings."""
    if deep:
        return 10, plan_max_out
    if eff_mode == "answer":
        return 2, min(plan_max_out, 768)
    if raw_bytes <= 6144:
        return 3, min(plan_max_out, 896)
    if raw_bytes <= 15360:
        return 5, min(plan_max_out, 1152)
    return 7, min(plan_max_out, 1536)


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
    grounding_items: list[dict[str, Any]],
    context_items: list[tuple[Path, tuple[int, int] | None]],
    repo_root: Path | None,
    *,
    eff_mode: str,
    raw_bytes: int,
) -> dict[str, Any] | None:
    """Attach a <=24L verbatim surgical snippet so cloud can skip read_file zoom."""
    verified = [it for it in grounding_items if it.get("verified")]
    if not verified or not (eff_mode == "answer" or (len(verified) <= 2 and raw_bytes <= 15360)):
        return None
    by_lbl: dict[str, Path] = {}
    for p, _ in context_items:
        by_lbl[p.name] = p
        if repo_root is not None and is_path_within(p, repo_root):
            by_lbl[p.resolve(strict=False).relative_to(repo_root.resolve(strict=False)).as_posix()] = p
    for it in verified:
        s, e = int(it.get("start_line") or 0), int(it.get("end_line") or 0)
        fp = by_lbl.get(str(it.get("file") or ""))
        if not fp or s < 1 or e < s or (e - s + 1) > 24:
            continue
        hs = max(1, s - 2)
        hunk, he = "", e
        for cand_s, cand_e in ((hs, e + 2), (hs, e), (s, e)):
            if (cand_e - cand_s + 1) <= 24:
                txt = extract_surgical_hunk(fp, cand_s, cand_e, max_lines=24)
                if txt:
                    hs, he, hunk = cand_s, cand_e, txt
                    break
        if hunk and len(hunk) <= 1600:
            return {"file": str(it["file"]), "lines": f"L{hs}-L{he}", "text": redact_secrets(hunk)}
    return None


def _compute_honest_read_metrics(
    raw_bytes: int,
    *,
    parsed_chunks: int,
    tot_cnt: int,
    resp_wire_obj: dict[str, Any],
    eff_mode: str,
    has_snippet: bool,
    is_async: bool,
) -> dict[str, Any]:
    """Honest net & quota-weighted accounting (3.5 B/tok baseline minus wire, call overhead, & expected zoom)."""
    frac_bytes = int(raw_bytes * (parsed_chunks / max(1, tot_cnt))) if parsed_chunks > 0 else 0
    native_base = (int(frac_bytes / 3.5) + 45) if parsed_chunks > 0 else 0
    wire_bytes = len(json.dumps(resp_wire_obj, separators=(",", ":"), ensure_ascii=False).encode("utf-8")) + 320
    wire_tok = math.ceil(wire_bytes / 3.4) + (160 if is_async else 75)
    zoom_tok = 0 if (eff_mode in {"sieve", "answer", "review"} or has_snippet) else min(native_base, 450)
    net_tok = (native_base - wire_tok - zoom_tok) if parsed_chunks > 0 else 0
    net_pct = round(100.0 * net_tok / native_base, 1) if native_base > 0 else None
    return {
        "native_baseline_tokens": native_base, "wire_bytes": wire_bytes,
        "net_tokens_saved": net_tok, "weighted_tokens_saved": net_tok, "net_savings_pct": net_pct,
        "cloud_tokens_saved_est": max(0, net_tok), "cloud_baseline_tokens_est": native_base, "offload_savings_pct": net_pct,
    }


def _execute_cpu_fast_read(
    profile: ModelProfile,
    *,
    eff_mode: str,
    context_items: list[tuple[Path, tuple[int, int] | None]],
    repo_root: Path | None,
    is_async: bool,
    emit_telemetry: bool,
) -> dict[str, Any]:
    """Pure-Python (<5ms, 0 GPU) outline or log sieve path with secret redaction & honest metrics."""
    t0 = time.perf_counter()
    items_out: list[str] = []
    summaries: list[str] = []
    total_raw = 0
    single_file = None
    seen_files: list[str] = []
    for p, lslice in context_items:
        try:
            res = build_code_outline(p, repo_root=repo_root, include_doc=(len(context_items) < 3)) if eff_mode == "outline" else sieve_log_text(p, repo_root=repo_root)
        except ValueError as exc:
            if "[FILE_TOO_LARGE]" in str(exc):
                if emit_telemetry:
                    record_telemetry_event({"tool": "read", "mode": eff_mode, "status": "handoff_to_cloud", "deep": False, "tier": profile.tier})
                return {"status": "handoff_to_cloud", "reason": str(exc), "profile": {"model_id": profile.model_id, "tier": profile.tier, "context_length": profile.context_length}}
            raise
        total_raw += int(res["raw_bytes"])
        lbl = str(res["file"])
        seen_files.append(lbl)
        summaries.append(redact_secrets(str(res["summary"])))
        raw_items = [redact_secrets(x) for x in res["items"]]
        if eff_mode == "outline" and lslice is not None:
            sl, el = lslice
            raw_items = [x for x in raw_items if (m := re.match(r"^L(\d+)(?:-(\d+))?", x)) and int(m.group(2) or m.group(1)) >= sl and int(m.group(1)) <= el]
        if len(context_items) == 1:
            items_out.extend(raw_items)
        else:
            items_out.extend(f"{lbl}#{x}" for x in raw_items)
    if len(set(seen_files)) == 1:
        single_file = seen_files[0]
    elapsed_s = round(time.perf_counter() - t0, 4)
    resp: dict[str, Any] = {
        "status": "ok", "mode": eff_mode, "summary": " ".join(summaries).strip(),
        **({"file": single_file} if single_file else {}),
        "items": items_out, "open_questions": [],
        "grounding": {
            "parsed_json": True, "verified_count": len(items_out), "flagged_count": 0,
            "verified_pct": 100.0 if items_out else None, "verify_ms": round(elapsed_s * 1000.0, 2),
        },
    }
    honest = _compute_honest_read_metrics(
        total_raw, parsed_chunks=1, tot_cnt=1, resp_wire_obj=resp, eff_mode=eff_mode, has_snippet=False, is_async=is_async
    )
    resp["metrics"] = {
        "elapsed_s": elapsed_s, "gpu_elapsed_s": 0.0, "chunks": 1, "chunks_done": 1,
        "raw_input_bytes": total_raw, "prompt_tokens": 0, "completion_tokens": 0, "saw_thinking": False,
        "mode": eff_mode, "model_id": profile.model_id, "tier": profile.tier, "deep": False, **honest,
    }
    if emit_telemetry:
        record_telemetry_event({
            "tool": "read", "mode": eff_mode, "status": "ok", "deep": False, "tier": profile.tier,
            "model_id": profile.model_id, "chunks": 1, "completed_chunks": 1,
            "elapsed_s": elapsed_s, "gpu_elapsed_s": 0.0, "prompt_tokens": 0, "completion_tokens": 0,
            "verified_count": len(items_out), "flagged_count": 0,
            **{k: honest[k] for k in ("net_tokens_saved", "weighted_tokens_saved", "native_baseline_tokens", "cloud_tokens_saved_est", "cloud_baseline_tokens_est")},
        })
    return resp


def _sync_budget_s() -> float:
    try:
        return max(15.0, float(os.environ.get("APPRENTICE_SYNC_BUDGET_S", str(SYNC_TURN_BUDGET_S)) or SYNC_TURN_BUDGET_S))
    except ValueError:
        return SYNC_TURN_BUDGET_S


def _turn_budget_margin(latencies: list[float]) -> float:
    """Remaining-budget margin before starting another sync chunk/subtask (capped at 22s)."""
    avg_s = (sum(latencies) / len(latencies)) if latencies else 22.0
    return max(12.0, min(22.0, avg_s * 0.75))


def _with_sync_gpu_gate(deep: bool, fn: Callable[[], dict[str, Any]]) -> dict[str, Any]:
    """Acquire outer foreground GPU batch gate once (never recursively) with busy fail-fast."""
    mgr = get_sprint_manager()
    wait_cap = max(25.0, min(45.0, _sync_budget_s() * 0.60))
    ok, owner = mgr.acquire_gpu_batch(priority=0, is_deep=deep, timeout_s=wait_cap)
    if not ok:
        record_telemetry_event({"tool": "gate", "status": "busy", "deep": deep})
        return {
            "status": "busy",
            "error": f"Local GPU gate occupied by active {owner} job past {wait_cap:.0f}s wait cap.",
            "active_jobs": mgr.list_jobs(),
            "retry_hint": "Pass async_job=True to queue behind the active job, or call apprentice_runtime(action='collect').",
        }
    try:
        return fn()
    finally:
        mgr.release_gpu_batch()


def _run_chunks_bounded(
    profile: ModelProfile,
    plan: ExecutionPlan,
    *,
    system_prompt: str,
    build_user_msg: Callable[[int], str],
    deep: bool,
    workers: int,
    turn_deadline: float | None = None,
    ema_workers: int = 1,
) -> dict[str, Any]:
    """Execute planned chunks via FIRST_COMPLETED dispatch gate with partial-safe collection."""
    n = len(plan.chunks)
    eff_w = 1 if (deep or n <= 1) else max(1, min(workers, n))
    per_req_to = max(150.0, min(240.0, plan.predicted_eta_s * 1.8 + 30.0)) if deep else max(50.0, min(90.0, plan.predicted_eta_s * 1.8 + 18.0))
    results: dict[int, dict[str, Any]] = {}
    errors: list[dict[str, Any]] = []
    uncovered: list[str] = []
    completed_lat: list[float] = []
    next_idx = 0
    stop_reason: str | None = None

    def _one(idx: int) -> dict[str, Any]:
        req_to = per_req_to
        if turn_deadline is not None and not deep and idx > 0:
            req_to = max(20.0, min(req_to, turn_deadline - time.perf_counter() + 10.0))
        return chat_completion(
            profile, system_prompt=system_prompt, user_prompt=build_user_msg(idx),
            max_tokens=plan.max_output_tokens, deep=deep, timeout_s=req_to, workers=max(eff_w, ema_workers),
        )

    with ThreadPoolExecutor(max_workers=eff_w) as ex:
        in_flight: dict[Future[dict[str, Any]], int] = {}

        def _launch() -> None:
            nonlocal next_idx, stop_reason
            while next_idx < n and len(in_flight) < eff_w:
                if turn_deadline is not None and not deep and len(results) >= 1:
                    if (turn_deadline - time.perf_counter()) < _turn_budget_margin(completed_lat):
                        stop_reason = "turn_budget"
                        return
                idx = next_idx
                next_idx += 1
                in_flight[ex.submit(_one, idx)] = idx

        _launch()
        while in_flight:
            done, _ = wait(list(in_flight.keys()), return_when=FIRST_COMPLETED)
            for fut in done:
                idx = in_flight.pop(fut)
                try:
                    cr = fut.result()
                    results[idx] = {**cr, "chunk_idx": idx}
                    completed_lat.append(float(cr.get("elapsed_s") or 20.0))
                except Exception as exc:
                    err_s = str(exc)
                    is_to = "timed out" in err_s.lower()
                    errors.append({"chunk": idx + 1, "status": "timeout" if is_to else "error", "error": err_s})
                    uncovered.extend(plan.chunks[idx].slices)
                    if is_to:
                        record_profile_timeout(profile, prompt_tokens=plan.chunks[idx].est_tokens, elapsed_s=per_req_to, workers=max(eff_w, ema_workers))
            _launch()

    for rem_i in range(next_idx, n):
        uncovered.extend(plan.chunks[rem_i].slices)

    return {
        "results": [results[i] for i in sorted(results)],
        "chunks_done": len(results),
        "chunks_total": n,
        "errors": errors,
        "uncovered_slices": list(dict.fromkeys(uncovered)),
        "stop_reason": stop_reason or (errors[0]["status"] if errors else None),
    }


def _resolve_repo(repo: str | None) -> Path | None:
    if not repo or not repo.strip():
        return None
    p = Path(repo).expanduser().resolve(strict=False)
    sec = inspect_path_security(p)
    if sec:
        raise SafetyFirewallError(f"[SAFETY_FIREWALL] {sec}")
    if not p.is_dir():
        raise SafetyFirewallError(f"[MISSING_REPO] Repository directory not found: {p}")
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
            all_items.extend(parsed["items"])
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

    virtual_sources = {"working_tree.patch": diff_txt.splitlines()} if diff_txt.strip() else {}
    grounding = verify_grounded_items(
        all_items, source_paths=source_paths, repo_root=repo_root, virtual_sources=virtual_sources
    )
    done_cnt, tot_cnt = run_out["chunks_done"], run_out["chunks_total"]
    fail_reason = "context_truncated_by_server" if ctx_truncated else "invalid_json"
    if done_cnt == tot_cnt and not run_out["errors"] and parse_ok:
        status, stop_reason = "ok", None
    elif parsed_chunks > 0:
        status = "partial"
        stop_reason = run_out["stop_reason"] or (fail_reason if not parse_ok else "partial")
    else:
        stop_reason = run_out["stop_reason"] or (fail_reason if not parse_ok else "error")
        status = stop_reason if (done_cnt == 0 and run_out["errors"]) else "error"

    summary_txt = redact_secrets(" ".join(summaries).strip() or (
        "Server silently truncated prompt context." if ctx_truncated
        else ("Model output was not valid structured JSON." if not parse_ok else "")
    ))

    return {
        "status": status, "stop_reason": stop_reason, "summary": summary_txt, "grounding": grounding,
        "parse_ok": parse_ok, "parsed_chunks": parsed_chunks, "context_truncated_by_server": ctx_truncated,
        "open_questions": list(dict.fromkeys(redact_secrets(q) for q in open_qs)),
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
    profile: ModelProfile,
    *,
    task: str,
    mode: str = "auto",
    files: list[str] | None = None,
    repo: str | None = None,
    include_git_diff: bool = False,
    deep: bool = False,
    is_async: bool = False,
    inner_workers: int | None = None,
    ema_workers: int = 1,
    turn_deadline: float | None = None,
    emit_telemetry: bool = True,
) -> dict[str, Any]:
    repo_root = _resolve_repo(repo)
    context_items = resolve_context_items(files or [], repo_root=repo_root, require_exists=True)
    eff_mode = _resolve_read_mode(mode, task, context_items, include_git_diff, deep)

    cache_key = None if include_git_diff else _read_cache_key(profile, eff_mode, deep, task, context_items, repo_root, is_async)
    cached = _cache_get(cache_key)
    if cached is not None:
        cached["cached"] = True
        if isinstance(cached.get("metrics"), dict):
            cached["metrics"]["elapsed_s"] = 0.0
            cached["metrics"]["gpu_elapsed_s"] = 0.0
            cached["metrics"]["cached"] = True
        if emit_telemetry:
            g = cached.get("grounding") or {}
            record_telemetry_event({
                "tool": "read", "mode": eff_mode, "status": "ok", "deep": deep, "cached": True,
                "tier": profile.tier, "model_id": profile.model_id, "elapsed_s": 0.0, "gpu_elapsed_s": 0.0,
                "verified_count": g.get("verified_count", 0), "flagged_count": g.get("flagged_count", 0),
                "net_tokens_saved": 0, "weighted_tokens_saved": 0, "native_baseline_tokens": 0,
                "cloud_tokens_saved_est": 0, "cloud_baseline_tokens_est": 0,
            })
        return cached

    if eff_mode in {"outline", "sieve"} and context_items and not include_git_diff:
        fast_resp = _execute_cpu_fast_read(
            profile, eff_mode=eff_mode, context_items=context_items, repo_root=repo_root,
            is_async=is_async, emit_telemetry=emit_telemetry,
        )
        _cache_put(cache_key, fast_resp)
        return fast_resp

    diff_txt = capture_git_diff(repo_root) if (include_git_diff and repo_root is not None) else ""
    eff_slots = inner_workers if inner_workers is not None else get_effective_slots(profile, deep=deep)
    plan = build_execution_plan(
        profile, prompt=task, context_items=context_items, repo_root=repo_root,
        include_git_diff=include_git_diff, deep=deep, precomputed_diff=diff_txt, multi_slot=(max(eff_slots, ema_workers) > 1),
    )
    if not plan.allowed:
        if emit_telemetry:
            record_telemetry_event({"tool": "read", "mode": eff_mode, "status": "handoff_to_cloud", "deep": deep, "tier": profile.tier})
        return {"status": "handoff_to_cloud", "reason": plan.handoff_reason, "profile": {"model_id": profile.model_id, "tier": profile.tier, "context_length": profile.context_length}}

    max_items, adapt_max_out = _adaptive_read_budget(plan.raw_input_bytes, eff_mode, deep, plan.max_output_tokens)
    plan.max_output_tokens = adapt_max_out
    t0 = time.perf_counter()

    def _msg(i: int) -> str:
        ch = plan.chunks[i]
        src = f"SOURCE CONTEXT:\n{ch.text}\n\n" if ch.text else ""
        chk = f"CHUNK: {ch.chunk_index}/{ch.total_chunks}\n" if ch.total_chunks > 1 else ""
        return f"{src}{chk}LIMIT: Return at most {max_items} concise highest-signal items.\nTASK: {task}\n"

    run_out = _run_chunks_bounded(
        profile, plan, system_prompt=READ_SYSTEM_PROMPT, build_user_msg=_msg,
        deep=deep, workers=eff_slots, turn_deadline=turn_deadline, ema_workers=ema_workers,
    )
    col = _collect_structured_chunks(
        plan, run_out, source_paths=[p for p, _ in context_items], repo_root=repo_root, diff_txt=diff_txt
    )
    elapsed_s = round(time.perf_counter() - t0, 3)
    grounding = col["grounding"]
    raw_items = grounding["items"]
    uniq_files = {str(it.get("file") or "") for it in raw_items if it.get("file")}
    single_file = next(iter(uniq_files)) if len(uniq_files) == 1 else None
    compact_items = _compact_items(raw_items, single_file=single_file)
    snippet = (
        _extract_top_snippet(raw_items, context_items, repo_root, eff_mode=eff_mode, raw_bytes=plan.raw_input_bytes)
        if col["status"] in {"ok", "partial"}
        else None
    )

    resp: dict[str, Any] = {
        "status": col["status"], "mode": eff_mode, "summary": col["summary"],
        **({"file": single_file} if single_file else {}),
        "items": compact_items, "open_questions": col["open_questions"],
        **({"snippet": snippet} if snippet else {}),
        "grounding": {
            "parsed_json": col["parse_ok"], "verified_count": grounding["verified_count"],
            "flagged_count": grounding["flagged_count"], "verified_pct": grounding["verified_pct"],
            "verify_ms": grounding["elapsed_ms"],
        },
    }
    _attach_chunk_errors(resp, col)
    if not include_git_diff and len(context_items) == 1 and plan.raw_input_bytes < 3072:
        resp["hint"] = "native_cheaper"

    honest = _compute_honest_read_metrics(
        plan.raw_input_bytes, parsed_chunks=col["parsed_chunks"], tot_cnt=col["tot_cnt"],
        resp_wire_obj=resp, eff_mode=eff_mode, has_snippet=bool(snippet), is_async=is_async,
    )
    resp["metrics"] = {
        "elapsed_s": elapsed_s, "gpu_elapsed_s": elapsed_s, "chunks": col["tot_cnt"], "chunks_done": col["done_cnt"],
        "raw_input_bytes": plan.raw_input_bytes, "prompt_tokens": col["prompt_tokens"],
        "completion_tokens": col["completion_tokens"], "saw_thinking": any(cr.get("saw_thinking") for cr in run_out["results"]),
        "mode": eff_mode, "model_id": profile.model_id, "tier": profile.tier, "deep": deep, **honest,
    }
    if emit_telemetry:
        record_telemetry_event({
            "tool": "read", "mode": eff_mode, "status": col["status"], "deep": deep, "tier": profile.tier,
            "model_id": profile.model_id, "chunks": col["tot_cnt"], "completed_chunks": col["done_cnt"],
            "elapsed_s": elapsed_s, "gpu_elapsed_s": elapsed_s, "prompt_tokens": col["prompt_tokens"],
            "completion_tokens": col["completion_tokens"],
            "verified_count": grounding["verified_count"], "flagged_count": grounding["flagged_count"],
            **{k: honest[k] for k in ("net_tokens_saved", "weighted_tokens_saved", "native_baseline_tokens", "cloud_tokens_saved_est", "cloud_baseline_tokens_est")},
        })
    if col["status"] == "ok":
        _cache_put(cache_key, resp)
    return resp


def run_read(
    *,
    task: str = "",
    mode: str = "auto",
    tasks: list[dict[str, Any]] | None = None,
    files: list[str] | None = None,
    repo: str | None = None,
    include_git_diff: bool = False,
    deep: bool = False,
    async_job: bool = False,
    api_url: str | None = None,
) -> dict[str, Any]:
    """Map, extract, or sieve files/slices/diffs — supports CPU fast-paths & 1-turn Agile-Sprint `tasks=[...]`."""
    m_norm = (mode or "auto").strip().lower()
    if m_norm not in _VALID_READ_MODES:
        raise ValueError(f"Unknown mode '{mode}'. Use: auto, answer, map, outline, sieve.")

    # Pure-CPU outline/sieve (explicit OR auto-resolved) bypasses GPU gate and works OFFLINE (even with omitted task)
    if not tasks and not async_job and files and not include_git_diff and not deep:
        rr = _resolve_repo(repo)
        ci = resolve_context_items(files, repo_root=rr, require_exists=True)
        pre_m = _resolve_read_mode(m_norm, task or "", ci, False, False)
        if pre_m in {"outline", "sieve"}:
            prof_cpu = discover_backend(api_url=api_url, timeout_s=0.15)
            return _execute_single_read(
                prof_cpu, task=task or pre_m, mode=pre_m, files=files, repo=repo,
                include_git_diff=False, deep=False, is_async=False,
            )

    profile = discover_backend(api_url=api_url)
    if profile.state != "ONLINE_READY":
        return {"status": profile.state.lower(), "error": profile.error or f"Backend is {profile.state}", "profile": asdict(profile)}

    mgr = get_sprint_manager()
    eff_slots = get_effective_slots(profile, deep=deep)

    if tasks:
        if async_job:
            batch_items = []
            for idx, item in enumerate(tasks, start=1):
                st, sm = str(item.get("task") or task).strip(), str(item.get("mode") or m_norm)
                sf, sr = (item.get("files") if item.get("files") is not None else files), (item.get("repo") or repo)
                sd, sdp = bool(item.get("include_git_diff", include_git_diff)), bool(item.get("deep", deep))
                batch_items.append((
                    f"read[{idx}]",
                    lambda ow, st=st, sm=sm, sf=sf, sr=sr, sd=sd, sdp=sdp: _execute_single_read(
                        profile, task=st, mode=sm, files=sf, repo=sr, include_git_diff=sd, deep=sdp,
                        is_async=True, inner_workers=(1 if ow > 1 else None), ema_workers=ow,
                    ),
                    sdp,
                ))
            submitted = mgr.submit_batch(batch_items, max_slots=eff_slots, get_slots=lambda d: get_effective_slots(profile, deep=d))
            return {"status": "sprint_submitted", "job_ids": [j["job_id"] for j in submitted], "jobs": submitted, "max_slots": eff_slots, "tier": profile.tier}

        def _sync_fanout() -> dict[str, Any]:
            t0 = time.perf_counter()
            deadline = t0 + _sync_budget_s()
            workers = 1 if deep else max(1, min(eff_slots, len(tasks)))
            results: dict[int, dict[str, Any]] = {}
            lat_list: list[float] = []
            next_i = 0
            stop_reason: str | None = None

            def _exec(i: int) -> dict[str, Any]:
                it = tasks[i]
                return _execute_single_read(
                    profile, task=str(it.get("task") or task).strip(), mode=str(it.get("mode") or m_norm),
                    files=it.get("files") if it.get("files") is not None else files,
                    repo=it.get("repo") or repo, include_git_diff=bool(it.get("include_git_diff", include_git_diff)),
                    deep=bool(it.get("deep", deep)), is_async=False, inner_workers=(1 if workers > 1 else None),
                    ema_workers=workers, turn_deadline=deadline, emit_telemetry=False,
                )

            with ThreadPoolExecutor(max_workers=workers) as ex:
                in_flight: dict[Future[dict[str, Any]], int] = {}

                def _launch() -> None:
                    nonlocal next_i, stop_reason
                    while next_i < len(tasks) and len(in_flight) < workers:
                        if not deep and len(results) >= 1:
                            if (deadline - time.perf_counter()) < _turn_budget_margin(lat_list):
                                stop_reason = "turn_budget"
                                return
                        idx = next_i
                        next_i += 1
                        in_flight[ex.submit(_exec, idx)] = idx

                _launch()
                while in_flight:
                    done, _ = wait(list(in_flight.keys()), return_when=FIRST_COMPLETED)
                    for fut in done:
                        idx = in_flight.pop(fut)
                        try:
                            r = fut.result()
                            results[idx] = r
                            lat_list.append(float((r.get("metrics") or {}).get("elapsed_s") or 20.0))
                        except Exception as exc:
                            es = str(exc)
                            results[idx] = {"status": "timeout" if "timed out" in es.lower() else "error", "error": es, "retry_hint": RETRY_HINT}
                    _launch()

            ordered = [results[i] for i in sorted(results)]
            ok_cnt = sum(1 for r in ordered if r.get("status") == "ok")
            part_cnt = sum(1 for r in ordered if r.get("status") == "partial")
            remaining = sorted(set(list(range(next_i, len(tasks))) + [i for i, r in results.items() if r.get("status") != "ok"]))
            status = "ok" if (ok_cnt == len(tasks) and not remaining) else ("partial" if (ok_cnt + part_cnt) > 0 else (ordered[0].get("status", "error") if ordered else "error"))
            elapsed_s = round(time.perf_counter() - t0, 3)
            net_tok = sum(int((r.get("metrics") or {}).get("net_tokens_saved") or 0) for r in ordered)
            wtok = sum(int((r.get("metrics") or {}).get("weighted_tokens_saved") or 0) for r in ordered)
            nat_base = sum(int((r.get("metrics") or {}).get("native_baseline_tokens") or 0) for r in ordered)
            gpu_s = elapsed_s if any(float((r.get("metrics") or {}).get("gpu_elapsed_s") or 0.0) > 0.0 for r in ordered) else 0.0
            vc = sum(int((r.get("grounding") or {}).get("verified_count") or 0) for r in ordered)
            fc = sum(int((r.get("grounding") or {}).get("flagged_count") or 0) for r in ordered)
            record_telemetry_event({
                "tool": "read", "mode": m_norm, "status": status, "deep": deep, "tier": profile.tier,
                "model_id": profile.model_id, "subtasks": len(tasks), "completed": ok_cnt,
                "elapsed_s": elapsed_s, "gpu_elapsed_s": gpu_s, "net_tokens_saved": net_tok,
                "weighted_tokens_saved": wtok, "native_baseline_tokens": nat_base,
                "cloud_tokens_saved_est": max(0, net_tok), "cloud_baseline_tokens_est": nat_base,
                "verified_count": vc, "flagged_count": fc,
            })
            out: dict[str, Any] = {
                "status": status, "sprint_count": len(ordered), "total_tasks": len(tasks),
                "parallel_slots": workers, "elapsed_s": elapsed_s, "results": ordered,
            }
            if remaining:
                out["remaining_tasks"] = remaining
                out["stop_reason"] = stop_reason or status
                out["retry_hint"] = RETRY_HINT
            return out

        return _with_sync_gpu_gate(deep, _sync_fanout)

    if not task.strip():
        raise ValueError("Either `task` or `tasks` must be provided to apprentice_read.")
    if async_job:
        return mgr.submit(
            "read",
            lambda: _execute_single_read(
                profile, task=task, mode=m_norm, files=files, repo=repo,
                include_git_diff=include_git_diff, deep=deep, is_async=True,
            ),
            max_slots=eff_slots, exclusive=deep,
        )
    return _with_sync_gpu_gate(
        deep,
        lambda: _execute_single_read(
            profile, task=task, mode=m_norm, files=files, repo=repo, include_git_diff=include_git_diff,
            deep=deep, is_async=False, turn_deadline=time.perf_counter() + _sync_budget_s(),
        ),
    )


def _execute_draft(
    profile: ModelProfile,
    *,
    target_file: str,
    prompt: str,
    context_files: list[str] | None = None,
    repo: str | None = None,
    staging_dir: str | None = None,
    smoke_cmd: list[str] | str | None = None,
    is_async: bool = False,
) -> dict[str, Any]:
    repo_root = _resolve_repo(repo)
    stage_root = resolve_staging_dir(staging_dir, repo_root=repo_root)
    safe_name = Path(target_file).name
    if not safe_name or safe_name in {".", ".."}:
        raise SafetyFirewallError(f"[STAGING_UNSAFE] Invalid target_file: {target_file!r}")
    out_path = (stage_root / safe_name).resolve(strict=False)
    if not is_path_within(out_path, stage_root):
        raise SafetyFirewallError(f"[STAGING_UNSAFE] Staged output escapes staging_dir: {target_file!r}")
    sec = inspect_path_security(out_path)
    if sec:
        raise SafetyFirewallError(f"[SAFETY_FIREWALL] {sec}")

    context_items = resolve_context_items(context_files or [], repo_root=repo_root, require_exists=True)
    plan = build_execution_plan(
        profile,
        prompt=prompt,
        context_items=context_items,
        repo_root=repo_root,
        include_git_diff=False,
        deep=False,  # Drafting always stays on fast STANDARD
        single_shot=True,
    )
    if not plan.allowed:
        return {"status": "handoff_to_cloud", "reason": plan.handoff_reason}

    t0 = time.perf_counter()
    dropped_slices = [s for ch in plan.chunks[1:] for s in ch.slices] if len(plan.chunks) > 1 else []
    user_msg = f"TARGET FILE: {safe_name}\nTASK: {prompt}\n"
    if plan.chunks and plan.chunks[0].text:
        user_msg += f"\nREFERENCE CONTEXT:\n{plan.chunks[0].text}\n"

    avail_out = max(plan.max_output_tokens, profile.context_length - plan.est_input_tokens - 1024)
    draft_max_out = min(3584, avail_out, max(plan.max_output_tokens, int(profile.context_length * 0.10))) if profile.tier in {"M", "L"} else plan.max_output_tokens
    in_tok = plan.chunks[0].est_tokens if plan.chunks else plan.est_input_tokens
    draft_to = max(60.0, min(210.0, (in_tok / max(50.0, profile.pp_tok_s)) + (draft_max_out / max(5.0, profile.tg_tok_s)) * 1.35 + 20.0))
    try:
        comp = chat_completion(
            profile, system_prompt=DRAFT_SYSTEM_PROMPT, user_prompt=user_msg,
            max_tokens=draft_max_out, deep=False, timeout_s=draft_to,
        )
    except Exception as exc:
        st = "timeout" if "timed out" in str(exc).lower() else "error"
        record_telemetry_event({"tool": "draft", "status": st, "deep": False, "tier": profile.tier, "model_id": profile.model_id})
        return {"status": st, "error": str(exc), "retry_hint": RETRY_HINT}
    last_comp_tok, last_finish = int(comp.get("completion_tokens") or 0), str(comp.get("finish_reason") or "")
    code_text = extract_fenced_code(comp["content"])
    out_path.write_text(code_text, encoding="utf-8")
    validation = validate_staged_file(out_path, smoke_cmd=smoke_cmd, repo_root=repo_root)

    # Single fast self-heal pass on truncation, syntax failure, or executed smoke failure (skip on allowlist rejections)
    healed, heal_err = False, ""
    was_trunc = last_finish == "length" or last_comp_tok >= max(64, draft_max_out - 8)
    if was_trunc or not validation["syntax_ok"] or (validation["smoke"] and validation["smoke"].get("ran") and not validation["smoke"]["ok"]):
        err_detail = validation["syntax_error"] or (validation["smoke"] or {}).get("stderr") or "smoke failed"
        fit_ctx = bool(plan.chunks and plan.chunks[0].text and (plan.chunks[0].est_tokens + (0 if was_trunc else estimate_tokens(code_text, code_heavy=True)) + draft_max_out + 512) <= profile.context_length)
        ctx_ref = f"\nREFERENCE CONTEXT:\n{plan.chunks[0].text}\n" if fit_ctx else "\n"
        if was_trunc:
            fix_prompt = f"Previous draft of `{safe_name}` was TRUNCATED at {len(code_text.splitlines())} lines (max_tokens limit). Rewrite the COMPLETE file concisely in <=140 lines (no test docstrings, compact assertions, keep all required cases).\nORIGINAL TASK: {prompt}{ctx_ref}"
        else:
            fix_prompt = f"Fix the error in `{safe_name}` and return ONLY ONE complete fenced code block.\nORIGINAL TASK: {prompt}\nERROR:\n{err_detail}{ctx_ref}PREVIOUS CODE:\n```\n{code_text}\n```"
        try:
            comp2 = chat_completion(
                profile, system_prompt=DRAFT_SYSTEM_PROMPT, user_prompt=fix_prompt,
                max_tokens=draft_max_out, deep=False, timeout_s=draft_to,
            )
            last_comp_tok, last_finish = int(comp2.get("completion_tokens") or 0), str(comp2.get("finish_reason") or "")
            code_text = extract_fenced_code(comp2["content"])
            out_path.write_text(code_text, encoding="utf-8")
            validation = validate_staged_file(out_path, smoke_cmd=smoke_cmd, repo_root=repo_root)
            healed = bool(validation["syntax_ok"] and (not validation["smoke"] or validation["smoke"]["ok"]))
        except Exception as exc:
            heal_err = str(exc)

    elapsed_s = round(time.perf_counter() - t0, 3)
    draft_ok = bool(validation["syntax_ok"] and (not validation["smoke"] or validation["smoke"]["ok"]))
    code_bytes = len(code_text.encode("utf-8"))
    outline = build_code_outline(out_path, repo_root=stage_root)["items"][:16] if (draft_ok and code_bytes > 0) else []
    code_tok = math.ceil(code_bytes / 3.5) if code_bytes > 0 else 0
    ctx_tok = int(plan.raw_input_bytes / 3.5)
    base_tok = code_tok + ctx_tok
    if draft_ok:
        wire_tok = math.ceil((len(prompt.encode("utf-8")) + len(json.dumps(outline, separators=(",", ":")))) / 3.4) + (160 if is_async else 75)
        net_tok = max(0, base_tok - wire_tok)
        wtok = max(0, (5 * code_tok) + ctx_tok - wire_tok)
    else:
        net_tok, wtok = 0, 0
    offload_pct = round(100.0 * net_tok / base_tok, 1) if (draft_ok and base_tok > 0) else (0.0 if not draft_ok else None)
    record_telemetry_event({
        "tool": "draft", "status": "ok" if draft_ok else "needs_review", "deep": False,
        "tier": profile.tier, "model_id": profile.model_id, "elapsed_s": elapsed_s, "gpu_elapsed_s": elapsed_s,
        "net_tokens_saved": net_tok, "weighted_tokens_saved": wtok, "native_baseline_tokens": base_tok,
        "cloud_tokens_saved_est": net_tok, "cloud_baseline_tokens_est": base_tok,
        "verified_count": 1 if draft_ok else 0, "flagged_count": 0 if draft_ok else 1,
    })
    out: dict[str, Any] = {
        "status": "ok" if draft_ok else "needs_review", "staged_path": str(out_path),
        "bytes": code_bytes, "lines": len(code_text.splitlines()),
        "healed": healed, "validation": validation,
        **({"outline": outline} if outline else {}),
        "metrics": {
            "elapsed_s": elapsed_s, "gpu_elapsed_s": elapsed_s,
            "net_tokens_saved": net_tok, "weighted_tokens_saved": wtok, "native_baseline_tokens": base_tok,
            "net_savings_pct": offload_pct, "cloud_tokens_saved_est": net_tok,
            "cloud_baseline_tokens_est": base_tok, "offload_savings_pct": offload_pct,
            "model_id": profile.model_id, "tier": profile.tier,
        },
    }
    if heal_err:
        out["heal_error"] = heal_err
    if last_finish == "length" or last_comp_tok >= max(64, draft_max_out - 8):
        out["output_truncated"] = True
    if dropped_slices:
        out["context_truncated"], out["dropped_slices"] = True, dropped_slices
    return out


def run_draft(
    *,
    target_file: str,
    prompt: str,
    context_files: list[str] | None = None,
    repo: str | None = None,
    staging_dir: str | None = None,
    smoke_cmd: list[str] | str | None = None,
    async_job: bool = True,
    api_url: str | None = None,
) -> dict[str, Any]:
    """Draft isolated scratch code/tests/snippets with automatic syntax & smoke checks."""
    profile = discover_backend(api_url=api_url)
    if profile.state != "ONLINE_READY":
        return {"status": profile.state.lower(), "error": profile.error or f"Backend is {profile.state}", "profile": asdict(profile)}

    if async_job:
        return get_sprint_manager().submit(
            "draft",
            lambda: _execute_draft(
                profile, target_file=target_file, prompt=prompt, context_files=context_files,
                repo=repo, staging_dir=staging_dir, smoke_cmd=smoke_cmd, is_async=True,
            ),
            max_slots=get_effective_slots(profile, deep=False), exclusive=False,
        )
    return _with_sync_gpu_gate(
        False,
        lambda: _execute_draft(
            profile, target_file=target_file, prompt=prompt, context_files=context_files,
            repo=repo, staging_dir=staging_dir, smoke_cmd=smoke_cmd, is_async=False,
        ),
    )


def _execute_review(
    profile: ModelProfile,
    *,
    repo: str,
    files: list[str] | None = None,
    include_git_diff: bool = True,
    focus: str = "",
    deep: bool = False,
    is_async: bool = False,
    turn_deadline: float | None = None,
) -> dict[str, Any]:
    repo_root = _resolve_repo(repo)
    if repo_root is None:
        raise SafetyFirewallError("[MISSING_REPO] `repo` is required for apprentice_review.")
    context_items = resolve_context_items(files or [], repo_root=repo_root, require_exists=True)
    target_paths = [p for p, _ in context_items]
    unreviewed_files: list[str] = []
    if not target_paths and include_git_diff:
        target_paths = discover_changed_files(repo_root)
        untracked_inc, unreviewed_files = discover_untracked_files(repo_root)
        context_items = [(p, None) for p in untracked_inc]

    # Step 1: Sub-second deterministic CPU truth checks ALWAYS run first
    cpu_checks = run_deterministic_review_checks(repo_root, target_paths)
    review_prompt = focus.strip() or "Review the working-tree diff and target files for logic defects, contract mismatches, safety hazards, or unhandled edge cases."
    diff_txt = capture_git_diff(repo_root) if include_git_diff else ""
    diff_truncated = "\n... [diff truncated at " in diff_txt
    eff_slots = get_effective_slots(profile, deep=deep)
    plan = build_execution_plan(
        profile, prompt=review_prompt, context_items=context_items, repo_root=repo_root,
        include_git_diff=include_git_diff, deep=deep, precomputed_diff=diff_txt, multi_slot=(eff_slots > 1),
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

    run_out = _run_chunks_bounded(
        profile, plan, system_prompt=REVIEW_SYSTEM_PROMPT, build_user_msg=_msg,
        deep=deep, workers=eff_slots, turn_deadline=turn_deadline,
    )
    col = _collect_structured_chunks(
        plan, run_out, source_paths=target_paths, repo_root=repo_root, diff_txt=diff_txt
    )
    elapsed_s = round(time.perf_counter() - t0, 3)
    grounding = col["grounding"]
    raw_findings = grounding["items"]
    suppressed_info = sum(1 for it in raw_findings if str(it.get("severity") or "info").lower() == "info")
    kept = [it for it in raw_findings if str(it.get("severity") or "info").lower() != "info"]
    kept.sort(key=lambda it: (0 if str(it.get("severity") or "").lower() in {"error", "critical", "high"} else 1, 0 if it.get("verified") else 1))
    more_findings = max(0, len(kept) - 6)
    kept = kept[:6]
    vc_kept = sum(1 for it in kept if it.get("verified"))
    fc_kept = len(kept) - vc_kept
    vp_kept = round(100.0 * vc_kept / len(kept), 1) if kept else None
    uniq_f = {str(it.get("file") or "") for it in kept if it.get("file")}
    single_f = next(iter(uniq_f)) if len(uniq_f) == 1 else None

    out: dict[str, Any] = {
        "status": col["status"], "cpu_checks": cpu_checks, "summary": col["summary"],
        **({"file": single_f} if single_f else {}),
        "findings": _compact_items(kept, single_file=single_f), "open_questions": col["open_questions"],
        **({"suppressed_info_count": suppressed_info} if suppressed_info else {}),
        **({"more_findings": more_findings} if more_findings else {}),
        "grounding": {
            "parsed_json": col["parse_ok"], "verified_count": vc_kept,
            "flagged_count": fc_kept, "verified_pct": vp_kept,
            "verify_ms": grounding["elapsed_ms"],
        },
    }
    _attach_chunk_errors(out, col)
    if unreviewed_files:
        out["unreviewed_files"] = unreviewed_files
    if diff_truncated:
        out["diff_truncated"] = True

    honest = _compute_honest_read_metrics(
        plan.raw_input_bytes, parsed_chunks=col["parsed_chunks"], tot_cnt=col["tot_cnt"],
        resp_wire_obj=out, eff_mode="review", has_snippet=True, is_async=is_async,
    )
    out["metrics"] = {
        "elapsed_s": elapsed_s, "gpu_elapsed_s": elapsed_s, "chunks": col["tot_cnt"], "chunks_done": col["done_cnt"],
        "prompt_tokens": col["prompt_tokens"], "completion_tokens": col["completion_tokens"],
        "saw_thinking": any(cr.get("saw_thinking") for cr in run_out["results"]),
        "model_id": profile.model_id, "tier": profile.tier, "deep": deep, **honest,
    }
    record_telemetry_event({
        "tool": "review", "status": col["status"], "deep": deep, "tier": profile.tier,
        "model_id": profile.model_id, "chunks": col["tot_cnt"], "completed_chunks": col["done_cnt"],
        "elapsed_s": elapsed_s, "gpu_elapsed_s": elapsed_s, "prompt_tokens": col["prompt_tokens"],
        "completion_tokens": col["completion_tokens"], "verified_count": vc_kept, "flagged_count": fc_kept,
        **{k: honest[k] for k in ("net_tokens_saved", "weighted_tokens_saved", "native_baseline_tokens", "cloud_tokens_saved_est", "cloud_baseline_tokens_est")},
    })
    return out


def run_review(
    *,
    repo: str,
    files: list[str] | None = None,
    include_git_diff: bool = True,
    focus: str = "",
    deep: bool = False,
    async_job: bool = True,
    api_url: str | None = None,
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
            "status": profile.state.lower(),
            "cpu_checks": run_deterministic_review_checks(repo_root, targets),
            "error": profile.error or f"Local model {profile.state}; CPU checks completed.",
        }

    eff_slots = get_effective_slots(profile, deep=deep)
    if async_job:
        return get_sprint_manager().submit(
            "review",
            lambda: _execute_review(profile, repo=repo, files=files, include_git_diff=include_git_diff, focus=focus, deep=deep, is_async=True),
            max_slots=eff_slots, exclusive=deep,
        )
    return _with_sync_gpu_gate(
        deep,
        lambda: _execute_review(
            profile, repo=repo, files=files, include_git_diff=include_git_diff,
            focus=focus, deep=deep, is_async=False, turn_deadline=time.perf_counter() + _sync_budget_s(),
        ),
    )


def run_runtime(
    *,
    action: str = "status",
    job_ids: list[str] | None = None,
    wait_seconds: float = 60.0,
    profile_name: str = "",
    user_confirmed: bool = False,
    api_url: str | None = None,
) -> dict[str, Any]:
    """Discover backend/Tier, calibrate EMA speed, collect async sprint jobs, or run lifecycle."""
    act = (action or "status").strip().lower()
    mgr = get_sprint_manager()
    if act == "collect":
        return {"status": "ok", **mgr.collect(job_ids=job_ids, wait_seconds=wait_seconds)}
    if act == "jobs":
        return {"status": "ok", "jobs": mgr.list_jobs()}

    prof = discover_backend(api_url=api_url)
    metrics = summarize_goal_metrics()
    sess_metrics = summarize_goal_metrics(session_id=mgr.session_id)

    if act == "status":
        p_dict = asdict(prof)
        return {
            "status": "ok", "profile": p_dict, "session_metrics": sess_metrics,
            "goal_metrics": metrics, "active_jobs": mgr.list_jobs(),
            "ledger_line": format_ledger_status_line(p_dict, metrics),
            "session_ledger_line": format_ledger_status_line(p_dict, sess_metrics, session_only=True),
            "conversation_ledger": format_conversation_ledger(p_dict, sess_metrics),
        }
    if act == "calibrate":
        return calibrate_profile(prof)
    if act in {"start", "load", "unload", "stop"}:
        res = run_lifecycle_action(act, profile_name=profile_name, user_confirmed=user_confirmed)
        refreshed = discover_backend(api_url=api_url) if res.get("ok") else prof
        return {**res, "profile": asdict(refreshed), "ledger_line": format_ledger_status_line(asdict(refreshed), metrics)}
    return {"status": "error", "error": f"Unknown runtime action '{action}'. Use: status, collect, jobs, calibrate, start, load, unload, stop."}
