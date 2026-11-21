"""Core orchestration for Apprentice v3.0's 4 orthogonal tools.

  1. `run_read`    — Map, extract, or sieve files/slices/diffs (single OR parallel sprint `tasks=[...]`).
  2. `run_draft`   — Draft isolated scratch code/tests/snippets with syntax + optional smoke check.
  3. `run_review`  — Second-Eyes verification: CPU truth checks first (<250ms) + fast STANDARD critic.
  4. `run_runtime` — Auto-discover backend/Tier, calibrate speed, collect async sprints, optional lifecycle.
"""
from __future__ import annotations

import os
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
    ExecutionPlan,
    build_execution_plan,
    capture_git_diff,
    discover_changed_files,
    discover_untracked_files,
    estimate_tokens,
)
from .safety import (
    SafetyFirewallError,
    inspect_path_security,
    is_path_within,
    resolve_context_items,
    resolve_staging_dir,
)
from .sprint import (
    format_ledger_status_line,
    get_sprint_manager,
    record_telemetry_event,
    summarize_goal_metrics,
)

SYNC_TURN_BUDGET_S = float(os.environ.get("APPRENTICE_SYNC_BUDGET_S", "65.0") or "65.0")

READ_SYSTEM_PROMPT = (
    "You are Apprentice, a precise local engineering extraction sidecar. "
    "Output ONLY a single valid JSON object matching:\n"
    '{"summary": "<1-2 crisp sentences>", '
    '"items": [{"file": "<exact file label from === FILE: header>", '
    '"start_line": <int>, "end_line": <int>, '
    '"quote": "<one short contiguous verbatim line or substring from those lines (<=120 chars), NO ... ellipses, NO line-number prefix>", '
    '"finding": "<concise technical fact or answer (<=25 words)>", '
    '"severity": "info|warn|error"}], '
    '"open_questions": ["[TBD: <missing detail>]"]}\n'
    "Rules: Return at most 10 concise highest-signal items. Use ONLY line numbers shown (`N: ...`). "
    "Never invent values, line numbers, or files. "
    "When given CHUNK X/Y, extract only what appears in this chunk and leave `open_questions` empty unless a detail is genuinely missing from the visible slice (never emit `[TBD: not in this chunk]` filler)."
)

DRAFT_SYSTEM_PROMPT = (
    "You are Apprentice, a fast local engineering drafting sidecar. "
    "Return ONLY ONE complete fenced code block (```python ... ``` or matching target file type) "
    "with zero extra prose outside the fence. "
    "Use ONLY imports, symbols, and signatures verified in the provided context or Python stdlib; "
    "never invent missing classes or keyword arguments. "
    "Follow stated framework, isolation constraints, line/case targets, and acceptance cases strictly; "
    "never add real wall-clock sleeps in self-tests."
)

REVIEW_SYSTEM_PROMPT = (
    "You are Apprentice Second-Eyes, a concise engineering code/doc reviewer. "
    "Inspect the provided diff and context for concrete defects: logic bugs, safety hazards, "
    "contradictions across files, broken contracts, or missing edge cases. "
    "Output ONLY a single valid JSON object matching:\n"
    '{"summary": "<1-2 crisp sentences>", '
    '"items": [{"file": "<exact file label>", "start_line": <int>, "end_line": <int>, '
    '"quote": "<one short contiguous verbatim line or substring from those lines (<=120 chars), NO ... ellipses, NO line-number prefix>", '
    '"finding": "<concrete defect or risk (<=25 words)>", '
    '"severity": "info|warn|error"}], '
    '"open_questions": ["[TBD: <item>]"]}\n'
    "Rules: Return at most 10 concise items. Cite ONLY exact line numbers shown (`N: ...`). "
    "When given CHUNK X/Y, do not emit `[TBD: not in this chunk]` filler. If no real issues exist, return an empty items list."
)

RETRY_HINT = (
    "Keep any completed findings; retry only remaining items/uncovered_slices with narrower #L slices "
    "or async_job=True (check apprentice_runtime(action='status') if repeated)."
)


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

    base_tok = int(plan.est_input_tokens * (parsed_chunks / max(1, tot_cnt))) if parsed_chunks > 0 else 0
    summary_txt = redact_secrets(" ".join(summaries).strip() or (
        "Server silently truncated prompt context." if ctx_truncated
        else ("Model output was not valid structured JSON." if not parse_ok else "")
    ))
    out_summary_tok = estimate_tokens(summary_txt + str(grounding["items"]))
    saved_tok = max(0, base_tok - out_summary_tok) if parsed_chunks > 0 else 0
    offload_pct = round(100.0 * saved_tok / base_tok, 1) if base_tok > 0 else None

    return {
        "status": status,
        "stop_reason": stop_reason,
        "summary": summary_txt,
        "grounding": grounding,
        "parse_ok": parse_ok,
        "context_truncated_by_server": ctx_truncated,
        "open_questions": list(dict.fromkeys(redact_secrets(q) for q in open_qs)),
        "raw_fallback": redact_secrets("\n---\n".join(raw_fallbacks)[:2400]) if raw_fallbacks else None,
        "errors": errors,
        "uncovered_slices": list(dict.fromkeys(uncovered)),
        "done_cnt": done_cnt,
        "tot_cnt": tot_cnt,
        "prompt_tokens": total_prompt_tok,
        "completion_tokens": total_comp_tok,
        "saved_tok": saved_tok,
        "base_tok": base_tok,
        "offload_pct": offload_pct,
    }


def _execute_single_read(
    profile: ModelProfile,
    *,
    task: str,
    files: list[str] | None = None,
    repo: str | None = None,
    include_git_diff: bool = False,
    deep: bool = False,
    inner_workers: int | None = None,
    ema_workers: int = 1,
    turn_deadline: float | None = None,
    emit_telemetry: bool = True,
) -> dict[str, Any]:
    repo_root = _resolve_repo(repo)
    context_items = resolve_context_items(files or [], repo_root=repo_root, require_exists=True)
    diff_txt = capture_git_diff(repo_root) if (include_git_diff and repo_root is not None) else ""
    eff_slots = inner_workers if inner_workers is not None else get_effective_slots(profile, deep=deep)
    plan = build_execution_plan(
        profile, prompt=task, context_items=context_items, repo_root=repo_root,
        include_git_diff=include_git_diff, deep=deep, precomputed_diff=diff_txt, multi_slot=(max(eff_slots, ema_workers) > 1),
    )
    if not plan.allowed:
        if emit_telemetry:
            record_telemetry_event({"tool": "read", "status": "handoff_to_cloud", "deep": deep, "tier": profile.tier})
        return {
            "status": "handoff_to_cloud", "reason": plan.handoff_reason,
            "profile": {"model_id": profile.model_id, "tier": profile.tier, "context_length": profile.context_length},
        }

    t0 = time.perf_counter()

    def _msg(i: int) -> str:
        ch = plan.chunks[i]
        m = f"TASK: {task}\n" + (f"CHUNK: {ch.chunk_index}/{ch.total_chunks}\n" if ch.total_chunks > 1 else "")
        return m + (f"\nSOURCE CONTEXT:\n{ch.text}\n" if ch.text else "")

    run_out = _run_chunks_bounded(
        profile, plan, system_prompt=READ_SYSTEM_PROMPT, build_user_msg=_msg,
        deep=deep, workers=eff_slots, turn_deadline=turn_deadline, ema_workers=ema_workers,
    )
    col = _collect_structured_chunks(
        plan, run_out, source_paths=[p for p, _ in context_items], repo_root=repo_root, diff_txt=diff_txt
    )
    elapsed_s = round(time.perf_counter() - t0, 3)
    grounding = col["grounding"]

    if emit_telemetry:
        record_telemetry_event(
            {
                "tool": "read", "status": col["status"], "deep": deep, "tier": profile.tier,
                "model_id": profile.model_id, "chunks": col["tot_cnt"], "completed_chunks": col["done_cnt"],
                "elapsed_s": elapsed_s, "prompt_tokens": col["prompt_tokens"],
                "completion_tokens": col["completion_tokens"], "cloud_tokens_saved_est": col["saved_tok"],
                "cloud_baseline_tokens_est": col["base_tok"],
                "verified_count": grounding["verified_count"], "flagged_count": grounding["flagged_count"],
            }
        )

    resp: dict[str, Any] = {
        "status": col["status"], "summary": col["summary"], "items": grounding["items"],
        "open_questions": col["open_questions"],
        "grounding": {
            "parsed_json": col["parse_ok"], "verified_count": grounding["verified_count"],
            "flagged_count": grounding["flagged_count"], "verified_pct": grounding["verified_pct"],
            "verify_ms": grounding["elapsed_ms"],
        },
        "metrics": {
            "elapsed_s": elapsed_s, "chunks": col["tot_cnt"], "chunks_done": col["done_cnt"],
            "raw_input_bytes": plan.raw_input_bytes, "prompt_tokens": col["prompt_tokens"],
            "completion_tokens": col["completion_tokens"], "saw_thinking": any(cr.get("saw_thinking") for cr in run_out["results"]),
            "cloud_tokens_saved_est": col["saved_tok"], "cloud_baseline_tokens_est": col["base_tok"],
            "offload_savings_pct": col["offload_pct"], "model_id": profile.model_id, "tier": profile.tier, "deep": deep,
        },
    }
    if col["status"] != "ok":
        resp["stop_reason"] = col["stop_reason"]
        if col["uncovered_slices"]:
            resp["uncovered_slices"] = col["uncovered_slices"]
        if col["errors"]:
            resp["errors"] = col["errors"]
        resp["retry_hint"] = RETRY_HINT
    if col["raw_fallback"]:
        resp["raw_fallback"] = col["raw_fallback"]
    return resp


def run_read(
    *,
    task: str = "",
    tasks: list[dict[str, Any]] | None = None,
    files: list[str] | None = None,
    repo: str | None = None,
    include_git_diff: bool = False,
    deep: bool = False,
    async_job: bool = False,
    api_url: str | None = None,
) -> dict[str, Any]:
    """Map, extract, or sieve files/slices/diffs — supports 1-turn Agile-Sprint `tasks=[...]` fan-out."""
    profile = discover_backend(api_url=api_url)
    if profile.state != "ONLINE_READY":
        return {"status": profile.state.lower(), "error": profile.error or f"Backend is {profile.state}", "profile": asdict(profile)}

    mgr = get_sprint_manager()
    eff_slots = get_effective_slots(profile, deep=deep)

    if tasks:
        if async_job:
            batch_items = []
            for idx, item in enumerate(tasks, start=1):
                st, sf, sr = str(item.get("task") or task).strip(), (item.get("files") if item.get("files") is not None else files), (item.get("repo") or repo)
                sd, sdp = bool(item.get("include_git_diff", include_git_diff)), bool(item.get("deep", deep))
                batch_items.append((
                    f"read[{idx}]",
                    lambda ow, st=st, sf=sf, sr=sr, sd=sd, sdp=sdp: _execute_single_read(
                        profile, task=st, files=sf, repo=sr, include_git_diff=sd, deep=sdp,
                        inner_workers=(1 if ow > 1 else None), ema_workers=ow,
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
                    profile, task=str(it.get("task") or task).strip(),
                    files=it.get("files") if it.get("files") is not None else files,
                    repo=it.get("repo") or repo, include_git_diff=bool(it.get("include_git_diff", include_git_diff)),
                    deep=bool(it.get("deep", deep)), inner_workers=(1 if workers > 1 else None),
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
            saved_tok = sum(int((r.get("metrics") or {}).get("cloud_tokens_saved_est") or 0) for r in ordered)
            base_tok = sum(int((r.get("metrics") or {}).get("cloud_baseline_tokens_est") or 0) for r in ordered)
            vc = sum(int((r.get("grounding") or {}).get("verified_count") or 0) for r in ordered)
            fc = sum(int((r.get("grounding") or {}).get("flagged_count") or 0) for r in ordered)
            record_telemetry_event(
                {
                    "tool": "read", "status": status, "deep": deep, "tier": profile.tier,
                    "model_id": profile.model_id, "subtasks": len(tasks), "completed": ok_cnt,
                    "elapsed_s": elapsed_s, "cloud_tokens_saved_est": saved_tok,
                    "cloud_baseline_tokens_est": base_tok,
                    "verified_count": vc, "flagged_count": fc,
                }
            )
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
            lambda: _execute_single_read(profile, task=task, files=files, repo=repo, include_git_diff=include_git_diff, deep=deep),
            max_slots=eff_slots, exclusive=deep,
        )
    return _with_sync_gpu_gate(
        deep,
        lambda: _execute_single_read(
            profile, task=task, files=files, repo=repo, include_git_diff=include_git_diff,
            deep=deep, turn_deadline=time.perf_counter() + _sync_budget_s(),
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
    draft_max_out = min(4096, avail_out, max(plan.max_output_tokens, int(profile.context_length * 0.10))) if profile.tier in {"M", "L"} else plan.max_output_tokens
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

    # Single fast self-heal pass ONLY if syntax or smoke check failed (re-attaching spec + slice when ctx permits)
    healed, heal_err = False, ""
    if not validation["syntax_ok"] or (validation["smoke"] and not validation["smoke"]["ok"]):
        err_detail = validation["syntax_error"] or (validation["smoke"] or {}).get("stderr") or "smoke failed"
        fit_ctx = bool(plan.chunks and plan.chunks[0].text and (plan.chunks[0].est_tokens + estimate_tokens(code_text, code_heavy=True) + draft_max_out + 512) <= profile.context_length)
        ctx_ref = f"\nREFERENCE CONTEXT:\n{plan.chunks[0].text}\n" if fit_ctx else "\n"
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
    code_tok = estimate_tokens(code_text, code_heavy=True)
    base_tok = code_tok + plan.est_input_tokens
    saved_tok = max(0, code_tok + plan.est_input_tokens // 2)
    offload_pct = round(100.0 * min(saved_tok, base_tok) / base_tok, 1) if base_tok > 0 else None
    record_telemetry_event({
        "tool": "draft", "status": "ok" if draft_ok else "needs_review", "deep": False,
        "tier": profile.tier, "model_id": profile.model_id, "elapsed_s": elapsed_s,
        "cloud_tokens_saved_est": saved_tok, "cloud_baseline_tokens_est": base_tok,
        "verified_count": 1 if draft_ok else 0, "flagged_count": 0 if draft_ok else 1,
    })
    out: dict[str, Any] = {
        "status": "ok" if draft_ok else "needs_review", "staged_path": str(out_path),
        "bytes": len(code_text.encode("utf-8")), "lines": len(code_text.splitlines()),
        "healed": healed, "validation": validation,
        "metrics": {
            "elapsed_s": elapsed_s, "cloud_tokens_saved_est": saved_tok,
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
                repo=repo, staging_dir=staging_dir, smoke_cmd=smoke_cmd,
            ),
            max_slots=get_effective_slots(profile, deep=False), exclusive=False,
        )
    return _with_sync_gpu_gate(
        False,
        lambda: _execute_draft(
            profile, target_file=target_file, prompt=prompt, context_files=context_files,
            repo=repo, staging_dir=staging_dir, smoke_cmd=smoke_cmd,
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
        m = f"REVIEW FOCUS: {review_prompt}\n" + (f"CHUNK: {ch.chunk_index}/{ch.total_chunks}\n" if ch.total_chunks > 1 else "")
        if not cpu_checks["ok"]:
            m += f"CPU CHECK ALERTS: syntax_errors={len(cpu_checks['py_syntax_errors'])}, secrets={len(cpu_checks['secret_hits'])}\n"
        return m + (f"\nCONTEXT & DIFF:\n{ch.text}\n" if ch.text else "")

    run_out = _run_chunks_bounded(
        profile, plan, system_prompt=REVIEW_SYSTEM_PROMPT, build_user_msg=_msg,
        deep=deep, workers=eff_slots, turn_deadline=turn_deadline,
    )
    col = _collect_structured_chunks(
        plan, run_out, source_paths=target_paths, repo_root=repo_root, diff_txt=diff_txt
    )
    elapsed_s = round(time.perf_counter() - t0, 3)
    grounding = col["grounding"]

    record_telemetry_event(
        {
            "tool": "review", "status": col["status"], "deep": deep, "tier": profile.tier,
            "model_id": profile.model_id, "chunks": col["tot_cnt"], "completed_chunks": col["done_cnt"],
            "elapsed_s": elapsed_s, "prompt_tokens": col["prompt_tokens"], "completion_tokens": col["completion_tokens"],
            "cloud_tokens_saved_est": col["saved_tok"], "cloud_baseline_tokens_est": col["base_tok"],
            "verified_count": grounding["verified_count"], "flagged_count": grounding["flagged_count"],
        }
    )
    out: dict[str, Any] = {
        "status": col["status"], "cpu_checks": cpu_checks, "summary": col["summary"],
        "findings": grounding["items"], "open_questions": col["open_questions"],
        "grounding": {
            "parsed_json": col["parse_ok"], "verified_count": grounding["verified_count"],
            "flagged_count": grounding["flagged_count"], "verified_pct": grounding["verified_pct"],
            "verify_ms": grounding["elapsed_ms"],
        },
        "metrics": {
            "elapsed_s": elapsed_s, "chunks": col["tot_cnt"], "chunks_done": col["done_cnt"],
            "prompt_tokens": col["prompt_tokens"], "completion_tokens": col["completion_tokens"],
            "saw_thinking": any(cr.get("saw_thinking") for cr in run_out["results"]),
            "cloud_tokens_saved_est": col["saved_tok"], "cloud_baseline_tokens_est": col["base_tok"],
            "offload_savings_pct": col["offload_pct"], "model_id": profile.model_id, "tier": profile.tier, "deep": deep,
        },
    }
    if col["status"] != "ok":
        out["stop_reason"] = col["stop_reason"]
        if col["uncovered_slices"]:
            out["uncovered_slices"] = col["uncovered_slices"]
        if col["errors"]:
            out["errors"] = col["errors"]
        out["retry_hint"] = RETRY_HINT
    if col["raw_fallback"]:
        out["raw_fallback"] = col["raw_fallback"]
    if unreviewed_files:
        out["unreviewed_files"] = unreviewed_files
    if diff_truncated:
        out["diff_truncated"] = True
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
            lambda: _execute_review(profile, repo=repo, files=files, include_git_diff=include_git_diff, focus=focus, deep=deep),
            max_slots=eff_slots, exclusive=deep,
        )
    return _with_sync_gpu_gate(
        deep,
        lambda: _execute_review(
            profile, repo=repo, files=files, include_git_diff=include_git_diff,
            focus=focus, deep=deep, turn_deadline=time.perf_counter() + _sync_budget_s(),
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
        }
    if act == "calibrate":
        return calibrate_profile(prof)
    if act in {"start", "load", "unload", "stop"}:
        res = run_lifecycle_action(act, profile_name=profile_name, user_confirmed=user_confirmed)
        refreshed = discover_backend(api_url=api_url) if res.get("ok") else prof
        return {**res, "profile": asdict(refreshed), "ledger_line": format_ledger_status_line(asdict(refreshed), metrics)}
    return {"status": "error", "error": f"Unknown runtime action '{action}'. Use: status, collect, jobs, calibrate, start, load, unload, stop."}
