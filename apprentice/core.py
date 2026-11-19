"""Core orchestration for Apprentice v3.0's 4 orthogonal tools.

  1. `run_read`    — Map, extract, or sieve files/slices/diffs (single OR parallel sprint `tasks=[...]`).
  2. `run_draft`   — Draft isolated scratch code/tests/snippets with syntax + optional smoke check.
  3. `run_review`  — Second-Eyes verification: CPU truth checks first (<250ms) + fast STANDARD critic.
  4. `run_runtime` — Auto-discover backend/Tier, calibrate speed, collect async sprints, optional lifecycle.
"""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .backends import (
    ModelProfile,
    calibrate_profile,
    chat_completion,
    discover_backend,
    run_lifecycle_action,
)
from .grounding import (
    extract_fenced_code,
    parse_structured_response,
    run_deterministic_review_checks,
    validate_staged_file,
    verify_grounded_items,
)
from .planner import build_execution_plan, capture_git_diff, estimate_tokens
from .safety import (
    SafetyFirewallError,
    inspect_path_security,
    resolve_context_items,
    resolve_staging_dir,
)
from .sprint import (
    format_ledger_status_line,
    get_sprint_manager,
    record_telemetry_event,
    summarize_goal_metrics,
)

READ_SYSTEM_PROMPT = (
    "You are Apprentice, a precise local engineering extraction sidecar. "
    "Output ONLY a single valid JSON object matching:\n"
    '{"summary": "<1-2 crisp sentences>", '
    '"items": [{"file": "<exact file label from === FILE: header>", '
    '"start_line": <int>, "end_line": <int>, '
    '"quote": "<one short contiguous verbatim line or substring from those lines, NO ... ellipses, NO line-number prefix>", '
    '"finding": "<concise technical fact or answer>", '
    '"severity": "info|warn|error"}], '
    '"open_questions": ["[TBD: <missing detail>]"]}\n'
    "Rules: Use ONLY line numbers shown at the left of each line (`N: ...`). "
    "Never invent values, line numbers, or files. Keep output compact and high-signal."
)

DRAFT_SYSTEM_PROMPT = (
    "You are Apprentice, a fast local engineering drafting sidecar. "
    "Return ONLY ONE complete fenced code block (```python ... ``` or matching target file type) "
    "with zero extra prose outside the fence. "
    "Use ONLY imports, symbols, and signatures verified in the provided context or Python stdlib. "
    "Never add real wall-clock sleeps in self-tests."
)

REVIEW_SYSTEM_PROMPT = (
    "You are Apprentice Second-Eyes, a concise engineering code/doc reviewer. "
    "Inspect the provided diff and context for concrete defects: logic bugs, safety hazards, "
    "contradictions across files, broken contracts, or missing edge cases. "
    "Output ONLY a single valid JSON object matching:\n"
    '{"summary": "<1-2 crisp sentences>", '
    '"items": [{"file": "<exact file label>", "start_line": <int>, "end_line": <int>, '
    '"quote": "<one short contiguous verbatim line or substring, NO ... ellipses, NO line-number prefix>", '
    '"finding": "<concrete defect or risk>", '
    '"severity": "info|warn|error"}], '
    '"open_questions": ["[TBD: <item>]"]}\n'
    "Rules: Cite ONLY exact line numbers shown (`N: ...`). If no real issues exist, return an empty items list."
)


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


def _execute_single_read(
    profile: ModelProfile,
    *,
    task: str,
    files: list[str] | None = None,
    repo: str | None = None,
    include_git_diff: bool = False,
    deep: bool = False,
) -> dict[str, Any]:
    repo_root = _resolve_repo(repo)
    context_items = resolve_context_items(files or [], repo_root=repo_root, require_exists=True)
    plan = build_execution_plan(
        profile,
        prompt=task,
        context_items=context_items,
        repo_root=repo_root,
        include_git_diff=include_git_diff,
        deep=deep,
    )
    if not plan.allowed:
        record_telemetry_event({"tool": "read", "status": "handoff_to_cloud", "deep": deep, "tier": profile.tier})
        return {
            "status": "handoff_to_cloud",
            "reason": plan.handoff_reason,
            "profile": {"model_id": profile.model_id, "tier": profile.tier, "context_length": profile.context_length},
        }

    t0 = time.perf_counter()
    all_items: list[Any] = []
    summaries: list[str] = []
    open_qs: list[str] = []
    total_prompt_tok = 0
    total_comp_tok = 0
    parse_ok = True

    def _run_chunk(chunk_idx: int) -> dict[str, Any]:
        chunk = plan.chunks[chunk_idx]
        user_msg = f"TASK: {task}\n"
        if chunk.total_chunks > 1:
            user_msg += f"CHUNK: {chunk.chunk_index}/{chunk.total_chunks}\n"
        if chunk.text:
            user_msg += f"\nSOURCE CONTEXT:\n{chunk.text}\n"
        return chat_completion(
            profile,
            system_prompt=READ_SYSTEM_PROMPT,
            user_prompt=user_msg,
            max_tokens=plan.max_output_tokens,
            deep=deep,
            timeout_s=150.0 if deep else 60.0,
        )

    workers = 1 if (deep or len(plan.chunks) <= 1) else min(profile.max_slots, len(plan.chunks))
    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            chunk_results = list(ex.map(_run_chunk, range(len(plan.chunks))))
    else:
        chunk_results = [_run_chunk(i) for i in range(len(plan.chunks))]

    raw_fallbacks: list[str] = []
    for cr in chunk_results:
        total_prompt_tok += cr["prompt_tokens"]
        total_comp_tok += cr["completion_tokens"]
        parsed = parse_structured_response(cr["content"])
        if not parsed["parsed_json"]:
            parse_ok = False
            if parsed.get("raw_fallback"):
                raw_fallbacks.append(parsed["raw_fallback"])
        if parsed["summary"]:
            summaries.append(parsed["summary"])
        all_items.extend(parsed["items"])
        open_qs.extend(str(q) for q in parsed["open_questions"] if q)

    virtual_sources: dict[str, list[str]] = {}
    if include_git_diff and repo_root is not None:
        diff_txt = capture_git_diff(repo_root)
        if diff_txt.strip():
            virtual_sources["working_tree.patch"] = diff_txt.splitlines()

    grounding = verify_grounded_items(
        all_items,
        source_paths=[p for p, _ in context_items],
        repo_root=repo_root,
        virtual_sources=virtual_sources,
    )
    elapsed_s = round(time.perf_counter() - t0, 3)

    # Estimate cloud tokens saved: raw payload tokens minus compact output tokens returned to cloud
    out_summary_tok = estimate_tokens(" ".join(summaries) + str(grounding["items"]))
    saved_tok = max(0, plan.est_input_tokens - out_summary_tok)

    record_telemetry_event(
        {
            "tool": "read",
            "status": "ok",
            "deep": deep,
            "tier": profile.tier,
            "model_id": profile.model_id,
            "chunks": len(plan.chunks),
            "elapsed_s": elapsed_s,
            "prompt_tokens": total_prompt_tok,
            "completion_tokens": total_comp_tok,
            "cloud_tokens_saved_est": saved_tok,
            "verified_count": grounding["verified_count"],
            "flagged_count": grounding["flagged_count"],
        }
    )

    resp: dict[str, Any] = {
        "status": "ok",
        "summary": " ".join(summaries).strip(),
        "items": grounding["items"],
        "open_questions": list(dict.fromkeys(open_qs)),
        "grounding": {
            "parsed_json": parse_ok,
            "verified_count": grounding["verified_count"],
            "flagged_count": grounding["flagged_count"],
            "verified_pct": grounding["verified_pct"],
            "verify_ms": grounding["elapsed_ms"],
        },
        "metrics": {
            "elapsed_s": elapsed_s,
            "chunks": len(plan.chunks),
            "raw_input_bytes": plan.raw_input_bytes,
            "prompt_tokens": total_prompt_tok,
            "completion_tokens": total_comp_tok,
            "saw_thinking": any(cr.get("saw_thinking") for cr in chunk_results),
            "cloud_tokens_saved_est": saved_tok,
            "model_id": profile.model_id,
            "tier": profile.tier,
            "deep": deep,
        },
    }
    if raw_fallbacks and not grounding["items"]:
        resp["raw_fallback"] = "\n---\n".join(raw_fallbacks)[:2400]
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
    """Map, extract, or sieve files/logs/diffs — supports 1-turn Agile-Sprint `tasks=[...]` fan-out."""
    profile = discover_backend(api_url=api_url)
    if profile.state != "ONLINE_READY":
        return {"status": profile.state.lower(), "error": profile.error or f"Backend is {profile.state}", "profile": asdict(profile)}

    mgr = get_sprint_manager()

    # Parallel Agile-Sprint fan-out mode: dispatch multiple sub-tasks in ONE call
    if tasks:
        if async_job:
            submitted = []
            for idx, item in enumerate(tasks, start=1):
                sub_task = str(item.get("task") or task).strip()
                sub_files = item.get("files") if item.get("files") is not None else files
                sub_repo = item.get("repo") or repo
                sub_diff = bool(item.get("include_git_diff", include_git_diff))
                sub_deep = bool(item.get("deep", deep))
                job = mgr.submit(
                    f"read[{idx}]",
                    lambda st=sub_task, sf=sub_files, sr=sub_repo, sd=sub_diff, sdp=sub_deep: _execute_single_read(
                        profile, task=st, files=sf, repo=sr, include_git_diff=sd, deep=sdp
                    ),
                    max_slots=profile.max_slots,
                    exclusive=sub_deep,
                )
                submitted.append(job)
            return {
                "status": "sprint_submitted",
                "job_ids": [j["job_id"] for j in submitted],
                "jobs": submitted,
                "max_slots": profile.max_slots,
                "tier": profile.tier,
            }

        # Synchronous bounded parallel sprint across discovered max_slots
        t0 = time.perf_counter()
        workers = 1 if deep else min(profile.max_slots, len(tasks))

        def _exec_item(item: dict[str, Any]) -> dict[str, Any]:
            return _execute_single_read(
                profile,
                task=str(item.get("task") or task).strip(),
                files=item.get("files") if item.get("files") is not None else files,
                repo=item.get("repo") or repo,
                include_git_diff=bool(item.get("include_git_diff", include_git_diff)),
                deep=bool(item.get("deep", deep)),
            )

        if workers > 1:
            with ThreadPoolExecutor(max_workers=workers) as ex:
                results = list(ex.map(_exec_item, tasks))
        else:
            results = [_exec_item(it) for it in tasks]

        return {
            "status": "ok",
            "sprint_count": len(results),
            "parallel_slots": workers,
            "elapsed_s": round(time.perf_counter() - t0, 3),
            "results": results,
        }

    if not task.strip():
        raise ValueError("Either `task` or `tasks` must be provided to apprentice_read.")

    if async_job:
        return mgr.submit(
            "read",
            lambda: _execute_single_read(
                profile,
                task=task,
                files=files,
                repo=repo,
                include_git_diff=include_git_diff,
                deep=deep,
            ),
            max_slots=profile.max_slots,
            exclusive=deep,
        )

    return _execute_single_read(
        profile,
        task=task,
        files=files,
        repo=repo,
        include_git_diff=include_git_diff,
        deep=deep,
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
    )
    if not plan.allowed:
        return {"status": "handoff_to_cloud", "reason": plan.handoff_reason}

    t0 = time.perf_counter()
    user_msg = f"TARGET FILE: {safe_name}\nTASK: {prompt}\n"
    if plan.chunks and plan.chunks[0].text:
        user_msg += f"\nREFERENCE CONTEXT:\n{plan.chunks[0].text}\n"

    comp = chat_completion(
        profile,
        system_prompt=DRAFT_SYSTEM_PROMPT,
        user_prompt=user_msg,
        max_tokens=plan.max_output_tokens,
        deep=False,
        timeout_s=60.0,
    )
    code_text = extract_fenced_code(comp["content"])
    out_path.write_text(code_text, encoding="utf-8")
    validation = validate_staged_file(out_path, smoke_cmd=smoke_cmd, repo_root=repo_root)

    # Single fast self-heal pass ONLY if syntax or smoke check failed
    healed = False
    if not validation["syntax_ok"] or (validation["smoke"] and not validation["smoke"]["ok"]):
        err_detail = validation["syntax_error"] or (validation["smoke"] or {}).get("stderr") or "smoke failed"
        fix_prompt = (
            f"Fix the error in `{safe_name}` and return ONLY ONE complete fenced code block.\n"
            f"ERROR:\n{err_detail}\n\n"
            f"PREVIOUS CODE:\n```\n{code_text}\n```"
        )
        comp2 = chat_completion(
            profile,
            system_prompt=DRAFT_SYSTEM_PROMPT,
            user_prompt=fix_prompt,
            max_tokens=plan.max_output_tokens,
            deep=False,
            timeout_s=45.0,
        )
        code_text = extract_fenced_code(comp2["content"])
        out_path.write_text(code_text, encoding="utf-8")
        validation = validate_staged_file(out_path, smoke_cmd=smoke_cmd, repo_root=repo_root)
        healed = bool(validation["syntax_ok"] and (not validation["smoke"] or validation["smoke"]["ok"]))

    elapsed_s = round(time.perf_counter() - t0, 3)
    draft_ok = bool(validation["syntax_ok"] and (not validation["smoke"] or validation["smoke"]["ok"]))
    saved_tok = max(0, estimate_tokens(code_text, code_heavy=True) + plan.est_input_tokens // 2)

    record_telemetry_event(
        {
            "tool": "draft",
            "status": "ok" if draft_ok else "needs_review",
            "deep": False,
            "tier": profile.tier,
            "model_id": profile.model_id,
            "elapsed_s": elapsed_s,
            "cloud_tokens_saved_est": saved_tok,
            "verified_count": 1 if draft_ok else 0,
            "flagged_count": 0 if draft_ok else 1,
        }
    )

    return {
        "status": "ok" if draft_ok else "needs_review",
        "staged_path": str(out_path),
        "bytes": len(code_text.encode("utf-8")),
        "lines": len(code_text.splitlines()),
        "healed": healed,
        "validation": validation,
        "metrics": {
            "elapsed_s": elapsed_s,
            "cloud_tokens_saved_est": saved_tok,
            "model_id": profile.model_id,
            "tier": profile.tier,
        },
    }


def run_draft(
    *,
    target_file: str,
    prompt: str,
    context_files: list[str] | None = None,
    repo: str | None = None,
    staging_dir: str | None = None,
    smoke_cmd: list[str] | str | None = None,
    async_job: bool = False,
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
                profile,
                target_file=target_file,
                prompt=prompt,
                context_files=context_files,
                repo=repo,
                staging_dir=staging_dir,
                smoke_cmd=smoke_cmd,
            ),
            max_slots=profile.max_slots,
            exclusive=False,
        )
    return _execute_draft(
        profile,
        target_file=target_file,
        prompt=prompt,
        context_files=context_files,
        repo=repo,
        staging_dir=staging_dir,
        smoke_cmd=smoke_cmd,
    )


def _execute_review(
    profile: ModelProfile,
    *,
    repo: str,
    files: list[str] | None = None,
    include_git_diff: bool = True,
    focus: str = "",
    deep: bool = False,
) -> dict[str, Any]:
    repo_root = _resolve_repo(repo)
    assert repo_root is not None
    context_items = resolve_context_items(files or [], repo_root=repo_root, require_exists=True)
    target_paths = [p for p, _ in context_items]

    # Step 1: Sub-second deterministic CPU truth checks ALWAYS run first
    cpu_checks = run_deterministic_review_checks(repo_root, target_paths)

    review_prompt = (
        focus.strip()
        or "Review the working-tree diff and target files for logic defects, contract mismatches, "
        "safety hazards, or unhandled edge cases."
    )
    plan = build_execution_plan(
        profile,
        prompt=review_prompt,
        context_items=context_items,
        repo_root=repo_root,
        include_git_diff=include_git_diff,
        deep=deep,
    )
    if not plan.allowed:
        record_telemetry_event({"tool": "review", "status": "handoff_to_cloud", "deep": deep, "tier": profile.tier})
        return {
            "status": "handoff_to_cloud",
            "reason": plan.handoff_reason,
            "cpu_checks": cpu_checks,
        }

    t0 = time.perf_counter()
    # Review runs fast STANDARD by default (ending 100s-235s stalls!)
    chunk = plan.chunks[0]
    user_msg = f"REVIEW FOCUS: {review_prompt}\n"
    if not cpu_checks["ok"]:
        user_msg += f"CPU CHECK ALERTS: syntax_errors={len(cpu_checks['py_syntax_errors'])}, secrets={len(cpu_checks['secret_hits'])}\n"
    if chunk.text:
        user_msg += f"\nCONTEXT & DIFF:\n{chunk.text}\n"
    if len(plan.chunks) > 1:
        user_msg += f"\n[Note: showing chunk 1/{len(plan.chunks)}; pass specific `files` for targeted deeper review.]"

    comp = chat_completion(
        profile,
        system_prompt=REVIEW_SYSTEM_PROMPT,
        user_prompt=user_msg,
        max_tokens=plan.max_output_tokens,
        deep=deep,
        timeout_s=150.0 if deep else 60.0,
    )
    parsed = parse_structured_response(comp["content"])

    virtual_sources: dict[str, list[str]] = {}
    if include_git_diff:
        diff_txt = capture_git_diff(repo_root)
        if diff_txt.strip():
            virtual_sources["working_tree.patch"] = diff_txt.splitlines()

    grounding = verify_grounded_items(
        parsed["items"],
        source_paths=target_paths,
        repo_root=repo_root,
        virtual_sources=virtual_sources,
    )
    elapsed_s = round(time.perf_counter() - t0, 3)
    saved_tok = max(0, plan.est_input_tokens - estimate_tokens(parsed["summary"]))

    record_telemetry_event(
        {
            "tool": "review",
            "status": "ok",
            "deep": deep,
            "tier": profile.tier,
            "model_id": profile.model_id,
            "elapsed_s": elapsed_s,
            "prompt_tokens": comp["prompt_tokens"],
            "completion_tokens": comp["completion_tokens"],
            "cloud_tokens_saved_est": saved_tok,
            "verified_count": grounding["verified_count"],
            "flagged_count": grounding["flagged_count"],
        }
    )

    return {
        "status": "ok",
        "cpu_checks": cpu_checks,
        "summary": parsed["summary"],
        "findings": grounding["items"],
        "open_questions": parsed["open_questions"],
        "grounding": {
            "parsed_json": parsed["parsed_json"],
            "verified_count": grounding["verified_count"],
            "flagged_count": grounding["flagged_count"],
            "verified_pct": grounding["verified_pct"],
            "verify_ms": grounding["elapsed_ms"],
        },
        "metrics": {
            "elapsed_s": elapsed_s,
            "prompt_tokens": comp["prompt_tokens"],
            "completion_tokens": comp["completion_tokens"],
            "saw_thinking": comp["saw_thinking"],
            "cloud_tokens_saved_est": saved_tok,
            "model_id": profile.model_id,
            "tier": profile.tier,
            "deep": deep,
        },
    }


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
        # Even if local LLM is offline, still return deterministic CPU checks cleanly
        repo_root = _resolve_repo(repo)
        assert repo_root is not None
        ctx = resolve_context_items(files or [], repo_root=repo_root, require_exists=True)
        return {
            "status": profile.state.lower(),
            "cpu_checks": run_deterministic_review_checks(repo_root, [p for p, _ in ctx]),
            "error": profile.error or f"Local model {profile.state}; CPU checks completed.",
        }

    if async_job:
        return get_sprint_manager().submit(
            "review",
            lambda: _execute_review(
                profile,
                repo=repo,
                files=files,
                include_git_diff=include_git_diff,
                focus=focus,
                deep=deep,
            ),
            max_slots=profile.max_slots,
            exclusive=deep,
        )

    return _execute_review(
        profile,
        repo=repo,
        files=files,
        include_git_diff=include_git_diff,
        focus=focus,
        deep=deep,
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

    if act == "status":
        p_dict = asdict(prof)
        return {
            "status": "ok",
            "profile": p_dict,
            "goal_metrics": metrics,
            "active_jobs": mgr.list_jobs(),
            "ledger_line": format_ledger_status_line(p_dict, metrics),
        }

    if act == "calibrate":
        return calibrate_profile(prof)

    if act in {"start", "load", "unload", "stop"}:
        res = run_lifecycle_action(act, profile_name=profile_name, user_confirmed=user_confirmed)
        refreshed = discover_backend(api_url=api_url) if res.get("ok") else prof
        return {
            **res,
            "profile": asdict(refreshed),
            "ledger_line": format_ledger_status_line(asdict(refreshed), metrics),
        }

    return {
        "status": "error",
        "error": f"Unknown runtime action '{action}'. Use: status, collect, jobs, calibrate, start, load, unload, stop.",
    }
