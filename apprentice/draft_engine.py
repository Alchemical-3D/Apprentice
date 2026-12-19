"""Tier M/L Bounded File-Grounded Draft Engine (`apprentice_draft`).

Enforces `Accuracy & Truth > Simplicity = Portability > Efficiency > Speed`:
  1. Fail-closed single-shot context planning (`max_chunks=1` — never drafts blind on silently truncated context).
  2. Deterministic oracle gate: syntax (`ast.parse`/JSON/MD fence), hardcoded secret literal scan, and allowlisted
     env-scrubbed `smoke_cmd` execution inside an ephemeral symlinked repo mirror.
  3. At most one targeted self-heal pass strictly on concrete oracle failures or token truncation (zero English regexes).
  4. Race-free brand-new-only target promotion (`open(..., "x")`, never overwrites existing files).
  5. Per-inference GPU slot permits (`mgr.gpu_slot`) released during CPU validation/smoke runs + honest post-slim metrics.
"""
from __future__ import annotations

import math
import re
import shutil
import time
import uuid
from pathlib import Path
from typing import Any, Callable

from .backends import ModelProfile, tier_effective_slots
from .draft_validation import (
    check_facade_import_leaks,
    extract_draft_import_summary,
    extract_draft_receipt_details,
    extract_fenced_code,
    resolve_facade_reexports,
    resolve_staging_dir,
    validate_staged_file,
)
from .extractors import AST_OUTLINE_SUFFIXES, build_code_outline, extract_failing_symbol_bodies as _extract_failing_symbol_bodies
from .foundation import ctx_safety_margin, has_symlink_component as _has_unsafe_symlink_component, is_path_within, unified_slot_cap
from .wire_budget import _compact_smoke_summary, _extract_smoke_test_count, measure_slim_wire_bytes
from .planner import build_execution_plan, compute_call_timeout_s, compute_gate_wait_s, estimate_tokens
from .safety import (
    SECRET_PATTERN_RE,
    SafetyFirewallError,
    inspect_path_security,
    load_forbidden_segments,
    redact_extended_secrets,
    redact_secrets,
    resolve_context_items,
)
from .sprint import record_telemetry_event
from .tiers import build_draft_system, get_tier_profile


def _is_draft_truncated(finish_reason: str, comp_tokens: int, max_tokens: int) -> bool:
    fr = (finish_reason or "").strip().lower()
    if fr == "length":
        return True
    return bool(max_tokens >= 256 and comp_tokens >= int(max_tokens * 0.98))


def _scan_secret_lines(text: str) -> list[int]:
    """Return 1-based line numbers containing potential hardcoded secret literals."""
    return [idx for idx, ln in enumerate(text.splitlines(), start=1) if SECRET_PATTERN_RE.search(ln)]


def _compute_draft_max_out(profile: ModelProfile, in_tok: int, *, shared_slot: bool) -> tuple[int, int, int]:
    """Compute (draft_max_out, eff_ctx, avail_out) from declarative TierProfileSpec & live unified KV."""
    spec = get_tier_profile(profile.tier)
    tier_cap = int(spec.draft_max_out or 2560)
    eff_slots = tier_effective_slots(profile, spec.max_slots)
    kv_unified = bool(getattr(profile, "kv_is_unified", True))
    eff_ctx = int(profile.context_length / eff_slots) if (shared_slot and kv_unified and eff_slots > 1) else max(2048, int(profile.context_length))
    avail_out = eff_ctx - in_tok - ctx_safety_margin(eff_ctx) - 384
    return min(tier_cap, max(0, avail_out)), eff_ctx, avail_out


def _draft_needs_exclusive(profile: ModelProfile, in_tok: int) -> bool:
    """Upgrade draft to exclusive GPU slot when input + tier draft output exceeds 1-slot unified KV share."""
    spec = get_tier_profile(profile.tier)
    eff_slots = tier_effective_slots(profile, spec.max_slots)
    if not bool(getattr(profile, "kv_is_unified", True)) or eff_slots <= 1:
        return False
    tier_cap = int(spec.draft_max_out or 2560)
    slot_lim = unified_slot_cap(profile.context_length, eff_slots, tier_cap)
    return (in_tok + 384) > slot_lim


def _promote_brand_new_target(repo_root: Path | None, target_file: str, code_text: str) -> tuple[str | None, str | None]:
    """Atomic, fail-closed promotion to a BRAND-NEW path inside repo_root (never overwrites existing files)."""
    if repo_root is None or not target_file.strip():
        return None, None
    raw = Path(target_file)
    dst_raw = raw if raw.is_absolute() else (repo_root / raw)
    if _has_unsafe_symlink_component(dst_raw):
        return None, "unsafe_target_path"
    dst = dst_raw.resolve(strict=False)
    if not is_path_within(dst, repo_root) or any(p.lower() == ".git" for p in dst.parts):
        return None, "unsafe_target_path"
    if inspect_path_security(dst, forbidden_segments=load_forbidden_segments(repo_root)):
        return None, "safety_blocked"
    if dst.exists():
        return None, "target_exists"
    try:
        dst.parent.mkdir(parents=True, exist_ok=True)
        with dst.open("x", encoding="utf-8") as fh:
            fh.write(code_text)
        return str(dst), None
    except FileExistsError:
        return None, "target_exists"
    except OSError as exc:
        return None, f"write_failed:{exc.errno}"


def _draft_quota_metrics(
    *, draft_ok: bool, promoted: bool = True, code_bytes: int, raw_context_bytes: int, prompt: str, resp_wire_obj: dict[str, Any],
) -> dict[str, Any]:
    """Honest post-slim draft quota accounting (0 savings claimed on failed or unpromoted drafts)."""
    code_tok = math.ceil(code_bytes / 3.5) if code_bytes > 0 else 0
    ctx_tok = int(raw_context_bytes / 3.5) if raw_context_bytes > 0 else 0
    native_base = code_tok + ctx_tok
    wire_bytes = measure_slim_wire_bytes(resp_wire_obj)
    if not draft_ok or not promoted or native_base <= 0:
        return {
            "native_baseline_tokens": native_base, "wire_bytes": wire_bytes,
            "net_tokens_saved": 0, "weighted_tokens_saved": 0,
            "net_savings_pct": 0.0,
        }
    prompt_tok = math.ceil(len(prompt.encode("utf-8", errors="ignore")) / 3.4)
    wire_tok = math.ceil(wire_bytes / 3.4) + 40 + prompt_tok
    net_tok = native_base - wire_tok
    wtok = (5 * code_tok) + ctx_tok - wire_tok
    return {
        "native_baseline_tokens": native_base, "wire_bytes": wire_bytes,
        "net_tokens_saved": net_tok, "weighted_tokens_saved": wtok,
        "net_savings_pct": round(100.0 * net_tok / native_base, 1),
    }


def validate_draft_inputs(
    *, target_file: str, prompt: str, context_files: list[str] | None,
    repo_root: Path | None, staging_dir: str | None,
) -> dict[str, Any]:
    """Fail-closed 0-probe validation of target path, prompt, staging dir, and context files."""
    t_clean, p_clean = (target_file or "").strip(), (prompt or "").strip()
    if not t_clean:
        raise ValueError("apprentice_draft requires a non-empty `target_file`.")
    if not p_clean:
        raise ValueError("apprentice_draft requires a non-empty `prompt`.")

    raw_t = Path(t_clean)
    safe_name = raw_t.name
    if not safe_name or safe_name in {".", ".."} or ".." in raw_t.parts or any(p.lower() == ".git" for p in raw_t.parts):
        raise SafetyFirewallError(f"[STAGING_UNSAFE] Invalid target_file: {target_file!r}")
    forbid = load_forbidden_segments(repo_root)
    if sec_t := inspect_path_security(t_clean, forbidden_segments=forbid):
        raise SafetyFirewallError(f"[SAFETY_FIREWALL] {sec_t}")
    if repo_root is not None:
        dst_cand = (raw_t if raw_t.is_absolute() else (repo_root / raw_t)).resolve(strict=False)
        if not is_path_within(dst_cand, repo_root):
            raise SafetyFirewallError(f"[REPO_BOUNDARY] target_file escapes repo {repo_root}: {target_file!r}")

    stage_root = resolve_staging_dir(staging_dir, repo_root=repo_root)
    probe_out = (stage_root / safe_name).resolve(strict=False)
    if not is_path_within(probe_out, stage_root):
        raise SafetyFirewallError(f"[STAGING_UNSAFE] Staged output escapes staging_dir: {target_file!r}")
    if sec_o := inspect_path_security(probe_out, forbidden_segments=forbid):
        raise SafetyFirewallError(f"[SAFETY_FIREWALL] {sec_o}")

    context_items = resolve_context_items(context_files or [], repo_root=repo_root, require_exists=True)
    return {
        "target_file": t_clean, "safe_name": safe_name, "prompt": p_clean,
        "repo_root": repo_root, "stage_root": stage_root, "context_items": context_items,
    }


def prepare_draft_request(
    *, prof: ModelProfile, validated: dict[str, Any],
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Build a fail-closed single-shot draft plan (max_chunks=1; never drops overflow context silently)."""
    p_clean, repo_root, context_items = validated["prompt"], validated["repo_root"], validated["context_items"]
    spec = get_tier_profile(prof.tier)
    tier_out_cap = int(spec.draft_max_out or 2560)
    plan = build_execution_plan(
        prof, prompt=p_clean, context_items=context_items, repo_root=repo_root,
        include_git_diff=False, deep=False, single_shot=True,
        max_output_tokens=tier_out_cap, max_chunks=1,
    )
    if not plan.allowed:
        return None, {
            "status": "handoff_to_cloud", "tier": prof.tier, "capability": "draft.bounded",
            "reason": plan.handoff_reason or "Draft context exceeds single-shot Tier budget; narrow `context_files` or pass #L slices.",
            **({"chunks_needed": len(plan.chunks), "max_chunks": 1} if plan.chunks else {}),
        }

    base_in_tok = plan.chunks[0].est_tokens if plan.chunks else plan.est_input_tokens
    full_avail_tok = max(0, int(prof.context_length) - base_in_tok - ctx_safety_margin(int(prof.context_length)) - 1024)
    reexport_ctx, reexport_map = resolve_facade_reexports(
        context_items, p_clean, repo_root, max_hops=2, max_chars=min(5200, max(0, int(full_avail_tok * 2.5))),
    )
    in_tok = base_in_tok + (estimate_tokens(reexport_ctx, code_heavy=True) if reexport_ctx else 0)
    need_excl = _draft_needs_exclusive(prof, in_tok)
    eff_slots = tier_effective_slots(prof, spec.max_slots)
    shared = (eff_slots > 1) and not need_excl
    draft_max_out, eff_ctx, avail_out = _compute_draft_max_out(prof, in_tok, shared_slot=shared)
    if avail_out < 512 and shared:
        need_excl, shared = True, False
        draft_max_out, eff_ctx, avail_out = _compute_draft_max_out(prof, in_tok, shared_slot=False)
    if avail_out < 512:
        return None, {
            "status": "handoff_to_cloud", "tier": prof.tier, "capability": "draft.bounded",
            "reason": f"Context ({in_tok} tok) leaves <512 output tokens in ctx={eff_ctx}; narrow `context_files` or pass #L slices.",
        }

    return {
        "target_file": validated["target_file"], "safe_name": validated["safe_name"], "prompt": p_clean,
        "repo_root": repo_root, "stage_root": validated["stage_root"], "plan": plan,
        "in_tok": in_tok, "draft_max_out": draft_max_out, "eff_ctx": eff_ctx,
        "eff_slots": eff_slots, "need_exclusive": need_excl,
        "reexport_ctx": reexport_ctx, "reexport_map": reexport_map,
    }, None


def _is_external_repo_env_error(smoke_stderr: str, staged_name: str) -> bool:
    """Return True if smoke traceback failed with ModuleNotFoundError/ImportError strictly outside staged_name."""
    if not smoke_stderr or ("ModuleNotFoundError:" not in smoke_stderr and "ImportError:" not in smoke_stderr):
        return False
    frames = re.findall(r'File "([^"]+)", line \d+', smoke_stderr)
    deepest = Path(frames[-1]).name if frames else ""
    return bool(deepest and deepest != staged_name and deepest not in {"loader.py", "__init__.py", "importlib.py", "_bootstrap.py"})


def execute_bounded_draft(
    *, prof: ModelProfile, prepared: dict[str, Any], smoke_cmd: list[str] | str | None,
    apply_on_ok: bool, is_async: bool, turn_budget_s: float, chat_fn: Callable[..., dict[str, Any]],
    mgr: Any, t0: float,
) -> dict[str, Any]:
    """Execute staged single-shot draft with per-call GPU slots, oracle checks, <=1 self-heal, and brand-new promote."""
    target_file, safe_name, prompt = prepared["target_file"], prepared["safe_name"], prepared["prompt"]
    repo_root, stage_root, plan = prepared["repo_root"], prepared["stage_root"], prepared["plan"]
    in_tok, draft_max_out, eff_ctx = prepared["in_tok"], prepared["draft_max_out"], prepared["eff_ctx"]
    eff_slots, need_excl = prepared["eff_slots"], prepared["need_exclusive"]

    sys_prompt = build_draft_system(prof.tier)
    base_ctx = plan.chunks[0].text if (plan.chunks and plan.chunks[0].text) else ""
    reexport_ctx, reexport_map = str(prepared.get("reexport_ctx") or ""), prepared.get("reexport_map") or {}
    ctx_text = f"{base_ctx}\n\n{reexport_ctx}" if (base_ctx and reexport_ctx) else (base_ctx or reexport_ctx)
    user_msg = f"TARGET FILE: {safe_name}\nTASK: {prompt}\n" + (f"\nREFERENCE CONTEXT:\n{ctx_text}\n" if ctx_text else "")
    stage_dir = stage_root / f"d_{uuid.uuid4().hex[:8]}"
    stage_dir.mkdir(parents=True, exist_ok=True)
    try:
        old_dirs = sorted(
            (d for d in stage_root.iterdir() if d.is_dir() and not d.is_symlink() and d.name.startswith("d_") and d != stage_dir),
            key=lambda p: p.stat().st_mtime,
        )
        for stale_d in old_dirs[:-31]:
            shutil.rmtree(stale_d, ignore_errors=True)
    except OSError:
        pass
    out_path = stage_dir / safe_name

    gate_wait_s = compute_gate_wait_s(prof, in_tok, out_tokens=float(draft_max_out), is_async=False)
    gpu_elapsed_s = 0.0
    prompt_tok = comp_tok = 0

    def _call_gpu(u_prompt: str, *, use_deep: bool = False) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
        nonlocal gpu_elapsed_s, prompt_tok, comp_tok
        rem_budget = turn_budget_s - (time.perf_counter() - t0)
        if rem_budget < 8.0:
            return None, {"status": "timeout", "tier": prof.tier, "model_id": prof.model_id, "error": "Draft turn budget exhausted before GPU call."}
        call_to = compute_call_timeout_s(
            prof, in_tokens=in_tok, max_output_tokens=draft_max_out,
            expected_out_tokens=float(draft_max_out), workers=max(1, mgr.active_slots()),
            is_async=is_async, deep=use_deep, rem_budget_s=rem_budget,
        )
        slot_wait_s = compute_gate_wait_s(prof, in_tok, out_tokens=float(draft_max_out), is_async=is_async, rem_budget_s=rem_budget)
        with mgr.gpu_slot(priority=(1 if is_async else 0), is_deep=(need_excl or use_deep), timeout_s=slot_wait_s, max_slots=eff_slots) as (acq, owner):
            if not acq:
                return None, {"status": "busy", "tier": prof.tier, "owner": owner, "reason": f"Local GPU gate busy ({owner}); retry shortly or draft natively."}
            try:
                comp = chat_fn(
                    prof, system_prompt=sys_prompt, user_prompt=u_prompt,
                    max_tokens=draft_max_out, deep=use_deep, timeout_s=call_to,
                    workers=max(1, mgr.active_slots()),
                    **({"workers_fn": mgr.peak_active_slots} if hasattr(mgr, "peak_active_slots") else {}),
                )
            except Exception as exc:
                st = "timeout" if (isinstance(exc, TimeoutError) or "timed out" in str(exc).lower() or "timeout" in str(exc).lower()) else "error"
                return None, {"status": st, "tier": prof.tier, "model_id": prof.model_id, "error": redact_extended_secrets(str(exc))}
        gpu_elapsed_s += float(comp.get("elapsed_s") or 0.0)
        prompt_tok += int(comp.get("prompt_tokens") or 0)
        comp_tok += int(comp.get("completion_tokens") or 0)
        return comp, None

    def _stage_and_validate(raw_content: str) -> tuple[str, dict[str, Any], list[int]]:
        code = extract_fenced_code(raw_content)
        if not code.strip():
            out_path.write_text("", encoding="utf-8")
            return "", {"syntax_ok": False, "syntax_error": "Empty draft output", "smoke": None}, []
        secret_lns = _scan_secret_lines(code)
        staged_txt = "\n".join(redact_secrets(ln) for ln in code.splitlines()) + "\n" if secret_lns else code
        out_path.write_text(staged_txt, encoding="utf-8")
        val = validate_staged_file(out_path, smoke_cmd=smoke_cmd, repo_root=repo_root, target_rel=target_file, staged_text=staged_txt)
        if secret_lns:
            val["secret_hits"] = secret_lns[:8]
        if val.get("syntax_ok") and (leaks := check_facade_import_leaks(code, reexport_map=reexport_map, prompt=prompt)):
            val["facade_import_leaks"] = leaks
        return code, val, secret_lns

    comp1, err1 = _call_gpu(user_msg)
    if err1 is not None or comp1 is None:
        fail = err1 or {"status": "error", "tier": prof.tier, "error": "Draft inference failed."}
        record_telemetry_event({
            "tool": "draft", "status": fail.get("status", "error"), "tier": prof.tier,
            "model_id": prof.model_id, "deep": False, "elapsed_s": round(time.perf_counter() - t0, 4),
            "gpu_elapsed_s": round(gpu_elapsed_s, 3), **({"async_job": True} if is_async else {}),
        })
        return fail

    last_comp_tok = int(comp1.get("completion_tokens") or 0)
    last_finish = str(comp1.get("finish_reason") or "")
    code_text, validation, secret_lns = _stage_and_validate(str(comp1.get("content") or ""))
    was_trunc = _is_draft_truncated(last_finish, last_comp_tok, draft_max_out)
    sm = validation.get("smoke") or {}
    smoke_rejected = bool(sm and not sm.get("ran") and not sm.get("ok"))
    smoke_failed = bool(sm and sm.get("ran") and not sm.get("ok"))

    healed, heal_err, used_deep = False, "", False
    ext_env_fail = bool(smoke_failed and _is_external_repo_env_error(str(sm.get("stderr") or ""), safe_name))
    if ext_env_fail:
        heal_err = "external_repo_import_error"
    facade_leaks = list(validation.get("facade_import_leaks") or [])
    need_heal = (was_trunc or not validation["syntax_ok"] or (smoke_failed and not ext_env_fail) or bool(secret_lns) or bool(facade_leaks)) and not smoke_rejected
    if need_heal and (turn_budget_s - (time.perf_counter() - t0)) > 12.0:
        err_parts = []
        if secret_lns:
            err_parts.append(
                f"Hardcoded secret literal detected on line(s) {secret_lns[:8]}; never write contiguous secret-shaped literals--"
                "assemble synthetic test fixtures dynamically at runtime "
                "(e.g. 'AKIA' + '0' * 16, 'sk-' + 'test' * 6, or '-----BEGIN ' + 'PRIVATE KEY-----')."
            )
        if validation.get("syntax_error"):
            err_parts.append(str(validation["syntax_error"]))
        if facade_leaks:
            err_parts.extend(facade_leaks)
        if smoke_failed:
            err_parts.append("\n".join(p for p in (sm.get("stderr"), sm.get("stdout")) if p)[-1800:] or "smoke failed")
        err_detail = "\n".join(err_parts) or "validation failed"
        code_est_tok = 0 if was_trunc else estimate_tokens(code_text, code_heavy=True)
        fit_ctx = bool(ctx_text and (in_tok + code_est_tok + draft_max_out + 512) <= eff_ctx)
        ctx_ref = f"\nREFERENCE CONTEXT:\n{ctx_text}\n" if fit_ctx else "\n"
        use_deep_heal = False
        if was_trunc:
            fix_prompt = (
                f"Previous draft of `{safe_name}` was TRUNCATED at {len(code_text.splitlines())} lines (max_tokens={draft_max_out}). "
                f"Rewrite the COMPLETE file concisely (keep all required assertions/cases, drop verbose comments/docstrings).\n"
                f"ORIGINAL TASK: {prompt}{ctx_ref}"
            )
        else:
            prev_safe = "\n".join(redact_secrets(ln) for ln in code_text.splitlines()) if secret_lns else code_text
            pinned_defs = _extract_failing_symbol_bodies(err_detail, code_text, ctx_text) if smoke_failed else ""
            pin_ref = f"\nEXACT TARGET DEFINITIONS FOR FAILING TEST(S):\n{pinned_defs}\n" if pinned_defs else ""
            behavioral_smoke_heal = bool(
                smoke_failed and pinned_defs and validation["syntax_ok"] and not facade_leaks and not secret_lns
                and not any(e in err_detail for e in ("ImportError", "ModuleNotFoundError", "AttributeError", "NameError"))
            )
            focus_heal = bool(behavioral_smoke_heal and len(ctx_text) > 16000)
            use_deep_heal = bool(behavioral_smoke_heal and prof.allow_deep and prof.is_thinking_model)
            heal_ctx_ref = "\n" if focus_heal else ctx_ref
            fix_prompt = (
                f"Fix the failure in `{safe_name}` and return ONLY ONE complete fenced code block. "
                f"Check EXACT TARGET DEFINITIONS and failing traceback/locals carefully (input formats, length/validation guards, return shapes, prefixes). "
                f"Fix the root cause without weakening or inverting test assertions, and never emit real credential literals.\n"
                f"ORIGINAL TASK: {prompt}\nERROR:\n{err_detail}{pin_ref}{heal_ctx_ref}PREVIOUS CODE:\n```\n{prev_safe}\n```"
            )
        used_deep = use_deep_heal
        comp2, err2 = _call_gpu(fix_prompt, use_deep=use_deep_heal)
        if comp2 is not None:
            last_comp_tok = int(comp2.get("completion_tokens") or 0)
            last_finish = str(comp2.get("finish_reason") or "")
            code_text, validation, secret_lns = _stage_and_validate(str(comp2.get("content") or ""))
            was_trunc = _is_draft_truncated(last_finish, last_comp_tok, draft_max_out)
            sm = validation.get("smoke") or {}
            healed = bool(validation["syntax_ok"] and not secret_lns and not validation.get("facade_import_leaks") and not was_trunc and (not sm or sm.get("ok")))
        elif err2 is not None:
            heal_err = str(err2.get("error") or err2.get("reason") or err2.get("status"))

    elapsed_s = round(time.perf_counter() - t0, 4)
    gpu_elapsed_s = round(gpu_elapsed_s, 3)
    sm_final = validation.get("smoke") or {}
    draft_ok = bool(validation["syntax_ok"] and not secret_lns and not validation.get("facade_import_leaks") and not was_trunc and (not sm_final or sm_final.get("ok")))
    written_path, apply_skip = _promote_brand_new_target(repo_root, target_file, code_text) if (draft_ok and apply_on_ok) else (None, None)

    code_bytes = len(code_text.encode("utf-8", errors="ignore"))
    line_count = len(code_text.splitlines())
    outline: list[str] = []
    receipt_details: dict[str, Any] = {"imports": [], "test_methods": [], "private_imports": []}
    if draft_ok and code_bytes > 0 and out_path.suffix.lower() in AST_OUTLINE_SUFFIXES:
        try:
            if out_path.suffix.lower() == ".py":
                receipt_details = extract_draft_receipt_details(code_text)
            raw_ol = list(build_code_outline(out_path, repo_root=stage_dir, include_doc=False).get("items") or [])
            t_set = set(receipt_details.get("test_methods") or [])
            if t_set:
                compact_ol: list[str] = []
                for it in raw_ol:
                    if any(f"def {tm}(" in it for tm in t_set):
                        continue
                    if ": class " in it and any(f"{tm}(" in it for tm in t_set):
                        head_cls = it.split(": class ", 1)[0] + ": class " + it.split(": class ", 1)[1].split(":", 1)[0]
                        compact_ol.append(head_cls)
                    else:
                        compact_ol.append(it)
                raw_ol = compact_ol
            outline = raw_ol[:12]
        except (ValueError, OSError):
            outline = []

    facade_leak_list = list(validation.get("facade_import_leaks") or [])
    priv_leak_count = len(facade_leak_list) if facade_leak_list else len(receipt_details.get("private_imports") or [])
    validation["private_import_leaks"] = priv_leak_count
    validation["secret_hits_count"] = len(secret_lns)
    smoke_test_count = _extract_smoke_test_count(sm_final) if (isinstance(sm_final, dict) and sm_final.get("ok") is True) else None
    test_methods = list(receipt_details.get("test_methods") or [])
    test_count = smoke_test_count if smoke_test_count is not None else (len(test_methods) if test_methods else None)
    receipt_note: str | None = None
    if draft_ok and written_path:
        smoke_clause = ""
        if isinstance(sm_final, dict) and sm_final.get("ok") is True:
            sm_sum = _compact_smoke_summary(sm_final)
            smoke_clause = f", smoke passed ({sm_sum})" if sm_sum else ", smoke passed"
        receipt_note = (
            f"Receipt is authoritative ({line_count}L, 0 secrets, {priv_leak_count} priv-leaks{smoke_clause}); "
            "skip re-read/re-smoke unless editing."
        )

    resp: dict[str, Any] = {
        "status": "ok" if draft_ok else "needs_review",
        "tier": prof.tier, "model_id": prof.model_id,
        "target_file": target_file, "staged_path": str(out_path),
        **({"written_path": written_path} if written_path else {}),
        **({"apply_skipped": apply_skip} if apply_skip else {}),
        "bytes": code_bytes, "lines": line_count, "line_count": line_count,
        "healed": healed, "validation": validation,
        **({"imports": receipt_details["imports"]} if receipt_details["imports"] else {}),
        **({"test_count": test_count} if test_count is not None else {}),
        **({"test_methods": test_methods} if test_methods else {}),
        **({"outline": outline} if outline else {}),
        **({"receipt_note": receipt_note} if receipt_note else {}),
        **({"output_truncated": True} if was_trunc else {}),
        **({"heal_error": heal_err} if heal_err else {}),
    }
    quota = _draft_quota_metrics(
        draft_ok=draft_ok, promoted=bool(written_path), code_bytes=code_bytes, raw_context_bytes=plan.raw_input_bytes,
        prompt=prompt, resp_wire_obj=resp,
    )
    resp["metrics"] = {
        "elapsed_s": elapsed_s, "gpu_elapsed_s": gpu_elapsed_s,
        "raw_input_bytes": plan.raw_input_bytes, "prompt_tokens": prompt_tok, "completion_tokens": comp_tok,
        **({"async_job": True} if is_async else {}),
        **quota,
    }
    record_telemetry_event({
        "tool": "draft", "status": resp["status"], "tier": prof.tier, "model_id": prof.model_id,
        "deep": used_deep, "elapsed_s": elapsed_s, "gpu_elapsed_s": gpu_elapsed_s,
        "verified_count": 1 if draft_ok else 0, "flagged_count": 0 if draft_ok else 1,
        "healed": healed, **({"async_job": True} if is_async else {}),
        "net_tokens_saved": int(quota.get("net_tokens_saved") or 0),
        "weighted_tokens_saved": int(quota.get("weighted_tokens_saved") or 0),
        "native_baseline_tokens": int(quota.get("native_baseline_tokens") or 0),
    })
    return resp
