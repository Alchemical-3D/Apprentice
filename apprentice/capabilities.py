"""Wave x Tier Capability Registry — delegates tier specialization cleanly to `apprentice.tiers`."""
from __future__ import annotations

import os
from typing import Any

from . import __version__
from .tiers import TIER_PROFILES, get_tier_profile, get_tier_strategy, normalize_tier

# Code-pinned active wave — bump ONLY after Wave N passes R1 + R2 + R3 gates.
ENABLED_WAVE: int | str = "3B"

WAVE_RANK: dict[str, int] = {"0": 0, "1": 1, "2": 2, "3A": 3, "3B": 4, "4": 5}
_WAVE_ALIASES: dict[str, str] = {"0": "0", "1": "1", "2": "2", "3": "3A", "3a": "3A", "3b": "3B", "4": "4"}

ALL_TIERS: tuple[str, ...] = ("0-GPU", "S", "M", "L")
GPU_TIERS: tuple[str, ...] = ("S", "M", "L")
MEDIUM_PLUS_TIERS: tuple[str, ...] = ("M", "L")
LARGE_ONLY_TIERS: tuple[str, ...] = ("L",)

CAPABILITY_MATRIX: dict[str, dict[str, Any]] = {
    # Wave 0 — 0-GPU Deterministic Python Foundation (Universal / Offline)
    "read.outline":        {"min_wave": "0",  "tiers": ALL_TIERS,         "gpu": False},
    "read.extract":        {"min_wave": "0",  "tiers": ALL_TIERS,         "gpu": False},
    "read.sieve":          {"min_wave": "0",  "tiers": ALL_TIERS,         "gpu": False},
    "read.slice":          {"min_wave": "0",  "tiers": ALL_TIERS,         "gpu": False},
    "review.cpu":          {"min_wave": "0",  "tiers": ALL_TIERS,         "gpu": False},
    "review.tests":        {"min_wave": "0",  "tiers": ALL_TIERS,         "gpu": False},
    "review.validators":   {"min_wave": "0",  "tiers": ALL_TIERS,         "gpu": False},
    "runtime.control":     {"min_wave": "0",  "tiers": ALL_TIERS,         "gpu": False},
    # Wave 1 — All GPU Tiers (S/M/L): Single-File Architecture C Span-Locator Read
    "read.answer":         {"min_wave": "1",  "tiers": GPU_TIERS,         "gpu": True},
    "read.auto":           {"min_wave": "1",  "tiers": GPU_TIERS,         "gpu": True, "allow_degraded": True},
    "runtime.calibrate":   {"min_wave": "1",  "tiers": GPU_TIERS,         "gpu": True, "allow_degraded": True},
    # Wave 2 — Tier S Specialization, Async Hiding, Lifecycle & Tight 1-File Diff
    "read.async":          {"min_wave": "2",  "tiers": GPU_TIERS,         "gpu": True},
    "review.gpu_1file":    {"min_wave": "2",  "tiers": GPU_TIERS,         "gpu": True},
    "runtime.async_pool":  {"min_wave": "2",  "tiers": ALL_TIERS,         "gpu": False},
    "runtime.lifecycle":   {"min_wave": "2",  "tiers": ALL_TIERS,         "gpu": False},
    # Wave 3A — Tier M/L: 2-Slot Parallel Fan-Out, Multi-File GPU & Diff Review
    "read.tasks":          {"min_wave": "3A", "tiers": MEDIUM_PLUS_TIERS, "gpu": True},
    "read.multi_file_gpu": {"min_wave": "3A", "tiers": MEDIUM_PLUS_TIERS, "gpu": True},
    "read.git_diff":       {"min_wave": "3A", "tiers": MEDIUM_PLUS_TIERS, "gpu": True},
    "review.gpu":          {"min_wave": "3A", "tiers": MEDIUM_PLUS_TIERS, "gpu": True},
    # Wave 3B — Tier M/L: Bounded 30-80L Drafts
    "draft.bounded":       {"min_wave": "3B", "tiers": MEDIUM_PLUS_TIERS, "gpu": True},
    # Wave 4 — Tier L ONLY: Wide Fan-Out, 80-130L Draft, Map, Deep
    "read.map":            {"min_wave": "4",  "tiers": LARGE_ONLY_TIERS,  "gpu": True},
    "draft.large":         {"min_wave": "4",  "tiers": LARGE_ONLY_TIERS,  "gpu": True},
    "deep":                {"min_wave": "4",  "tiers": LARGE_ONLY_TIERS,  "gpu": True},
}

MIN_READ_FLOOR_BYTES = 4096


def normalize_wave(val: int | str | None) -> str:
    key = str(ENABLED_WAVE if val is None else val).strip().lower()
    return _WAVE_ALIASES.get(key, "0")


def wave_rank(val: int | str | None) -> int:
    return WAVE_RANK[normalize_wave(val)]


def get_active_wave() -> str:
    """Return active wave (honors APPRENTICE_WAVE_OVERRIDE strictly when valid)."""
    raw_ov = os.environ.get("APPRENTICE_WAVE_OVERRIDE", "").strip().lower()
    return _WAVE_ALIASES[raw_ov] if raw_ov in _WAVE_ALIASES else normalize_wave(ENABLED_WAVE)


def build_arch_c_system(tier: str | None = "M") -> str:
    """Delegate Arch-C system prompt composition to the active runtime TierStrategy."""
    return get_tier_strategy(tier).build_arch_c_system()


def build_review_1file_system(tier: str | None = "M") -> str:
    """Delegate 1-file diff critic prompt composition to the active runtime TierStrategy."""
    return get_tier_strategy(tier).build_review_1file_system()


def build_draft_system(tier: str | None = "M") -> str:
    """Delegate bounded draft prompt composition to the active runtime TierStrategy."""
    return get_tier_strategy(tier).build_draft_system()


def is_wave_enabled(min_wave: int | str, *, wave: int | str | None = None) -> bool:
    cur = get_active_wave() if wave is None else normalize_wave(wave)
    return wave_rank(cur) >= wave_rank(min_wave)


def check_allowed(
    op: str, *, tier: str = "0-GPU", wave: int | str | None = None, vram_regime: str = "full_vram",
) -> tuple[bool, dict[str, Any] | None]:
    """Fail-closed capability gate returning (allowed, rejection_payload | None)."""
    cur_wave = get_active_wave() if wave is None else normalize_wave(wave)
    norm_tier = normalize_tier(tier)
    spec = CAPABILITY_MATRIX.get(op)
    if spec is None:
        return False, {"status": "wave_disabled", "capability": op, "active_wave": cur_wave, "reason": f"Unknown capability '{op}'."}
    req_wave = str(spec["min_wave"])
    if wave_rank(cur_wave) < wave_rank(req_wave):
        return False, {
            "status": "wave_disabled", "capability": op, "active_wave": cur_wave, "required_wave": req_wave,
            "reason": f"Capability '{op}' requires Wave {req_wave} (active: Wave {cur_wave}). Use active Wave {cur_wave} tools or handle natively.",
        }
    if spec["gpu"] and norm_tier not in spec["tiers"]:
        allowed = list(spec["tiers"])
        return False, {
            "status": "handoff_to_cloud", "capability": op, "active_wave": cur_wave, "tier": norm_tier, "allowed_tiers": allowed,
            "reason": f"Capability '{op}' requires Tier {'/'.join(allowed)} (active: {norm_tier}); handle natively on cloud.",
        }
    if spec["gpu"] and vram_regime == "degraded_offload" and not spec.get("allow_degraded", False):
        return False, {
            "status": "handoff_to_cloud", "capability": op, "active_wave": cur_wave, "tier": norm_tier, "vram_regime": "degraded_offload",
            "reason": "Local backend in degraded CPU-offload regime; use Wave 0 0-GPU tools or handle natively on cloud.",
        }
    return True, None


def active_read_modes(wave: int | str | None = None, tier: str | None = "0-GPU") -> list[str]:
    cur = get_active_wave() if wave is None else normalize_wave(wave)
    modes = ["outline", "extract", "sieve", "slice"]
    if is_wave_enabled("1", wave=cur):
        modes = ["auto", "answer", *modes]
    # read.map intentionally deferred (GPU-L Charter Option 3) pending post-Wave-4 D1-D6 evaluation.
    return modes


def active_runtime_actions(wave: int | str | None = None) -> list[str]:
    cur = get_active_wave() if wave is None else normalize_wave(wave)
    actions = ["status", "on", "off"]
    if is_wave_enabled("1", wave=cur):
        actions.extend(["0gpu", "calibrate"])
    if is_wave_enabled("2", wave=cur):
        actions.extend(["collect", "jobs", "start", "load", "unload", "stop"])
    return actions


def active_tool_definitions(wave: int | str | None = None, tier: str | None = None) -> list[dict[str, Any]]:
    """Build wave-filtered MCP tool schemas (<= 4 tools, <= 26 params; tier specifics flow via inline contract)."""
    cur = get_active_wave() if wave is None else normalize_wave(wave)
    norm = None if tier is None else normalize_tier(tier)
    r_modes, rt_actions = active_read_modes(cur, norm), active_runtime_actions(cur)
    has_w1, has_w2 = is_wave_enabled("1", wave=cur), is_wave_enabled("2", wave=cur)
    has_w3a, has_w3b = is_wave_enabled("3A", wave=cur), is_wave_enabled("3B", wave=cur)
    has_w4_l = is_wave_enabled("4", wave=cur) and (norm is None or get_tier_profile(norm).allow_deep)

    if not has_w1:
        rd_mode_desc = "extract (default; 1-call verbatim blocks, do NOT pair with outline), outline (AST/heading map >=4KB), sieve (logs >=4KB), slice (#L ranges)."
    elif not has_w3a:
        rd_mode_desc = (
            "auto (default; <=4KB/#L->slice, .log->sieve, empty task->outline, >=4KB 1-file->grounded GPU answer w/ 0-GPU fallback), "
            "answer (1-file GPU), extract (0-GPU multi-file/fast), outline (0-GPU module/architecture map), sieve, slice."
        )
    else:
        rd_mode_desc = (
            "auto (default; <=4KB/#L->slice, .log->sieve, empty->outline, >=4KB/diff->GPU w/ 0-GPU fallback), "
            "answer (GPU), extract, outline, sieve, slice."
        )
    rd_files_desc = (
        "1 path for auto/answer (GPU), or 1+ paths for 0-GPU extract/outline/sieve/slice (`path#Lstart-Lend` supported)."
        if (has_w1 and not has_w3a)
        else "Paths or `path#Lstart-Lend` slices (batch in 1 call)."
    )
    rd_props: dict[str, Any] = {
        "task": {"type": "string", "description": "ALL targets/keywords in ONE string (OR-matched in 1 call: symbols, BOM/table terms, keys, or TBD/CONFLICT markers)."},
        "mode": {"type": "string", "default": "auto" if has_w1 else "extract", "enum": r_modes, "description": rd_mode_desc},
        "files": {"type": "array", "items": {"type": "string"}, "description": rd_files_desc},
        "repo": {"type": "string", "description": "Absolute path to repository root (never '.')."},
    }
    if has_w3a:
        rd_props["include_git_diff"] = {"type": "boolean", "default": False}
    if has_w2:
        rd_props["async_job"] = {
            "type": "boolean", "default": False,
            "description": (
                "Overlap 1-slot async read with other work before runtime(action='collect'); NEVER solo async+collect."
                if not has_w3a
                else "Background GPU read/tasks; overlap before runtime(action='collect'), never solo async+collect."
            ),
        }
    if has_w3a:
        rd_props["tasks"] = {
            "type": "array",
            "description": "Parallel sub-tasks (tier limits via runtime on).",
            "items": {
                "type": "object",
                "properties": {
                    "task": {"type": "string"},
                    "mode": {"type": "string", "enum": r_modes},
                    "files": {"type": "array", "items": {"type": "string"}},
                    "repo": {"type": "string"},
                    "include_git_diff": {"type": "boolean"},
                },
            },
        }
    if has_w4_l:
        rd_props["deep"] = {"type": "boolean", "default": False, "description": "Tier L exclusive high-reasoning mode (requires async_job=True)."}

    rd_desc = (
        "0-GPU deterministic extractor (AST outline, exact symbol/table/BOM/JSON/TOML/marker extract, log sieve, #L slice)."
        if not has_w1
        else (
            "0-GPU deterministic extractor + 1-file grounded local GPU span-locator reader (uniform >=4KB floor; auto falls back to 0-GPU offline)."
            if not has_w3a
            else "0-GPU deterministic extractor + grounded local GPU span-locator reader."
        )
    )
    tools: list[dict[str, Any]] = [{
        "name": "apprentice_read",
        "description": rd_desc,
        "inputSchema": {"type": "object", "properties": rd_props},
    }]

    if has_w3b:
        tools.append({
            "name": "apprentice_draft",
            "description": "Stage & validate bounded file-grounded tests/fixtures/templates/tools (`apply_on_ok=True` writes brand-new target).",
            "inputSchema": {
                "type": "object", "required": ["target_file", "prompt"],
                "properties": {
                    "target_file": {"type": "string"}, "prompt": {"type": "string"},
                    "context_files": {"type": "array", "items": {"type": "string"}}, "repo": {"type": "string"},
                    "smoke_cmd": {"type": "array", "items": {"type": "string"}},
                    "async_job": {"type": "boolean", "default": False}, "apply_on_ok": {"type": "boolean", "default": True},
                },
            },
        })

    rv_focus_desc = (
        "'' (AST+secrets+diff), 'tests' or 'tests:tests/a.py tests/b.py' (runs ALL listed tests + AST/secrets in 1 call), or 'validators' / 'validators:a,b'."
        if not has_w2
        else (
            "'' (AST+secrets+diff), 'tests[:a.py b.py]', 'validators[:a,b]', or 'gpu' (1-file code diff critic; S<=80L/8KB, M<=160KB, L<=320KB)."
            if not has_w3a
            else "'' (AST+secrets+diff), 'tests[:a.py b.py]', 'validators[:a,b]', or 'gpu' (code diff critic; non-code auto-skips)."
        )
    )
    rv_props: dict[str, Any] = {
        "repo": {"type": "string", "description": "Absolute path to repository root (never '.')."},
        "files": {
            "type": "array", "items": {"type": "string"},
            "description": (
                "Optional paths (pass 1 file for Wave-2 focus='gpu'; defaults to git-changed files for CPU checks)."
                if not has_w3a
                else "Optional paths (defaults to git-changed files)."
            ),
        },
        "include_git_diff": {"type": "boolean", "default": True, "description": "Include git diff (pass False if only syntax/secrets/tests needed)."},
        "focus": {"type": "string", "default": "", "description": rv_focus_desc},
    }
    if has_w2:
        rv_props["async_job"] = {
            "type": "boolean", "default": False,
            "description": (
                "Run CPU checks/tests/validators (0 GPU slots) or 1-file GPU critic in background; collect via runtime(action='collect')."
                if not has_w3a
                else "Run CPU checks/tests/validators (0 GPU slots) or GPU critic in background; collect via runtime(action='collect')."
            ),
        }
    if has_w4_l:
        rv_props["deep"] = {"type": "boolean", "default": False, "description": "Tier L exclusive high-reasoning diff critic (requires async_job=True)."}
    tools.append({
        "name": "apprentice_review",
        "description": (
            "0-GPU checks (<250ms AST, secrets, real-line diff), distilled unittest/pytest (focus='tests'), or user-owned validators (focus='validators:<name>')."
            if not has_w2
            else (
                "0-GPU checks/tests/validators (0-GPU async supported) + opt-in 1-file code diff GPU critic (focus='gpu')."
                if not has_w3a
                else "0-GPU checks/tests/validators (0-GPU async) + opt-in code diff GPU critic (focus='gpu')."
            )
        ),
        "inputSchema": {"type": "object", "required": ["repo"], "properties": rv_props},
    })

    rt_props: dict[str, Any] = {"action": {"type": "string", "default": "status", "enum": rt_actions}, "user_confirmed": {"type": "boolean", "default": False}}
    if has_w2:
        rt_props["job_ids"] = {"type": "array", "items": {"type": "string"}, "description": "Optional job IDs for action='collect'."}
        rt_props["wait_seconds"] = {"type": "number", "default": 50.0, "description": "Max seconds to wait on action='collect' (clamped 0..50s)."}
        rt_props["profile"] = {"type": "string", "default": "", "description": "Optional profile name for opt-in lifecycle commands (user_confirmed=True)."}
    rt_desc = (
        "Toggle session on/off (returns compact active Wave-0 contract inline) or query status."
        if not has_w1
        else (
            "Toggle session on/off, query status, or calibrate local backend."
            if not has_w2
            else "Toggle session on/off, collect/list async jobs, calibrate, or run user-confirmed lifecycle."
        )
    )
    tools.append({
        "name": "apprentice_runtime",
        "description": rt_desc,
        "inputSchema": {"type": "object", "properties": rt_props},
    })
    return tools


def server_instructions(wave: int | str | None = None) -> str:
    cur = get_active_wave() if wave is None else normalize_wave(wave)
    ver = f"r{__version__}"
    if cur == "0":
        return (
            f"Apprentice {ver} Wave 0 (0-GPU Deterministic Python ALWAYS ON Turn 1 for all models): "
            "apprentice_read(outline|extract|sieve|slice) and apprentice_review(AST/secrets/diff, focus='tests'|'validators:<name>')."
        )
    if cur == "1":
        return (
            f"Apprentice {ver} Wave 1 (0-GPU Python ALWAYS ON Turn 1 for all models; local GPU defaults AUTO—ON Turn 1 on Mid-Deep hosts, 0-GPU on fast hosts; override via apprentice_runtime): "
            "apprentice_read(auto|answer|outline|extract|sieve|slice), apprentice_review(AST/secrets/diff/tests/validators), "
            "apprentice_runtime(on|0gpu|off|status|calibrate)."
        )
    if cur == "2":
        return (
            f"Apprentice {ver} Wave 2 (0-GPU Python ALWAYS ON Turn 1 for all models; local GPU defaults AUTO—ON Turn 1 on Mid-Deep hosts, 0-GPU on fast hosts; override via apprentice_runtime for 1-file grounded GPU reads, 1-slot async/CPU pool, opt-in lifecycle & 1-file diff critic)."
        )
    if cur == "3A":
        return (
            f"Apprentice {ver} Wave 3A (0-GPU Python ALWAYS ON Turn 1 for all models; local GPU defaults AUTO—ON Turn 1 on Mid-Deep hosts, 0-GPU on fast hosts for Tier M/L 2-slot parallel tasks=, multi-file GPU reads, include_git_diff, async/CPU pool & multi-file code diff critic)."
        )
    if cur == "3B":
        return (
            f"Apprentice {ver} Wave 3B (0-GPU Python ALWAYS ON Turn 1 for all models; local GPU defaults AUTO—ON Turn 1 on Mid-Deep hosts, 0-GPU on fast hosts for Tier M/L 2-slot reads/reviews, include_git_diff, async pool & bounded 30-80L apprentice_draft)."
        )
    if cur == "4":
        return (
            f"Apprentice {ver} Wave 4 (0-GPU Python ALWAYS ON Turn 1 for all models; local GPU defaults AUTO on Mid-Deep hosts for "
            "Tier M/L multi-slot reads/reviews/drafts + Tier L exclusive async deep=True reasoning, wide <=12f review & <=130L brand-new drafts)."
        )
    return f"Apprentice {ver} Wave {cur} (0-GPU ALWAYS ON Turn 1; local GPU defaults AUTO on Mid-Deep hosts, override via apprentice_runtime)."


def build_tier_routing_hint(
    *, wave: str, tier: str, kb: int, eff_slots: int, vram_regime: str = "full_vram",
) -> str:
    """Single source of truth for Hook PreInvocation/UserPromptSubmit 1-line tier routing hints."""
    cur, norm = normalize_wave(wave), normalize_tier(tier)
    if cur == "0" or norm == "0-GPU":
        return get_tier_strategy("0-GPU").build_routing_hint(wave=cur, kb=kb, eff_slots=eff_slots)
    if vram_regime == "degraded_offload":
        return "[APPRENTICE DEGRADED OFFLOAD — 0-GPU PREFERRED] Slow offload detected; use Wave 0 `apprentice_read` & `apprentice_review` CPU receipts."
    return get_tier_strategy(norm).build_routing_hint(wave=cur, kb=kb, eff_slots=eff_slots)


def wave0_profile_dict(wave: str = "0") -> dict[str, Any]:
    """Return canonical synthetic 0-GPU profile dict for Wave 0 / GPU-off status & ledgers."""
    return {"state": "WAVE_0_READY", "wave": wave, "tier": "0-GPU", "model_id": "0-gpu-python", "context_length": 0}


def build_inline_contract(
    wave: int | str | None = None, tier: str = "0-GPU", *, validators: list[str] | None = None, vram_regime: str = "full_vram",
) -> dict[str, Any]:
    """Return compact, tier-specialized Cloud-Host contract (Plane 1) driven from active TierStrategy."""
    cur, norm = (get_active_wave() if wave is None else normalize_wave(wave)), normalize_tier(tier)
    has_w1, has_w2, has_w3a, has_w3b = (
        is_wave_enabled("1", wave=cur), is_wave_enabled("2", wave=cur),
        is_wave_enabled("3A", wave=cur), is_wave_enabled("3B", wave=cur),
    )
    degraded = (vram_regime == "degraded_offload") and has_w1 and (norm != "0-GPU")
    spec = get_tier_profile(norm)
    has_gpu = (spec.max_slots > 0) and not degraded
    can_draft = check_allowed("draft.bounded", tier=norm, wave=cur, vram_regime=vram_regime)[0]
    has_w4_l = is_wave_enabled("4", wave=cur) and has_gpu and spec.allow_deep
    eff_modes = [m for m in active_read_modes(cur, "0-GPU" if degraded else norm) if not (degraded and m in {"answer", "map"})]
    if has_w2:
        if has_w4_l:
            rd_args = "(task,mode,files,repo,include_git_diff,tasks,async_job,deep)"
        elif has_w3a and has_gpu and spec.max_slots >= 2:
            rd_args = "(task,mode,files,repo,include_git_diff,tasks,async_job)"
        else:
            rd_args = "(task,mode,files,repo,async_job)"
        rd_sig = f"mode={'|'.join(eff_modes)}; default=auto; args={rd_args}"
        rv_focus = "''|'gpu'|'tests:<a.py b.py>'|'validators:<a,b>'" if has_gpu else "''|'tests:<a.py b.py>'|'validators:<a,b>'"
        rv_sig = f"args=(repo,files,include_git_diff,focus={rv_focus},async_job{',deep' if has_w4_l else ''})"
        tier_rule = (
            f"Wave {cur} (degraded offload — 0-GPU): GPU paused; use mode='extract'|'outline'|'sieve'|'auto' & review CPU/tests; run runtime(action='calibrate') after freeing VRAM."
            if degraded else get_tier_strategy(norm).build_contract_rule(wave=cur)
        )
        can_mf = check_allowed("read.multi_file_gpu", tier=norm, wave=cur, vram_regime=vram_regime)[0]
        r3_draft = " & passing draft.validation.smoke" if can_draft else ""
        r3_scope = "heavy/multi-file GPU" if can_mf else "heavy GPU calls"
        rules = [
            "Call contract.tools directly with repo=<abs_path> (skip SKILL.md/.json/ls/stat). Keep task/prompt <=25w; known <4KB native, >=4KB/unknown mode='auto'.",
            tier_rule,
            f"Never double-call one file (no outline/extract+auto) or chase omitted tails. Trust returned blocks{r3_draft} without re-reading; overlap {r3_scope} via async_job=True & collect on ready_jobs.",
        ] if has_w3a else [
            "Pass repo=<abs_path>; call tools directly from contract.tools (skip .json schema reads). Read known <4KB natively; never ls/stat/wc—auto returns <=4KB verbatim (1ms).",
            tier_rule,
            "Async: set async_job=True ONLY when overlapping other work (extract/edits/async tests) before runtime(action='collect'); NEVER solo async + immediate collect.",
            "Never re-read returned verbatim hunks/blocks/slices/sieves or pre-read apprentice_draft context_files. Lifecycle (start|load|unload|stop) requires user_confirmed=True.",
        ]
    else:
        rd_sig = f"mode={'|'.join(eff_modes)}" + ("; default=auto" if has_w1 else "") + "; args=(task,mode,files,repo)"
        rv_sig = "args=(repo,files,include_git_diff,focus=''|'tests:<a.py b.py>'|'validators:<a,b>')"
        rules = (
            [
                "Pass repo=<abs_path> (never '.'). Read known <4KB single files natively with read_file; NEVER run ls/stat/wc just to check file size — use Wave 0 for >=4KB or unknown-size files/logs/batches.",
                "extract OR-matches ALL query terms & files=[...] in 1 single call with verbatim Lstart-Lend blocks; NEVER pair outline+extract on the same file.",
                "Never re-read returned verbatim blocks/slices/sieves natively. Use apprentice_review(repo, include_git_diff=False, focus='tests:a.py b.py') for 1-call AST/secrets+tests.",
            ]
            if not has_w1
            else [
                "Pass repo=<abs_path> (never '.'). Read known <4KB single files natively with read_file; NEVER run ls/stat/wc just to check file size — if size is unknown, call apprentice_read(mode='auto') directly (<=4KB returns verbatim in 1ms on 0-GPU).",
                (
                    "Wave 1 (degraded offload — 0-GPU): GPU paused; use mode='extract'|'outline'|'sieve'|'auto' (falls back to 0-GPU); run runtime(action='calibrate') after freeing VRAM."
                    if degraded
                    else "Wave 1 GPU (mode='auto'|'answer') is strictly 1-file sync (Tier S <=1 chunk; offline/unloaded/degraded auto falls back to 0-GPU extract). Batch multi-file reads via mode='extract' (0-GPU); NEVER pair outline+extract on the same file."
                ),
                "Never re-read returned verbatim hunks/blocks/slices/sieves natively. Use apprentice_review(repo, include_git_diff=False, focus='tests:a.py b.py') for 1-call AST/secrets+tests.",
            ]
        )
    tools_map: dict[str, str] = {"apprentice_read": rd_sig}
    if can_draft:
        draft_lim = "<=130L" if (is_wave_enabled("4", wave=cur) and has_gpu and spec.allow_deep) else "<=80L"
        tools_map["apprentice_draft"] = f"args=(target_file,prompt,context_files,repo,smoke_cmd,async_job,apply_on_ok); reads context_files internally; bounded {draft_lim} brand-new files"
    tools_map["apprentice_review"] = rv_sig
    tools_map["apprentice_runtime"] = f"action={'|'.join(active_runtime_actions(cur))}"
    contract: dict[str, Any] = {
        "gpu_calls": has_w1 and has_gpu,
        "tools": tools_map,
        "rules": rules,
    }
    if validators:
        contract["registered_validators"] = list(validators)
    return contract
