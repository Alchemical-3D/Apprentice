"""Unified backend discovery, probing, EMA self-calibration, VRAM speed-regime guard, and lifecycle hooks.

100%-VRAM-resident local model scope ONLY:
  - llama.cpp (`llamacpp`, :8080, `/props` + `/v1/models`, single-model & Router Mode + llama-swap)
  - LM Studio (`lmstudio`, :1234, `/api/v1/models` -> `/api/v0/models`)
  - Ollama (`ollama`, :11434, `/api/ps`)
  - Generic OpenAI-compatible (`openai_compat`, `/v1/models`)

Absorbs `backend_probes.py` and `lifecycle.py`, delegates cross-OS GPU telemetry to `gpu_probe.py`,
and shares the zero-heavy-import profile schema in `foundation.py`.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

try:
    import fcntl
except ImportError:  # Windows / non-POSIX
    fcntl = None  # type: ignore[assignment]
try:
    import winreg
except ImportError:  # Non-Windows
    winreg = None  # type: ignore[assignment]

from .cancel import (
    AbortableHTTPHandler,
    AbortableHTTPSHandler,
    CancelToken,
    RequestCancelledError,
    get_cancel_token,
    is_request_cancelled,
    reset_cancel_token,
    set_cancel_token,
)
from .telemetry import invalidate_backend_probe_cache, parse_utc_iso as _parse_utc_iso
from .foundation import (
    PROFILE_VIEW_FIELDS,
    atomic_write_json as _io_atomic_write_json,
    ctx_safety_margin,
    env_float,
    env_int,
    read_json_dict,
    resolve_cache_dir,
    safe_subprocess_cwd,
    serialize_profile_view,
    split_cmd_tokens,
    subprocess_isolation_kwargs,
    unified_slot_cap,
)
from .gpu_probe import (
    MIN_GPU_VRAM_BYTES as _MIN_GPU_VRAM_BYTES,
    MIN_GPU_VRAM_MIB as _MIN_GPU_VRAM_MIB,
    filter_pinned_gpus,
    find_nvidia_smi as _gp_find_nvidia_smi,
    gpu_tag as _gpu_tag,
    has_unprobed_drm_gpu as _gp_has_unprobed_drm_gpu,
    probe_host_ram_gib,
    probe_local_gpus as _gp_probe_local_gpus,
    probe_macos_gpus as _gp_probe_macos_gpus,
    probe_windows_gpus as _gp_probe_windows_gpus,
    query_xe_vram_bytes as _gp_query_xe_vram_bytes,
    resolve_pinned_gpu,
    select_active_gpu,
)
from .safety import SafetyFirewallError, redact_extended_secrets, validate_loopback_url
from .tiers import TIER_PROFILES

DEFAULT_ENDPOINTS: tuple[tuple[str, str], ...] = (
    ("llamacpp", "http://127.0.0.1:8080/v1"),
    ("lmstudio", "http://127.0.0.1:1234/v1"),
    ("ollama", "http://127.0.0.1:11434/v1"),
)

# 100%-VRAM-resident seed speeds derived directly from declarative TIER_PROFILES (single source of truth).
TIER_SEED_DEFAULTS: dict[str, dict[str, Any]] = {
    t: {"pp_tok_s": s.pp_seed, "tg_tok_s": s.tg_seed, "max_slots": s.max_slots, "allow_deep": s.allow_deep}
    for t, s in TIER_PROFILES.items()
    if t != "0-GPU"
}

DEGRADED_TG_FLOOR = 25.0
DEGRADED_PP_FLOOR = 400.0
DEGRADED_MIN_SAMPLES = 2
DEGRADED_VRAM_PCT_FLOOR = 85.0

# Empirically calibrated timeout backoff & recovery constants (Sub-Phase 3.3 Soft Target 3)
STEPDOWN_COOLDOWN_S = 600.0         # 10 min expiry for slot step-down & timeout ceiling (unified w/ conc window)
CONC_TIMEOUT_WINDOW_S = 600.0       # Sliding window for concurrent multi-slot timeout detection
CONC_SIBLING_DEBOUNCE_S = 2.0       # Sibling concurrent timeout debounce to prevent double step-down
POST_TIMEOUT_DRAIN_WINDOW_S = 60.0  # Suppress post-timeout zombie-drain EMA poisoning
FAST_STREAK_RECOVERY = 5            # Consecutive fast calls to heal stepped-down slots & timeout ceiling
DEGRADED_RECOVERY_TTL_S = 1800.0    # Re-probe heuristic degraded_offload after 30 min idle
_DUAL_GPU_MIN_FREE_GIB = 0.50

PARAM_SIZE_RE = re.compile(r"(?:^|[-_/:@])(e)?(\d+(?:\.\d+)?)b(?=$|[-_/:@.]|[-_]a\d)", re.IGNORECASE)
ACTIVE_PARAM_RE = re.compile(r"(?:^|[-_/:@])a(\d+(?:\.\d+)?)b(?=$|[-_/:@.])", re.IGNORECASE)
THINKING_HINT_RE = re.compile(
    r"(?:qwen[34]|gemma-?4|glm-?4\.[567]|nemotron[-_a-z0-9]*3|cascade-?3|glimmer|gpt-?oss|deepseek-r1|inkling|\bqwq\b|\br1\b|thinking|reasoner)",
    re.IGNORECASE,
)
_THINK_BLOCK_RE = re.compile(
    r"<think>.*?</think>|<\|thought\|>.*?<\|thought\|>|"
    r"<\|channel\|>analysis<\|message\|>.*?(?:<\|end\|>(?:<\|start\|>assistant)?)?<\|channel\|>final<\|message\|>",
    re.DOTALL,
)
_ENG_SANITIZE_RE = re.compile(r"[^A-Za-z0-9._-]+")
_HW_SEG_RE = re.compile(r"(?:^|\|)(hw=[A-Za-z0-9_-]+)(?:$|\|)")
PROFILE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,63}$")


@dataclass
class ModelProfile:
    """Live discovered and self-calibrated capability profile for a 100%-VRAM local model."""

    backend: str
    api_url: str
    state: str  # ONLINE_READY | UNLOADED | OFFLINE
    model_id: str
    context_length: int
    tier: str  # S | M | L
    is_thinking_model: bool
    pp_tok_s: float
    tg_tok_s: float
    max_slots: int
    allow_deep: bool
    samples: int = 0
    error: str | None = None
    loaded_models: list[str] | None = None
    safe_chunk_tokens: int = 0
    timeout_ceiling: int = 0
    timeout_ceiling_at: float = 0.0
    fast_streak: int = 0
    effective_slots: int = 0
    slot_stepdown_at: float = 0.0
    recent_conc_timeouts: list[float] | None = None
    runtime_sig: str = ""
    bytes_per_token: float = 3.1
    kv_is_unified: bool = True
    vram_regime: str = "full_vram"  # full_vram | degraded_offload
    observed_thinking: bool = False
    reasoning_off_value: str = "none"  # "none" | "minimal" | "low" | "" (no backend toggle)
    low_reasoning_unbounded: bool = False
    vram_warning: str | None = None
    context_source: str = "server"  # server | env | fallback_8192

    def base_cache_key(self) -> str:
        return f"{self.backend}|{self.model_id}|{self.context_length}"

    def cache_key(self, runtime_sig: str | None = None) -> str:
        base = self.base_cache_key()
        sig = self.runtime_sig if runtime_sig is None else runtime_sig
        return f"{base}|{sig}" if sig else base


# ---------------------------------------------------------------------------
# Section 1: OpenAI-Compat / Router Mode Probes, Timings & VRAM Headroom
# ---------------------------------------------------------------------------

def sanitize_engine_build(raw: Any) -> str:
    txt = str(raw or "").strip()
    return _ENG_SANITIZE_RE.sub("-", txt).strip("-")[:32] if txt else ""


def probe_result(
    api_url: str,
    *,
    loaded: list[tuple[str, int | None]] | None = None,
    meta: dict[str, dict[str, Any]] | None = None,
    error: str | None = None,
) -> dict[str, Any]:
    """Build canonical endpoint probe response dict (reachable when error is None)."""
    ok = error is None
    return {
        "reachable": ok,
        "loaded": list(loaded) if (ok and loaded) else [],
        "meta": dict(meta) if (ok and meta) else {},
        "api_url": api_url,
        "error": error,
    }


def _extract_props_reasoning(props: Any) -> tuple[bool | None, str | None]:
    """Extract portable (has_reasoning, reasoning_off_value) from llama-server /props metadata."""
    if not isinstance(props, dict):
        return None, None
    caps = props.get("chat_template_caps") if isinstance(props.get("chat_template_caps"), dict) else {}
    tmpl = str(props.get("chat_template") or "")
    has_r = bool(
        caps.get("supports_reasoning_effort")
        or caps.get("supports_preserve_reasoning")
        or (tmpl and any(tok in tmpl for tok in ("enable_thinking", "<think>", "<|thought|>", "reasoning_effort")))
    )
    if not has_r:
        return None, None
    rej = {str(x).strip().lower() for x in (caps.get("reasoning_effort_rejected") or []) if str(x).strip()}
    lvls = [str(x).strip().lower() for x in (caps.get("reasoning_effort_levels") or []) if str(x).strip()]
    if "none" in rej:
        r_off = "minimal" if ("minimal" in lvls and "minimal" not in rej) else ("low" if "low" in lvls else "")
    else:
        r_off = "none"
    return True, r_off


def _extract_props_fields(props: Any) -> tuple[int | None, int | None, bool | None, str]:
    if not isinstance(props, dict):
        return None, None, None, ""
    dgs = props.get("default_generation_settings") or {}
    n_ctx = int(dgs["n_ctx"]) if (isinstance(dgs, dict) and dgs.get("n_ctx")) else None
    ts = props.get("total_slots")
    slots = int(ts) if (isinstance(ts, int) and not isinstance(ts, bool) and ts > 0) else None
    kv_u = props["kv_unified"] if isinstance(props.get("kv_unified"), bool) else (dgs["kv_unified"] if (isinstance(dgs, dict) and isinstance(dgs.get("kv_unified"), bool)) else None)
    return n_ctx, slots, kv_u, sanitize_engine_build(props.get("build_info"))


def probe_openai_compat_endpoint(
    backend: str, root: str, v1_url: str, timeout_s: float, http_json_fn: Callable[..., dict[str, Any]],
) -> dict[str, Any]:
    """Probe llama-server (single-model & Router Mode), llama-swap, and vLLM/SGLang without JIT loads (fail-fast)."""
    try:
        models_resp = http_json_fn(f"{v1_url}/models", timeout_s=timeout_s)
    except RuntimeError as exc:
        return probe_result(v1_url, error=str(exc))

    rows = [r for r in (models_resp.get("data") or []) if isinstance(r, dict) and r.get("id")]
    if not rows:
        return probe_result(v1_url, loaded=[], meta={})

    default_ctx, srv_slots, kv_unified_prop, engine_build, swap_running = None, None, True, "", None
    default_has_r, default_r_off = None, None
    props_supported = True
    if backend in {"llamacpp", "openai_compat"}:
        try:
            raw_props = http_json_fn(f"{root}/props", timeout_s=timeout_s)
            p_ctx, p_slots, p_kv, p_eng = _extract_props_fields(raw_props)
            default_has_r, default_r_off = _extract_props_reasoning(raw_props)
            default_ctx, srv_slots, engine_build = p_ctx or default_ctx, p_slots or srv_slots, p_eng or engine_build
            kv_unified_prop = kv_unified_prop if p_kv is None else p_kv
        except RuntimeError as exc:
            if "HTTP " not in str(exc):
                props_supported = False
        try:
            running = http_json_fn(f"{root}/running", timeout_s=timeout_s)
            if isinstance(running, dict) and isinstance(running.get("running"), list):
                swap_running = {
                    str(it.get("model") or it.get("id") or "").strip()
                    for it in running["running"]
                    if isinstance(it, dict) and str(it.get("model") or it.get("id") or "").strip()
                }
        except RuntimeError:
            pass

    loaded: list[tuple[str, int | None]] = []
    meta_by_id: dict[str, dict[str, Any]] = {}
    for row in rows:
        mid, st = str(row["id"]), row.get("status")
        if (isinstance(st, dict) and st.get("value") is not None and str(st.get("value")).strip().lower() != "loaded") or (swap_running is not None and mid not in swap_running):
            continue
        row_ctx, row_slots, row_kv, row_eng = default_ctx, srv_slots, kv_unified_prop, engine_build
        row_has_r, row_r_off = default_has_r, default_r_off
        if props_supported and backend in {"llamacpp", "openai_compat"} and (row_ctx is None or row_slots is None or not row_eng):
            try:
                m_props = http_json_fn(f"{root}/props?model={urllib.parse.quote(mid, safe='')}&autoload=false", timeout_s=timeout_s)
                mp_ctx, mp_slots, mp_kv, mp_eng = _extract_props_fields(m_props)
                mp_has_r, mp_r_off = _extract_props_reasoning(m_props)
                row_ctx, row_slots, row_eng = row_ctx or mp_ctx, row_slots or mp_slots, row_eng or mp_eng
                row_kv = row_kv if mp_kv is None else mp_kv
                row_has_r = row_has_r if mp_has_r is None else mp_has_r
                row_r_off = row_r_off if mp_r_off is None else mp_r_off
            except RuntimeError as exc:
                err_s = str(exc)
                if "HTTP " not in err_s or any(code in err_s for code in ("HTTP 404", "HTTP 405", "HTTP 501")):
                    props_supported = False
        meta_obj = row.get("meta") if isinstance(row.get("meta"), dict) else {}
        ctx = row.get("loaded_context_length") or row.get("context_length") or row.get("max_model_len") or meta_obj.get("n_ctx") or row_ctx
        loaded.append((mid, int(ctx) if ctx else None))
        sz = meta_obj.get("size")
        meta_by_id[mid] = {
            "kv_is_unified": row_kv,
            **({"server_slots": row_slots} if row_slots else {}),
            **({"engine_build": row_eng} if row_eng else {}),
            **({"has_reasoning": row_has_r} if row_has_r is not None else {}),
            **({"reasoning_off_value": row_r_off} if row_r_off is not None else {}),
            **({"model_size_bytes": int(sz)} if (isinstance(sz, (int, float)) and not isinstance(sz, bool) and sz > 0) else {}),
        }
    return probe_result(v1_url, loaded=loaded, meta=meta_by_id)


def extract_direct_timings(raw: dict[str, Any], prompt_tokens: int) -> tuple[float | None, float | None]:
    """Extract (obs_pp_direct, obs_tg_direct) from backend timings; return 0.0 pp sentinel on KV-cache hits."""
    t = raw.get("timings") if isinstance(raw.get("timings"), dict) else {}
    s = raw.get("stats") if isinstance(raw.get("stats"), dict) else {}
    u = raw.get("usage") if isinstance(raw.get("usage"), dict) else {}
    p_det = u.get("prompt_tokens_details") if isinstance(u.get("prompt_tokens_details"), dict) else {}
    cached_n = t.get("cache_n") if isinstance(t.get("cache_n"), (int, float)) else p_det.get("cached_tokens")
    prompt_n = t.get("prompt_n") if isinstance(t.get("prompt_n"), (int, float)) else None
    uncached = int(prompt_n) if prompt_n is not None else (max(0, prompt_tokens - int(cached_n)) if isinstance(cached_n, (int, float)) else prompt_tokens)
    kv_hit = bool((isinstance(cached_n, (int, float)) and cached_n > 0 and uncached < 512) or (prompt_n is not None and uncached < 512 and prompt_tokens >= 512))
    raw_pp, raw_tg, pred_n = t.get("prompt_per_second"), t.get("predicted_per_second"), t.get("predicted_n")
    obs_pp: float | None = 0.0 if kv_hit else (float(raw_pp) if (isinstance(raw_pp, (int, float)) and raw_pp > 0 and uncached >= 512) else None)
    obs_tg: float | None = (
        float(raw_tg)
        if (isinstance(raw_tg, (int, float)) and raw_tg > 0 and (pred_n is None or (isinstance(pred_n, (int, float)) and pred_n >= 16)))
        else (float(s["tokens_per_second"]) if (isinstance(s.get("tokens_per_second"), (int, float)) and s["tokens_per_second"] > 0) else None)
    )
    return obs_pp, obs_tg


def _finite_num(val: Any) -> float | None:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        f = float(val)
        return f if math.isfinite(f) else None
    return None


def _gpu_free_gib(g: dict[str, Any]) -> float | None:
    fg = _finite_num(g.get("free_gib"))
    if fg is not None:
        return fg
    tg, ug = _finite_num(g.get("total_gib")), _finite_num(g.get("used_gib"))
    return max(0.0, tg - ug) if (tg is not None and ug is not None) else None


def check_vram_weight_headroom(
    sel_meta: dict[str, Any], active_gpu: dict[str, Any] | None, *,
    all_gpus: list[dict[str, Any]] | None = None, unprobed_gpu_present: bool = False,
) -> str | None:
    """Flag Day-1 partial-VRAM spillover or multi-GPU tight-card pressure unless live telemetry proves headroom."""
    size_f = _finite_num(sel_meta.get("model_size_bytes"))
    if not (size_f is not None and size_f > 0.0 and isinstance(active_gpu, dict)):
        return None
    vram_gib = _finite_num(active_gpu.get("total_gib")) or 0.0
    model_gib = size_f / (1024.0 ** 3)

    if all_gpus:
        loaded_gpus = [
            g for g in all_gpus
            if isinstance(g, dict)
            and (_finite_num(g.get("used_gib")) or 0.0) >= 3.0
            and (_finite_num(g.get("total_gib")) or 0.0) > 0.0
        ]
        if len(loaded_gpus) >= 2:
            for g in loaded_gpus:
                fg = _gpu_free_gib(g)
                if fg is not None and fg < _DUAL_GPU_MIN_FREE_GIB:
                    card = str(g.get("card") or g.get("driver") or "gpu")
                    ug = _finite_num(g.get("used_gib")) or 0.0
                    tg = _finite_num(g.get("total_gib")) or 0.0
                    return (
                        f"Multi-GPU VRAM headroom critically tight on {card} "
                        f"({ug:.2f}/{tg:.2f} GiB, {fg:.2f} GiB free < {_DUAL_GPU_MIN_FREE_GIB:.2f} GiB) — "
                        "partial RAM offload or OOM likely; rebalance tensor split, lower context, reduce slots, "
                        "or set APPRENTICE_GPU=<card|driver|pci_slot> if another workload owns that card."
                    )
            combined_total = sum(float(_finite_num(g.get("total_gib")) or 0.0) for g in loaded_gpus)
            if combined_total * 0.96 >= model_gib:
                return None
            combined_used = sum(float(_finite_num(g.get("used_gib")) or 0.0) for g in loaded_gpus)
            if combined_used >= max(6.0, model_gib * 0.50) and all((_gpu_free_gib(g) or 0.0) >= 1.0 for g in loaded_gpus):
                return None
            return (
                f"Model weights ({model_gib:.1f} GiB) exceed 96% of combined multi-GPU VRAM ({combined_total:.1f} GiB) — "
                "partial RAM offload likely; use a smaller quant or lower context."
            )

    if not (vram_gib > 0.0 and model_gib > vram_gib * 0.96):
        return None
    used_g, free_g = _finite_num(active_gpu.get("used_gib")), _gpu_free_gib(active_gpu)
    if used_g is not None and free_g is not None and used_g >= max(3.0, model_gib * 0.50) and free_g >= 1.0:
        return None
    if unprobed_gpu_present and used_g is not None and used_g < 2.0:
        return None
    return f"Model weights ({model_gib:.1f} GiB) exceed 96% of active GPU VRAM ({vram_gib:.1f} GiB) — partial RAM offload likely; use a smaller quant or lower context."


def detect_perf_regression(profile: Any, all_cached: dict[str, dict[str, Any]], *, min_samples: int = 2) -> str | None:
    """Detect >45% tg or >50% pp regression vs best known full-VRAM baseline on the same hardware."""
    if getattr(profile, "samples", 0) < min_samples or not all_cached:
        return None
    m_hw = _HW_SEG_RE.search(str(getattr(profile, "runtime_sig", "") or ""))
    hw_tag, best_pp, best_tg = (m_hw.group(1) if m_hw else ""), 0.0, 0.0
    for row in all_cached.values():
        if not isinstance(row, dict) or str(row.get("model_id") or "") != profile.model_id or int(row.get("samples") or 0) < min_samples or row.get("vram_regime") != "full_vram":
            continue
        if hw_tag and hw_tag not in str(row.get("runtime_sig") or ""):
            continue
        best_pp, best_tg = max(best_pp, float(row.get("pp_tok_s") or 0.0)), max(best_tg, float(row.get("tg_tok_s") or 0.0))
    if best_tg >= 35.0 and best_pp >= 600.0 and (profile.tg_tok_s < best_tg * 0.45 or (profile.tg_tok_s < best_tg * 0.55 and profile.pp_tok_s < best_pp * 0.55)):
        return f"Throughput regression vs baseline ({profile.pp_tok_s:.0f} pp / {profile.tg_tok_s:.1f} tg tok/s vs best {best_pp:.0f} pp / {best_tg:.1f} tg tok/s); check runtime build update, GPU driver, or VRAM spillover."
    return None


# ---------------------------------------------------------------------------
# Section 2: VRAM Regime Guard, Slot Reconciliation & Loopback-Only HTTP
# ---------------------------------------------------------------------------

def _degraded_floors() -> tuple[float, float]:
    """Return active (tg_floor, pp_floor) respecting optional env overrides."""
    return (
        min(200.0, env_float("APPRENTICE_DEGRADED_TG_FLOOR", DEGRADED_TG_FLOOR, minimum=5.0)),
        min(5000.0, env_float("APPRENTICE_DEGRADED_PP_FLOOR", DEGRADED_PP_FLOOR, minimum=50.0)),
    )


def evaluate_vram_regime(profile: ModelProfile, *, all_cached: dict[str, dict[str, Any]] | None = None) -> str:
    """Passive VRAM speed-regime guard: flag slow offload or relative regression & lock effective_slots=1."""
    tg_floor, pp_floor = _degraded_floors()
    if profile.samples >= DEGRADED_MIN_SAMPLES:
        reg_warn = detect_perf_regression(profile, all_cached, min_samples=DEGRADED_MIN_SAMPLES) if all_cached else None
        if profile.tg_tok_s < tg_floor or profile.pp_tok_s < pp_floor or reg_warn:
            profile.vram_regime = "degraded_offload"
            profile.effective_slots = 1
            if reg_warn:
                profile.vram_warning = reg_warn
        elif profile.tg_tok_s >= (tg_floor + 3.0) and profile.pp_tok_s >= (pp_floor + 50.0):
            if profile.vram_regime == "degraded_offload":
                profile.effective_slots = profile.max_slots
                profile.slot_stepdown_at = 0.0
            profile.vram_regime = "full_vram"
            profile.vram_warning = None
    return profile.vram_regime


def _reconcile_effective_slots(profile: ModelProfile, *, now: float | None = None) -> int:
    """Derive/reconcile effective_slots strictly from (max_slots, vram_regime, active slot_stepdown_at)."""
    if profile.vram_regime == "degraded_offload":
        profile.effective_slots = 1
        return 1
    ts = now if now is not None else time.time()
    eff = profile.effective_slots if profile.effective_slots > 0 else profile.max_slots
    if profile.slot_stepdown_at > 0.0 and (ts - profile.slot_stepdown_at) < STEPDOWN_COOLDOWN_S:
        profile.effective_slots = max(1, min(profile.max_slots, eff))
    else:
        profile.slot_stepdown_at = 0.0
        profile.effective_slots = profile.max_slots
    return profile.effective_slots


def get_effective_slots(profile: ModelProfile, *, deep: bool = False, now: float | None = None) -> int:
    """Return active slot count (1 for deep or degraded_offload; auto-recovers stale or expired stepdowns)."""
    if deep or profile.vram_regime == "degraded_offload":
        return 1
    return max(1, _reconcile_effective_slots(profile, now=now))


def tier_effective_slots(
    profile: ModelProfile, tier_max_slots: int | None = None, *, deep: bool = False, now: float | None = None,
) -> int:
    """Return effective GPU slot count clamped to the active tier's max_slots ceiling."""
    return max(1, min(get_effective_slots(profile, deep=deep, now=now), tier_max_slots or 1))


def _profiles_path() -> Path:
    return resolve_cache_dir() / "profiles.json"


def _load_cached_profiles() -> dict[str, dict[str, Any]]:
    return read_json_dict(_profiles_path())


def atomic_write_json(path: Path, data: Any, *, indent: int | None = None) -> bool:
    """Atomically write JSON with PID+TID+nonce temp file, 0600 mode, and guaranteed temp cleanup."""
    return _io_atomic_write_json(path, data, indent=indent, os_mod=os)


def _save_cached_profiles(data: dict[str, dict[str, Any]]) -> None:
    atomic_write_json(_profiles_path(), data, indent=2)


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Block 30x redirects so a loopback server can never steer requests off-box."""

    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> Any:
        raise SafetyFirewallError(f"[LOOPBACK_REQUIRED] Refusing HTTP {code} redirect to {newurl!r}")


_LOOPBACK_OPENER = urllib.request.build_opener(
    urllib.request.ProxyHandler({}),
    AbortableHTTPHandler(),
    AbortableHTTPSHandler(),
    _NoRedirectHandler(),
)


def http_json(url: str, payload: dict[str, Any] | None = None, *, timeout_s: float = 5.0) -> dict[str, Any]:
    """Perform a loopback-only HTTP GET or POST bypassing env proxies and redirects."""
    validate_loopback_url(url)
    tok = get_cancel_token()
    if tok is not None:
        tok.raise_if_cancelled()
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Accept": "application/json", **({"Content-Type": "application/json"} if data is not None else {})}
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data is not None else "GET")
    try:
        with _LOOPBACK_OPENER.open(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            parsed = json.loads(raw) if raw.strip() else {}
    except SafetyFirewallError:
        raise
    except RequestCancelledError:
        raise
    except json.JSONDecodeError as exc:
        if tok is not None and tok.is_cancelled:
            raise RequestCancelledError("Request cancelled by client.") from exc
        raise RuntimeError(f"Invalid JSON from {url}: {exc}") from exc
    except urllib.error.HTTPError as exc:
        body = ""
        with contextlib.closing(exc), contextlib.suppress(Exception):
            body = exc.read().decode("utf-8", errors="replace")[:400]
        raise RuntimeError(f"HTTP {exc.code} from {url}: {body}") from exc
    except Exception as exc:
        if tok is not None and tok.is_cancelled:
            raise RequestCancelledError("Request cancelled by client.") from exc
        raise RuntimeError(f"Connection failed to {url}: {exc}") from exc
    if not isinstance(parsed, dict):
        raise RuntimeError(f"Invalid JSON object from {url}: expected dict, got {type(parsed).__name__}")
    return parsed


# ---------------------------------------------------------------------------
# Section 3: Model Classification, GPU Telemetry Facade & Discovery
# ---------------------------------------------------------------------------

def _parse_param_regex(pattern: re.Pattern[str], group_idx: int, model_id: str, params_string: str | None) -> float | None:
    for src in (params_string or "", model_id or ""):
        if m := pattern.search(src):
            return float(m.group(group_idx))
    return None


def parse_param_billions(model_id: str, *, params_string: str | None = None) -> float | None:
    """Extract parameter size in billions (authoritative backend metadata first, regex fallback)."""
    return _parse_param_regex(PARAM_SIZE_RE, 2, model_id, params_string)


def parse_active_param_billions(model_id: str, *, params_string: str | None = None) -> float | None:
    """Extract MoE active parameter size in billions (e.g. '26B-A4B' -> 4.0), else None."""
    return _parse_param_regex(ACTIVE_PARAM_RE, 1, model_id, params_string)


def classify_capability_tier(
    model_id: str,
    context_length: int,
    *,
    override: str | None = None,
    params_string: str | None = None,
) -> str:
    """Classify any 100%-VRAM-resident local model into portable Tier S, M, or L."""
    ov = (override or os.environ.get("APPRENTICE_TIER", "")).strip().upper()
    if ov in {"S", "M", "L"}:
        return ov

    total_b = parse_param_billions(model_id, params_string=params_string)
    active_b = parse_active_param_billions(model_id, params_string=params_string)
    is_small_active_moe = active_b is not None and active_b <= 6.0
    ctx = max(2048, int(context_length))

    if ctx <= 12288 or (total_b is not None and total_b <= 9.0) or (total_b is None and ctx <= 16384):
        return "S"
    if total_b is not None and ((ctx >= 49152 and total_b >= 30.0) or (ctx >= 65536 and total_b >= 27.0 and not is_small_active_moe)):
        return "L"
    return "M"


def _root_url(api_url: str) -> str:
    clean = validate_loopback_url(api_url)
    return clean[:-3] if clean.endswith("/v1") else clean


def _infer_backend_name(backend: str, api_url: str) -> str:
    for cand in ((backend or "").strip().lower(), os.environ.get("APPRENTICE_BACKEND", "").strip().lower()):
        if cand and cand != "auto":
            return cand
    return {11434: "ollama", 8080: "llamacpp", 1234: "lmstudio"}.get(urllib.parse.urlparse(api_url).port, "openai_compat")


_HW_FINGERPRINT_CACHE: str | None = None


def _query_xe_vram_bytes(card_dir: Path) -> tuple[int, int] | None:
    return _gp_query_xe_vram_bytes(card_dir, fcntl_mod=fcntl, open_fn=os.open, close_fn=os.close)


def _find_nvidia_smi() -> str | None:
    return _gp_find_nvidia_smi(which_fn=shutil.which, plat=sys.platform)


def _probe_macos_gpus() -> list[dict[str, Any]]:
    return _gp_probe_macos_gpus(run_fn=subprocess.run, arch=platform.machine())


def _probe_windows_gpus(*, skip_nvidia: bool = False) -> list[dict[str, Any]]:
    return _gp_probe_windows_gpus(winreg_mod=winreg, skip_nvidia=skip_nvidia)


def probe_local_gpus(drm_root: Path | None = None, *, include_nvidia: bool = True) -> list[dict[str, Any]]:
    """Collect GPUs (>=3.5 GiB) via `gpu_probe.probe_local_gpus` (preserving module-local test seam)."""
    return _gp_probe_local_gpus(
        drm_root=drm_root,
        include_nvidia=include_nvidia,
        query_xe_fn=_query_xe_vram_bytes,
        find_nvidia_fn=_find_nvidia_smi,
        probe_macos_fn=_probe_macos_gpus,
        probe_windows_fn=_probe_windows_gpus,
        run_fn=subprocess.run,
        plat=sys.platform,
    )


def _detect_hw_fingerprint(local_gpus: list[dict[str, Any]] | None = None) -> str:
    """Pure-stdlib HW fingerprint (memoized on single-GPU; reboot-stable active GPU on multi-GPU)."""
    global _HW_FINGERPRINT_CACHE
    if _HW_FINGERPRINT_CACHE is not None:
        return _HW_FINGERPRINT_CACHE
    parts = [platform.node() or "host", platform.machine() or "arch", str(os.cpu_count() or 1)]
    discrete = local_gpus if local_gpus is not None else probe_local_gpus(include_nvidia=True)
    gpu_tags = [_gpu_tag(g) for g in discrete]
    if gpu_tags:
        parts.extend(sorted(set(gpu_tags)))
    if len(discrete) >= 2:
        scoped = filter_pinned_gpus(discrete)
        loaded = [
            g for g in scoped
            if isinstance(g.get("used_gib"), (int, float)) and not isinstance(g.get("used_gib"), bool)
            and math.isfinite(float(g["used_gib"])) and float(g["used_gib"]) >= 3.0
        ]
        if len(scoped) >= 2 and len(loaded) >= 2:
            parts.append("split=" + "+".join(sorted(_gpu_tag(g, with_pci=True) for g in loaded)))
        else:
            active = select_active_gpu(scoped)
            if active:
                parts.append(f"active={_gpu_tag(active, with_pci=True)}")
        return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:8]
    _HW_FINGERPRINT_CACHE = hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:8]
    return _HW_FINGERPRINT_CACHE


def _build_runtime_sig(
    max_slots: int, meta: dict[str, Any] | None = None, hw_sig: str | None = None,
    *, local_gpus: list[dict[str, Any]] | None = None,
) -> str:
    """Build hardware + server-config discriminator for cache isolation."""
    segs = [f"hw={hw_sig or _detect_hw_fingerprint(local_gpus)}", f"slots={max_slots}"]
    if meta:
        if q := str(meta.get("quantization") or "").strip():
            segs.append(f"q={q}")
        if isinstance(meta.get("vram_pct"), int):
            segs.append(f"vram={meta['vram_pct']}")
        if isinstance(meta.get("kv_on_gpu"), bool):
            segs.append(f"kvgpu={1 if meta['kv_on_gpu'] else 0}")
        if isinstance(meta.get("server_slots"), int) and meta["server_slots"] > 0:
            segs.append(f"sslots={meta['server_slots']}")
        if eng := sanitize_engine_build(meta.get("engine_build")):
            segs.append(f"eng={eng}")
    return "|".join(segs)


def _probe_single_endpoint(backend: str, api_url: str, timeout_s: float) -> dict[str, Any]:
    """Probe one loopback backend for loaded models, context_length, and runtime facets."""
    v1_url = validate_loopback_url(api_url)
    if not v1_url.endswith("/v1"):
        v1_url = f"{v1_url}/v1"
    root, loaded, meta_by_id = _root_url(v1_url), [], {}

    if backend in {"lmstudio", "openai_compat"}:
        try:
            v1_data = http_json(f"{root}/api/v1/models", timeout_s=timeout_s)
            if isinstance(v1_data, dict) and isinstance(v1_data.get("models"), list):
                for row in v1_data["models"]:
                    if not isinstance(row, dict) or str(row.get("type") or "llm").lower() != "llm":
                        continue
                    q_obj = row.get("quantization")
                    q_name = str(q_obj.get("name") or "") if isinstance(q_obj, dict) else str(q_obj or "")
                    p_str = str(row.get("params_string") or "").strip()
                    caps, has_r, r_off = row.get("capabilities"), None, None
                    if isinstance(caps, dict):
                        if "reasoning" in caps:
                            rcap = caps.get("reasoning")
                            opts = rcap.get("allowed_options") if isinstance(rcap, dict) else None
                            if isinstance(opts, list):
                                low_opts = [str(o).strip().lower() for o in opts if str(o).strip()]
                                has_r = any(o not in {"off", "none", "false"} for o in low_opts)
                                r_off = (
                                    "none" if any(o in {"off", "none", "false"} for o in low_opts)
                                    else ("minimal" if "minimal" in low_opts else ("low" if "low" in low_opts else ""))
                                )
                            else:
                                has_r = bool(rcap)
                                r_off = "none" if has_r else ""
                        else:
                            has_r, r_off = False, ""
                    for inst in row.get("loaded_instances") or []:
                        if not isinstance(inst, dict) or not (mid := str(inst.get("id") or row.get("key") or "")):
                            continue
                        icfg = inst.get("config") if isinstance(inst.get("config"), dict) else {}
                        ctx = icfg.get("context_length") or row.get("max_context_length")
                        loaded.append((mid, int(ctx) if ctx else None))
                        m_info: dict[str, Any] = {"kv_is_unified": True, **{k: v for k, v in (("quantization", q_name), ("params_string", p_str)) if v}}
                        if isinstance(icfg.get("parallel"), int) and icfg["parallel"] > 0:
                            m_info["server_slots"] = int(icfg["parallel"])
                        if isinstance(icfg.get("offload_kv_cache_to_gpu"), bool):
                            m_info["kv_on_gpu"] = icfg["offload_kv_cache_to_gpu"]
                        if has_r is not None:
                            m_info["has_reasoning"] = has_r
                        if r_off is not None:
                            m_info["reasoning_off_value"] = r_off
                        meta_by_id[mid] = m_info
                return probe_result(v1_url, loaded=loaded, meta=meta_by_id)
        except RuntimeError as exc:
            err_s = str(exc)
            if "HTTP " not in err_s or ("HTTP 404" not in err_s and "HTTP 405" not in err_s and backend == "lmstudio"):
                return probe_result(v1_url, error=err_s)
        try:
            data = http_json(f"{root}/api/v0/models", timeout_s=timeout_s)
            for row in data.get("data") or []:
                if isinstance(row, dict) and str(row.get("state") or "").lower() == "loaded" and (mid := str(row.get("id") or "")):
                    ctx = row.get("loaded_context_length") or row.get("max_context_length")
                    loaded.append((mid, int(ctx) if ctx else None))
                    if row.get("quantization"):
                        meta_by_id[mid] = {"quantization": str(row["quantization"])}
            return probe_result(v1_url, loaded=loaded, meta=meta_by_id)
        except RuntimeError as exc:
            err_s = str(exc)
            if "HTTP " not in err_s or ("HTTP 404" not in err_s and backend == "lmstudio"):
                return probe_result(v1_url, error=err_s)

    if backend == "ollama":
        try:
            ps = http_json(f"{root}/api/ps", timeout_s=timeout_s)
            for row in ps.get("models") or []:
                if isinstance(row, dict) and (mid := str(row.get("name") or row.get("model") or "")):
                    ctx = row.get("context_length")
                    loaded.append((mid, int(ctx) if ctx else None))
                    m_info = {"kv_is_unified": False}
                    sz, sv = row.get("size"), row.get("size_vram")
                    if (
                        isinstance(sz, (int, float)) and not isinstance(sz, bool)
                        and isinstance(sv, (int, float)) and not isinstance(sv, bool)
                        and math.isfinite(float(sz)) and math.isfinite(float(sv))
                        and float(sz) > 0.0 and float(sv) >= 0.0
                    ):
                        raw_vram_pct = min(100.0, max(0.0, 100.0 * float(sv) / float(sz)))
                        m_info["vram_pct"] = int(round(raw_vram_pct / 10.0) * 10)
                        if raw_vram_pct < DEGRADED_VRAM_PCT_FLOOR:
                            m_info["partial_vram_offload"] = True
                    if isinstance(det := row.get("details"), dict):
                        if det.get("quantization_level"):
                            m_info["quantization"] = str(det["quantization_level"])
                        if det.get("parameter_size"):
                            m_info["params_string"] = str(det["parameter_size"])
                    meta_by_id[mid] = m_info
            return probe_result(v1_url, loaded=loaded, meta=meta_by_id)
        except RuntimeError as exc:
            return probe_result(v1_url, error=str(exc))

    return probe_openai_compat_endpoint(backend, root, v1_url, timeout_s, http_json)


def discover_backend(
    *, api_url: str | None = None, backend: str = "auto", model_id: str | None = None, timeout_s: float = 0.6,
) -> ModelProfile:
    """Auto-discover live loopback backend, loaded model, context length, and Tier S/M/L."""
    env_url = os.environ.get("APPRENTICE_API_URL", "").strip()
    pref_model = (model_id or os.environ.get("APPRENTICE_MODEL", "")).strip() or None
    env_ctx = env_int("APPRENTICE_CTX", 0, minimum=0)

    candidates: list[tuple[str, str]] = []
    if api_url or env_url:
        target_url = validate_loopback_url(api_url or env_url)
        candidates.append((_infer_backend_name(backend, target_url), target_url))
    elif backend and backend.lower() != "auto":
        b_low = backend.lower()
        candidates.append((b_low, dict(DEFAULT_ENDPOINTS).get(b_low, "http://127.0.0.1:1234/v1")))
    else:
        candidates.extend(DEFAULT_ENDPOINTS)

    last_err: str | None = None
    chosen_backend, chosen_url = candidates[0]
    probe_res: dict[str, Any] | None = None
    for cand_b, cand_url in candidates:
        res = _probe_single_endpoint(cand_b, cand_url, timeout_s=timeout_s)
        if res["reachable"]:
            chosen_backend, chosen_url, probe_res = cand_b, res["api_url"], res
            break
        last_err = res["error"]

    def _inactive(st: str, mid: str, err: str | None = None, loaded_m: list[str] | None = None) -> ModelProfile:
        return ModelProfile(
            backend=chosen_backend, api_url=chosen_url, state=st, model_id=mid,
            context_length=env_ctx or 8192, tier="S", is_thinking_model=False,
            pp_tok_s=TIER_SEED_DEFAULTS["S"]["pp_tok_s"], tg_tok_s=TIER_SEED_DEFAULTS["S"]["tg_tok_s"],
            max_slots=1, allow_deep=False, error=err, loaded_models=loaded_m or [],
        )

    if probe_res is None:
        checked = ", ".join(f"{b} ({u})" for b, u in candidates)
        err_summary = (
            f"No local inference backend reachable on loopback (checked: {checked})."
            if len(candidates) > 1
            else (last_err or f"Backend {chosen_backend} unreachable at {chosen_url}.")
        )
        return _inactive("OFFLINE", pref_model or "none", err=err_summary)

    loaded: list[tuple[str, int | None]] = probe_res["loaded"]
    loaded_ids = [mid for mid, _ in loaded]
    if not loaded:
        return _inactive("UNLOADED", pref_model or "none")

    selected_id, selected_ctx = loaded[0]
    if pref_model:
        exact = [row for row in loaded if row[0] == pref_model]
        if exact:
            selected_id, selected_ctx = exact[0]
        else:
            return _inactive("UNLOADED", pref_model, err=f"Preferred model {pref_model!r} not loaded; loaded={loaded_ids}", loaded_m=loaded_ids)

    ctx_source = "server" if selected_ctx else ("env" if env_ctx else "fallback_8192")
    live_ctx = int(selected_ctx or env_ctx or 8192)
    sel_meta = (probe_res.get("meta") or {}).get(selected_id) or {}
    tier = classify_capability_tier(selected_id, live_ctx, params_string=sel_meta.get("params_string"))
    seeds = TIER_SEED_DEFAULTS[tier]
    kv_unified = bool(sel_meta.get("kv_is_unified", chosen_backend != "ollama"))
    env_slots = env_int("APPRENTICE_SLOTS", 0, minimum=0)
    max_slots = max(1, min(4, env_slots)) if env_slots > 0 else int(seeds["max_slots"])
    srv_slots = sel_meta.get("server_slots")
    if isinstance(srv_slots, int) and not isinstance(srv_slots, bool) and srv_slots > 0:
        max_slots = min(max_slots, srv_slots)
    if kv_unified and env_slots <= 0:
        while max_slots > 1 and (live_ctx // max_slots) < 12288:
            max_slots -= 1
    has_explicit_reasoning = isinstance(sel_meta.get("has_reasoning"), bool)
    is_think = bool(sel_meta["has_reasoning"]) if has_explicit_reasoning else bool(THINKING_HINT_RE.search(selected_id))
    r_off_val = str(sel_meta["reasoning_off_value"]) if "reasoning_off_value" in sel_meta else "none"

    probed_gpus: list[dict[str, Any]] | None = probe_local_gpus(include_nvidia=True) if _HW_FINGERPRINT_CACHE is None else None
    runtime_sig = _build_runtime_sig(max_slots, sel_meta, local_gpus=probed_gpus)
    prof = ModelProfile(
        backend=chosen_backend, api_url=chosen_url, state="ONLINE_READY",
        model_id=selected_id, context_length=live_ctx, tier=tier,
        is_thinking_model=is_think, pp_tok_s=float(seeds["pp_tok_s"]),
        tg_tok_s=float(seeds["tg_tok_s"]), max_slots=max_slots,
        allow_deep=bool(seeds["allow_deep"]), loaded_models=loaded_ids,
        effective_slots=max_slots, runtime_sig=runtime_sig,
        kv_is_unified=kv_unified, reasoning_off_value=r_off_val,
        context_source=ctx_source,
    )

    all_cached = _load_cached_profiles()
    cached = all_cached.get(prof.cache_key())
    if isinstance(cached, dict):
        prof.pp_tok_s = float(cached.get("pp_tok_s") or prof.pp_tok_s)
        prof.tg_tok_s = float(cached.get("tg_tok_s") or prof.tg_tok_s)
        if isinstance(cached.get("bytes_per_token"), (int, float)) and 2.0 <= float(cached["bytes_per_token"]) <= 5.0:
            prof.bytes_per_token = round(float(cached["bytes_per_token"]), 2)
        prof.samples = int(cached.get("samples") or 0)
        if cached.get("observed_thinking"):
            prof.is_thinking_model = True
            prof.observed_thinking = True
        elif "is_thinking_model" in cached and not has_explicit_reasoning:
            prof.is_thinking_model = bool(prof.is_thinking_model or cached["is_thinking_model"])
        if cached.get("low_reasoning_unbounded"):
            prof.low_reasoning_unbounded = True
        if isinstance(cached.get("reasoning_off_value"), str) and cached["reasoning_off_value"] and (not has_explicit_reasoning or prof.reasoning_off_value == "none"):
            prof.reasoning_off_value = str(cached["reasoning_off_value"])
        prof.safe_chunk_tokens, prof.timeout_ceiling = int(cached.get("safe_chunk_tokens") or 0), int(cached.get("timeout_ceiling") or 0)
        prof.timeout_ceiling_at = float(cached.get("timeout_ceiling_at") or 0.0)
        if prof.timeout_ceiling_at > 0.0 and (time.time() - prof.timeout_ceiling_at) >= STEPDOWN_COOLDOWN_S:
            prof.timeout_ceiling, prof.timeout_ceiling_at, prof.safe_chunk_tokens = 0, 0.0, 0
        prof.fast_streak, prof.slot_stepdown_at = int(cached.get("fast_streak") or 0), float(cached.get("slot_stepdown_at") or 0.0)
        if cached.get("vram_regime") in {"full_vram", "degraded_offload"}:
            prof.vram_regime = str(cached["vram_regime"])
        if cached.get("effective_slots"):
            prof.effective_slots = max(1, min(prof.max_slots, int(cached["effective_slots"])))
        if prof.vram_regime == "degraded_offload" and not bool(sel_meta.get("partial_vram_offload")):
            upd_ts = _parse_utc_iso(str(cached.get("updated_at") or "")) or 0.0
            if upd_ts > 0.0 and (time.time() - upd_ts) >= DEGRADED_RECOVERY_TTL_S:
                prof.vram_regime, prof.samples, prof.effective_slots = "full_vram", 0, prof.max_slots
                prof.pp_tok_s, prof.tg_tok_s = float(seeds["pp_tok_s"]), float(seeds["tg_tok_s"])
        _reconcile_effective_slots(prof)
        evaluate_vram_regime(prof, all_cached=all_cached)
    if sel_meta.get("model_size_bytes") and not (prof.samples >= DEGRADED_MIN_SAMPLES and prof.vram_regime == "full_vram"):
        local_gpus = probed_gpus if probed_gpus is not None else probe_local_gpus(include_nvidia=True)
        scoped_gpus = filter_pinned_gpus(local_gpus)
        unprobed = False if (resolve_pinned_gpu() and scoped_gpus) else _gp_has_unprobed_drm_gpu(local_gpus)
        if w_warn := check_vram_weight_headroom(sel_meta, select_active_gpu(scoped_gpus), all_gpus=scoped_gpus, unprobed_gpu_present=unprobed):
            sel_meta["partial_vram_offload"] = True
            prof.vram_warning = w_warn
    if prof.samples < DEGRADED_MIN_SAMPLES and bool(sel_meta.get("partial_vram_offload")):
        prof.vram_regime = "degraded_offload"
        prof.effective_slots = 1
        prof.vram_warning = prof.vram_warning or "Partial VRAM offload detected; expect degraded throughput."
    return prof


# ---------------------------------------------------------------------------
# Section 4: EMA Self-Calibration, Timeout Backoff & Chat Completion
# ---------------------------------------------------------------------------

_PROFILE_CACHE_LOCK = threading.RLock()
_SIG_SLOTS_RE = re.compile(r"(^|\|)slots=\d+(?=$|\|)")


def _persist_profile(profile: ModelProfile, *, now: float | None = None, all_cached: dict[str, Any] | None = None) -> None:
    with _PROFILE_CACHE_LOCK:
        _reconcile_effective_slots(profile, now=now)
        write_sig = profile.runtime_sig
        if write_sig and _SIG_SLOTS_RE.search(write_sig):
            write_sig = _SIG_SLOTS_RE.sub(rf"\1slots={profile.max_slots}", write_sig, count=1)
        write_key = profile.cache_key(write_sig)
        cached_map = dict(all_cached) if all_cached is not None else _load_cached_profiles()
        cached_map[write_key] = {
            "backend": profile.backend, "model_id": profile.model_id, "context_length": profile.context_length,
            "tier": profile.tier, "runtime_sig": write_sig, "bytes_per_token": profile.bytes_per_token,
            "pp_tok_s": profile.pp_tok_s, "tg_tok_s": profile.tg_tok_s, "is_thinking_model": profile.is_thinking_model,
            "observed_thinking": profile.observed_thinking,
            "low_reasoning_unbounded": bool(profile.low_reasoning_unbounded),
            "reasoning_off_value": profile.reasoning_off_value,
            "samples": profile.samples, "safe_chunk_tokens": profile.safe_chunk_tokens,
            "timeout_ceiling": profile.timeout_ceiling, "timeout_ceiling_at": profile.timeout_ceiling_at,
            "fast_streak": profile.fast_streak, "effective_slots": profile.effective_slots or profile.max_slots,
            "slot_stepdown_at": profile.slot_stepdown_at, "vram_regime": profile.vram_regime,
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        _save_cached_profiles(cached_map)


def mark_low_reasoning_unbounded(profile: ModelProfile) -> None:
    """Record that effort='low' maps to unbounded binary thinking on this profile and persist."""
    if not getattr(profile, "low_reasoning_unbounded", False):
        profile.low_reasoning_unbounded = True
        _persist_profile(profile)


def _std_chunk_bounds(profile: ModelProfile, *, workers: int = 1) -> tuple[int, int]:
    """Compute standard-mode (input_budget, default_chunk_cap) matching 2-Law Memory/Time bounds."""
    live_ctx = max(2048, profile.context_length)
    max_out = min(2048, max(512 if live_ctx < 8192 else 1024, int(live_ctx * 0.18)))
    in_budget = max(1024, live_ctx - max_out - ctx_safety_margin(live_ctx) - 320)
    eff_w = max(1, int(workers))
    mem_cap = (
        min(in_budget, unified_slot_cap(live_ctx, eff_w, max_out))
        if (eff_w > 1 and bool(getattr(profile, "kv_is_unified", True)))
        else in_budget
    )
    slot_div = (1.0 + 0.5 * (eff_w - 1)) if eff_w > 1 else 1.0
    time_cap = max(2048, int((profile.pp_tok_s / slot_div) * 20.0))
    return in_budget, max(min(2048, mem_cap), min(mem_cap, time_cap))


def update_profile_ema(
    profile: ModelProfile, *, prompt_tokens: int, completion_tokens: int, elapsed_s: float,
    saw_thinking: bool = False, workers: int = 1, deep: bool = False,
    obs_pp_direct: float | None = None, obs_tg_direct: float | None = None, now: float | None = None,
) -> ModelProfile:
    """Streamlined VRAM-resident EMA calibration + passive degraded-offload speed guard (thread-safe)."""
    if elapsed_s <= 0.1:
        if saw_thinking and not (profile.is_thinking_model and profile.observed_thinking):
            with _PROFILE_CACHE_LOCK:
                profile.is_thinking_model = True
                profile.observed_thinking = True
                _persist_profile(profile, now=now)
        return profile
    with _PROFILE_CACHE_LOCK:
        return _update_profile_ema_locked(
            profile, prompt_tokens=prompt_tokens, completion_tokens=completion_tokens, elapsed_s=elapsed_s,
            saw_thinking=saw_thinking, workers=workers, deep=deep, obs_pp_direct=obs_pp_direct,
            obs_tg_direct=obs_tg_direct, now=now,
        )


def _update_profile_ema_locked(
    profile: ModelProfile, *, prompt_tokens: int, completion_tokens: int, elapsed_s: float,
    saw_thinking: bool = False, workers: int = 1, deep: bool = False,
    obs_pp_direct: float | None = None, obs_tg_direct: float | None = None, now: float | None = None,
) -> ModelProfile:
    ts = now if now is not None else time.time()
    if saw_thinking:
        profile.is_thinking_model = True
        profile.observed_thinking = True

    if workers > 1:
        if not deep:
            est_dec_s = completion_tokens / max(5.0, profile.tg_tok_s)
            obs_prefill_s = elapsed_s - est_dec_s
            raw_pp = float(obs_pp_direct) if (obs_pp_direct and obs_pp_direct > 0) else (
                prompt_tokens / obs_prefill_s if (prompt_tokens >= 4000 and obs_prefill_s >= 0.8 and est_dec_s < elapsed_s * 0.78) else 0.0
            )
            if raw_pp > profile.pp_tok_s:
                ceil = 12000.0 if (obs_pp_direct and obs_pp_direct > 0) else min(12000.0, max(250.0, profile.pp_tok_s * 2.5))
                profile.pp_tok_s = round(0.70 * profile.pp_tok_s + 0.30 * min(ceil, raw_pp), 1)
        evaluate_vram_regime(profile)
        _persist_profile(profile, now=ts)
        return profile

    post_to_drain = (
        obs_tg_direct is None and obs_pp_direct is None
        and profile.timeout_ceiling_at > 0.0 and 0.0 <= (ts - profile.timeout_ceiling_at) < POST_TIMEOUT_DRAIN_WINDOW_S
    )
    tg_updated = pp_updated = False
    if obs_tg_direct and obs_tg_direct > 0:
        obs_tg = max(2.0, min(500.0, float(obs_tg_direct)))
        alpha = 0.35 if profile.samples > 0 else 1.0
        profile.tg_tok_s = round((1.0 - alpha) * profile.tg_tok_s + alpha * obs_tg, 2)
        tg_updated = True
    elif completion_tokens >= 16:
        raw_est_pf = prompt_tokens / max(50.0, profile.pp_tok_s)
        if prompt_tokens <= max(2048, completion_tokens * 12) and raw_est_pf <= elapsed_s * 0.40:
            decode_s = max(0.15, elapsed_s - raw_est_pf)
            obs_tg = max(2.0, min(500.0, completion_tokens / decode_s))
            if not (post_to_drain and obs_tg < profile.tg_tok_s):
                alpha = 0.85 if (profile.samples == 0 and raw_est_pf <= elapsed_s * 0.10) else 0.35
                profile.tg_tok_s = round((1.0 - alpha) * profile.tg_tok_s + alpha * obs_tg, 2)
                tg_updated = True

    if not deep:
        est_dec_s = completion_tokens / max(5.0, profile.tg_tok_s)
        obs_prefill_s = elapsed_s - est_dec_s
        if obs_pp_direct and obs_pp_direct > 0:
            obs_p = max(50.0, min(12000.0, float(obs_pp_direct)))
            p_alpha = 0.85 if profile.samples <= 1 else (0.65 if obs_p < profile.pp_tok_s * 0.55 else 0.35)
            profile.pp_tok_s = round((1.0 - p_alpha) * profile.pp_tok_s + p_alpha * obs_p, 1)
            pp_updated = True
        elif obs_pp_direct is None and obs_prefill_s >= 0.8 and est_dec_s < elapsed_s * 0.65:
            raw_pp = max(50.0, min(12000.0, prompt_tokens / obs_prefill_s))
            if raw_pp < profile.pp_tok_s and prompt_tokens >= 2000:
                if not post_to_drain:
                    p_alpha = 0.65 if (raw_pp <= profile.pp_tok_s * 0.55 or profile.samples <= 2) else 0.35
                    profile.pp_tok_s = round((1.0 - p_alpha) * profile.pp_tok_s + p_alpha * raw_pp, 1)
                    pp_updated = True
            elif raw_pp >= profile.pp_tok_s and prompt_tokens >= 4000:
                obs_pp = min(12000.0, max(250.0, profile.pp_tok_s * 2.5), raw_pp)
                profile.pp_tok_s = round(0.70 * profile.pp_tok_s + 0.30 * obs_pp, 1)
                pp_updated = True

        in_budget, default_cap = _std_chunk_bounds(profile)
        is_fast = (elapsed_s < 15.0) or (prompt_tokens >= 1024 and elapsed_s < 25.0 and obs_prefill_s < 15.0)
        if is_fast:
            profile.fast_streak += 1
            if profile.fast_streak >= FAST_STREAK_RECOVERY:
                profile.timeout_ceiling, profile.timeout_ceiling_at, profile.fast_streak = 0, 0.0, 0
                if profile.vram_regime == "full_vram" and profile.effective_slots > 0 and profile.effective_slots < profile.max_slots:
                    profile.effective_slots += 1
                    if profile.effective_slots >= profile.max_slots:
                        profile.slot_stepdown_at = 0.0
                if profile.safe_chunk_tokens > 0:
                    bumped = min(in_budget, int(profile.safe_chunk_tokens * 1.25))
                    profile.safe_chunk_tokens = 0 if bumped >= default_cap else bumped
        else:
            profile.fast_streak = 0

        if est_dec_s < elapsed_s * 0.60 and completion_tokens < 600:
            cur_cap = profile.safe_chunk_tokens or default_cap
            if obs_prefill_s > 22.0:
                implied = int(prompt_tokens * (15.0 / obs_prefill_s))
                profile.safe_chunk_tokens = max(2048, min(in_budget, int(0.70 * cur_cap + 0.30 * implied)))
            elif profile.safe_chunk_tokens > 0 and obs_prefill_s < 10.0 and prompt_tokens >= int(0.50 * cur_cap) and profile.samples >= 1:
                grown = int(cur_cap * 1.25)
                if profile.timeout_ceiling > 0 and (ts - profile.timeout_ceiling_at) < STEPDOWN_COOLDOWN_S:
                    grown = min(grown, profile.timeout_ceiling)
                profile.safe_chunk_tokens = 0 if grown >= default_cap else max(2048, min(in_budget, grown))

    if tg_updated or pp_updated:
        profile.samples += 1
    if not post_to_drain:
        evaluate_vram_regime(profile, all_cached=_load_cached_profiles())
    _persist_profile(profile, now=ts)
    return profile


def record_profile_timeout(
    profile: ModelProfile, *, prompt_tokens: int, elapsed_s: float = 60.0, workers: int = 1, now: float | None = None,
) -> ModelProfile:
    """Staged timeout backoff: compares multi-slot chunks against 2-Law cap & steps down slots gradually (thread-safe)."""
    with _PROFILE_CACHE_LOCK:
        return _record_profile_timeout_locked(profile, prompt_tokens=prompt_tokens, elapsed_s=elapsed_s, workers=workers, now=now)


def _record_profile_timeout_locked(
    profile: ModelProfile, *, prompt_tokens: int, elapsed_s: float = 60.0, workers: int = 1, now: float | None = None,
) -> ModelProfile:
    ts = now if now is not None else time.time()
    profile.fast_streak = 0
    _in_budget, default_1s = _std_chunk_bounds(profile, workers=1)
    cur_1s = profile.safe_chunk_tokens or default_1s
    eff_w = max(1, int(workers))
    slot_div = (1.0 + 0.5 * (eff_w - 1)) if eff_w > 1 else 1.0

    ceil_tok = max(2048, int(prompt_tokens * 0.85))
    if eff_w > 1:
        _, default_multi = _std_chunk_bounds(profile, workers=eff_w)
        ref_multi = min(default_multi, int(profile.safe_chunk_tokens / slot_div)) if profile.safe_chunk_tokens > 0 else default_multi
        recent = [t for t in (profile.recent_conc_timeouts or []) if (ts - t) <= CONC_TIMEOUT_WINDOW_S]
        if recent and 0.0 <= (ts - recent[-1]) < CONC_SIBLING_DEBOUNCE_S:
            profile.recent_conc_timeouts = recent
            if profile.timeout_ceiling > 0 and prompt_tokens > int(0.75 * ref_multi):
                profile.timeout_ceiling = min(profile.timeout_ceiling, ceil_tok)
                profile.timeout_ceiling_at = ts
                if profile.safe_chunk_tokens > 0:
                    profile.safe_chunk_tokens = max(2048, min(profile.safe_chunk_tokens, profile.timeout_ceiling))
            _persist_profile(profile, now=ts)
            return profile
        recent.append(ts)
        profile.recent_conc_timeouts = recent
        is_small_contention = prompt_tokens <= int(0.75 * ref_multi)
        if is_small_contention or len(recent) >= 2:
            cur_eff = profile.effective_slots if profile.effective_slots > 0 else profile.max_slots
            profile.effective_slots = max(1, min(profile.max_slots, cur_eff) - 1)
            profile.slot_stepdown_at = ts
            if is_small_contention:
                _persist_profile(profile, now=ts)
                return profile
    profile.timeout_ceiling = min(profile.timeout_ceiling, ceil_tok) if profile.timeout_ceiling > 0 else ceil_tok
    profile.timeout_ceiling_at = ts
    implied_25s = max(2048, int(prompt_tokens * slot_div * (25.0 / max(30.0, elapsed_s))))
    profile.safe_chunk_tokens = max(2048, min(profile.timeout_ceiling, int(cur_1s * 0.50), implied_25s))
    _persist_profile(profile, now=ts)
    return profile


def resolve_reasoning_effort(
    profile: ModelProfile, *, deep: bool = False, reasoning_effort: str | None = None,
) -> str | None:
    """Resolve portable OpenAI `reasoning_effort`, guaranteeing `deep=True` steps above `reasoning_off_value`."""
    off = str(profile.reasoning_off_value or "").strip().lower()
    if not (profile.is_thinking_model and off):
        return None
    if not deep:
        return off
    req = str(reasoning_effort or "").strip().lower() or "high"
    return "high" if (req in {"off", "none", "false"} or req == off) else req


def chat_completion(
    profile: ModelProfile, *, system_prompt: str, user_prompt: str, max_tokens: int,
    deep: bool = False, reasoning_effort: str | None = None, temperature: float = 0.1,
    timeout_s: float = 120.0, workers: int = 1, workers_fn: Any = None,
    response_format: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute one OpenAI-compatible chat completion and self-calibrate EMA speed."""
    if profile.state != "ONLINE_READY":
        raise RuntimeError(f"Backend {profile.backend} is {profile.state} ({profile.error or 'not loaded'}).")

    body: dict[str, Any] = {
        "model": profile.model_id,
        "messages": [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
        "max_tokens": int(max_tokens), "temperature": float(temperature), "stream": False,
    }
    if (eff := resolve_reasoning_effort(profile, deep=deep, reasoning_effort=reasoning_effort)) is not None:
        body["reasoning_effort"] = eff
    if response_format is not None:
        body["response_format"] = response_format

    t0 = time.perf_counter()
    raw: dict[str, Any] = {}
    for _ in range(4):
        try:
            raw = http_json(f"{profile.api_url}/chat/completions", payload=body, timeout_s=timeout_s)
            break
        except RequestCancelledError:
            raise
        except RuntimeError as exc:
            err_s = str(exc)
            if "HTTP 400" not in err_s:
                raise
            err_low = err_s.lower()
            if "response_format" in body and ("response_format" in err_low or "schema" in err_low or "grammar" in err_low or ("reasoning_effort" not in err_low and ("reasoning_effort" not in body or deep))):
                body.pop("response_format", None)
            elif "reasoning_effort" in body:
                cur_eff = body.get("reasoning_effort")
                if cur_eff == "none" and "invalid" in err_low and "low" in err_low:
                    body["reasoning_effort"] = "low"
                elif deep and cur_eff and cur_eff != "high":
                    body["reasoning_effort"] = "high"
                else:
                    body.pop("reasoning_effort", None)
            else:
                raise
    elapsed_s = round(time.perf_counter() - t0, 3)

    choices = raw.get("choices") or []
    msg = (choices[0].get("message") or {}) if choices else {}
    content = str(msg.get("content") or "")
    reasoning = str(msg.get("reasoning_content") or msg.get("reasoning") or "")
    finish_reason = str((choices[0].get("finish_reason") if choices else None) or "unknown")
    usage = raw.get("usage") or {}
    r_tok = int(((usage.get("completion_tokens_details") or {}).get("reasoning_tokens")) or 0)
    if not r_tok and reasoning:
        r_tok = max(1, len(reasoning) // 4)
    saw_think = (
        bool(reasoning)
        or ("<think>" in content)
        or ("<|thought|>" in content)
        or ("<|channel|>analysis<|message|>" in content)
        or r_tok > 0
    )
    if "<think>" in content or "<|thought|>" in content or "<|channel|>analysis<|message|>" in content:
        content = _THINK_BLOCK_RE.sub("", content).strip()

    p_tok, c_tok = int(usage.get("prompt_tokens") or 0), int(usage.get("completion_tokens") or 0)
    obs_pp_direct, obs_tg_direct = extract_direct_timings(raw, p_tok)
    raw_timings = raw.get("timings") if isinstance(raw.get("timings"), dict) else {}
    raw_p_det = usage.get("prompt_tokens_details") if isinstance(usage.get("prompt_tokens_details"), dict) else {}
    raw_cached = raw_timings.get("cache_n") if isinstance(raw_timings.get("cache_n"), (int, float)) else raw_p_det.get("cached_tokens")
    cached_tok: int | None = int(raw_cached) if isinstance(raw_cached, (int, float)) and not isinstance(raw_cached, bool) and raw_cached >= 0 else None
    sent_bytes = len((system_prompt + user_prompt).encode("utf-8", errors="ignore"))
    lower_bound = max(0, int(sent_bytes / 4.2))
    ctx_trunc = bool(lower_bound >= 2048 and p_tok > 0 and p_tok < int(lower_bound * 0.60))
    if p_tok >= 500 and sent_bytes > 0 and not ctx_trunc:
        obs_bpt = max(2.2, min(4.5, sent_bytes / p_tok))
        with _PROFILE_CACHE_LOCK:
            profile.bytes_per_token = round(0.75 * profile.bytes_per_token + 0.25 * obs_bpt, 2)
    if p_tok > 0 and c_tok > 0 and not ctx_trunc:
        eff_workers = max(int(workers), int(workers_fn() if callable(workers_fn) else 1))
        update_profile_ema(
            profile, prompt_tokens=p_tok, completion_tokens=c_tok, elapsed_s=elapsed_s,
            saw_thinking=saw_think, workers=eff_workers, deep=deep, obs_pp_direct=obs_pp_direct, obs_tg_direct=obs_tg_direct,
        )

    return {
        "content": content.strip(), "finish_reason": finish_reason, "prompt_tokens": p_tok,
        "completion_tokens": c_tok, "reasoning_tokens": r_tok, "elapsed_s": elapsed_s, "saw_thinking": saw_think,
        "context_truncated_by_server": ctx_trunc,
        "cached_tokens": cached_tok,
        "obs_pp_direct": obs_pp_direct if (obs_pp_direct and obs_pp_direct > 0) else None, "obs_tg_direct": obs_tg_direct,
    }


def _build_prefill_probe_text(target_tokens: int) -> str:
    """Build a unique-salted (~3.0 B/tok) code block immune to backend KV prefix-cache reuse."""
    salt = uuid.uuid4().hex[:8]
    lines = [f"# cal_salt={salt}\n"]
    tot = len(lines[0])
    target_bytes = int(max(1024, target_tokens) * 2.95)
    idx = 1
    while tot < target_bytes:
        ln = f"def probe_step_{idx:04d}(val: int, tag: str = '{salt}') -> int: return val + {idx}\n"
        lines.append(ln)
        tot += len(ln)
        idx += 1
    return "".join(lines)


def calibrate_profile(profile: ModelProfile) -> dict[str, Any]:
    """2-phase micro-calibration: (1) salted prefill probe -> ramp GPU clocks + pp_tok_s, (2) warm-clock decode probe -> exact tg_tok_s."""
    if profile.state != "ONLINE_READY":
        return {"ok": False, "error": f"Backend is {profile.state}", "profile": asdict(profile)}
    prev_regime = profile.vram_regime
    seeds = TIER_SEED_DEFAULTS.get(profile.tier, TIER_SEED_DEFAULTS["M"])
    profile.pp_tok_s, profile.tg_tok_s, profile.samples = float(seeds["pp_tok_s"]), float(seeds["tg_tok_s"]), 0
    profile.safe_chunk_tokens, profile.timeout_ceiling, profile.timeout_ceiling_at = 0, 0, 0.0
    profile.fast_streak, profile.effective_slots, profile.slot_stepdown_at = 0, profile.max_slots, 0.0
    profile.low_reasoning_unbounded = False
    profile.vram_regime = prev_regime

    in_budget, _ = _std_chunk_bounds(profile)
    probe_tok = min(4096, max(1024, in_budget // 3))
    pf_elapsed_s, pf_prompt_tok, pf_comp_tok, pf_obs_pp_dir, pf_error, pf_measured, pf_truncated = 0.0, 0, 0, None, None, False, False
    try:
        res_pf = chat_completion(profile, system_prompt="Reply with OK only.", user_prompt=f"{_build_prefill_probe_text(probe_tok)}\nReply with OK.", max_tokens=8, deep=False, temperature=0.0, timeout_s=60.0)
        pf_elapsed_s, pf_prompt_tok, pf_comp_tok = float(res_pf.get("elapsed_s") or 0.0), int(res_pf.get("prompt_tokens") or 0), int(res_pf.get("completion_tokens") or 0)
        pf_truncated, pf_obs_pp_dir = bool(res_pf.get("context_truncated_by_server")), res_pf.get("obs_pp_direct")
    except (RuntimeError, ValueError, OSError) as exc:
        pf_error = str(exc)[:200]

    profile.samples = 0
    _dec_sys = "Reply concisely with a JSON list of integers and nothing else."
    _dec_usr = "Output integers 1 through 50 as a compact JSON array with all 50 integers and no ellipsis."
    res_dec = chat_completion(profile, system_prompt=_dec_sys, user_prompt=_dec_usr, max_tokens=192, deep=False, timeout_s=30.0)
    if profile.is_thinking_model and profile.reasoning_off_value == "none" and res_dec.get("saw_thinking") and (int(res_dec.get("reasoning_tokens") or 0) >= 32 or not str(res_dec.get("content") or "").strip()):
        try:
            profile.reasoning_off_value = "low"
            res_low = chat_completion(profile, system_prompt=_dec_sys, user_prompt=_dec_usr, max_tokens=192, deep=False, timeout_s=30.0)
            r0, r1 = int(res_dec.get("reasoning_tokens") or 0), int(res_low.get("reasoning_tokens") or 0)
            if (str(res_low.get("content") or "").strip() and not str(res_dec.get("content") or "").strip()) or (r0 > 0 and r1 < int(r0 * 0.5)):
                res_dec = res_low
            else:
                profile.reasoning_off_value = "none"
        except (RuntimeError, ValueError, OSError):
            profile.reasoning_off_value = "none"

    if not pf_error and not pf_truncated and pf_prompt_tok >= 500 and pf_elapsed_s > 0.05:
        if isinstance(pf_obs_pp_dir, (int, float)) and pf_obs_pp_dir > 0:
            measured_pp = float(pf_obs_pp_dir)
        else:
            measured_pp = pf_prompt_tok / max(0.05, pf_elapsed_s - (pf_comp_tok / max(5.0, profile.tg_tok_s)))
        profile.pp_tok_s, profile.samples, pf_measured = round(max(50.0, min(12000.0, measured_pp)), 1), max(profile.samples, DEGRADED_MIN_SAMPLES), True

    tg_floor, pp_floor = _degraded_floors()
    cal_cached: dict[str, Any] | None = None
    if pf_error or profile.tg_tok_s < tg_floor or (pf_measured and profile.pp_tok_s < pp_floor):
        profile.vram_regime, profile.effective_slots, profile.samples = "degraded_offload", 1, max(profile.samples, DEGRADED_MIN_SAMPLES)
    elif pf_measured:
        cal_cached = _load_cached_profiles()
        evaluate_vram_regime(profile, all_cached=cal_cached)
    elif not pf_truncated and profile.tg_tok_s >= (tg_floor + 3.0) and profile.pp_tok_s >= (pp_floor + 50.0):
        profile.vram_regime, profile.effective_slots = "full_vram", profile.max_slots
    else:
        profile.vram_regime = prev_regime
        if prev_regime == "degraded_offload":
            profile.effective_slots = 1
    _persist_profile(profile, all_cached=cal_cached)

    return {
        "ok": True, "elapsed_s": round(float(res_dec["elapsed_s"]) + pf_elapsed_s, 3),
        "decode_elapsed_s": res_dec["elapsed_s"], "prefill_elapsed_s": pf_elapsed_s,
        "completion_tokens": res_dec["completion_tokens"], "prefill_prompt_tokens": pf_prompt_tok,
        "prefill_truncated": pf_truncated,
        **({"prefill_error": pf_error} if pf_error else {}), "profile": asdict(profile),
    }


# ---------------------------------------------------------------------------
# Section 5: User-Confirmed Backend Lifecycle Commands (start|load|unload|stop)
# ---------------------------------------------------------------------------

def validate_lifecycle_request(
    action: str,
    *,
    profile_name: str = "",
    user_confirmed: bool = False,
    split_fn: Any = None,
) -> tuple[list[str] | None, dict[str, Any] | None]:
    """Validate lifecycle action, explicit confirmation, safe profile alias, and user env command."""
    act = (action or "").strip().lower()
    if act not in {"start", "load", "unload", "stop"}:
        return None, {"status": "error", "ok": False, "error": f"Unsupported lifecycle action: {action}"}
    if not user_confirmed:
        return None, {
            "status": "confirmation_required", "ok": False, "confirmation_required": True, "action": act,
            "message": f"Lifecycle action '{act}' requires explicit user_confirmed=True.",
        }
    safe_prof = (profile_name or "default").strip()
    if not PROFILE_NAME_RE.match(safe_prof) or ".." in safe_prof:
        return None, {"status": "error", "ok": False, "error": f"[INVALID_PROFILE] Unsafe profile name: {profile_name!r}"}
    env_key = f"APPRENTICE_CMD_{act.upper()}"
    cmd_env = os.environ.get(env_key, "").strip()
    if not cmd_env:
        return None, {
            "status": "not_configured", "ok": False, "action": act, "env_var": env_key,
            "message": f"No lifecycle command configured for '{act}'. Set {env_key} or start/load in llama.cpp/LM Studio/Ollama.",
        }
    splitter = split_fn or split_cmd_tokens
    try:
        cmd_args = [tok.replace("{profile}", safe_prof) for tok in splitter(cmd_env)]
    except ValueError as exc:
        return None, {"status": "error", "ok": False, "error": redact_extended_secrets(f"Invalid lifecycle command syntax for '{act}': {exc}")}
    return (cmd_args, None) if cmd_args else (None, {"status": "error", "ok": False, "error": f"Empty lifecycle command for '{act}'."})


def run_lifecycle_action(
    action: str,
    *,
    profile_name: str = "",
    user_confirmed: bool = False,
    prevalidated_argv: list[str] | None = None,
    split_fn: Any = None,
) -> dict[str, Any]:
    """Optional, user-confirmed lifecycle hook for backends with a configured CLI command."""
    act = (action or "").strip().lower()
    if prevalidated_argv is None:
        cmd_args, err_res = validate_lifecycle_request(
            act, profile_name=profile_name, user_confirmed=user_confirmed, split_fn=split_fn,
        )
        if err_res is not None or not cmd_args:
            return err_res or {"status": "error", "ok": False, "error": f"Invalid lifecycle request for '{act}'."}
    else:
        cmd_args = list(prevalidated_argv)
    try:
        proc = subprocess.run(
            cmd_args, cwd=safe_subprocess_cwd(), capture_output=True, text=True,
            timeout=60, check=False, **subprocess_isolation_kwargs(),
        )
    except (subprocess.TimeoutExpired, OSError) as exc:
        return {"status": "error", "ok": False, "action": act, "error": redact_extended_secrets(f"Lifecycle command '{act}' failed: {exc}")}
    ok = proc.returncode == 0
    if ok:
        invalidate_backend_probe_cache(cache_dir=resolve_cache_dir())
    return {
        "status": "ok" if ok else "error",
        "ok": ok,
        "action": act,
        "returncode": proc.returncode,
        "stdout": redact_extended_secrets(proc.stdout.strip())[-600:],
        "stderr": redact_extended_secrets(proc.stderr.strip())[-600:],
    }
