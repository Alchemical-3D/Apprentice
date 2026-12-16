"""OpenAI-compatible / llama.cpp Router Mode / llama-swap probes & throughput regression guards (stdlib)."""
from __future__ import annotations

import math, re, urllib.parse
from typing import Any, Callable

_ENG_SANITIZE_RE = re.compile(r"[^A-Za-z0-9._-]+")
_HW_SEG_RE = re.compile(r"(?:^|\|)(hw=[A-Za-z0-9_-]+)(?:$|\|)")
_DUAL_GPU_MIN_FREE_GIB = 0.50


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


def _extract_props_fields(props: Any) -> tuple[int | None, int | None, bool | None, str]:
    if not isinstance(props, dict):
        return None, None, None, ""
    dgs = props.get("default_generation_settings") or {}
    n_ctx = int(dgs["n_ctx"]) if (isinstance(dgs, dict) and dgs.get("n_ctx")) else None
    ts = props.get("total_slots")
    slots = int(ts) if (isinstance(ts, int) and not isinstance(ts, bool) and ts > 0) else None
    kv_u = props["kv_unified"] if isinstance(props.get("kv_unified"), bool) else (dgs["kv_unified"] if (isinstance(dgs, dict) and isinstance(dgs.get("kv_unified"), bool)) else None)
    return n_ctx, slots, kv_u, sanitize_engine_build(props.get("build_info"))


def _is_http_status_err(exc: Exception) -> bool:
    return "HTTP " in str(exc)


def probe_openai_compat_endpoint(backend: str, root: str, v1_url: str, timeout_s: float, http_json_fn: Callable[..., dict[str, Any]]) -> dict[str, Any]:
    """Probe llama-server (single-model & Router Mode), llama-swap, and vLLM/SGLang without JIT loads (fail-fast)."""
    try:
        models_resp = http_json_fn(f"{v1_url}/models", timeout_s=timeout_s)
    except RuntimeError as exc:
        return probe_result(v1_url, error=str(exc))

    rows = [r for r in (models_resp.get("data") or []) if isinstance(r, dict) and r.get("id")]
    if not rows:
        return probe_result(v1_url, loaded=[], meta={})

    default_ctx, srv_slots, kv_unified_prop, engine_build, swap_running = None, None, True, "", None
    props_supported = True
    if backend in {"llamacpp", "openai_compat"}:
        try:
            p_ctx, p_slots, p_kv, p_eng = _extract_props_fields(http_json_fn(f"{root}/props", timeout_s=timeout_s))
            default_ctx, srv_slots, engine_build = p_ctx or default_ctx, p_slots or srv_slots, p_eng or engine_build
            kv_unified_prop = kv_unified_prop if p_kv is None else p_kv
        except RuntimeError as exc:
            # Bare `/props` returns HTTP 404 in llama.cpp Router Mode while `/props?model=...` succeeds;
            # only disable per-model `/props?model=...` on transport failures or after the first per-model 404.
            if not _is_http_status_err(exc):
                props_supported = False
        try:
            running = http_json_fn(f"{root}/running", timeout_s=timeout_s)
            if isinstance(running, dict) and isinstance(running.get("running"), list):
                swap_running = {str(it.get("model") or it.get("id") or "").strip() for it in running["running"] if isinstance(it, dict) and str(it.get("model") or it.get("id") or "").strip()}
        except RuntimeError:
            pass

    loaded: list[tuple[str, int | None]] = []
    meta_by_id: dict[str, dict[str, Any]] = {}
    for row in rows:
        mid, st = str(row["id"]), row.get("status")
        if (isinstance(st, dict) and st.get("value") is not None and str(st.get("value")).strip().lower() != "loaded") or (swap_running is not None and mid not in swap_running):
            continue
        row_ctx, row_slots, row_kv, row_eng = default_ctx, srv_slots, kv_unified_prop, engine_build
        if props_supported and backend in {"llamacpp", "openai_compat"} and (row_ctx is None or row_slots is None or not row_eng):
            try:
                mp_ctx, mp_slots, mp_kv, mp_eng = _extract_props_fields(http_json_fn(f"{root}/props?model={urllib.parse.quote(mid, safe='')}&autoload=false", timeout_s=timeout_s))
                row_ctx, row_slots, row_eng = row_ctx or mp_ctx, row_slots or mp_slots, row_eng or mp_eng
                row_kv = row_kv if mp_kv is None else mp_kv
            except RuntimeError as exc:
                err_s = str(exc)
                if not _is_http_status_err(exc) or any(code in err_s for code in ("HTTP 404", "HTTP 405", "HTTP 501")):
                    props_supported = False
        meta_obj = row.get("meta") if isinstance(row.get("meta"), dict) else {}
        ctx = row.get("loaded_context_length") or row.get("context_length") or row.get("max_model_len") or meta_obj.get("n_ctx") or row_ctx
        loaded.append((mid, int(ctx) if ctx else None))
        sz = meta_obj.get("size")
        meta_by_id[mid] = {
            "kv_is_unified": row_kv,
            **({"server_slots": row_slots} if row_slots else {}),
            **({"engine_build": row_eng} if row_eng else {}),
            **({"model_size_bytes": int(sz)} if (isinstance(sz, (int, float)) and not isinstance(sz, bool) and sz > 0) else {}),
        }
    return probe_result(v1_url, loaded=loaded, meta=meta_by_id)


def extract_direct_timings(raw: dict[str, Any], prompt_tokens: int) -> tuple[float | None, float | None]:
    """Extract (obs_pp_direct, obs_tg_direct) from backend timings; return 0.0 pp sentinel on KV-cache hits."""
    t = raw.get("timings") if isinstance(raw.get("timings"), dict) else {}
    s, u = (raw.get("stats") if isinstance(raw.get("stats"), dict) else {}), (raw.get("usage") if isinstance(raw.get("usage"), dict) else {})
    p_det = u.get("prompt_tokens_details") if isinstance(u.get("prompt_tokens_details"), dict) else {}
    cached_n = t.get("cache_n") if isinstance(t.get("cache_n"), (int, float)) else p_det.get("cached_tokens")
    prompt_n = t.get("prompt_n") if isinstance(t.get("prompt_n"), (int, float)) else None
    uncached = int(prompt_n) if prompt_n is not None else (max(0, prompt_tokens - int(cached_n)) if isinstance(cached_n, (int, float)) else prompt_tokens)
    kv_hit = bool((isinstance(cached_n, (int, float)) and cached_n > 0 and uncached < 512) or (prompt_n is not None and uncached < 512 and prompt_tokens >= 512))
    raw_pp, raw_tg, pred_n = t.get("prompt_per_second"), t.get("predicted_per_second"), t.get("predicted_n")
    obs_pp: float | None = 0.0 if kv_hit else (float(raw_pp) if (isinstance(raw_pp, (int, float)) and raw_pp > 0 and uncached >= 512) else None)
    obs_tg: float | None = float(raw_tg) if (isinstance(raw_tg, (int, float)) and raw_tg > 0 and (pred_n is None or (isinstance(pred_n, (int, float)) and pred_n >= 16))) else (float(s["tokens_per_second"]) if (isinstance(s.get("tokens_per_second"), (int, float)) and s["tokens_per_second"] > 0) else None)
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
    if tg is not None and ug is not None:
        return max(0.0, tg - ug)
    return None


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
                        "partial RAM offload or OOM likely; rebalance tensor split, lower context, or reduce slots."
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
