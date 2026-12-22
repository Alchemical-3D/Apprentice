"""Platform 1: Lightweight local setup validation, tuning advisor & side-by-side model comparison.

Pure Python 3.10+ stdlib; depends ONLY on core `apprentice` modules (Layer 6 acyclic,
zero Homunculus coupling). Diagnostic + structured advisory only — never mutates user
server configs or restarts services.
"""
from __future__ import annotations

import concurrent.futures, contextlib, json, math, os, re, subprocess, sys, tempfile, time
import urllib.error, urllib.request, uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from . import __version__
from .backends import (
    ModelProfile, _LOOPBACK_OPENER, calibrate_profile, chat_completion, discover_backend,
    http_json, probe_local_gpus, resolve_reasoning_effort, select_active_gpu,
)
from .cli_headless import GPU_POLICIES, read_cli_text_input, redact_payload, write_cli_output
from .extractors import build_code_outline, extract_from_file, sieve_log_text
from .gpu_probe import filter_pinned_gpus, probe_host_ram_gib
from .grounding import parse_structured_response, verify_grounded_items
from .safety import validate_loopback_url

PROBE_SCHEMA_VERSION = "apprentice.setup_compare.v1"
COMPARE_SCHEMA_VERSION = "apprentice.model_comparison.v1"
MAX_REPORT_READ_BYTES = 2 * 1024 * 1024
_FENCE_RE = re.compile(r"```(?:json|python|py)?\s*([\s\S]*?)```", re.IGNORECASE)
_VRAM_RANK = {"full_vram": 2, "degraded_offload": 1, "0-gpu": 0}
_TIER_S_VRAM_SOFT_GIB, _MIN_FREE_VRAM_SOFT_GIB = 6.5, 2.5
_WARM_KV_MIN_COLD_MS, _WARM_KV_MIN_SPEEDUP = 350.0, 1.25

_SYNTHETIC_CODE_HEADER = '''"""Synthetic local-router module used by Apprentice setup & model comparison probes."""
from __future__ import annotations

MAX_RETRIES = 3
DEFAULT_TIMEOUT_S = 15.0
MIN_TIMEOUT_S = 1.0
MAX_TIMEOUT_S = 120.0
LOOPBACK_HOSTS = ("127.0.0.1", "localhost", "::1")


def clamp_timeout(timeout_s: float) -> float:
    """Clamp request timeout strictly into [MIN_TIMEOUT_S, MAX_TIMEOUT_S]."""
    value = float(timeout_s)
    if value < MIN_TIMEOUT_S:
        return MIN_TIMEOUT_S
    if value > MAX_TIMEOUT_S:
        return MAX_TIMEOUT_S
    return round(value, 2)


def validate_endpoint(host: str, port: int) -> tuple[bool, str]:
    """Allow loopback-only hosts and valid unprivileged TCP ports."""
    norm = (host or "").strip().lower()
    if norm not in LOOPBACK_HOSTS:
        return False, f"non-loopback host rejected: {norm}"
    if port < 1024 or port > 65535:
        return False, f"port out of allowed range: {port}"
    return True, "ok"


def compute_backoff(attempt: int, base_s: float = 0.25) -> float:
    """Compute bounded exponential retry delay capped at MAX_RETRIES."""
    idx = max(0, min(int(attempt), MAX_RETRIES))
    return round(base_s * (2 ** idx), 3)


def route_request(host: str, port: int, timeout_s: float = DEFAULT_TIMEOUT_S) -> dict[str, object]:
    """Validate endpoint and return normalized local route parameters."""
    ok, reason = validate_endpoint(host, port)
    if not ok:
        return {"ok": False, "reason": reason}
    return {"ok": True, "host": host.strip().lower(), "port": int(port), "timeout_s": clamp_timeout(timeout_s), "max_retries": MAX_RETRIES}
'''

_BUGGY_DIFF = (
    "--- a/rate_limiter.py\n+++ b/rate_limiter.py\n@@ -10,6 +10,9 @@ def allow_request(tokens: int, cost: int) -> tuple[bool, int]:\n"
    "-    if cost <= 0 or tokens < cost:\n-        return False, tokens\n-    return True, tokens - cost\n"
    "+    if cost <= 0:\n+        return False, tokens\n+    if tokens <= cost:\n"
    "+        return True, tokens - cost\n+    return True, tokens - cost\n"
)
_CLEAN_DIFF = (
    "--- a/rate_limiter.py\n+++ b/rate_limiter.py\n@@ -10,4 +10,5 @@ def allow_request(tokens: int, cost: int) -> tuple[bool, int]:\n"
    "-    if cost <= 0 or tokens < cost:\n+    if cost <= 0 or tokens < cost:\n"
    "+        # Reject zero/negative cost and insufficient token balance\n         return False, tokens\n     return True, tokens - cost\n"
)
_CROSS_FILE_AUX = '"""Policy helper referenced by sample_router.py."""\nREQUIRED_MIN_PORT = 1024\nALLOWED_SCHEMES = ("http",)\n'


def _build_synthetic_code() -> str:
    pad = [
        f'def _metric_bucket_{i:02d}(samples: list[float]) -> float:\n    """Return bounded metric bucket {i:02d} average."""\n    return round(sum(samples) / len(samples), 3) if samples else {float(i):.1f}\n\n'
        for i in range(1, 37)
    ]
    return _SYNTHETIC_CODE_HEADER + "\n# Deterministic padding helpers.\n" + "".join(pad)


def _build_synthetic_log() -> str:
    lines: list[str] = []
    for i in range(1, 91):
        lines.append(f"2026-01-01T00:00:{i % 60:02d}Z INFO  [worker-{i % 4}] processed artifact chunk_{i:03d}.bin bytes=4096 status=ok\n")
        if i == 37:
            lines.append("2026-01-01T00:00:37Z ERROR [router] TimeoutError: loopback probe exceeded clamp_timeout limit (120.0s)\n")
        if i == 74:
            lines.append("2026-01-01T00:01:14Z ERROR [validator] ValueError: non-loopback host rejected by validate_endpoint\n")
    return "".join(lines)


def _build_kv_prefix(nonce: str, target_chars: int = 9200) -> str:
    """Build a ~2.5K-3.5K token deterministic prefill prefix salted per run."""
    chunks, idx = [f"# Apprentice Warm-KV Calibration Prefix (session={nonce})\n"], 0
    while sum(len(c) for c in chunks) < target_chars:
        idx += 1
        chunks.append(f'def stage_{idx:03d}(val: int) -> int:\n    """Stage {idx:03d} bounded accumulator checksum {nonce}."""\n    return ((val + {idx}) * 31) % 65521\n\n')
    return "".join(chunks)


def _wire_bytes(obj: Any) -> int:
    return len(json.dumps(obj, separators=(",", ":"), ensure_ascii=False).encode("utf-8"))


def _shrink_pct(raw_bytes: int, wire_bytes: int) -> float:
    return round((1.0 - (wire_bytes / raw_bytes)) * 100.0, 2) if raw_bytes > 0 else 0.0


def _hardware_summary(
    *,
    gpu_probe_fn: Callable[..., list[dict[str, Any]]] | None = None,
    select_gpu_fn: Callable[..., dict[str, Any] | None] | None = None,
    host_ram_fn: Callable[[], float | None] | None = None,
) -> dict[str, Any]:
    host_ram: float | None = None
    with contextlib.suppress(Exception):
        val = (host_ram_fn or probe_host_ram_gib)()
        if isinstance(val, (int, float)) and not isinstance(val, bool) and val > 0:
            host_ram = round(float(val), 2)
    empty = {
        "gpu_count": 0, "driver": None, "card": None, "total_gib": None, "used_gib": None, "free_gib": None,
        "min_free_gib": None, "vram_telemetry": "none", "host_ram_gib": host_ram,
    }
    try:
        raw_gpus = list((gpu_probe_fn or probe_local_gpus)() or [])
        gpus = filter_pinned_gpus(raw_gpus) if raw_gpus else []
        active = (select_gpu_fn or select_active_gpu)(gpus) if gpus else None
    except Exception:  # noqa: BLE001 — telemetry must never abort setup validation
        return empty
    if not isinstance(active, dict):
        return {**empty, "gpu_count": len(gpus)}
    live_frees = [
        float(g["free_gib"]) for g in gpus
        if isinstance(g, dict) and isinstance(g.get("free_gib"), (int, float)) and not isinstance(g.get("free_gib"), bool)
    ]
    vram_telem = "live" if live_frees else "static_total_only"
    out: dict[str, Any] = {
        "gpu_count": len(gpus),
        **{k: active.get(k) for k in ("driver", "card", "total_gib", "used_gib", "free_gib")},
        "min_free_gib": round(min(live_frees), 2) if live_frees else None,
        "vram_telemetry": vram_telem,
        "host_ram_gib": host_ram,
    }
    if active.get("usable_vram_gib") is not None:
        out["usable_vram_gib"] = active.get("usable_vram_gib")
    if len(gpus) > 1:
        out["gpus"] = [
            {k: g.get(k) for k in ("card", "driver", "total_gib", "used_gib", "free_gib")}
            for g in gpus if isinstance(g, dict)
        ]
    return out


def _make_setup_dict(
    *, ok: bool, backend_state: str, backend: str, api_url: str, model_id: str, tier: str,
    hardware: dict[str, Any], context_length: int = 0, context_source: str = "server", max_slots: int = 0,
    effective_slots: int = 0, vram_regime: str = "0-gpu", pp_tok_s: float = 0.0, tg_tok_s: float = 0.0,
    samples: int = 0, is_thinking_model: bool = False, allow_deep: bool = False, calibrated: bool = False,
    prefill_truncated: bool = False, error: str | None = None,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "ok": ok, "backend_state": backend_state, "backend": backend, "api_url": api_url, "model_id": model_id,
        "tier": tier, "context_length": int(context_length), "context_source": str(context_source or "server"),
        "max_slots": int(max_slots), "effective_slots": int(effective_slots), "vram_regime": vram_regime,
        "pp_tok_s": round(float(pp_tok_s), 2), "tg_tok_s": round(float(tg_tok_s), 2), "samples": int(samples),
        "is_thinking_model": bool(is_thinking_model), "allow_deep": bool(allow_deep), "calibrated": bool(calibrated),
        "prefill_truncated": bool(prefill_truncated), "hardware": hardware,
    }
    if error:
        out["error"] = str(error)
    return out


def validate_local_setup(
    *, api_url: str | None = None, calibrate: bool = False,
    discover_fn: Callable[..., ModelProfile] | None = None, calibrate_fn: Callable[[ModelProfile], dict[str, Any]] | None = None,
    gpu_probe_fn: Callable[..., list[dict[str, Any]]] | None = None, select_gpu_fn: Callable[..., dict[str, Any] | None] | None = None,
    host_ram_fn: Callable[[], float | None] | None = None,
) -> tuple[dict[str, Any], ModelProfile | None]:
    """Validate local backend health, hardware VRAM, tier classification, and speed."""
    hardware = _hardware_summary(gpu_probe_fn=gpu_probe_fn, select_gpu_fn=select_gpu_fn, host_ram_fn=host_ram_fn)
    try:
        prof = (discover_fn or discover_backend)(api_url=api_url)
    except (ValueError, RuntimeError, OSError) as exc:
        return _make_setup_dict(ok=False, backend_state="ERROR", backend="unknown", api_url=str(api_url or ""), model_id="", tier="0-GPU", hardware=hardware, error=str(exc)), None

    calibrated, cal_elapsed_s, cal_note, prefill_truncated = False, None, None, False
    if prof.state == "ONLINE_READY" and calibrate:
        try:
            cal_res = (calibrate_fn or calibrate_profile)(prof)
            calibrated = bool(cal_res.get("ok"))
            prefill_truncated = bool(cal_res.get("prefill_truncated"))
            if isinstance(cal_res.get("elapsed_s"), (int, float)):
                cal_elapsed_s = round(float(cal_res["elapsed_s"]), 3)
            cal_note = str(cal_res.get("prefill_error") or (cal_res.get("error") if not calibrated else "") or "") or None
        except (ValueError, RuntimeError, OSError) as exc:
            cal_note = str(exc)

    online = prof.state == "ONLINE_READY"
    summary = _make_setup_dict(
        ok=True, backend_state=str(prof.state), backend=str(prof.backend), api_url=str(prof.api_url),
        model_id=str(prof.model_id or ""), tier=str(prof.tier) if online else "0-GPU", hardware=hardware,
        context_length=int(prof.context_length or 0), context_source=str(getattr(prof, "context_source", "server") or "server") if online else "none",
        max_slots=int(prof.max_slots or 0), effective_slots=int(prof.effective_slots or prof.max_slots or 0) if online else 0,
        vram_regime=str(prof.vram_regime or "full_vram") if online else "0-gpu",
        pp_tok_s=float(prof.pp_tok_s or 0.0) if online else 0.0, tg_tok_s=float(prof.tg_tok_s or 0.0) if online else 0.0,
        samples=int(prof.samples or 0), is_thinking_model=bool(prof.is_thinking_model),
        allow_deep=bool(prof.allow_deep) if online else False, calibrated=calibrated,
        prefill_truncated=prefill_truncated, error=prof.error,
    )
    if cal_elapsed_s is not None:
        summary["calibration_elapsed_s"] = cal_elapsed_s
    if cal_note:
        summary["calibration_note"] = cal_note
    if prof.vram_warning:
        summary["vram_warning"] = str(prof.vram_warning)
    return summary, prof


def run_zero_gpu_sanity() -> dict[str, Any]:
    """Run deterministic 0-GPU outline, extract, and log-sieve sanity probes."""
    with tempfile.TemporaryDirectory(prefix="apprentice_probe_") as td:
        root = Path(td)
        code_path, log_path = root / "sample_router.py", root / "sample_build.log"
        code_path.write_text(_build_synthetic_code(), encoding="utf-8")
        log_path.write_text(_build_synthetic_log(), encoding="utf-8")
        code_raw, log_raw = code_path.stat().st_size, log_path.stat().st_size

        def _run_check(raw: int, fn: Callable[[], dict[str, Any]], expected: tuple[str, ...]) -> dict[str, Any]:
            t0 = time.perf_counter()
            res = fn()
            ms = round((time.perf_counter() - t0) * 1000.0, 2)
            wb, blob = _wire_bytes(res), json.dumps(res)
            return {"passed": all(tok in blob for tok in expected) and wb < raw, "raw_bytes": raw, "wire_bytes": wb, "shrink_pct": _shrink_pct(raw, wb), "elapsed_ms": ms}

        checks = {
            "outline": _run_check(code_raw, lambda: build_code_outline(code_path, repo_root=root), ("clamp_timeout", "validate_endpoint", "route_request")),
            "extract": _run_check(code_raw, lambda: extract_from_file(code_path, repo_root=root, task="clamp_timeout validate_endpoint"), ("clamp_timeout", "validate_endpoint")),
            "sieve": _run_check(log_raw, lambda: sieve_log_text(log_path, repo_root=root), ("TimeoutError", "validate_endpoint")),
        }

    total_raw = sum(int(c["raw_bytes"]) for c in checks.values())
    total_wire = sum(int(c["wire_bytes"]) for c in checks.values())
    total_ms = round(sum(float(c["elapsed_ms"]) for c in checks.values()), 2)
    return {"passed": all(bool(c["passed"]) for c in checks.values()), "wire_shrinkage_pct": _shrink_pct(total_raw, total_wire), "total_raw_bytes": total_raw, "total_wire_bytes": total_wire, "total_elapsed_ms": total_ms, "checks": checks}


def _parse_json_object_strict(raw_text: str) -> tuple[bool, dict[str, Any] | None]:
    txt = (raw_text or "").strip()
    if m := _FENCE_RE.search(txt):
        txt = m.group(1).strip()
    try:
        obj = json.loads(txt)
    except json.JSONDecodeError:
        return False, None
    return (True, obj) if isinstance(obj, dict) else (False, None)


def probe_sse_ttft(profile: ModelProfile, *, timeout_s: float = 20.0, sse_fn: Callable[[ModelProfile], dict[str, Any]] | None = None) -> dict[str, Any]:
    """Measure real SSE Time-To-First-Token (ms); returns None gracefully if streaming unavailable."""
    if sse_fn is not None:
        return dict(sse_fn(profile))
    url = f"{profile.api_url.rstrip('/')}/chat/completions"
    try:
        validate_loopback_url(url)
    except Exception as exc:  # noqa: BLE001
        return {"supported": False, "ttft_ms": None, "reason": str(exc)[:160]}

    body: dict[str, Any] = {
        "model": profile.model_id,
        "messages": [{"role": "system", "content": "Reply with one word: ok."}, {"role": "user", "content": f"ping {uuid.uuid4().hex[:8]}"}],
        "max_tokens": 16, "temperature": 0.0, "stream": True,
    }
    if (eff := resolve_reasoning_effort(profile, deep=False)) is not None:
        body["reasoning_effort"] = eff

    req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), headers={"Content-Type": "application/json", "Accept": "text/event-stream"}, method="POST")
    t0 = time.perf_counter()
    try:
        with _LOOPBACK_OPENER.open(req, timeout=timeout_s) as resp:
            ctype = str(resp.headers.get("Content-Type") or "").lower()
            if "text/event-stream" not in ctype:
                return {"supported": False, "ttft_ms": None, "reason": f"non_sse_content_type:{ctype or 'unknown'}"}
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                with contextlib.suppress(json.JSONDecodeError):
                    chunk = json.loads(payload)
                    choices = chunk.get("choices") or []
                    delta = (choices[0].get("delta") or {}) if choices else {}
                    if delta.get("content"):
                        return {"supported": True, "ttft_ms": round((time.perf_counter() - t0) * 1000.0, 2), "first_token_was_reasoning": False, "saw_thinking": False}
                    if delta.get("reasoning_content") or delta.get("reasoning"):
                        return {"supported": True, "ttft_ms": round((time.perf_counter() - t0) * 1000.0, 2), "first_token_was_reasoning": True, "saw_thinking": True}
            return {"supported": False, "ttft_ms": None, "reason": "no_token_chunk_received"}
    except (urllib.error.URLError, OSError, TimeoutError, ValueError) as exc:
        return {"supported": False, "ttft_ms": None, "reason": str(exc)[:160]}


def probe_warm_kv_prefix(profile: ModelProfile, *, chat_fn: Callable[..., dict[str, Any]] | None = None) -> dict[str, Any]:
    """Compare Cold vs Warm Turn-2 latency on a prefill-dominated ~2.5K-token prefix (max_tokens=1)."""
    eff_chat = chat_fn or chat_completion
    prefix = _build_kv_prefix(uuid.uuid4().hex[:10])
    sys_p = "Reply with a single word or number only."
    try:
        t0 = time.perf_counter()
        r_cold = eff_chat(profile, system_prompt=sys_p, user_prompt=prefix + "\nQuestion: What is the first function name defined above?", max_tokens=1, deep=False, temperature=0.0, timeout_s=45.0)
        cold_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        t1 = time.perf_counter()
        r_warm = eff_chat(profile, system_prompt=sys_p, user_prompt=prefix + "\nQuestion: What modulus constant is used in the functions above?", max_tokens=1, deep=False, temperature=0.0, timeout_s=45.0)
        warm_ms = round((time.perf_counter() - t1) * 1000.0, 2)
    except (RuntimeError, ValueError, OSError) as exc:
        return {"executed": False, "error": str(exc)[:180], "speedup_ratio": None, "cache_healthy": None}

    speedup = round(cold_ms / max(warm_ms, 0.1), 2) if cold_ms > 0 else 1.0
    significant = cold_ms >= _WARM_KV_MIN_COLD_MS
    raw_cached = r_warm.get("cached_tokens")
    cached_n = int(raw_cached) if isinstance(raw_cached, (int, float)) and not isinstance(raw_cached, bool) and raw_cached >= 0 else None
    if cached_n is not None:
        cache_healthy = cached_n > 0
        significant = True
    else:
        cache_healthy = (speedup >= _WARM_KV_MIN_SPEEDUP) if significant else True
    return {
        "executed": True, "prefix_bytes": len(prefix.encode("utf-8")), "cold_ms": cold_ms, "warm_ms": warm_ms,
        "speedup_ratio": speedup, "prefill_significant": significant, "cached_tokens": cached_n,
        "cache_healthy": cache_healthy,
        "saw_thinking": bool(r_cold.get("saw_thinking") or r_warm.get("saw_thinking")),
    }


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    na, nb = math.sqrt(sum(x * x for x in a)), math.sqrt(sum(y * y for y in b))
    return round(sum(x * y for x, y in zip(a, b)) / (na * nb), 4) if (na > 0 and nb > 0) else 0.0


def run_embeddings_probe(
    embed_url: str, *, embed_model: str | None = None, http_fn: Callable[..., dict[str, Any]] | None = None,
    gpu_probe_fn: Callable[..., list[dict[str, Any]]] | None = None, select_gpu_fn: Callable[..., dict[str, Any] | None] | None = None,
) -> dict[str, Any]:
    """Probe an optional OpenAI-compatible loopback /v1/embeddings endpoint (0 Homunculus coupling)."""
    eff_http = http_fn or http_json
    base = embed_url.strip().rstrip("/")
    endpoint = base if base.endswith("/embeddings") else (f"{base}/embeddings" if base.endswith("/v1") else f"{base}/v1/embeddings")
    try:
        validate_loopback_url(endpoint)
    except Exception as exc:  # noqa: BLE001
        return {"executed": False, "ok": False, "embed_url": endpoint, "error": str(exc)[:180]}

    model_id = (embed_model or "").strip()
    if not model_id:
        with contextlib.suppress(Exception):
            data = (eff_http(endpoint.rsplit("/embeddings", 1)[0] + "/models", None, timeout_s=3.0)).get("data") or []
            if isinstance(data, list) and data and isinstance(data[0], dict):
                model_id = str(data[0].get("id") or "")
    model_id = model_id or "nomic-embed-text"

    is_nomic = "nomic" in model_id.lower()
    doc_pfx, qry_pfx = ("search_document: ", "search_query: ") if is_nomic else ("", "")
    inputs = [
        f"{doc_pfx}Apprentice enforces loopback-only HTTP endpoints via ProxyHandler and blocks non-loopback redirects.",
        f"{doc_pfx}Apprentice uses unified KV cache with --cache-ram 1024 to prevent cold prefill thrashing on Turn 2.",
        f"{doc_pfx}HTTP endpoints for public CDN caching set Cache-Control headers and follow 302 redirects across regions.",
        f"{qry_pfx}How does Apprentice block non-loopback HTTP redirects?",
    ]
    if is_nomic:
        inputs.append("How does Apprentice block non-loopback HTTP redirects?")
    expected_n = len(inputs)
    t0 = time.perf_counter()
    try:
        res = eff_http(endpoint, {"model": model_id, "input": inputs}, timeout_s=20.0)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    except (RuntimeError, ValueError, OSError) as exc:
        return {"executed": False, "ok": False, "embed_url": endpoint, "model_id": model_id, "uses_nomic_prefixes": is_nomic, "error": str(exc)[:180]}

    rows = sorted(res.get("data") or [], key=lambda item: int(item.get("index", 0))) if isinstance(res.get("data"), list) else []
    vecs = [r.get("embedding") for r in rows if isinstance(r, dict) and isinstance(r.get("embedding"), list)]
    if len(vecs) < expected_n or not vecs[0]:
        return {"executed": True, "ok": False, "embed_url": endpoint, "model_id": model_id, "uses_nomic_prefixes": is_nomic, "error": f"Expected {expected_n} vectors, got {len(vecs)}"}

    s_rel, s_other, s_neg = _cosine_similarity(vecs[3], vecs[0]), _cosine_similarity(vecs[3], vecs[1]), _cosine_similarity(vecs[3], vecs[2])
    s_bare = _cosine_similarity(vecs[4], vecs[0]) if is_nomic else None
    top1_hit, margin = s_rel > max(s_other, s_neg), round(s_rel - s_neg, 4)
    hw = _hardware_summary(gpu_probe_fn=gpu_probe_fn, select_gpu_fn=select_gpu_fn)
    return {
        "executed": True, "ok": bool(len(vecs[0]) > 0 and top1_hit and margin > 0.02),
        "embed_url": endpoint, "model_id": model_id, "uses_nomic_prefixes": is_nomic, "vector_dim": len(vecs[0]),
        "total_latency_ms": elapsed_ms, "latency_ms_per_doc": round(elapsed_ms / len(vecs), 2),
        "top1_hit": top1_hit, "top1_score": s_rel, "hard_negative_score": s_neg, "cosine_margin": margin,
        "prefix_delta": round(s_rel - s_bare, 4) if s_bare is not None else None,
        "prefix_sanity_ok": bool(s_rel >= (s_bare - 0.02)) if s_bare is not None else None,
        "co_resident_vram": {k: hw.get(k) for k in ("total_gib", "used_gib", "free_gib", "min_free_gib")},
    }


def _run_diff_critic_probe(profile: ModelProfile, eff_chat: Callable[..., dict[str, Any]]) -> dict[str, Any]:
    sys_p = 'Reply ONLY with JSON: {"has_bug": <bool>, "reason": "<short>"}. Set has_bug=false if no defect.'
    t0 = time.perf_counter()
    try:
        r_bug = eff_chat(profile, system_prompt=sys_p, user_prompt=f"Review diff:\n{_BUGGY_DIFF}", max_tokens=160, deep=False, temperature=0.0, timeout_s=35.0)
        r_cln = eff_chat(profile, system_prompt=sys_p, user_prompt=f"Review diff:\n{_CLEAN_DIFF}", max_tokens=160, deep=False, temperature=0.0, timeout_s=35.0)
    except (RuntimeError, ValueError, OSError) as exc:
        return {"id": "diff_critic", "ok": False, "bug_caught": False, "clean_ok": False, "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2), "error": str(exc)[:160]}
    ok_b, obj_b = _parse_json_object_strict(str(r_bug.get("content") or ""))
    ok_c, obj_c = _parse_json_object_strict(str(r_cln.get("content") or ""))
    bug_caught, clean_ok = bool(ok_b and obj_b and obj_b.get("has_bug") is True), bool(ok_c and obj_c and obj_c.get("has_bug") is False)
    return {"id": "diff_critic", "ok": bug_caught and clean_ok, "bug_caught": bug_caught, "clean_ok": clean_ok, "saw_thinking": bool(r_bug.get("saw_thinking") or r_cln.get("saw_thinking")), "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2)}


def _run_parallel_slot_probe(profile: ModelProfile, eff_chat: Callable[..., dict[str, Any]], workers: int) -> dict[str, Any]:
    n, t0 = max(2, min(int(workers), 3)), time.perf_counter()
    def _one(idx: int) -> tuple[bool, bool]:
        r = eff_chat(profile, system_prompt="Reply ONLY with valid JSON.", user_prompt=f'Return JSON {{"slot": {idx}, "ok": true}}.', max_tokens=48, deep=False, temperature=0.0, timeout_s=35.0, workers=n)
        return _parse_json_object_strict(str(r.get("content") or ""))[0], bool(r.get("saw_thinking"))
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=n) as ex:
            results = list(ex.map(_one, range(1, n + 1)))
    except Exception as exc:  # noqa: BLE001
        return {"id": "parallel_slots", "ok": False, "slots_tested": n, "passed_slots": 0, "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2), "error": str(exc)[:160]}
    passed = sum(1 for ok_j, _ in results if ok_j)
    return {"id": "parallel_slots", "ok": passed == n, "slots_tested": n, "passed_slots": passed, "saw_thinking": any(st for _, st in results), "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2)}


def _run_bounded_draft_probe(profile: ModelProfile, eff_chat: Callable[..., dict[str, Any]]) -> dict[str, Any]:
    t0 = time.perf_counter()
    try:
        r = eff_chat(profile, system_prompt="Reply ONLY with valid Python 3 code defining `clamp_port(port: int) -> int` clamping into [1024, 65535]. No prose.", user_prompt="Write clamp_port(port: int) -> int using pure Python.", max_tokens=180, deep=False, temperature=0.0, timeout_s=35.0)
    except (RuntimeError, ValueError, OSError) as exc:
        return {"id": "bounded_draft_smoke", "ok": False, "syntax_ok": False, "smoke_ok": False, "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2), "error": str(exc)[:160]}
    raw = str(r.get("content") or "").strip()
    code = (m.group(1) if (m := _FENCE_RE.search(raw)) else raw).strip()
    syntax_ok = smoke_ok = False
    with contextlib.suppress(SyntaxError):
        compile(code, "<draft_probe>", "exec")
        syntax_ok = "def clamp_port" in code
    if syntax_ok:
        with tempfile.TemporaryDirectory(prefix="apprentice_draft_smoke_") as td:
            (Path(td) / "draft_mod.py").write_text(code + "\n", encoding="utf-8")
            smoke = subprocess.run([sys.executable, "-B", "-c", "import draft_mod as m; assert m.clamp_port(80)==1024 and m.clamp_port(8080)==8080 and m.clamp_port(70000)==65535"], cwd=td, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=10)
            smoke_ok = smoke.returncode == 0
    return {"id": "bounded_draft_smoke", "ok": syntax_ok and smoke_ok, "syntax_ok": syntax_ok, "smoke_ok": smoke_ok, "saw_thinking": bool(r.get("saw_thinking")), "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2)}


def _run_cross_file_anchor_probe(profile: ModelProfile, eff_chat: Callable[..., dict[str, Any]], root: Path, code_path: Path, head: str) -> dict[str, Any]:
    aux_path = root / "policy_aux.py"
    aux_path.write_text(_CROSS_FILE_AUX, encoding="utf-8")
    aux_num = "\n".join(f"{i}: {ln}" for i, ln in enumerate(_CROSS_FILE_AUX.splitlines(), 1))
    t0 = time.perf_counter()
    try:
        r = eff_chat(profile, system_prompt='Reply ONLY with valid JSON: {"summary": "<1 sentence>", "items": [{"file": "<filename>", "start_line": <int>, "end_line": <int>, "quote": "<exact verbatim substring>"}]}', user_prompt=f"File: sample_router.py\n{head[:1100]}\n\nFile: policy_aux.py\n{aux_num}\n\nCite exact lines in both files defining the minimum port 1024.", max_tokens=320, deep=False, temperature=0.0, timeout_s=40.0)
    except (RuntimeError, ValueError, OSError) as exc:
        return {"id": "cross_file_anchor", "ok": False, "grounding_accuracy_pct": 0.0, "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2), "error": str(exc)[:160]}
    parsed = parse_structured_response(str(r.get("content") or ""))
    ver = verify_grounded_items(parsed.get("items") or [], source_paths=[code_path, aux_path], repo_root=root)
    v_cnt, tot = int(ver.get("verified_count") or 0), len(ver.get("items") or [])
    g_acc = round((v_cnt / tot) * 100.0, 2) if tot > 0 else 0.0
    files_cited = sorted({str(i.get("file") or "") for i in (ver.get("items") or []) if i.get("verified")})
    return {"id": "cross_file_anchor", "ok": bool(parsed.get("parsed_json") and v_cnt >= 2 and len(files_cited) >= 2 and g_acc >= 80.0), "grounding_accuracy_pct": g_acc, "verified_files": files_cited, "saw_thinking": bool(r.get("saw_thinking")), "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2)}


def run_gpu_micro_probe(
    profile: ModelProfile, *, chat_fn: Callable[..., dict[str, Any]] | None = None,
    sse_fn: Callable[[ModelProfile], dict[str, Any]] | None = None, run_tier_probes: bool = True,
) -> dict[str, Any]:
    """Run compact deterministic local-GPU grounding, JSON, SSE TTFT, Warm-KV & tier-aware probes."""
    eff_chat = chat_fn or chat_completion
    code_text = _build_synthetic_code()
    numbered_head = "\n".join(f"{i}: {ln}" for i, ln in enumerate(code_text.splitlines()[:50], 1))
    raw_bytes = len(code_text.encode("utf-8"))
    probes: list[dict[str, Any]] = []
    tier_probes: list[dict[str, Any]] = []
    sse_probe = probe_sse_ttft(profile, sse_fn=sse_fn) if (sse_fn is not None or chat_fn is None) else {"supported": False, "ttft_ms": None, "reason": "skipped_mock_chat"}
    warm_kv = probe_warm_kv_prefix(profile, chat_fn=eff_chat)
    saw_thinking = bool(warm_kv.get("saw_thinking") or sse_probe.get("saw_thinking"))

    with tempfile.TemporaryDirectory(prefix="apprentice_gpu_probe_") as td:
        root = Path(td)
        code_path = root / "sample_router.py"
        code_path.write_text(code_text, encoding="utf-8")

        t0 = time.perf_counter()
        try:
            r1 = eff_chat(
                profile,
                system_prompt='Reply ONLY with valid JSON: {"summary": "<1 sentence>", "items": [{"file": "sample_router.py", "start_line": <int>, "end_line": <int>, "quote": "<exact verbatim substring>", "finding": "<short note>"}]}',
                user_prompt=f"File: sample_router.py\n{numbered_head}\n\nTask: Identify exact lines where clamp_timeout enforces MIN_TIMEOUT_S/MAX_TIMEOUT_S and where validate_endpoint rejects non-loopback hosts.",
                max_tokens=512, deep=False, temperature=0.0, timeout_s=45.0,
            )
            p1_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            saw_thinking = saw_thinking or bool(r1.get("saw_thinking"))
            parsed = parse_structured_response(str(r1.get("content") or ""))
            p1_json_ok = bool(parsed.get("parsed_json"))
            ver = verify_grounded_items(parsed.get("items") or [], source_paths=[code_path], repo_root=root)
            v_cnt, tot_cnt = int(ver.get("verified_count") or 0), len(ver.get("items") or [])
            g_acc = round((v_cnt / tot_cnt) * 100.0, 2) if tot_cnt > 0 else 0.0
            blob = (str(parsed.get("summary") or "") + " " + json.dumps(ver.get("items") or [])).lower()
            p1_rub = round((sum(1 for t in ("clamp_timeout", "validate_endpoint", "max_timeout_s", "loopback") if t in blob) / 4.0) * 100.0, 2)
            p1_wire = _wire_bytes({"summary": parsed.get("summary", ""), "items": [i for i in (ver.get("items") or []) if i.get("verified")]})
            probes.append({"id": "grounding_anchor", "ok": p1_json_ok and v_cnt > 0 and g_acc >= 90.0, "json_valid": p1_json_ok, "grounding_verified": v_cnt, "grounding_total": tot_cnt, "grounding_accuracy_pct": g_acc, "rubric_accuracy_pct": p1_rub, "raw_bytes": raw_bytes, "wire_bytes": p1_wire, "wire_shrinkage_pct": _shrink_pct(raw_bytes, p1_wire), "latency_ms": p1_ms})
        except (RuntimeError, ValueError, OSError) as exc:
            probes.append({"id": "grounding_anchor", "ok": False, "json_valid": False, "grounding_verified": 0, "grounding_total": 0, "grounding_accuracy_pct": 0.0, "rubric_accuracy_pct": 0.0, "raw_bytes": raw_bytes, "wire_bytes": 0, "wire_shrinkage_pct": 0.0, "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2), "error": str(exc)[:200]})

        t1 = time.perf_counter()
        try:
            r2 = eff_chat(profile, system_prompt='Reply ONLY with compact JSON: {"max_retries": <int>, "default_timeout_s": <number>, "loopback_only": <bool>}.', user_prompt=f"Extract configured constants from sample_router.py:\n{numbered_head[:900]}\nReturn JSON only.", max_tokens=128, deep=False, temperature=0.0, timeout_s=30.0)
            p2_ms = round((time.perf_counter() - t1) * 1000.0, 2)
            saw_thinking = saw_thinking or bool(r2.get("saw_thinking"))
            p2_ok, obj = _parse_json_object_strict(str(r2.get("content") or ""))
            matched = 0
            if p2_ok and obj is not None:
                matched += int(obj.get("max_retries") == 3 and not isinstance(obj.get("max_retries"), bool))
                dt_v = obj.get("default_timeout_s")
                matched += int(isinstance(dt_v, (int, float)) and not isinstance(dt_v, bool) and abs(float(dt_v) - 15.0) < 1e-6)
                matched += int(obj.get("loopback_only") is True)
            probes.append({"id": "json_adherence", "ok": p2_ok and matched == 3, "json_valid": p2_ok, "exact_fields_matched": matched, "exact_fields_total": 3, "adherence_pct": round((matched / 3.0) * 100.0, 2), "latency_ms": p2_ms})
        except (RuntimeError, ValueError, OSError) as exc:
            probes.append({"id": "json_adherence", "ok": False, "json_valid": False, "exact_fields_matched": 0, "exact_fields_total": 3, "adherence_pct": 0.0, "latency_ms": round((time.perf_counter() - t1) * 1000.0, 2), "error": str(exc)[:200]})

        tier = str(profile.tier or "S").upper()
        if run_tier_probes:
            slots = int(profile.effective_slots or profile.max_slots or 1)
            if tier == "S":
                tier_probes.append(_run_diff_critic_probe(profile, eff_chat))
            elif tier == "M":
                if slots >= 2:
                    tier_probes.append(_run_parallel_slot_probe(profile, eff_chat, 2))
                tier_probes.extend([_run_diff_critic_probe(profile, eff_chat), _run_bounded_draft_probe(profile, eff_chat)])
            elif tier == "L":
                if slots >= 2:
                    tier_probes.append(_run_parallel_slot_probe(profile, eff_chat, min(slots, 3)))
                tier_probes.extend([_run_diff_critic_probe(profile, eff_chat), _run_cross_file_anchor_probe(profile, eff_chat, root, code_path, numbered_head), _run_bounded_draft_probe(profile, eff_chat)])
            saw_thinking = saw_thinking or any(bool(tp.get("saw_thinking")) for tp in tier_probes)

    p1, p2 = probes[0], probes[1]
    core_ms = round(sum(float(p.get("latency_ms") or 0.0) for p in probes), 2)
    tier_ms = round(sum(float(p.get("latency_ms") or 0.0) for p in tier_probes), 2)
    return {
        "executed": True, "passed": all(bool(p.get("ok")) for p in probes),
        "tier_probes_passed": all(bool(p.get("ok")) for p in tier_probes) if tier_probes else True,
        "grounding_accuracy_pct": float(p1.get("grounding_accuracy_pct") or 0.0),
        "json_validity_pct": round(100.0 * sum(1 for p in probes if p.get("json_valid")) / len(probes), 2),
        "rubric_accuracy_pct": round((float(p1.get("rubric_accuracy_pct") or 0.0) + float(p2.get("adherence_pct") or 0.0)) / 2.0, 2),
        "wire_shrinkage_pct": float(p1.get("wire_shrinkage_pct") or 0.0),
        "total_latency_ms": core_ms, "tier_probes_latency_ms": tier_ms, "mean_latency_ms": round(core_ms / len(probes), 2),
        "saw_thinking": saw_thinking, "sse_ttft": sse_probe, "warm_kv_prefix": warm_kv, "probes": probes, "tier_probes": tier_probes,
    }


def build_tuning_advice(setup: dict[str, Any], zero_gpu: dict[str, Any], gpu_probe: dict[str, Any], embed_probe: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Build structured diagnostic-only tuning_advice[] for Apprentice's AI Setup Coach."""
    advice: list[dict[str, Any]] = []
    def _add(sev: str, sym: str, act: str, ev: dict[str, Any]) -> None:
        advice.append({"severity": sev, "symptom": sym, "recommended_action": act, "evidence": ev})

    hw = setup.get("hardware") if isinstance(setup.get("hardware"), dict) else {}
    backend = str(setup.get("backend") or "llamacpp").strip().lower()
    is_llamacpp = backend in {"llamacpp", "llama-server", "llama.cpp"}
    tier, vram_regime = str(setup.get("tier") or "0-GPU"), str(setup.get("vram_regime") or "0-gpu")
    tot_v, used_v, free_v = hw.get("total_gib"), hw.get("used_gib"), hw.get("free_gib")
    eff_free_v = hw.get("min_free_gib") if isinstance(hw.get("min_free_gib"), (int, float)) else free_v
    host_ram = hw.get("host_ram_gib")
    vram_telem = str(hw.get("vram_telemetry") or ("live" if isinstance(eff_free_v, (int, float)) else "none"))

    if not zero_gpu.get("passed"):
        _add("critical", "0-GPU deterministic sanity checks failed.", "Verify Apprentice installation integrity (`python3 -m unittest tests/test_setup_compare.py`).", {"zero_gpu_passed": False})
    if vram_regime == "degraded_offload":
        act_deg = (
            "Confirm `--n-gpu-layers 99`, check `f16` vs `q8_0` KV, lower `--ctx-size`, or pick a smaller quant that fits 100% in VRAM. If this card is legitimately 100% in VRAM below default speed floors, set `APPRENTICE_DEGRADED_TG_FLOOR` / `APPRENTICE_DEGRADED_PP_FLOOR`."
            if is_llamacpp
            else "Ensure full GPU offload with a quant/context that fits 100% in VRAM. If this GPU is legitimately 100% in VRAM below default speed floors, set `APPRENTICE_DEGRADED_TG_FLOOR` / `APPRENTICE_DEGRADED_PP_FLOOR`."
        )
        _add("critical", "Local backend is in degraded_offload VRAM regime.", act_deg, {"vram_regime": vram_regime, "pp_tok_s": setup.get("pp_tok_s"), "tg_tok_s": setup.get("tg_tok_s")})
    if setup.get("prefill_truncated"):
        act_trunc = (
            "Raise server `--ctx-size` so prompts are never silently truncated (minimum `16384` Tier S, `>= 24576` Tier M/L)."
            if is_llamacpp
            else "Increase your server's context window (e.g. Ollama `num_ctx` / LM Studio context length) so prompts are never silently truncated."
        )
        _add("critical", "Local server silently truncated the calibration prompt.", act_trunc, {"prefill_truncated": True, "context_length": setup.get("context_length")})
    if setup.get("vram_warning"):
        _add("warn", str(setup["vram_warning"]), "Pin the discrete GPU (`--list-devices` / `VK_DRIVER_FILES` / `CUDA_VISIBLE_DEVICES`) or select a smaller quant.", {"vram_warning": setup["vram_warning"], "used_gib": used_v, "total_gib": tot_v})
    if gpu_probe.get("executed") and str(setup.get("context_source") or "") == "fallback_8192":
        _add("warn", "Server did not report active context length (fell back to 8192, which can demote models to Tier S).", "Configure context length on the server or set `APPRENTICE_CTX` to match your server's real context window.", {"context_source": "fallback_8192", "context_length": setup.get("context_length"), "tier": tier})
    if tier == "S" and isinstance(tot_v, (int, float)) and tot_v <= 9.0 and isinstance(used_v, (int, float)) and used_v > _TIER_S_VRAM_SOFT_GIB:
        act_s = "Use a 4B-8B Q4_K_M model at `--ctx-size 16384 --parallel 1 --flash-attn on` to keep headroom safe." if is_llamacpp else "Use a 4B-8B Q4_K_M model at 16K context with 1 slot to keep headroom safe on an 8 GiB GPU."
        _add("warn", f"Tier S VRAM usage ({used_v:.2f} GiB) exceeds {_TIER_S_VRAM_SOFT_GIB} GiB soft target on an 8 GiB card.", act_s, {"used_gib": used_v, "total_gib": tot_v, "soft_target_gib": _TIER_S_VRAM_SOFT_GIB})
    elif gpu_probe.get("executed") and isinstance(eff_free_v, (int, float)) and eff_free_v < _MIN_FREE_VRAM_SOFT_GIB:
        act_free = "Keep `--flash-attn on`, avoid `-ub 2048`, and trim `--ctx-size` or quant to keep >= 2.5-3.0 GiB free under multi-slot bursts." if is_llamacpp else "Trim context length or choose a smaller quant to keep >= 2.5 GiB free VRAM under bursts."
        _add("warn", f"Low free VRAM headroom ({eff_free_v:.2f} GiB free).", act_free, {"free_gib": eff_free_v, "total_gib": tot_v, "gpu_count": hw.get("gpu_count")})
    elif gpu_probe.get("executed") and vram_telem == "static_total_only":
        usable_v = hw.get("usable_vram_gib")
        sym_st = f"Live VRAM usage is unavailable on this OS/driver (static total {tot_v} GiB" + (f", ~{usable_v} GiB usable unified GPU ceiling" if isinstance(usable_v, (int, float)) else "") + ")."
        _add("info", sym_st, "Rely on calibrated `pp_tok_s`/`tg_tok_s`, `vram_regime`, and probe pass gates to verify 100%-VRAM fit.", {"vram_telemetry": vram_telem, "total_gib": tot_v, "usable_vram_gib": usable_v})

    max_s, eff_s = int(setup.get("max_slots") or 0), int(setup.get("effective_slots") or 0)
    if gpu_probe.get("executed") and max_s >= 2 and eff_s < max_s:
        act_sl = "Raise `--ctx-size >= 24576` (32768-49152 recommended) with `--parallel 2 --kv-unified` so each slot has >= 12,288 ctx." if is_llamacpp else "Raise server context >= 24576 (32768-49152 recommended) so each parallel slot has >= 12,288 ctx."
        _add("warn", f"Effective slots ({eff_s}) stepped down below server slots ({max_s}).", act_sl, {"max_slots": max_s, "effective_slots": eff_s, "context_length": setup.get("context_length")})

    if gpu_probe.get("executed"):
        if gpu_probe.get("saw_thinking"):
            act_th = "Enable `--jinja` on llama-server and confirm `reasoning_effort: \"none\"` is honored." if is_llamacpp else "Disable thinking/reasoning mode in your local server settings (LM Studio/Ollama/OpenAI-compat) for standard non-deep calls."
            _add("critical", "Reasoning/thinking tokens leaked during standard non-deep probes.", act_th, {"saw_thinking": True})
        if float(gpu_probe.get("grounding_accuracy_pct") or 0.0) < 90.0 or float(gpu_probe.get("json_validity_pct") or 0.0) < 100.0:
            _add("critical", "Core GPU grounding (<90%) or strict JSON adherence (<100%) fell below target.", "Verify temperature/sampling defaults, disable thinking leak, or test a stronger instruction-following model/quant.", {"grounding_accuracy_pct": gpu_probe.get("grounding_accuracy_pct"), "json_validity_pct": gpu_probe.get("json_validity_pct")})
        wkv = gpu_probe.get("warm_kv_prefix") if isinstance(gpu_probe.get("warm_kv_prefix"), dict) else {}
        if wkv.get("executed") and wkv.get("prefill_significant") and wkv.get("cache_healthy") is False:
            ram_rec = "512..1024" if (isinstance(host_ram, (int, float)) and host_ram < 20.0) else "512..4096"
            act_kv = f"Avoid `--cache-ram 0` (disables `--cache-idle-slots`); set host-RAM-tiered `--cache-ram {ram_rec}` with `--kv-unified`." if is_llamacpp else "Enable prompt/KV prefix caching in your local server settings so repeated Turn-2 context is reused."
            _add("warn", f"Cold-vs-Warm Turn-2 KV reuse was flat ({wkv.get('speedup_ratio')}x speedup).", act_kv, {"cold_ms": wkv.get("cold_ms"), "warm_ms": wkv.get("warm_ms"), "speedup_ratio": wkv.get("speedup_ratio"), "cached_tokens": wkv.get("cached_tokens"), "host_ram_gib": host_ram})
        for tp in gpu_probe.get("tier_probes") or []:
            if not tp.get("ok"):
                _add("critical", f"Tier-{tier} micro-probe `{tp.get('id')}` did not pass.", "Review model capability for this tier or compare an alternate quant/model using `apprentice compare-models --compare A.json B.json`.", {"probe_id": tp.get("id"), "details": {k: v for k, v in tp.items() if k != "saw_thinking"}})

    if isinstance(embed_probe, dict) and embed_probe.get("executed") is not None:
        if not embed_probe.get("ok"):
            act_em = "Verify the embeddings server is healthy, supports Nomic `search_document:`/`search_query:` prefixes, and serves loopback `/v1/embeddings`." if embed_probe.get("uses_nomic_prefixes", True) else "Verify the embeddings server is healthy, loaded, and serves OpenAI-compatible loopback `/v1/embeddings`."
            _add("warn", "Optional /v1/embeddings endpoint check did not pass.", act_em, {"embed_url": embed_probe.get("embed_url"), "error": embed_probe.get("error"), "cosine_margin": embed_probe.get("cosine_margin")})
        co_v = embed_probe.get("co_resident_vram") or {}
        co_free = co_v.get("min_free_gib") if isinstance(co_v.get("min_free_gib"), (int, float)) else co_v.get("free_gib")
        if gpu_probe.get("executed") and isinstance(co_free, (int, float)) and co_free < 2.0:
            _add("warn", f"Tight co-resident VRAM headroom ({co_free:.2f} GiB free) with both LLM and embeddings active.", "Pin embeddings to CPU/iGPU or reduce LLM context/quant so dual-service load keeps >= 2.0 GiB free.", {"co_resident_free_gib": co_free})

    if not advice:
        b_state = str(setup.get("backend_state") or "")
        g_cnt = int(hw.get("gpu_count") or 0)
        if not gpu_probe.get("executed") and b_state in {"OFFLINE", "UNLOADED"} and g_cnt >= 1:
            tot_lbl = f" ({tot_v:.2f} GiB on active GPU)" if isinstance(tot_v, (int, float)) else ""
            _add(
                "info",
                f"0-GPU passed; local backend is {b_state} while {g_cnt} GPU(s) were detected{tot_lbl}.",
                "0-GPU tools are ready now. Start a local loopback GPU server and re-run `apprentice compare-models --probe` to verify Hybrid GPU mode.",
                {"backend_state": b_state, "gpu_count": g_cnt, "total_gib": tot_v},
            )
        else:
            _add("info", "Setup and probes passed with healthy headroom.", "Baseline is ready. For deeper multi-vector / stress / D2D benchmarking, optionally use the standalone Alchemical-Benchmarks repository.", {"tier": tier, "vram_regime": vram_regime})
    return advice


def evaluate_setup_readiness(
    setup: dict[str, Any], zero_gpu: dict[str, Any], gpu_probe: dict[str, Any], advice: list[dict[str, Any]], *, allow_broken: bool = False,
) -> tuple[str, str, list[str], bool]:
    """Classify setup into ready | ready_with_warnings | blocked (or overridden with allow_broken=True)."""
    blockers: list[str] = []
    if not zero_gpu.get("passed"):
        blockers.append("0-GPU deterministic sanity checks failed.")
    if str(setup.get("vram_regime") or "") == "degraded_offload":
        blockers.append("Local backend is in degraded_offload VRAM regime.")
    if setup.get("prefill_truncated"):
        blockers.append("Local server silently truncated the calibration prompt.")
    if gpu_probe.get("executed"):
        if float(gpu_probe.get("grounding_accuracy_pct") or 0.0) < 90.0 or float(gpu_probe.get("json_validity_pct") or 0.0) < 100.0:
            blockers.append(f"Core GPU grounding ({gpu_probe.get('grounding_accuracy_pct')}%) or JSON validity ({gpu_probe.get('json_validity_pct')}%) fell below target (>=90% / 100%).")
        if gpu_probe.get("saw_thinking"):
            blockers.append("Reasoning/thinking tokens leaked during standard non-deep probes.")
        if gpu_probe.get("tier_probes_passed") is False:
            failed_ids = [str(tp.get("id")) for tp in (gpu_probe.get("tier_probes") or []) if not tp.get("ok")]
            blockers.append(f"Active-tier micro-probe(s) failed: {', '.join(failed_ids) or 'unknown'}.")

    if blockers:
        if allow_broken:
            return "ok", "overridden", blockers, True
        return "blocked", "blocked", blockers, False
    has_warn = any(str(a.get("severity") or "") == "warn" for a in advice)
    return "ok", ("ready_with_warnings" if has_warn else "ready"), [], False


def run_setup_probe(
    *, api_url: str | None = None, gpu_policy: str = "auto", calibrate: bool = True, allow_broken: bool = False, label: str = "",
    out_path: str | None = None, embed_url: str | None = None, embed_model: str | None = None,
    discover_fn: Callable[..., ModelProfile] | None = None, calibrate_fn: Callable[[ModelProfile], dict[str, Any]] | None = None,
    chat_fn: Callable[..., dict[str, Any]] | None = None, sse_fn: Callable[[ModelProfile], dict[str, Any]] | None = None,
    embed_http_fn: Callable[..., dict[str, Any]] | None = None,
    gpu_probe_fn: Callable[..., list[dict[str, Any]]] | None = None, select_gpu_fn: Callable[..., dict[str, Any] | None] | None = None,
    host_ram_fn: Callable[[], float | None] | None = None,
) -> dict[str, Any]:
    """Validate local setup and run deterministic 0-GPU + optional GPU/embeddings micro-probes."""
    pol = (gpu_policy or "auto").strip().lower()
    if pol not in GPU_POLICIES:
        return {"schema_version": PROBE_SCHEMA_VERSION, "status": "error", "reason": f"Invalid gpu_policy '{gpu_policy}'. Expected one of: {', '.join(GPU_POLICIES)}."}

    t_start, zero_gpu = time.perf_counter(), run_zero_gpu_sanity()
    ts_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    if pol == "off":
        hw = _hardware_summary(gpu_probe_fn=gpu_probe_fn, select_gpu_fn=select_gpu_fn, host_ram_fn=host_ram_fn)
        setup = _make_setup_dict(ok=True, backend_state="SKIPPED_0GPU", backend="0-gpu", api_url="", model_id="0-gpu-python", tier="0-GPU", hardware=hw, context_source="none")
        gpu_probe: dict[str, Any] = {"executed": False, "skipped_reason": "gpu_policy=off"}
        mode = "0-gpu"
    else:
        setup, prof = validate_local_setup(api_url=api_url, calibrate=calibrate, discover_fn=discover_fn, calibrate_fn=calibrate_fn, gpu_probe_fn=gpu_probe_fn, select_gpu_fn=select_gpu_fn, host_ram_fn=host_ram_fn)
        if not setup.get("ok") or prof is None:
            return {"schema_version": PROBE_SCHEMA_VERSION, "apprentice_version": __version__, "timestamp_utc": ts_utc, "status": "error", "reason": str(setup.get("error") or "Local backend setup validation failed."), "setup": setup, "zero_gpu_sanity": zero_gpu}
        if prof.state == "ONLINE_READY":
            if pol == "require" and str(prof.vram_regime or "") == "degraded_offload" and not allow_broken:
                return {"schema_version": PROBE_SCHEMA_VERSION, "apprentice_version": __version__, "timestamp_utc": ts_utc, "status": "unavailable", "reason": "gpu_policy=require failed: backend is in degraded_offload VRAM regime.", "setup": setup, "zero_gpu_sanity": zero_gpu}
            gpu_probe = run_gpu_micro_probe(prof, chat_fn=chat_fn, sse_fn=sse_fn)
            setup.update({"pp_tok_s": round(float(prof.pp_tok_s or 0.0), 2), "tg_tok_s": round(float(prof.tg_tok_s or 0.0), 2), "vram_regime": str(prof.vram_regime or "full_vram"), "samples": int(prof.samples or 0), "effective_slots": int(prof.effective_slots or prof.max_slots or 1)})
            mode = "local-gpu"
        elif pol == "require":
            return {"schema_version": PROBE_SCHEMA_VERSION, "apprentice_version": __version__, "timestamp_utc": ts_utc, "status": "unavailable", "reason": f"gpu_policy=require failed: backend state is {prof.state}.", "setup": setup, "zero_gpu_sanity": zero_gpu}
        else:
            gpu_probe = {"executed": False, "skipped_reason": f"backend_{prof.state.lower()}"}
            mode = "0-gpu-fallback"

    eff_embed_url = (embed_url if embed_url is not None else os.environ.get("APPRENTICE_EMBED_URL", "")).strip()
    embed_probe = run_embeddings_probe(eff_embed_url, embed_model=embed_model, http_fn=embed_http_fn, gpu_probe_fn=gpu_probe_fn, select_gpu_fn=select_gpu_fn) if eff_embed_url else {"executed": False, "skipped_reason": "not_configured"}

    advice = build_tuning_advice(setup, zero_gpu, gpu_probe, embed_probe if eff_embed_url else None)
    status, setup_verdict, blockers, overridden = evaluate_setup_readiness(setup, zero_gpu, gpu_probe, advice, allow_broken=allow_broken)

    gpu_exec = bool(gpu_probe.get("executed"))
    sse_ttft = (gpu_probe.get("sse_ttft") or {}).get("ttft_ms") if gpu_exec else None
    warm_kv_ratio = (gpu_probe.get("warm_kv_prefix") or {}).get("speedup_ratio") if gpu_exec else None
    hw = setup.get("hardware") if isinstance(setup.get("hardware"), dict) else {}
    report: dict[str, Any] = {
        "schema_version": PROBE_SCHEMA_VERSION, "apprentice_version": __version__, "timestamp_utc": ts_utc,
        "label": (label or "").strip() or str(setup.get("model_id") or mode), "status": status, "setup_verdict": setup_verdict,
        "overridden_by_user": overridden, "blockers": blockers, "mode": mode,
        "elapsed_s": round(time.perf_counter() - t_start, 2), "setup": setup, "zero_gpu_sanity": zero_gpu,
        "gpu_probe": gpu_probe, "embeddings_probe": embed_probe,
        "tuning_advice": advice,
        "summary_metrics": {
            "pp_tok_s": float(setup.get("pp_tok_s") or 0.0), "tg_tok_s": float(setup.get("tg_tok_s") or 0.0),
            "ttft_ms": float(sse_ttft) if sse_ttft is not None else None, "warm_kv_speedup": float(warm_kv_ratio) if warm_kv_ratio is not None else None,
            "vram_used_gib": hw.get("used_gib"), "vram_free_gib": hw.get("free_gib"),
            **({"vram_min_free_gib": hw.get("min_free_gib")} if int(hw.get("gpu_count") or 0) > 1 else {}),
            "grounding_accuracy_pct": float(gpu_probe["grounding_accuracy_pct"]) if gpu_exec else None,
            "json_validity_pct": float(gpu_probe["json_validity_pct"]) if gpu_exec else None,
            "tier_probes_passed": bool(gpu_probe.get("tier_probes_passed")) if gpu_exec else None,
            "saw_thinking": bool(gpu_probe.get("saw_thinking")) if gpu_exec else None,
            "wire_shrinkage_pct": float(zero_gpu["wire_shrinkage_pct"]),
            "gpu_wire_shrinkage_pct": float(gpu_probe["wire_shrinkage_pct"]) if gpu_exec else None,
            "probe_latency_ms": float(gpu_probe["total_latency_ms"]) if gpu_exec else float(zero_gpu["total_elapsed_ms"]),
            "zero_gpu_latency_ms": float(zero_gpu["total_elapsed_ms"]), "vram_regime": str(setup.get("vram_regime") or "0-gpu"),
            "tier": str(setup.get("tier") or "0-GPU"), "context_length": int(setup.get("context_length") or 0),
            "embed_latency_ms_per_doc": embed_probe.get("latency_ms_per_doc") if embed_probe.get("executed") else None,
            "embed_cosine_margin": embed_probe.get("cosine_margin") if embed_probe.get("executed") else None,
        },
    }
    if status == "blocked":
        report["reason"] = f"Setup blocked by {len(blockers)} known-broken check(s). Fix blockers or re-run with `--allow-broken` to override explicitly."
    if out_path:
        wrote_ok, write_err = write_cli_output(out_path, json.dumps(redact_payload(report), indent=2) + "\n")
        if not wrote_ok:
            return {**report, "status": "error", "reason": write_err or f"Failed to write probe report to '{out_path}'."}
        report["saved_to"] = str(Path(out_path))
    return report


def _extract_probe_metrics(report: dict[str, Any]) -> dict[str, Any]:
    sm = report.get("summary_metrics") if isinstance(report.get("summary_metrics"), dict) else {}
    setup = report.get("setup") if isinstance(report.get("setup"), dict) else {}
    hw = setup.get("hardware") if isinstance(setup.get("hardware"), dict) else {}
    zgpu = report.get("zero_gpu_sanity") if isinstance(report.get("zero_gpu_sanity"), dict) else {}
    gprobe = report.get("gpu_probe") if isinstance(report.get("gpu_probe"), dict) else {}
    eprobe = report.get("embeddings_probe") if isinstance(report.get("embeddings_probe"), dict) else {}
    gpu_exec = bool(gprobe.get("executed")) or (sm.get("grounding_accuracy_pct") is not None)
    _f = lambda p, fb=None: float(p) if p is not None else (float(fb) if fb is not None else None)
    _b = lambda p, fb=None: bool(p) if isinstance(p, bool) else (bool(fb) if isinstance(fb, bool) else None)
    return {
        "label": str(report.get("label") or setup.get("model_id") or "unknown"),
        "model_id": str(setup.get("model_id") or report.get("label") or "unknown"),
        "backend": str(setup.get("backend") or "unknown"), "tier": str(sm.get("tier") or setup.get("tier") or "0-GPU"),
        "context_length": int(sm.get("context_length") if sm.get("context_length") is not None else (setup.get("context_length") or 0)),
        "vram_regime": str(sm.get("vram_regime") or setup.get("vram_regime") or "0-gpu"), "gpu_executed": gpu_exec,
        "pp_tok_s": float(_f(sm.get("pp_tok_s"), setup.get("pp_tok_s")) or 0.0),
        "tg_tok_s": float(_f(sm.get("tg_tok_s"), setup.get("tg_tok_s")) or 0.0),
        "ttft_ms": _f(sm.get("ttft_ms"), (gprobe.get("sse_ttft") or {}).get("ttft_ms")),
        "warm_kv_speedup": _f(sm.get("warm_kv_speedup"), (gprobe.get("warm_kv_prefix") or {}).get("speedup_ratio")),
        "vram_used_gib": _f(sm.get("vram_used_gib"), hw.get("used_gib")),
        "grounding_accuracy_pct": _f(sm.get("grounding_accuracy_pct"), gprobe.get("grounding_accuracy_pct")),
        "json_validity_pct": _f(sm.get("json_validity_pct"), gprobe.get("json_validity_pct")),
        "tier_probes_passed": _b(sm.get("tier_probes_passed"), gprobe.get("tier_probes_passed")),
        "saw_thinking": _b(sm.get("saw_thinking"), gprobe.get("saw_thinking")),
        "wire_shrinkage_pct": float(_f(sm.get("wire_shrinkage_pct"), zgpu.get("wire_shrinkage_pct")) or 0.0),
        "gpu_wire_shrinkage_pct": _f(sm.get("gpu_wire_shrinkage_pct"), gprobe.get("wire_shrinkage_pct") if gpu_exec else None),
        "probe_latency_ms": float(_f(sm.get("probe_latency_ms"), gprobe.get("total_latency_ms") if gpu_exec else zgpu.get("total_elapsed_ms")) or 0.0),
        "embed_latency_ms_per_doc": _f(sm.get("embed_latency_ms_per_doc"), eprobe.get("latency_ms_per_doc")),
        "embed_cosine_margin": _f(sm.get("embed_cosine_margin"), eprobe.get("cosine_margin")),
    }


def _numeric_delta(val_a: float | None, val_b: float | None, *, higher_is_better: bool = True, is_pct_point: bool = False, deadband_abs: float = 0.0, deadband_rel: float = 0.05) -> dict[str, Any]:
    if val_a is None or val_b is None:
        return {"a": val_a, "b": val_b, "delta": None, "delta_pct": None, "better": "n/a"}
    diff = round(val_b - val_a, 2)
    rel_pct = round(((val_b - val_a) / abs(val_a)) * 100.0, 2) if val_a != 0 else None
    denom = max(abs(val_a), abs(val_b), 1e-9)
    in_band = (abs(diff) <= deadband_abs) if is_pct_point else ((abs(diff) <= deadband_abs) or ((abs(diff) / denom) <= deadband_rel))
    better = "tie" if in_band else (("B" if diff > 0 else "A") if higher_is_better else ("B" if diff < 0 else "A"))
    out: dict[str, Any] = {"a": round(val_a, 2), "b": round(val_b, 2), "delta": diff, "delta_pct": rel_pct, "better": better}
    if not higher_is_better and val_a > 0 and val_b > 0:
        out["speedup_ratio"] = round(val_a / val_b, 2)
    return out


def compare_probe_reports(report_a: dict[str, Any], report_b: dict[str, Any], *, label_a: str | None = None, label_b: str | None = None) -> dict[str, Any]:
    """Compare two local-model setup probe JSON reports side-by-side."""
    if not isinstance(report_a, dict) or not isinstance(report_b, dict):
        return {"schema_version": COMPARE_SCHEMA_VERSION, "status": "error", "reason": "Both probe reports must be JSON objects."}
    for name, rpt in (("run_a", report_a), ("run_b", report_b)):
        if "summary_metrics" not in rpt and "setup" not in rpt:
            return {"schema_version": COMPARE_SCHEMA_VERSION, "status": "error", "reason": f"{name} is not a valid setup_compare probe report (missing summary_metrics/setup)."}

    ma, mb = _extract_probe_metrics(report_a), _extract_probe_metrics(report_b)
    name_a, name_b = (label_a or "").strip() or ma["label"], (label_b or "").strip() or mb["label"]
    both_gpu = bool(ma["gpu_executed"] and mb["gpu_executed"])
    ra_vram, rb_vram = _VRAM_RANK.get(ma["vram_regime"], 0), _VRAM_RANK.get(mb["vram_regime"], 0)
    ctx_a, ctx_b = ma["context_length"], mb["context_length"]
    deltas: dict[str, Any] = {
        "pp_tok_s": _numeric_delta(ma["pp_tok_s"], mb["pp_tok_s"], higher_is_better=True),
        "tg_tok_s": _numeric_delta(ma["tg_tok_s"], mb["tg_tok_s"], higher_is_better=True),
        "ttft_ms": _numeric_delta(ma["ttft_ms"], mb["ttft_ms"], higher_is_better=False, deadband_rel=0.05),
        "warm_kv_speedup": _numeric_delta(ma["warm_kv_speedup"], mb["warm_kv_speedup"], higher_is_better=True, deadband_rel=0.05),
        "vram_used_gib": _numeric_delta(ma["vram_used_gib"], mb["vram_used_gib"], higher_is_better=False, deadband_abs=0.15),
        "grounding_accuracy_pct": _numeric_delta(ma["grounding_accuracy_pct"], mb["grounding_accuracy_pct"], is_pct_point=True, deadband_abs=0.5),
        "json_validity_pct": _numeric_delta(ma["json_validity_pct"], mb["json_validity_pct"], is_pct_point=True, deadband_abs=0.5),
        "wire_shrinkage_pct": _numeric_delta(ma["gpu_wire_shrinkage_pct"] if both_gpu else ma["wire_shrinkage_pct"], mb["gpu_wire_shrinkage_pct"] if both_gpu else mb["wire_shrinkage_pct"], is_pct_point=True, deadband_abs=0.5),
        "probe_latency_ms": _numeric_delta(ma["probe_latency_ms"], mb["probe_latency_ms"], higher_is_better=False),
        "context_length": {"a": ctx_a, "b": ctx_b, "delta": ctx_b - ctx_a, "delta_pct": round(((ctx_b - ctx_a) / abs(ctx_a)) * 100.0, 2) if ctx_a > 0 else None, "better": "tie" if ctx_a == ctx_b else ("B" if ctx_b > ctx_a else "A")},
        "vram_regime": {"a": ma["vram_regime"], "b": mb["vram_regime"], "better": "tie" if ra_vram == rb_vram else ("B" if rb_vram > ra_vram else "A")},
    }
    if ma["tier_probes_passed"] is not None or mb["tier_probes_passed"] is not None:
        ta, tb = ma["tier_probes_passed"], mb["tier_probes_passed"]
        deltas["tier_probes_passed"] = {"a": ta, "b": tb, "better": "n/a" if (ta is None or tb is None) else ("tie" if ta == tb else ("B" if tb else "A"))}
    if ma["saw_thinking"] is not None or mb["saw_thinking"] is not None:
        sa, sb = ma["saw_thinking"], mb["saw_thinking"]
        deltas["saw_thinking"] = {"a": sa, "b": sb, "better": "n/a" if (sa is None or sb is None) else ("tie" if sa == sb else ("B" if not sb else "A"))}
    if ma["embed_latency_ms_per_doc"] is not None or mb["embed_latency_ms_per_doc"] is not None:
        deltas["embed_latency_ms_per_doc"] = _numeric_delta(ma["embed_latency_ms_per_doc"], mb["embed_latency_ms_per_doc"], higher_is_better=False)
        deltas["embed_cosine_margin"] = _numeric_delta(ma["embed_cosine_margin"], mb["embed_cosine_margin"], higher_is_better=True, deadband_abs=0.01)

    weights = [
        ("grounding_accuracy_pct", 2, "grounding accuracy"), ("json_validity_pct", 2, "JSON validity"),
        ("vram_regime", 2, "VRAM regime"), ("wire_shrinkage_pct", 1, "wire shrinkage"),
        ("tg_tok_s", 1, "decode speed (tg_tok_s)"), ("pp_tok_s", 1, "prefill speed (pp_tok_s)"),
        ("ttft_ms", 1, "SSE TTFT"), ("probe_latency_ms", 1, "probe latency"),
    ]
    if "tier_probes_passed" in deltas:
        weights.append(("tier_probes_passed", 2, "tier probes"))
    if "saw_thinking" in deltas:
        weights.append(("saw_thinking", 1, "no thinking leak"))
    score_a = score_b = 0
    adv_a: list[str] = []
    adv_b: list[str] = []
    for key, wt, title in weights:
        if deltas[key]["better"] == "A":
            score_a += wt; adv_a.append(title)
        elif deltas[key]["better"] == "B":
            score_b += wt; adv_b.append(title)

    winner, winner_label = ("B", name_b) if score_b > score_a else (("A", name_a) if score_a > score_b else ("tie", "tie"))
    tradeoffs: list[str] = []
    if adv_a and adv_b:
        tradeoffs.append(f"{name_b} leads on {', '.join(adv_b)}; {name_a} leads on {', '.join(adv_a)}.")
    if ma["vram_regime"] == "degraded_offload" and mb["vram_regime"] == "full_vram":
        tradeoffs.append(f"{name_a} ran in degraded_offload while {name_b} fit in full_vram.")
    elif mb["vram_regime"] == "degraded_offload" and ma["vram_regime"] == "full_vram":
        tradeoffs.append(f"{name_b} ran in degraded_offload while {name_a} fit in full_vram.")
    if ma["gpu_executed"] != mb["gpu_executed"]:
        tradeoffs.append("One run executed local-GPU probes while the other ran in 0-GPU mode; accuracy metrics are not directly comparable.")

    summary = f"Tie ({score_a}-{score_b}) between {name_a} and {name_b} across measured setup/probe metrics." if winner == "tie" else f"{winner_label} ({winner}) wins {max(score_a, score_b)}-{min(score_a, score_b)} (leads on: {', '.join(adv_b if winner == 'B' else adv_a)})."
    return {
        "schema_version": COMPARE_SCHEMA_VERSION, "apprentice_version": __version__, "status": "ok",
        "run_a": {"label": name_a, "model_id": ma["model_id"], "backend": ma["backend"], "tier": ma["tier"], "vram_regime": ma["vram_regime"], "context_length": ctx_a},
        "run_b": {"label": name_b, "model_id": mb["model_id"], "backend": mb["backend"], "tier": mb["tier"], "vram_regime": mb["vram_regime"], "context_length": ctx_b},
        "wire_shrinkage_scope": "gpu_probe" if both_gpu else "zero_gpu_sanity", "deltas": deltas,
        "verdict": {"winner": winner, "winner_label": winner_label, "score_a": score_a, "score_b": score_b, "advantages_a": adv_a, "advantages_b": adv_b, "tradeoffs": tradeoffs, "summary": summary},
    }


def compare_probe_files(path_a: str, path_b: str, *, label_a: str | None = None, label_b: str | None = None) -> dict[str, Any]:
    """Safely load two saved probe JSON files and compare them side-by-side."""
    loaded: list[dict[str, Any]] = []
    for tag, raw_p in (("run_a", path_a), ("run_b", path_b)):
        txt, err = read_cli_text_input(raw_p, max_bytes=MAX_REPORT_READ_BYTES, label=f"Probe report ({tag})")
        if err or txt is None:
            return {"schema_version": COMPARE_SCHEMA_VERSION, "status": "error", "reason": err or f"Unreadable {tag}: {raw_p}"}
        try:
            obj = json.loads(txt)
        except json.JSONDecodeError as exc:
            return {"schema_version": COMPARE_SCHEMA_VERSION, "status": "error", "reason": f"Invalid JSON in {tag} ({raw_p}): {exc}"}
        if not isinstance(obj, dict):
            return {"schema_version": COMPARE_SCHEMA_VERSION, "status": "error", "reason": f"{tag} ({raw_p}) must be a JSON object."}
        loaded.append(obj)
    res = compare_probe_reports(loaded[0], loaded[1], label_a=label_a, label_b=label_b)
    if res.get("status") == "ok":
        res["sources"] = {"run_a": str(Path(path_a)), "run_b": str(Path(path_b))}
    return res


def _fmt_val(val: Any, suffix: str = "") -> str:
    return "n/a" if val is None else (f"{val:.2f}{suffix}" if isinstance(val, float) else f"{val}{suffix}")


def _fmt_delta(entry: dict[str, Any], suffix: str = "") -> str:
    d = entry.get("delta")
    if d is None:
        return "n/a"
    sign, pct = ("+" if d > 0 else ""), entry.get("delta_pct")
    return f"{sign}{d}{suffix} ({'+' if pct > 0 else ''}{pct:.1f}%)" if (pct is not None and suffix != "pp") else f"{sign}{d}{suffix}"


def _clean_cell(val: Any) -> str:
    return " ".join(str(val if val is not None else "").replace("\r", " ").replace("\n", " ").replace("|", "\\|").split())


def format_setup_compare_text(result: dict[str, Any]) -> str:
    """Format a setup probe or side-by-side comparison result as readable Markdown/text."""
    safe = redact_payload(result) if isinstance(result, dict) else {"status": "error", "reason": str(result)}
    status = str(safe.get("status") or "error")
    if status in {"error", "unavailable"}:
        return f"Apprentice compare-models [{status}]: {safe.get('reason') or safe.get('error') or 'failed'}"

    if safe.get("schema_version") == COMPARE_SCHEMA_VERSION and isinstance(safe.get("deltas"), dict):
        ra, rb, dl, vd = safe.get("run_a") or {}, safe.get("run_b") or {}, safe["deltas"], safe.get("verdict") or {}
        la, lb = _clean_cell(ra.get("label")), _clean_cell(rb.get("label"))
        lines = [
            f"### Apprentice Local-Model Comparison (`{la}` vs `{lb}`)", "",
            f"| Metric | Model A (`{la}`) | Model B (`{lb}`) | Delta (B - A) | Better |",
            "| :--- | ---: | ---: | ---: | :---: |",
            f"| Tier | {_clean_cell(ra.get('tier'))} | {_clean_cell(rb.get('tier'))} | — | — |",
            f"| VRAM Regime | {_clean_cell(dl['vram_regime']['a'])} | {_clean_cell(dl['vram_regime']['b'])} | — | {_clean_cell(dl['vram_regime']['better'])} |",
            f"| Context Length | {dl['context_length']['a']} | {dl['context_length']['b']} | {_fmt_delta(dl['context_length'])} | {dl['context_length']['better']} |",
            f"| Prefill (`pp_tok_s`) | {_fmt_val(dl['pp_tok_s']['a'])} | {_fmt_val(dl['pp_tok_s']['b'])} | {_fmt_delta(dl['pp_tok_s'])} | {dl['pp_tok_s']['better']} |",
            f"| Decode (`tg_tok_s`) | {_fmt_val(dl['tg_tok_s']['a'])} | {_fmt_val(dl['tg_tok_s']['b'])} | {_fmt_delta(dl['tg_tok_s'])} | {dl['tg_tok_s']['better']} |",
            f"| SSE TTFT (`ttft_ms`) | {_fmt_val(dl['ttft_ms']['a'], 'ms')} | {_fmt_val(dl['ttft_ms']['b'], 'ms')} | {_fmt_delta(dl['ttft_ms'], 'ms')} | {dl['ttft_ms']['better']} |",
            f"| Warm KV Speedup | {_fmt_val(dl['warm_kv_speedup']['a'], 'x')} | {_fmt_val(dl['warm_kv_speedup']['b'], 'x')} | {_fmt_delta(dl['warm_kv_speedup'], 'x')} | {dl['warm_kv_speedup']['better']} |",
            f"| VRAM Used (GiB) | {_fmt_val(dl['vram_used_gib']['a'])} | {_fmt_val(dl['vram_used_gib']['b'])} | {_fmt_delta(dl['vram_used_gib'], ' GiB')} | {dl['vram_used_gib']['better']} |",
            f"| Grounding Accuracy | {_fmt_val(dl['grounding_accuracy_pct']['a'], '%')} | {_fmt_val(dl['grounding_accuracy_pct']['b'], '%')} | {_fmt_delta(dl['grounding_accuracy_pct'], 'pp')} | {dl['grounding_accuracy_pct']['better']} |",
            f"| JSON Validity | {_fmt_val(dl['json_validity_pct']['a'], '%')} | {_fmt_val(dl['json_validity_pct']['b'], '%')} | {_fmt_delta(dl['json_validity_pct'], 'pp')} | {dl['json_validity_pct']['better']} |",
            f"| Wire Shrinkage | {_fmt_val(dl['wire_shrinkage_pct']['a'], '%')} | {_fmt_val(dl['wire_shrinkage_pct']['b'], '%')} | {_fmt_delta(dl['wire_shrinkage_pct'], 'pp')} | {dl['wire_shrinkage_pct']['better']} |",
            f"| Probe Latency (ms) | {_fmt_val(dl['probe_latency_ms']['a'])} | {_fmt_val(dl['probe_latency_ms']['b'])} | {_fmt_delta(dl['probe_latency_ms'], 'ms')} | {dl['probe_latency_ms']['better']} |",
        ]
        if "embed_latency_ms_per_doc" in dl:
            lines.append(f"| Embed Latency (ms/doc) | {_fmt_val(dl['embed_latency_ms_per_doc']['a'])} | {_fmt_val(dl['embed_latency_ms_per_doc']['b'])} | {_fmt_delta(dl['embed_latency_ms_per_doc'], 'ms')} | {dl['embed_latency_ms_per_doc']['better']} |")
            lines.append(f"| Embed Cosine Margin | {_fmt_val(dl['embed_cosine_margin']['a'])} | {_fmt_val(dl['embed_cosine_margin']['b'])} | {_fmt_delta(dl['embed_cosine_margin'])} | {dl['embed_cosine_margin']['better']} |")
        lines.extend(["", f"**Verdict:** {_clean_cell(vd.get('summary') or 'n/a')}"])
        lines.extend(f"- **Trade-off:** {_clean_cell(note)}" for note in (vd.get("tradeoffs") or []))
        return "\n".join(lines)

    setup, sm = safe.get("setup") or {}, safe.get("summary_metrics") or {}
    hw = setup.get("hardware") if isinstance(setup.get("hardware"), dict) else {}
    zgpu, gprobe, eprobe = safe.get("zero_gpu_sanity") or {}, safe.get("gpu_probe") or {}, safe.get("embeddings_probe") or {}
    verdict_s = _clean_cell(safe.get("setup_verdict") or status)
    if safe.get("overridden_by_user"):
        verdict_s += " (OVERRIDDEN BY USER)"
    gpu_tag_s = ""
    if hw.get("card") or hw.get("driver"):
        parts = [str(p) for p in (hw.get("card"), hw.get("driver")) if p]
        if hw.get("total_gib") is not None and hw.get("vram_telemetry") != "static_total_only":
            parts.append(f"{_fmt_val(hw.get('total_gib'), ' GiB')}")
        if parts:
            gpu_tag_s = f" [{' / '.join(parts)}]"
    vram_cell = f"{_fmt_val(sm.get('vram_used_gib'), ' GiB')} / {_fmt_val(sm.get('vram_free_gib'), ' GiB')}{gpu_tag_s}"
    if hw.get("vram_telemetry") == "static_total_only":
        vram_cell = f"static total {_fmt_val(hw.get('total_gib'), ' GiB')}" + (f" (~{_fmt_val(hw.get('usable_vram_gib'), ' GiB')} usable)" if hw.get("usable_vram_gib") is not None else "") + gpu_tag_s
    elif int(hw.get("gpu_count") or 0) > 1 and sm.get("vram_min_free_gib") is not None and sm.get("vram_min_free_gib") != sm.get("vram_free_gib"):
        vram_cell += f" (min free across {hw.get('gpu_count')} GPUs: {_fmt_val(sm.get('vram_min_free_gib'), ' GiB')})"
    lines = [
        f"### Apprentice Local Setup Probe (`{_clean_cell(safe.get('label'))}` | `{_clean_cell(safe.get('mode'))}` | status={status} | verdict={verdict_s})", "",
        "| Field | Value |", "| :--- | :--- |",
        f"| Setup Verdict | {verdict_s} |",
        f"| Backend / State | {_clean_cell(setup.get('backend'))} / {_clean_cell(setup.get('backend_state'))} |",
        f"| Model | {_clean_cell(setup.get('model_id') or 'n/a')} |",
        f"| Tier / Slots | {_clean_cell(setup.get('tier'))} (effective_slots={setup.get('effective_slots')}) |",
        f"| Context / VRAM Regime | {setup.get('context_length')} ({_clean_cell(setup.get('context_source') or 'server')}) / {_clean_cell(setup.get('vram_regime'))} |",
        f"| VRAM Used / Free | {vram_cell} |",
        f"| Speed (`pp` / `tg` tok/s) | {_fmt_val(sm.get('pp_tok_s'))} / {_fmt_val(sm.get('tg_tok_s'))} |",
        f"| SSE TTFT / Warm-KV | {_fmt_val(sm.get('ttft_ms'), 'ms')} / {_fmt_val(sm.get('warm_kv_speedup'), 'x')} |",
        f"| 0-GPU Wire Shrinkage | {_fmt_val(zgpu.get('wire_shrinkage_pct'), '%')} ({_fmt_val(zgpu.get('total_elapsed_ms'), 'ms')}, passed={zgpu.get('passed')}) |",
        f"| GPU Grounding / JSON | {_fmt_val(sm.get('grounding_accuracy_pct'), '%')} / {_fmt_val(sm.get('json_validity_pct'), '%')} |",
        f"| GPU Wire Shrinkage | {_fmt_val(sm.get('gpu_wire_shrinkage_pct'), '%')} |",
        f"| Probe Latency | {_fmt_val(sm.get('probe_latency_ms'), 'ms')} |",
    ]
    if hw.get("host_ram_gib") is not None:
        lines.append(f"| Host RAM | {_fmt_val(hw.get('host_ram_gib'), ' GiB')} |")
    if eprobe.get("executed"):
        lines.append(f"| Embeddings (`/v1/embeddings`) | dim={eprobe.get('vector_dim')} | {_fmt_val(eprobe.get('latency_ms_per_doc'), 'ms/doc')} | margin={_fmt_val(eprobe.get('cosine_margin'))} | ok={eprobe.get('ok')} |")
    if not gprobe.get("executed") and gprobe.get("skipped_reason"):
        lines.append(f"- **GPU Probe:** skipped ({_clean_cell(gprobe['skipped_reason'])})")
    for blk in safe.get("blockers") or []:
        lines.append(f"- **Blocker:** {_clean_cell(blk)}")
    if status == "blocked":
        lines.append("- **Override:** Setup refused to certify a known-broken configuration. Resolve blockers above or explicitly re-run with `--allow-broken`.")
    for adv in safe.get("tuning_advice") or []:
        lines.append(f"- **Advice [{_clean_cell(adv.get('severity')).upper()}]:** {_clean_cell(adv.get('symptom'))} -> {_clean_cell(adv.get('recommended_action'))}")
    if safe.get("saved_to"):
        lines.append(f"- **Saved Report:** `{_clean_cell(safe['saved_to'])}`")
    return "\n".join(lines)


__all__ = [
    "COMPARE_SCHEMA_VERSION", "PROBE_SCHEMA_VERSION", "build_tuning_advice",
    "compare_probe_files", "compare_probe_reports", "evaluate_setup_readiness", "format_setup_compare_text",
    "probe_sse_ttft", "probe_warm_kv_prefix", "run_embeddings_probe",
    "run_gpu_micro_probe", "run_setup_probe", "run_zero_gpu_sanity", "validate_local_setup",
]
