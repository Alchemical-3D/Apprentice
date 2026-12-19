"""Lightweight local setup validation and side-by-side local-model comparison unit.

Pure Python 3.10+ stdlib; depends ONLY on core `apprentice` modules so users can
validate local backend health/VRAM/tier/speed and compare two local models
head-to-head without installing optional developer benchmark suites.
"""
from __future__ import annotations

import json
import re
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from . import __version__
from .backends import (
    ModelProfile,
    calibrate_profile,
    chat_completion,
    discover_backend,
    probe_local_gpus,
    select_active_gpu,
)
from .cli_headless import GPU_POLICIES, read_cli_text_input, redact_payload, write_cli_output
from .extractors import build_code_outline, extract_from_file, sieve_log_text
from .grounding import parse_structured_response, verify_grounded_items

PROBE_SCHEMA_VERSION = "apprentice.setup_compare.v1"
COMPARE_SCHEMA_VERSION = "apprentice.model_comparison.v1"
MAX_REPORT_READ_BYTES = 2 * 1024 * 1024

_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)
_VRAM_RANK = {"full_vram": 2, "degraded_offload": 1, "0-gpu": 0}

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
    return {
        "ok": True,
        "host": host.strip().lower(),
        "port": int(port),
        "timeout_s": clamp_timeout(timeout_s),
        "max_retries": MAX_RETRIES,
    }
'''


def _build_synthetic_code() -> str:
    pad = [
        f"def _metric_bucket_{i:02d}(samples: list[float]) -> float:\n"
        f'    """Return bounded metric bucket {i:02d} average."""\n'
        f"    return round(sum(samples) / len(samples), 3) if samples else {float(i):.1f}\n\n"
        for i in range(1, 37)
    ]
    return _SYNTHETIC_CODE_HEADER + "\n# Deterministic padding helpers.\n" + "".join(pad)


def _build_synthetic_log() -> str:
    lines: list[str] = []
    for i in range(1, 91):
        lines.append(
            f"2026-01-01T00:00:{i % 60:02d}Z INFO  [worker-{i % 4}] "
            f"processed artifact chunk_{i:03d}.bin bytes=4096 status=ok\n"
        )
        if i == 37:
            lines.append("2026-01-01T00:00:37Z ERROR [router] TimeoutError: loopback probe exceeded clamp_timeout limit (120.0s)\n")
        if i == 74:
            lines.append("2026-01-01T00:01:14Z ERROR [validator] ValueError: non-loopback host rejected by validate_endpoint\n")
    return "".join(lines)


def _wire_bytes(obj: Any) -> int:
    return len(json.dumps(obj, separators=(",", ":"), ensure_ascii=False).encode("utf-8"))


def _shrink_pct(raw_bytes: int, wire_bytes: int) -> float:
    return round((1.0 - (wire_bytes / raw_bytes)) * 100.0, 2) if raw_bytes > 0 else 0.0


def _hardware_summary(
    *,
    gpu_probe_fn: Callable[..., list[dict[str, Any]]] | None = None,
    select_gpu_fn: Callable[..., dict[str, Any] | None] | None = None,
) -> dict[str, Any]:
    empty = {"gpu_count": 0, "driver": None, "card": None, "total_gib": None, "used_gib": None, "free_gib": None}
    probe_fn = gpu_probe_fn or probe_local_gpus
    select_fn = select_gpu_fn or select_active_gpu
    try:
        gpus = list(probe_fn() or [])
        active = select_fn(gpus) if gpus else None
    except Exception:  # noqa: BLE001 — telemetry must never abort setup validation
        return empty
    if not isinstance(active, dict):
        return {**empty, "gpu_count": len(gpus)}
    return {
        "gpu_count": len(gpus),
        "driver": active.get("driver"),
        "card": active.get("card"),
        "total_gib": active.get("total_gib"),
        "used_gib": active.get("used_gib"),
        "free_gib": active.get("free_gib"),
    }


def _make_setup_dict(
    *,
    ok: bool,
    backend_state: str,
    backend: str,
    api_url: str,
    model_id: str,
    tier: str,
    hardware: dict[str, Any],
    context_length: int = 0,
    max_slots: int = 0,
    effective_slots: int = 0,
    vram_regime: str = "0-gpu",
    pp_tok_s: float = 0.0,
    tg_tok_s: float = 0.0,
    samples: int = 0,
    is_thinking_model: bool = False,
    allow_deep: bool = False,
    calibrated: bool = False,
    error: str | None = None,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "ok": ok,
        "backend_state": backend_state,
        "backend": backend,
        "api_url": api_url,
        "model_id": model_id,
        "tier": tier,
        "context_length": int(context_length),
        "max_slots": int(max_slots),
        "effective_slots": int(effective_slots),
        "vram_regime": vram_regime,
        "pp_tok_s": round(float(pp_tok_s), 2),
        "tg_tok_s": round(float(tg_tok_s), 2),
        "samples": int(samples),
        "is_thinking_model": bool(is_thinking_model),
        "allow_deep": bool(allow_deep),
        "calibrated": bool(calibrated),
        "hardware": hardware,
    }
    if error:
        out["error"] = str(error)
    return out


def validate_local_setup(
    *,
    api_url: str | None = None,
    calibrate: bool = False,
    discover_fn: Callable[..., ModelProfile] | None = None,
    calibrate_fn: Callable[[ModelProfile], dict[str, Any]] | None = None,
    gpu_probe_fn: Callable[..., list[dict[str, Any]]] | None = None,
    select_gpu_fn: Callable[..., dict[str, Any] | None] | None = None,
) -> tuple[dict[str, Any], ModelProfile | None]:
    """Validate local backend health, hardware VRAM, tier classification, and speed."""
    hardware = _hardware_summary(gpu_probe_fn=gpu_probe_fn, select_gpu_fn=select_gpu_fn)
    eff_discover = discover_fn or discover_backend
    eff_calibrate = calibrate_fn or calibrate_profile
    try:
        prof = eff_discover(api_url=api_url)
    except (ValueError, RuntimeError, OSError) as exc:
        return (
            _make_setup_dict(
                ok=False, backend_state="ERROR", backend="unknown", api_url=str(api_url or ""),
                model_id="", tier="0-GPU", hardware=hardware, error=str(exc),
            ),
            None,
        )

    calibrated, cal_elapsed_s, cal_note = False, None, None
    if prof.state == "ONLINE_READY" and calibrate:
        try:
            cal_res = eff_calibrate(prof)
            calibrated = bool(cal_res.get("ok"))
            if isinstance(cal_res.get("elapsed_s"), (int, float)):
                cal_elapsed_s = round(float(cal_res["elapsed_s"]), 3)
            if cal_res.get("prefill_error"):
                cal_note = str(cal_res["prefill_error"])
            elif not calibrated and cal_res.get("error"):
                cal_note = str(cal_res["error"])
        except (ValueError, RuntimeError, OSError) as exc:
            cal_note = str(exc)

    online = prof.state == "ONLINE_READY"
    summary = _make_setup_dict(
        ok=True,
        backend_state=str(prof.state),
        backend=str(prof.backend),
        api_url=str(prof.api_url),
        model_id=str(prof.model_id or ""),
        tier=str(prof.tier) if online else "0-GPU",
        hardware=hardware,
        context_length=int(prof.context_length or 0),
        max_slots=int(prof.max_slots or 0),
        effective_slots=int(prof.effective_slots or prof.max_slots or 0) if online else 0,
        vram_regime=str(prof.vram_regime or "full_vram") if online else "0-gpu",
        pp_tok_s=float(prof.pp_tok_s or 0.0) if online else 0.0,
        tg_tok_s=float(prof.tg_tok_s or 0.0) if online else 0.0,
        samples=int(prof.samples or 0),
        is_thinking_model=bool(prof.is_thinking_model),
        allow_deep=bool(prof.allow_deep) if online else False,
        calibrated=calibrated,
        error=prof.error,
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
        code_path = root / "sample_router.py"
        log_path = root / "sample_build.log"
        code_path.write_text(_build_synthetic_code(), encoding="utf-8")
        log_path.write_text(_build_synthetic_log(), encoding="utf-8")
        code_raw, log_raw = code_path.stat().st_size, log_path.stat().st_size

        def _run_check(raw: int, fn: Callable[[], dict[str, Any]], expected: tuple[str, ...]) -> dict[str, Any]:
            t0 = time.perf_counter()
            res = fn()
            ms = round((time.perf_counter() - t0) * 1000.0, 2)
            wb = _wire_bytes(res)
            blob = json.dumps(res)
            return {
                "passed": all(tok in blob for tok in expected) and wb < raw,
                "raw_bytes": raw,
                "wire_bytes": wb,
                "shrink_pct": _shrink_pct(raw, wb),
                "elapsed_ms": ms,
            }

        checks = {
            "outline": _run_check(
                code_raw,
                lambda: build_code_outline(code_path, repo_root=root),
                ("clamp_timeout", "validate_endpoint", "route_request"),
            ),
            "extract": _run_check(
                code_raw,
                lambda: extract_from_file(code_path, repo_root=root, task="clamp_timeout validate_endpoint"),
                ("clamp_timeout", "validate_endpoint"),
            ),
            "sieve": _run_check(
                log_raw,
                lambda: sieve_log_text(log_path, repo_root=root),
                ("TimeoutError", "validate_endpoint"),
            ),
        }

    total_raw = sum(int(c["raw_bytes"]) for c in checks.values())
    total_wire = sum(int(c["wire_bytes"]) for c in checks.values())
    total_ms = round(sum(float(c["elapsed_ms"]) for c in checks.values()), 2)
    return {
        "passed": all(bool(c["passed"]) for c in checks.values()),
        "wire_shrinkage_pct": _shrink_pct(total_raw, total_wire),
        "total_raw_bytes": total_raw,
        "total_wire_bytes": total_wire,
        "total_elapsed_ms": total_ms,
        "checks": checks,
    }


def _parse_json_object_strict(raw_text: str) -> tuple[bool, dict[str, Any] | None]:
    txt = (raw_text or "").strip()
    m = _FENCE_RE.search(txt)
    if m:
        txt = m.group(1).strip()
    try:
        obj = json.loads(txt)
    except json.JSONDecodeError:
        return False, None
    return (True, obj) if isinstance(obj, dict) else (False, None)


def run_gpu_micro_probe(
    profile: ModelProfile,
    *,
    chat_fn: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run compact deterministic local-GPU grounding & strict-JSON micro-probes."""
    eff_chat = chat_fn or chat_completion
    code_text = _build_synthetic_code()
    numbered_head = "\n".join(f"{i}: {ln}" for i, ln in enumerate(code_text.splitlines()[:50], 1))
    raw_bytes = len(code_text.encode("utf-8"))
    probes: list[dict[str, Any]] = []
    saw_thinking = False

    with tempfile.TemporaryDirectory(prefix="apprentice_gpu_probe_") as td:
        root = Path(td)
        code_path = root / "sample_router.py"
        code_path.write_text(code_text, encoding="utf-8")

        # Probe 1: Grounded line-anchor + verbatim-quote extraction
        t0 = time.perf_counter()
        try:
            r1 = eff_chat(
                profile,
                system_prompt=(
                    'Reply ONLY with valid JSON: {"summary": "<1 sentence>", '
                    '"items": [{"file": "sample_router.py", "start_line": <int>, "end_line": <int>, '
                    '"quote": "<exact verbatim substring>", "finding": "<short note>"}]}'
                ),
                user_prompt=(
                    f"File: sample_router.py\n{numbered_head}\n\n"
                    "Task: Identify exact lines where clamp_timeout enforces MIN_TIMEOUT_S/MAX_TIMEOUT_S "
                    "and where validate_endpoint rejects non-loopback hosts."
                ),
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
            rubric_terms = ("clamp_timeout", "validate_endpoint", "max_timeout_s", "loopback")
            p1_rub = round((sum(1 for t in rubric_terms if t in blob) / len(rubric_terms)) * 100.0, 2)
            p1_wire = _wire_bytes({"summary": parsed.get("summary", ""), "items": [i for i in (ver.get("items") or []) if i.get("verified")]})
            probes.append({
                "id": "grounding_anchor", "ok": p1_json_ok and v_cnt > 0 and g_acc >= 50.0,
                "json_valid": p1_json_ok, "grounding_verified": v_cnt, "grounding_total": tot_cnt,
                "grounding_accuracy_pct": g_acc, "rubric_accuracy_pct": p1_rub,
                "raw_bytes": raw_bytes, "wire_bytes": p1_wire,
                "wire_shrinkage_pct": _shrink_pct(raw_bytes, p1_wire), "latency_ms": p1_ms,
            })
        except (RuntimeError, ValueError, OSError) as exc:
            probes.append({
                "id": "grounding_anchor", "ok": False, "json_valid": False,
                "grounding_verified": 0, "grounding_total": 0, "grounding_accuracy_pct": 0.0,
                "rubric_accuracy_pct": 0.0, "raw_bytes": raw_bytes, "wire_bytes": 0,
                "wire_shrinkage_pct": 0.0, "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "error": str(exc)[:200],
            })

        # Probe 2: Strict JSON-schema adherence on exact constants
        t1 = time.perf_counter()
        try:
            r2 = eff_chat(
                profile,
                system_prompt='Reply ONLY with compact JSON: {"max_retries": <int>, "default_timeout_s": <number>, "loopback_only": <bool>}.',
                user_prompt=f"Extract configured constants from sample_router.py:\n{numbered_head[:900]}\nReturn JSON only.",
                max_tokens=128, deep=False, temperature=0.0, timeout_s=30.0,
            )
            p2_ms = round((time.perf_counter() - t1) * 1000.0, 2)
            saw_thinking = saw_thinking or bool(r2.get("saw_thinking"))
            p2_ok, obj = _parse_json_object_strict(str(r2.get("content") or ""))
            matched = 0
            if p2_ok and obj is not None:
                if obj.get("max_retries") == 3 and not isinstance(obj.get("max_retries"), bool):
                    matched += 1
                dt_v = obj.get("default_timeout_s")
                if isinstance(dt_v, (int, float)) and not isinstance(dt_v, bool) and abs(float(dt_v) - 15.0) < 1e-6:
                    matched += 1
                if obj.get("loopback_only") is True:
                    matched += 1
            probes.append({
                "id": "json_adherence", "ok": p2_ok and matched == 3, "json_valid": p2_ok,
                "exact_fields_matched": matched, "exact_fields_total": 3,
                "adherence_pct": round((matched / 3.0) * 100.0, 2), "latency_ms": p2_ms,
            })
        except (RuntimeError, ValueError, OSError) as exc:
            probes.append({
                "id": "json_adherence", "ok": False, "json_valid": False,
                "exact_fields_matched": 0, "exact_fields_total": 3, "adherence_pct": 0.0,
                "latency_ms": round((time.perf_counter() - t1) * 1000.0, 2), "error": str(exc)[:200],
            })

    p1, p2 = probes[0], probes[1]
    total_ms = round(sum(float(p.get("latency_ms") or 0.0) for p in probes), 2)
    return {
        "executed": True,
        "passed": all(bool(p.get("ok")) for p in probes),
        "grounding_accuracy_pct": float(p1.get("grounding_accuracy_pct") or 0.0),
        "json_validity_pct": round(100.0 * sum(1 for p in probes if p.get("json_valid")) / len(probes), 2),
        "rubric_accuracy_pct": round((float(p1.get("rubric_accuracy_pct") or 0.0) + float(p2.get("adherence_pct") or 0.0)) / 2.0, 2),
        "wire_shrinkage_pct": float(p1.get("wire_shrinkage_pct") or 0.0),
        "total_latency_ms": total_ms,
        "mean_latency_ms": round(total_ms / len(probes), 2),
        "saw_thinking": saw_thinking,
        "probes": probes,
    }


def run_setup_probe(
    *,
    api_url: str | None = None,
    gpu_policy: str = "auto",
    calibrate: bool = True,
    label: str = "",
    out_path: str | None = None,
    discover_fn: Callable[..., ModelProfile] | None = None,
    calibrate_fn: Callable[[ModelProfile], dict[str, Any]] | None = None,
    chat_fn: Callable[..., dict[str, Any]] | None = None,
    gpu_probe_fn: Callable[..., list[dict[str, Any]]] | None = None,
    select_gpu_fn: Callable[..., dict[str, Any] | None] | None = None,
) -> dict[str, Any]:
    """Validate local setup and run deterministic 0-GPU + optional local-GPU micro-probe."""
    pol = (gpu_policy or "auto").strip().lower()
    if pol not in GPU_POLICIES:
        return {"schema_version": PROBE_SCHEMA_VERSION, "status": "error", "reason": f"Invalid gpu_policy '{gpu_policy}'. Expected one of: {', '.join(GPU_POLICIES)}."}

    zero_gpu = run_zero_gpu_sanity()
    ts_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    if pol == "off":
        hw = _hardware_summary(gpu_probe_fn=gpu_probe_fn, select_gpu_fn=select_gpu_fn)
        setup = _make_setup_dict(ok=True, backend_state="SKIPPED_0GPU", backend="0-gpu", api_url="", model_id="0-gpu-python", tier="0-GPU", hardware=hw)
        gpu_probe: dict[str, Any] = {"executed": False, "skipped_reason": "gpu_policy=off"}
        mode, status = "0-gpu", ("ok" if zero_gpu["passed"] else "partial")
    else:
        setup, prof = validate_local_setup(
            api_url=api_url, calibrate=calibrate, discover_fn=discover_fn,
            calibrate_fn=calibrate_fn, gpu_probe_fn=gpu_probe_fn, select_gpu_fn=select_gpu_fn,
        )
        if not setup.get("ok") or prof is None:
            return {
                "schema_version": PROBE_SCHEMA_VERSION, "apprentice_version": __version__, "timestamp_utc": ts_utc,
                "status": "error", "reason": str(setup.get("error") or "Local backend setup validation failed."),
                "setup": setup, "zero_gpu_sanity": zero_gpu,
            }
        if prof.state == "ONLINE_READY":
            if pol == "require" and str(prof.vram_regime or "") == "degraded_offload":
                return {
                    "schema_version": PROBE_SCHEMA_VERSION, "apprentice_version": __version__, "timestamp_utc": ts_utc,
                    "status": "unavailable", "reason": "gpu_policy=require failed: backend is in degraded_offload VRAM regime.",
                    "setup": setup, "zero_gpu_sanity": zero_gpu,
                }
            gpu_probe = run_gpu_micro_probe(prof, chat_fn=chat_fn)
            setup.update({
                "pp_tok_s": round(float(prof.pp_tok_s or 0.0), 2),
                "tg_tok_s": round(float(prof.tg_tok_s or 0.0), 2),
                "vram_regime": str(prof.vram_regime or "full_vram"),
                "samples": int(prof.samples or 0),
                "effective_slots": int(prof.effective_slots or prof.max_slots or 1),
            })
            mode, status = "local-gpu", ("ok" if (zero_gpu["passed"] and gpu_probe["passed"]) else "partial")
        elif pol == "require":
            return {
                "schema_version": PROBE_SCHEMA_VERSION, "apprentice_version": __version__, "timestamp_utc": ts_utc,
                "status": "unavailable", "reason": f"gpu_policy=require failed: backend state is {prof.state}.",
                "setup": setup, "zero_gpu_sanity": zero_gpu,
            }
        else:
            gpu_probe = {"executed": False, "skipped_reason": f"backend_{prof.state.lower()}"}
            mode, status = "0-gpu-fallback", ("ok" if zero_gpu["passed"] else "partial")

    gpu_exec = bool(gpu_probe.get("executed"))
    report: dict[str, Any] = {
        "schema_version": PROBE_SCHEMA_VERSION,
        "apprentice_version": __version__,
        "timestamp_utc": ts_utc,
        "label": (label or "").strip() or str(setup.get("model_id") or mode),
        "status": status,
        "mode": mode,
        "setup": setup,
        "zero_gpu_sanity": zero_gpu,
        "gpu_probe": gpu_probe,
        "summary_metrics": {
            "pp_tok_s": float(setup.get("pp_tok_s") or 0.0),
            "tg_tok_s": float(setup.get("tg_tok_s") or 0.0),
            "grounding_accuracy_pct": float(gpu_probe["grounding_accuracy_pct"]) if gpu_exec else None,
            "json_validity_pct": float(gpu_probe["json_validity_pct"]) if gpu_exec else None,
            "wire_shrinkage_pct": float(zero_gpu["wire_shrinkage_pct"]),
            "gpu_wire_shrinkage_pct": float(gpu_probe["wire_shrinkage_pct"]) if gpu_exec else None,
            "probe_latency_ms": float(gpu_probe["total_latency_ms"]) if gpu_exec else float(zero_gpu["total_elapsed_ms"]),
            "zero_gpu_latency_ms": float(zero_gpu["total_elapsed_ms"]),
            "vram_regime": str(setup.get("vram_regime") or "0-gpu"),
            "tier": str(setup.get("tier") or "0-GPU"),
            "context_length": int(setup.get("context_length") or 0),
        },
    }
    if out_path:
        wrote_ok, write_err = write_cli_output(out_path, json.dumps(redact_payload(report), indent=2) + "\n")
        if not wrote_ok:
            return {**report, "status": "error", "reason": write_err or f"Failed to write probe report to '{out_path}'."}
        report["saved_to"] = str(Path(out_path))
    return report


def _extract_probe_metrics(report: dict[str, Any]) -> dict[str, Any]:
    sm = report.get("summary_metrics") if isinstance(report.get("summary_metrics"), dict) else {}
    setup = report.get("setup") if isinstance(report.get("setup"), dict) else {}
    zgpu = report.get("zero_gpu_sanity") if isinstance(report.get("zero_gpu_sanity"), dict) else {}
    gprobe = report.get("gpu_probe") if isinstance(report.get("gpu_probe"), dict) else {}
    gpu_exec = bool(gprobe.get("executed")) or (sm.get("grounding_accuracy_pct") is not None)

    def _opt_float(primary: Any, fallback: Any = None) -> float | None:
        v = primary if primary is not None else fallback
        return float(v) if v is not None else None

    return {
        "label": str(report.get("label") or setup.get("model_id") or "unknown"),
        "model_id": str(setup.get("model_id") or report.get("label") or "unknown"),
        "backend": str(setup.get("backend") or "unknown"),
        "tier": str(sm.get("tier") or setup.get("tier") or "0-GPU"),
        "context_length": int(sm.get("context_length") if sm.get("context_length") is not None else (setup.get("context_length") or 0)),
        "vram_regime": str(sm.get("vram_regime") or setup.get("vram_regime") or "0-gpu"),
        "gpu_executed": gpu_exec,
        "pp_tok_s": float(_opt_float(sm.get("pp_tok_s"), setup.get("pp_tok_s")) or 0.0),
        "tg_tok_s": float(_opt_float(sm.get("tg_tok_s"), setup.get("tg_tok_s")) or 0.0),
        "grounding_accuracy_pct": _opt_float(sm.get("grounding_accuracy_pct"), gprobe.get("grounding_accuracy_pct")),
        "json_validity_pct": _opt_float(sm.get("json_validity_pct"), gprobe.get("json_validity_pct")),
        "wire_shrinkage_pct": float(_opt_float(sm.get("wire_shrinkage_pct"), zgpu.get("wire_shrinkage_pct")) or 0.0),
        "gpu_wire_shrinkage_pct": _opt_float(sm.get("gpu_wire_shrinkage_pct"), gprobe.get("wire_shrinkage_pct") if gpu_exec else None),
        "probe_latency_ms": float(_opt_float(sm.get("probe_latency_ms"), gprobe.get("total_latency_ms") if gpu_exec else zgpu.get("total_elapsed_ms")) or 0.0),
    }


def _numeric_delta(
    val_a: float | None,
    val_b: float | None,
    *,
    higher_is_better: bool = True,
    is_pct_point: bool = False,
    deadband_abs: float = 0.0,
    deadband_rel: float = 0.01,
) -> dict[str, Any]:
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


def compare_probe_reports(
    report_a: dict[str, Any],
    report_b: dict[str, Any],
    *,
    label_a: str | None = None,
    label_b: str | None = None,
) -> dict[str, Any]:
    """Compare two local-model setup probe JSON reports side-by-side."""
    if not isinstance(report_a, dict) or not isinstance(report_b, dict):
        return {"schema_version": COMPARE_SCHEMA_VERSION, "status": "error", "reason": "Both probe reports must be JSON objects."}
    for name, rpt in (("run_a", report_a), ("run_b", report_b)):
        if "summary_metrics" not in rpt and "setup" not in rpt:
            return {"schema_version": COMPARE_SCHEMA_VERSION, "status": "error", "reason": f"{name} is not a valid setup_compare probe report (missing summary_metrics/setup)."}

    ma, mb = _extract_probe_metrics(report_a), _extract_probe_metrics(report_b)
    name_a, name_b = (label_a or "").strip() or ma["label"], (label_b or "").strip() or mb["label"]
    both_gpu = bool(ma["gpu_executed"] and mb["gpu_executed"])
    shrink_a = ma["gpu_wire_shrinkage_pct"] if both_gpu else ma["wire_shrinkage_pct"]
    shrink_b = mb["gpu_wire_shrinkage_pct"] if both_gpu else mb["wire_shrinkage_pct"]

    ra_vram, rb_vram = _VRAM_RANK.get(ma["vram_regime"], 0), _VRAM_RANK.get(mb["vram_regime"], 0)
    ctx_a, ctx_b = ma["context_length"], mb["context_length"]
    deltas: dict[str, Any] = {
        "pp_tok_s": _numeric_delta(ma["pp_tok_s"], mb["pp_tok_s"], higher_is_better=True),
        "tg_tok_s": _numeric_delta(ma["tg_tok_s"], mb["tg_tok_s"], higher_is_better=True),
        "grounding_accuracy_pct": _numeric_delta(ma["grounding_accuracy_pct"], mb["grounding_accuracy_pct"], is_pct_point=True, deadband_abs=0.5),
        "json_validity_pct": _numeric_delta(ma["json_validity_pct"], mb["json_validity_pct"], is_pct_point=True, deadband_abs=0.5),
        "wire_shrinkage_pct": _numeric_delta(shrink_a, shrink_b, is_pct_point=True, deadband_abs=0.5),
        "probe_latency_ms": _numeric_delta(ma["probe_latency_ms"], mb["probe_latency_ms"], higher_is_better=False),
        "context_length": {
            "a": ctx_a, "b": ctx_b, "delta": ctx_b - ctx_a,
            "delta_pct": round(((ctx_b - ctx_a) / abs(ctx_a)) * 100.0, 2) if ctx_a > 0 else None,
            "better": "tie" if ctx_a == ctx_b else ("B" if ctx_b > ctx_a else "A"),
        },
        "vram_regime": {
            "a": ma["vram_regime"], "b": mb["vram_regime"],
            "better": "tie" if ra_vram == rb_vram else ("B" if rb_vram > ra_vram else "A"),
        },
    }

    weights = (
        ("grounding_accuracy_pct", 2, "grounding accuracy"),
        ("json_validity_pct", 2, "JSON validity"),
        ("vram_regime", 2, "VRAM regime"),
        ("wire_shrinkage_pct", 1, "wire shrinkage"),
        ("tg_tok_s", 1, "decode speed (tg_tok_s)"),
        ("pp_tok_s", 1, "prefill speed (pp_tok_s)"),
        ("probe_latency_ms", 1, "probe latency"),
    )
    score_a = score_b = 0
    adv_a: list[str] = []
    adv_b: list[str] = []
    for key, wt, title in weights:
        if deltas[key]["better"] == "A":
            score_a += wt
            adv_a.append(title)
        elif deltas[key]["better"] == "B":
            score_b += wt
            adv_b.append(title)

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

    summary = (
        f"Tie ({score_a}-{score_b}) between {name_a} and {name_b} across measured setup/probe metrics."
        if winner == "tie"
        else f"{winner_label} ({winner}) wins {max(score_a, score_b)}-{min(score_a, score_b)} (leads on: {', '.join(adv_b if winner == 'B' else adv_a)})."
    )
    return {
        "schema_version": COMPARE_SCHEMA_VERSION,
        "apprentice_version": __version__,
        "status": "ok",
        "run_a": {"label": name_a, "model_id": ma["model_id"], "backend": ma["backend"], "tier": ma["tier"], "vram_regime": ma["vram_regime"], "context_length": ctx_a},
        "run_b": {"label": name_b, "model_id": mb["model_id"], "backend": mb["backend"], "tier": mb["tier"], "vram_regime": mb["vram_regime"], "context_length": ctx_b},
        "wire_shrinkage_scope": "gpu_probe" if both_gpu else "zero_gpu_sanity",
        "deltas": deltas,
        "verdict": {
            "winner": winner, "winner_label": winner_label, "score_a": score_a, "score_b": score_b,
            "advantages_a": adv_a, "advantages_b": adv_b, "tradeoffs": tradeoffs, "summary": summary,
        },
    }


def compare_probe_files(
    path_a: str,
    path_b: str,
    *,
    label_a: str | None = None,
    label_b: str | None = None,
) -> dict[str, Any]:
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
    if val is None:
        return "n/a"
    return f"{val:.2f}{suffix}" if isinstance(val, float) else f"{val}{suffix}"


def _fmt_delta(entry: dict[str, Any], suffix: str = "") -> str:
    d = entry.get("delta")
    if d is None:
        return "n/a"
    sign = "+" if d > 0 else ""
    pct = entry.get("delta_pct")
    if pct is not None and suffix != "pp":
        return f"{sign}{d}{suffix} ({'+' if pct > 0 else ''}{pct:.1f}%)"
    return f"{sign}{d}{suffix}"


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
            f"### Apprentice Local-Model Comparison (`{la}` vs `{lb}`)",
            "",
            f"| Metric | Model A (`{la}`) | Model B (`{lb}`) | Delta (B - A) | Better |",
            "| :--- | ---: | ---: | ---: | :---: |",
            f"| Tier | {_clean_cell(ra.get('tier'))} | {_clean_cell(rb.get('tier'))} | — | — |",
            f"| VRAM Regime | {_clean_cell(dl['vram_regime']['a'])} | {_clean_cell(dl['vram_regime']['b'])} | — | {_clean_cell(dl['vram_regime']['better'])} |",
            f"| Context Length | {dl['context_length']['a']} | {dl['context_length']['b']} | {_fmt_delta(dl['context_length'])} | {dl['context_length']['better']} |",
            f"| Prefill (`pp_tok_s`) | {_fmt_val(dl['pp_tok_s']['a'])} | {_fmt_val(dl['pp_tok_s']['b'])} | {_fmt_delta(dl['pp_tok_s'])} | {dl['pp_tok_s']['better']} |",
            f"| Decode (`tg_tok_s`) | {_fmt_val(dl['tg_tok_s']['a'])} | {_fmt_val(dl['tg_tok_s']['b'])} | {_fmt_delta(dl['tg_tok_s'])} | {dl['tg_tok_s']['better']} |",
            f"| Grounding Accuracy | {_fmt_val(dl['grounding_accuracy_pct']['a'], '%')} | {_fmt_val(dl['grounding_accuracy_pct']['b'], '%')} | {_fmt_delta(dl['grounding_accuracy_pct'], 'pp')} | {dl['grounding_accuracy_pct']['better']} |",
            f"| JSON Validity | {_fmt_val(dl['json_validity_pct']['a'], '%')} | {_fmt_val(dl['json_validity_pct']['b'], '%')} | {_fmt_delta(dl['json_validity_pct'], 'pp')} | {dl['json_validity_pct']['better']} |",
            f"| Wire Shrinkage | {_fmt_val(dl['wire_shrinkage_pct']['a'], '%')} | {_fmt_val(dl['wire_shrinkage_pct']['b'], '%')} | {_fmt_delta(dl['wire_shrinkage_pct'], 'pp')} | {dl['wire_shrinkage_pct']['better']} |",
            f"| Probe Latency (ms) | {_fmt_val(dl['probe_latency_ms']['a'])} | {_fmt_val(dl['probe_latency_ms']['b'])} | {_fmt_delta(dl['probe_latency_ms'], 'ms')} | {dl['probe_latency_ms']['better']} |",
            "",
            f"**Verdict:** {_clean_cell(vd.get('summary') or 'n/a')}",
        ]
        lines.extend(f"- **Trade-off:** {_clean_cell(note)}" for note in (vd.get("tradeoffs") or []))
        return "\n".join(lines)

    setup, sm = safe.get("setup") or {}, safe.get("summary_metrics") or {}
    zgpu, gprobe = safe.get("zero_gpu_sanity") or {}, safe.get("gpu_probe") or {}
    lines = [
        f"### Apprentice Local Setup Probe (`{_clean_cell(safe.get('label'))}` | `{_clean_cell(safe.get('mode'))}` | status={status})",
        "",
        "| Field | Value |",
        "| :--- | :--- |",
        f"| Backend / State | {_clean_cell(setup.get('backend'))} / {_clean_cell(setup.get('backend_state'))} |",
        f"| Model | {_clean_cell(setup.get('model_id') or 'n/a')} |",
        f"| Tier / Slots | {_clean_cell(setup.get('tier'))} (effective_slots={setup.get('effective_slots')}) |",
        f"| Context / VRAM Regime | {setup.get('context_length')} / {_clean_cell(setup.get('vram_regime'))} |",
        f"| Speed (`pp` / `tg` tok/s) | {_fmt_val(sm.get('pp_tok_s'))} / {_fmt_val(sm.get('tg_tok_s'))} |",
        f"| 0-GPU Wire Shrinkage | {_fmt_val(zgpu.get('wire_shrinkage_pct'), '%')} ({_fmt_val(zgpu.get('total_elapsed_ms'), 'ms')}, passed={zgpu.get('passed')}) |",
        f"| GPU Grounding Accuracy | {_fmt_val(sm.get('grounding_accuracy_pct'), '%')} |",
        f"| GPU JSON Validity | {_fmt_val(sm.get('json_validity_pct'), '%')} |",
        f"| GPU Wire Shrinkage | {_fmt_val(sm.get('gpu_wire_shrinkage_pct'), '%')} |",
        f"| Probe Latency | {_fmt_val(sm.get('probe_latency_ms'), 'ms')} |",
    ]
    if not gprobe.get("executed") and gprobe.get("skipped_reason"):
        lines.append(f"- **GPU Probe:** skipped ({_clean_cell(gprobe['skipped_reason'])})")
    if safe.get("saved_to"):
        lines.append(f"- **Saved Report:** `{_clean_cell(safe['saved_to'])}`")
    return "\n".join(lines)


__all__ = [
    "COMPARE_SCHEMA_VERSION",
    "PROBE_SCHEMA_VERSION",
    "compare_probe_files",
    "compare_probe_reports",
    "format_setup_compare_text",
    "run_gpu_micro_probe",
    "run_setup_probe",
    "run_zero_gpu_sanity",
    "validate_local_setup",
]
