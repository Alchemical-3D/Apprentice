"""Single authoritative decision path for Apprentice v2 ([INV-04])."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from apprentice.core.extract import LoadedFile, collect_git_diff, extract_bundle, load_files
from apprentice.core.gpu import SidecarClient
from apprentice.core.safety import ContainmentError, read_safe_text, redact_secrets, resolve_contained_path
from apprentice.core.sieve import sieve_text
from apprentice.core.signals import HostProfile, analyze_payload, estimate_tokens, evaluate_gpu_breakeven


@dataclass
class RuntimeState:
    gpu_gate: str = field(default_factory=lambda: (os.environ.get("APPRENTICE_GPU_GATE") or "auto").strip().lower())
    host: HostProfile = field(default_factory=HostProfile)
    sidecar: SidecarClient = field(default_factory=SidecarClient)

    def gpu_allowed(self) -> bool:
        return self.gpu_gate not in ("off", "0", "0gpu", "false", "disabled")


def _build_telemetry(
    *,
    tool: str,
    route: str,
    route_reason: str,
    mode: str,
    raw_bytes: int,
    out_bytes: int,
    raw_tokens: int,
    out_tokens: int,
    tier: str = "0-GPU",
    gpu_elapsed_s: float = 0.0,
    anchored_pct: float = 100.0,
) -> dict[str, Any]:
    return {
        "tool": tool,
        "route": route,
        "route_reason": route_reason,
        "mode": mode,
        "tier": tier,
        "gpu_elapsed_s": round(float(gpu_elapsed_s), 3),
        "raw_bytes": int(raw_bytes),
        "out_bytes": int(out_bytes),
        "native_baseline_tokens": int(raw_tokens),
        "net_tokens_saved": max(0, int(raw_tokens) - int(out_tokens)),
        "anchored_pct": float(anchored_pct),
    }


def _handle_guard_path(req: dict[str, Any]) -> dict[str, Any]:
    repo = str(req.get("repo") or os.getcwd())
    raw_path = str(req.get("path") or "")
    if not raw_path:
        return {"ok": True, "blocked": False, "route_reason": "empty_path_noop"}
    try:
        resolved = resolve_contained_path(repo, raw_path)
        return {"ok": True, "blocked": False, "resolved": str(resolved), "route_reason": "path_allowed"}
    except ContainmentError as exc:
        return {"ok": False, "blocked": True, "reason": str(exc), "route_reason": f"blocked({exc})"}


def _handle_filter_result(req: dict[str, Any], runtime: RuntimeState) -> dict[str, Any]:
    tool_name = str(req.get("tool_name") or "read")
    raw_text = str(req.get("text") or "")
    clean_text, redacted_n = redact_secrets(raw_text)
    raw_bytes = len(raw_text.encode("utf-8", errors="replace"))
    raw_tok = estimate_tokens(raw_text)

    if tool_name == "bash":
        sig = analyze_payload(clean_text, ext=".log")
        if sig.raw_bytes >= 2_500 and (sig.line_count >= 45 or sig.is_log_like or sig.redundancy_score >= 0.42):
            sieved, did_fold, stats = sieve_text(clean_text)
            if did_fold:
                out_bytes = len(sieved.encode("utf-8", errors="replace"))
                out_tok = estimate_tokens(sieved)
                return {
                    "ok": True,
                    "modified": True,
                    "text": sieved,
                    "telemetry": _build_telemetry(
                        tool="bash_sieve",
                        route="cpu_sieve",
                        route_reason=f"bash_sieve(red={sig.redundancy_score},folded={stats['folded_lines']}L)",
                        mode="sieve",
                        raw_bytes=raw_bytes,
                        out_bytes=out_bytes,
                        raw_tokens=raw_tok,
                        out_tokens=out_tok,
                    ),
                }
        out_bytes = len(clean_text.encode("utf-8", errors="replace"))
        return {
            "ok": True,
            "modified": redacted_n > 0,
            "text": clean_text,
            "telemetry": _build_telemetry(
                tool="bash_sieve" if redacted_n > 0 else "bash",
                route="passthrough",
                route_reason=f"bash_passthrough(bytes={sig.raw_bytes},red={sig.redundancy_score},redacted={redacted_n})",
                mode="passthrough",
                raw_bytes=raw_bytes,
                out_bytes=out_bytes,
                raw_tokens=raw_tok,
                out_tokens=estimate_tokens(clean_text),
            ),
        }

    # Native `read` / `grep`: strictly edit-safe raw passthrough unless payload is extreme & unbounded
    raw_offset = req.get("offset")
    raw_limit = req.get("limit")
    has_slice = raw_offset is not None or raw_limit is not None
    small_slice = has_slice and raw_limit is not None and int(raw_limit) <= 120
    raw_path = str(req.get("path") or "")
    ext = Path(raw_path).suffix if raw_path else ""
    sig = analyze_payload(clean_text, ext=ext)

    large_log_slice = has_slice and not small_slice and sig.is_log_like and sig.raw_bytes > 18_000
    if (has_slice and not large_log_slice) or sig.raw_bytes <= 18_000 or sig.is_prose_dense:
        out_bytes = len(clean_text.encode("utf-8", errors="replace"))
        return {
            "ok": True,
            "modified": redacted_n > 0,
            "text": clean_text,
            "telemetry": _build_telemetry(
                tool="read",
                route="fast_path",
                route_reason=f"read_passthrough(bytes={sig.raw_bytes},dense={sig.is_prose_dense},slice={has_slice})",
                mode="passthrough",
                raw_bytes=raw_bytes,
                out_bytes=out_bytes,
                raw_tokens=raw_tok,
                out_tokens=estimate_tokens(clean_text),
            ),
        }

    # Extreme read: high-redundancy log-like file -> CPU sieve (full disk when unbounded, slice-only when sliced)
    if sig.is_log_like:
        sieve_source = clean_text
        sieve_raw_bytes = raw_bytes
        sieve_raw_tok = raw_tok
        sieve_label = Path(raw_path).name if raw_path else ""
        full_disk = False
        repo_str = str(req.get("repo") or "").strip()
        if not has_slice and repo_str and raw_path:
            try:
                resolved = resolve_contained_path(repo_str, raw_path)
                if resolved.is_file() and resolved.stat().st_size > raw_bytes:
                    _, disk_clean, _ = read_safe_text(repo_str, raw_path)
                    sieve_source = disk_clean
                    sieve_raw_bytes = len(disk_clean.encode("utf-8", errors="replace"))
                    sieve_raw_tok = estimate_tokens(disk_clean)
                    full_disk = True
            except (ContainmentError, ValueError, OSError):
                pass
        label = f"{sieve_label} full_file" if (sieve_label and full_disk) else sieve_label
        sieved, did_fold, stats = sieve_text(sieve_source, label=label)
        if did_fold:
            out_bytes = len(sieved.encode("utf-8", errors="replace"))
            reason_tag = "read_full_log_sieve" if full_disk else ("read_slice_log_sieve" if has_slice else "read_extreme_sieve")
            return {
                "ok": True,
                "modified": True,
                "text": sieved,
                "telemetry": _build_telemetry(
                    tool="read",
                    route="worker",
                    route_reason=f"{reason_tag}(bytes={sieve_raw_bytes},folded={stats['folded_lines']}L)",
                    mode="sieve",
                    raw_bytes=sieve_raw_bytes,
                    out_bytes=out_bytes,
                    raw_tokens=sieve_raw_tok,
                    out_tokens=estimate_tokens(sieved),
                ),
            }

    # Extreme unbounded structured code (> 28 KB) with active user prompt -> GPU breakeven or structural extract
    question = str(req.get("question") or "").strip()
    if sig.raw_bytes > 28_000 and question:
        lf = LoadedFile(raw_path or "file", Path(raw_path or "file"), clean_text, clean_text.splitlines(), redacted_n)
        if runtime.gpu_allowed():
            win, reason = evaluate_gpu_breakeven(
                raw_tokens=sig.est_tokens,
                target_out_tokens=550,
                file_count=1,
                has_question=True,
                has_diff=False,
                host=runtime.host,
            )
            if win:
                gpu_res = runtime.sidecar.synthesize_grounded(files=[lf], question=question, host=runtime.host)
                if gpu_res is not None:
                    gtxt = str(gpu_res["text"])
                    return {
                        "ok": True,
                        "modified": True,
                        "text": gtxt,
                        "telemetry": _build_telemetry(
                            tool="read",
                            route="worker",
                            route_reason=f"read_extreme_gpu({reason})",
                            mode="gpu_1file",
                            tier="L",
                            gpu_elapsed_s=float(gpu_res["gpu_elapsed_s"]),
                            raw_bytes=raw_bytes,
                            out_bytes=len(gtxt.encode("utf-8", errors="replace")),
                            raw_tokens=raw_tok,
                            out_tokens=estimate_tokens(gtxt),
                        ),
                    }
        ext_text, meta = extract_bundle([lf], question=question, token_budget=4200, passthrough_bytes=0)
        if len(ext_text.encode("utf-8", errors="replace")) < int(raw_bytes * 0.80):
            return {
                "ok": True,
                "modified": True,
                "text": ext_text,
                "telemetry": _build_telemetry(
                    tool="read",
                    route="worker",
                    route_reason=f"read_extreme_extract(bytes={sig.raw_bytes},kept={meta['blocks_kept']}/{meta['blocks_total']})",
                    mode="extract",
                    raw_bytes=raw_bytes,
                    out_bytes=len(ext_text.encode("utf-8", errors="replace")),
                    raw_tokens=raw_tok,
                    out_tokens=estimate_tokens(ext_text),
                ),
            }

    out_bytes = len(clean_text.encode("utf-8", errors="replace"))
    return {
        "ok": True,
        "modified": redacted_n > 0,
        "text": clean_text,
        "telemetry": _build_telemetry(
            tool="read",
            route="fast_path",
            route_reason=f"read_passthrough_default(bytes={sig.raw_bytes})",
            mode="passthrough",
            raw_bytes=raw_bytes,
            out_bytes=out_bytes,
            raw_tokens=raw_tok,
            out_tokens=estimate_tokens(clean_text),
        ),
    }


def _handle_read_bundle(req: dict[str, Any], runtime: RuntimeState) -> dict[str, Any]:
    repo = Path(str(req.get("repo") or os.getcwd())).resolve()
    raw_paths = req.get("paths") or req.get("files") or []
    if isinstance(raw_paths, str):
        raw_paths = [raw_paths]
    paths = [str(p) for p in raw_paths if p]
    question = str(req.get("question") or req.get("task") or "").strip()
    want_diff = bool(req.get("diff") or req.get("include_git_diff"))

    diff_text, diff_touched = collect_git_diff(repo) if want_diff else ("", {})
    if not paths and diff_touched:
        paths = sorted(diff_touched.keys())[:12]

    files, warnings = load_files(repo, paths)
    if not files and not diff_text:
        err = "; ".join(warnings) if warnings else "No readable workspace files or git diff found."
        return {
            "ok": False,
            "error": err,
            "text": f"[apprentice:error] {err}",
            "telemetry": _build_telemetry(
                tool="apprentice_read",
                route="blocked",
                route_reason=f"no_inputs({err[:80]})",
                mode="error",
                raw_bytes=0,
                out_bytes=len(err),
                raw_tokens=0,
                out_tokens=estimate_tokens(err),
            ),
        }

    combined_raw = "\n".join(f.text for f in files) + ("\n" + diff_text if diff_text else "")
    raw_bytes = len(combined_raw.encode("utf-8", errors="replace"))
    raw_tok = estimate_tokens(combined_raw)
    sig = analyze_payload(combined_raw, ext=files[0].abs_path.suffix if len(files) == 1 else "")

    # 1) High-redundancy single/multi log bundle -> deterministic <10ms CPU sieve (per-file log check)
    if not want_diff and files and any(analyze_payload(f.text, ext=f.abs_path.suffix).is_log_like for f in files):
        sieved_parts = []
        any_folded = False
        for lf in files:
            if analyze_payload(lf.text, ext=lf.abs_path.suffix).is_log_like:
                st, folded, _ = sieve_text(lf.text, label=lf.rel_path)
                any_folded = any_folded or folded
                sieved_parts.append(f"=== {lf.rel_path}#L1-L{max(1, len(lf.lines))} ===\n{st}")
            else:
                sieved_parts.append(f"=== {lf.rel_path}#L1-L{max(1, len(lf.lines))} ===\n{lf.text}")
        if any_folded:
            out = "\n\n".join(sieved_parts)
            return {
                "ok": True,
                "text": out,
                "warnings": warnings,
                "telemetry": _build_telemetry(
                    tool="apprentice_read",
                    route="cpu_sieve",
                    route_reason=f"bundle_sieve(files={len(files)},red={sig.redundancy_score})",
                    mode="sieve",
                    raw_bytes=raw_bytes,
                    out_bytes=len(out.encode("utf-8", errors="replace")),
                    raw_tokens=raw_tok,
                    out_tokens=estimate_tokens(out),
                ),
            }

    # 2) Dynamic host-aware GPU breakeven synthesis (with CPU #L grounding verification & silent fallback)
    all_dense_prose = (
        bool(files)
        and not diff_text
        and raw_bytes <= 26_000
        and all(analyze_payload(f.text, ext=f.abs_path.suffix).is_prose_dense for f in files)
    )
    if runtime.gpu_allowed() and question and not all_dense_prose:
        win, reason = evaluate_gpu_breakeven(
            raw_tokens=raw_tok,
            target_out_tokens=280,
            file_count=len(files),
            has_question=True,
            has_diff=bool(diff_text),
            host=runtime.host,
        )
        if win:
            gpu_res = runtime.sidecar.synthesize_grounded(
                files=files, question=question, diff_text=diff_text, host=runtime.host
            )
            if gpu_res is not None:
                if raw_bytes <= 10_000 and gpu_res.get("summary"):
                    full_bundle, _ = extract_bundle(
                        files, question=question, diff_text=diff_text, diff_touched=diff_touched
                    )
                    gtxt = (
                        f"[apprentice:gpu_verified spans={gpu_res['verified_spans']}]\n"
                        f"{gpu_res['summary']}\n\n"
                        f"--- Complete #L Files (No Re-Read Needed) ---\n{full_bundle}"
                    )
                else:
                    gtxt = str(gpu_res["text"])
                if warnings:
                    gtxt += "\n\n[warnings] " + "; ".join(warnings)
                return {
                    "ok": True,
                    "text": gtxt,
                    "warnings": warnings,
                    "telemetry": _build_telemetry(
                        tool="apprentice_read",
                        route="gpu_synthesis",
                        route_reason=f"gpu_win({reason},spans={gpu_res['verified_spans']})",
                        mode="gpu_multifile" if len(files) > 1 else "gpu_1file",
                        tier="L",
                        gpu_elapsed_s=float(gpu_res["gpu_elapsed_s"]),
                        raw_bytes=raw_bytes,
                        out_bytes=len(gtxt.encode("utf-8", errors="replace")),
                        raw_tokens=raw_tok,
                        out_tokens=estimate_tokens(gtxt),
                        anchored_pct=float(gpu_res["anchored_pct"]),
                    ),
                }

    # 3) Deterministic AST/structural extract or lossless passthrough
    out, meta = extract_bundle(
        files,
        question=question or None,
        diff_text=diff_text,
        diff_touched=diff_touched,
    )
    if warnings:
        out += "\n\n[warnings] " + "; ".join(warnings)
    return {
        "ok": True,
        "text": out,
        "warnings": warnings,
        "telemetry": _build_telemetry(
            tool="apprentice_read",
            route="passthrough" if str(meta["strategy"]).startswith("passthrough") else "cpu_extract",
            route_reason=f"{meta['strategy']}(files={len(files)},blocks={meta['blocks_kept']}/{meta['blocks_total']})",
            mode="passthrough" if str(meta["strategy"]).startswith("passthrough") else "extract",
            raw_bytes=raw_bytes,
            out_bytes=len(out.encode("utf-8", errors="replace")),
            raw_tokens=raw_tok,
            out_tokens=estimate_tokens(out),
            anchored_pct=float(meta["anchored_pct"]),
        ),
    }


def decide_and_execute(req: dict[str, Any], runtime: RuntimeState | None = None) -> dict[str, Any]:
    """Single authoritative entry point for all Pi, MCP, CLI, and eval_compat calls."""
    rt = runtime if runtime is not None else RuntimeState()
    host_turn = req.get("host_turn")
    if isinstance(host_turn, dict):
        rt.host.configure_transport(host_turn.get("base_url"))
        if rt.host.observations == 0:
            rt.host.record_primary_turn(
                output_tokens=int(host_turn.get("output_tokens") or 0),
                elapsed_s=float(host_turn.get("elapsed_s") or 0.0),
                input_tokens=int(host_turn.get("input_tokens") or 0),
            )
    action = str(req.get("action") or "read").strip().lower()

    if action == "guard_path":
        return _handle_guard_path(req)
    if action == "filter_result":
        return _handle_filter_result(req, rt)
    if action in ("read", "inspect"):
        return _handle_read_bundle(req, rt)
    if action == "sieve":
        raw_text = str(req.get("text") or "")
        clean, _ = redact_secrets(raw_text)
        out, folded, stats = sieve_text(clean)
        return {
            "ok": True,
            "modified": folded,
            "text": out,
            "telemetry": _build_telemetry(
                tool="bash_sieve",
                route="cpu_sieve" if folded else "passthrough",
                route_reason=f"direct_sieve(folded={stats['folded_lines']}L)",
                mode="sieve" if folded else "passthrough",
                raw_bytes=len(raw_text.encode("utf-8", errors="replace")),
                out_bytes=len(out.encode("utf-8", errors="replace")),
                raw_tokens=estimate_tokens(raw_text),
                out_tokens=estimate_tokens(out),
            ),
        }
    if action == "record_turn":
        rt.host.configure_transport(req.get("base_url"))
        rt.host.record_primary_turn(
            output_tokens=int(req.get("output_tokens") or 0),
            elapsed_s=float(req.get("elapsed_s") or 0.0),
            input_tokens=int(req.get("input_tokens") or 0),
        )
        return {"ok": True, "primary_gen_tps": round(rt.host.primary_gen_tps, 1), "primary_is_local": rt.host.primary_is_local}
    if action == "warmup":
        rt.host.configure_transport(req.get("base_url"))
        if rt.gpu_allowed():
            rt.sidecar.warmup_async()
        return {"ok": True, "gpu_allowed": rt.gpu_allowed()}
    if action == "status":
        st = rt.sidecar.probe(timeout_s=0.15) if rt.gpu_allowed() else None
        return {
            "ok": True,
            "gpu_gate": rt.gpu_gate,
            "gpu_allowed": rt.gpu_allowed(),
            "sidecar": {
                "available": bool(st and st.available),
                "base_url": st.base_url if st else "",
                "model": st.model if st else "",
                "probe_ms": st.probe_ms if st else 0.0,
                "reason": st.reason if st else "gpu_gate_off",
            },
            "host": {
                "primary_is_local": rt.host.primary_is_local,
                "primary_gen_tps": round(rt.host.primary_gen_tps, 1),
                "observations": rt.host.observations,
            },
        }
    return {"ok": False, "error": f"Unknown action: {action}"}
