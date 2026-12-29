"""Single authoritative decision path for Apprentice v2 ([INV-04])."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
import re
from pathlib import Path
from typing import Any

from apprentice.core.extract import collect_git_diff, extract_bundle, load_files
from apprentice.core.gpu import SidecarClient, compute_gpu_max_tokens
from apprentice.core.safety import ContainmentError, read_safe_text, redact_secrets, resolve_contained_path
from apprentice.core.sieve import sieve_text
from apprentice.core.signals import HostProfile, analyze_payload, estimate_tokens, evaluate_gpu_breakeven

_EXHAUSTIVE_DOC_AUDIT_RE = re.compile(
    r"(?i)(?:\b(?:contradict\w*|mismatche?s?|stale|inconsistenc\w*|incorrect|unsupport\w*|exhaustive|comprehensive|accuracy)\b"
    r"|\b(?:all|every|full|entire|thorough|complete)\b.{0,40}\b(?:defect|issue|error|bug|doc|documentation|claim|reference|review|audit)s?\b)"
)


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


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _ok_response(
    text: str,
    *,
    tool: str,
    route: str,
    route_reason: str,
    mode: str,
    raw_bytes: int,
    raw_tokens: int,
    modified: bool | None = None,
    tier: str = "0-GPU",
    gpu_elapsed_s: float = 0.0,
    anchored_pct: float = 100.0,
    warnings: list[str] | None = None,
) -> dict[str, Any]:
    res: dict[str, Any] = {
        "ok": True,
        "text": text,
        "telemetry": _build_telemetry(
            tool=tool,
            route=route,
            route_reason=route_reason,
            mode=mode,
            tier=tier,
            gpu_elapsed_s=gpu_elapsed_s,
            raw_bytes=raw_bytes,
            out_bytes=len(text.encode("utf-8", errors="replace")),
            raw_tokens=raw_tokens,
            out_tokens=estimate_tokens(text),
            anchored_pct=anchored_pct,
        ),
    }
    if modified is not None:
        res["modified"] = modified
    if warnings is not None:
        res["warnings"] = warnings
    return res


def _handle_filter_result(req: dict[str, Any], runtime: RuntimeState) -> dict[str, Any]:
    tool_name = str(req.get("tool_name") or "read")
    raw_text = str(req.get("text") or "")
    clean_text, redacted_n = redact_secrets(raw_text)
    raw_bytes = len(raw_text.encode("utf-8", errors="replace"))
    raw_tok = estimate_tokens(raw_text)

    if tool_name == "bash":
        sig = analyze_payload(clean_text, ext="")
        if not sig.is_code_like and sig.raw_bytes >= 2_500 and (
            sig.is_log_like or sig.redundancy_score >= 0.45 or (sig.line_count >= 45 and sig.template_redundancy >= 0.30)
        ):
            sieved, did_fold, stats = sieve_text(clean_text, noise_only=sig.is_noise_stream)
            if did_fold:
                return _ok_response(
                    sieved,
                    tool="bash_sieve",
                    route="cpu_sieve",
                    route_reason=f"bash_sieve(red={sig.redundancy_score},folded={stats['folded_lines']}L)",
                    mode="sieve",
                    raw_bytes=raw_bytes,
                    raw_tokens=raw_tok,
                    modified=True,
                )
        return _ok_response(
            clean_text,
            tool="bash_sieve" if redacted_n > 0 else "bash",
            route="passthrough",
            route_reason=f"bash_passthrough(bytes={sig.raw_bytes},red={sig.redundancy_score},code={sig.is_code_like},redacted={redacted_n})",
            mode="passthrough",
            raw_bytes=raw_bytes,
            raw_tokens=raw_tok,
            modified=redacted_n > 0,
        )

    # Native `read` / `grep`: strictly edit-safe raw passthrough except large high-redundancy log streams
    raw_offset = req.get("offset")
    raw_limit = req.get("limit")
    has_slice = raw_offset is not None or raw_limit is not None
    small_slice = has_slice and raw_limit is not None and _safe_int(raw_limit, 9999) <= 120
    raw_path = str(req.get("path") or "")
    sig = analyze_payload(clean_text, ext=Path(raw_path).suffix if raw_path else "")

    large_log_slice = has_slice and not small_slice and sig.is_log_like and sig.raw_bytes > 18_000
    if not ((has_slice and not large_log_slice) or sig.raw_bytes <= 18_000 or sig.is_prose_dense) and sig.is_log_like:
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
            reason_tag = "read_full_log_sieve" if full_disk else ("read_slice_log_sieve" if has_slice else "read_extreme_sieve")
            return _ok_response(
                sieved,
                tool="read",
                route="worker",
                route_reason=f"{reason_tag}(bytes={sieve_raw_bytes},folded={stats['folded_lines']}L)",
                mode="sieve",
                raw_bytes=sieve_raw_bytes,
                raw_tokens=sieve_raw_tok,
                modified=True,
            )

    return _ok_response(
        clean_text,
        tool="read",
        route="fast_path",
        route_reason=f"read_passthrough(bytes={sig.raw_bytes},dense={sig.is_prose_dense},slice={has_slice})",
        mode="passthrough",
        raw_bytes=raw_bytes,
        raw_tokens=raw_tok,
        modified=redacted_n > 0,
    )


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

    try:
        files, warnings = load_files(repo, paths)
    except ContainmentError as exc:
        files, warnings = [], [str(exc)]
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
    file_sigs = [(lf, analyze_payload(lf.text, ext=lf.abs_path.suffix)) for lf in files]

    # 1) High-redundancy single/multi log bundle -> deterministic <10ms CPU sieve (per-file log check)
    if not want_diff and any(s.is_log_like for _, s in file_sigs):
        sieved_parts = []
        any_folded = False
        for lf, fsig in file_sigs:
            if fsig.is_log_like:
                st, folded, _ = sieve_text(lf.text, label=lf.rel_path)
                any_folded = any_folded or folded
                body = st
            else:
                body = lf.text
            sieved_parts.append(f"=== {lf.rel_path}#L1-L{max(1, len(lf.lines))} ===\n{body}")
        if any_folded:
            max_red = max(s.redundancy_score for _, s in file_sigs)
            return _ok_response(
                "\n\n".join(sieved_parts),
                tool="apprentice_read",
                route="cpu_sieve",
                route_reason=f"bundle_sieve(files={len(files)},red={max_red})",
                mode="sieve",
                raw_bytes=raw_bytes,
                raw_tokens=raw_tok,
                warnings=warnings,
            )

    # 2) Lossless passthrough for exhaustive documentation audits (<=52 KB) to prevent guaranteed double-reads
    doc_bytes = sum(s.raw_bytes for lf, s in file_sigs if s.is_prose_dense or lf.abs_path.suffix.lower() in (".md", ".rst", ".txt"))
    exhaustive_doc = (
        bool(file_sigs)
        and not diff_text
        and bool(question)
        and raw_bytes <= 52_000
        and doc_bytes >= int(raw_bytes * 0.65)
        and bool(_EXHAUSTIVE_DOC_AUDIT_RE.search(question))
    )
    all_dense_prose = (
        bool(file_sigs)
        and not diff_text
        and raw_bytes <= 36_000
        and all(s.is_prose_dense for _, s in file_sigs)
    )
    gpu_diag: dict[str, Any] = {}
    if runtime.gpu_allowed() and question and not exhaustive_doc and not (all_dense_prose and raw_bytes <= 26_000):
        est_gpu_out = int(compute_gpu_max_tokens(raw_tok, len(files)) * 0.55)
        win, reason = evaluate_gpu_breakeven(
            raw_tokens=raw_tok,
            target_out_tokens=est_gpu_out,
            file_count=len(files),
            has_question=True,
            has_diff=bool(diff_text),
            host=runtime.host,
        )
        if win:
            gpu_res = runtime.sidecar.synthesize_grounded(
                files=files, question=question, diff_text=diff_text, host=runtime.host, diag=gpu_diag
            )
            if gpu_res is not None:
                gtxt = str(gpu_res["text"])
                if len(gtxt.encode("utf-8", errors="replace")) < raw_bytes:
                    if warnings:
                        gtxt += "\n\n[warnings] " + "; ".join(warnings)
                    return _ok_response(
                        gtxt,
                        tool="apprentice_read",
                        route="gpu_synthesis",
                        route_reason=f"gpu_win({reason},spans={gpu_res['verified_spans']},max_tok={gpu_res.get('max_tokens', 0)})",
                        mode="gpu_multifile" if len(files) > 1 else "gpu_1file",
                        tier="L",
                        gpu_elapsed_s=float(gpu_res["gpu_elapsed_s"]),
                        raw_bytes=raw_bytes,
                        raw_tokens=raw_tok,
                        anchored_pct=float(gpu_res["anchored_pct"]),
                        warnings=warnings,
                    )
                gpu_diag = {"reason": "no_bloat_guard", "gpu_elapsed_s": float(gpu_res["gpu_elapsed_s"])}

    # 3) Deterministic AST/structural extract or lossless passthrough
    pass_bytes = 52_000 if (exhaustive_doc or (not question and not diff_text)) else 10_000
    out, meta = extract_bundle(
        files,
        question=question or None,
        diff_text=diff_text,
        diff_touched=diff_touched,
        passthrough_bytes=pass_bytes,
        all_dense=all_dense_prose or exhaustive_doc,
    )
    if warnings:
        out += "\n\n[warnings] " + "; ".join(warnings)
    is_pass = str(meta["strategy"]).startswith("passthrough")
    strat = "passthrough_exhaustive" if exhaustive_doc else str(meta["strategy"])
    fb_tag = f"+gpu_fb({gpu_diag['reason']})" if gpu_diag.get("reason") else ""
    return _ok_response(
        out,
        tool="apprentice_read",
        route="passthrough" if is_pass else "cpu_extract",
        route_reason=f"{strat}(files={len(files)},blocks={meta['blocks_kept']}/{meta['blocks_total']}){fb_tag}",
        mode="passthrough" if is_pass else "extract",
        gpu_elapsed_s=float(gpu_diag.get("gpu_elapsed_s") or 0.0),
        raw_bytes=raw_bytes,
        raw_tokens=raw_tok,
        anchored_pct=float(meta["anchored_pct"]),
        warnings=warnings,
    )


def decide_and_execute(req: dict[str, Any], runtime: RuntimeState | None = None) -> dict[str, Any]:
    """Single authoritative entry point for all Pi, MCP, CLI, and eval_compat calls."""
    rt = runtime if runtime is not None else RuntimeState()
    host_turn = req.get("host_turn")
    if isinstance(host_turn, dict):
        rt.host.configure_transport(host_turn.get("base_url"))
        if rt.host.observations == 0:
            rt.host.record_primary_turn(
                output_tokens=_safe_int(host_turn.get("output_tokens")),
                elapsed_s=_safe_float(host_turn.get("elapsed_s")),
                input_tokens=_safe_int(host_turn.get("input_tokens")),
            )
    action = str(req.get("action") or "read").strip().lower()

    if action == "filter_result":
        return _handle_filter_result(req, rt)
    if action == "read":
        return _handle_read_bundle(req, rt)
    if action == "sieve":
        raw_text = str(req.get("text") or "")
        clean, _ = redact_secrets(raw_text)
        out, folded, stats = sieve_text(clean)
        return _ok_response(
            out,
            tool="bash_sieve",
            route="cpu_sieve" if folded else "passthrough",
            route_reason=f"direct_sieve(folded={stats['folded_lines']}L)",
            mode="sieve" if folded else "passthrough",
            raw_bytes=len(raw_text.encode("utf-8", errors="replace")),
            raw_tokens=estimate_tokens(raw_text),
            modified=folded,
        )
    if action == "record_turn":
        rt.host.configure_transport(req.get("base_url"))
        rt.host.record_primary_turn(
            output_tokens=_safe_int(req.get("output_tokens")),
            elapsed_s=_safe_float(req.get("elapsed_s")),
            input_tokens=_safe_int(req.get("input_tokens")),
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
