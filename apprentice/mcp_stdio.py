"""100% Pure-Stdlib JSON-RPC 2.0 MCP Stdio Server for Apprentice.

Zero third-party packages (`pip install mcp` NOT required) and zero external venvs.
Supports both newline-delimited JSON-RPC (MCP 2024-11-05 / 2025-03-26) and
`Content-Length` framed stdio streams automatically.

Dynamically advertises ONLY tools, modes, and parameters enabled for the active
`(ENABLED_WAVE, Tier)` from `apprentice.capabilities` (strict ceiling: <= 4 tools,
<= 26 parameters across all waves; Wave 0 advertises 3 tools / 10 parameters).
"""
from __future__ import annotations

import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from . import __version__
from ._text_safety import redact_extended_secrets as _redact_extended_secrets
from .capabilities import (
    active_tool_definitions,
    check_allowed,
    get_active_wave,
    is_wave_enabled,
    server_instructions,
)
from .core import run_draft, run_read, run_review, run_runtime
from .grounding import (
    WIRE_ENVELOPE_CAP_BYTES as _WIRE_ENVELOPE_CAP_BYTES,
    slim_wire_dict as _slim_wire_dict,
    trim_to_wire_budget as _trim_to_wire_budget,
)
from .sprint import format_conv_summary_clause, get_sprint_manager, is_session_gpu_allowed, summarize_goal_metrics


def get_tool_definitions(wave: str | int | None = None, tier: str | None = None) -> list[dict[str, Any]]:
    """Return dynamic wave-filtered MCP tool definitions (0-probe at startup; tier rules flow via inline contract)."""
    return active_tool_definitions(wave=wave, tier=tier)


def _req_str(args: dict[str, Any], key: str, tool: str) -> str:
    val = args.get(key)
    if not isinstance(val, str) or not val.strip():
        raise ValueError(f"{tool} missing required argument `{key}`.")
    return val


def _inline_conv_ledger(session_id: str) -> str:
    return format_conv_summary_clause(summarize_goal_metrics(session_id=session_id))


def dispatch_tool_call(name: str, arguments: dict[str, Any] | None) -> dict[str, Any]:
    """Dispatch one MCP tool call cleanly with fail-closed wave gating."""
    args = dict(arguments or {})
    wave = get_active_wave()
    sid = get_sprint_manager().session_id
    gpu_ok = is_session_gpu_allowed(sid, via_mcp=True)

    if name == "apprentice_draft":
        if not is_wave_enabled("3B", wave=wave):
            _, rej = check_allowed("draft.bounded", tier="0-GPU", wave=wave)
            return {"session_id": sid, **(rej or {"status": "wave_disabled"}), "tool": name}
        res = run_draft(
            target_file=_req_str(args, "target_file", name),
            prompt=_req_str(args, "prompt", name),
            context_files=args.get("context_files"),
            repo=args.get("repo"),
            staging_dir=args.get("staging_dir"),
            smoke_cmd=args.get("smoke_cmd"),
            async_job=bool(args.get("async_job", False)),
            apply_on_ok=bool(args.get("apply_on_ok", True)),
            gpu_allowed=gpu_ok,
        )
    elif name == "apprentice_read":
        default_mode = "auto" if is_wave_enabled("1", wave=wave) else "extract"
        res = run_read(
            task=str(args.get("task") or ""),
            mode=str(args.get("mode") or default_mode),
            tasks=args.get("tasks"),
            files=args.get("files"),
            repo=args.get("repo"),
            include_git_diff=bool(args.get("include_git_diff", False)),
            deep=bool(args.get("deep", False)),
            async_job=bool(args.get("async_job", False)),
            gpu_allowed=gpu_ok,
        )
    elif name == "apprentice_review":
        res = run_review(
            repo=_req_str(args, "repo", name),
            files=args.get("files"),
            include_git_diff=bool(args.get("include_git_diff", True)),
            focus=str(args.get("focus") or ""),
            deep=bool(args.get("deep", False)),
            async_job=bool(args.get("async_job", False)),
            gpu_allowed=gpu_ok,
        )
    elif name == "apprentice_runtime":
        raw_wait = args.get("wait_seconds")
        wait_s = max(0.0, min(50.0, float(50.0 if raw_wait is None else raw_wait)))
        res = run_runtime(
            action=str(args.get("action") or "status"),
            job_ids=args.get("job_ids"),
            wait_seconds=wait_s,
            profile_name=str(args.get("profile") or ""),
            user_confirmed=bool(args.get("user_confirmed", False)),
        )
    else:
        raise ValueError(f"Unknown MCP tool: {name}")

    if not isinstance(res, dict):
        return res
    act = str(args.get("action") or "status").strip().lower() if name == "apprentice_runtime" else ""
    out = res if (name == "apprentice_runtime" and act == "status") else _slim_wire_dict(res)
    completed_work = (
        name in {"apprentice_read", "apprentice_draft", "apprentice_review"}
        and out.get("status") != "wave_disabled"
        and ("metrics" in out or "results" in out)
    ) or (
        name == "apprentice_runtime"
        and out.get("status") != "wave_disabled"
        and ((act == "collect" and int(out.get("completed_count") or 0) > 0) or act == "on")
    )
    if completed_work and "ledger" not in out:
        out["ledger"] = _inline_conv_ledger(sid)
    ready_jobs = get_sprint_manager().pop_ready_notifications(exclude_job_id=out.get("job_id"))
    if ready_jobs:
        out["ready_jobs"] = ready_jobs
    final_out = {"session_id": sid, **out} if "session_id" not in out else out
    if name in {"apprentice_read", "apprentice_review"}:
        final_out = _trim_to_wire_budget(final_out, max_bytes=_WIRE_ENVELOPE_CAP_BYTES)
    return final_out


def handle_jsonrpc_message(msg: dict[str, Any]) -> dict[str, Any] | None:
    """Process one JSON-RPC 2.0 request/notification and return response dict (or None for notifications)."""
    method, req_id = str(msg.get("method") or ""), msg.get("id")
    params = msg.get("params") if isinstance(msg.get("params"), dict) else {}
    if req_id is None and method.startswith("notifications/"):
        return None
    _ok = lambda result: {"jsonrpc": "2.0", "id": req_id, "result": result}
    _err = lambda code, message: {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}
    if method == "initialize":
        return _ok({
            "protocolVersion": str(params.get("protocolVersion") or "2024-11-05"),
            "capabilities": {"tools": {"listChanged": False}},
            "serverInfo": {"name": "apprentice", "version": __version__},
            "instructions": server_instructions(),
        })
    if method == "ping":
        return _ok({})
    if method == "tools/list":
        return _ok({"tools": get_tool_definitions()})
    if method == "tools/call":
        tool_name = str(params.get("name") or "")
        tool_args = params.get("arguments") if isinstance(params.get("arguments"), dict) else {}
        try:
            payload = dispatch_tool_call(tool_name, tool_args)
            return _ok({"content": [{"type": "text", "text": json.dumps(payload, separators=(",", ":"), ensure_ascii=False)}], "isError": False})
        except Exception as exc:
            safe_err = _redact_extended_secrets(str(exc)).encode("utf-8", errors="replace").decode("utf-8")
            return _ok({"content": [{"type": "text", "text": json.dumps({"status": "error", "error": safe_err}, separators=(",", ":"))}], "isError": True})
    return None if req_id is None else _err(-32601, f"Method not found: {method}")


def _write_reply(stdout: Any, reply: dict[str, Any], use_content_length: bool, write_lock: threading.Lock) -> None:
    """Serialize one JSON-RPC reply safely across concurrent tool worker threads."""
    encoded = json.dumps(reply, separators=(",", ":")).encode("utf-8", errors="replace")
    frame = f"Content-Length: {len(encoded)}\r\n\r\n".encode("ascii") + encoded if use_content_length else encoded + b"\n"
    with write_lock:
        stdout.write(frame)
        stdout.flush()


_MAX_FRAME_BYTES = 16 * 1024 * 1024


def serve_stdio() -> int:
    """Run the pure-stdlib MCP JSON-RPC stdio event loop with concurrent tools/call dispatch."""
    stdin, stdout, use_content_length, write_lock = sys.stdin.buffer, sys.stdout.buffer, False, threading.Lock()

    def _run_tool(request: dict[str, Any], framed: bool) -> None:
        if (res := handle_jsonrpc_message(request)) is not None:
            _write_reply(stdout, res, framed, write_lock)

    with ThreadPoolExecutor(max_workers=8, thread_name_prefix="apprentice-mcp") as pool:
        while first_line := stdin.readline():
            stripped = first_line.strip()
            if not stripped:
                continue
            if stripped.lower().startswith(b"content-length:"):
                use_content_length = True
                try:
                    length = int(stripped.split(b":", 1)[1].strip())
                except ValueError:
                    sys.stderr.write("[apprentice-mcp] invalid Content-Length header\n")
                    sys.stderr.flush()
                    continue
                while (hdr := stdin.readline()) and hdr not in (b"\r\n", b"\n"):
                    pass
                if length <= 0 or length > _MAX_FRAME_BYTES:
                    sys.stderr.write(f"[apprentice-mcp] Content-Length out of bounds ({length}); closing framed stream\n")
                    sys.stderr.flush()
                    break
                raw_body = stdin.read(length)
            else:
                raw_body = stripped
            try:
                msg = json.loads(raw_body.decode("utf-8"))
            except Exception as exc:
                sys.stderr.write(f"[apprentice-mcp] invalid JSON: {exc}\n")
                sys.stderr.flush()
                continue
            if not isinstance(msg, dict):
                continue
            if str(msg.get("method") or "") == "tools/call":
                pool.submit(_run_tool, msg, use_content_length)
                continue
            if (reply := handle_jsonrpc_message(msg)) is not None:
                _write_reply(stdout, reply, use_content_length, write_lock)
    return 0
