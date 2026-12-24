"""100% Pure-Stdlib JSON-RPC 2.0 MCP Stdio Server for Apprentice.

Zero third-party packages (`pip install mcp` NOT required) and zero external venvs.
Supports both newline-delimited JSON-RPC (MCP 2024-11-05 / 2025-03-26) and
`Content-Length` framed stdio streams automatically.

Advertises the unified Apprentice tool surface from `apprentice.capabilities`
(strict ceiling: 4 tools, <= 26 parameters; tier-specific constraints flow via inline contract).
"""
from __future__ import annotations

import ast
import json
import math
import os
import sys
import threading
import warnings
from concurrent.futures import Future, ThreadPoolExecutor, wait as _wait_futures
from pathlib import Path
from typing import Any

from . import __version__
from .cancel import CancelToken, reset_cancel_token, set_cancel_token
from .capabilities import (
    active_tool_definitions,
    server_instructions,
)
from .core import run_draft, run_read, run_review, run_runtime
from .foundation import safe_float as _safe_float
from .wire_budget import (
    effective_wire_cap_bytes as _effective_wire_cap_bytes,
    slim_wire_dict as _slim_wire_dict,
    trim_to_wire_budget as _trim_to_wire_budget,
)
from .safety import inspect_path_security as _inspect_path_security, redact_extended_secrets as _redact_extended_secrets
from .sprint import format_conv_summary_clause, get_sprint_manager, is_session_gpu_allowed, summarize_goal_metrics


def get_tool_definitions(tier: str | None = None) -> list[dict[str, Any]]:
    """Return unified MCP tool definitions (0-probe at startup; tier rules flow via inline contract)."""
    return active_tool_definitions(tier=tier)


def _req_str(args: dict[str, Any], key: str, tool: str) -> str:
    val = args.get(key)
    if not isinstance(val, str) or not val.strip():
        raise ValueError(f"{tool} missing required argument `{key}`.")
    return val


def _inline_conv_ledger(session_id: str) -> str:
    return format_conv_summary_clause(summarize_goal_metrics(session_id=session_id))


def dispatch_tool_call(name: str, arguments: dict[str, Any] | None) -> dict[str, Any]:
    """Dispatch one MCP tool call cleanly with fail-closed tier/safety gating."""
    args = dict(arguments or {})
    sid = get_sprint_manager().session_id
    gpu_ok = is_session_gpu_allowed(sid, via_mcp=True)

    if name == "apprentice_draft":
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
        res = run_read(
            task=str(args.get("task") or ""),
            mode=str(args.get("mode") or "auto"),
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
        parsed_wait = _safe_float(raw_wait, 50.0) if raw_wait is not None else 50.0
        if not math.isfinite(parsed_wait):
            parsed_wait = 50.0
        wait_s = max(0.0, min(50.0, parsed_wait))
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
        and out.get("status") != "unsupported"
        and ("metrics" in out or "results" in out)
    ) or (
        name == "apprentice_runtime"
        and out.get("status") != "unsupported"
        and ((act == "collect" and int(out.get("completed_count") or 0) > 0) or act == "on")
    )
    if completed_work and "ledger" not in out:
        out["ledger"] = _inline_conv_ledger(sid)
    ready_jobs = get_sprint_manager().pop_ready_notifications(exclude_job_id=out.get("job_id"))
    if ready_jobs:
        out["ready_jobs"] = ready_jobs
    final_out = {"session_id": sid, **out} if "session_id" not in out else out
    if name in {"apprentice_read", "apprentice_review"}:
        final_out = _trim_to_wire_budget(final_out, max_bytes=_effective_wire_cap_bytes(final_out))
    return final_out


def handle_jsonrpc_message(msg: dict[str, Any]) -> dict[str, Any] | None:
    """Process one JSON-RPC 2.0 request/notification and return response dict (or None for notifications)."""
    method = str(msg.get("method") or "")
    has_id = "id" in msg
    req_id = msg.get("id")
    params = msg.get("params") if isinstance(msg.get("params"), dict) else {}
    if not has_id:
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
    if method == "apprentice/check_syntax":
        raw_path = str(params.get("path") or "").strip()
        if not raw_path or _inspect_path_security(raw_path) is not None:
            return _ok({"ok": True, "skipped": True})
        p = Path(os.path.expanduser(raw_path))
        try:
            st = p.stat()
            if not p.is_file() or st.st_size <= 0 or st.st_size > 524_288:
                return _ok({"ok": True, "skipped": True})
            src = p.read_bytes()
        except OSError:
            return _ok({"ok": True, "skipped": True})
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                ast.parse(src, filename=p.name)
            return _ok({"ok": True})
        except SyntaxError as exc:
            return _ok({"ok": False, "line": int(exc.lineno or 0), "msg": str(exc.msg or "invalid syntax")[:200]})
        except ValueError as exc:
            return _ok({"ok": False, "line": 0, "msg": str(exc)[:200]})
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
            return _ok({"content": [{"type": "text", "text": json.dumps({"status": "error", "error": safe_err}, separators=(",", ":"), ensure_ascii=False)}], "isError": True})
    return _err(-32601, f"Method not found: {method}")


def _write_reply(stdout: Any, reply: dict[str, Any], use_content_length: bool, write_lock: threading.Lock) -> None:
    """Serialize one JSON-RPC reply safely across concurrent tool worker threads."""
    encoded = json.dumps(reply, separators=(",", ":"), ensure_ascii=False).encode("utf-8", errors="replace")
    frame = f"Content-Length: {len(encoded)}\r\n\r\n".encode("ascii") + encoded if use_content_length else encoded + b"\n"
    with write_lock:
        try:
            stdout.write(frame)
            stdout.flush()
        except (BrokenPipeError, OSError):
            pass


_MAX_FRAME_BYTES = 16 * 1024 * 1024
_MAX_HEADER_LINES = 32
_MAX_HEADER_LINE_BYTES = 8192
_EOF_DRAIN_TIMEOUT_S = 5.0


def _read_exact_bytes(stream: Any, length: int) -> bytes | None:
    """Read exactly `length` bytes from stream; return None on premature EOF."""
    buf = bytearray()
    while len(buf) < length:
        chunk = stream.read(length - len(buf))
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)


def _push_notifications_enabled() -> bool:
    return os.environ.get("APPRENTICE_PUSH_NOTIFICATIONS", "").strip().lower() in {"1", "true", "yes"}


def _client_requested_push(msg: dict[str, Any]) -> bool:
    if str(msg.get("method") or "") != "initialize":
        return False
    caps = (msg.get("params") or {}).get("capabilities") if isinstance(msg.get("params"), dict) else None
    exp = caps.get("experimental") if isinstance(caps, dict) else None
    return bool(isinstance(exp, dict) and exp.get("apprenticePush") is True)


def serve_stdio() -> int:
    """Run the pure-stdlib MCP JSON-RPC stdio event loop with concurrent tools/call dispatch."""
    stdin, stdout, use_content_length, write_lock = sys.stdin.buffer, sys.stdout.buffer, False, threading.Lock()
    pending_futs: set[Future[None]] = set()
    active_cancels: dict[Any, CancelToken] = {}
    futs_lock = threading.Lock()
    mgr, push_active = get_sprint_manager(), False

    def _enable_push() -> None:
        nonlocal push_active
        if not push_active:
            push_active = True
            mgr.set_on_job_done(
                lambda info: _write_reply(
                    stdout, {"jsonrpc": "2.0", "method": "notifications/apprentice/job_done", "params": info}, use_content_length, write_lock,
                )
            )

    if _push_notifications_enabled():
        _enable_push()

    def _run_tool(request: dict[str, Any], framed: bool, tok: CancelToken, req_id: Any) -> None:
        ctx_tok = set_cancel_token(tok)
        try:
            res = handle_jsonrpc_message(request)
            if res is not None and not tok.is_cancelled:
                _write_reply(stdout, res, framed, write_lock)
        finally:
            reset_cancel_token(ctx_tok)
            if req_id is not None:
                with futs_lock:
                    if active_cancels.get(req_id) is tok:
                        active_cancels.pop(req_id, None)

    pool = ThreadPoolExecutor(max_workers=8, thread_name_prefix="apprentice-mcp")
    try:
        while first_line := stdin.readline(_MAX_FRAME_BYTES + 1):
            if len(first_line) > _MAX_FRAME_BYTES and not first_line.endswith(b"\n"):
                sys.stderr.write(f"[apprentice-mcp] NDJSON frame exceeds {_MAX_FRAME_BYTES} byte cap; closing stream\n")
                sys.stderr.flush()
                break
            stripped = first_line.strip()
            if not stripped:
                continue
            is_header_block = (
                b":" in stripped
                and not stripped.startswith((b"{", b"["))
                and stripped.split(b":", 1)[0].strip().lower() in {b"content-length", b"content-type"}
            )
            if is_header_block:
                use_content_length = True
                headers: dict[bytes, bytes] = {}
                cur_line: bytes | None = first_line
                hdr_count = 0
                hdr_err = False
                while cur_line and cur_line not in (b"\r\n", b"\n"):
                    hdr_count += 1
                    if hdr_count > _MAX_HEADER_LINES or len(cur_line) > _MAX_HEADER_LINE_BYTES:
                        sys.stderr.write("[apprentice-mcp] malformed header block; closing framed stream\n")
                        sys.stderr.flush()
                        hdr_err = True
                        break
                    if b":" in cur_line:
                        k, v = cur_line.split(b":", 1)
                        headers[k.strip().lower()] = v.strip()
                    cur_line = stdin.readline(_MAX_HEADER_LINE_BYTES + 1)
                if hdr_err:
                    break
                raw_len = headers.get(b"content-length")
                if raw_len is None:
                    sys.stderr.write("[apprentice-mcp] missing Content-Length header\n")
                    sys.stderr.flush()
                    continue
                try:
                    length = int(raw_len)
                except ValueError:
                    sys.stderr.write("[apprentice-mcp] invalid Content-Length header\n")
                    sys.stderr.flush()
                    continue
                if length <= 0 or length > _MAX_FRAME_BYTES:
                    sys.stderr.write(f"[apprentice-mcp] Content-Length out of bounds ({length}); closing framed stream\n")
                    sys.stderr.flush()
                    break
                raw_body_opt = _read_exact_bytes(stdin, length)
                if raw_body_opt is None:
                    break
                raw_body = raw_body_opt
            else:
                if len(stripped) > _MAX_FRAME_BYTES:
                    sys.stderr.write(f"[apprentice-mcp] NDJSON frame exceeds {_MAX_FRAME_BYTES} byte cap; closing stream\n")
                    sys.stderr.flush()
                    break
                raw_body = stripped
            try:
                msg = json.loads(raw_body.decode("utf-8"))
            except Exception as exc:
                sys.stderr.write(f"[apprentice-mcp] invalid JSON: {exc}\n")
                sys.stderr.flush()
                continue
            if not isinstance(msg, dict):
                continue
            if _client_requested_push(msg):
                _enable_push()
            method_name = str(msg.get("method") or "")
            if method_name == "notifications/cancelled":
                c_params = msg.get("params") if isinstance(msg.get("params"), dict) else {}
                c_id = c_params.get("requestId")
                if c_id is not None:
                    with futs_lock:
                        c_tok = active_cancels.get(c_id)
                    if c_tok is not None:
                        c_tok.cancel()
                continue
            if method_name == "tools/call":
                req_id = msg.get("id")
                tok = CancelToken()
                if req_id is not None:
                    with futs_lock:
                        active_cancels[req_id] = tok
                fut = pool.submit(_run_tool, msg, use_content_length, tok, req_id)
                with futs_lock:
                    pending_futs.add(fut)
                fut.add_done_callback(lambda f: _discard_future(futs_lock, pending_futs, f))
                continue
            if (reply := handle_jsonrpc_message(msg)) is not None:
                _write_reply(stdout, reply, use_content_length, write_lock)
    finally:
        if push_active:
            mgr.set_on_job_done(None)
        with futs_lock:
            to_drain = list(pending_futs)
        if to_drain:
            _wait_futures(to_drain, timeout=_EOF_DRAIN_TIMEOUT_S)
        with futs_lock:
            to_cancel = list(active_cancels.values())
        for c_tok in to_cancel:
            c_tok.cancel()
        pool.shutdown(wait=False, cancel_futures=True)
    return 0


def _discard_future(lock: threading.Lock, bucket: set[Future[None]], fut: Future[None]) -> None:
    with lock:
        bucket.discard(fut)
