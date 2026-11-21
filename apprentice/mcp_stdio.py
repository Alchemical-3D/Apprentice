"""100% Pure-Stdlib JSON-RPC 2.0 MCP Stdio Server for Apprentice v3.0.

Zero third-party packages (`pip install mcp` NOT required) and zero external venvs.
Supports both newline-delimited JSON-RPC (MCP 2024-11-05 / 2025-03-26) and
`Content-Length` framed stdio streams automatically.

Exposes 4 strictly orthogonal tools (~21 parameters total):
  1. `apprentice_read`
  2. `apprentice_draft`
  3. `apprentice_review`
  4. `apprentice_runtime`
"""
from __future__ import annotations

import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from . import __version__
from .core import run_draft, run_read, run_review, run_runtime

SERVER_INSTRUCTIONS = (
    "Apprentice local sidecar: offload >=4KB files/logs/diffs to apprentice_read(mode='auto') "
    "(0-GPU outline/sieve, 1-turn answer+snippet, or tasks=[]); offload new >=60L tests/fixtures/scripts "
    "to apprentice_draft(async_job=True, returns AST outline); run apprentice_review(async_job=True) "
    "before git commit; collect via apprentice_runtime(action='collect')."
)

TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "name": "apprentice_read",
        "description": "Local file/log/diff reader with CPU outline/sieve and size-adaptive compact anchored output (`>=4KB`).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "task": {"type": "string", "description": "Question or extraction focus."},
                "mode": {
                    "type": "string",
                    "default": "auto",
                    "enum": ["auto", "answer", "map", "outline", "sieve"],
                    "description": "auto (default), answer (1-turn+hunk), map, outline (0-GPU AST), sieve (0-GPU logs).",
                },
                "tasks": {
                    "type": "array",
                    "description": "Parallel sub-tasks (`<=max_slots` sync, else `async_job=True`).",
                    "items": {
                        "type": "object",
                        "properties": {
                            "task": {"type": "string"},
                            "mode": {"type": "string", "enum": ["auto", "answer", "map", "outline", "sieve"]},
                            "files": {"type": "array", "items": {"type": "string"}},
                            "repo": {"type": "string"},
                            "include_git_diff": {"type": "boolean"},
                            "deep": {"type": "boolean"},
                        },
                    },
                },
                "files": {"type": "array", "items": {"type": "string"}, "description": "Paths or `path#Lstart-Lend` slices."},
                "repo": {"type": "string", "description": "Repository root."},
                "include_git_diff": {"type": "boolean", "default": False},
                "deep": {"type": "boolean", "default": False},
                "async_job": {"type": "boolean", "default": False},
            },
        },
    },
    {
        "name": "apprentice_draft",
        "description": "Stage isolated >=60L tests/fixtures/scripts/docs (`async_job=True`) with syntax+smoke check; returns AST `outline` on ok.",
        "inputSchema": {
            "type": "object",
            "required": ["target_file", "prompt"],
            "properties": {
                "target_file": {"type": "string"},
                "prompt": {"type": "string", "description": "Constraints + numbered acceptance cases."},
                "context_files": {"type": "array", "items": {"type": "string"}, "description": "`#L` interface slices."},
                "repo": {"type": "string"},
                "smoke_cmd": {"type": "array", "items": {"type": "string"}, "description": "Allowlisted python flags (e.g. `['-m','unittest']`)."},
                "async_job": {"type": "boolean", "default": True},
            },
        },
    },
    {
        "name": "apprentice_review",
        "description": "CPU truth checks (<250ms) + high-precision warn/error Second-Eyes critic (`async_job=True`).",
        "inputSchema": {
            "type": "object",
            "required": ["repo"],
            "properties": {
                "repo": {"type": "string"},
                "files": {"type": "array", "items": {"type": "string"}},
                "include_git_diff": {"type": "boolean", "default": True},
                "focus": {"type": "string", "default": ""},
                "deep": {"type": "boolean", "default": False},
                "async_job": {"type": "boolean", "default": True},
            },
        },
    },
    {
        "name": "apprentice_runtime",
        "description": "Live status/ledger, async `collect`, `jobs`, `calibrate`, or confirmed lifecycle.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "default": "status",
                    "enum": ["status", "collect", "jobs", "calibrate", "start", "load", "unload", "stop"],
                },
                "job_ids": {"type": "array", "items": {"type": "string"}},
                "wait_seconds": {"type": "number", "default": 50.0},
                "profile": {"type": "string", "default": ""},
                "user_confirmed": {"type": "boolean", "default": False},
            },
        },
    },
]


def _req_str(args: dict[str, Any], key: str, tool: str) -> str:
    val = args.get(key)
    if not isinstance(val, str) or not val.strip():
        raise ValueError(f"{tool} missing required argument `{key}`.")
    return val


def dispatch_tool_call(name: str, arguments: dict[str, Any] | None) -> dict[str, Any]:
    """Dispatch one MCP tool call cleanly to core functions."""
    args = dict(arguments or {})
    if name == "apprentice_read":
        return run_read(
            task=str(args.get("task") or ""),
            tasks=args.get("tasks"),
            files=args.get("files"),
            repo=args.get("repo"),
            include_git_diff=bool(args.get("include_git_diff", False)),
            deep=bool(args.get("deep", False)),
            async_job=bool(args.get("async_job", False)),
            mode=str(args.get("mode") or "auto"),
        )
    if name == "apprentice_draft":
        return run_draft(
            target_file=_req_str(args, "target_file", name),
            prompt=_req_str(args, "prompt", name),
            context_files=args.get("context_files"),
            repo=args.get("repo"),
            staging_dir=args.get("staging_dir"),
            smoke_cmd=args.get("smoke_cmd"),
            async_job=bool(args.get("async_job", True)),
        )
    if name == "apprentice_review":
        return run_review(
            repo=_req_str(args, "repo", name),
            files=args.get("files"),
            include_git_diff=bool(args.get("include_git_diff", True)),
            focus=str(args.get("focus") or ""),
            deep=bool(args.get("deep", False)),
            async_job=bool(args.get("async_job", True)),
        )
    if name == "apprentice_runtime":
        return run_runtime(
            action=str(args.get("action") or "status"),
            job_ids=args.get("job_ids"),
            wait_seconds=min(50.0, float(args.get("wait_seconds", 50.0))),
            profile_name=str(args.get("profile") or ""),
            user_confirmed=bool(args.get("user_confirmed", False)),
        )
    raise ValueError(f"Unknown MCP tool: {name}")


def handle_jsonrpc_message(msg: dict[str, Any]) -> dict[str, Any] | None:
    """Process one JSON-RPC 2.0 request/notification and return response dict (or None for notifications)."""
    method = str(msg.get("method") or "")
    req_id = msg.get("id")
    params = msg.get("params") if isinstance(msg.get("params"), dict) else {}

    # Notifications have no id and expect no reply
    if req_id is None and method.startswith("notifications/"):
        return None

    def _ok(result: Any) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": req_id, "result": result}

    def _err(code: int, message: str) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}

    if method == "initialize":
        client_ver = str(params.get("protocolVersion") or "2024-11-05")
        return _ok(
            {
                "protocolVersion": client_ver,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": "apprentice", "version": __version__},
                "instructions": SERVER_INSTRUCTIONS,
            }
        )

    if method == "ping":
        return _ok({})

    if method == "tools/list":
        return _ok({"tools": TOOL_DEFINITIONS})

    if method == "tools/call":
        tool_name = str(params.get("name") or "")
        tool_args = params.get("arguments") if isinstance(params.get("arguments"), dict) else {}
        try:
            payload = dispatch_tool_call(tool_name, tool_args)
            return _ok(
                {
                    "content": [{"type": "text", "text": json.dumps(payload, separators=(",", ":"), ensure_ascii=False)}],
                    "isError": False,
                }
            )
        except Exception as exc:
            return _ok(
                {
                    "content": [{"type": "text", "text": json.dumps({"status": "error", "error": str(exc)}, separators=(",", ":"))}],
                    "isError": True,
                }
            )

    if req_id is None:
        return None
    return _err(-32601, f"Method not found: {method}")


def _write_reply(
    stdout: Any,
    reply: dict[str, Any],
    use_content_length: bool,
    write_lock: threading.Lock,
) -> None:
    """Serialize one JSON-RPC reply safely across concurrent tool worker threads."""
    encoded = json.dumps(reply, separators=(",", ":")).encode("utf-8")
    frame = (
        f"Content-Length: {len(encoded)}\r\n\r\n".encode("ascii") + encoded
        if use_content_length
        else encoded + b"\n"
    )
    with write_lock:
        stdout.write(frame)
        stdout.flush()


def serve_stdio() -> int:
    """Run the pure-stdlib MCP JSON-RPC stdio event loop with concurrent tools/call dispatch."""
    stdin = sys.stdin.buffer
    stdout = sys.stdout.buffer
    use_content_length = False
    write_lock = threading.Lock()

    def _run_tool(request: dict[str, Any], framed: bool) -> None:
        res = handle_jsonrpc_message(request)
        if res is not None:
            _write_reply(stdout, res, framed, write_lock)

    with ThreadPoolExecutor(max_workers=4, thread_name_prefix="apprentice-mcp") as pool:
        while True:
            first_line = stdin.readline()
            if not first_line:
                break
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
                # Consume remaining headers until blank line
                while True:
                    hdr = stdin.readline()
                    if not hdr or hdr in (b"\r\n", b"\n"):
                        break
                raw_body = stdin.read(max(0, length))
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

            reply = handle_jsonrpc_message(msg)
            if reply is not None:
                _write_reply(stdout, reply, use_content_length, write_lock)

    return 0
