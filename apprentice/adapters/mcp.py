"""Thin pure-stdlib MCP stdio JSON-RPC 2.0 server over the single core router."""

from __future__ import annotations

import json
import os
import sys
from typing import Any, TextIO

from apprentice import __version__
from apprentice.adapters.eval_compat import EvalCompatBridge
from apprentice.core.router import RuntimeState, decide_and_execute

CORE_TOOLS: list[dict[str, Any]] = [
    {
        "name": "apprentice_read",
        "description": "Batch-read multiple files or git diff with optional question-focused extraction.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "repo": {"type": "string", "description": "Absolute workspace path"},
                "paths": {"type": "array", "items": {"type": "string"}, "description": "File paths or globs"},
                "question": {"type": "string", "description": "Specific question to extract"},
                "diff": {"type": "boolean", "description": "Include git diff"},
            },
        },
    },
    {
        "name": "apprentice_sieve",
        "description": "Fold repetitive log or test stream noise while preserving all errors and #L anchors.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "Raw log or command output"},
            },
            "required": ["text"],
        },
    },
    {
        "name": "apprentice_status",
        "description": "Report Apprentice runtime mode, host speed profile, and local sidecar availability.",
        "inputSchema": {"type": "object", "properties": {}},
    },
]


def handle_rpc_message(
    msg: dict[str, Any],
    runtime: RuntimeState,
    compat: EvalCompatBridge,
) -> dict[str, Any] | None:
    req_id = msg.get("id")
    method = str(msg.get("method") or "")
    params = msg.get("params") if isinstance(msg.get("params"), dict) else {}

    if method == "notifications/initialized" or ("id" not in msg and method.startswith("notifications/")):
        return None
    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": "2024-11-05",
                "serverInfo": {"name": "apprentice", "version": __version__},
                "capabilities": {"tools": {}},
            },
        }
    if method == "ping":
        return {"jsonrpc": "2.0", "id": req_id, "result": {}}
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": CORE_TOOLS}}
    if method == "tools/call":
        name = str(params.get("name") or "")
        args = params.get("arguments") if isinstance(params.get("arguments"), dict) else {}
        if name == "apprentice_read":
            payload = decide_and_execute(
                {
                    "action": "read",
                    "repo": args.get("repo") or os.getcwd(),
                    "paths": args.get("paths") or args.get("files") or [],
                    "question": args.get("question") or args.get("task") or "",
                    "diff": bool(args.get("diff") or args.get("include_git_diff")),
                },
                runtime,
            )
        elif name == "apprentice_sieve":
            payload = decide_and_execute({"action": "sieve", "text": args.get("text") or ""}, runtime)
        elif name == "apprentice_status":
            payload = decide_and_execute({"action": "status"}, runtime)
        elif name == "apprentice_review":
            payload = compat.handle_review(args)
        elif name == "apprentice_runtime":
            payload = compat.handle_runtime(args)
        else:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32601, "message": f"Unknown tool: {name}"},
            }
        text_out = str(payload.get("text") or json.dumps(payload, ensure_ascii=False))
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "content": [{"type": "text", "text": text_out}],
                "structuredContent": payload,
                "isError": not bool(payload.get("ok", True)),
            },
        }
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def run_stdio_server(stdin: TextIO | None = None, stdout: TextIO | None = None) -> int:
    in_stream = stdin if stdin is not None else sys.stdin
    out_stream = stdout if stdout is not None else sys.stdout
    runtime = RuntimeState()
    compat = EvalCompatBridge(runtime)
    try:
        for raw_line in in_stream:
            line = raw_line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
                if not isinstance(msg, dict):
                    raise ValueError("JSON-RPC payload must be an object")
                resp = handle_rpc_message(msg, runtime, compat)
            except Exception as exc:  # noqa: BLE001
                resp = {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32700, "message": f"Parse/dispatch error: {exc}"},
                }
            if resp is not None:
                out_stream.write(json.dumps(resp, ensure_ascii=False) + "\n")
                out_stream.flush()
    finally:
        compat.shutdown()
    return 0
