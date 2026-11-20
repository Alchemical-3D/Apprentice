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
    "Apprentice v3.0 — Portable Local Sidecar. "
    "Use apprentice_read for fast file/log/diff maps (and 1-turn parallel `tasks=[...]` sprints), "
    "apprentice_draft for isolated scratch code/tests with syntax+smoke verification, "
    "apprentice_review for CPU truth checks + fast STANDARD Second-Eyes critique, and "
    "apprentice_runtime for live status, Tier S/M/L calibration, sprint `collect`, and confirmed lifecycle."
)

TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "name": "apprentice_read",
        "description": (
            "Map, extract, or sieve files, #L slices, logs, or git diffs into compact line-anchored JSON. "
            "Pass `tasks=[...]` for 1-turn Agile-Sprint parallel fan-out (<= max_slots sync; set `async_job=True` for larger batches)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "task": {"type": "string", "description": "Extraction/summary question (optional when `tasks` is set)."},
                "tasks": {
                    "type": "array",
                    "description": "Optional list of sub-tasks `{task, files, repo, include_git_diff, deep}` for parallel fan-out (<= max_slots sync, else async_job=True).",
                    "items": {"type": "object"},
                },
                "files": {"type": "array", "items": {"type": "string"}, "description": "File paths or `path#Lstart-Lend` slices."},
                "repo": {"type": "string", "description": "Target repository root directory."},
                "include_git_diff": {"type": "boolean", "default": False},
                "deep": {"type": "boolean", "default": False, "description": "Opt-in HIGH reasoning (Tier M/L only). Default False = fast STANDARD."},
                "async_job": {"type": "boolean", "default": False, "description": "Run in background sprint pool; retrieve via apprentice_runtime(action='collect')."},
            },
        },
    },
    {
        "name": "apprentice_draft",
        "description": (
            "Draft paired >=80-line standalone tests, fixtures, templates, or scratch scripts outside live repos "
            "(`async_job=True` default) with syntax + optional smoke check. Use a 4-point Mini-Contract: "
            "#L interface+style slices, hard constraints, numbered cases, and smoke_cmd."
        ),
        "inputSchema": {
            "type": "object",
            "required": ["target_file", "prompt"],
            "properties": {
                "target_file": {"type": "string", "description": "Output filename (staged safely in isolated staging_dir)."},
                "prompt": {"type": "string", "description": "Mini-Contract spec: hard constraints (framework/isolation) + numbered acceptance cases."},
                "context_files": {"type": "array", "items": {"type": "string"}, "description": "Compact `#L` interface slices + short style header (fits 1 chunk)."},
                "repo": {"type": "string", "description": "Optional repository root for relative context_files and PYTHONPATH."},
                "smoke_cmd": {"description": "Deterministic smoke check args (e.g. `['-m', 'unittest']` or `['--self-test']`)."},
                "async_job": {"type": "boolean", "default": True},
            },
        },
    },
    {
        "name": "apprentice_review",
        "description": (
            "Second-Eyes verification: runs deterministic CPU checks (<250ms: AST, secrets, optional Homunculus oracles) "
            "plus a fast STANDARD structured critic by default (`async_job=True`)."
        ),
        "inputSchema": {
            "type": "object",
            "required": ["repo"],
            "properties": {
                "repo": {"type": "string", "description": "Target repository root directory."},
                "files": {"type": "array", "items": {"type": "string"}, "description": "Files or `#L` slices to verify alongside diff."},
                "include_git_diff": {"type": "boolean", "default": True},
                "focus": {"type": "string", "default": "", "description": "Optional specific risk or invariant focus."},
                "deep": {"type": "boolean", "default": False, "description": "Opt-in HIGH reasoning critic (Tier M/L only)."},
                "async_job": {"type": "boolean", "default": True},
            },
        },
    },
    {
        "name": "apprentice_runtime",
        "description": (
            "Inspect live local model/Tier/goal metrics (`status`), barrier-wait async sprint jobs (`collect`), "
            "micro-calibrate speed (`calibrate`), or run user-confirmed lifecycle (`start`/`load`/`unload`)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "default": "status",
                    "enum": ["status", "collect", "jobs", "calibrate", "start", "load", "unload", "stop"],
                },
                "job_ids": {"type": "array", "items": {"type": "string"}},
                "wait_seconds": {"type": "number", "default": 60.0},
                "profile": {"type": "string", "default": ""},
                "user_confirmed": {"type": "boolean", "default": False},
            },
        },
    },
]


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
        )
    if name == "apprentice_draft":
        return run_draft(
            target_file=str(args["target_file"]),
            prompt=str(args["prompt"]),
            context_files=args.get("context_files"),
            repo=args.get("repo"),
            staging_dir=args.get("staging_dir"),
            smoke_cmd=args.get("smoke_cmd"),
            async_job=bool(args.get("async_job", True)),
        )
    if name == "apprentice_review":
        return run_review(
            repo=str(args["repo"]),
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
            wait_seconds=float(args.get("wait_seconds", 60.0)),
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
                    "content": [{"type": "text", "text": json.dumps(payload, indent=2)}],
                    "isError": False,
                }
            )
        except Exception as exc:
            return _ok(
                {
                    "content": [{"type": "text", "text": json.dumps({"status": "error", "error": str(exc)})}],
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
                length = int(stripped.split(b":", 1)[1].strip())
                # Consume remaining headers until blank line
                while True:
                    hdr = stdin.readline()
                    if not hdr or hdr in (b"\r\n", b"\n"):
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

            reply = handle_jsonrpc_message(msg)
            if reply is not None:
                _write_reply(stdout, reply, use_content_length, write_lock)

    return 0
