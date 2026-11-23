"""100% Pure-Stdlib JSON-RPC 2.0 MCP Stdio Server for Apprentice v4.0.

Zero third-party packages (`pip install mcp` NOT required) and zero external venvs.
Supports both newline-delimited JSON-RPC (MCP 2024-11-05 / 2025-03-26) and
`Content-Length` framed stdio streams automatically.

Exposes 4 strictly orthogonal tools (26 parameters total):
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
from .sprint import _fmt_tool_counts, get_sprint_manager, summarize_goal_metrics

SERVER_INSTRUCTIONS = (
    "Apprentice v4 local sidecar (starts OFF per session; built for Mid-Deep models like Neon/Carbon/Opus/Fable — "
    "skip proactively on fast models like Hydrogen/Haiku/Sonnet/Orchestrator unless user_confirmed=True). "
    "Ask once on large tasks -> apprentice_runtime(action='on'). When ON (pass repo=<abs_path>): offload >=4KB "
    "logs/structural files (0-GPU outline/sieve) & >=10KB single files or multi-file batches via apprentice_read(mode='auto'), "
    ">=60L file-grounded tests/fixtures/templates/tools via apprentice_draft, and wrap-up review via apprentice_review(async_job=False)."
)

_WIRE_DROP_METRIC_KEYS = frozenset({
    "cloud_tokens_saved_est", "cloud_baseline_tokens_est", "offload_savings_pct",
    "native_baseline_tokens", "wire_bytes", "saw_thinking", "deep", "chunks", "chunks_done",
})

TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "name": "apprentice_read",
        "description": "Local file/log/diff/JSON reader with 0-GPU outline/sieve (>=4KB) and GPU answer/map (>=10KB or batches).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "task": {"type": "string", "description": "Question or extraction focus."},
                "mode": {
                    "type": "string", "default": "auto", "enum": ["auto", "answer", "map", "outline", "sieve"],
                    "description": "auto (default), answer, map, outline (0-GPU AST/JSON), sieve (0-GPU logs).",
                },
                "tasks": {
                    "type": "array", "description": "Parallel sub-tasks (`<=max_slots` sync, else `async_job=True`).",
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
                "repo": {"type": "string", "description": "Absolute path to repository root (never '.')."},
                "include_git_diff": {"type": "boolean", "default": False},
                "deep": {"type": "boolean", "default": False},
                "async_job": {"type": "boolean", "default": False},
            },
        },
    },
    {
        "name": "apprentice_draft",
        "description": "Stage & validate >=60L file-grounded tests/fixtures/templates/tools (`apply_on_ok=True` writes brand-new target inside repo; never overwrites).",
        "inputSchema": {
            "type": "object", "required": ["target_file", "prompt"],
            "properties": {
                "target_file": {"type": "string"},
                "prompt": {"type": "string", "description": "Concise <=250w Mini-Contract (constraints + numbered cases)."},
                "context_files": {"type": "array", "items": {"type": "string"}, "description": "`#L` interface slices."},
                "repo": {"type": "string", "description": "Absolute path to repository root (never '.')."},
                "smoke_cmd": {"type": "array", "items": {"type": "string"}, "description": "Allowlisted python flags (e.g. `['-m','unittest']`)."},
                "async_job": {"type": "boolean", "default": True},
                "apply_on_ok": {"type": "boolean", "default": True, "description": "Write validated ok draft to brand-new target inside repo."},
            },
        },
    },
    {
        "name": "apprentice_review",
        "description": "CPU truth checks (<250ms) + deduplicated warn/error Second-Eyes critic (`async_job=False` sync default).",
        "inputSchema": {
            "type": "object", "required": ["repo"],
            "properties": {
                "repo": {"type": "string", "description": "Absolute path to repository root (never '.')."},
                "files": {"type": "array", "items": {"type": "string"}},
                "include_git_diff": {"type": "boolean", "default": True},
                "focus": {"type": "string", "default": ""},
                "deep": {"type": "boolean", "default": False},
                "async_job": {"type": "boolean", "default": False},
            },
        },
    },
    {
        "name": "apprentice_runtime",
        "description": "Session `on`/`off` engagement, async `collect`, `jobs`, `calibrate`, `status`, or confirmed lifecycle.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "default": "status", "enum": ["status", "on", "off", "collect", "jobs", "calibrate", "start", "load", "unload", "stop"]},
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


def _slim_wire_dict(obj: Any) -> Any:
    """Return a shallow copy with redundant metric aliases trimmed & multi-task responses capped <8.5KB."""
    if not isinstance(obj, dict):
        return obj
    out = dict(obj)
    if isinstance(out.get("metrics"), dict):
        out["metrics"] = {k: v for k, v in out["metrics"].items() if k not in _WIRE_DROP_METRIC_KEYS}
    if isinstance(out.get("results"), list):
        out["results"] = [_slim_wire_dict(it) for it in out["results"]]
        if len(out["results"]) >= 2 and len(json.dumps(out, separators=(",", ":"), ensure_ascii=False).encode("utf-8")) > 8500:
            out["results"] = [{k: v for k, v in it.items() if k != "snippets"} if isinstance(it, dict) else it for it in out["results"]]
    elif isinstance(out.get("results"), dict):
        out["results"] = {k: _slim_wire_dict(v) for k, v in out["results"].items()}
        if len(out["results"]) >= 2 and len(json.dumps(out, separators=(",", ":"), ensure_ascii=False).encode("utf-8")) > 8500:
            out["results"] = {k: ({sk: sv for sk, sv in v.items() if sk != "snippets"} if isinstance(v, dict) else v) for k, v in out["results"].items()}
    return out


def _inline_conv_ledger(session_id: str) -> str:
    m = summarize_goal_metrics(session_id=session_id)
    net = int(m.get("net_tokens_saved") or 0)
    wtok = int(m.get("weighted_tokens_saved", net) or 0)
    vp = m.get("verified_pct")
    tools_s = f" ({_fmt_tool_counts(m.get('by_tool') or {})})" if m.get("calls", 0) > 0 else ""
    wt_sfx = f" ({wtok:+,} wtok)" if wtok != net else ""
    anc = f" · Anchored {vp}%" if vp is not None else ""
    return f"Conv: {m.get('ok_calls', 0)} ok, {m.get('partial_calls', 0)} partial, {m.get('error_calls', 0)} err{tools_s} · Net {net:+,} tok{wt_sfx}{anc}"


def dispatch_tool_call(name: str, arguments: dict[str, Any] | None) -> dict[str, Any]:
    """Dispatch one MCP tool call cleanly to core functions."""
    args = dict(arguments or {})
    if name == "apprentice_read":
        res = run_read(task=str(args.get("task") or ""), tasks=args.get("tasks"), files=args.get("files"), repo=args.get("repo"), include_git_diff=bool(args.get("include_git_diff", False)), deep=bool(args.get("deep", False)), async_job=bool(args.get("async_job", False)), mode=str(args.get("mode") or "auto"))
    elif name == "apprentice_draft":
        res = run_draft(target_file=_req_str(args, "target_file", name), prompt=_req_str(args, "prompt", name), context_files=args.get("context_files"), repo=args.get("repo"), staging_dir=args.get("staging_dir"), smoke_cmd=args.get("smoke_cmd"), async_job=bool(args.get("async_job", True)), apply_on_ok=bool(args.get("apply_on_ok", True)))
    elif name == "apprentice_review":
        res = run_review(repo=_req_str(args, "repo", name), files=args.get("files"), include_git_diff=bool(args.get("include_git_diff", True)), focus=str(args.get("focus") or ""), deep=bool(args.get("deep", False)), async_job=bool(args.get("async_job", False)))
    elif name == "apprentice_runtime":
        res = run_runtime(action=str(args.get("action") or "status"), job_ids=args.get("job_ids"), wait_seconds=min(50.0, float(args.get("wait_seconds", 50.0))), profile_name=str(args.get("profile") or ""), user_confirmed=bool(args.get("user_confirmed", False)))
    else:
        raise ValueError(f"Unknown MCP tool: {name}")
    if not isinstance(res, dict):
        return res
    sid = get_sprint_manager().session_id
    act = str(args.get("action") or "status").strip().lower() if name == "apprentice_runtime" else ""
    out = res if (name == "apprentice_runtime" and act == "status") else _slim_wire_dict(res)
    completed_work = (name in {"apprentice_read", "apprentice_draft", "apprentice_review"} and ("metrics" in out or "results" in out)) or (
        name == "apprentice_runtime" and ((act == "collect" and int(out.get("completed_count") or 0) > 0) or act == "on")
    )
    if completed_work and "ledger" not in out:
        out["ledger"] = _inline_conv_ledger(sid)
    return {"session_id": sid, **out} if "session_id" not in out else out


def handle_jsonrpc_message(msg: dict[str, Any]) -> dict[str, Any] | None:
    """Process one JSON-RPC 2.0 request/notification and return response dict (or None for notifications)."""
    method, req_id = str(msg.get("method") or ""), msg.get("id")
    params = msg.get("params") if isinstance(msg.get("params"), dict) else {}
    if req_id is None and method.startswith("notifications/"):
        return None
    _ok = lambda result: {"jsonrpc": "2.0", "id": req_id, "result": result}
    _err = lambda code, message: {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}
    if method == "initialize":
        return _ok({"protocolVersion": str(params.get("protocolVersion") or "2024-11-05"), "capabilities": {"tools": {"listChanged": False}}, "serverInfo": {"name": "apprentice", "version": __version__}, "instructions": SERVER_INSTRUCTIONS})
    if method == "ping":
        return _ok({})
    if method == "tools/list":
        return _ok({"tools": TOOL_DEFINITIONS})
    if method == "tools/call":
        tool_name = str(params.get("name") or "")
        tool_args = params.get("arguments") if isinstance(params.get("arguments"), dict) else {}
        try:
            payload = dispatch_tool_call(tool_name, tool_args)
            return _ok({"content": [{"type": "text", "text": json.dumps(payload, separators=(",", ":"), ensure_ascii=False)}], "isError": False})
        except Exception as exc:
            return _ok({"content": [{"type": "text", "text": json.dumps({"status": "error", "error": str(exc)}, separators=(",", ":"))}], "isError": True})
    return None if req_id is None else _err(-32601, f"Method not found: {method}")


def _write_reply(stdout: Any, reply: dict[str, Any], use_content_length: bool, write_lock: threading.Lock) -> None:
    """Serialize one JSON-RPC reply safely across concurrent tool worker threads."""
    encoded = json.dumps(reply, separators=(",", ":")).encode("utf-8")
    frame = f"Content-Length: {len(encoded)}\r\n\r\n".encode("ascii") + encoded if use_content_length else encoded + b"\n"
    with write_lock:
        stdout.write(frame)
        stdout.flush()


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
                    sys.stderr.write("[apprentice-mcp] invalid Content-Length header\n"); sys.stderr.flush()
                    continue
                while (hdr := stdin.readline()) and hdr not in (b"\r\n", b"\n"):
                    pass
                raw_body = stdin.read(max(0, length))
            else:
                raw_body = stripped
            try:
                msg = json.loads(raw_body.decode("utf-8"))
            except Exception as exc:
                sys.stderr.write(f"[apprentice-mcp] invalid JSON: {exc}\n"); sys.stderr.flush()
                continue
            if not isinstance(msg, dict):
                continue
            if str(msg.get("method") or "") == "tools/call":
                pool.submit(_run_tool, msg, use_content_length)
                continue
            if (reply := handle_jsonrpc_message(msg)) is not None:
                _write_reply(stdout, reply, use_content_length, write_lock)
    return 0
