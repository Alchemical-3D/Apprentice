"""Persistent stdio JSONL worker loop serving thin host clients (Pi)."""

from __future__ import annotations

import json
import sys
from typing import TextIO

from apprentice.core.router import RuntimeState, decide_and_execute


def run_worker_loop(stdin: TextIO | None = None, stdout: TextIO | None = None) -> int:
    in_stream = stdin if stdin is not None else sys.stdin
    out_stream = stdout if stdout is not None else sys.stdout
    runtime = RuntimeState()

    for raw_line in in_stream:
        line = raw_line.strip()
        if not line:
            continue
        req_id = None
        try:
            envelope = json.loads(line)
            if not isinstance(envelope, dict):
                raise ValueError("JSONL frame must be an object")
            req_id = envelope.get("id")
            req = envelope.get("req")
            if not isinstance(req, dict):
                raise ValueError("Missing 'req' object")
            if req.get("action") == "shutdown":
                out_stream.write(json.dumps({"id": req_id, "res": {"ok": True, "shutdown": True}}) + "\n")
                out_stream.flush()
                return 0
            res = decide_and_execute(req, runtime)
        except Exception as exc:  # noqa: BLE001 - worker frame boundary must never crash
            res = {"ok": False, "error": f"worker_error: {exc}"}

        out_stream.write(json.dumps({"id": req_id, "res": res}, ensure_ascii=False) + "\n")
        out_stream.flush()
    return 0
