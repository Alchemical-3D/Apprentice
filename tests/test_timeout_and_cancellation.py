"""Tests for budget-coupled Pi timeouts and end-to-end MCP request cancellation."""
from __future__ import annotations

import http.server
import io
import json
import os
import shutil
import subprocess
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from apprentice import backends, mcp_stdio, sprint

REPO_ROOT = Path(__file__).resolve().parents[1]


class _BlockingHandler(http.server.BaseHTTPRequestHandler):
    started: threading.Event | None = None
    release: threading.Event | None = None

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length") or 0)
        if length > 0:
            self.rfile.read(length)
        if self.started is not None:
            self.started.set()
        if self.release is not None:
            self.release.wait(timeout=10.0)
        try:
            body = b'{"ok": true}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        except OSError:
            pass

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return


class TestTimeoutAndCancellation(unittest.TestCase):
    def test_status_exposes_sync_turn_budget_s(self) -> None:
        with mock.patch.dict(os.environ, {"APPRENTICE_SYNC_BUDGET_S": "125"}, clear=False):
            with mock.patch.object(sprint, "_default_discover_backend", return_value=mock.MagicMock(
                state="OFFLINE", tier="0-GPU", to_view_dict=lambda: {"state": "OFFLINE", "tier": "0-GPU"},
            )):
                res = sprint.execute_runtime(action="status", session_id="SES-test-budget")
        self.assertEqual(res.get("status"), "ok")
        self.assertEqual(res.get("sync_turn_budget_s"), 125.0)

    def test_http_json_aborts_live_socket_on_cancel_token(self) -> None:
        started = threading.Event()
        release = threading.Event()
        handler_cls = type(
            "_LocalBlockingHandler",
            (_BlockingHandler,),
            {"started": started, "release": release},
        )
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
        port = server.server_address[1]
        srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
        srv_thread.start()
        try:
            tok = backends.CancelToken()
            err_box: list[BaseException] = []

            def _worker() -> None:
                ctx = backends.set_cancel_token(tok)
                try:
                    backends.http_json(f"http://127.0.0.1:{port}/v1/chat/completions", {"hello": "world"}, timeout_s=10.0)
                except BaseException as exc:  # noqa: BLE001
                    err_box.append(exc)
                finally:
                    backends.reset_cancel_token(ctx)

            t0 = time.monotonic()
            th = threading.Thread(target=_worker, daemon=True)
            th.start()
            self.assertTrue(started.wait(timeout=2.0), "mock server never received request")
            tok.cancel()
            th.join(timeout=2.0)
            elapsed = time.monotonic() - t0
            self.assertFalse(th.is_alive(), "http_json did not abort promptly on cancel")
            self.assertLess(elapsed, 2.0)
            self.assertEqual(len(err_box), 1)
            self.assertIsInstance(err_box[0], backends.RequestCancelledError)
        finally:
            release.set()
            server.shutdown()
            server.server_close()

    def test_mcp_stdio_handles_notifications_cancelled_and_suppresses_reply(self) -> None:
        r_fd, w_fd = os.pipe()
        in_stream = os.fdopen(r_fd, "rb", buffering=0)
        out_buf = io.BytesIO()
        tool_entered = threading.Event()
        tool_cancelled = threading.Event()

        def _fake_dispatch(name: str, args: dict[str, object]) -> dict[str, object]:
            tok = backends.get_cancel_token()
            tool_entered.set()
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline:
                if tok is not None and tok.is_cancelled:
                    tool_cancelled.set()
                    return {"status": "cancelled"}
                time.sleep(0.01)
            return {"status": "ok"}

        def _feed() -> None:
            try:
                os.write(w_fd, (json.dumps({
                    "jsonrpc": "2.0", "id": 42, "method": "tools/call",
                    "params": {"name": "apprentice_read", "arguments": {}},
                }) + "\n").encode("utf-8"))
                tool_entered.wait(timeout=2.0)
                os.write(w_fd, (json.dumps({
                    "jsonrpc": "2.0", "method": "notifications/cancelled",
                    "params": {"requestId": 42, "reason": "client_abort"},
                }) + "\n").encode("utf-8"))
                tool_cancelled.wait(timeout=2.0)
                os.write(w_fd, (json.dumps({"jsonrpc": "2.0", "id": 43, "method": "ping", "params": {}}) + "\n").encode("utf-8"))
            finally:
                os.close(w_fd)

        feeder = threading.Thread(target=_feed, daemon=True)
        feeder.start()
        fake_stdin = mock.MagicMock(buffer=in_stream)
        fake_stdout = mock.MagicMock(buffer=out_buf)
        try:
            with mock.patch.object(mcp_stdio, "dispatch_tool_call", side_effect=_fake_dispatch), \
                 mock.patch.object(mcp_stdio.sys, "stdin", fake_stdin), \
                 mock.patch.object(mcp_stdio.sys, "stdout", fake_stdout):
                rc = mcp_stdio.serve_stdio()
        finally:
            feeder.join(timeout=2.0)
            in_stream.close()

        self.assertEqual(rc, 0)
        self.assertTrue(tool_cancelled.is_set(), "CancelToken was not triggered by notifications/cancelled")
        replies = [json.loads(line) for line in out_buf.getvalue().decode("utf-8").splitlines() if line.strip()]
        ids = [r.get("id") for r in replies]
        self.assertNotIn(42, ids, "Cancelled request 42 must not emit a late JSON-RPC reply")
        self.assertIn(43, ids, "Subsequent ping request 43 must still succeed")

    def test_pi_policy_sync_timeout_and_worker_cancel_notification(self) -> None:
        node = shutil.which("node")
        if not node:
            self.skipTest("node not installed")
        policy_path = (REPO_ROOT / "clients" / "pi" / "policy.ts").as_posix()
        worker_path = (REPO_ROOT / "clients" / "pi" / "worker.ts").as_posix()
        with tempfile.TemporaryDirectory(prefix="pi-cancel-test-") as tmp:
            fake_server = Path(tmp) / "fake_mcp.py"
            seen_log = Path(tmp) / "seen.jsonl"
            fake_server.write_text(
                "import json, sys, time\n"
                f"log = open({str(seen_log)!r}, 'a', encoding='utf-8')\n"
                "for line in sys.stdin:\n"
                "    line = line.strip()\n"
                "    if not line: continue\n"
                "    msg = json.loads(line)\n"
                "    log.write(json.dumps(msg) + '\\n'); log.flush()\n"
                "    m = msg.get('method')\n"
                "    if m == 'initialize':\n"
                "        sys.stdout.write(json.dumps({'jsonrpc':'2.0','id':msg['id'],'result':{'capabilities':{}}}) + '\\n'); sys.stdout.flush()\n"
                "    elif m == 'ping':\n"
                "        sys.stdout.write(json.dumps({'jsonrpc':'2.0','id':msg['id'],'result':{}}) + '\\n'); sys.stdout.flush()\n"
                "    elif m == 'tools/call':\n"
                "        pass  # deliberately stall until client aborts or times out\n",
                encoding="utf-8",
            )
            probe = Path(tmp) / "probe.mjs"
            probe.write_text(
                "import assert from 'node:assert/strict';\n"
                "import fs from 'node:fs';\n"
                f"import {{ SessionPolicy }} from 'file://{policy_path}';\n"
                f"import {{ ApprenticeWorker }} from 'file://{worker_path}';\n"
                f"const pol = new SessionPolicy({tmp!r});\n"
                "assert.equal(pol.syncGpuCallTimeoutMs(), 120000);\n"
                "pol.recordWorkerResult({ status: 'ok', tier: 'L', sync_turn_budget_s: 150 });\n"
                "assert.equal(pol.syncGpuCallTimeoutMs(), 180000);\n"
                "pol.recordWorkerResult({ status: 'ok', tier: 'L', sync_turn_budget_s: 30 });\n"
                "assert.equal(pol.syncGpuCallTimeoutMs(), 90000);\n"
                # Verify worker emits notifications/cancelled on timeout and abort
                "const w = new ApprenticeWorker({ repoRoot: process.cwd(), pythonBin: 'python3', cacheDir: "
                f"{tmp!r}"
                " });\n"
                # Override spawn command by pointing worker child to fake_mcp.py via private spawn test
                "const { spawn } = await import('node:child_process');\n"
                f"const child = spawn('python3', ['-u', {str(fake_server)!r}], {{ stdio: ['pipe', 'pipe', 'pipe'] }});\n"
                "w.child = child;\n"
                "w.initialized = true;\n"
                "let timedOut = false;\n"
                "try { await w.callTool('apprentice_read', {}, { timeoutMs: 120, retryOnCrash: false }); } catch (e) { timedOut = String(e).includes('timed out'); }\n"
                "assert.equal(timedOut, true);\n"
                "const ac = new AbortController();\n"
                "setTimeout(() => ac.abort(), 80);\n"
                "let aborted = false;\n"
                "try { await w.callTool('apprentice_read', {}, { signal: ac.signal, timeoutMs: 5000, retryOnCrash: false }); } catch (e) { aborted = String(e).includes('aborted'); }\n"
                "assert.equal(aborted, true);\n"
                "await new Promise((r) => setTimeout(r, 150));\n"
                "child.kill('SIGTERM');\n"
                f"const lines = fs.readFileSync({str(seen_log)!r}, 'utf8').trim().split('\\n').map((l) => JSON.parse(l));\n"
                "const cancels = lines.filter((m) => m.method === 'notifications/cancelled');\n"
                "assert.equal(cancels.length, 2, 'Expected 2 notifications/cancelled messages, got ' + JSON.stringify(lines));\n"
                "assert.ok(String(cancels[0].params.reason).startsWith('timeout_'));\n"
                "assert.equal(cancels[1].params.reason, 'client_abort');\n"
                "console.log('OK_PI_TIMEOUT_AND_CANCEL');\n",
                encoding="utf-8",
            )
            proc = subprocess.run([node, str(probe)], capture_output=True, text=True, timeout=15)
            self.assertEqual(proc.returncode, 0, msg=f"stdout={proc.stdout}\nstderr={proc.stderr}")
            self.assertIn("OK_PI_TIMEOUT_AND_CANCEL", proc.stdout)


if __name__ == "__main__":
    unittest.main()
