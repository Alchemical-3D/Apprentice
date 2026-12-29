"""Tests for worker JSONL loop, MCP stdio server, eval_compat bridge, CLI, and CI ratchets."""

from __future__ import annotations

import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from apprentice.adapters.cli import main as cli_main
from apprentice.adapters.eval_compat import EvalCompatBridge
from apprentice.adapters.mcp import CORE_TOOLS, handle_rpc_message, run_stdio_server
from apprentice.core.router import RuntimeState, decide_and_execute
from apprentice.core.worker import run_worker_loop
from scripts.check_metrics_drift import run_all_checks


class TestAdaptersAndRatchets(unittest.TestCase):
    def test_worker_handles_valid_malformed_and_shutdown_frames(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            (Path(td) / "hi.py").write_text("X = 7\n", encoding="utf-8")
            frames = "\n".join(
                [
                    json.dumps({"id": 1, "req": {"action": "read", "repo": td, "paths": ["hi.py"]}}),
                    "{not-valid-json",
                    json.dumps({"id": 2, "req": {"action": "shutdown"}}),
                ]
            ) + "\n"
            out = io.StringIO()
            rc = run_worker_loop(io.StringIO(frames), out)
            self.assertEqual(rc, 0)
            lines = [json.loads(ln) for ln in out.getvalue().splitlines() if ln.strip()]
            self.assertEqual(len(lines), 3)
            self.assertTrue(lines[0]["res"]["ok"])
            self.assertIn("X = 7", lines[0]["res"]["text"])
            self.assertFalse(lines[1]["res"]["ok"])
            self.assertTrue(lines[2]["res"]["shutdown"])

    def test_mcp_core_and_eval_compat_async_review_collect(self) -> None:
        rt = RuntimeState(gpu_gate="off")
        compat = EvalCompatBridge(rt)
        try:
            init = handle_rpc_message({"jsonrpc": "2.0", "id": 1, "method": "initialize"}, rt, compat)
            assert init is not None
            self.assertEqual(init["result"]["serverInfo"]["name"], "apprentice")

            tlist = handle_rpc_message({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}, rt, compat)
            assert tlist is not None
            self.assertEqual(len(tlist["result"]["tools"]), len(CORE_TOOLS))

            with tempfile.TemporaryDirectory() as td:
                (Path(td) / "test_mini.py").write_text(
                    "import unittest\nclass T(unittest.TestCase):\n    def test_ok(self): self.assertEqual(2+2, 4)\n",
                    encoding="utf-8",
                )
                sub = handle_rpc_message(
                    {
                        "jsonrpc": "2.0",
                        "id": 3,
                        "method": "tools/call",
                        "params": {
                            "name": "apprentice_review",
                            "arguments": {"repo": td, "focus": "tests:test_mini.py", "async_job": True},
                        },
                    },
                    rt,
                    compat,
                )
                assert sub is not None
                job_id = sub["result"]["structuredContent"]["job_id"]
                self.assertTrue(job_id.startswith("job_"))

                col = handle_rpc_message(
                    {
                        "jsonrpc": "2.0",
                        "id": 4,
                        "method": "tools/call",
                        "params": {
                            "name": "apprentice_runtime",
                            "arguments": {"action": "collect", "job_ids": [job_id], "wait_seconds": 5},
                        },
                    },
                    rt,
                    compat,
                )
                assert col is not None
                jres = col["result"]["structuredContent"]["results"][job_id]
                self.assertTrue(jres["ok"])
                self.assertIn("rc=0", jres["text"])

                # ContainmentError on .env must return valid JSON-RPC result (isError=True) with matching id
                (Path(td) / ".env").write_text("SECRET=abc123\n", encoding="utf-8")
                blk = handle_rpc_message(
                    {
                        "jsonrpc": "2.0",
                        "id": 5,
                        "method": "tools/call",
                        "params": {"name": "apprentice_read", "arguments": {"repo": td, "paths": [".env"]}},
                    },
                    rt,
                    compat,
                )
                assert blk is not None
                self.assertEqual(blk["id"], 5)
                self.assertTrue(blk["result"]["isError"])
                self.assertNotIn("abc123", blk["result"]["content"][0]["text"])

                # Lifecycle action='on' requires explicit user_confirmed=True
                unconf = handle_rpc_message(
                    {
                        "jsonrpc": "2.0",
                        "id": 6,
                        "method": "tools/call",
                        "params": {"name": "apprentice_runtime", "arguments": {"action": "on"}},
                    },
                    rt,
                    compat,
                )
                assert unconf is not None
                self.assertTrue(unconf["result"]["isError"])
                self.assertFalse(unconf["result"]["structuredContent"]["ok"])
        finally:
            compat.shutdown()

    def test_cli_doctor_read_and_review(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            (Path(td) / "demo.txt").write_text("hello world\n", encoding="utf-8")
            (Path(td) / "good.py").write_text("x = 1\n", encoding="utf-8")
            (Path(td) / "bad.py").write_text("def broken(:\n", encoding="utf-8")
            self.assertEqual(cli_main(["doctor", "--json"]), 0)
            self.assertEqual(cli_main(["read", "demo.txt", "--repo", td, "--json"]), 0)
            self.assertEqual(cli_main(["review", "--repo", td, "--no-git-diff", "--gpu-policy", "off", "--strict-exit", "--file", "good.py"]), 0)
            self.assertEqual(cli_main(["review", "--repo", td, "--no-git-diff", "--gpu-policy", "off", "--strict-exit", "--file", "bad.py"]), 1)

    def test_module_entrypoint_mcp_stdio_roundtrip(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        proc = subprocess.run(
            [sys.executable, "-B", "-m", "apprentice", "mcp"],
            input=json.dumps({"jsonrpc": "2.0", "id": 1, "method": "ping"}) + "\n",
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            timeout=10.0,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        resp = json.loads(proc.stdout.strip())
        self.assertEqual(resp["id"], 1)
        self.assertEqual(resp["result"], {})

    def test_tier1_ratchet_portability_and_stdlib_purity(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        report = run_all_checks(repo_root)
        self.assertTrue(report["ok"], f"Ratchet/drift failures: {report['errors']}")
        self.assertLessEqual(int(report["complexity"]["production_loc"]), 2200)
        self.assertLessEqual(int(report["complexity"]["branch_count"]), 900)
        self.assertLessEqual(int(report["pi_custom_tools"]), 1)
        self.assertLessEqual(int(report["pi_turn1_est_tokens"]), 120)

    def test_redteam_malformed_inputs_across_router_mcp_and_eval_compat(self) -> None:
        rt = RuntimeState(gpu_gate="off")
        res = decide_and_execute(
            {
                "action": "filter_result",
                "tool_name": "read",
                "path": "a.py",
                "offset": "not-an-int",
                "limit": "bad",
                "host_turn": {"output_tokens": "bad", "elapsed_s": "nope"},
                "text": "x = 1\n",
            },
            rt,
        )
        self.assertTrue(res["ok"])
        self.assertEqual(res["text"], "x = 1\n")

        bad_act = decide_and_execute({"action": "nonexistent_action"}, rt)
        self.assertFalse(bad_act["ok"])

        # MCP stdio server survives malformed JSON, array frame, notification without id, unknown tool & bad collect args
        frames = "\n".join(
            [
                "{not-json",
                "[]",
                json.dumps({"jsonrpc": "2.0", "method": "notifications/cancelled"}),
                json.dumps({"jsonrpc": "2.0", "id": 10, "method": "unknown/method"}),
                json.dumps({"jsonrpc": "2.0", "id": 11, "method": "tools/call", "params": {"name": "bogus_tool"}}),
                json.dumps(
                    {
                        "jsonrpc": "2.0",
                        "id": 12,
                        "method": "tools/call",
                        "params": {
                            "name": "apprentice_runtime",
                            "arguments": {"action": "collect", "wait_seconds": "bad", "job_ids": "unknown_id"},
                        },
                    }
                ),
                json.dumps({"jsonrpc": "2.0", "id": 13, "method": "ping"}),
            ]
        ) + "\n"
        out = io.StringIO()
        self.assertEqual(run_stdio_server(io.StringIO(frames), out), 0)
        resps = [json.loads(ln) for ln in out.getvalue().splitlines() if ln.strip()]
        # 7 input frames minus 1 silent notification = 6 responses
        self.assertEqual(len(resps), 6)
        self.assertEqual(resps[0]["error"]["code"], -32700)
        self.assertEqual(resps[1]["error"]["code"], -32700)
        self.assertEqual(resps[2]["error"]["code"], -32601)
        self.assertEqual(resps[3]["error"]["code"], -32601)
        self.assertTrue(resps[4]["result"]["structuredContent"]["ok"])
        self.assertEqual(resps[5]["id"], 13)
        self.assertEqual(resps[5]["result"], {})


if __name__ == "__main__":
    unittest.main()
