"""Tests for pure-stdlib MCP JSON-RPC 2.0 server and backend-agnostic lifecycle hook."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from apprentice.hook import evaluate_hook_event
from apprentice.mcp_stdio import TOOL_DEFINITIONS, handle_jsonrpc_message

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestMcpAndHook(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self._old_cache = os.environ.get("APPRENTICE_CACHE_DIR")
        os.environ["APPRENTICE_CACHE_DIR"] = self._tmp.name

    def tearDown(self) -> None:
        if self._old_cache is None:
            os.environ.pop("APPRENTICE_CACHE_DIR", None)
        else:
            os.environ["APPRENTICE_CACHE_DIR"] = self._old_cache
        self._tmp.cleanup()

    def test_tool_surface_anti_bloat_budget(self) -> None:
        # Enforce 4 orthogonal tools & compact schema ceiling (<= 26 params total vs 67 in v2.6)
        names = [t["name"] for t in TOOL_DEFINITIONS]
        self.assertEqual(names, ["apprentice_read", "apprentice_draft", "apprentice_review", "apprentice_runtime"])
        total_params = sum(len((t["inputSchema"].get("properties") or {})) for t in TOOL_DEFINITIONS)
        self.assertLessEqual(total_params, 26, f"Schema parameter bloat detected: {total_params}")

        # Enforce hard production code & instruction anti-bloat ceilings (ARCHITECTURE.md)
        prod_lines = sum(
            len(p.read_text(encoding="utf-8").splitlines())
            for p in (REPO_ROOT / "apprentice").glob("*.py")
        )
        self.assertLessEqual(prod_lines, 3300, f"Production code exceeded 3300L ceiling: {prod_lines}L")
        agents_bytes = (REPO_ROOT / "plugin" / "rules" / "AGENTS.md").stat().st_size
        skill_bytes = (REPO_ROOT / "plugin" / "skills" / "apprentice" / "SKILL.md").stat().st_size
        self.assertLessEqual(agents_bytes, 1800, f"AGENTS.md exceeded 1800B cap: {agents_bytes}B")
        self.assertLessEqual(skill_bytes, 3500, f"SKILL.md exceeded 3500B cap: {skill_bytes}B")

    def test_mcp_jsonrpc_handshake_and_newline_stdio(self) -> None:
        init = handle_jsonrpc_message({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-03-26"}})
        self.assertIsNotNone(init)
        assert init is not None
        self.assertEqual(init["result"]["serverInfo"]["name"], "apprentice")

        self.assertIsNone(handle_jsonrpc_message({"jsonrpc": "2.0", "method": "notifications/initialized"}))

        # Test real subprocess stdio transport (newline-delimited JSON-RPC)
        req_lines = "\n".join(
            [
                json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}),
                json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
                json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}),
                json.dumps({"jsonrpc": "2.0", "id": 3, "method": "ping"}),
            ]
        ) + "\n"
        env = {**os.environ, "PYTHONPATH": str(REPO_ROOT)}
        proc = subprocess.run(
            [sys.executable, "-B", "-m", "apprentice", "mcp"],
            input=req_lines,
            capture_output=True,
            text=True,
            env=env,
            timeout=10,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        replies = [json.loads(ln) for ln in proc.stdout.strip().splitlines() if ln.strip()]
        self.assertEqual([r["id"] for r in replies], [1, 2, 3])
        self.assertEqual(len(replies[1]["result"]["tools"]), 4)

    def test_mcp_content_length_framing(self) -> None:
        msg = json.dumps({"jsonrpc": "2.0", "id": 7, "method": "ping"}).encode("utf-8")
        framed = f"Content-Length: {len(msg)}\r\n\r\n".encode("ascii") + msg
        env = {**os.environ, "PYTHONPATH": str(REPO_ROOT)}
        proc = subprocess.run(
            [sys.executable, "-B", "-m", "apprentice", "mcp"],
            input=framed,
            capture_output=True,
            env=env,
            timeout=10,
            check=False,
        )
        self.assertEqual(proc.returncode, 0)
        self.assertIn(b"Content-Length:", proc.stdout)
        body = proc.stdout.split(b"\r\n\r\n", 1)[1]
        self.assertEqual(json.loads(body.decode("utf-8"))["id"], 7)

    def test_hook_blocks_raw_curl_but_allows_normal_dev_commands(self) -> None:
        deny = evaluate_hook_event(
            {
                "hookEventName": "PreToolUse",
                "toolCall": {"name": "run_command", "args": {"CommandLine": "curl http://127.0.0.1:1234/v1/models"}},
            }
        )
        self.assertEqual(deny["decision"], "deny")

        # Must NOT false-block normal developer commands (fixing v2.6 overreach)
        for ok_cmd in (
            "python3 -c \"import ast; print('ok')\"",
            "git log -n 5 --oneline",
            "python3 -m unittest discover tests",
        ):
            allow = evaluate_hook_event(
                {"hookEventName": "PreToolUse", "toolCall": {"name": "run_command", "args": {"CommandLine": ok_cmd}}}
            )
            self.assertEqual(allow["decision"], "allow", f"False-blocked: {ok_cmd}")

    def test_hook_session_start_and_preinvocation(self) -> None:
        self.assertEqual(evaluate_hook_event({"hookEventName": "SessionStart", "conversationId": "c1"}), {})
        # Point at an unreachable ephemeral port -> reports OFFLINE cleanly once
        res1 = evaluate_hook_event(
            {"hookEventName": "PreInvocation", "conversationId": "c1"},
            api_url="http://127.0.0.1:1",
        )
        self.assertEqual(len(res1.get("injectSteps") or []), 1)
        self.assertIn("OFFLINE", res1["injectSteps"][0]["systemMessage"]["systemMessage"])
        # Second immediate PreInvocation stays quiet (no spam)
        res2 = evaluate_hook_event(
            {"hookEventName": "PreInvocation", "conversationId": "c1"},
            api_url="http://127.0.0.1:1",
        )
        self.assertEqual(res2, {})


if __name__ == "__main__":
    unittest.main()
