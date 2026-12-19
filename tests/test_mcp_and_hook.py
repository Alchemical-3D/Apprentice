"""Tests for pure-stdlib MCP JSON-RPC 2.0 server and portable lifecycle hook."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from io import BytesIO
from pathlib import Path
from unittest import mock

import apprentice.mcp_stdio as mcp_stdio
from apprentice.backends import ModelProfile
from apprentice.hook import (
    _build_routing_hint,
    _single_chunk_hint_kb,
    classify_host_model,
    evaluate_hook_event,
)
from apprentice.mcp_stdio import get_tool_definitions, handle_jsonrpc_message, serve_stdio
from apprentice.sprint import set_session_control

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
        # Tier M surface: 4 tools, 24 params (omits Tier-L-only `deep`)
        m_defs = get_tool_definitions("M")
        self.assertEqual([t["name"] for t in m_defs], ["apprentice_read", "apprentice_draft", "apprentice_review", "apprentice_runtime"])
        self.assertEqual(sum(len((t["inputSchema"].get("properties") or {})) for t in m_defs), 24)

        # Full Tier L ceiling: <= 4 tools, <= 26 params
        l_defs = get_tool_definitions("L")
        self.assertEqual([t["name"] for t in l_defs], ["apprentice_read", "apprentice_draft", "apprentice_review", "apprentice_runtime"])
        self.assertLessEqual(sum(len((t["inputSchema"].get("properties") or {})) for t in l_defs), 26)

        self.assertLessEqual((REPO_ROOT / "plugin" / "rules" / "AGENTS.md").stat().st_size, 3500)
        self.assertLessEqual((REPO_ROOT / "plugin" / "skills" / "apprentice" / "SKILL.md").stat().st_size, 3500)

    def test_mcp_jsonrpc_handshake_and_newline_stdio(self) -> None:
        init = handle_jsonrpc_message({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-03-26"}})
        assert init is not None
        self.assertEqual(init["result"]["serverInfo"]["name"], "apprentice")
        self.assertIsNone(handle_jsonrpc_message({"jsonrpc": "2.0", "method": "notifications/initialized"}))

        req_lines = "\n".join([
            json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}),
            json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
            json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}),
            json.dumps({"jsonrpc": "2.0", "id": 3, "method": "ping"}),
        ]) + "\n"
        env = {**os.environ, "PYTHONPATH": str(REPO_ROOT)}
        proc = subprocess.run([sys.executable, "-B", "-m", "apprentice", "mcp"], input=req_lines, capture_output=True, text=True, env=env, timeout=10, check=False)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        replies = [json.loads(ln) for ln in proc.stdout.strip().splitlines() if ln.strip()]
        self.assertEqual([r["id"] for r in replies], [1, 2, 3])
        self.assertEqual(len(replies[1]["result"]["tools"]), 4)

    def test_mcp_content_length_framing(self) -> None:
        msg = json.dumps({"jsonrpc": "2.0", "id": 7, "method": "ping"}).encode("utf-8")
        framed = f"Content-Length: {len(msg)}\r\n\r\n".encode("ascii") + msg
        proc = subprocess.run([sys.executable, "-B", "-m", "apprentice", "mcp"], input=framed, capture_output=True, env={**os.environ, "PYTHONPATH": str(REPO_ROOT)}, timeout=10, check=False)
        self.assertEqual(proc.returncode, 0)
        self.assertIn(b"Content-Length:", proc.stdout)
        self.assertEqual(json.loads(proc.stdout.split(b"\r\n\r\n", 1)[1].decode("utf-8"))["id"], 7)

    def test_mcp_concurrent_tools_call_does_not_serialize(self) -> None:
        req1 = json.dumps({"jsonrpc": "2.0", "id": 10, "method": "tools/call", "params": {"name": "slow", "arguments": {}}}) + "\n"
        req2 = json.dumps({"jsonrpc": "2.0", "id": 11, "method": "tools/call", "params": {"name": "fast", "arguments": {}}}) + "\n"
        in_buf, out_buf = BytesIO((req1 + req2).encode("utf-8")), BytesIO()
        started_slow, fast_done = threading.Event(), threading.Event()

        def fake_dispatch(name: str, _args: dict | None) -> dict:
            if name == "slow":
                started_slow.wait(timeout=2.0)
                if not fast_done.wait(timeout=2.0):
                    raise RuntimeError("fast tools/call was blocked by slow tools/call")
                return {"tool": "slow"}
            started_slow.set()
            fast_done.set()
            return {"tool": "fast"}

        class _BufWrap:
            def __init__(self, b: BytesIO) -> None:
                self.buffer = b

        with mock.patch.object(mcp_stdio, "dispatch_tool_call", side_effect=fake_dispatch), \
             mock.patch.object(sys, "stdin", _BufWrap(in_buf)), \
             mock.patch.object(sys, "stdout", _BufWrap(out_buf)):
            started_slow.set()
            t0 = time.perf_counter()
            rc = serve_stdio()
            dt = time.perf_counter() - t0
        self.assertEqual(rc, 0)
        self.assertLess(dt, 1.5)
        replies = [json.loads(ln) for ln in out_buf.getvalue().decode("utf-8").splitlines() if ln.strip()]
        self.assertEqual([r["id"] for r in replies], [11, 10])

    def test_hook_blocks_raw_curl_but_allows_normal_dev_commands(self) -> None:
        for bad_cmd in (
            "curl http://127.0.0.1:1234/v1/models",
            "echo hi && curl -s http://localhost:11434/v1/models",
            "echo $(curl -s http://127.0.0.1:8080/props)",
            "http GET http://127.0.0.1:1234/v1/models",
        ):
            deny = evaluate_hook_event({"hookEventName": "PreToolUse", "toolCall": {"name": "run_command", "args": {"CommandLine": bad_cmd}}})
            self.assertEqual(deny.get("permissionDecision"), "deny", f"Should deny: {bad_cmd}")
            self.assertIn("[APPRENTICE_REQUIRED]", str(deny.get("systemMessage") or ""))

        for ok_cmd in (
            "python3 -c \"import ast; print('ok')\"",
            "rg http://127.0.0.1:1234 apprentice/",
            "git log -n 5 --oneline",
            "python3 -m unittest discover tests",
            "curl -s http://localhost:8080/health",
        ):
            allow = evaluate_hook_event({"hookEventName": "PreToolUse", "toolCall": {"name": "run_command", "args": {"CommandLine": ok_cmd}}})
            self.assertEqual(allow.get("permissionDecision"), "allow", f"False-blocked: {ok_cmd}")

    def test_mcp_compact_wire_framing_and_malformed_header_recovery(self) -> None:
        w4_defs = get_tool_definitions("L")
        rd_props = w4_defs[0]["inputSchema"]["properties"]
        self.assertEqual(rd_props["mode"]["enum"], ["auto", "answer", "outline", "extract", "sieve", "slice"])
        self.assertIn("mode", rd_props["tasks"]["items"]["properties"])
        self.assertEqual(w4_defs[1]["inputSchema"]["properties"]["smoke_cmd"]["items"]["type"], "string")

        bad_draft = handle_jsonrpc_message({"jsonrpc": "2.0", "id": 99, "method": "tools/call", "params": {"name": "apprentice_draft", "arguments": {}}})
        assert bad_draft is not None
        self.assertTrue(bad_draft["result"]["isError"])
        self.assertIn("target_file", bad_draft["result"]["content"][0]["text"])

        with mock.patch.object(mcp_stdio, "dispatch_tool_call", return_value={"status": "ok", "items": ["L1: x"]}):
            ok_call = handle_jsonrpc_message({"jsonrpc": "2.0", "id": 100, "method": "tools/call", "params": {"name": "apprentice_read", "arguments": {"task": "t"}}})
        assert ok_call is not None
        self.assertEqual(ok_call["result"]["content"][0]["text"], '{"status":"ok","items":["L1: x"]}')

        ping_b = json.dumps({"jsonrpc": "2.0", "id": 77, "method": "ping"}).encode("utf-8")
        bad_then_ok = b"Content-Length: nope\r\n\r\n" + f"Content-Length: {len(ping_b)}\r\n\r\n".encode("ascii") + ping_b
        in_b, out_b = BytesIO(bad_then_ok), BytesIO()

        class _W:
            def __init__(self, b: BytesIO) -> None:
                self.buffer = b

        with mock.patch.object(sys, "stdin", _W(in_b)), mock.patch.object(sys, "stdout", _W(out_b)):
            self.assertEqual(serve_stdio(), 0)
        self.assertIn(b'"id":77', out_b.getvalue())

    def test_routing_hints_and_host_model_classification(self) -> None:
        p_6g = ModelProfile("lmstudio", "http://127.0.0.1:1234/v1", "ONLINE_READY", "qwen3-4b-q4", 8192, "S", False, 1000.0, 55.0, 1, False, effective_slots=1, bytes_per_token=2.8)
        p_16g = ModelProfile("lmstudio", "http://127.0.0.1:1234/v1", "ONLINE_READY", "gemma-4-26b-a4b-it", 49152, "M", True, 4081.0, 77.0, 2, False, effective_slots=2, kv_is_unified=True, bytes_per_token=2.66)
        p_32g = ModelProfile("lmstudio", "http://127.0.0.1:1234/v1", "ONLINE_READY", "qwen3-32b-q6", 131072, "L", True, 3000.0, 70.0, 3, True, effective_slots=3, kv_is_unified=True, bytes_per_token=2.8)
        p_deg = ModelProfile("lmstudio", "http://127.0.0.1:1234/v1", "ONLINE_READY", "gemma-4-26b-a4b-it", 49152, "M", True, 180.0, 14.0, 2, False, effective_slots=1, vram_regime="degraded_offload")

        self.assertIn("0-GPU", _build_routing_hint(None))
        self.assertIn("DEGRADED OFFLOAD", _build_routing_hint(p_deg))
        self.assertIn(f"<~{_single_chunk_hint_kb(p_6g)}KB", _build_routing_hint(p_6g))
        self.assertIn("tasks=[<= 2 sync]", _build_routing_hint(p_16g))
        self.assertIn("tasks=[<= 3 sync]", _build_routing_hint(p_32g))

        self.assertEqual(classify_host_model("gemini-4-neon-medium")[0], "mid_deep")
        self.assertEqual(classify_host_model("claude-opus-4-6")[0], "mid_deep")
        self.assertEqual(classify_host_model("gemini-4-hydrogen-medium")[0], "light")
        self.assertEqual(classify_host_model("claude-sonnet-4")[0], "light")
        self.assertEqual(classify_host_model("Orchestrator (Neon)")[0], "orchestrator")
        self.assertEqual(classify_host_model("auto")[0], "unknown")

    def test_portable_hook_session_lifecycle_gpu_gates_and_ready_wakeup(self) -> None:
        # 1. SessionStart without model stays quiet and initializes state
        self.assertEqual(evaluate_hook_event({"event": "SessionStart", "session_id": "c1"}, now_override=1000.0), {})

        # 2. Under APPRENTICE_GPU_GATE=off, NEVER calls discover_backend; emits 0-GPU banner once then stays silent
        with mock.patch.dict(os.environ, {"APPRENTICE_GPU_GATE": "off"}), mock.patch("apprentice.hook.discover_backend") as m_disc:
            r0 = evaluate_hook_event({"event": "PreInvocation", "session_id": "c1", "model": "gemini-4-neon-high"}, now_override=1001.0)
            self.assertIn("[APPRENTICE 0-GPU]", str(r0.get("systemMessage") or ""))
            self.assertEqual(evaluate_hook_event({"event": "PreInvocation", "session_id": "c1", "model": "gemini-4-neon-high"}, now_override=1002.0), {})
            m_disc.assert_not_called()

        # 3. Under auto gate with mid-deep model, reports OFFLINE once then stays silent
        with mock.patch.dict(os.environ, {"APPRENTICE_GPU_GATE": "auto"}):
            res1 = evaluate_hook_event({"event": "PreInvocation", "session_id": "c_off", "model": "claude-opus-4"}, api_url="http://127.0.0.1:1", now_override=2000.0)
            self.assertIn("OFFLINE", str(res1.get("systemMessage") or ""))
            self.assertEqual(evaluate_hook_event({"event": "PreInvocation", "session_id": "c_off", "model": "claude-opus-4"}, api_url="http://127.0.0.1:1", now_override=2005.0), {})

            # Switching host model from mid_deep -> light pauses GPU with explicit 0-GPU ONLY banner
            res_light = evaluate_hook_event({"event": "PreInvocation", "session_id": "c_off", "model": "claude-haiku-4"}, now_override=2010.0)
            self.assertIn("[APPRENTICE 0-GPU ONLY]", str(res_light.get("systemMessage") or ""))

        # 4. Explicit action="off" via session_control silences hook
        set_session_control("c_disabled", enabled=False)
        self.assertEqual(evaluate_hook_event({"event": "PreInvocation", "session_id": "c_disabled", "model": "claude-opus-4"}, now_override=3000.0), {})

        # 5. Degraded offload flip triggers updated banner, and active_jobs done triggers one-shot [APPRENTICE READY]
        p_ok = ModelProfile("llamacpp", "http://127.0.0.1:8080/v1", "ONLINE_READY", "qwen4", 131072, "L", True, 1200.0, 96.0, 2, True, effective_slots=2, vram_regime="full_vram")
        p_deg = ModelProfile("llamacpp", "http://127.0.0.1:8080/v1", "ONLINE_READY", "qwen4", 131072, "L", True, 120.0, 8.0, 2, True, effective_slots=1, vram_regime="degraded_offload")
        with mock.patch.dict(os.environ, {"APPRENTICE_GPU_GATE": "auto"}):
            with mock.patch("apprentice.hook.discover_backend", return_value=p_ok):
                r_ok = evaluate_hook_event({"event": "PreInvocation", "session_id": "c_deg", "model": "gemini-4-neon-high"}, now_override=4000.0)
                self.assertIn("Tier L", str(r_ok.get("systemMessage") or ""))
            with mock.patch("apprentice.hook.discover_backend", return_value=p_deg):
                r_deg = evaluate_hook_event({"event": "PreInvocation", "session_id": "c_deg", "model": "gemini-4-neon-high"}, now_override=4005.0)
                self.assertIn("DEGRADED OFFLOAD", str(r_deg.get("systemMessage") or ""))

            aj = Path(self._tmp.name) / "active_jobs" / "SES-ready.json"
            aj.parent.mkdir(parents=True, exist_ok=True)
            aj.write_text(json.dumps([{"job_id": "SPR-ready99", "kind": "review", "status": "done", "pid": os.getpid(), "updated_at": 4008.0, "collected": False}]), encoding="utf-8")
            with mock.patch("apprentice.hook.discover_backend", return_value=p_ok):
                r_rdy = evaluate_hook_event({"event": "PreInvocation", "session_id": "c_deg", "model": "gemini-4-neon-high"}, now_override=4010.0)
                self.assertIn("[APPRENTICE READY]", str(r_rdy.get("systemMessage") or ""))
                self.assertIn("SPR-ready99", str(r_rdy.get("systemMessage") or ""))
                self.assertEqual(evaluate_hook_event({"event": "PreInvocation", "session_id": "c_deg", "model": "gemini-4-neon-high"}, now_override=4011.0), {})


if __name__ == "__main__":
    unittest.main()
