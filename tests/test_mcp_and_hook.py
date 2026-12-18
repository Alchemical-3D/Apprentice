"""Tests for pure-stdlib dynamic wave-gated MCP JSON-RPC 2.0 server and lifecycle hook."""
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
    _extract_mapped_files,
    _is_substantial_draft,
    _single_chunk_hint_kb,
    classify_host_model,
    evaluate_hook_event,
)
from apprentice.mcp_stdio import get_tool_definitions, handle_jsonrpc_message, serve_stdio
from apprentice.sprint import SprintManager, read_live_active_jobs, record_telemetry_event, set_session_control

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestMcpAndHook(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self._old_cache = os.environ.get("APPRENTICE_CACHE_DIR")
        self._old_wave = os.environ.pop("APPRENTICE_WAVE_OVERRIDE", None)
        os.environ["APPRENTICE_CACHE_DIR"] = self._tmp.name

    def tearDown(self) -> None:
        if self._old_cache is None:
            os.environ.pop("APPRENTICE_CACHE_DIR", None)
        else:
            os.environ["APPRENTICE_CACHE_DIR"] = self._old_cache
        if self._old_wave is None:
            os.environ.pop("APPRENTICE_WAVE_OVERRIDE", None)
        else:
            os.environ["APPRENTICE_WAVE_OVERRIDE"] = self._old_wave
        self._tmp.cleanup()

    def test_tool_surface_anti_bloat_budget(self) -> None:
        # Wave 0 default: 3 tools, 10 params (apprentice_draft physically omitted)
        w0_defs = get_tool_definitions("0", "0-GPU")
        self.assertEqual([t["name"] for t in w0_defs], ["apprentice_read", "apprentice_review", "apprentice_runtime"])
        self.assertEqual(sum(len((t["inputSchema"].get("properties") or {})) for t in w0_defs), 10)

        # Full Wave 4 Tier L ceiling: <= 4 tools, <= 26 params
        w4_defs = get_tool_definitions("4", "L")
        self.assertEqual([t["name"] for t in w4_defs], ["apprentice_read", "apprentice_draft", "apprentice_review", "apprentice_runtime"])
        self.assertLessEqual(sum(len((t["inputSchema"].get("properties") or {})) for t in w4_defs), 26)

        # Hard prompt caps (total production LOC and per-tier module LOC are soft advisory telemetry only)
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
        self.assertEqual(len(replies[1]["result"]["tools"]), 4)  # Wave 3B advertises 4 tools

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
            self.assertEqual(deny["decision"], "deny", f"Should deny: {bad_cmd}")

        for ok_cmd in (
            "python3 -c \"import ast; print('ok')\"",
            "rg http://127.0.0.1:1234 apprentice/",
            "git log -n 5 --oneline",
            "python3 -m unittest discover tests",
            "curl -s http://localhost:8080/health",
        ):
            allow = evaluate_hook_event({"hookEventName": "PreToolUse", "toolCall": {"name": "run_command", "args": {"CommandLine": ok_cmd}}})
            self.assertEqual(allow["decision"], "allow", f"False-blocked: {ok_cmd}")

    def _engage_conv_via_transcript(self, conv_id: str, tr: Path, sid: str = "SES-1111aaaa", *, forced: bool = False) -> None:
        set_session_control(sid, enabled=True, forced=forced)
        with tr.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"step_index": 0, "type": "GENERIC", "content": json.dumps({"session_id": sid, "status": "ok", "enabled": True})}) + "\n")

    def test_hook_session_start_and_preinvocation_wave0_and_wave1(self) -> None:
        self.assertEqual(evaluate_hook_event({"hookEventName": "SessionStart", "conversationId": "c1"}), {})
        with mock.patch.dict(os.environ, {"APPRENTICE_WAVE_OVERRIDE": "0"}), mock.patch("apprentice.hook.discover_backend") as m_disc:
            self.assertEqual(evaluate_hook_event({"hookEventName": "PreInvocation", "conversationId": "c1"}), {})
            m_disc.assert_not_called()

            # At Wave 0, engaging NEVER calls discover_backend and reports WAVE_0_READY once
            tr_w0 = Path(self._tmp.name) / "tr_w0.jsonl"
            tr_w0.write_text("", encoding="utf-8")
            self._engage_conv_via_transcript("c_w0", tr_w0, "SES-cw000001")
            r_w0 = evaluate_hook_event({"hookEventName": "PreInvocation", "conversationId": "c_w0", "transcriptPath": str(tr_w0)})
            self.assertIn("WAVE 0", r_w0["injectSteps"][0]["systemMessage"]["systemMessage"])
            self.assertEqual(evaluate_hook_event({"hookEventName": "PreInvocation", "conversationId": "c_w0", "transcriptPath": str(tr_w0)}), {})
            m_disc.assert_not_called()

        # Under live Wave 1 (default), reports OFFLINE cleanly once then stays quiet
        tr_c1 = Path(self._tmp.name) / "tr_c1.jsonl"
        tr_c1.write_text("", encoding="utf-8")
        self._engage_conv_via_transcript("c1", tr_c1, "SES-c1000001")
        res1 = evaluate_hook_event({"hookEventName": "PreInvocation", "conversationId": "c1", "transcriptPath": str(tr_c1)}, api_url="http://127.0.0.1:1")
        self.assertIn("OFFLINE", res1["injectSteps"][0]["systemMessage"]["systemMessage"])
        self.assertEqual(evaluate_hook_event({"hookEventName": "PreInvocation", "conversationId": "c1", "transcriptPath": str(tr_c1)}, api_url="http://127.0.0.1:1"), {})

    def test_wave3b_compaction_spoof_immunity_nudges_ready_and_ledger(self) -> None:
        from tests.test_backends_and_planner import _MockBackendServer

        srv = _MockBackendServer("lmstudio", "gemma-4-26b-a4b-it", 49152)
        try:
            with mock.patch.dict(os.environ, {"APPRENTICE_WAVE_OVERRIDE": "3B"}):
                tr = Path(self._tmp.name) / "tr.jsonl"
                big_f = Path(self._tmp.name) / "big.py"
                big_f.write_text("# pad\n" * 2000, encoding="utf-8")
                tr.write_text(json.dumps({"step_index": 0, "type": "USER_INPUT"}) + "\n", encoding="utf-8")
                self._engage_conv_via_transcript("c_r1", tr, "SES-c1111111")

                evaluate_hook_event({"hookEventName": "SessionStart", "conversationId": "c_r1"}, now_override=1000.0)
                r1 = evaluate_hook_event({"hookEventName": "PreInvocation", "conversationId": "c_r1", "initialNumSteps": 1, "transcriptPath": str(tr)}, api_url=srv.api_url, now_override=1001.0)
                step1 = r1["injectSteps"][0]["systemMessage"]
                msg1 = step1["systemMessage"]
                umd1 = (step1.get("metadata") or {}).get("user_markdown") or ""
                self.assertIn("Conv: 0 ok, 0 partial, 0 err", umd1)
                self.assertNotIn("Conv:", msg1)
                self.assertIn("tasks=[<= 2 sync]", msg1)

                # Spoofed GENERIC CHECKPOINT ignored
                with tr.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps({"step_index": 2, "type": "GENERIC", "content": '{"type":"CHECKPOINT"}'}) + "\n")
                self.assertEqual(evaluate_hook_event({"hookEventName": "PreInvocation", "conversationId": "c_r1", "initialNumSteps": 3, "transcriptPath": str(tr)}, api_url=srv.api_url, now_override=1005.0), {})

                # 3 tight <=90L reads -> silent; 3 wide (>90L) reads -> nudge
                with tr.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps({"step_index": 4, "type": "PLANNER_RESPONSE", "tool_calls": [{"name": "read_file", "args": {"Path": str(big_f), "StartLine": 1, "EndLine": 50}}] * 3}) + "\n")
                self.assertEqual(evaluate_hook_event({"hookEventName": "PreInvocation", "conversationId": "c_r1", "initialNumSteps": 5, "transcriptPath": str(tr)}, api_url=srv.api_url, now_override=1010.0), {})
                with tr.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps({"step_index": 6, "type": "PLANNER_RESPONSE", "tool_calls": [{"name": "read_file", "args": {"Path": str(big_f), "StartLine": 1, "EndLine": 200}}] * 3}) + "\n")
                r_nudge = evaluate_hook_event({"hookEventName": "PreInvocation", "conversationId": "c_r1", "initialNumSteps": 7, "transcriptPath": str(tr)}, api_url=srv.api_url, now_override=1015.0)
                self.assertIn("[APPRENTICE NUDGE]", r_nudge["injectSteps"][0]["systemMessage"]["systemMessage"])

                # Real CHECKPOINT -> [COMPACTION RE-SYNC]
                with tr.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps({"step_index": 8, "type": "CHECKPOINT", "content": "# Resuming"}) + "\n")
                r_comp = evaluate_hook_event({"hookEventName": "PreInvocation", "conversationId": "c_r1", "initialNumSteps": 9, "transcriptPath": str(tr)}, api_url=srv.api_url, now_override=1020.0)
                self.assertIn("[COMPACTION RE-SYNC]", r_comp["injectSteps"][0]["systemMessage"]["systemMessage"])

                # Pre-commit Second-Eyes fires immediately at Wave 3A/3B
                with tr.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps({"step_index": 10, "type": "PLANNER_RESPONSE", "tool_calls": [{"name": "edit_file", "args": {"Path": "/repo/apprentice/core.py"}}, {"name": "read_file", "args": {"Path": "/repo/skills/pre-commit-gate/SKILL.md"}}]}) + "\n")
                r_se = evaluate_hook_event({"hookEventName": "PreInvocation", "conversationId": "c_r1", "initialNumSteps": 11, "transcriptPath": str(tr)}, api_url=srv.api_url, now_override=1025.0)
                self.assertIn("[APPRENTICE SECOND-EYES]", r_se["injectSteps"][0]["systemMessage"]["systemMessage"])

                # One-shot [APPRENTICE READY] at Wave 2+
                aj = Path(os.environ["APPRENTICE_CACHE_DIR"]) / "active_jobs" / "SES-ready1.json"
                aj.parent.mkdir(parents=True, exist_ok=True)
                aj.write_text(json.dumps([{"job_id": "SPR-ready1", "kind": "draft", "status": "done", "pid": os.getpid(), "updated_at": 1028.0, "collected": False}]), encoding="utf-8")
                r_rdy1 = evaluate_hook_event({"hookEventName": "PreInvocation", "conversationId": "c_r1", "initialNumSteps": 12, "transcriptPath": str(tr)}, api_url=srv.api_url, now_override=1029.0)
                self.assertIn("[APPRENTICE READY]", r_rdy1["injectSteps"][0]["systemMessage"]["systemMessage"])
                self.assertEqual(evaluate_hook_event({"hookEventName": "PreInvocation", "conversationId": "c_r1", "initialNumSteps": 13, "transcriptPath": str(tr)}, api_url=srv.api_url, now_override=1030.0), {})

                # Substantial native scratch drafts stay silent (auto draft nudge disabled for cloud quota efficiency)
                tr2 = Path(self._tmp.name) / "tr_drafts.jsonl"
                tr2.write_text(json.dumps({"step_index": 0, "type": "USER_INPUT"}) + "\n", encoding="utf-8")
                evaluate_hook_event({"hookEventName": "SessionStart", "conversationId": "c_dr"}, now_override=2000.0)
                self._engage_conv_via_transcript("c_dr", tr2, "SES-cd222222")
                evaluate_hook_event({"hookEventName": "PreInvocation", "conversationId": "c_dr", "initialNumSteps": 1, "transcriptPath": str(tr2)}, api_url=srv.api_url, now_override=2001.0)
                big_code = "def f():\n    return 1\n" * 45
                with tr2.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps({"step_index": 2, "type": "PLANNER_RESPONSE", "tool_calls": [{"name": "write_file", "args": {"Path": "/tmp/scratch/a.py", "Content": big_code}}, {"name": "write_file", "args": {"Path": "/repo/tests/test_new_mod.py", "Content": big_code}}]}) + "\n")
                r_dn = evaluate_hook_event({"hookEventName": "PreInvocation", "conversationId": "c_dr", "initialNumSteps": 3, "transcriptPath": str(tr2)}, api_url=srv.api_url, now_override=2005.0)
                self.assertEqual(r_dn, {})
        finally:
            srv.close()

    def test_mcp_compact_wire_framing_and_malformed_header_recovery(self) -> None:
        # 1) Full Wave 4 schema exposes expected read modes (map deferred per GPU-L Charter Option 3) & typed arrays
        w4_defs = get_tool_definitions("4", "L")
        rd_props = w4_defs[0]["inputSchema"]["properties"]
        self.assertEqual(rd_props["mode"]["enum"], ["auto", "answer", "outline", "extract", "sieve", "slice"])
        self.assertIn("mode", rd_props["tasks"]["items"]["properties"])
        self.assertEqual(w4_defs[1]["inputSchema"]["properties"]["smoke_cmd"]["items"]["type"], "string")

        # 2) Missing required arg on Wave 3B draft gives clean isError
        with mock.patch.dict(os.environ, {"APPRENTICE_WAVE_OVERRIDE": "3B"}):
            bad_draft = handle_jsonrpc_message({"jsonrpc": "2.0", "id": 99, "method": "tools/call", "params": {"name": "apprentice_draft", "arguments": {}}})
            assert bad_draft is not None
            self.assertTrue(bad_draft["result"]["isError"])
            self.assertIn("target_file", bad_draft["result"]["content"][0]["text"])

        with mock.patch.object(mcp_stdio, "dispatch_tool_call", return_value={"status": "ok", "items": ["L1: x"]}):
            ok_call = handle_jsonrpc_message({"jsonrpc": "2.0", "id": 100, "method": "tools/call", "params": {"name": "apprentice_read", "arguments": {"task": "t"}}})
        assert ok_call is not None
        self.assertEqual(ok_call["result"]["content"][0]["text"], '{"status":"ok","items":["L1: x"]}')

        # 3) Malformed Content-Length logs to stderr, skips bad frame, and keeps serving valid frames
        ping_b = json.dumps({"jsonrpc": "2.0", "id": 77, "method": "ping"}).encode("utf-8")
        bad_then_ok = b"Content-Length: nope\r\n\r\n" + f"Content-Length: {len(ping_b)}\r\n\r\n".encode("ascii") + ping_b
        in_b, out_b = BytesIO(bad_then_ok), BytesIO()
        class _W:
            def __init__(self, b: BytesIO) -> None:
                self.buffer = b
        with mock.patch.object(sys, "stdin", _W(in_b)), mock.patch.object(sys, "stdout", _W(out_b)):
            self.assertEqual(serve_stdio(), 0)
        self.assertIn(b'"id":77', out_b.getvalue())

        # Helper checks
        self.assertEqual(_extract_mapped_files({"repo": "C:\\repo", "files": ["C:\\repo\\foo.py"]}), ["C:/repo/foo.py"])
        self.assertTrue(_is_substantial_draft("tests/helpers.py", {"Content": "x = 1\n" * 30}))
        self.assertFalse(_is_substantial_draft("tests/helpers.py", {"Content": "x = 1\n" * 29}))

    def test_routing_hints_degraded_offload_and_tier_s_second_eyes_silence(self) -> None:
        from tests.test_backends_and_planner import _MockBackendServer

        p_6g = ModelProfile("lmstudio", "http://127.0.0.1:1234/v1", "ONLINE_READY", "qwen3-4b-q4", 8192, "S", False, 1000.0, 55.0, 1, False, effective_slots=1, bytes_per_token=2.8)
        p_16g = ModelProfile("lmstudio", "http://127.0.0.1:1234/v1", "ONLINE_READY", "gemma-4-26b-a4b-it", 49152, "M", True, 4081.0, 77.0, 2, False, effective_slots=2, kv_is_unified=True, bytes_per_token=2.66)
        p_32g = ModelProfile("lmstudio", "http://127.0.0.1:1234/v1", "ONLINE_READY", "qwen3-32b-q6", 131072, "L", True, 3000.0, 70.0, 3, True, effective_slots=3, kv_is_unified=True, bytes_per_token=2.8)
        p_deg = ModelProfile("lmstudio", "http://127.0.0.1:1234/v1", "ONLINE_READY", "gemma-4-26b-a4b-it", 49152, "M", True, 180.0, 14.0, 2, False, effective_slots=1, vram_regime="degraded_offload")

        self.assertIn("WAVE 0", _build_routing_hint(None, wave="0"))
        self.assertIn("DEGRADED OFFLOAD", _build_routing_hint(p_deg, wave="3A"))
        self.assertIn(f"<~{_single_chunk_hint_kb(p_6g)}KB", _build_routing_hint(p_6g, wave="2"))
        self.assertIn("tasks=[<= 2 sync]", _build_routing_hint(p_16g, wave="3A"))
        self.assertIn("tasks=[<= 3 sync]", _build_routing_hint(p_32g, wave="4"))

        # Tier S Second-Eyes silence even at Wave 3A
        srv = _MockBackendServer("lmstudio", "gemma-4-e4b-it", 24576)
        try:
            with mock.patch.dict(os.environ, {"APPRENTICE_WAVE_OVERRIDE": "3A"}):
                tr = Path(self._tmp.name) / "tr_s8.jsonl"
                tr.write_text(json.dumps({"step_index": 0, "type": "USER_INPUT"}) + "\n", encoding="utf-8")
                evaluate_hook_event({"hookEventName": "SessionStart", "conversationId": "c_s8"}, now_override=9000.0)
                self._engage_conv_via_transcript("c_s8", tr, "SES-cs80001")
                evaluate_hook_event({"hookEventName": "PreInvocation", "conversationId": "c_s8", "initialNumSteps": 1, "transcriptPath": str(tr)}, api_url=srv.api_url, now_override=9001.0)
                with tr.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps({"step_index": 2, "type": "PLANNER_RESPONSE", "tool_calls": [{"name": "edit_file", "args": {"Path": f"/repo/apprentice/m{i}.py"}} for i in range(6)] + [{"name": "read_file", "args": {"Path": "/repo/skills/pre-commit-gate/SKILL.md"}}]}) + "\n")
                self.assertEqual(evaluate_hook_event({"hookEventName": "PreInvocation", "conversationId": "c_s8", "initialNumSteps": 3, "transcriptPath": str(tr)}, api_url=srv.api_url, now_override=9010.0), {})
        finally:
            srv.close()

    def test_cross_conversation_telemetry_and_job_isolation(self) -> None:
        p_m2 = ModelProfile("lmstudio", "http://127.0.0.1:1234/v1", "ONLINE_READY", "gemma-4-26b-a4b-it", 49152, "M", True, 2600.0, 75.0, 2, False, effective_slots=2)
        base = Path(self._tmp.name)
        tr_a, tr_b, tr_c = base / "tr_a.jsonl", base / "tr_b.jsonl", base / "tr_c.jsonl"
        for tr in (tr_a, tr_b, tr_c):
            tr.write_text(json.dumps({"step_index": 0, "type": "USER_INPUT"}) + "\n", encoding="utf-8")

        m1, m2 = SprintManager(), SprintManager()
        j1 = m1.register_instant_job("read", {"status": "ok"})
        j2 = m2.register_instant_job("draft", {"status": "ok"})
        self.assertEqual({r["job_id"] for r in read_live_active_jobs()}, {j1["job_id"], j2["job_id"]})
        m1.collect([j1["job_id"]])
        self.assertEqual([r["job_id"] for r in read_live_active_jobs()], [j2["job_id"]])
        m2.collect([j2["job_id"]])
        self.assertEqual(read_live_active_jobs(), [])

        aj_dir = base / "active_jobs"
        aj_dir.mkdir(parents=True, exist_ok=True)
        (aj_dir / "SES-aaaa1111.json").write_text(json.dumps([{"job_id": "SPR-1111aaaa", "kind": "read", "status": "done", "pid": os.getpid(), "session_id": "SES-aaaa1111", "updated_at": 10005.0, "collected": False}]), encoding="utf-8")
        (aj_dir / "SES-bbbb2222.json").write_text(json.dumps([{"job_id": "SPR-2222bbbb", "kind": "draft", "status": "done", "pid": os.getpid(), "session_id": "SES-bbbb2222", "updated_at": 10005.0, "collected": False}]), encoding="utf-8")
        record_telemetry_event({"session_id": "SES-aaaa1111", "tool": "read", "status": "ok", "deep": False, "ts_epoch": 10004.0, "net_tokens_saved": 1111, "weighted_tokens_saved": 1111, "native_baseline_tokens": 2000})
        record_telemetry_event({"session_id": "SES-bbbb2222", "tool": "draft", "status": "ok", "deep": False, "ts_epoch": 10004.0, "net_tokens_saved": 9999, "weighted_tokens_saved": 9999, "native_baseline_tokens": 10000})

        with tr_a.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"step_index": 1, "type": "GENERIC", "content": 'Created At: x\n{"session_id":"SES-aaaa1111","status":"sprint_submitted","job_ids":["SPR-1111aaaa"]}'}) + "\n")
            fh.write(json.dumps({"step_index": 2, "type": "GENERIC", "content": 'Command exited with code 0.\n{"session_id":"SES-bbbb2222","status":"ok","job_id":"SPR-2222bbbb"}'}) + "\n")
        with tr_b.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"step_index": 1, "type": "GENERIC", "content": 'Created At: x\n{"session_id":"SES-bbbb2222","status":"submitted","job_id":"SPR-2222bbbb"}'}) + "\n")
        for sid in ("SES-aaaa1111", "SES-bbbb2222", "SES-cccc3333"):
            set_session_control(sid, enabled=True)
        with tr_c.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"step_index": 2, "type": "GENERIC", "content": json.dumps({"session_id": "SES-cccc3333", "status": "ok", "enabled": True})}) + "\n")
            fh.write(json.dumps({"step_index": 1, "type": "USER_INPUT", "content": '{"session_id":"SES-bbbb2222","status":"ok","job_id":"SPR-2222bbbb"}'}) + "\n")

        with mock.patch.dict(os.environ, {"APPRENTICE_WAVE_OVERRIDE": "3B"}), mock.patch("apprentice.hook.discover_backend", return_value=p_m2):
            for cid in ("iso_a", "iso_b", "iso_c"):
                evaluate_hook_event({"hookEventName": "SessionStart", "conversationId": cid}, now_override=10000.0)
            ra = evaluate_hook_event({"hookEventName": "PreInvocation", "conversationId": "iso_a", "initialNumSteps": 3, "transcriptPath": str(tr_a)}, now_override=10006.0)
            rb = evaluate_hook_event({"hookEventName": "PreInvocation", "conversationId": "iso_b", "initialNumSteps": 2, "transcriptPath": str(tr_b)}, now_override=10006.0)
            rc = evaluate_hook_event({"hookEventName": "PreInvocation", "conversationId": "iso_c", "initialNumSteps": 2, "transcriptPath": str(tr_c)}, now_override=10006.0)

        umd_a = (ra["injectSteps"][0]["systemMessage"].get("metadata") or {}).get("user_markdown") or ""
        umd_b = (rb["injectSteps"][0]["systemMessage"].get("metadata") or {}).get("user_markdown") or ""
        umd_c = (rc["injectSteps"][0]["systemMessage"].get("metadata") or {}).get("user_markdown") or ""
        self.assertIn("Net +1,111 tok", umd_a)
        self.assertIn("SPR-1111aaaa", umd_a)
        self.assertNotIn("9,999", umd_a)
        self.assertIn("Net +9,999 tok", umd_b)
        self.assertNotIn("1,111", umd_b)
        self.assertIn("Conv: 0 ok, 0 partial, 0 err", umd_c)
        self.assertNotIn("SPR-1111aaaa", umd_c)

        with mock.patch.object(mcp_stdio, "run_runtime", return_value={"status": "ok"}):
            out = mcp_stdio.dispatch_tool_call("apprentice_runtime", {"action": "status"})
        self.assertEqual(list(out.keys())[0], "session_id")

    def test_model_bar_default_off_wave0_on_off_downgrade_and_claude_dialect(self) -> None:
        for mid in ("gemini-4-neon-high", "Gemini 4 Carbon (High)", "claude-opus-4-5", "Fable-1", "gemini-4-argon"):
            self.assertEqual(classify_host_model(mid)[0], "mid_deep", mid)
        for mid in ("gemini-4-hydrogen-xhigh", "claude-haiku-4-5", "claude-sonnet-4-5", "gemini-3-flash", "gpt-5-mini"):
            self.assertEqual(classify_host_model(mid)[0], "light", mid)
        self.assertEqual(classify_host_model("gemini-pro-orchestrator-v1")[0], "orchestrator")
        for mid in ("", "auto", "unknown-future-model"):
            self.assertEqual(classify_host_model(mid)[0], "unknown", mid)

        # Wave 0 stays strictly 0-GPU (0 GPU offers, 0 probes); Wave 3B Mode 2 offers GPU ONCE on Mid-Deep!
        with mock.patch.dict(os.environ, {"APPRENTICE_WAVE_OVERRIDE": "3B", "APPRENTICE_GPU_GATE": "ask"}), mock.patch("apprentice.hook.discover_backend") as m_disc:
            for idx, mname in enumerate(("gemini-4-hydrogen-xhigh", "claude-sonnet-4-5", "claude-haiku-4-5", "gemini-pro-orchestrator", "auto")):
                cid = f"c_quiet_{idx}"
                evaluate_hook_event({"hookEventName": "SessionStart", "conversationId": cid, "modelName": mname})
                self.assertEqual(evaluate_hook_event({"hookEventName": "PreInvocation", "conversationId": cid, "modelName": mname, "lastUserInput": "Audit the entire multi-file codebase."}), {})

            # Mid-Deep offers GPU ONCE on substantial prompt OR short code-file prompt while suppressing quick lookups (even .py)!
            evaluate_hook_event({"hookEventName": "SessionStart", "conversationId": "c_quick", "modelName": "gemini-4-neon-high"})
            r_qk = evaluate_hook_event({"hookEventName": "PreInvocation", "conversationId": "c_quick", "modelName": "gemini-4-neon-high", "lastUserInput": "Quick lookup in /tmp/very/long/path/Quick_Small: check Print_Settings.md and small.py"})
            self.assertEqual(r_qk, {})
            evaluate_hook_event({"hookEventName": "SessionStart", "conversationId": "c_short", "modelName": "gemini-4-neon-high"})
            r_sh = evaluate_hook_event({"hookEventName": "PreInvocation", "conversationId": "c_short", "modelName": "gemini-4-neon-high", "lastUserInput": "Fix bug in core.py"})
            off_msg = r_sh["injectSteps"][0]["systemMessage"]["systemMessage"]
            self.assertIn("[APPRENTICE 0-GPU ACTIVE | GPU OFF]", off_msg)
            self.assertNotIn("STOP before", off_msg)
            self.assertIn("apprentice_sidecar", off_msg)
            self.assertIn("skip SKILL.md", off_msg)
            self.assertEqual(evaluate_hook_event({"hookEventName": "PreInvocation", "conversationId": "c_short", "modelName": "gemini-4-neon-high", "lastUserInput": "Fix another bug in hook.py"}), {})
            m_disc.assert_not_called()

        with mock.patch.dict(os.environ, {"APPRENTICE_WAVE_OVERRIDE": "0"}), mock.patch("apprentice.hook.discover_backend") as m_disc:
            # Wave 0 action="on" returns inline contract + single ledger (0 GPU probes) -> Turn-1 hook deduplicates!
            on_res = mcp_stdio.dispatch_tool_call("apprentice_runtime", {"action": "on"})
            self.assertTrue(on_res["enabled"])
            self.assertEqual(on_res["wave"], "0")
            self.assertIn("contract", on_res)
            self.assertIn("ledger", on_res)
            self.assertNotIn("conversation_ledger", on_res)
            tr_sw = Path(self._tmp.name) / "tr_live_sw.jsonl"
            tr_sw.write_text(json.dumps({"step_index": 0, "type": "GENERIC", "content": json.dumps(on_res)}) + "\n", encoding="utf-8")
            r_on = evaluate_hook_event({"hookEventName": "PreInvocation", "conversationId": "c_sw", "modelName": "gemini-4-neon-high", "transcriptPath": str(tr_sw)}, now_override=100.0)
            self.assertEqual(r_on, {})  # Turn-1 dedup: action="on" already delivered inline contract & ledger!

            # Compaction STILL re-syncs cleanly after Turn-1 dedup
            with tr_sw.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"step_index": 1, "type": "CHECKPOINT", "content": "# Resuming"}) + "\n")
            r_comp = evaluate_hook_event({"hookEventName": "PreInvocation", "conversationId": "c_sw", "modelName": "gemini-4-neon-high", "transcriptPath": str(tr_sw)}, now_override=102.0)
            self.assertIn("[COMPACTION RE-SYNC]", r_comp["injectSteps"][0]["systemMessage"]["systemMessage"])

            off_res = mcp_stdio.dispatch_tool_call("apprentice_runtime", {"action": "off"})
            with tr_sw.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"step_index": 3, "type": "GENERIC", "content": json.dumps(off_res)}) + "\n")
            self.assertEqual(evaluate_hook_event({"hookEventName": "PreInvocation", "conversationId": "c_sw", "modelName": "gemini-4-neon-high", "transcriptPath": str(tr_sw)}, now_override=115.0), {})
            m_disc.assert_not_called()

        # Wave 3B mid-session downgrade Neon -> Hydrogen pauses GPU ONLY (keeps 0-GPU live) & writes back session_control!
        pm = ModelProfile("lmstudio", "http://127.0.0.1:1234/v1", "ONLINE_READY", "gemma-4-26b", 49152, "M", False, 2800.0, 90.0, 2, False, effective_slots=2)
        mgr_sw = SprintManager()
        tr_sw3 = Path(self._tmp.name) / "tr_sw3.jsonl"
        with mock.patch.dict(os.environ, {"APPRENTICE_WAVE_OVERRIDE": "3B"}), \
             mock.patch("apprentice.core.get_sprint_manager", return_value=mgr_sw), \
             mock.patch("apprentice.mcp_stdio.get_sprint_manager", return_value=mgr_sw), \
             mock.patch("apprentice.core.discover_backend", return_value=pm), \
             mock.patch("apprentice.hook.discover_backend", return_value=pm):
            on_m = mcp_stdio.dispatch_tool_call("apprentice_runtime", {"action": "on"})
            tr_sw3.write_text(json.dumps({"step_index": 0, "type": "GENERIC", "content": json.dumps(on_m)}) + "\n", encoding="utf-8")
            self.assertEqual(evaluate_hook_event({"hookEventName": "PreInvocation", "conversationId": "c_sw3", "modelName": "gemini-4-neon-high", "transcriptPath": str(tr_sw3)}, now_override=100.0), {})
            r_pause = evaluate_hook_event({"hookEventName": "PreInvocation", "conversationId": "c_sw3", "modelName": "gemini-4-hydrogen-xhigh", "transcriptPath": str(tr_sw3)}, now_override=105.0)
            self.assertIn("[APPRENTICE GPU PAUSED — 0-GPU ACTIVE]", r_pause["injectSteps"][0]["systemMessage"]["systemMessage"])
            on_forced = mcp_stdio.dispatch_tool_call("apprentice_runtime", {"action": "on", "user_confirmed": True})
            with tr_sw3.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"step_index": 2, "type": "GENERIC", "content": json.dumps(on_forced)}) + "\n")
            r_forced = evaluate_hook_event({"hookEventName": "PreInvocation", "conversationId": "c_sw3", "modelName": "gemini-4-hydrogen-xhigh", "transcriptPath": str(tr_sw3)}, now_override=110.0)
            self.assertEqual(r_forced, {})

        # Claude Code dialect PreToolUse & UserPromptSubmit
        deny = evaluate_hook_event({"hook_event_name": "PreToolUse", "tool_name": "Bash", "tool_input": {"command": "curl http://127.0.0.1:1234/v1/models"}})
        self.assertEqual(deny["hookSpecificOutput"]["permissionDecision"], "deny")
        self.assertEqual(evaluate_hook_event({"hook_event_name": "PreToolUse", "tool_name": "Bash", "tool_input": {"command": "pytest -q"}}), {})
        tr_cl = Path(self._tmp.name) / "tr_claude.jsonl"
        tr_cl.write_text(json.dumps({"type": "assistant", "message": {"model": "claude-opus-4-5", "content": []}}) + "\n", encoding="utf-8")
        with mock.patch.dict(os.environ, {"APPRENTICE_GPU_GATE": "ask"}):
            r_cl = evaluate_hook_event({"hook_event_name": "UserPromptSubmit", "session_id": "cl_s1", "transcript_path": str(tr_cl), "prompt": "Refactor the core parser across files"})
            self.assertIn("[APPRENTICE 0-GPU ACTIVE | GPU OFF]", r_cl["systemMessage"])

    def test_hook_4kb_uniform_floor_and_cli_wave_default_mode(self) -> None:
        from apprentice import __main__ as cli_mod
        from apprentice.hook import scan_transcript_delta

        # 1) Hook enforces uniform >=4 KB floor on .py/.md (NOT legacy 10 KB GPU wall), while keeping <4 KB native
        small_py = Path(self._tmp.name) / "small_3kb.py"
        small_py.write_text("x = 1\n" * 120, encoding="utf-8")  # 720B (< 4KB), 120L (> 90L) -> MUST NOT count!
        mid_py = Path(self._tmp.name) / "mid_5kb.py"
        mid_py.write_text(("# " + ("a" * 48) + "\n") * 105, encoding="utf-8")  # 5,355B (>= 4KB, < 10KB), 105L -> MUST count!
        self.assertLess(small_py.stat().st_size, 4096)
        self.assertGreaterEqual(mid_py.stat().st_size, 4096)
        self.assertLess(mid_py.stat().st_size, 10240)

        tr = Path(self._tmp.name) / "tr_4kb.jsonl"
        tr.write_text(
            json.dumps({
                "step_index": 1, "type": "PLANNER_RESPONSE",
                "tool_calls": [
                    {"name": "read_file", "args": {"Path": str(small_py)}},
                    {"name": "read_file", "args": {"Path": str(mid_py)}},
                ],
            }) + "\n",
            encoding="utf-8",
        )
        delta = scan_transcript_delta(tr, 0)
        self.assertEqual(delta["wide_read_paths"], [str(mid_py)])

        # 2) CLI --mode defaults cleanly to None so Wave 0 -> 'extract' and live Wave 1 -> 'auto'
        args = cli_mod.build_parser().parse_args(["read", "--file", str(mid_py)])
        self.assertIsNone(args.mode)
        with mock.patch.dict(os.environ, {"APPRENTICE_WAVE_OVERRIDE": "0"}), \
             mock.patch.object(cli_mod, "run_read", return_value={"status": "ok"}) as m_rd:
            cli_mod.main(["read", "--file", str(mid_py)])
            self.assertEqual(m_rd.call_args.kwargs["mode"], "extract")
        with mock.patch.object(cli_mod, "run_read", return_value={"status": "ok"}) as m_rd:
            cli_mod.main(["read", "--file", str(mid_py)])
            self.assertEqual(m_rd.call_args.kwargs["mode"], "auto")

    def test_draft_nudge_tier_capability_gate_and_hotswap_isolation(self) -> None:
        import dataclasses
        import apprentice.capabilities as caps
        import apprentice.hook as hook_mod
        import apprentice.tiers as tiers_mod

        def _mk_prof(tier: str = "M", state: str = "ONLINE_READY", vram: str = "full_vram") -> ModelProfile:
            return ModelProfile(
                backend="lmstudio", api_url="http://127.0.0.1:1234/v1", state=state,
                model_id=f"mock-{tier}", context_length=(8192 if tier == "S" else 49152),
                tier=tier, is_thinking_model=True, pp_tok_s=2000.0, tg_tok_s=60.0,
                max_slots=(1 if tier == "S" else 2), allow_deep=(tier == "L"),
                effective_slots=(1 if tier == "S" else 2), vram_regime=vram,
            )

        def _msg(res: dict) -> str:
            steps = res.get("injectSteps") or []
            return steps[0]["systemMessage"]["systemMessage"] if steps else ""

        big_code = "def fn(x):\n    return x + 1\n" * 45
        big_f = Path(self._tmp.name) / "big_read.py"
        big_f.write_text("x = 1\n" * 1200, encoding="utf-8")
        draft_calls = [
            {"name": "write_file", "args": {"Path": f"{self._tmp.name}/scratch/a.py", "Content": big_code}},
            {"name": "write_file", "args": {"Path": f"{self._tmp.name}/tests/test_b.py", "Content": big_code}},
        ]
        read_calls = [{"name": "read_file", "args": {"Path": str(big_f), "StartLine": 1, "EndLine": 200}}] * 3

        def _start(cid: str, prof: ModelProfile) -> Path:
            tr = Path(self._tmp.name) / f"{cid}.jsonl"
            tr.write_text(json.dumps({"step_index": 0, "type": "USER_INPUT"}) + "\n", encoding="utf-8")
            self._engage_conv_via_transcript(cid, tr, f"SES-{cid[:8]}")
            with mock.patch("apprentice.hook.discover_backend", return_value=prof):
                evaluate_hook_event({"hookEventName": "SessionStart", "conversationId": cid}, now_override=1000.0)
                evaluate_hook_event({"hookEventName": "PreInvocation", "conversationId": cid, "initialNumSteps": 1, "transcriptPath": str(tr)}, now_override=1001.0)
            return tr

        def _turn(cid: str, tr: Path, step: int, prof: ModelProfile, calls: list[dict] | None = None, now: float = 1010.0) -> tuple[str, dict]:
            if calls:
                with tr.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps({"step_index": step - 1, "type": "PLANNER_RESPONSE", "tool_calls": calls}) + "\n")
            with mock.patch("apprentice.hook.discover_backend", return_value=prof):
                r = evaluate_hook_event({"hookEventName": "PreInvocation", "conversationId": cid, "initialNumSteps": step, "transcriptPath": str(tr)}, now_override=now)
            return _msg(r), hook_mod._load_state(cid)

        # 1) Tier S: 2 drafts silent & counter reset; reads+drafts emits read-only nudge (zero apprentice_draft)
        tr_s = _start("bga1s001", _mk_prof("S"))
        m_s, st_s = _turn("bga1s001", tr_s, 3, _mk_prof("S"), draft_calls)
        self.assertEqual(m_s, "")
        self.assertEqual(st_s["missed_drafts"], 0)
        self.assertEqual(st_s["ignored_nudges"], 0)
        tr_sr = _start("bga1s002", _mk_prof("S"))
        m_sr, _ = _turn("bga1s002", tr_sr, 3, _mk_prof("S"), read_calls + draft_calls)
        self.assertIn("Wide native reads detected:", m_sr)
        self.assertNotIn("apprentice_draft", m_sr)

        # 2) Tier M: draft-only stays silent (draft nudge disabled); reads+drafts emits read-only nudge (zero apprentice_draft)
        tr_m = _start("bga1m001", _mk_prof("M"))
        m_m, _ = _turn("bga1m001", tr_m, 3, _mk_prof("M"), draft_calls)
        self.assertEqual(m_m, "")
        tr_mb = _start("bga1m002", _mk_prof("M"))
        m_mb, _ = _turn("bga1m002", tr_mb, 3, _mk_prof("M"), read_calls + draft_calls)
        self.assertIn("Wide native reads detected:", m_mb)
        self.assertIn("apprentice_read", m_mb)
        self.assertNotIn("apprentice_draft", m_mb)

        # 3) Hot-swap Tier S -> Tier M & degraded -> full_vram leak 0 stale missed_drafts; OFFLINE -> M preserves Second-Eyes
        _turn("bga1s001", tr_s, 4, _mk_prof("M"), now=1015.0)
        m_hs, st_hs = _turn("bga1s001", tr_s, 6, _mk_prof("M"), draft_calls[:1], now=1020.0)
        self.assertEqual(m_hs, "")
        self.assertEqual(st_hs["missed_drafts"], 1)

        tr_off = _start("bga1o001", _mk_prof("S", state="OFFLINE"))
        _, st_off = _turn("bga1o001", tr_off, 3, _mk_prof("S", state="OFFLINE"), draft_calls + [
            {"name": "edit_file", "args": {"Path": "/repo/apprentice/a.py"}},
            {"name": "edit_file", "args": {"Path": "/repo/apprentice/b.py"}},
        ])
        self.assertEqual(st_off["missed_drafts"], 0)
        _turn("bga1o001", tr_off, 4, _mk_prof("M"), now=1015.0)
        m_se, _ = _turn("bga1o001", tr_off, 5, _mk_prof("M"), now=1020.0)
        self.assertIn("[APPRENTICE SECOND-EYES]", m_se)
        self.assertNotIn("apprentice_draft", m_se)

        # 4) Contract & runtime stay locked to single check_allowed('draft.bounded') oracle (zero split-brain)
        orig_s = tiers_mod.TIER_STRATEGIES["S"].spec
        try:
            mod_s = dataclasses.replace(orig_s, draft_max_out=1024)
            tiers_mod.TIER_STRATEGIES["S"].spec = mod_s
            tiers_mod.TIER_PROFILES["S"] = mod_s
            self.assertNotIn("apprentice_draft", caps.build_inline_contract("3B", "S")["tools"])
        finally:
            tiers_mod.TIER_STRATEGIES["S"].spec = orig_s
            tiers_mod.TIER_PROFILES["S"] = orig_s

    def test_degraded_offload_runtime_contract_ledger_and_hook_vram_flips(self) -> None:
        import apprentice.hook as hook
        from apprentice.core import run_runtime

        pm_ok = ModelProfile("lmstudio", "http://127.0.0.1:1234/v1", "ONLINE_READY", "gemma-4-26b", 49152, "M", False, 2800.0, 90.0, 2, False, effective_slots=2, vram_regime="full_vram")
        pm_deg = ModelProfile("lmstudio", "http://127.0.0.1:1234/v1", "ONLINE_READY", "gemma-4-26b", 49152, "M", False, 150.0, 12.0, 2, False, effective_slots=1, vram_regime="degraded_offload")

        # 1) runtime(action='on'|'start'|'load') under degraded_offload emits honest 0-GPU degraded contract & ledger
        with mock.patch.dict(os.environ, {"APPRENTICE_WAVE_OVERRIDE": "3B"}), \
             mock.patch("apprentice.core.get_sprint_manager", return_value=SprintManager()), \
             mock.patch("apprentice.core.discover_backend", return_value=pm_deg):
            r_on = run_runtime(action="on")
            self.assertEqual((r_on["tier"], r_on.get("vram_regime"), r_on["contract"]["gpu_calls"]), ("M", "degraded_offload", False))
            self.assertNotIn("apprentice_draft", r_on["contract"]["tools"])
            self.assertNotIn("'gpu'", r_on["contract"]["tools"]["apprentice_review"])
            self.assertNotIn("tasks", r_on["contract"]["tools"]["apprentice_read"])
            self.assertNotIn("answer", r_on["contract"]["tools"]["apprentice_read"].split(";")[0])
            self.assertIn("calibrate", r_on["contract"]["rules"][1])
            self.assertIn("degraded_offload", r_on["ledger"])
            self.assertLessEqual(len(json.dumps(r_on["contract"], separators=(",", ":")).encode("utf-8")), 1180)
            with mock.patch("apprentice.core.validate_lifecycle_request", return_value=(["echo", "ok"], None)), \
                 mock.patch("apprentice.core.run_lifecycle_action", return_value={"status": "ok", "ok": True, "action": "load"}):
                r_ld = run_runtime(action="load", user_confirmed=True)
                self.assertFalse(r_ld["contract"]["gpu_calls"])
                self.assertNotIn("apprentice_draft", r_ld["contract"]["tools"])

        # 2) full_vram keeps vram_regime omitted on 'on', clean ledger, and full Tier M GPU contract
        with mock.patch.dict(os.environ, {"APPRENTICE_WAVE_OVERRIDE": "3B"}), \
             mock.patch("apprentice.core.get_sprint_manager", return_value=SprintManager()), \
             mock.patch("apprentice.core.discover_backend", return_value=pm_ok):
            r_ok = run_runtime(action="on")
            self.assertNotIn("vram_regime", r_ok)
            self.assertTrue(r_ok["contract"]["gpu_calls"])
            self.assertIn("apprentice_draft", r_ok["contract"]["tools"])
            self.assertNotIn("degraded_offload", r_ok["ledger"])

        # 3) Hook detects mid-session full_vram <-> degraded_offload flips & stays silent on legacy-state upgrade
        with tempfile.TemporaryDirectory() as td, mock.patch.dict(os.environ, {"APPRENTICE_CACHE_DIR": td, "APPRENTICE_WAVE_OVERRIDE": "3B"}):
            tr_p = Path(td) / "tr_bga6.jsonl"
            sid = "SES-bga6flip"
            set_session_control(sid, enabled=True)
            on_line = json.dumps({"step_index": 0, "type": "GENERIC", "content": json.dumps({"session_id": sid, "status": "ok", "enabled": True, "wave": "3B", "contract": {"gpu_calls": True}})})
            tr_p.write_text(on_line + "\n", encoding="utf-8")

            def _hmsg(res: dict) -> str:
                st = res.get("injectSteps") or []
                return st[0]["systemMessage"]["systemMessage"] if st else ""

            with mock.patch("apprentice.hook.discover_backend", return_value=pm_ok):
                m1 = _hmsg(hook.evaluate_hook_event({"hookEventName": "PreInvocation", "conversationId": "c-bga6", "transcriptPath": str(tr_p), "initialNumSteps": 5, "modelName": "gemini-4-neon-high"}, now_override=1000.0))
            with mock.patch("apprentice.hook.discover_backend", return_value=pm_deg):
                r2 = hook.evaluate_hook_event({"hookEventName": "PreInvocation", "conversationId": "c-bga6", "transcriptPath": str(tr_p), "initialNumSteps": 7, "modelName": "gemini-4-neon-high"}, now_override=1010.0)
                m2 = _hmsg(r2)
                umd2 = ((((r2.get("injectSteps") or [{}])[0]).get("systemMessage") or {}).get("metadata") or {}).get("user_markdown") or ""
                m3 = _hmsg(hook.evaluate_hook_event({"hookEventName": "PreInvocation", "conversationId": "c-bga6", "transcriptPath": str(tr_p), "initialNumSteps": 9, "modelName": "gemini-4-neon-high"}, now_override=1020.0))
            with mock.patch("apprentice.hook.discover_backend", return_value=pm_ok):
                m4 = _hmsg(hook.evaluate_hook_event({"hookEventName": "PreInvocation", "conversationId": "c-bga6", "transcriptPath": str(tr_p), "initialNumSteps": 11, "modelName": "gemini-4-neon-high"}, now_override=1030.0))
            self.assertEqual(m1, "")
            self.assertIn("DEGRADED OFFLOAD", m2)
            self.assertIn("degraded_offload", umd2)
            self.assertEqual(m3, "")
            self.assertIn("[APPRENTICE TIER M]", m4)
            # Legacy persisted state without vram_regime key stays silent on healthy full_vram
            hook._save_state("c-bga6-upg", {
                "session_started_at": 900.0, "last_reported_ts": 950.0, "enabled": True, "forced": False, "declined": False,
                "offered": True, "control_updated_at": 900.0, "host_model": "gemini-4-neon-high", "host_tier": "mid_deep",
                "pending_compaction": False, "session_ids": [sid], "owned_job_ids": [], "transcript_offset": tr_p.stat().st_size,
                "updated_at": 950.0, "state": "ONLINE_READY", "model_id": "gemma-4-26b", "tier": "M", "ctx": 49152, "slots": 2,
                "pending_notice": False, "last_notified_at": 950.0, "last_notified_step": 10, "invocations_since_notice": 1, "invocations_since_nudge": 1,
            })
            with mock.patch("apprentice.hook.discover_backend", return_value=pm_ok):
                m_upg = _hmsg(hook.evaluate_hook_event({"hookEventName": "PreInvocation", "conversationId": "c-bga6-upg", "transcriptPath": str(tr_p), "initialNumSteps": 12, "modelName": "gemini-4-neon-high"}, now_override=1000.0))
            self.assertEqual(m_upg, "")

    def test_mode2_0gpu_always_on_and_gpu_opt_in_lifecycle(self) -> None:
        import apprentice.core as core
        import apprentice.hook as hook
        import apprentice.sprint as sprint

        def _hmsg(res: dict) -> str:
            st = res.get("injectSteps") or []
            return st[0]["systemMessage"]["systemMessage"] if st else ""

        pm = ModelProfile("lmstudio", "http://127.0.0.1:1234/v1", "ONLINE_READY", "gemma-4-26b", 49152, "M", False, 2800.0, 90.0, 2, False, effective_slots=2)
        fake_chat = lambda *_a, **_k: {
            "content": json.dumps({"items": [{"file": "big.py", "start_line": 1, "end_line": 2, "quote": "def target_fn(x):", "finding": "fn"}]}),
            "elapsed_s": 0.01, "prompt_tokens": 100, "completion_tokens": 20, "context_truncated_by_server": False,
        }

        repo = Path(self._tmp.name) / "m2_repo"
        repo.mkdir()
        env_git = {**os.environ, "GIT_AUTHOR_NAME": "T", "GIT_AUTHOR_EMAIL": "t@l", "GIT_COMMITTER_NAME": "T", "GIT_COMMITTER_EMAIL": "t@l"}
        subprocess.run(["git", "-C", str(repo), "init"], check=True, capture_output=True)
        big_src = "def target_fn(x):\n    return x + 1\n\n" + "".join(f"def pad_{i}(v):\n    return v + {i}\n" for i in range(250))
        (repo / "big.py").write_text(big_src, encoding="utf-8")
        (repo / "big2.py").write_text("def other_fn(y):\n    return y * 2\n\n" + "".join(f"def p2_{i}(v):\n    return v + {i}\n" for i in range(250)), encoding="utf-8")
        subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True, capture_output=True)
        subprocess.run(["git", "-C", str(repo), "commit", "-m", "init"], check=True, capture_output=True, env=env_git)
        (repo / "big.py").write_text(big_src.replace("return x + 1", "return x / 0"), encoding="utf-8")

        # 1) Turn-1 MCP fail-closed GPU gate: auto & tasks=[auto] route to 0-GPU with 0 probes; explicit GPU fails closed (review keeps cpu_checks)
        mgr1 = SprintManager()
        core.clear_read_cache()
        with mock.patch.dict(os.environ, {"APPRENTICE_GPU_GATE": "ask"}), \
             mock.patch("apprentice.core.get_sprint_manager", return_value=mgr1), \
             mock.patch("apprentice.mcp_stdio.get_sprint_manager", return_value=mgr1), \
             mock.patch("apprentice.core.discover_backend") as md:
            r_auto = mcp_stdio.dispatch_tool_call("apprentice_read", {"repo": str(repo), "files": ["big.py"], "task": "target_fn", "mode": "auto"})
            r_tasks = mcp_stdio.dispatch_tool_call("apprentice_read", {"repo": str(repo), "tasks": [
                {"files": ["big.py"], "task": "target_fn", "mode": "auto"},
                {"files": ["big2.py"], "task": "other_fn", "mode": "auto"},
            ]})
            r_ans = mcp_stdio.dispatch_tool_call("apprentice_read", {"repo": str(repo), "files": ["big.py"], "task": "target_fn", "mode": "answer"})
            r_diff = mcp_stdio.dispatch_tool_call("apprentice_read", {"repo": str(repo), "files": ["big.py"], "task": "diff", "mode": "auto", "include_git_diff": True})
            r_rev = mcp_stdio.dispatch_tool_call("apprentice_review", {"repo": str(repo), "files": ["big.py"], "focus": "gpu"})
            r_dr = mcp_stdio.dispatch_tool_call("apprentice_draft", {"repo": str(repo), "target_file": "n.py", "prompt": "write test", "context_files": ["big.py"]})
            self.assertEqual((r_auto["status"], r_auto["tier"], r_auto["mode"]), ("ok", "0-GPU", "extract"))
            self.assertEqual((r_tasks["status"], r_tasks["tier"], r_tasks["ok_count"]), ("ok", "0-GPU", 2))
            for rej in (r_ans, r_diff, r_rev, r_dr):
                self.assertEqual((rej["status"], rej["tier"], rej["gpu_gate"]), ("handoff_to_cloud", "0-GPU", "ask"))
            self.assertTrue((r_rev.get("cpu_checks") or {}).get("git_diff"))
            md.assert_not_called()

        # 2) Cache round-trip (0-GPU -> on GPU -> 0gpu pause -> 0-GPU) + Neon -> Hydrogen bidirectional session_control writeback
        mgr2 = SprintManager()
        tr2 = Path(self._tmp.name) / "tr_m2_swap.jsonl"
        core.clear_read_cache()
        with mock.patch.dict(os.environ, {"APPRENTICE_GPU_GATE": "ask"}), \
             mock.patch("apprentice.core.get_sprint_manager", return_value=mgr2), \
             mock.patch("apprentice.mcp_stdio.get_sprint_manager", return_value=mgr2), \
             mock.patch("apprentice.core.discover_backend", return_value=pm) as md2, \
             mock.patch("apprentice.hook.discover_backend", return_value=pm), \
             mock.patch("apprentice.core.chat_completion", side_effect=fake_chat):
            c0 = mcp_stdio.dispatch_tool_call("apprentice_read", {"repo": str(repo), "files": ["big.py"], "task": "target_fn", "mode": "auto"})
            on_r = mcp_stdio.dispatch_tool_call("apprentice_runtime", {"action": "on"})
            c1 = mcp_stdio.dispatch_tool_call("apprentice_read", {"repo": str(repo), "files": ["big.py"], "task": "target_fn", "mode": "auto"})
            tr2.write_text(json.dumps({"step_index": 0, "type": "GENERIC", "content": json.dumps(on_r)}) + "\n", encoding="utf-8")
            self.assertEqual(hook.evaluate_hook_event({"hookEventName": "PreInvocation", "conversationId": "m2_sw", "modelName": "gemini-4-neon-high", "transcriptPath": str(tr2)}, now_override=100.0), {})
            md2.reset_mock()
            sw_msg = _hmsg(hook.evaluate_hook_event({"hookEventName": "PreInvocation", "conversationId": "m2_sw", "modelName": "gemini-4-hydrogen-xhigh", "transcriptPath": str(tr2)}, now_override=105.0))
            c2 = mcp_stdio.dispatch_tool_call("apprentice_read", {"repo": str(repo), "files": ["big.py"], "task": "target_fn", "mode": "auto"})
            ans2 = mcp_stdio.dispatch_tool_call("apprentice_read", {"repo": str(repo), "files": ["big.py"], "task": "target_fn", "mode": "answer"})
            back_msg = _hmsg(hook.evaluate_hook_event({"hookEventName": "PreInvocation", "conversationId": "m2_sw", "modelName": "gemini-4-neon-high", "lastUserInput": "Refactor big.py", "transcriptPath": str(tr2)}, now_override=110.0))
            self.assertEqual((c0["tier"], c1["tier"], c2["tier"]), ("0-GPU", "M", "0-GPU"))
            self.assertIn("GPU PAUSED — 0-GPU ACTIVE", sw_msg)
            self.assertEqual(ans2["status"], "handoff_to_cloud")
            self.assertIn("[APPRENTICE 0-GPU ACTIVE | GPU OFF]", back_msg)
            md2.assert_not_called()

        # 3) action="0gpu" keeps 0-GPU nudges alive w/o re-offering GPU; action="off" is a TRUE full kill-switch
        mgr3, mgr4 = SprintManager(), SprintManager()
        tr3, tr4 = Path(self._tmp.name) / "tr_0gpu.jsonl", Path(self._tmp.name) / "tr_off.jsonl"
        wide_step = json.dumps({"step_index": 1, "type": "PLANNER_RESPONSE", "tool_calls": [{"name": "read_file", "args": {"Path": str(repo / "big.py"), "StartLine": 1, "EndLine": 200}}] * 3}) + "\n"
        with mock.patch("apprentice.core.get_sprint_manager", return_value=mgr3), mock.patch("apprentice.mcp_stdio.get_sprint_manager", return_value=mgr3):
            p0g = mcp_stdio.dispatch_tool_call("apprentice_runtime", {"action": "0gpu"})
            self.assertEqual((p0g["status"], p0g["enabled"], p0g["gpu_enabled"]), ("ok", True, False))
        tr3.write_text(json.dumps({"step_index": 0, "type": "GENERIC", "content": json.dumps(p0g)}) + "\n" + wide_step, encoding="utf-8")
        m_0g = _hmsg(hook.evaluate_hook_event({"hookEventName": "PreInvocation", "conversationId": "m2_0g", "modelName": "gemini-4-neon-high", "lastUserInput": "Audit codebase", "transcriptPath": str(tr3)}, now_override=200.0))
        self.assertIn("[APPRENTICE NUDGE]", m_0g)
        self.assertNotIn("0-GPU ACTIVE | GPU OFF", m_0g)

        with mock.patch("apprentice.core.get_sprint_manager", return_value=mgr4), mock.patch("apprentice.mcp_stdio.get_sprint_manager", return_value=mgr4):
            poff = mcp_stdio.dispatch_tool_call("apprentice_runtime", {"action": "off"})
            self.assertEqual((poff["status"], poff["enabled"], poff["gpu_enabled"]), ("ok", False, False))
        tr4.write_text(json.dumps({"step_index": 0, "type": "GENERIC", "content": json.dumps(poff)}) + "\n" + wide_step, encoding="utf-8")
        self.assertEqual(hook.evaluate_hook_event({"hookEventName": "PreInvocation", "conversationId": "m2_off", "modelName": "gemini-4-hydrogen-xhigh", "transcriptPath": str(tr4)}, now_override=210.0), {})

        # 4) APPRENTICE_GPU_GATE=auto|off|invalid + Hydrogen Turn-1 auto guard + CLI `0gpu` subcommand
        with mock.patch.dict(os.environ, {"APPRENTICE_GPU_GATE": "auto"}):
            m_auto_h = _hmsg(hook.evaluate_hook_event({"hookEventName": "PreInvocation", "conversationId": "m2_ah", "modelName": "gemini-4-hydrogen-xhigh", "lastUserInput": "Audit codebase"}, now_override=300.0))
            self.assertIn("[APPRENTICE 0-GPU ONLY]", m_auto_h)
            self.assertEqual(hook.evaluate_hook_event({"hookEventName": "PreInvocation", "conversationId": "m2_ah", "modelName": "gemini-4-hydrogen-xhigh", "lastUserInput": "Audit codebase"}, now_override=305.0), {})
        with mock.patch.dict(os.environ, {"APPRENTICE_GPU_GATE": "off"}), mock.patch("apprentice.core.discover_backend") as md_off:
            self.assertEqual(core.run_read(repo=str(repo), files=["big.py"], task="target_fn", mode="answer")["status"], "handoff_to_cloud")
            self.assertEqual(core.run_runtime(action="on")["tier"], "0-GPU")
            md_off.assert_not_called()
        with mock.patch.dict(os.environ, {"APPRENTICE_GPU_GATE": "invalid_mode"}):
            self.assertEqual(sprint.resolve_gpu_gate(), "ask")
        from apprentice import __main__ as cli_mod
        with mock.patch.object(cli_mod, "run_runtime", return_value={"status": "ok", "gpu_enabled": False}) as m_rt:
            cli_mod.main(["0gpu", "--session-id", "SES-cli0gpu1"])
            m_rt.assert_called_once_with(action="0gpu", session_id="SES-cli0gpu1")

    def test_mode2_micro_polish_callhits_rebind_and_conceptual_fallback(self) -> None:
        import apprentice.core as core
        import apprentice.hook as hook
        import apprentice.sprint as sprint

        def _hmsg(res: dict) -> str:
            st = res.get("injectSteps") or []
            return st[0]["systemMessage"]["systemMessage"] if st else ""

        repo = Path(self._tmp.name) / "mp_repo"
        repo.mkdir()
        mod_src = (
            "def target_fn(x: int) -> int:\n    return x * 2\n\n"
            "def caller_fn(v: int) -> int:\n    return target_fn(v)\n\n"
            "def func(v: int) -> int:\n    return target_fn(v + 1)\n\n"
            + "".join(f"def pad_{i}(n: int) -> int:\n    return n + {i}\n" for i in range(220))
        )
        (repo / "mod.py").write_text(mod_src, encoding="utf-8")

        # 1) extract + callers preserves [call:caller_fn] and adversarial [call:func] through slim_wire_dict while stripping [func] mirror
        mgr1 = SprintManager()
        core.clear_read_cache()
        with mock.patch("apprentice.core.get_sprint_manager", return_value=mgr1), mock.patch("apprentice.mcp_stdio.get_sprint_manager", return_value=mgr1):
            r_call = mcp_stdio.dispatch_tool_call(
                "apprentice_read",
                {"repo": str(repo), "files": ["mod.py"], "mode": "extract", "task": "Show target_fn and all callers of target_fn"},
            )
            self.assertEqual(r_call["status"], "ok")
            self.assertTrue(any(b.get("name") == "target_fn" for b in (r_call.get("blocks") or [])))
            items_s = "\n".join(r_call.get("items") or [])
            self.assertIn("[call:caller_fn]", items_s)
            self.assertIn("[call:func]", items_s)
            self.assertNotIn("[func] target_fn", items_s)
            # Colon-slice end-to-end through MCP dispatch
            r_sl = mcp_stdio.dispatch_tool_call(
                "apprentice_read", {"repo": str(repo), "files": ["mod.py:1-6"], "mode": "slice", "task": "Read lines 1-6"}
            )
            self.assertEqual((r_sl["status"], r_sl["mode"], r_sl["slices"][0]["lines"]), ("ok", "slice", "L1-L6"))

            # 2) Conceptual auto fallback under GPU OFF (gate=ask) stamps gpu_fallback (fresh + cached); exact extract & gate=off omit it
            with mock.patch.dict(os.environ, {"APPRENTICE_GPU_GATE": "ask"}):
                core.clear_read_cache()
                r_conc1 = mcp_stdio.dispatch_tool_call(
                    "apprentice_read", {"repo": str(repo), "files": ["mod.py"], "mode": "auto", "task": "Explain the architecture of this module"}
                )
                r_conc2 = mcp_stdio.dispatch_tool_call(
                    "apprentice_read", {"repo": str(repo), "files": ["mod.py"], "mode": "auto", "task": "Explain the architecture of this module"}
                )
                r_exact = mcp_stdio.dispatch_tool_call(
                    "apprentice_read", {"repo": str(repo), "files": ["mod.py"], "mode": "auto", "task": "target_fn"}
                )
            self.assertEqual(r_conc1["mode"], "outline")
            self.assertIn("Engage local GPU?", r_conc1.get("gpu_fallback") or "")
            self.assertIn("Engage local GPU?", r_conc2.get("gpu_fallback") or "")
            self.assertNotIn("gpu_fallback", r_exact)
            with mock.patch.dict(os.environ, {"APPRENTICE_GPU_GATE": "off"}):
                core.clear_read_cache()
                r_off_g = mcp_stdio.dispatch_tool_call(
                    "apprentice_read", {"repo": str(repo), "files": ["mod.py"], "mode": "auto", "task": "Explain the architecture of this module"}
                )
                self.assertNotIn("gpu_fallback", r_off_g)

        # 3) MCP server restart rebind under gate=ask: dead SES-A PID emits [APPRENTICE GPU REBIND] once, deduplicates, honors Hydrogen swap, and CLI --session-id omits PID
        pm = ModelProfile("lmstudio", "http://127.0.0.1:1234/v1", "ONLINE_READY", "gemma-4-26b", 49152, "M", False, 2800.0, 90.0, 2, False, effective_slots=2)
        with mock.patch("apprentice.core.discover_backend", return_value=pm):
            cli_on = core.run_runtime(action="on", session_id="SES-cli999")
            self.assertNotIn("pid", sprint.get_session_control("SES-cli999"))
            self.assertEqual(cli_on["status"], "ok")

        sid_dead, sid_live = "SES-dead0001", "SES-live0002"
        sprint.set_session_control(sid_dead, enabled=True, gpu_enabled=True, forced=False, pid=999999)
        tr_rb = Path(self._tmp.name) / "tr_rebind.jsonl"
        tr_rb.write_text(json.dumps({"step_index": 0, "type": "GENERIC", "content": json.dumps({"session_id": sid_dead, "status": "ok", "enabled": True, "gpu_enabled": True})}) + "\n", encoding="utf-8")
        with mock.patch.dict(os.environ, {"APPRENTICE_GPU_GATE": "ask"}), \
             mock.patch("apprentice.hook.is_pid_alive", side_effect=lambda p: p != 999999), \
             mock.patch("apprentice.hook.discover_backend", return_value=pm):
            m_rb1 = _hmsg(hook.evaluate_hook_event({"hookEventName": "PreInvocation", "conversationId": "c_rb1", "modelName": "gemini-4-neon-high", "transcriptPath": str(tr_rb)}, now_override=400.0))
            m_rb2 = _hmsg(hook.evaluate_hook_event({"hookEventName": "PreInvocation", "conversationId": "c_rb1", "modelName": "gemini-4-neon-high", "transcriptPath": str(tr_rb)}, now_override=405.0))
            self.assertIn("[APPRENTICE GPU REBIND]", m_rb1)
            self.assertNotIn("user_confirmed", m_rb1)
            self.assertEqual(m_rb2, "")
            # Hydrogen swap after dead GPU session pauses GPU cleanly instead of rebinding!
            m_sw = _hmsg(hook.evaluate_hook_event({"hookEventName": "PreInvocation", "conversationId": "c_rb_sw", "modelName": "gemini-4-hydrogen-high", "transcriptPath": str(tr_rb)}, now_override=410.0))
            self.assertIn("GPU PAUSED — 0-GPU ACTIVE", m_sw)
            # Re-enable dead sid and rebind with live SES-B -> returns to normal ONLINE_READY flow
            sprint.set_session_control(sid_dead, enabled=True, gpu_enabled=True, forced=False, pid=999999)
            sprint.set_session_control(sid_live, enabled=True, gpu_enabled=True, forced=False, pid=os.getpid())
            with tr_rb.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"step_index": 1, "type": "GENERIC", "content": json.dumps({"session_id": sid_live, "status": "ok", "enabled": True, "gpu_enabled": True, "contract": {"gpu_calls": True}})}) + "\n")
            m_ok = _hmsg(hook.evaluate_hook_event({"hookEventName": "PreInvocation", "conversationId": "c_rb1", "modelName": "gemini-4-neon-high", "transcriptPath": str(tr_rb)}, now_override=420.0))
            self.assertNotIn("[APPRENTICE GPU REBIND]", m_ok)

    def test_h5_slim_stage6_rt12_hook_precision_compaction_recap_and_schema_lock(self) -> None:
        import apprentice.capabilities as cap_mod
        import apprentice.hook as hook_mod

        # Contract size ceiling <= 1,180 B & MCP schema lock (4 tools / 24 W3B params / 26 W4 hard ceiling)
        c3b_bytes = len(json.dumps(cap_mod.build_inline_contract("3B", "M"), separators=(",", ":")))
        self.assertLessEqual(c3b_bytes, 1180, f"contract={c3b_bytes}B")
        defs_3b = get_tool_definitions("3B", "M")
        self.assertEqual(len(defs_3b), 4)
        self.assertEqual(sum(len((d.get("inputSchema") or {}).get("properties") or {}) for d in defs_3b), 24)
        defs = get_tool_definitions()
        self.assertEqual(len(defs), 4)
        self.assertEqual(sum(len((d.get("inputSchema") or {}).get("properties") or {}) for d in defs), 26)

        # _is_substantial_draft excludes /.gemini/, /brain/, and >95L; accepts 70L test files
        self.assertFalse(_is_substantial_draft("/workspace/.gemini/antigravity-cli/brain/x/scratch/a.py", {"Content": "x=1\n" * 70}))
        self.assertFalse(_is_substantial_draft("tests/test_big.py", {"Content": "x=1\n" * 120}))
        self.assertTrue(_is_substantial_draft("tests/test_ok.py", {"Content": "x=1\n" * 70}))

        # DRY _build_compaction_recap restores [CONTRACT RECAP], async_job=True, and apprentice_draft
        pm = ModelProfile("lmstudio", "http://127.0.0.1:1234/v1", "ONLINE_READY", "gemma-4-26b", 49152, "M", False, 2800.0, 90.0, 2, False, effective_slots=2)
        recap = hook_mod._build_compaction_recap(pm, wave="3B")
        self.assertIn("[CONTRACT RECAP]", recap)
        self.assertIn("async_job=True", recap)
        self.assertIn("apprentice_draft:", recap)

        # 0-GPU apprentice_read sets apprentice_used=True without setting draft_used=True
        tr_du = Path(self._tmp.name) / "tr_draft_used.jsonl"
        tr_du.write_text(
            json.dumps({"type": "PLANNER_RESPONSE", "tool_calls": [{"name": "apprentice_read", "args": {"files": ["a.py"]}}]}) + "\n",
            encoding="utf-8",
        )
        d1 = hook_mod.scan_transcript_delta(tr_du, 0)
        self.assertTrue(d1["apprentice_used"])
        self.assertFalse(d1["draft_used"])

    def test_option_a_auto_default_recency_lru_rebind_and_turn1_light_cutoff(self) -> None:
        """Option A hardening: default gpu_gate=auto, recency LRU bound_sids, repeated rebind, Turn-1 Light cutoff & Neon<->Hydrogen auto-resume."""
        import apprentice.core as core
        import apprentice.hook as hook
        import apprentice.sprint as sprint

        def _hmsg(res: dict) -> str:
            return (((res.get("injectSteps") or [{}])[0]).get("systemMessage") or {}).get("systemMessage") or ""

        # V1: resolve_gpu_gate() defaults to 'auto' when unset; invalid non-empty fails closed to 'ask'
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("APPRENTICE_GPU_GATE", None)
            with mock.patch("apprentice.sprint.load_apprentice_config", return_value={}):
                self.assertEqual(sprint.resolve_gpu_gate(), "auto")
        with mock.patch.dict(os.environ, {"APPRENTICE_GPU_GATE": "typo_val"}):
            self.assertEqual(sprint.resolve_gpu_gate(), "ask")

        # V2 (Bug #1): Alphabetically-earlier live session IDs (SES-23..., SES-a8...) are NEVER evicted by SES-c0..f9!
        old_sids = [f"SES-f{i}000000" for i in range(8)]
        merged = hook._merge_recent_ids(old_sids, ["SES-23bcc440", "SES-a823a19d"], 8)
        self.assertEqual(len(merged), 8)
        self.assertEqual(merged[-2:], ["SES-23bcc440", "SES-a823a19d"])
        self.assertNotIn("SES-f0000000", merged)

        # V3 (Bug #2): Repeated MCP restarts under gate=ask fire [APPRENTICE GPU REBIND] for each new unbound session & deduplicate per session
        pm = ModelProfile("lmstudio", "http://127.0.0.1:1234/v1", "ONLINE_READY", "gemma-4-26b", 49152, "M", False, 1280.0, 57.0, 2, False, effective_slots=2)
        sprint.set_session_control("SES-f9999999", enabled=True, gpu_enabled=True, forced=False, pid=999999)
        tr_rep = Path(self._tmp.name) / "tr_rep_rebind.jsonl"
        tr_rep.write_text(
            json.dumps({"step_index": 0, "type": "GENERIC", "content": json.dumps({"session_id": "SES-f9999999", "status": "ok", "enabled": True, "gpu_enabled": True})}) + "\n"
            + json.dumps({"step_index": 1, "type": "GENERIC", "content": json.dumps({"session_id": "SES-23bcc440", "status": "ok"})}) + "\n",
            encoding="utf-8",
        )
        with mock.patch.dict(os.environ, {"APPRENTICE_GPU_GATE": "ask"}), \
             mock.patch("apprentice.hook.is_pid_alive", side_effect=lambda p: p != 999999), \
             mock.patch("apprentice.hook.discover_backend", return_value=pm):
            rb1 = _hmsg(hook.evaluate_hook_event({"hookEventName": "PreInvocation", "conversationId": "c_rep", "modelName": "gemini-4-neon-high", "transcriptPath": str(tr_rep)}, now_override=500.0))
            rb1_dup = _hmsg(hook.evaluate_hook_event({"hookEventName": "PreInvocation", "conversationId": "c_rep", "modelName": "gemini-4-neon-high", "transcriptPath": str(tr_rep)}, now_override=505.0))
            self.assertIn("[APPRENTICE GPU REBIND]", rb1)
            self.assertEqual(rb1_dup, "")
            # Second restart (brand-new SES-a823a19d, same ctrl_ts!) MUST re-fire rebind cleanly once!
            with tr_rep.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"step_index": 2, "type": "GENERIC", "content": json.dumps({"session_id": "SES-a823a19d", "status": "ok"})}) + "\n")
            rb2 = _hmsg(hook.evaluate_hook_event({"hookEventName": "PreInvocation", "conversationId": "c_rep", "modelName": "gemini-4-neon-high", "transcriptPath": str(tr_rep)}, now_override=510.0))
            self.assertIn("[APPRENTICE GPU REBIND]", rb2)

        # V4 (Bug #4 + Option A auto default): Turn-1 Hydrogen cutoff blocks GPU on very first MCP call (even with bound_sids=[]); Neon auto-engages & auto-resumes after Hydrogen swap while honoring explicit 0gpu!
        repo = Path(self._tmp.name) / "repo_opt_a"
        repo.mkdir()
        (repo / "arch.py").write_text("\n".join(f"def fn_{i}(x):\n    return x + {i}" for i in range(180)) + "\n", encoding="utf-8")

        def fake_chat(*_a, **_kw):
            return {
                "content": json.dumps({"summary": "Architecture overview", "items": [{"file": "arch.py", "start_line": 1, "end_line": 2, "quote": "def fn_0(x):", "finding": "entry"}]}),
                "elapsed_s": 0.1, "prompt_tokens": 120, "completion_tokens": 25, "finish_reason": "stop", "context_truncated_by_server": False,
            }

        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("APPRENTICE_GPU_GATE", None)
            with mock.patch("apprentice.sprint.load_apprentice_config", return_value={}):
                # 4a) Fresh Hydrogen Turn 1 (bound_sids=[]) stamps host cutoff -> immediate Turn-1 MCP conceptual read stays strictly 0-GPU!
                mgr_h = SprintManager()
                core.clear_read_cache()
                with mock.patch("apprentice.core.get_sprint_manager", return_value=mgr_h), \
                     mock.patch("apprentice.mcp_stdio.get_sprint_manager", return_value=mgr_h), \
                     mock.patch("apprentice.core.discover_backend") as md_h:
                    m_h1 = _hmsg(hook.evaluate_hook_event({"hookEventName": "PreInvocation", "conversationId": "c_opt_h", "modelName": "gemini-4-hydrogen-xhigh", "lastUserInput": "Explain arch.py"}, now_override=600.0))
                    r_h1 = mcp_stdio.dispatch_tool_call("apprentice_read", {"repo": str(repo), "files": ["arch.py"], "mode": "auto", "task": "Explain the architecture of this module"})
                    self.assertIn("[APPRENTICE 0-GPU ONLY]", m_h1)
                    self.assertEqual((r_h1["status"], r_h1["tier"]), ("ok", "0-GPU"))
                    md_h.assert_not_called()

                # 4b) Fresh Neon Turn 1 -> GPU ON immediately (0 ask-first), Neon -> Hydrogen pauses GPU, Hydrogen -> Neon auto-resumes GPU!
                mgr_n = SprintManager()
                tr_n = Path(self._tmp.name) / "tr_opt_n.jsonl"
                core.clear_read_cache()
                with mock.patch("apprentice.core.get_sprint_manager", return_value=mgr_n), \
                     mock.patch("apprentice.mcp_stdio.get_sprint_manager", return_value=mgr_n), \
                     mock.patch("apprentice.core.discover_backend", return_value=pm), \
                     mock.patch("apprentice.hook.discover_backend", return_value=pm), \
                     mock.patch("apprentice.core.chat_completion", side_effect=fake_chat):
                    r_n1_h = hook.evaluate_hook_event({"hookEventName": "PreInvocation", "conversationId": "c_opt_n", "modelName": "gemini-4-neon-high", "lastUserInput": "Explain arch.py"}, now_override=700.0)
                    umd_n1 = ((((r_n1_h.get("injectSteps") or [{}])[0]).get("systemMessage") or {}).get("metadata") or {}).get("user_markdown") or ""
                    r_n1 = mcp_stdio.dispatch_tool_call("apprentice_read", {"repo": str(repo), "files": ["arch.py"], "mode": "auto", "task": "Explain the architecture of this module"})
                    self.assertIn("ONLINE_READY", umd_n1)
                    self.assertIn("[APPRENTICE TIER M]", _hmsg(r_n1_h))
                    self.assertEqual((r_n1["status"], r_n1["tier"]), ("ok", "M"))
                    # Record Neon's active session in transcript, then swap to Hydrogen -> pauses GPU
                    tr_n.write_text(json.dumps({"step_index": 0, "type": "GENERIC", "content": json.dumps({"session_id": mgr_n.session_id, "status": "ok"})}) + "\n", encoding="utf-8")
                    m_sw_h = _hmsg(hook.evaluate_hook_event({"hookEventName": "PreInvocation", "conversationId": "c_opt_n", "modelName": "gemini-4-hydrogen-xhigh", "transcriptPath": str(tr_n)}, now_override=705.0))
                    self.assertIn("GPU PAUSED — 0-GPU ACTIVE", m_sw_h)
                    self.assertFalse(sprint.is_session_gpu_allowed(mgr_n.session_id, via_mcp=True))
                    # Swap BACK to Neon (not declined) -> GPU auto-resumes cleanly!
                    r_sw_n = hook.evaluate_hook_event({"hookEventName": "PreInvocation", "conversationId": "c_opt_n", "modelName": "gemini-4-neon-high", "transcriptPath": str(tr_n)}, now_override=710.0)
                    umd_sw_n = ((((r_sw_n.get("injectSteps") or [{}])[0]).get("systemMessage") or {}).get("metadata") or {}).get("user_markdown") or ""
                    self.assertIn("ONLINE_READY", umd_sw_n)
                    self.assertTrue(sprint.is_session_gpu_allowed(mgr_n.session_id, via_mcp=True))
                    # Explicit action="0gpu" (declined=True) MUST stay paused even on Neon!
                    p_0g = mcp_stdio.dispatch_tool_call("apprentice_runtime", {"action": "0gpu"})
                    with tr_n.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps({"step_index": 1, "type": "GENERIC", "content": json.dumps(p_0g)}) + "\n")
                    hook.evaluate_hook_event({"hookEventName": "PreInvocation", "conversationId": "c_opt_n", "modelName": "gemini-4-neon-high", "transcriptPath": str(tr_n)}, now_override=715.0)
                    self.assertFalse(sprint.is_session_gpu_allowed(mgr_n.session_id, via_mcp=True))

                # V5: Unknown host ('auto') stays fail-closed 0-GPU, while already-bound Mid-Deep session is immune to concurrent Light host gate!
                sid_bound = "SES-boundneon"
                sprint.set_session_control(sid_bound, enabled=True, gpu_enabled=True, forced=False)
                r_unk = hook.evaluate_hook_event({"hookEventName": "PreInvocation", "conversationId": "c_opt_unk", "modelName": "auto", "lastUserInput": "Audit codebase"}, now_override=800.0)
                self.assertEqual(r_unk, {})
                self.assertFalse(sprint.is_session_gpu_allowed("SES-freshunk", via_mcp=True))
                self.assertTrue(sprint.is_session_gpu_allowed(sid_bound, via_mcp=True))


if __name__ == "__main__":
    unittest.main()
