"""Tests for pure-stdlib MCP JSON-RPC 2.0 server and backend-agnostic lifecycle hook."""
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

from apprentice.hook import evaluate_hook_event
import apprentice.mcp_stdio as mcp_stdio
from apprentice.mcp_stdio import TOOL_DEFINITIONS, handle_jsonrpc_message, serve_stdio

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

        # Enforce hard production code & instruction anti-bloat ceilings (ARCHITECTURE.md v3.1)
        prod_lines = sum(
            len(p.read_text(encoding="utf-8").splitlines())
            for p in (REPO_ROOT / "apprentice").glob("*.py")
        )
        self.assertLessEqual(prod_lines, 5000, f"Production code exceeded 5000L tripwire: {prod_lines}L")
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

    def test_mcp_concurrent_tools_call_does_not_serialize(self) -> None:
        req1 = json.dumps({"jsonrpc": "2.0", "id": 10, "method": "tools/call", "params": {"name": "slow", "arguments": {}}}) + "\n"
        req2 = json.dumps({"jsonrpc": "2.0", "id": 11, "method": "tools/call", "params": {"name": "fast", "arguments": {}}}) + "\n"
        in_buf = BytesIO((req1 + req2).encode("utf-8"))
        out_buf = BytesIO()
        started_slow = threading.Event()
        fast_done = threading.Event()

        def fake_dispatch(name: str, _args: dict | None) -> dict:
            if name == "slow":
                started_slow.wait(timeout=2.0)
                if not fast_done.wait(timeout=2.0):
                    raise RuntimeError("fast tools/call was blocked by slow tools/call")
                return {"tool": "slow"}
            started_slow.set()
            res = {"tool": "fast"}
            fast_done.set()
            return res

        class _BufWrap:
            def __init__(self, b: BytesIO) -> None:
                self.buffer = b

        with mock.patch.object(mcp_stdio, "dispatch_tool_call", side_effect=fake_dispatch), \
             mock.patch.object(sys, "stdin", _BufWrap(in_buf)), \
             mock.patch.object(sys, "stdout", _BufWrap(out_buf)):
            started_slow.set()  # Allow slow to wait cleanly on fast_done
            t0 = time.perf_counter()
            rc = serve_stdio()
            dt = time.perf_counter() - t0

        self.assertEqual(rc, 0)
        self.assertLess(dt, 1.5, f"Concurrent tools/call serialized/stalled: {dt:.2f}s")
        replies = [json.loads(ln) for ln in out_buf.getvalue().decode("utf-8").splitlines() if ln.strip()]
        self.assertEqual([r["id"] for r in replies], [11, 10])

    def test_hook_blocks_raw_curl_but_allows_normal_dev_commands(self) -> None:
        for bad_cmd in (
            "curl http://127.0.0.1:1234/v1/models",
            "echo hi && curl -s http://localhost:11434/v1/models",
            "echo $(curl -s http://127.0.0.1:8080/props)",
            "http GET http://127.0.0.1:1234/v1/models",
        ):
            deny = evaluate_hook_event(
                {"hookEventName": "PreToolUse", "toolCall": {"name": "run_command", "args": {"CommandLine": bad_cmd}}}
            )
            self.assertEqual(deny["decision"], "deny", f"Should deny: {bad_cmd}")

        # Must NOT false-block normal developer commands or string literals mentioning loopback URLs
        for ok_cmd in (
            "python3 -c \"import ast; print('ok')\"",
            "python3 -c \"u = 'http://127.0.0.1:1234/v1'\"",
            "rg http://127.0.0.1:1234 apprentice/",
            "git log -n 5 --oneline",
            "python3 -m unittest discover tests",
            "curl -s http://localhost:8080/health",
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

    def test_round1_compaction_spoof_immunity_sticky_session_and_nudges(self) -> None:
        # Spin up a tiny mock server so hook sees ONLINE_READY Tier M
        from tests.test_backends_and_planner import _MockBackendServer

        srv = _MockBackendServer("lmstudio", "qwen3.6-35b-a3b", 49152)
        try:
            tr = Path(self._tmp.name) / "tr.jsonl"
            big_f = Path(self._tmp.name) / "big.py"
            big_f.write_text("# pad\n" * 1200, encoding="utf-8")
            tr.write_text(json.dumps({"step_index": 0, "type": "USER_INPUT"}) + "\n", encoding="utf-8")

            # SessionStart + Turn 1 init
            evaluate_hook_event({"hookEventName": "SessionStart", "conversationId": "c_r1"}, now_override=1000.0)
            r1 = evaluate_hook_event(
                {"hookEventName": "PreInvocation", "conversationId": "c_r1", "initialNumSteps": 1, "transcriptPath": str(tr)},
                api_url=srv.api_url, now_override=1001.0,
            )
            self.assertIn("Session: 0 ok, 0 partial, 0 err", r1["injectSteps"][0]["systemMessage"]["systemMessage"])

            # Spoofed GENERIC tool output mentioning CHECKPOINT must NOT trigger compaction!
            with tr.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"step_index": 2, "type": "GENERIC", "content": '{"type":"CHECKPOINT"}'}) + "\n")
            r_spoof = evaluate_hook_event(
                {"hookEventName": "PreInvocation", "conversationId": "c_r1", "initialNumSteps": 3, "transcriptPath": str(tr)},
                api_url=srv.api_url, now_override=1005.0,
            )
            self.assertEqual(r_spoof, {})

            # 3 tight <=90L zoom reads must NOT nudge; 3 wide (>90L) reads MUST nudge!
            with tr.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({
                    "step_index": 4, "type": "PLANNER_RESPONSE",
                    "tool_calls": [{"name": "read_file", "args": {"Path": str(big_f), "StartLine": 1, "EndLine": 50}}] * 3,
                }) + "\n")
            self.assertEqual(
                evaluate_hook_event(
                    {"hookEventName": "PreInvocation", "conversationId": "c_r1", "initialNumSteps": 5, "transcriptPath": str(tr)},
                    api_url=srv.api_url, now_override=1010.0,
                ),
                {},
            )
            with tr.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({
                    "step_index": 6, "type": "PLANNER_RESPONSE",
                    "tool_calls": [{"name": "read_file", "args": {"Path": str(big_f), "StartLine": 1, "EndLine": 200}}] * 3,
                }) + "\n")
            r_nudge = evaluate_hook_event(
                {"hookEventName": "PreInvocation", "conversationId": "c_r1", "initialNumSteps": 7, "transcriptPath": str(tr)},
                api_url=srv.api_url, now_override=1015.0,
            )
            self.assertIn("[APPRENTICE NUDGE]", r_nudge["injectSteps"][0]["systemMessage"]["systemMessage"])

            # Real top-level CHECKPOINT triggers [COMPACTION RE-SYNC]
            with tr.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"step_index": 8, "type": "CHECKPOINT", "content": "# Resuming"}) + "\n")
            r_comp = evaluate_hook_event(
                {"hookEventName": "PreInvocation", "conversationId": "c_r1", "initialNumSteps": 9, "transcriptPath": str(tr)},
                api_url=srv.api_url, now_override=1020.0,
            )
            self.assertIn("[COMPACTION RE-SYNC]", r_comp["injectSteps"][0]["systemMessage"]["systemMessage"])

            # Pre-commit Second-Eyes must NOT be masked by an earlier read/draft nudge cooldown!
            with tr.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({
                    "step_index": 10, "type": "PLANNER_RESPONSE",
                    "tool_calls": [
                        {"name": "edit_file", "args": {"Path": "/repo/apprentice/core.py"}},
                        {"name": "read_file", "args": {"Path": "/repo/skills/pre-commit-gate/SKILL.md"}},
                    ],
                }) + "\n")
            r_se = evaluate_hook_event(
                {"hookEventName": "PreInvocation", "conversationId": "c_r1", "initialNumSteps": 11, "transcriptPath": str(tr)},
                api_url=srv.api_url, now_override=1025.0,
            )
            self.assertIn("[APPRENTICE SECOND-EYES]", r_se["injectSteps"][0]["systemMessage"]["systemMessage"])

            # Verify Tier M slot-aware routing hint and >=80L standalone draft nudge (while tiny <80L skips)
            self.assertIn("tasks=[<= 2 sync]", r1["injectSteps"][0]["systemMessage"]["systemMessage"])
            tr2 = Path(self._tmp.name) / "tr_drafts.jsonl"
            tr2.write_text(json.dumps({"step_index": 0, "type": "USER_INPUT"}) + "\n", encoding="utf-8")
            evaluate_hook_event({"hookEventName": "SessionStart", "conversationId": "c_dr"}, now_override=2000.0)
            evaluate_hook_event({"hookEventName": "PreInvocation", "conversationId": "c_dr", "initialNumSteps": 1, "transcriptPath": str(tr2)}, api_url=srv.api_url, now_override=2001.0)
            # Tiny 20-line scratch scripts must NOT trigger a draft nudge
            small_code = "x = 1\n" * 20
            with tr2.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({
                    "step_index": 2, "type": "PLANNER_RESPONSE",
                    "tool_calls": [
                        {"name": "write_file", "args": {"Path": "/tmp/scratch/tiny1.py", "Content": small_code}},
                        {"name": "write_file", "args": {"Path": "/tmp/scratch/tiny2.py", "Content": small_code}},
                    ],
                }) + "\n")
            self.assertEqual(
                evaluate_hook_event({"hookEventName": "PreInvocation", "conversationId": "c_dr", "initialNumSteps": 3, "transcriptPath": str(tr2)}, api_url=srv.api_url, now_override=2002.0),
                {},
            )
            # Substantial >=80L standalone scratch/test scripts MUST trigger apprentice_draft nudge
            big_code = "def f():\n    return 1\n" * 45
            with tr2.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({
                    "step_index": 4, "type": "PLANNER_RESPONSE",
                    "tool_calls": [
                        {"name": "write_file", "args": {"Path": "/tmp/scratch/a.py", "Content": big_code}},
                        {"name": "write_file", "args": {"Path": "/repo/tests/test_new_mod.py", "Content": big_code}},
                    ],
                }) + "\n")
            r_dn = evaluate_hook_event({"hookEventName": "PreInvocation", "conversationId": "c_dr", "initialNumSteps": 5, "transcriptPath": str(tr2)}, api_url=srv.api_url, now_override=2005.0)
            dn_msg = r_dn["injectSteps"][0]["systemMessage"]["systemMessage"]
            self.assertIn("apprentice_draft", dn_msg)
            self.assertNotIn("apprentice_read", dn_msg)

            # Round 2 Precision: exempt paths, 87-line >=4KB file, mapped_files zoom, and one-shot [APPRENTICE READY]
            tr3 = Path(self._tmp.name) / "tr_r2.jsonl"
            tr3.write_text(json.dumps({"step_index": 0, "type": "USER_INPUT"}) + "\n", encoding="utf-8")
            base_dir = Path(self._tmp.name)
            short_dense = base_dir / "dense_87.md"
            short_dense.write_text(("x" * 75 + "\n") * 87, encoding="utf-8")  # >6KB, only 87 lines
            sys_out = base_dir / ".system_generated" / "steps" / "1" / "output.txt"
            sys_out.parent.mkdir(parents=True)
            sys_out.write_text("# out padding 1234567890\n" * 300, encoding="utf-8")
            skill_f = base_dir / "skills" / "demo" / "SKILL.md"
            skill_f.parent.mkdir(parents=True)
            skill_f.write_text("# skill padding 1234567890\n" * 300, encoding="utf-8")
            stage_f = base_dir / "apprentice_staging" / "draft.py"
            stage_f.parent.mkdir(parents=True)
            stage_f.write_text("# draft padding 1234567890\n" * 300, encoding="utf-8")
            mem_active = base_dir / "memory" / "Projects" / "Apprentice" / "Apprentice.md"
            mem_active.parent.mkdir(parents=True)
            mem_active.write_text("# mem padding 1234567890\n" * 300, encoding="utf-8")
            mem_arch = base_dir / "memory" / "Projects" / "Apprentice" / "Archive" / "old.md"
            mem_arch.parent.mkdir(parents=True)
            mem_arch.write_text("# arch padding 1234567890\n" * 300, encoding="utf-8")
            mapped_src = base_dir / "repo" / "apprentice" / "core.py"
            mapped_src.parent.mkdir(parents=True)
            mapped_src.write_text("# code padding 1234567890\n" * 300, encoding="utf-8")

            evaluate_hook_event({"hookEventName": "SessionStart", "conversationId": "c_r2"}, now_override=3000.0)
            evaluate_hook_event({"hookEventName": "PreInvocation", "conversationId": "c_r2", "initialNumSteps": 1, "transcriptPath": str(tr3)}, api_url=srv.api_url, now_override=3001.0)
            # Map core.py via apprentice_read (real JSON-string Arguments format), then zoom read + read exempt files -> ZERO nudges
            with tr3.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({
                    "step_index": 2, "type": "PLANNER_RESPONSE",
                    "tool_calls": [{
                        "name": "call_mcp_tool",
                        "args": {
                            "ToolName": '"apprentice_read"',
                            "Arguments": json.dumps({"repo": str(base_dir / "repo"), "tasks": [{"files": ["apprentice/core.py#L1-L200"], "task": "map"}]}),
                        },
                    }],
                }) + "\n")
            evaluate_hook_event({"hookEventName": "PreInvocation", "conversationId": "c_r2", "initialNumSteps": 3, "transcriptPath": str(tr3)}, api_url=srv.api_url, now_override=3002.0)
            with tr3.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({
                    "step_index": 4, "type": "PLANNER_RESPONSE",
                    "tool_calls": [
                        {"name": "read_file", "args": {"Path": str(short_dense)}},
                        {"name": "read_file", "args": {"Path": str(sys_out)}},
                        {"name": "read_file", "args": {"Path": str(skill_f)}},
                        {"name": "read_file", "args": {"Path": str(stage_f)}},
                        {"name": "read_file", "args": {"Path": str(mem_active)}},
                        {"name": "read_file", "args": {"Path": str(mapped_src), "StartLine": 1, "EndLine": 250}},
                    ],
                }) + "\n")
            self.assertEqual(
                evaluate_hook_event({"hookEventName": "PreInvocation", "conversationId": "c_r2", "initialNumSteps": 5, "transcriptPath": str(tr3)}, api_url=srv.api_url, now_override=3003.0),
                {},
            )
            # Reading 3 unmapped Archive files MUST still nudge
            with tr3.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({
                    "step_index": 6, "type": "PLANNER_RESPONSE",
                    "tool_calls": [{"name": "read_file", "args": {"Path": str(mem_arch)}}] * 3,
                }) + "\n")
            r_arch = evaluate_hook_event({"hookEventName": "PreInvocation", "conversationId": "c_r2", "initialNumSteps": 7, "transcriptPath": str(tr3)}, api_url=srv.api_url, now_override=3004.0)
            self.assertIn("[APPRENTICE NUDGE]", r_arch["injectSteps"][0]["systemMessage"]["systemMessage"])

            # One-shot [APPRENTICE READY] fires once when active_jobs.json flips to done, then stays quiet
            aj = Path(os.environ["APPRENTICE_CACHE_DIR"]) / "active_jobs.json"
            aj.write_text(json.dumps([{"job_id": "SPR-ready1", "kind": "draft", "status": "done", "pid": os.getpid(), "updated_at": 3005.0, "collected": False}]), encoding="utf-8")
            r_rdy1 = evaluate_hook_event({"hookEventName": "PreInvocation", "conversationId": "c_r2", "initialNumSteps": 8, "transcriptPath": str(tr3)}, api_url=srv.api_url, now_override=3006.0)
            self.assertIn("[APPRENTICE READY]", r_rdy1["injectSteps"][0]["systemMessage"]["systemMessage"])
            self.assertIn("SPR-ready1", r_rdy1["injectSteps"][0]["systemMessage"]["systemMessage"])
            r_rdy2 = evaluate_hook_event({"hookEventName": "PreInvocation", "conversationId": "c_r2", "initialNumSteps": 9, "transcriptPath": str(tr3)}, api_url=srv.api_url, now_override=3007.0)
            self.assertEqual(r_rdy2, {})
            # [APPRENTICE READY] must not overwrite last_notified_at when drift_due=False, and drift_due must not penalize ignored_nudges
            st_r2 = json.loads((Path(os.environ["APPRENTICE_CACHE_DIR"]) / "hook_state" / "c_r2.json").read_text(encoding="utf-8"))
            self.assertEqual(st_r2["last_notified_at"], 3001.0)
            aj.unlink()
            with tr3.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"step_index": 10, "type": "PLANNER_RESPONSE", "tool_calls": [{"name": "read_file", "args": {"Path": str(mem_arch)}}] * 3}) + "\n")
            prev_ign = st_r2["ignored_nudges"]
            r_drf = evaluate_hook_event({"hookEventName": "PreInvocation", "conversationId": "c_r2", "initialNumSteps": 95, "transcriptPath": str(tr3)}, api_url=srv.api_url, now_override=3010.0)
            self.assertIn("APPRENTICE=ONLINE_READY", r_drf["injectSteps"][0]["systemMessage"]["systemMessage"])
            st_r2_after = json.loads((Path(os.environ["APPRENTICE_CACHE_DIR"]) / "hook_state" / "c_r2.json").read_text(encoding="utf-8"))
            self.assertEqual(st_r2_after["ignored_nudges"], prev_ign)
            self.assertEqual(st_r2_after["missed_reads"], 3)

            # Sprint 3 Option E2: active-session conv_ctx_saved_pct compounds per step and resets active window on CHECKPOINT
            tr_e2 = Path(self._tmp.name) / "tr_e2.jsonl"
            tr_e2.write_text(json.dumps({"step_index": 0, "type": "USER_INPUT"}) + "\n", encoding="utf-8")
            t_start = time.time() - 60.0
            evaluate_hook_event({"hookEventName": "SessionStart", "conversationId": "c_e2"}, now_override=t_start)
            evaluate_hook_event(
                {"hookEventName": "PreInvocation", "conversationId": "c_e2", "initialNumSteps": 1, "transcriptPath": str(tr_e2)},
                api_url=srv.api_url, now_override=t_start + 1.0,
            )
            # Log one Apprentice offload saving 10,000 tokens inside this session window
            from apprentice.sprint import record_telemetry_event
            record_telemetry_event({"tool": "read", "status": "ok", "deep": False, "cloud_tokens_saved_est": 10000, "cloud_baseline_tokens_est": 11000})
            # Append 2 PLANNER_RESPONSE steps (30k actual prompt tokens each -> 60k actual vs 20k avoided => 25.0% conv ctx)
            with tr_e2.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"step_index": 2, "type": "PLANNER_RESPONSE", "input_tokens": 5000, "cache_read_tokens": 25000}) + "\n")
                fh.write(json.dumps({"step_index": 3, "type": "PLANNER_RESPONSE", "usage": {"input_tokens": 4000, "cache_read_input_tokens": 26000}}) + "\n")
            r_e2 = evaluate_hook_event(
                {"hookEventName": "PreInvocation", "conversationId": "c_e2", "initialNumSteps": 90, "transcriptPath": str(tr_e2)},
                api_url=srv.api_url, now_override=time.time() + 10.0,
            )
            msg_e2 = r_e2["injectSteps"][0]["systemMessage"]["systemMessage"]
            self.assertIn("~25.0% conv ctx", msg_e2)

            # Compaction resets active window (so pre-compaction 10k is banked, NOT re-counted on post-compaction steps!)
            with tr_e2.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"step_index": 91, "type": "CHECKPOINT", "content": "# Compacted"}) + "\n")
                fh.write(json.dumps({"step_index": 92, "type": "PLANNER_RESPONSE", "input_tokens": 20000, "cache_read_tokens": 0}) + "\n")
            r_e2_comp = evaluate_hook_event(
                {"hookEventName": "PreInvocation", "conversationId": "c_e2", "initialNumSteps": 93, "transcriptPath": str(tr_e2)},
                api_url=srv.api_url, now_override=time.time() + 20.0,
            )
            # 20k banked avoided / (60k + 20k actual + 20k avoided) = 20k / 100k = 20.0% conv ctx!
            self.assertIn("~20.0% conv ctx", r_e2_comp["injectSteps"][0]["systemMessage"]["systemMessage"])
        finally:
            srv.close()


if __name__ == "__main__":
    unittest.main()
