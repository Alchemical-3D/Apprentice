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

        # Enforce hard cloud-facing prompt caps; track Python LOC as a non-blocking soft advisory
        prod_lines = sum(
            len(p.read_text(encoding="utf-8").splitlines())
            for p in (REPO_ROOT / "apprentice").glob("*.py")
        )
        if prod_lines > 5400:
            import warnings
            warnings.warn(f"[ADVISORY] Production code at {prod_lines}L (soft guideline ~5400L)", stacklevel=1)
        agents_bytes = (REPO_ROOT / "plugin" / "rules" / "AGENTS.md").stat().st_size
        skill_bytes = (REPO_ROOT / "plugin" / "skills" / "apprentice" / "SKILL.md").stat().st_size
        self.assertLessEqual(agents_bytes, 800, f"AGENTS.md exceeded 800B cap: {agents_bytes}B")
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

    def _engage_conv_via_transcript(self, conv_id: str, tr: Path, sid: str = "SES-1111aaaa", *, forced: bool = False) -> None:
        from apprentice.sprint import set_session_control
        set_session_control(sid, enabled=True, forced=forced)
        with tr.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"step_index": 0, "type": "GENERIC", "content": json.dumps({"session_id": sid, "status": "ok", "enabled": True})}) + "\n")

    def test_hook_session_start_and_preinvocation(self) -> None:
        self.assertEqual(evaluate_hook_event({"hookEventName": "SessionStart", "conversationId": "c1"}), {})
        # Default OFF stays silent with zero discovery probes on PreInvocation
        with mock.patch("apprentice.hook.discover_backend") as m_disc:
            self.assertEqual(evaluate_hook_event({"hookEventName": "PreInvocation", "conversationId": "c1"}), {})
            m_disc.assert_not_called()
        # Once engaged via session state, reports OFFLINE cleanly once then stays quiet
        tr_c1 = Path(self._tmp.name) / "tr_c1.jsonl"
        tr_c1.write_text("", encoding="utf-8")
        self._engage_conv_via_transcript("c1", tr_c1, "SES-c1000001")
        res1 = evaluate_hook_event(
            {"hookEventName": "PreInvocation", "conversationId": "c1", "transcriptPath": str(tr_c1)},
            api_url="http://127.0.0.1:1",
        )
        self.assertEqual(len(res1.get("injectSteps") or []), 1)
        self.assertIn("OFFLINE", res1["injectSteps"][0]["systemMessage"]["systemMessage"])
        res2 = evaluate_hook_event(
            {"hookEventName": "PreInvocation", "conversationId": "c1", "transcriptPath": str(tr_c1)},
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
            big_f.write_text("# pad\n" * 2000, encoding="utf-8")  # 12 KB (> 10 KB GPU floor)
            tr.write_text(json.dumps({"step_index": 0, "type": "USER_INPUT"}) + "\n", encoding="utf-8")
            self._engage_conv_via_transcript("c_r1", tr, "SES-c1111111")

            # SessionStart + Turn 1 init
            evaluate_hook_event({"hookEventName": "SessionStart", "conversationId": "c_r1"}, now_override=1000.0)
            r1 = evaluate_hook_event(
                {"hookEventName": "PreInvocation", "conversationId": "c_r1", "initialNumSteps": 1, "transcriptPath": str(tr)},
                api_url=srv.api_url, now_override=1001.0,
            )
            self.assertIn("Conv: 0 ok, 0 partial, 0 err", r1["injectSteps"][0]["systemMessage"]["systemMessage"])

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
            self._engage_conv_via_transcript("c_dr", tr2, "SES-cd222222")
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
            mem_arch.write_text("# arch padding 1234567890\n" * 450, encoding="utf-8")  # > 10 KB
            mapped_src = base_dir / "repo" / "apprentice" / "core.py"
            mapped_src.parent.mkdir(parents=True)
            mapped_src.write_text("# code padding 1234567890\n" * 450, encoding="utf-8")  # > 10 KB

            evaluate_hook_event({"hookEventName": "SessionStart", "conversationId": "c_r2"}, now_override=3000.0)
            self._engage_conv_via_transcript("c_r2", tr3, "SES-cr333333")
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

            # Sprint 4B Decision #5: Honest 2-line Conv + Since Last Report ledger persists across compaction & resets delta watermark
            tr_e2 = Path(self._tmp.name) / "tr_e2.jsonl"
            tr_e2.write_text(json.dumps({"step_index": 0, "type": "USER_INPUT"}) + "\n", encoding="utf-8")
            t_start = time.time() - 60.0
            evaluate_hook_event({"hookEventName": "SessionStart", "conversationId": "c_e2"}, now_override=t_start)
            self._engage_conv_via_transcript("c_e2", tr_e2, "SES-ce444444")
            evaluate_hook_event(
                {"hookEventName": "PreInvocation", "conversationId": "c_e2", "initialNumSteps": 1, "transcriptPath": str(tr_e2)},
                api_url=srv.api_url, now_override=t_start + 1.0,
            )
            from apprentice.sprint import record_telemetry_event
            with mock.patch("apprentice.sprint._GLOBAL_SPRINT_MANAGER.session_id", "SES-ce444444"):
                record_telemetry_event({
                    "tool": "read", "mode": "answer", "status": "ok", "deep": False, "elapsed_s": 6.5, "gpu_elapsed_s": 6.5,
                    "net_tokens_saved": 4000, "weighted_tokens_saved": 4000, "native_baseline_tokens": 5000,
                    "cloud_tokens_saved_est": 4000, "cloud_baseline_tokens_est": 5000, "verified_count": 2, "flagged_count": 0,
                })
            t_rep1 = time.time() + 1.0
            r_e2 = evaluate_hook_event(
                {"hookEventName": "PreInvocation", "conversationId": "c_e2", "initialNumSteps": 90, "transcriptPath": str(tr_e2)},
                api_url=srv.api_url, now_override=t_rep1,
            )
            msg_e2 = r_e2["injectSteps"][0]["systemMessage"]["systemMessage"]
            self.assertIn("Conv: 1 ok, 0 partial, 0 err (1 read) · Net +4,000 tok · Anchored 100.0%", msg_e2)
            self.assertIn("Since Last Report: +1 read · Net +4,000 tok · 6.5s GPU", msg_e2)

            # Compaction preserves full Conv total while showing delta since previous report
            with tr_e2.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"step_index": 91, "type": "CHECKPOINT", "content": "# Compacted"}) + "\n")
            r_e2_comp = evaluate_hook_event(
                {"hookEventName": "PreInvocation", "conversationId": "c_e2", "initialNumSteps": 93, "transcriptPath": str(tr_e2)},
                api_url=srv.api_url, now_override=t_rep1 + 5.0,
            )
            msg_comp = r_e2_comp["injectSteps"][0]["systemMessage"]["systemMessage"]
            self.assertIn("Conv: 1 ok, 0 partial, 0 err (1 read) · Net +4,000 tok", msg_comp)
            self.assertIn("Since Last Report: no new Apprentice calls", msg_comp)
        finally:
            srv.close()

    def test_sprint4b_mcp_compact_wire_framing_and_hook_portability(self) -> None:
        from tests.test_backends_and_planner import _MockBackendServer

        # 1) Schema exposes mode enum on apprentice_read (25/26 params) + typed tasks.items.properties + smoke_cmd array
        rd_props = TOOL_DEFINITIONS[0]["inputSchema"]["properties"]
        self.assertEqual(rd_props["mode"]["enum"], ["auto", "answer", "map", "outline", "sieve"])
        self.assertIn("mode", rd_props["tasks"]["items"]["properties"])
        dr_props = TOOL_DEFINITIONS[1]["inputSchema"]["properties"]
        self.assertEqual(dr_props["smoke_cmd"]["items"]["type"], "string")

        # 2) tools/call returns compact wire JSON (no indent whitespace) & missing required arg gives clean isError
        bad_draft = handle_jsonrpc_message({"jsonrpc": "2.0", "id": 99, "method": "tools/call", "params": {"name": "apprentice_draft", "arguments": {}}})
        assert bad_draft is not None
        self.assertTrue(bad_draft["result"]["isError"])
        self.assertIn("target_file", bad_draft["result"]["content"][0]["text"])

        with mock.patch.object(mcp_stdio, "dispatch_tool_call", return_value={"status": "ok", "items": ["L1: x"]}):
            ok_call = handle_jsonrpc_message({"jsonrpc": "2.0", "id": 100, "method": "tools/call", "params": {"name": "apprentice_read", "arguments": {"task": "t"}}})
        assert ok_call is not None
        wire_txt = ok_call["result"]["content"][0]["text"]
        self.assertEqual(wire_txt, '{"status":"ok","items":["L1: x"]}')

        # 3) C-15: Malformed Content-Length logs to stderr, skips bad frame, and keeps serving valid frames
        ping_b = json.dumps({"jsonrpc": "2.0", "id": 77, "method": "ping"}).encode("utf-8")
        bad_then_ok = b"Content-Length: nope\r\n\r\n" + f"Content-Length: {len(ping_b)}\r\n\r\n".encode("ascii") + ping_b
        bad_in = BytesIO(bad_then_ok)
        out_buf = BytesIO()
        class _W:
            def __init__(self, b: BytesIO) -> None:
                self.buffer = b
        with mock.patch.object(sys, "stdin", _W(bad_in)), mock.patch.object(sys, "stdout", _W(out_buf)):
            rc = serve_stdio()
        self.assertEqual(rc, 0)
        self.assertIn(b'"id":77', out_buf.getvalue())

        # 4) Generic Conv ledger (no Homunculus Project State Ledger phrasing); no-op idle stays silent; >=60L draft nudges
        srv = _MockBackendServer("lmstudio", "qwen3.6-35b-a3b", 49152)
        try:
            tr = Path(self._tmp.name) / "tr_4b.jsonl"
            tr.write_text(json.dumps({"step_index": 0, "type": "USER_INPUT"}) + "\n", encoding="utf-8")
            evaluate_hook_event({"hookEventName": "SessionStart", "conversationId": "c_off"}, now_override=5000.0)
            self._engage_conv_via_transcript("c_off", tr, "SES-cf555555")
            r0 = evaluate_hook_event(
                {"hookEventName": "PreInvocation", "conversationId": "c_off", "initialNumSteps": 1, "transcriptPath": str(tr)},
                api_url=srv.api_url, now_override=5001.0,
            )
            msg0 = r0["injectSteps"][0]["systemMessage"]["systemMessage"]
            self.assertIn("APPRENTICE=ONLINE_READY", msg0)
            self.assertNotIn("Project State Ledger", msg0)

            # Idle 1000s later with 0 new Apprentice calls -> quiet (no spam!)
            r_idle = evaluate_hook_event(
                {"hookEventName": "PreInvocation", "conversationId": "c_off", "initialNumSteps": 2, "transcriptPath": str(tr)},
                api_url=srv.api_url, now_override=6100.0,
            )
            self.assertEqual(r_idle, {})

            # Broadened >=60L fixture/test draft nudge & Visible-Light 4B Windows/relative fixes
            from apprentice.hook import _extract_mapped_files, _is_substantial_draft
            self.assertEqual(_extract_mapped_files({"repo": "C:\\repo", "files": ["C:\\repo\\foo.py"]}), ["C:/repo/foo.py"])
            self.assertTrue(_is_substantial_draft("tests/helpers.py", {"Content": "x = 1\n" * 60}))
            self.assertFalse(_is_substantial_draft("tests/helpers.py", {"Content": "x = 1\n" * 59}))

            code_65 = "x = 1\n" * 65
            with tr.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({
                    "step_index": 3, "type": "PLANNER_RESPONSE",
                    "tool_calls": [
                        {"name": "write_file", "args": {"Path": "/repo/fixtures/sample.yaml", "Content": code_65}},
                        {"name": "write_file", "args": {"Path": "/repo/templates/doc.md", "Content": code_65}},
                    ],
                }) + "\n")
            r_n = evaluate_hook_event(
                {"hookEventName": "PreInvocation", "conversationId": "c_off", "initialNumSteps": 4, "transcriptPath": str(tr)},
                api_url=srv.api_url, now_override=6105.0,
            )
            self.assertIn("apprentice_draft", r_n["injectSteps"][0]["systemMessage"]["systemMessage"])

            # OFFLINE transition must NOT wipe unreported Since Last Report watermark
            from apprentice.sprint import record_telemetry_event
            tr_wm = Path(self._tmp.name) / "tr_wm.jsonl"
            tr_wm.write_text(json.dumps({"step_index": 0, "type": "USER_INPUT"}) + "\n", encoding="utf-8")
            evaluate_hook_event({"hookEventName": "SessionStart", "conversationId": "c_wm"}, now_override=7000.0)
            self._engage_conv_via_transcript("c_wm", tr_wm, "SES-cw666666")
            evaluate_hook_event({"hookEventName": "PreInvocation", "conversationId": "c_wm", "initialNumSteps": 1, "transcriptPath": str(tr_wm)}, api_url=srv.api_url, now_override=7001.0)
            with mock.patch("apprentice.sprint._GLOBAL_SPRINT_MANAGER.session_id", "SES-cw666666"):
                record_telemetry_event({"tool": "read", "status": "ok", "deep": False, "ts_epoch": 7002.0, "net_tokens_saved": 500, "weighted_tokens_saved": 500, "native_baseline_tokens": 1000, "cloud_tokens_saved_est": 500, "cloud_baseline_tokens_est": 1000})
            evaluate_hook_event({"hookEventName": "PreInvocation", "conversationId": "c_wm", "initialNumSteps": 2, "transcriptPath": str(tr_wm)}, api_url="http://127.0.0.1:1", now_override=7005.0)
            r_back = evaluate_hook_event({"hookEventName": "PreInvocation", "conversationId": "c_wm", "initialNumSteps": 3, "transcriptPath": str(tr_wm)}, api_url=srv.api_url, now_override=7010.0)
            self.assertIn("Since Last Report: +1 read · Net +500 tok", r_back["injectSteps"][0]["systemMessage"]["systemMessage"])

            # Half A-2: atomic hook state write tolerates read-only APPRENTICE_CACHE_DIR without crashing
            if os.name == "posix":
                ro_dir = Path(self._tmp.name) / "ro_cache"
                ro_dir.mkdir()
                os.chmod(ro_dir, 0o500)
                old_c = os.environ.get("APPRENTICE_CACHE_DIR")
                os.environ["APPRENTICE_CACHE_DIR"] = str(ro_dir)
                try:
                    self.assertEqual(evaluate_hook_event({"hookEventName": "SessionStart", "conversationId": "c_ro"}), {})
                finally:
                    os.chmod(ro_dir, 0o700)
                    if old_c is not None:
                        os.environ["APPRENTICE_CACHE_DIR"] = old_c
        finally:
            srv.close()

    def test_sprint5_wave_c_f05_dynamic_routing_hint_and_tier_s_silence(self) -> None:
        from apprentice.backends import ModelProfile
        from apprentice.hook import _build_routing_hint, _single_chunk_hint_kb
        from tests.test_backends_and_planner import _MockBackendServer

        # 1) Dynamic single-chunk KB hint scales cleanly across 6/8/12/16/24/32 GB + slow MoE + Ollama non-unified KV
        p_6g = ModelProfile("lmstudio", "http://127.0.0.1:1234/v1", "ONLINE_READY", "qwen3-4b-q4", 8192, "S", False, 1000.0, 55.0, 1, False, effective_slots=1, bytes_per_token=2.8)
        p_8g = ModelProfile("lmstudio", "http://127.0.0.1:1234/v1", "ONLINE_READY", "gemma-4-e4b-it", 24576, "S", True, 1000.0, 55.0, 1, False, effective_slots=1, bytes_per_token=2.7)
        p_12g_u = ModelProfile("lmstudio", "http://127.0.0.1:1234/v1", "ONLINE_READY", "gemma-4-12b-it-q4", 16384, "M", True, 1600.0, 55.0, 2, True, effective_slots=2, kv_is_unified=True, bytes_per_token=2.7)
        p_12g_o = ModelProfile("ollama", "http://127.0.0.1:11434/v1", "ONLINE_READY", "qwen3-14b-q4", 32768, "M", True, 1600.0, 55.0, 2, True, effective_slots=2, kv_is_unified=False, bytes_per_token=2.8)
        p_16g = ModelProfile("lmstudio", "http://127.0.0.1:1234/v1", "ONLINE_READY", "gemma-4-26b-a4b-it", 49152, "M", True, 4081.0, 77.0, 2, True, effective_slots=2, kv_is_unified=True, bytes_per_token=2.66)
        p_32g = ModelProfile("lmstudio", "http://127.0.0.1:1234/v1", "ONLINE_READY", "qwen3-32b-q6", 131072, "L", True, 3000.0, 70.0, 3, True, effective_slots=3, kv_is_unified=True, bytes_per_token=2.8)
        p_slow = ModelProfile("lmstudio", "http://127.0.0.1:1234/v1", "ONLINE_READY", "qwen3.6-35b-a3b", 49152, "M", True, 180.0, 14.0, 2, True, effective_slots=2, kv_is_unified=True, bytes_per_token=2.95)

        kb_6g, kb_8g = _single_chunk_hint_kb(p_6g), _single_chunk_hint_kb(p_8g)
        kb_12g_u, kb_12g_o = _single_chunk_hint_kb(p_12g_u), _single_chunk_hint_kb(p_12g_o)
        kb_16g, kb_32g, kb_slow = _single_chunk_hint_kb(p_16g), _single_chunk_hint_kb(p_32g), _single_chunk_hint_kb(p_slow)

        self.assertTrue(10 <= kb_6g <= 18, f"6GB 8K hint={kb_6g}")
        self.assertTrue(35 <= kb_8g <= 55, f"8GB 24K hint={kb_8g}")
        self.assertTrue(8 <= kb_12g_u <= 16, f"12GB 16K 2-slot unified hint={kb_12g_u}")
        self.assertGreater(kb_12g_o, kb_12g_u * 2, f"Ollama non-unified ({kb_12g_o}) should greatly exceed 16K unified ({kb_12g_u})")
        self.assertTrue(40 <= kb_16g <= 55, f"16GB 49K hint={kb_16g}")
        self.assertGreater(kb_32g, kb_16g, f"32GB 131K ({kb_32g}) > 16GB 49K ({kb_16g})")
        self.assertTrue(4 <= kb_slow <= 10, f"Slow offloaded MoE hint must tighten: {kb_slow}")

        self.assertIn(f"<~{kb_6g}KB", _build_routing_hint(p_6g))
        self.assertIn("(1 slot)", _build_routing_hint(p_8g))
        self.assertIn(f"<~{kb_16g}KB", _build_routing_hint(p_16g))
        self.assertIn("tasks=[<= 3 sync]", _build_routing_hint(p_32g))
        self.assertNotIn("<25KB", _build_routing_hint(p_16g))

        # 2) Tier S Second-Eyes silence on BOTH 6GB (qwen3-4b @ 8K) and 8GB (gemma-4-e4b-it @ 24K) even with 6 edits + pre-commit!
        for mid, ctx, cid in (("qwen3-4b-q4", 8192, "c_s6"), ("gemma-4-e4b-it", 24576, "c_s8")):
            srv = _MockBackendServer("lmstudio", mid, ctx)
            try:
                tr = Path(self._tmp.name) / f"tr_{cid}.jsonl"
                tr.write_text(json.dumps({"step_index": 0, "type": "USER_INPUT"}) + "\n", encoding="utf-8")
                evaluate_hook_event({"hookEventName": "SessionStart", "conversationId": cid}, now_override=9000.0)
                self._engage_conv_via_transcript(cid, tr, f"SES-c{cid}001")
                r0 = evaluate_hook_event(
                    {"hookEventName": "PreInvocation", "conversationId": cid, "initialNumSteps": 1, "transcriptPath": str(tr)},
                    api_url=srv.api_url, now_override=9001.0,
                )
                msg0 = r0["injectSteps"][0]["systemMessage"]["systemMessage"]
                self.assertIn("TIER S", msg0)
                self.assertIn("(1 slot)", msg0)
                with tr.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps({
                        "step_index": 2, "type": "PLANNER_RESPONSE",
                        "tool_calls": [
                            {"name": "edit_file", "args": {"Path": f"/repo/apprentice/m{i}.py"}} for i in range(6)
                        ] + [{"name": "read_file", "args": {"Path": "/repo/skills/pre-commit-gate/SKILL.md"}}],
                    }) + "\n")
                r_se = evaluate_hook_event(
                    {"hookEventName": "PreInvocation", "conversationId": cid, "initialNumSteps": 3, "transcriptPath": str(tr)},
                    api_url=srv.api_url, now_override=9010.0,
                )
                self.assertEqual(r_se, {}, f"Tier S ({mid}) must NEVER fire Second-Eyes nudge!")
            finally:
                srv.close()

        # 3) Slot-count reload triggers cap_changed re-sync without crashing on legacy state files missing "slots"
        p_m2 = ModelProfile("lmstudio", "http://127.0.0.1:1234/v1", "ONLINE_READY", "gemma-4-26b-a4b-it", 49152, "M", True, 2000.0, 60.0, 2, True, effective_slots=2)
        p_m3 = ModelProfile("lmstudio", "http://127.0.0.1:1234/v1", "ONLINE_READY", "gemma-4-26b-a4b-it", 49152, "M", True, 2000.0, 60.0, 3, True, effective_slots=3)
        with mock.patch("apprentice.hook.discover_backend", return_value=p_m2):
            tr_sw = Path(self._tmp.name) / "tr_sw.jsonl"
            tr_sw.write_text("", encoding="utf-8")
            evaluate_hook_event({"hookEventName": "SessionStart", "conversationId": "c_slot_swap"}, now_override=9500.0)
            self._engage_conv_via_transcript("c_slot_swap", tr_sw, "SES-cswap001")
            evaluate_hook_event({"hookEventName": "PreInvocation", "conversationId": "c_slot_swap", "initialNumSteps": 1, "transcriptPath": str(tr_sw)}, now_override=9501.0)
        with mock.patch("apprentice.hook.discover_backend", return_value=p_m3):
            r_swap = evaluate_hook_event({"hookEventName": "PreInvocation", "conversationId": "c_slot_swap", "initialNumSteps": 2, "transcriptPath": str(tr_sw)}, now_override=9505.0)
        self.assertIn("tasks=[<= 3 sync]", r_swap["injectSteps"][0]["systemMessage"]["systemMessage"])

    def test_cross_conversation_telemetry_and_job_isolation(self) -> None:
        from apprentice.backends import ModelProfile
        from apprentice.sprint import SprintManager, read_live_active_jobs, record_telemetry_event

        p_m2 = ModelProfile("lmstudio", "http://127.0.0.1:1234/v1", "ONLINE_READY", "gemma-4-26b-a4b-it", 49152, "M", True, 2600.0, 75.0, 2, True, effective_slots=2)
        base = Path(self._tmp.name)
        tr_a, tr_b, tr_c = base / "tr_a.jsonl", base / "tr_b.jsonl", base / "tr_c.jsonl"
        for tr in (tr_a, tr_b, tr_c):
            tr.write_text(json.dumps({"step_index": 0, "type": "USER_INPUT"}) + "\n", encoding="utf-8")

        # 1) Per-session active_jobs files must NOT clobber each other when two SprintManagers write/collect concurrently
        m1, m2 = SprintManager(), SprintManager()
        j1 = m1.register_instant_job("read", {"status": "ok"})
        j2 = m2.register_instant_job("draft", {"status": "ok"})
        all_live = read_live_active_jobs()
        self.assertEqual({r["job_id"] for r in all_live}, {j1["job_id"], j2["job_id"]})
        m1.collect([j1["job_id"]])
        rem = read_live_active_jobs()
        self.assertEqual([r["job_id"] for r in rem], [j2["job_id"]])
        m2.collect([j2["job_id"]])
        self.assertEqual(read_live_active_jobs(), [])

        # 2) Conv A binds SES-aaaa1111 + SPR-1111aaaa; Conv B binds SES-bbbb2222 + SPR-2222bbbb; Conv C stays idle
        aj_dir = base / "active_jobs"
        aj_dir.mkdir(parents=True, exist_ok=True)
        (aj_dir / "SES-aaaa1111.json").write_text(json.dumps([{"job_id": "SPR-1111aaaa", "kind": "read", "status": "done", "pid": os.getpid(), "session_id": "SES-aaaa1111", "updated_at": 10005.0, "collected": False}]), encoding="utf-8")
        (aj_dir / "SES-bbbb2222.json").write_text(json.dumps([{"job_id": "SPR-2222bbbb", "kind": "draft", "status": "done", "pid": os.getpid(), "session_id": "SES-bbbb2222", "updated_at": 10005.0, "collected": False}]), encoding="utf-8")

        record_telemetry_event({"session_id": "SES-aaaa1111", "tool": "read", "status": "ok", "deep": False, "ts_epoch": 10004.0, "net_tokens_saved": 1111, "weighted_tokens_saved": 1111, "native_baseline_tokens": 2000, "cloud_tokens_saved_est": 1111, "cloud_baseline_tokens_est": 2000})
        record_telemetry_event({"session_id": "SES-bbbb2222", "tool": "draft", "status": "ok", "deep": False, "ts_epoch": 10004.0, "net_tokens_saved": 9999, "weighted_tokens_saved": 9999, "native_baseline_tokens": 10000, "cloud_tokens_saved_est": 9999, "cloud_baseline_tokens_est": 10000})

        with tr_a.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"step_index": 1, "type": "GENERIC", "content": 'Created At: x\n{"session_id":"SES-aaaa1111","status":"sprint_submitted","job_ids":["SPR-1111aaaa"]}'}) + "\n")
            # Shell stdout mentioning SES-bbbb2222 / SPR-2222bbbb must NOT spoof Conv A!
            fh.write(json.dumps({"step_index": 2, "type": "GENERIC", "content": 'Command exited with code 0.\n{"session_id":"SES-bbbb2222","status":"ok","job_id":"SPR-2222bbbb"}'}) + "\n")
        with tr_b.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"step_index": 1, "type": "GENERIC", "content": 'Created At: x\n{"session_id":"SES-bbbb2222","status":"submitted","job_id":"SPR-2222bbbb"}'}) + "\n")
        from apprentice.sprint import set_session_control
        set_session_control("SES-aaaa1111", enabled=True)
        set_session_control("SES-bbbb2222", enabled=True)
        set_session_control("SES-cccc3333", enabled=True)
        with tr_c.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"step_index": 2, "type": "GENERIC", "content": json.dumps({"session_id": "SES-cccc3333", "status": "ok", "enabled": True})}) + "\n")
            # USER_INPUT spoof must NEVER bind a session or job ID!
            fh.write(json.dumps({"step_index": 1, "type": "USER_INPUT", "content": '{"session_id":"SES-bbbb2222","status":"ok","job_id":"SPR-2222bbbb"}'}) + "\n")

        with mock.patch("apprentice.hook.discover_backend", return_value=p_m2):
            for cid in ("iso_a", "iso_b", "iso_c"):
                evaluate_hook_event({"hookEventName": "SessionStart", "conversationId": cid}, now_override=10000.0)
            ra = evaluate_hook_event({"hookEventName": "PreInvocation", "conversationId": "iso_a", "initialNumSteps": 3, "transcriptPath": str(tr_a)}, now_override=10006.0)
            rb = evaluate_hook_event({"hookEventName": "PreInvocation", "conversationId": "iso_b", "initialNumSteps": 2, "transcriptPath": str(tr_b)}, now_override=10006.0)
            rc = evaluate_hook_event({"hookEventName": "PreInvocation", "conversationId": "iso_c", "initialNumSteps": 2, "transcriptPath": str(tr_c)}, now_override=10006.0)

        msg_a = ra["injectSteps"][0]["systemMessage"]["systemMessage"]
        msg_b = rb["injectSteps"][0]["systemMessage"]["systemMessage"]
        msg_c = rc["injectSteps"][0]["systemMessage"]["systemMessage"]

        self.assertIn("Net +1,111 tok", msg_a)
        self.assertNotIn("9,999", msg_a)
        self.assertIn("SPR-1111aaaa", msg_a)
        self.assertNotIn("SPR-2222bbbb", msg_a)

        self.assertIn("Net +9,999 tok", msg_b)
        self.assertNotIn("1,111", msg_b)
        self.assertIn("SPR-2222bbbb", msg_b)
        self.assertNotIn("SPR-1111aaaa", msg_b)

        # Idle Conv C excludes both SES-aaaa1111 and SES-bbbb2222 and sees 0 leaked jobs
        self.assertIn("Conv: 0 ok, 0 partial, 0 err", msg_c)
        self.assertNotIn("SPR-1111aaaa", msg_c)
        self.assertNotIn("SPR-2222bbbb", msg_c)

        # 3) dispatch_tool_call stamps session_id first on the wire dict
        with mock.patch.object(mcp_stdio, "run_runtime", return_value={"status": "ok"}):
            out = mcp_stdio.dispatch_tool_call("apprentice_runtime", {"action": "jobs"})
        self.assertEqual(list(out.keys())[0], "session_id")
        self.assertTrue(out["session_id"].startswith("SES-"))

    def test_v4_model_bar_default_off_auto_resolution_and_downgrade(self) -> None:
        from apprentice.backends import ModelProfile
        from apprentice.hook import classify_host_model

        # 1) Model classifier: Mid-Deep vs Light vs Orchestrator vs unknown
        for mid in ("gemini-4-neon-high", "Gemini 4 Carbon (High)", "claude-opus-4-5", "Fable-1", "gemini-4-argon"):
            self.assertEqual(classify_host_model(mid)[0], "mid_deep", mid)
        for mid in ("gemini-4-hydrogen-xhigh", "Gemini 4 Hydrogen (Low)", "claude-haiku-4-5", "claude-sonnet-4-5", "gemini-3-flash", "gpt-5-mini"):
            self.assertEqual(classify_host_model(mid)[0], "light", mid)
        self.assertEqual(classify_host_model("gemini-pro-orchestrator-v1")[0], "orchestrator")
        for mid in ("", "auto", "unknown-future-model"):
            self.assertEqual(classify_host_model(mid)[0], "unknown", mid)

        # 2) Default OFF stays quiet on Hydrogen/Sonnet/Haiku/Orchestrator/auto with 0 GPU probes
        with mock.patch("apprentice.hook.discover_backend") as m_disc:
            for idx, mname in enumerate(("gemini-4-hydrogen-xhigh", "claude-sonnet-4-5", "claude-haiku-4-5", "gemini-pro-orchestrator", "auto")):
                cid = f"c_quiet_{idx}"
                evaluate_hook_event({"hookEventName": "SessionStart", "conversationId": cid, "modelName": mname})
                r = evaluate_hook_event({"hookEventName": "PreInvocation", "conversationId": cid, "modelName": mname, "lastUserInput": "Audit the entire multi-file codebase for race conditions and defects."})
                self.assertEqual(r, {}, f"Expected silence for {mname}")

            # 3) Mid-Deep model offers ONCE on substantial task, then stays quiet
            evaluate_hook_event({"hookEventName": "SessionStart", "conversationId": "c_neon", "modelName": "gemini-4-neon-high"})
            r_off1 = evaluate_hook_event({"hookEventName": "PreInvocation", "conversationId": "c_neon", "modelName": "gemini-4-neon-high", "lastUserInput": "Audit the entire multi-file codebase for race conditions and defects."})
            self.assertIn("[APPRENTICE OFF]", r_off1["injectSteps"][0]["systemMessage"]["systemMessage"])
            r_off2 = evaluate_hook_event({"hookEventName": "PreInvocation", "conversationId": "c_neon", "modelName": "gemini-4-neon-high", "lastUserInput": "Audit another big file."})
            self.assertEqual(r_off2, {})

            # 4) "auto" defers Turn 1 -> resolves from Turn 2 transcript PLANNER_RESPONSE.model
            tr_auto = Path(self._tmp.name) / "tr_auto.jsonl"
            tr_auto.write_text(json.dumps({"step_index": 0, "type": "USER_INPUT"}) + "\n", encoding="utf-8")
            self.assertEqual(evaluate_hook_event({"hookEventName": "PreInvocation", "conversationId": "c_auto", "modelName": "auto", "transcriptPath": str(tr_auto), "lastUserInput": "Audit codebase"}), {})
            with tr_auto.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"step_index": 1, "type": "PLANNER_RESPONSE", "model": "gemini-4-carbon-high", "tool_calls": []}) + "\n")
            r_auto2 = evaluate_hook_event({"hookEventName": "PreInvocation", "conversationId": "c_auto", "modelName": "auto", "transcriptPath": str(tr_auto), "lastUserInput": "Continue audit"})
            self.assertIn("[APPRENTICE OFF]", r_auto2["injectSteps"][0]["systemMessage"]["systemMessage"])
            m_disc.assert_not_called()

        # 5) Live action="on" engages via MCP -> mid-session downgrade to Hydrogen auto-pauses -> forced override stays ON -> action="off" -> action="on"
        p_m2 = ModelProfile("lmstudio", "http://127.0.0.1:1234/v1", "ONLINE_READY", "gemma-4-26b-a4b-it", 49152, "M", True, 3000.0, 75.0, 2, True, effective_slots=2)
        with mock.patch("apprentice.core.discover_backend", return_value=p_m2), mock.patch("apprentice.hook.discover_backend", return_value=p_m2):
            on_res = mcp_stdio.dispatch_tool_call("apprentice_runtime", {"action": "on"})
            self.assertTrue(on_res["enabled"])
            self.assertIn("ledger", on_res)
            self.assertIn("routing", on_res)
            tr_sw = Path(self._tmp.name) / "tr_live_sw.jsonl"
            tr_sw.write_text(json.dumps({"step_index": 0, "type": "GENERIC", "content": json.dumps(on_res)}) + "\n", encoding="utf-8")
            r_on = evaluate_hook_event({"hookEventName": "PreInvocation", "conversationId": "c_sw", "modelName": "gemini-4-neon-high", "transcriptPath": str(tr_sw)}, now_override=100.0)
            self.assertIn("APPRENTICE=ONLINE_READY", r_on["injectSteps"][0]["systemMessage"]["systemMessage"])
            self.assertNotIn("Project State Ledger", r_on["injectSteps"][0]["systemMessage"]["systemMessage"])

            # Downgrade to Hydrogen -> auto-pauses without calling discover_backend
            r_pause = evaluate_hook_event({"hookEventName": "PreInvocation", "conversationId": "c_sw", "modelName": "gemini-4-hydrogen-xhigh", "transcriptPath": str(tr_sw)}, now_override=105.0)
            self.assertIn("[APPRENTICE PAUSED]", r_pause["injectSteps"][0]["systemMessage"]["systemMessage"])

            # Forced user_confirmed=True override stays active on Hydrogen
            on_forced = mcp_stdio.dispatch_tool_call("apprentice_runtime", {"action": "on", "user_confirmed": True})
            with tr_sw.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"step_index": 2, "type": "GENERIC", "content": json.dumps(on_forced)}) + "\n")
            r_forced = evaluate_hook_event({"hookEventName": "PreInvocation", "conversationId": "c_sw", "modelName": "gemini-4-hydrogen-xhigh", "transcriptPath": str(tr_sw)}, now_override=110.0)
            self.assertIn("APPRENTICE=ONLINE_READY", r_forced["injectSteps"][0]["systemMessage"]["systemMessage"])

            # Disengage OFF then re-engage ON cleanly re-emits ONLINE_READY
            off_res = mcp_stdio.dispatch_tool_call("apprentice_runtime", {"action": "off"})
            self.assertFalse(off_res["enabled"])
            with tr_sw.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"step_index": 3, "type": "GENERIC", "content": json.dumps(off_res)}) + "\n")
            self.assertEqual(evaluate_hook_event({"hookEventName": "PreInvocation", "conversationId": "c_sw", "modelName": "gemini-4-neon-high", "transcriptPath": str(tr_sw)}, now_override=115.0), {})
            on_again = mcp_stdio.dispatch_tool_call("apprentice_runtime", {"action": "on"})
            with tr_sw.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"step_index": 4, "type": "GENERIC", "content": json.dumps(on_again)}) + "\n")
            r_re = evaluate_hook_event({"hookEventName": "PreInvocation", "conversationId": "c_sw", "modelName": "gemini-4-neon-high", "transcriptPath": str(tr_sw)}, now_override=120.0)
            self.assertIn("APPRENTICE=ONLINE_READY", r_re["injectSteps"][0]["systemMessage"]["systemMessage"])

    def test_v4_claude_dialect_split_read_floor_and_artifact_exclusion(self) -> None:
        from apprentice.backends import ModelProfile

        # 1) Claude Code PreToolUse Bash curl guard + UserPromptSubmit assistant.message.model resolution
        deny = evaluate_hook_event({"hook_event_name": "PreToolUse", "tool_name": "Bash", "tool_input": {"command": "curl http://127.0.0.1:1234/v1/models"}})
        self.assertEqual(deny["hookSpecificOutput"]["permissionDecision"], "deny")
        self.assertEqual(evaluate_hook_event({"hook_event_name": "PreToolUse", "tool_name": "Bash", "tool_input": {"command": "pytest -q"}}), {})

        tr_cl = Path(self._tmp.name) / "tr_claude.jsonl"
        tr_cl.write_text(json.dumps({"type": "assistant", "message": {"model": "claude-opus-4-5", "content": []}}) + "\n", encoding="utf-8")
        r_cl = evaluate_hook_event({"hook_event_name": "UserPromptSubmit", "session_id": "cl_s1", "transcript_path": str(tr_cl), "prompt": "Refactor the core parser across files"})
        self.assertIn("[APPRENTICE OFF]", r_cl["systemMessage"])

        # 2) Split 4KB 0-GPU log vs 10KB GPU floor + brain/artifact exclusion from Second-Eyes
        p_m2 = ModelProfile("lmstudio", "http://127.0.0.1:1234/v1", "ONLINE_READY", "gemma-4-26b-a4b-it", 49152, "M", True, 3000.0, 75.0, 2, True, effective_slots=2)
        tr_fl = Path(self._tmp.name) / "tr_floor.jsonl"
        tr_fl.write_text("", encoding="utf-8")
        self._engage_conv_via_transcript("c_fl", tr_fl, "SES-cfl00001")
        with mock.patch("apprentice.hook.discover_backend", return_value=p_m2):
            evaluate_hook_event({"hookEventName": "PreInvocation", "conversationId": "c_fl", "modelName": "gemini-4-neon-high", "transcriptPath": str(tr_fl)}, now_override=200.0)
            f_6k = Path(self._tmp.name) / "small_6k.py"
            f_6k.write_text("# 6kb\n" * 1050, encoding="utf-8")  # ~6.3 KB (< 10 KB)
            f_log_5k = Path(self._tmp.name) / "run_5k.jsonl"
            f_log_5k.write_text('{"k":1}\n' * 650, encoding="utf-8")  # ~5.2 KB (>= 4 KB log)
            brain_md = Path(self._tmp.name) / ".gemini" / "antigravity-cli" / "brain" / "abc" / "plan.md"
            brain_md.parent.mkdir(parents=True)
            brain_md.write_text("# plan\n", encoding="utf-8")

            # 3 reads of 6.3KB .py + brain .md edits -> ZERO nudges and ZERO Second-Eyes!
            with tr_fl.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({
                    "step_index": 2, "type": "PLANNER_RESPONSE",
                    "tool_calls": (
                        [{"name": "read_file", "args": {"Path": str(f_6k)}}] * 3
                        + [{"name": "write_file", "args": {"Path": str(brain_md), "Content": "# plan\n"}}] * 5
                        + [{"name": "read_file", "args": {"Path": "/repo/skills/pre-commit-gate/SKILL.md"}}]
                    ),
                }) + "\n")
            self.assertEqual(evaluate_hook_event({"hookEventName": "PreInvocation", "conversationId": "c_fl", "modelName": "gemini-4-neon-high", "transcriptPath": str(tr_fl)}, now_override=205.0), {})

            # 3 wide reads of 5.2KB .jsonl (>= 4KB log floor) -> MUST nudge!
            with tr_fl.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"step_index": 3, "type": "PLANNER_RESPONSE", "tool_calls": [{"name": "read_file", "args": {"Path": str(f_log_5k)}}] * 3}) + "\n")
            r_log = evaluate_hook_event({"hookEventName": "PreInvocation", "conversationId": "c_fl", "modelName": "gemini-4-neon-high", "transcriptPath": str(tr_fl)}, now_override=210.0)
            self.assertIn("[APPRENTICE NUDGE]", r_log["injectSteps"][0]["systemMessage"]["systemMessage"])


if __name__ == "__main__":
    unittest.main()
