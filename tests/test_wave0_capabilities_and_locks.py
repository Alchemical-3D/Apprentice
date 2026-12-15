"""Wave 0 capability matrix, negative Wave 1..4 locks, pure-stdlib AST audit, and ceiling tripwires."""
from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from apprentice import capabilities, mcp_stdio
from apprentice.core import run_draft, run_read, run_review, run_runtime
from apprentice.hook import evaluate_hook_event
from apprentice.sprint import set_session_control

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestWave0CapabilitiesAndLocks(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self._old_cache = os.environ.get("APPRENTICE_CACHE_DIR")
        self._old_wave = os.environ.pop("APPRENTICE_WAVE_OVERRIDE", None)
        os.environ["APPRENTICE_CACHE_DIR"] = str(Path(self._tmp.name) / "cache")
        self.repo = Path(self._tmp.name) / "repo"
        self.repo.mkdir()
        (self.repo / "sample.py").write_text("VAL = 42\ndef run(x):\n    return x + VAL\n", encoding="utf-8")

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

    def test_code_pinned_wave0_and_matrix_progression(self) -> None:
        self.assertEqual(capabilities.ENABLED_WAVE, "4")
        self.assertEqual(capabilities.get_active_wave(), "4")

        # Invalid APPRENTICE_WAVE_OVERRIDE falls back safely to ENABLED_WAVE; '0' rolls back cleanly to Wave 0
        with mock.patch.dict(os.environ, {"APPRENTICE_WAVE_OVERRIDE": "999"}):
            self.assertEqual(capabilities.get_active_wave(), "4")
        with mock.patch.dict(os.environ, {"APPRENTICE_WAVE_OVERRIDE": "0"}):
            self.assertEqual(capabilities.get_active_wave(), "0")
        with mock.patch.dict(os.environ, {"APPRENTICE_WAVE_OVERRIDE": "2"}):
            self.assertEqual(capabilities.get_active_wave(), "2")

        # Wave 0 ops allowed across ALL tiers (including 0-GPU and degraded_offload)
        for op in ("read.outline", "read.extract", "read.sieve", "read.slice", "review.cpu", "review.tests", "review.validators", "runtime.control"):
            for tier in ("0-GPU", "S", "M", "L"):
                ok, rej = capabilities.check_allowed(op, tier=tier, wave="0", vram_regime="degraded_offload")
                self.assertTrue(ok, f"Expected Wave 0 {op} allowed on {tier}: {rej}")

        # Wave 1..4 ops rejected on Wave 0 with status='wave_disabled'
        for op in ("read.answer", "read.auto", "read.git_diff", "read.async", "read.tasks", "read.map", "review.gpu", "draft.bounded", "draft.large", "deep", "runtime.calibrate", "runtime.async_pool", "runtime.lifecycle"):
            ok, rej = capabilities.check_allowed(op, tier="L", wave="0")
            self.assertFalse(ok)
            assert rej is not None
            self.assertEqual(rej["status"], "wave_disabled")

        # Tier locks & degraded_offload guard on higher waves
        ok_deep_m, rej_m = capabilities.check_allowed("deep", tier="M", wave="4")
        self.assertFalse(ok_deep_m)
        self.assertEqual((rej_m or {}).get("status"), "handoff_to_cloud")
        ok_deep_l, _ = capabilities.check_allowed("deep", tier="L", wave="4")
        self.assertTrue(ok_deep_l)

        ok_deg, rej_deg = capabilities.check_allowed("read.tasks", tier="M", wave="3A", vram_regime="degraded_offload")
        self.assertFalse(ok_deg)
        self.assertEqual((rej_deg or {}).get("vram_regime"), "degraded_offload")
        ok_deg_ans, rej_deg_ans = capabilities.check_allowed("read.answer", tier="M", wave="1", vram_regime="degraded_offload")
        self.assertFalse(ok_deg_ans)
        self.assertEqual((rej_deg_ans or {}).get("vram_regime"), "degraded_offload")

        # Uniform >=4 KB entry floor (no sweeping >4 KB GPU floor walls)
        self.assertEqual(capabilities.MIN_READ_FLOOR_BYTES, 4096)
        self.assertFalse(hasattr(capabilities, "dynamic_roi_floor_bytes"))

    def test_negative_wave1_to_4_locks_tools_list_direct_and_rpc(self) -> None:
        """Under Wave 0 rollback (APPRENTICE_WAVE_OVERRIDE=0), all Wave 1..4 tools/modes/params are physically hidden AND hard-rejected."""
        # 1) Live subprocess tools/list at Wave 0 exposes ONLY 3 tools / 10 params
        reqs = "\n".join([
            json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}),
            json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}),
        ]) + "\n"
        proc = subprocess.run(
            [sys.executable, "-B", "-m", "apprentice", "mcp"],
            input=reqs, capture_output=True, text=True,
            env={**os.environ, "PYTHONPATH": str(REPO_ROOT), "APPRENTICE_WAVE_OVERRIDE": "0"}, timeout=10, check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        replies = [json.loads(ln) for ln in proc.stdout.strip().splitlines() if ln.strip()]
        tools = replies[1]["result"]["tools"]
        names = [t["name"] for t in tools]
        self.assertEqual(names, ["apprentice_read", "apprentice_review", "apprentice_runtime"])
        self.assertNotIn("apprentice_draft", names)
        total_params = sum(len(t["inputSchema"]["properties"]) for t in tools)
        self.assertEqual(total_params, 10)

        by_name = {t["name"]: t["inputSchema"]["properties"] for t in tools}
        self.assertEqual(by_name["apprentice_read"]["mode"]["enum"], ["outline", "extract", "sieve", "slice"])
        for hidden_p in ("tasks", "deep", "async_job", "include_git_diff"):
            self.assertNotIn(hidden_p, by_name["apprentice_read"])
        for hidden_p in ("deep", "async_job"):
            self.assertNotIn(hidden_p, by_name["apprentice_review"])
        self.assertEqual(by_name["apprentice_runtime"]["action"]["enum"], ["status", "on", "off"])
        for hidden_p in ("job_ids", "wait_seconds", "profile"):
            self.assertNotIn(hidden_p, by_name["apprentice_runtime"])

        with mock.patch.dict(os.environ, {"APPRENTICE_WAVE_OVERRIDE": "0"}):
            # 2) Direct Python calls hard-reject EVERY Wave 1..4 op with status='wave_disabled'
            direct_cases = [
                run_draft(target_file="x.py", prompt="write code", repo=str(self.repo)),
                run_read(task="q", mode="answer", files=["sample.py"], repo=str(self.repo)),
                run_read(task="q", mode="map", files=["sample.py"], repo=str(self.repo)),
                run_read(task="q", mode="auto", files=["sample.py"], repo=str(self.repo)),
                run_read(tasks=[{"task": "q", "files": ["sample.py"]}], repo=str(self.repo)),
                run_read(task="q", mode="extract", files=["sample.py"], repo=str(self.repo), deep=True),
                run_read(task="q", mode="extract", files=["sample.py"], repo=str(self.repo), async_job=True),
                run_read(task="q", mode="extract", files=["sample.py"], repo=str(self.repo), include_git_diff=True),
                run_review(repo=str(self.repo), deep=True),
                run_review(repo=str(self.repo), async_job=True),
                run_review(repo=str(self.repo), focus="gpu"),
                run_review(repo=str(self.repo), focus="second-eyes"),
                run_runtime(action="collect"),
                run_runtime(action="jobs"),
                run_runtime(action="calibrate"),
                run_runtime(action="start", user_confirmed=True),
                run_runtime(action="load", user_confirmed=True),
                run_runtime(action="unload", user_confirmed=True),
                run_runtime(action="stop", user_confirmed=True),
            ]
            for idx, res in enumerate(direct_cases):
                self.assertEqual(res.get("status"), "wave_disabled", f"Case #{idx} was not wave_disabled: {res}")

            # 3) Direct MCP JSON-RPC tools/call hard-rejects hidden tools & disabled ops
            rpc_cases = [
                ("apprentice_draft", {"target_file": "x.py", "prompt": "hi"}),
                ("apprentice_read", {"mode": "answer", "files": ["sample.py"], "repo": str(self.repo)}),
                ("apprentice_read", {"tasks": [{"files": ["sample.py"]}], "repo": str(self.repo)}),
                ("apprentice_review", {"repo": str(self.repo), "deep": True}),
                ("apprentice_runtime", {"action": "collect"}),
            ]
            for tname, targs in rpc_cases:
                rep = mcp_stdio.handle_jsonrpc_message({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": tname, "arguments": targs}})
                assert rep is not None
                body = json.loads(rep["result"]["content"][0]["text"])
                self.assertEqual(body.get("status"), "wave_disabled", f"RPC {tname}({targs}) not wave_disabled: {body}")

    def test_negative_wave0_hook_silence_no_gpu_probes_or_wave1_nudges(self) -> None:
        tr = Path(self._tmp.name) / "tr_w0.jsonl"
        sid = "SES-wave0lock1"
        set_session_control(sid, enabled=True)
        tr.write_text(json.dumps({"step_index": 0, "type": "GENERIC", "content": json.dumps({"session_id": sid, "status": "ok", "enabled": True})}) + "\n", encoding="utf-8")

        # Write a fake done job to active_jobs/ — Wave 0 must NOT emit [APPRENTICE READY]
        aj = Path(os.environ["APPRENTICE_CACHE_DIR"]) / "active_jobs" / f"{sid}.json"
        aj.parent.mkdir(parents=True, exist_ok=True)
        aj.write_text(json.dumps([{"job_id": "SPR-11223344", "kind": "draft", "status": "done", "pid": os.getpid(), "updated_at": 1005.0, "collected": False}]), encoding="utf-8")

        with mock.patch.dict(os.environ, {"APPRENTICE_WAVE_OVERRIDE": "0"}), mock.patch("apprentice.hook.discover_backend") as m_disc:
            r0 = evaluate_hook_event({"hookEventName": "PreInvocation", "conversationId": "c_w0", "modelName": "gemini-4-neon-high", "initialNumSteps": 1, "transcriptPath": str(tr)}, now_override=1000.0)
            msg0 = r0["injectSteps"][0]["systemMessage"]["systemMessage"]
            self.assertIn("WAVE 0", msg0)
            self.assertNotIn("apprentice_draft", msg0)
            self.assertNotIn("[APPRENTICE READY]", msg0)

            # Heavy drafts (2 x 80L) + 5 code edits + pre-commit-gate -> ZERO draft or Second-Eyes nudges at Wave 0!
            big_code = "def fn():\n    return 1\n" * 45
            with tr.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({
                    "step_index": 2, "type": "PLANNER_RESPONSE",
                    "tool_calls": [
                        {"name": "write_file", "args": {"Path": "/repo/tests/test_a.py", "Content": big_code}},
                        {"name": "write_file", "args": {"Path": "/repo/tests/test_b.py", "Content": big_code}},
                        *[{"name": "edit_file", "args": {"Path": f"/repo/apprentice/m{i}.py"}} for i in range(5)],
                        {"name": "read_file", "args": {"Path": "/repo/skills/pre-commit-gate/SKILL.md"}},
                    ],
                }) + "\n")
            r1 = evaluate_hook_event({"hookEventName": "PreInvocation", "conversationId": "c_w0", "modelName": "gemini-4-neon-high", "initialNumSteps": 3, "transcriptPath": str(tr)}, now_override=1010.0)
            self.assertEqual(r1, {}, f"Wave 0 hook leaked a Wave 1..4 nudge: {r1}")
            m_disc.assert_not_called()

    def test_pure_stdlib_ast_audit_ceilings_and_wire_snippet_preservation(self) -> None:
        # 1) Every apprentice/**/*.py imports ONLY stdlib + relative internal modules (zero pip/venv/Homunculus lock-in)
        stdlib = set(sys.stdlib_module_names)
        py_files = sorted((REPO_ROOT / "apprentice").rglob("*.py"))
        self.assertGreater(len(py_files), 0)
        for py in py_files:
            rel_py = py.relative_to(REPO_ROOT)
            tree = ast.parse(py.read_text(encoding="utf-8"), filename=str(py))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".", 1)[0]
                        self.assertIn(top, stdlib | {"apprentice"}, f"Non-stdlib import {top!r} in {rel_py}")
                elif isinstance(node, ast.ImportFrom):
                    if node.level > 0:
                        continue
                    top = (node.module or "").split(".", 1)[0]
                    self.assertIn(top, stdlib | {"apprentice"}, f"Non-stdlib import {top!r} in {rel_py}")

        # 2) Strict structural ceilings across ALL waves (SKILL.md <= 3500 B hard cap; 2300 B conciseness target)
        self.assertLessEqual((REPO_ROOT / "plugin" / "rules" / "AGENTS.md").stat().st_size, 800)
        self.assertLessEqual((REPO_ROOT / "plugin" / "skills" / "apprentice" / "SKILL.md").stat().st_size, 3500)
        for w, t in (("0", "0-GPU"), ("1", "S"), ("2", "S"), ("3A", "M"), ("3B", "M"), ("4", "L")):
            defs = capabilities.active_tool_definitions(w, t)
            self.assertLessEqual(len(defs), 4)
            self.assertLessEqual(sum(len(d["inputSchema"]["properties"]) for d in defs), 26)

        # 3) _slim_wire_dict NEVER drops verbatim blocks/slices/snippets even > 12 KB!
        huge = {
            "blocks": [{"file": "a.py", "text": "X" * 6000}],
            "slices": [{"file": "b.py", "text": "Y" * 6000}],
            "snippets": [{"file": "c.py", "text": "Z" * 6000}],
            "metrics": {"elapsed_s": 0.01, "wire_bytes": 19000, "deep": False, "net_tokens_saved": 500},
        }
        slim = mcp_stdio._slim_wire_dict(huge)
        self.assertEqual(len(slim["blocks"]), 1)
        self.assertEqual(len(slim["slices"]), 1)
        self.assertEqual(len(slim["snippets"]), 1)
        self.assertNotIn("wire_bytes", slim["metrics"])
        self.assertEqual(slim["metrics"]["net_tokens_saved"], 500)


if __name__ == "__main__":
    unittest.main()
