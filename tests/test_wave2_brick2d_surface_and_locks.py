"""Wave 2 Brick 2D tests: dynamic Wave-2 MCP surface, tier-aware inline contract,
Wave-2 hook hints & [APPRENTICE READY] wakeup, and negative Wave 3A..4 locks.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import apprentice.capabilities as capabilities
import apprentice.hook as hook
import apprentice.mcp_stdio as mcp_stdio
from apprentice.backends import ModelProfile
from apprentice.core import run_draft, run_read, run_review, run_runtime
from apprentice.sprint import set_session_control

REPO_ROOT = Path(__file__).resolve().parent.parent


def _prof(*, tier: str = "M", ctx: int = 49152, max_slots: int = 2, vram_regime: str = "full_vram") -> ModelProfile:
    return ModelProfile(
        backend="lmstudio", api_url="http://127.0.0.1:1234/v1", state="ONLINE_READY",
        model_id="gemma-4-e4b-it" if tier == "S" else "gemma-4-26b-a4b-it",
        context_length=ctx, tier=tier, is_thinking_model=(tier != "S"),
        pp_tok_s=2800.0, tg_tok_s=90.0, max_slots=max_slots, allow_deep=(tier == "L"),
        effective_slots=1 if (tier == "S" or vram_regime == "degraded_offload") else max_slots,
        vram_regime=vram_regime,
    )


class TestWave2Brick2DSurfaceAndLocks(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self._old_cache = os.environ.get("APPRENTICE_CACHE_DIR")
        os.environ["APPRENTICE_CACHE_DIR"] = str(Path(self._tmp.name) / "cache")
        self.repo = Path(self._tmp.name) / "repo"
        self.repo.mkdir()
        self.fa = self.repo / "alpha.py"
        self.fb = self.repo / "beta.py"
        self.fa.write_text("".join(f"def fn_a_{i}(x): return x + {i}\n" for i in range(180)), encoding="utf-8")
        self.fb.write_text("".join(f"def fn_b_{i}(x): return x * {i}\n" for i in range(180)), encoding="utf-8")

    def tearDown(self) -> None:
        if self._old_cache is None:
            os.environ.pop("APPRENTICE_CACHE_DIR", None)
        else:
            os.environ["APPRENTICE_CACHE_DIR"] = self._old_cache
        self._tmp.cleanup()

    def test_wave2_dynamic_mcp_surface_and_tier_aware_inline_contract(self) -> None:
        # 0) Live subprocess MCP handshake + tools/list under default live ENABLED_WAVE=2 (NO override required!)
        self.assertEqual(capabilities.ENABLED_WAVE, 2)
        self.assertEqual(capabilities.get_active_wave(), "2")
        reqs = "\n".join([
            json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}),
            json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}),
        ]) + "\n"
        env_live = {k: v for k, v in os.environ.items() if k != "APPRENTICE_WAVE_OVERRIDE"}
        env_live["PYTHONPATH"] = str(REPO_ROOT)
        proc = subprocess.run([sys.executable, "-B", "-m", "apprentice", "mcp"], input=reqs, capture_output=True, text=True, env=env_live, timeout=10, check=False)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        replies = [json.loads(ln) for ln in proc.stdout.strip().splitlines() if ln.strip()]
        instr_live = replies[0]["result"]["instructions"]
        self.assertIn("Wave 2", instr_live)
        for leaked in ("apprentice_draft", "tasks=", "deep=true", "mode='map'"):
            self.assertNotIn(leaked, instr_live.lower())
        w2_defs = replies[1]["result"]["tools"]

        # 1) Live Wave 2 advertises exactly 3 tools / 15 params (<= 4 tools, <= 26 params); omits draft & Wave 3A/4 params!
        self.assertEqual([t["name"] for t in w2_defs], ["apprentice_read", "apprentice_review", "apprentice_runtime"])
        by_name = {t["name"]: t["inputSchema"]["properties"] for t in w2_defs}
        self.assertEqual(sum(len(p) for p in by_name.values()), 15)
        self.assertIn("async_job", by_name["apprentice_read"])
        self.assertIn("async_job", by_name["apprentice_review"])
        for hidden_r in ("tasks", "include_git_diff", "deep"):
            self.assertNotIn(hidden_r, by_name["apprentice_read"])
        self.assertNotIn("deep", by_name["apprentice_review"])
        self.assertEqual(
            by_name["apprentice_runtime"]["action"]["enum"],
            ["status", "on", "off", "calibrate", "collect", "jobs", "start", "load", "unload", "stop"],
        )
        self.assertIn("Wave 2", capabilities.server_instructions("2"))

        # 2) Tier-aware inline contract: 0-GPU OMITS focus='gpu'; Tier S includes scoped <=80L/8KB focus='gpu'; M/L include <=160KB/320KB!
        c_0 = capabilities.build_inline_contract("2", "0-GPU")
        c_s = capabilities.build_inline_contract("2", "S")
        c_m = capabilities.build_inline_contract("2", "M")
        c_l = capabilities.build_inline_contract("2", "L")
        self.assertFalse(c_0["gpu_calls"])
        self.assertTrue(c_s["gpu_calls"] and c_m["gpu_calls"] and c_l["gpu_calls"])
        self.assertNotIn("gpu", c_0["tools"]["apprentice_review"])
        self.assertIn("'gpu'", c_s["tools"]["apprentice_review"])
        self.assertTrue(any("<=80L/8KB" in r for r in c_s["rules"]))
        self.assertIn("'gpu'", c_m["tools"]["apprentice_review"])
        self.assertIn("'gpu'", c_l["tools"]["apprentice_review"])
        for c_obj in (c_0, c_s, c_m, c_l):
            self.assertTrue(any("NEVER solo async" in r for r in c_obj["rules"]))
            self.assertLessEqual(len(json.dumps(c_obj)), 1450)

        # 3) Live runtime(action='on') under default ENABLED_WAVE=2 (NO override) delivers Tier-specific contract
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("APPRENTICE_WAVE_OVERRIDE", None)
            with mock.patch("apprentice.core.discover_backend", return_value=_prof(tier="S", ctx=8192, max_slots=1)):
                on_s = run_runtime(action="on")
                self.assertEqual((on_s["wave"], on_s["tier"]), ("2", "S"))
                self.assertIn("'gpu'", on_s["contract"]["tools"]["apprentice_review"])
                self.assertTrue(any("<=80L/8KB" in r for r in on_s["contract"]["rules"]))
            with mock.patch("apprentice.core.discover_backend", return_value=_prof(tier="M")):
                on_m = run_runtime(action="on")
                self.assertEqual((on_m["wave"], on_m["tier"]), ("2", "M"))
                self.assertIn("'gpu'", on_m["contract"]["tools"]["apprentice_review"])

    def test_wave2_hook_tier_hints_ready_wakeup_and_wave34_nudge_silence(self) -> None:
        ps = _prof(tier="S", ctx=8192, max_slots=1)
        pm = _prof(tier="M", ctx=49152, max_slots=2)
        p_deg = _prof(tier="M", vram_regime="degraded_offload")

        hs = hook._build_routing_hint(ps, wave="2")
        hm = hook._build_routing_hint(pm, wave="2")
        hd = hook._build_routing_hint(p_deg, wave="2")
        self.assertIn("Wave 2 Tier S", hs)
        self.assertIn("Prefilter-First <=2 targeted", hs)
        self.assertIn("<=80L/8KB", hs)
        self.assertIn("Wave 2 Tier M", hm)
        self.assertIn("focus='gpu'", hm)
        self.assertIn("DEGRADED OFFLOAD", hd)
        for h_txt in (hs, hm):
            for forbidden in ("tasks=", "apprentice_draft", "2 slots", "deep=True"):
                self.assertNotIn(forbidden, h_txt)

        # Wave 2 hook wakes up cleanly for session-owned finished job AND stays silent on Wave 3A/3B nudges!
        tr = Path(self._tmp.name) / "tr_w2.jsonl"
        sid = "SES-wave2lock1"
        set_session_control(sid, enabled=True)
        on_payload = {"session_id": sid, "status": "ok", "enabled": True, "wave": "2", "contract": {"gpu_calls": True}}
        sub_payload = {"session_id": sid, "status": "submitted", "job_id": "SPR-a1b2c3d4", "kind": "read"}
        tr.write_text(
            json.dumps({"step_index": 0, "type": "GENERIC", "content": json.dumps(on_payload)}) + "\n"
            + json.dumps({"step_index": 1, "type": "GENERIC", "content": json.dumps(sub_payload)}) + "\n",
            encoding="utf-8",
        )

        aj_dir = Path(os.environ["APPRENTICE_CACHE_DIR"]) / "active_jobs"
        aj_dir.mkdir(parents=True, exist_ok=True)
        (aj_dir / f"{sid}.json").write_text(
            json.dumps([{"job_id": "SPR-a1b2c3d4", "kind": "read", "status": "done", "pid": os.getpid(), "session_id": sid, "updated_at": 1005.0, "collected": False}]),
            encoding="utf-8",
        )
        with mock.patch.dict(os.environ, {"APPRENTICE_WAVE_OVERRIDE": "2"}), \
             mock.patch("apprentice.hook.discover_backend", return_value=pm):
            # 1) Turn 1 wakes up with [APPRENTICE READY] (notice not suppressed because newly_done!)
            r0 = hook.evaluate_hook_event(
                {"hookEventName": "PreInvocation", "conversationId": "c_w2", "modelName": "gemini-4-neon-high", "initialNumSteps": 1, "transcriptPath": str(tr)},
                now_override=1006.0,
            )
            msg0 = r0["injectSteps"][0]["systemMessage"]["systemMessage"]
            self.assertIn("SPR-a1b2c3d4", msg0)
            self.assertIn("Wave 2 Tier M", msg0)

            # 2) Clear job; inject 2 drafts + 5 code edits + pre-commit-gate -> ZERO Wave 3A/3B nudges!
            (aj_dir / f"{sid}.json").unlink()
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
            r1 = hook.evaluate_hook_event(
                {"hookEventName": "PreInvocation", "conversationId": "c_w2", "modelName": "gemini-4-neon-high", "initialNumSteps": 3, "transcriptPath": str(tr)},
                now_override=1012.0,
            )
            self.assertEqual(r1, {}, f"Wave 2 hook leaked Wave 3A/3B nudge: {r1}")

    def test_negative_wave3a_to_4_locks_under_wave2_direct_rpc_and_cli(self) -> None:
        # Live default ENABLED_WAVE=2 (NO APPRENTICE_WAVE_OVERRIDE!) must reject ALL Wave 3A..4 ops fail-closed!
        old_ov = os.environ.pop("APPRENTICE_WAVE_OVERRIDE", None)
        try:
            with mock.patch("apprentice.core.discover_backend") as m_disc:
                # 1) Direct Python API: ALL Wave 3A..4 ops rejected fail-closed with 0 backend probes!
                direct_cases = [
                    run_draft(target_file="new.py", prompt="write helper", repo=str(self.repo)),
                    run_read(task="map all", mode="map", files=["alpha.py"], repo=str(self.repo)),
                    run_read(tasks=[{"task": "q", "files": ["alpha.py"]}], repo=str(self.repo)),
                    run_read(task="compare", mode="auto", files=["alpha.py", "beta.py"], repo=str(self.repo)),
                    run_read(task="compare", mode="answer", files=["alpha.py", "beta.py"], repo=str(self.repo)),
                    run_read(task="diff", mode="auto", files=["alpha.py"], repo=str(self.repo), include_git_diff=True),
                    run_read(task="q", mode="answer", files=["alpha.py"], repo=str(self.repo), deep=True),
                    run_review(repo=str(self.repo), files=["alpha.py", "beta.py"], focus="gpu"),
                    run_review(repo=str(self.repo), deep=True),
                ]
                for idx, res in enumerate(direct_cases):
                    self.assertEqual(res.get("status"), "wave_disabled", f"Direct Wave-3+ case #{idx} escaped Wave 2: {res}")

                # 2) MCP JSON-RPC tools/call: ALL Wave 3A..4 ops fail closed!
                rpc_cases = [
                    ("apprentice_draft", {"target_file": "new.py", "prompt": "hi"}),
                    ("apprentice_read", {"mode": "map", "files": ["alpha.py"], "repo": str(self.repo)}),
                    ("apprentice_read", {"tasks": [{"files": ["alpha.py"]}], "repo": str(self.repo)}),
                    ("apprentice_read", {"task": "compare", "mode": "auto", "files": ["alpha.py", "beta.py"], "repo": str(self.repo)}),
                    ("apprentice_read", {"task": "diff", "mode": "auto", "files": ["alpha.py"], "repo": str(self.repo), "include_git_diff": True}),
                    ("apprentice_read", {"task": "q", "mode": "answer", "files": ["alpha.py"], "repo": str(self.repo), "deep": True}),
                    ("apprentice_review", {"repo": str(self.repo), "files": ["alpha.py", "beta.py"], "focus": "gpu"}),
                    ("apprentice_review", {"repo": str(self.repo), "deep": True}),
                ]
                for tname, targs in rpc_cases:
                    rep = mcp_stdio.handle_jsonrpc_message({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": tname, "arguments": targs}})
                    assert rep is not None
                    body = json.loads(rep["result"]["content"][0]["text"])
                    self.assertEqual(body.get("status"), "wave_disabled", f"RPC {tname}({targs}) escaped Wave 2: {body}")
                m_disc.assert_not_called()

            # 3) Live CLI subprocess under default ENABLED_WAVE=2 (NO override)
            env = {k: v for k, v in os.environ.items() if k != "APPRENTICE_WAVE_OVERRIDE"}
            env["PYTHONPATH"] = str(REPO_ROOT)
            cli_cases = [
                ["draft", "--target-file", "new.py", "--prompt", "hi", "--repo", str(self.repo)],
                ["read", "--mode", "map", "--file", "alpha.py", "--repo", str(self.repo)],
                ["read", "--task", "compare", "--file", "alpha.py", "--file", "beta.py", "--repo", str(self.repo)],
                ["read", "--task", "diff", "--include-git-diff", "--file", "alpha.py", "--repo", str(self.repo)],
                ["read", "--task", "q", "--deep", "--file", "alpha.py", "--repo", str(self.repo)],
                ["review", "--repo", str(self.repo), "--deep"],
                ["review", "--repo", str(self.repo), "--file", "alpha.py", "--file", "beta.py", "--focus", "gpu"],
            ]
            for argv in cli_cases:
                p = subprocess.run([sys.executable, "-B", "-m", "apprentice", *argv], capture_output=True, text=True, env=env, timeout=10, check=False)
                self.assertEqual(p.returncode, 0, p.stderr)
                body = json.loads(p.stdout)
                self.assertEqual(body.get("status"), "wave_disabled", f"CLI {argv} escaped Wave 2: {body}")
        finally:
            if old_ov is not None:
                os.environ["APPRENTICE_WAVE_OVERRIDE"] = old_ov


if __name__ == "__main__":
    unittest.main()
