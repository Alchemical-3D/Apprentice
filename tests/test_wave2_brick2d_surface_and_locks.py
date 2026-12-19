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
        self._old_wave = os.environ.pop("APPRENTICE_WAVE_OVERRIDE", None)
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
        if self._old_wave is None:
            os.environ.pop("APPRENTICE_WAVE_OVERRIDE", None)
        else:
            os.environ["APPRENTICE_WAVE_OVERRIDE"] = self._old_wave
        self._tmp.cleanup()

    def test_wave2_dynamic_mcp_surface_and_tier_aware_inline_contract(self) -> None:
        # 1) Live subprocess MCP handshake + tools/list exposes unified 4 tools / 26 params
        reqs = "\n".join([
            json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}),
            json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}),
        ]) + "\n"
        env_live = {**os.environ, "PYTHONPATH": str(REPO_ROOT)}
        proc = subprocess.run([sys.executable, "-B", "-m", "apprentice", "mcp"], input=reqs, capture_output=True, text=True, env=env_live, timeout=10, check=False)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        replies = [json.loads(ln) for ln in proc.stdout.strip().splitlines() if ln.strip()]
        instr_live = replies[0]["result"]["instructions"]
        self.assertIn("0-GPU", instr_live)
        self.assertNotIn("mode='map'", instr_live.lower())
        defs = replies[1]["result"]["tools"]

        self.assertEqual([t["name"] for t in defs], ["apprentice_read", "apprentice_draft", "apprentice_review", "apprentice_runtime"])
        by_name = {t["name"]: t["inputSchema"]["properties"] for t in defs}
        self.assertEqual(sum(len(p) for p in by_name.values()), 26)
        self.assertIn("async_job", by_name["apprentice_read"])
        self.assertIn("async_job", by_name["apprentice_review"])
        self.assertEqual(
            by_name["apprentice_runtime"]["action"]["enum"],
            ["status", "on", "off", "0gpu", "calibrate", "collect", "jobs", "start", "load", "unload", "stop"],
        )
        self.assertIn("0-GPU", capabilities.server_instructions())

        # 2) Tier-aware inline contract: 0-GPU OMITS focus='gpu'; Tier S includes scoped <=80L/8KB focus='gpu'; M/L include <=160KB/320KB!
        c_0 = capabilities.build_inline_contract("0-GPU")
        c_s = capabilities.build_inline_contract("S")
        c_m = capabilities.build_inline_contract("M")
        c_l = capabilities.build_inline_contract("L")
        self.assertFalse(c_0["gpu_calls"])
        self.assertTrue(c_s["gpu_calls"] and c_m["gpu_calls"] and c_l["gpu_calls"])
        self.assertNotIn("gpu", c_0["tools"]["apprentice_review"])
        self.assertIn("'gpu'", c_s["tools"]["apprentice_review"])
        self.assertTrue(any("<=80L/8KB" in r for r in c_s["rules"]))
        self.assertIn("'gpu'", c_m["tools"]["apprentice_review"])
        self.assertIn("'gpu'", c_l["tools"]["apprentice_review"])
        for c_obj in (c_0, c_s, c_m, c_l):
            self.assertLessEqual(len(json.dumps(c_obj)), 1450)

        # 3) runtime(action='on') delivers Tier-specific contract
        with mock.patch("apprentice.core.discover_backend", return_value=_prof(tier="S", ctx=8192, max_slots=1)):
            on_s = run_runtime(action="on")
            self.assertEqual(on_s["tier"], "S")
            self.assertIn("'gpu'", on_s["contract"]["tools"]["apprentice_review"])
            self.assertTrue(any("<=80L/8KB" in r for r in on_s["contract"]["rules"]))
        with mock.patch("apprentice.core.discover_backend", return_value=_prof(tier="M")):
            on_m = run_runtime(action="on")
            self.assertEqual(on_m["tier"], "M")
            self.assertIn("'gpu'", on_m["contract"]["tools"]["apprentice_review"])

    def test_wave2_hook_tier_hints_ready_wakeup_and_wave34_nudge_silence(self) -> None:
        ps = _prof(tier="S", ctx=8192, max_slots=1)
        pm = _prof(tier="M", ctx=49152, max_slots=2)
        p_deg = _prof(tier="M", vram_regime="degraded_offload")

        hs = hook._build_routing_hint(ps)
        hm = hook._build_routing_hint(pm)
        hd = hook._build_routing_hint(p_deg)
        self.assertIn("Tier S", hs)
        self.assertIn("Prefilter-First <=3 targeted", hs)
        self.assertIn("<=80L/8KB", hs)
        self.assertIn("Tier M", hm)
        self.assertIn("focus='tests:<path>' | 'gpu'", hm)
        self.assertIn("DEGRADED OFFLOAD", hd)
        for forbidden in ("tasks=", "apprentice_draft", "2 slots", "deep=True"):
            self.assertNotIn(forbidden, hs)

        # Hook wakes up cleanly for session-owned finished job!
        tr = Path(self._tmp.name) / "tr_w2.jsonl"
        sid = "SES-wave2lock1"
        set_session_control(sid, enabled=True)
        on_payload = {"session_id": sid, "status": "ok", "enabled": True, "contract": {"gpu_calls": True}}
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
        with mock.patch("apprentice.hook.discover_backend", return_value=pm):
            # Turn 1 wakes up with [APPRENTICE READY] (notice not suppressed because newly_done!)
            r0 = hook.evaluate_hook_event(
                {"hookEventName": "PreInvocation", "conversationId": "c_w2", "modelName": "gemini-4-neon-high", "initialNumSteps": 1, "transcriptPath": str(tr)},
                now_override=1006.0,
            )
            msg0 = r0["injectSteps"][0]["systemMessage"]["systemMessage"]
            self.assertIn("SPR-a1b2c3d4", msg0)
            self.assertIn("Tier M", msg0)


if __name__ == "__main__":
    unittest.main()
