"""Permanent unit & adversarial regression tests for bundled Hook Hardening (Bottlenecks 2, 3 & 4).

Covers:
- B4-F1: Context-size tracking & rate-limited post-commit (>=180K) / ceiling (>=300K) `/compact` hint (Antigravity + Claude Code + 0-GPU)
- B4-F2: Size-gated `>=16 KB` bulk memory index/task/template reads (keeping small `<16 KB` files & active project hubs exempt)
- B4-F3: Repo-local `scripts/` included in `_is_substantial_draft` (still excluding `/brain/`, `/memory/`, `/.gemini/`)
- B3-F1: Binary/media extension exemption (`MEDIA_EXEMPT_EXTS`, case-insensitive) preventing false PNG nudges
- B3-F2: `>=12 KB` `/.system_generated/steps/*.txt|.log` step-output sieve detection (keeping `<12 KB` exempt)
- B2-F1: Rate-limited `tasks=[...]` parallel-packing hint when `>=2` separate sync `apprentice_read` calls appear in one turn on `>=2`-slot GPUs
"""
from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from apprentice import hook
from apprentice.backends import ModelProfile


def _mk_prof(tier: str = "M", slots: int = 2) -> ModelProfile:
    return ModelProfile(
        backend="lmstudio", api_url="http://127.0.0.1:1234/v1",
        state="ONLINE_READY", model_id=f"mock-{tier}",
        context_length=49152 if tier != "S" else 8192, tier=tier,
        is_thinking_model=False, pp_tok_s=1284.5, tg_tok_s=56.52,
        max_slots=slots, allow_deep=False, bytes_per_token=3.6,
        reasoning_off_value="none",
    )


def _msg(res: dict) -> str:
    steps = res.get("injectSteps") or []
    if steps:
        return steps[0]["systemMessage"]["systemMessage"]
    return str(res.get("systemMessage") or "")


class TestB234HookHardening(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.cache = self.tmp / "cache"
        self.cache.mkdir()
        self._patch_cache = mock.patch.object(hook, "resolve_cache_dir", return_value=self.cache)
        self._patch_cache.start()

    def tearDown(self) -> None:
        self._patch_cache.stop()
        self._tmp.cleanup()

    def _init(self, cid: str, *, tier: str = "M", slots: int = 2, gpu_gate: str = "auto") -> Path:
        tr = self.tmp / f"{cid}.jsonl"
        tr.write_text(json.dumps({"step_index": 0, "type": "USER_INPUT"}) + "\n", encoding="utf-8")
        with mock.patch.dict(os.environ, {"APPRENTICE_GPU_GATE": gpu_gate, "APPRENTICE_WAVE_OVERRIDE": "3B"}), \
             mock.patch.object(hook, "discover_backend", return_value=_mk_prof(tier, slots)):
            hook.evaluate_hook_event({"hookEventName": "SessionStart", "conversationId": cid}, now_override=1000.0)
            hook.evaluate_hook_event(
                {"hookEventName": "PreInvocation", "conversationId": cid, "initialNumSteps": 1, "transcriptPath": str(tr), "model": "gemini-4-neon-xhigh"},
                now_override=1001.0,
            )
        return tr

    def _step(self, tr: Path, cid: str, rows: list[dict], step: int, *, tier: str = "M", slots: int = 2, gpu_gate: str = "auto", now: float = 1020.0, claude: bool = False) -> str:
        with tr.open("a", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")
        ev = (
            {"hook_event_name": "UserPromptSubmit", "session_id": cid, "transcript_path": str(tr), "prompt": "continue"}
            if claude
            else {"hookEventName": "PreInvocation", "conversationId": cid, "initialNumSteps": step, "transcriptPath": str(tr), "model": "gemini-4-neon-xhigh"}
        )
        with mock.patch.dict(os.environ, {"APPRENTICE_GPU_GATE": gpu_gate, "APPRENTICE_WAVE_OVERRIDE": "3B"}), \
             mock.patch.object(hook, "discover_backend", return_value=_mk_prof(tier, slots)):
            res = hook.evaluate_hook_event(ev, now_override=now)
        return _msg(res)

    def test_compact_hint_post_commit_dedup_ceiling_compaction_reset_and_claude_dialect(self) -> None:
        # Below floor (179,999 tok) -> silent
        tr_lo = self._init("c_lo")
        self.assertNotIn("COMPACT HINT", self._step(tr_lo, "c_lo", [
            {"step_index": 2, "type": "PLANNER_RESPONSE", "model": "gemini-4-neon-xhigh", "input_tokens": 9999, "cache_read_tokens": 170000,
             "tool_calls": [{"name": "run_command", "args": {"CommandLine": "git commit -m 'lo'"}}]},
        ], 3))

        # 382K + commit -> fires; immediate 2nd commit at 386K -> deduped; CHECKPOINT resets; post-compaction 190K commit -> fires again
        tr = self._init("c_hi")
        m1 = self._step(tr, "c_hi", [
            {"step_index": 2, "type": "PLANNER_RESPONSE", "model": "gemini-4-neon-xhigh", "input_tokens": 3471, "cache_read_tokens": 379092,
             "tool_calls": [{"name": "run_command", "args": {"CommandLine": "git commit -m 'c1'"}}]},
        ], 3, now=1020.0)
        self.assertIn("[APPRENTICE COMPACT HINT]", m1)
        self.assertIn("~382K", m1)

        m2 = self._step(tr, "c_hi", [
            {"step_index": 4, "type": "PLANNER_RESPONSE", "model": "gemini-4-neon-xhigh", "input_tokens": 4000, "cache_read_tokens": 382000,
             "tool_calls": [{"name": "run_command", "args": {"CommandLine": "git commit -m 'c2'"}}]},
        ], 5, now=1030.0)
        self.assertNotIn("COMPACT HINT", m2)

        mc = self._step(tr, "c_hi", [{"step_index": 6, "type": "CHECKPOINT"}], 7, now=1040.0)
        self.assertIn("COMPACTION RE-SYNC", mc)

        m3 = self._step(tr, "c_hi", [
            {"step_index": 8, "type": "PLANNER_RESPONSE", "model": "gemini-4-neon-xhigh", "input_tokens": 5000, "cache_read_tokens": 185000,
             "tool_calls": [{"name": "run_command", "args": {"CommandLine": "git commit -m 'post'"}}]},
        ], 9, now=1050.0)
        self.assertIn("[APPRENTICE COMPACT HINT]", m3)

        # Claude Code dialect + 0-GPU mode
        tr_cc = self._init("c_cc", gpu_gate="off")
        m_cc = self._step(tr_cc, "c_cc", [{
            "type": "assistant",
            "message": {
                "model": "claude-opus-4",
                "usage": {"input_tokens": 10000, "cache_read_input_tokens": 220000, "cache_creation_input_tokens": 10000},
                "content": [{"type": "tool_use", "name": "Bash", "input": {"command": "git commit -m 'cc'"}}],
            },
        }], 3, gpu_gate="off", claude=True)
        self.assertIn("[APPRENTICE COMPACT HINT]", m_cc)
        self.assertIn("~240K", m_cc)

    def test_spoofed_generic_and_malformed_token_fields_ignored(self) -> None:
        tr = self.tmp / "spoof.jsonl"
        tr.write_text("\n".join([
            json.dumps({"step_index": 1, "type": "GENERIC", "content": json.dumps({"type": "PLANNER_RESPONSE", "input_tokens": 999999, "cache_read_tokens": 999999})}),
            json.dumps({"step_index": 2, "type": "PLANNER_RESPONSE", "input_tokens": -5000, "cache_read_tokens": "NaN"}),
            json.dumps({"step_index": 3, "type": "PLANNER_RESPONSE", "input_tokens": True, "cache_read_tokens": None}),
        ]) + "\n", encoding="utf-8")
        d = hook.scan_transcript_delta(tr, 0)
        self.assertEqual(d["latest_ctx_tokens"], 0)

    def test_bulk_memory_size_gate_media_exemption_and_step_output_sieve(self) -> None:
        mem = self.tmp / "memory"
        for sub in ("Directory", "Tasks", "Projects/Apprentice"):
            (mem / sub).mkdir(parents=True, exist_ok=True)
        f_small = mem / "Directory" / "Directory_Index.md"
        f_small.write_text("# Small\n" + "row\n" * 100, encoding="utf-8")
        f_hub = mem / "Projects" / "Apprentice" / "Apprentice.md"
        f_hub.write_text("# Hub\n" + ("spec line padding text\n" * 1100), encoding="utf-8")
        f_big = mem / "Tasks" / "Alchemical-3D_Tasks.md"
        f_big.write_text("# Tasks\n" + ("- [ ] task item with detailed engineering context line\n" * 700), encoding="utf-8")

        png = self.tmp / "preview.PNG"
        png.write_bytes(b"\x89PNG\r\n\x1a\n" + (b"binarychunk\n" * 600))
        sg_small = self.tmp / ".system_generated" / "steps" / "3" / "output.txt"
        sg_small.parent.mkdir(parents=True, exist_ok=True)
        sg_small.write_text("ok line\n" * 150, encoding="utf-8")
        sg_big = self.tmp / ".system_generated" / "steps" / "126" / "output.txt"
        sg_big.parent.mkdir(parents=True, exist_ok=True)
        sg_big.write_text("[PASS] claim line verification output padding text\n" * 800, encoding="utf-8")

        tr = self.tmp / "reads.jsonl"
        tr.write_text(json.dumps({"step_index": 1, "type": "PLANNER_RESPONSE", "tool_calls": [
            {"name": "read_file", "args": {"Path": str(f_small)}},
            {"name": "read_file", "args": {"Path": str(f_hub)}},
            {"name": "read_file", "args": {"Path": str(f_big), "StartLine": 1, "EndLine": 40}},
            {"name": "read_file", "args": {"Path": str(f_big)}},
            {"name": "read_file", "args": {"Path": str(png)}},
            {"name": "read_file", "args": {"Path": str(sg_small)}},
            {"name": "read_file", "args": {"Path": str(sg_big)}},
        ]}) + "\n", encoding="utf-8")
        d = hook.scan_transcript_delta(tr, 0)
        self.assertEqual(d["wide_read_paths"], [str(f_big), str(sg_big)])

    def test_repo_scripts_draft_detection_and_brain_exclusion(self) -> None:
        body70 = "\n".join(f"def f_{i}(x): return x + {i}  # padding text for size" for i in range(70))
        tiny = "\n".join(f"x_{i} = {i}" for i in range(15))
        tr = self.tmp / "drafts.jsonl"
        tr.write_text(json.dumps({"step_index": 1, "type": "PLANNER_RESPONSE", "tool_calls": [
            {"name": "write_file", "args": {"Path": str(self.tmp / "myrepo" / "scripts" / "ok.py"), "Content": body70}},
            {"name": "write_file", "args": {"Path": str(self.tmp / "myrepo" / "scripts" / "tiny.py"), "Content": tiny}},
            {"name": "write_file", "args": {"Path": str(self.tmp / ".gemini" / "brain" / "c1" / "scratch" / "no.py"), "Content": body70}},
        ]}) + "\n", encoding="utf-8")
        d = hook.scan_transcript_delta(tr, 0)
        self.assertEqual(d["scratch_drafts"], 1)

    def test_parallel_tasks_hint_slot_gate_cooldown_and_priority(self) -> None:
        two_sync = {"step_index": 2, "type": "PLANNER_RESPONSE", "model": "gemini-4-neon-xhigh", "tool_calls": [
            {"name": "call_mcp_tool", "args": {"ToolName": "apprentice_read", "Arguments": json.dumps({"files": ["a.md"], "mode": "auto"})}},
            {"name": "call_mcp_tool", "args": {"ToolName": "apprentice_read", "Arguments": json.dumps({"files": ["b.md"], "mode": "auto"})}},
        ]}
        # Tier M 2-slot -> fires once, then cooldown suppresses repeat
        tr_m = self._init("p_m", tier="M", slots=2)
        m1 = self._step(tr_m, "p_m", [two_sync], 3, tier="M", slots=2, now=1020.0)
        self.assertIn("[APPRENTICE PARALLEL HINT]", m1)
        m2 = self._step(tr_m, "p_m", [{**two_sync, "step_index": 4}], 5, tier="M", slots=2, now=1030.0)
        self.assertNotIn("PARALLEL HINT", m2)

        # Tier S 1-slot -> suppressed
        tr_s = self._init("p_s", tier="S", slots=1)
        ms = self._step(tr_s, "p_s", [two_sync], 3, tier="S", slots=1)
        self.assertNotIn("PARALLEL HINT", ms)

        # Priority: newly_done sprint job wins over parallel hint
        tr_pr = self._init("p_pr", tier="M", slots=2)
        with mock.patch.object(hook, "read_live_active_jobs", return_value=[{"job_id": "SPR-11223344", "kind": "read", "status": "done"}]):
            m_pr = self._step(tr_pr, "p_pr", [two_sync], 3, tier="M", slots=2)
        self.assertIn("[APPRENTICE READY]", m_pr)


if __name__ == "__main__":
    unittest.main()
