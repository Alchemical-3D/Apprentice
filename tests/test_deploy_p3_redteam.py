r"""Phase 3 Deployment Adversarial Red-Team & Dual-GPU 3-Slot Torture Suite (Track C04).

Covers:
  1. Dual-GPU 3-Slot (`qwen4-35b-a3b-dualgpu`, `effective_slots=3`, `ctx=262144`) `tasks=[3]`
     batch budget & starvation torture: 9 KB + 6 KB + 5 KB sync batch, mixed-mode GPU+0-GPU
     batch (answer + outline), and high-cardinality Task-2 burst Phase-5 fairness.
  2. Adversarial Multi-Byte UTF-8 & Surrogate Boundary Cut: 4-byte emoji (`\U0001f525`),
     3-byte CJK (`\u4e2d`) spanning the 8,800 B boundary, plus lone UTF-16 surrogates (`\ud800`)
     in both over-budget and under-budget payloads (lossless JSON round-trip, zero
     `UnicodeEncodeError`).
  3. Hostile `hook.py` `_is_spilled_mcp_tool_output` DoS & Spoof Torture: 2,000-deep nested
     braces (`RecursionError`), named FIFO pipe (`os.mkfifo`, `st_size==0`, zero hang),
     fake-brace NDJSON + Traceback logs (both <=256 KB and >256 KB), and symlinks
     (`output.txt -> /etc/passwd`, symlink to genuine spill, broken symlink).
  4. 12-File Wide-Read Per-File Floor & Adversarial Metadata Bloat: 12 files with huge spans
     + oversized `warnings`/`summary`/`ready_jobs`, plus impossible 80-file fail-closed
     `unrepresented_files` accounting.
  5. Performance (`< 15 ms` on dense 50 KB payloads, O(log L) / batched O(N)) &
     Phase-2 `C03` fast-path continuity guard (`0` heavy imports leaked in real subprocess).
"""
from __future__ import annotations

import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from apprentice import core, grounding, hook, hook_cache, mcp_stdio, wire_budget
from apprentice.backends import ModelProfile

REPO_ROOT = Path(__file__).resolve().parents[1]

_FORBIDDEN_HEAVY_MODULES = (
    "apprentice.hook",
    "apprentice.grounding",
    "apprentice.core",
    "apprentice.backends",
    "apprentice.planner",
    "apprentice.sprint",
    "apprentice.capabilities",
)


def _dualgpu_tier_l_prof() -> ModelProfile:
    return ModelProfile(
        backend="llamacpp",
        api_url="http://127.0.0.1:8080/v1",
        state="ONLINE_READY",
        model_id="qwen4-35b-a3b-dualgpu",
        context_length=262144,
        tier="L",
        is_thinking_model=True,
        pp_tok_s=1850.0,
        tg_tok_s=110.0,
        max_slots=3,
        allow_deep=True,
        effective_slots=3,
        bytes_per_token=3.1,
    )


def _strict_wire_bytes(obj: dict) -> int:
    raw = json.dumps(obj, separators=(",", ":"), ensure_ascii=False)
    encoded = raw.encode("utf-8", errors="strict")
    return len(encoded)


class TestDeployP3RedTeam(unittest.TestCase):
    def setUp(self) -> None:
        self._cache_td = tempfile.TemporaryDirectory()
        self._old_cache = os.environ.get("APPRENTICE_CACHE_DIR")
        self._old_wave = os.environ.get("APPRENTICE_WAVE_OVERRIDE")
        os.environ["APPRENTICE_CACHE_DIR"] = self._cache_td.name
        os.environ["APPRENTICE_WAVE_OVERRIDE"] = "4"
        core.clear_read_cache()

    def tearDown(self) -> None:
        if self._old_cache is None:
            os.environ.pop("APPRENTICE_CACHE_DIR", None)
        else:
            os.environ["APPRENTICE_CACHE_DIR"] = self._old_cache
        if self._old_wave is None:
            os.environ.pop("APPRENTICE_WAVE_OVERRIDE", None)
        else:
            os.environ["APPRENTICE_WAVE_OVERRIDE"] = self._old_wave
        self._cache_td.cleanup()

    # ------------------------------------------------------------------
    # 1. Dual-GPU 3-Slot `tasks=[3]` Batch Budget & Starvation Torture
    # ------------------------------------------------------------------
    def test_1a_dualgpu_3slot_tasks_sync_batch_9kb_6kb_5kb_fairness(self) -> None:
        """Dual-GPU 3-slot Tier L sync tasks=[3] (9KB + 6KB + 5KB) stays <=8,800 B with all 3 tasks represented."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Task 0 target: >10 KB file, 3 large spans (~9 KB total)
            t0_lines = ["def alpha_pipeline(ctx: dict) -> dict:"] + [
                f"    alpha_row_{i:03d} = ctx.get('alpha_k_{i:03d}', '{'A' * 48}')" for i in range(1, 150)
            ] + ["    return ctx"]
            # Task 1 target: >7 KB file, 2 large spans (~6 KB total)
            t1_lines = ["def beta_router(req: dict) -> dict:"] + [
                f"    beta_row_{i:03d} = req.get('beta_k_{i:03d}', '{'B' * 48}')" for i in range(1, 105)
            ] + ["    return req"]
            # Task 2 target: >6 KB file, 2 large spans (~5 KB total)
            t2_lines = ["def gamma_sink(evt: dict) -> dict:"] + [
                f"    gamma_row_{i:03d} = evt.get('gamma_k_{i:03d}', '{'C' * 48}')" for i in range(1, 90)
            ] + ["    return evt"]

            (root / "alpha_pipe.py").write_text("\n".join(t0_lines), encoding="utf-8")
            (root / "beta_router.py").write_text("\n".join(t1_lines), encoding="utf-8")
            (root / "gamma_sink.py").write_text("\n".join(t2_lines), encoding="utf-8")

            def _fake_chat(prof, *, system_prompt, user_prompt, max_tokens, deep, temperature, timeout_s, workers, response_format):
                if "alpha_pipe.py" in user_prompt:
                    items = [
                        {"file": "alpha_pipe.py", "start_line": 1, "end_line": 45, "quote": "def alpha_pipeline(ctx: dict) -> dict:", "finding": "alpha head"},
                        {"file": "alpha_pipe.py", "start_line": 50, "end_line": 95, "quote": "alpha_row_050 =", "finding": "alpha mid"},
                        {"file": "alpha_pipe.py", "start_line": 100, "end_line": 148, "quote": "alpha_row_100 =", "finding": "alpha tail"},
                    ]
                elif "beta_router.py" in user_prompt:
                    items = [
                        {"file": "beta_router.py", "start_line": 1, "end_line": 48, "quote": "def beta_router(req: dict) -> dict:", "finding": "beta head"},
                        {"file": "beta_router.py", "start_line": 54, "end_line": 102, "quote": "beta_row_054 =", "finding": "beta tail"},
                    ]
                else:
                    items = [
                        {"file": "gamma_sink.py", "start_line": 1, "end_line": 42, "quote": "def gamma_sink(evt: dict) -> dict:", "finding": "gamma head"},
                        {"file": "gamma_sink.py", "start_line": 48, "end_line": 88, "quote": "gamma_row_048 =", "finding": "gamma tail"},
                    ]
                return {
                    "content": json.dumps({"items": items}),
                    "elapsed_s": 0.04,
                    "prompt_tokens": 750,
                    "completion_tokens": 180,
                    "context_truncated_by_server": False,
                }

            prof = _dualgpu_tier_l_prof()
            tasks_req = [
                {"mode": "answer", "files": ["alpha_pipe.py"], "task": "Inspect alpha_pipeline"},
                {"mode": "answer", "files": ["beta_router.py"], "task": "Inspect beta_router"},
                {"mode": "answer", "files": ["gamma_sink.py"], "task": "Inspect gamma_sink"},
            ]
            with mock.patch.object(core, "discover_backend", return_value=prof), \
                 mock.patch.object(core, "chat_completion", side_effect=_fake_chat), \
                 mock.patch.object(mcp_stdio, "is_session_gpu_allowed", return_value=True):
                raw_core = core.run_read(repo=str(root), tasks=tasks_req, gpu_allowed=True)
                self.assertEqual(raw_core["metrics"]["slots_used"], 3)
                core.clear_read_cache()
                res = mcp_stdio.dispatch_tool_call("apprentice_read", {"repo": str(root), "tasks": tasks_req})

            self.assertEqual(res["status"], "ok")
            self.assertEqual(res["task_count"], 3)
            self.assertEqual(res["ok_count"], 3)
            self.assertLessEqual(_strict_wire_bytes(res), wire_budget.effective_wire_cap_bytes(res))
            self.assertEqual(wire_budget.effective_wire_cap_bytes(res), 18_000)

            expected_files = ["alpha_pipe.py", "beta_router.py", "gamma_sink.py"]
            for idx, fname in enumerate(expected_files):
                sub = res["results"][idx]
                blocks = sub.get("blocks") or []
                self.assertGreaterEqual(len(blocks), 1, f"Task {idx} ({fname}) was starved to empty!")
                txt_total = sum(len(b.get("text", "").encode("utf-8")) for b in blocks)
                self.assertGreaterEqual(txt_total, 1200, f"Task {idx} ({fname}) severely starved: only {txt_total} B")
                self.assertIn(fname, {b.get("file") or sub.get("file") for b in blocks})

    def test_1b_direct_3slot_asymmetric_9kb_6kb_5kb_and_mixed_outline_starvation(self) -> None:
        """Direct 3-slot 9KB/6KB/5KB + mixed-mode (2 GPU answer + 1 bulky outline) + Phase-5 Task-2 burst fairness."""
        # Part A: Direct 9 KB + 6 KB + 5 KB tasks=[3] envelope
        payload_3slot = {
            "session_id": "SES-dualgpu3",
            "status": "ok",
            "mode": "tasks",
            "wave": "4",
            "tier": "L",
            "model_id": "qwen4-35b-a3b-dualgpu",
            "task_count": 3,
            "ok_count": 3,
            "results": [
                {
                    "mode": "answer", "file": "t0.py", "coverage": "complete",
                    "blocks": [{"file": "t0.py", "lines": "L1-L180", "text": "\n".join(f"{i}: T0_{i:03d} = '" + ("A" * 40) + "'" for i in range(1, 180))}],
                },
                {
                    "mode": "answer", "file": "t1.py", "coverage": "complete",
                    "blocks": [{"file": "t1.py", "lines": "L1-L120", "text": "\n".join(f"{i}: T1_{i:03d} = '" + ("B" * 40) + "'" for i in range(1, 120))}],
                },
                {
                    "mode": "answer", "file": "t2.py", "coverage": "complete",
                    "blocks": [{"file": "t2.py", "lines": "L1-L100", "text": "\n".join(f"{i}: T2_{i:03d} = '" + ("C" * 40) + "'" for i in range(1, 100))}],
                },
            ],
        }
        self.assertGreater(_strict_wire_bytes(payload_3slot), 20_000)
        capped = wire_budget.trim_to_wire_budget(payload_3slot, max_bytes=wire_budget.WIRE_ENVELOPE_CAP_BYTES)
        self.assertLessEqual(_strict_wire_bytes(capped), wire_budget.WIRE_ENVELOPE_CAP_BYTES)
        sizes = [len(r["blocks"][0]["text"].encode("utf-8")) for r in capped["results"]]
        for idx, sz in enumerate(sizes):
            self.assertGreaterEqual(sz, 2000, f"Task {idx} under-allocated: {sz} B (all={sizes})")

        # Part B: Mixed-mode 3-slot (Task 0 answer 6KB, Task 1 outline 150 items ~9KB, Task 2 answer 5KB)
        # Previously Phase 3 ran before dropping excess items, crushing Task 0 & Task 2 blocks to ""!
        mixed_3slot = {
            "session_id": "SES-mixed3",
            "status": "ok",
            "mode": "tasks",
            "wave": "4",
            "tier": "L",
            "task_count": 3,
            "ok_count": 3,
            "results": [
                {
                    "mode": "answer", "file": "gpu_a.py", "coverage": "complete",
                    "blocks": [{"file": "gpu_a.py", "lines": "L1-L90", "text": "\n".join(f"{i}: GPU_A_{i} = '" + ("X" * 55) + "'" for i in range(1, 90))}],
                },
                {
                    "mode": "outline", "file": "big_outline.py", "coverage": "complete",
                    "items": [f"big_outline.py#L{i*5}-L{i*5+4}: def outline_symbol_{i:03d}(param_alpha: int) -> str" for i in range(150)],
                },
                {
                    "mode": "answer", "file": "gpu_b.py", "coverage": "complete",
                    "blocks": [{"file": "gpu_b.py", "lines": "L1-L75", "text": "\n".join(f"{i}: GPU_B_{i} = '" + ("Y" * 55) + "'" for i in range(1, 75))}],
                },
            ],
        }
        capped_mixed = wire_budget.trim_to_wire_budget(mixed_3slot, max_bytes=wire_budget.WIRE_ENVELOPE_CAP_BYTES)
        self.assertLessEqual(_strict_wire_bytes(capped_mixed), wire_budget.WIRE_ENVELOPE_CAP_BYTES)
        self.assertGreaterEqual(len(capped_mixed["results"][0]["blocks"][0]["text"]), 1500, "Task 0 GPU block crushed by sibling outline!")
        self.assertGreaterEqual(len(capped_mixed["results"][1]["items"]), 1, "Task 1 outline starved!")
        self.assertGreaterEqual(len(capped_mixed["results"][2]["blocks"][0]["text"]), 1500, "Task 2 GPU block crushed by sibling outline!")

        # Part C: Phase-5 high-cardinality fairness — Task 2 has 60 distinct files, Tasks 0 & 1 have 1 file each.
        # Phase 5 MUST evict from Task 2 first and NEVER starve Task 0 or Task 1 to empty!
        burst_t2 = {
            "session_id": "SES-burstt2",
            "status": "ok",
            "mode": "tasks",
            "wave": "4",
            "tier": "L",
            "task_count": 3,
            "ok_count": 3,
            "results": [
                {"mode": "answer", "file": "small_0.py", "blocks": [{"file": "small_0.py", "lines": "L1-L5", "text": "1: KEEP_TASK_0 = True"}]},
                {"mode": "answer", "file": "small_1.py", "blocks": [{"file": "small_1.py", "lines": "L1-L5", "text": "1: KEEP_TASK_1 = True"}]},
                {
                    "mode": "answer",
                    "files": [f"pkg/mod_{i:02d}.py" for i in range(60)],
                    "blocks": [
                        {"file": f"pkg/mod_{i:02d}.py", "lines": "L1-L10", "labels": [f"sym_{i:02d}"], "text": f"1: MOD_{i:02d} = '" + ("Z" * 180) + "'"}
                        for i in range(60)
                    ],
                },
            ],
        }
        capped_burst = wire_budget.trim_to_wire_budget(burst_t2, max_bytes=wire_budget.WIRE_ENVELOPE_CAP_BYTES)
        self.assertLessEqual(_strict_wire_bytes(capped_burst), wire_budget.WIRE_ENVELOPE_CAP_BYTES)
        self.assertEqual(len(capped_burst["results"][0]["blocks"]), 1, "Task 0 was unfairly evicted before Task 2 burst!")
        self.assertEqual(len(capped_burst["results"][1]["blocks"]), 1, "Task 1 was unfairly evicted before Task 2 burst!")
        self.assertGreaterEqual(len(capped_burst["results"][2]["blocks"]), 1)
        t2_kept = {b["file"] for b in capped_burst["results"][2]["blocks"]}
        t2_unrep = set(capped_burst["results"][2].get("unrepresented_files") or [])
        self.assertEqual(t2_kept | t2_unrep, {f"pkg/mod_{i:02d}.py" for i in range(60)})
        self.assertEqual(t2_kept & t2_unrep, set())

    # ------------------------------------------------------------------
    # 2. Adversarial Multi-Byte UTF-8 & Surrogate Boundary Cut
    # ------------------------------------------------------------------
    def test_2_multibyte_utf8_and_lone_surrogate_boundary_cut(self) -> None:
        """4-byte emoji + 3-byte CJK right across 8,800 B + lone UTF-16 surrogates round-trip cleanly with 0 UnicodeEncodeError."""
        # Sweep boundary lengths right across 8,800 B with 4B emoji (\U0001f525) & 3B CJK (\u4e2d)
        sur_lo, sur_hi, sur_mid = chr(0xD800), chr(0xDFFF), chr(0xD83D)
        for rep_count in (1240, 1245, 1250, 1260, 1600):
            mixed_utf8 = ("\U0001f525\u4e2d" * rep_count) + sur_lo + ("\U0001f525\u4e2d" * 10)
            payload = {
                "session_id": "SES-utf8edge",
                "status": "ok",
                "mode": "answer",
                "wave": "4",
                "tier": "L",
                "coverage": "complete",
                "summary": f"Edge \U0001f525 \u4e2d {sur_lo} summary",
                "file": "utf8_edge.py",
                "blocks": [
                    {"file": "utf8_edge.py", "lines": "L1-L1", "labels": ["\U0001f525" + sur_lo], "text": mixed_utf8},
                ],
            }
            capped = wire_budget.trim_to_wire_budget(payload, max_bytes=wire_budget.WIRE_ENVELOPE_CAP_BYTES)
            wire_str = json.dumps(capped, separators=(",", ":"), ensure_ascii=False)
            wire_bytes = wire_str.encode("utf-8", errors="strict")
            self.assertLessEqual(len(wire_bytes), wire_budget.WIRE_ENVELOPE_CAP_BYTES)
            self.assertEqual(wire_budget.serialized_utf8_bytes(capped), len(wire_bytes))
            self.assertEqual(json.loads(wire_str), capped)

        # Under-budget payload containing lone surrogates (U+D800, U+DFFF, unpaired U+D83D)
        # MUST be sanitized so strict UTF-8 encoding never fails, WITHOUT falsely setting wire_capped!
        small_surrogate = {
            "session_id": "SES-smallsur",
            "status": "ok",
            "mode": "answer",
            "wave": "4",
            "tier": "L",
            "file": "bad_utf16.py",
            "blocks": [{"file": "bad_utf16.py", "lines": "L1-L2", "text": f"1: bad = '{sur_lo}{sur_mid}{sur_hi}'\n2: ok = '\U0001f525\u4e2d'"}],
        }
        cleaned = wire_budget.trim_to_wire_budget(small_surrogate, max_bytes=wire_budget.WIRE_ENVELOPE_CAP_BYTES)
        self.assertNotIn("wire_capped", cleaned)
        raw_small = json.dumps(cleaned, separators=(",", ":"), ensure_ascii=False)
        raw_small.encode("utf-8", errors="strict")
        self.assertEqual(json.loads(raw_small), cleaned)
        self.assertIn("\U0001f525\u4e2d", cleaned["blocks"][0]["text"])
        self.assertNotIn(sur_lo, cleaned["blocks"][0]["text"])

        # measure_slim_wire_bytes and truncate_text_to_json_budget MUST also handle lone surrogates cleanly
        self.assertGreater(wire_budget.measure_slim_wire_bytes(small_surrogate), 130)
        trunc = wire_budget.truncate_text_to_json_budget(("\U0001f525\u4e2d" + sur_lo) * 500, 128)
        self.assertLessEqual(wire_budget.json_str_bytes(trunc), 128)
        json.dumps(trunc, ensure_ascii=False).encode("utf-8", errors="strict")

        # End-to-end JSON-RPC tools/call with lone surrogate + 4B emoji > 8,800 B
        with mock.patch.object(mcp_stdio, "run_read", return_value={
            "status": "ok", "mode": "answer", "wave": "4", "tier": "L", "file": "sur.py",
            "blocks": [{"file": "sur.py", "lines": "L1-L1", "text": (("\U0001f525\u4e2d" + sur_lo) * 1500)}],
        }), mock.patch.object(mcp_stdio, "is_session_gpu_allowed", return_value=True):
            rpc = mcp_stdio.handle_jsonrpc_message({
                "jsonrpc": "2.0", "id": 99, "method": "tools/call",
                "params": {"name": "apprentice_read", "arguments": {"files": ["sur.py"], "task": "check"}},
            })
        assert rpc is not None
        text_out = rpc["result"]["content"][0]["text"]
        enc = text_out.encode("utf-8", errors="strict")
        self.assertLessEqual(len(enc), wire_budget.WIRE_ENVELOPE_CAP_BYTES)
        self.assertIsInstance(json.loads(text_out), dict)

    # ------------------------------------------------------------------
    # 3. Hostile `hook.py` `_is_spilled_mcp_tool_output` DoS & Spoof Torture
    # ------------------------------------------------------------------
    def test_3_hook_spilled_mcp_dos_fifo_ndjson_and_symlink_torture(self) -> None:
        """Deep brace DoS, FIFO hang trap, fake-brace NDJSON+Traceback, and /etc/passwd symlink all fail closed."""
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            steps = base / ".system_generated" / "steps"
            steps.mkdir(parents=True, exist_ok=True)

            # (a) 2,000+ deep nested braces: unpadded (head guard), padded past 512 B (json.loads RecursionError),
            #     and >256 KB variant -> ZERO RecursionError, ZERO hangs!
            deep_2k_unclosed = steps / "101" / "output.txt"
            deep_2k_unclosed.parent.mkdir(parents=True, exist_ok=True)
            deep_2k_unclosed.write_text('{"a":' * 2000 + "1" + "}" * 2000, encoding="utf-8")
            t0 = time.perf_counter()
            self.assertFalse(hook._is_spilled_mcp_tool_output(str(deep_2k_unclosed)))
            self.assertLess(time.perf_counter() - t0, 0.1)

            deep_2k_padded = steps / "101b" / "output.txt"
            deep_2k_padded.parent.mkdir(parents=True, exist_ok=True)
            deep_2k_padded.write_text(
                '{"pad":"' + ("X" * 600) + '","nest":' + ('{"a":' * 2000) + "1" + ("}" * 2000) + "}",
                encoding="utf-8",
            )
            self.assertGreater(deep_2k_padded.stat().st_size, hook.STEP_OUTPUT_SIEVE_BYTES)
            t0 = time.perf_counter()
            self.assertFalse(hook._is_spilled_mcp_tool_output(str(deep_2k_padded)))
            self.assertFalse(hook._is_exempt_read(str(deep_2k_padded)))
            self.assertLess(time.perf_counter() - t0, 0.1)

            deep_huge = steps / "102" / "output.txt"
            deep_huge.parent.mkdir(parents=True, exist_ok=True)
            deep_huge.write_text('{"a":' * 200 + '"' + ("X" * 270_000) + '"' + "}" * 200, encoding="utf-8")
            self.assertGreater(deep_huge.stat().st_size, 262_144)
            self.assertFalse(hook._is_spilled_mcp_tool_output(str(deep_huge)))
            self.assertFalse(hook._is_exempt_read(str(deep_huge)))

            # (b) Named FIFO pipe `output.txt` (st_size == 0) -> O_NONBLOCK + S_ISREG prevents hang & denies exempt!
            if hasattr(os, "mkfifo"):
                fifo_out = steps / "103" / "output.txt"
                fifo_out.parent.mkdir(parents=True, exist_ok=True)
                os.mkfifo(str(fifo_out))
                self.assertEqual(os.lstat(str(fifo_out)).st_size, 0)
                t0 = time.perf_counter()
                self.assertFalse(hook._is_spilled_mcp_tool_output(str(fifo_out)))
                self.assertFalse(hook._is_exempt_read(str(fifo_out)))
                self.assertFalse(hook._is_exempt_read(str(fifo_out), file_size=0))
                self.assertFalse(hook._is_exempt_read(str(fifo_out), file_size=50_000))
                self.assertLess(time.perf_counter() - t0, 0.15, "FIFO probe blocked!")

            # (c) Fake-brace NDJSON + Traceback log (both ~20 KB and >270 KB with fake JSON tail!)
            tb_body = (
                '{"level":"info"}\n'
                "Traceback (most recent call last):\n"
                '  File "apprentice/core.py", line 42, in run_read\n'
                "    raise RuntimeError('boom')\n"
            )
            fake_small = steps / "104" / "output.txt"
            fake_small.parent.mkdir(parents=True, exist_ok=True)
            fake_small.write_text(tb_body + ("ERROR: stack frame detail padding\n" * 600), encoding="utf-8")
            self.assertFalse(hook._is_spilled_mcp_tool_output(str(fake_small)))
            self.assertFalse(hook._is_exempt_read(str(fake_small)))

            fake_huge_bookend = steps / "105" / "output.txt"
            fake_huge_bookend.parent.mkdir(parents=True, exist_ok=True)
            fake_huge_bookend.write_text(
                tb_body + ("ERROR: huge log body padding line 0123456789\n" * 6500) + '{"done":true}\n',
                encoding="utf-8",
            )
            self.assertGreater(fake_huge_bookend.stat().st_size, 262_144)
            self.assertFalse(hook._is_spilled_mcp_tool_output(str(fake_huge_bookend)))
            self.assertFalse(hook._is_exempt_read(str(fake_huge_bookend)))

            # (d) Symlink `output.txt -> system target` (POSIX passwd if present, plus decoy secret file & valid spill)
            sys_target = Path("/etc/passwd")
            if sys_target.exists():
                sym_passwd = steps / "106" / "output.txt"
                sym_passwd.parent.mkdir(parents=True, exist_ok=True)
                os.symlink(str(sys_target), str(sym_passwd))
                self.assertFalse(hook._is_spilled_mcp_tool_output(str(sym_passwd)))
                self.assertFalse(hook._is_exempt_read(str(sym_passwd)))

            broken_sym = steps / "107" / "output.txt"
            broken_sym.parent.mkdir(parents=True, exist_ok=True)
            os.symlink(str(base / "nonexistent_target.txt"), str(broken_sym))
            self.assertFalse(hook._is_spilled_mcp_tool_output(str(broken_sym)))
            self.assertFalse(hook._is_exempt_read(str(broken_sym)))

            # (e) Genuine spilled Apprentice MCP JSON (>12 KB) MUST be exempted!
            genuine = steps / "108" / "output.txt"
            genuine.parent.mkdir(parents=True, exist_ok=True)
            genuine.write_text(
                json.dumps(
                    {
                        "session_id": "SES-p3genuine",
                        "status": "ok",
                        "mode": "tasks",
                        "blocks": [{"file": f"m{i}.py", "text": "V" * 160} for i in range(95)],
                    },
                    separators=(",", ":"),
                ),
                encoding="utf-8",
            )
            self.assertGreater(genuine.stat().st_size, hook.STEP_OUTPUT_SIEVE_BYTES)
            self.assertTrue(hook._is_spilled_mcp_tool_output(str(genuine)))
            self.assertTrue(hook._is_exempt_read(str(genuine)))

    # ------------------------------------------------------------------
    # 4. 12-File Wide-Read Per-File Floor & Adversarial Metadata Bloat
    # ------------------------------------------------------------------
    def test_4_twelve_file_wide_read_and_adversarial_metadata_bloat(self) -> None:
        """12 files + oversized warnings/summary/ready_jobs stays <=8,800 B with ALL 12 files represented."""
        # Part A: Direct 12-file payload with ~28 KB blocks + ~12 KB adversarial metadata bloat
        all_12 = [f"pkg/mod_{i:02d}.py" for i in range(1, 13)]
        bloated_12 = {
            "session_id": "SES-wide12",
            "status": "ok",
            "mode": "answer",
            "wave": "4",
            "tier": "L",
            "coverage": "complete",
            "summary": "Adversarial bloated summary: " + ("SUMMARY_NOISE " * 220),
            "warning": "Single oversized warning string: " + ("WARN_SINGLE " * 180),
            "warnings": [f"Warning #{i:02d}: " + ("VERBOSE_WARNING_BLOAT " * 16) for i in range(20)],
            "ready_jobs": [
                {"job_id": f"SPR-{i:08x}", "kind": "review", "status": "done", "note": "READY_BLOAT_" * 25}
                for i in range(10)
            ],
            "files": list(all_12),
            "blocks": [
                {
                    "file": fn,
                    "lines": "L1-L40",
                    "labels": [f"fn_{idx:02d}"],
                    "text": "\n".join(f"{ln}: VAR_{idx:02d}_{ln:02d} = '" + ("P" * 44) + "'" for ln in range(1, 41)),
                }
                for idx, fn in enumerate(all_12, start=1)
            ],
        }
        self.assertGreater(_strict_wire_bytes(bloated_12), 35_000)

        capped_12 = wire_budget.trim_to_wire_budget(bloated_12, max_bytes=wire_budget.WIRE_ENVELOPE_CAP_BYTES)
        self.assertLessEqual(_strict_wire_bytes(capped_12), wire_budget.WIRE_ENVELOPE_CAP_BYTES)
        self.assertTrue(capped_12.get("wire_capped"))
        rep_12 = {b["file"] for b in capped_12.get("blocks", [])}
        self.assertEqual(rep_12, set(all_12), "Oversized metadata starved 12-file floors!")
        self.assertFalse(capped_12.get("unrepresented_files"))

        # Part B: End-to-end 12-file dispatch_tool_call with bulky ready_jobs
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fnames = [f"svc_{i:02d}.py" for i in range(1, 13)]
            for idx, fn in enumerate(fnames, start=1):
                lines = [f"def service_entry_{idx:02d}(x: int) -> int:"] + [
                    f"    s_{idx:02d}_{j:02d} = x + {j}  # svc_{idx:02d} wide padding line" for j in range(1, 55)
                ] + [f"    return x + {idx}"]
                (root / fn).write_text("\n".join(lines), encoding="utf-8")

            def _fake_chat(prof, *, system_prompt, user_prompt, max_tokens, deep, temperature, timeout_s, workers, response_format):
                items = [
                    {"file": fn, "start_line": 1, "end_line": 45, "quote": f"def service_entry_{idx:02d}(x: int) -> int:", "finding": f"svc {idx}"}
                    for idx, fn in enumerate(fnames, start=1)
                ]
                return {
                    "content": json.dumps({"items": items}),
                    "elapsed_s": 0.05, "prompt_tokens": 900, "completion_tokens": 300, "context_truncated_by_server": False,
                }

            bulky_ready = [{"job_id": f"SPR-{i:08x}", "kind": "read", "status": "done", "detail": "D" * 240} for i in range(8)]
            with mock.patch.object(core, "discover_backend", return_value=_dualgpu_tier_l_prof()), \
                 mock.patch.object(core, "chat_completion", side_effect=_fake_chat), \
                 mock.patch.object(mcp_stdio, "is_session_gpu_allowed", return_value=True), \
                 mock.patch.object(mcp_stdio.get_sprint_manager(), "pop_ready_notifications", return_value=bulky_ready):
                res_12 = mcp_stdio.dispatch_tool_call("apprentice_read", {
                    "repo": str(root), "mode": "answer", "files": fnames,
                    "task": "Inspect all 12 service_entry handlers",
                })
            self.assertEqual(res_12["status"], "ok")
            self.assertLessEqual(_strict_wire_bytes(res_12), wire_budget.effective_wire_cap_bytes(res_12))
            self.assertEqual(wire_budget.effective_wire_cap_bytes(res_12), wire_budget.WIRE_ENVELOPE_MAX_CAP_BYTES)
            self.assertEqual({b["file"] for b in res_12.get("blocks", [])}, set(fnames))
            self.assertFalse(res_12.get("unrepresented_files"))

        # Part C: Impossible 80-file cardinality + hostile metadata -> <=8,800 B & accurate fail-closed unrepresented_files
        all_80 = [f"deep/pkg/file_{i:03d}.py" for i in range(80)]
        extreme_80 = {
            "session_id": "SES-card80",
            "status": "ok",
            "mode": "answer",
            "wave": "4",
            "tier": "L",
            "coverage": "complete",
            "summary": "S" * 2500,
            "warnings": ["W" * 500 for _ in range(15)],
            "ready_jobs": [{"job_id": f"SPR-{i:08x}", "note": "R" * 300} for i in range(10)],
            "files": list(all_80),
            "blocks": [
                {"file": fn, "lines": "L1-L8", "labels": [f"lbl_{i}"], "text": f"1: ROW_{i} = '" + ("Q" * 200) + "'"}
                for i, fn in enumerate(all_80)
            ],
        }
        capped_80 = wire_budget.trim_to_wire_budget(extreme_80, max_bytes=8800)
        self.assertLessEqual(_strict_wire_bytes(capped_80), 8800)
        kept_80 = {b["file"] for b in capped_80.get("blocks", [])}
        unrep_80 = set(capped_80.get("unrepresented_files") or [])
        self.assertEqual(kept_80 | unrep_80, set(all_80))
        self.assertEqual(kept_80 & unrep_80, set())
        self.assertTrue(unrep_80)
        self.assertIn("unrepresented_files", capped_80.get("partial_reasons") or [])

    # ------------------------------------------------------------------
    # 5. Performance (< 15 ms on dense 50 KB) & Phase-2 C03 Continuity Guard
    # ------------------------------------------------------------------
    def test_5a_performance_dense_50kb_under_15ms(self) -> None:
        """trim_to_wire_budget on dense 50 KB payloads (multiline, single-line UTF-8, 200-item) finishes < 15 ms."""
        payloads = {
            "dense_50kb_multiline": {
                "session_id": "SES-perf1", "status": "ok", "mode": "answer", "wave": "4", "tier": "L",
                "file": "dense.py",
                "blocks": [{
                    "file": "dense.py", "lines": "L1-L1000",
                    "text": "\n".join(f"{i:04d}: payload_var_{i:04d} = 'dense_ascii_block_{i:04d}_padding'" for i in range(1, 1001)),
                }],
            },
            "dense_50kb_singleline_utf8": {
                "session_id": "SES-perf2", "status": "ok", "mode": "answer", "wave": "4", "tier": "L",
                "file": "emoji_dense.md",
                "blocks": [{
                    "file": "emoji_dense.md", "lines": "L1-L1",
                    "text": ("1: " + "\U0001f525\u4e2d\"\\" * 5800),
                }],
            },
            "dense_50kb_200_items": {
                "session_id": "SES-perf3", "status": "ok", "mode": "outline", "wave": "4", "tier": "L",
                "items": [f"pkg/mod_{i:03d}.py#L1-L40: " + ("sym_name_" * 25) for i in range(200)],
            },
        }
        for label, pl in payloads.items():
            self.assertGreaterEqual(_strict_wire_bytes(pl), 50_000, f"{label} must be >= 50 KB")
            # Warmup once, then measure median of 5 runs
            warm = wire_budget.trim_to_wire_budget(pl, max_bytes=wire_budget.WIRE_ENVELOPE_CAP_BYTES)
            self.assertLessEqual(_strict_wire_bytes(warm), wire_budget.WIRE_ENVELOPE_CAP_BYTES)
            samples_ms: list[float] = []
            for _ in range(5):
                t0 = time.perf_counter()
                out = wire_budget.trim_to_wire_budget(pl, max_bytes=wire_budget.WIRE_ENVELOPE_CAP_BYTES)
                samples_ms.append((time.perf_counter() - t0) * 1000.0)
                self.assertLessEqual(_strict_wire_bytes(out), wire_budget.WIRE_ENVELOPE_CAP_BYTES)
            med_ms = statistics.median(samples_ms)
            self.assertLess(med_ms, 15.0, f"{label} took {med_ms:.2f} ms (samples={samples_ms}) >= 15 ms!")

    def test_5b_phase2_c03_fastpath_zero_heavy_imports_continuity(self) -> None:
        """Phase-2 C03 fast paths (PreToolUse, SessionStart, warm PreInvocation) STILL leak 0 heavy imports."""
        cache_dir = Path(self._cache_td.name)
        env = {**os.environ, "APPRENTICE_CACHE_DIR": str(cache_dir), "APPRENTICE_WAVE_OVERRIDE": "4"}
        audit_code = (
            "import json, sys; "
            "from apprentice.hook_fastpath import run_hook_cli_fast; "
            "run_hook_cli_fast(); "
            "leaked = sorted(m for m in %r if m in sys.modules); "
            "sys.stderr.write(json.dumps({'leaked': leaked}) + '\\n')"
            % (list(_FORBIDDEN_HEAVY_MODULES),)
        )

        # Prime warm mid-turn state + backend probe cache for PreInvocation no-op check
        now_ts = time.time()
        tr_file = cache_dir / "tr_p3.jsonl"
        tr_file.write_text('{"type":"USER_INPUT"}\n', encoding="utf-8")
        tr_sz = tr_file.stat().st_size
        hook_cache.save_backend_probe_cache(
            cache_dir=cache_dir, api_url=None, now=now_ts, prof=_dualgpu_tier_l_prof(),
        )
        state_dir = cache_dir / "hook_state"
        state_dir.mkdir(parents=True, exist_ok=True)
        (state_dir / "p3_warm_conv.json").write_text(
            json.dumps({
                "enabled": True, "gpu_enabled": True, "pending_notice": False, "pending_compaction": False,
                "state": "ONLINE_READY", "host_tier": "mid_deep", "host_model": "gemini-4-neon-xhigh",
                "model_id": "qwen4-35b-a3b-dualgpu", "tier": "L", "ctx": 262144, "slots": 3,
                "vram_regime": "full_vram", "transcript_offset": tr_sz,
                "last_notified_at": now_ts, "last_notified_step": 10,
                "invocations_since_notice": 1, "invocations_since_nudge": 2,
                "missed_reads": 0, "missed_tests": 0, "unreviewed_code_files": [],
                "session_ids": [], "control_updated_at": now_ts,
            }),
            encoding="utf-8",
        )

        cases = [
            ("PreToolUse", {"hookEventName": "PreToolUse", "toolCall": {"name": "read_file", "args": {"Path": "a.py"}}}),
            ("SessionStart", {"hookEventName": "SessionStart", "conversationId": "p3_ss_conv"}),
            (
                "PreInvocation_warm",
                {
                    "hookEventName": "PreInvocation",
                    "conversationId": "p3_warm_conv",
                    "transcriptPath": str(tr_file),
                    "initialNumSteps": 12,
                    "modelName": "gemini-4-neon-xhigh",
                },
            ),
        ]
        for label, payload in cases:
            proc = subprocess.run(
                [sys.executable, "-c", audit_code],
                input=json.dumps(payload),
                text=True,
                capture_output=True,
                cwd=str(REPO_ROOT),
                env=env,
                timeout=10,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"{label} failed: {proc.stderr}")
            err_lines = [ln for ln in proc.stderr.splitlines() if ln.strip()]
            self.assertTrue(err_lines, f"{label} missing audit stderr")
            audit = json.loads(err_lines[-1])
            self.assertEqual(audit["leaked"], [], f"{label} leaked heavy modules: {audit['leaked']}")


if __name__ == "__main__":
    unittest.main()
