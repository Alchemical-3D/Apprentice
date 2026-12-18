"""Stage-2 adversarial hardening & reusability test suite for Track C04.

Covers:
- 8-file asymmetric multi-file read (file #1 = 25 KB, files #2..#8 = 300 B) -> all 8 floors preserved & <= cap
- Pathological JSON-escaping strings (\", \\u0000, backslashes, surrogate-adjacent 4-byte emoji) with 2x-6x expansion
- LL-32 honesty: genuinely absent file remains in unrepresented_files (never fabricated)
- hook.py _is_spilled_mcp_tool_output & _is_exempt_read red-team: FIFO, symlinks, 5 fake-brace/NDJSON log variants
- Stage-3 reusable wire trimmer: mode='map' (C10), apprentice_review single & compound (C05), C08a items, extra_trimmers hook
"""
from __future__ import annotations

import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from apprentice import core, grounding, hook, mcp_stdio
from apprentice.backends import ModelProfile


def _mock_prof(tier: str = "L") -> ModelProfile:
    return ModelProfile(
        backend="llamacpp",
        api_url="http://127.0.0.1:8080/v1",
        state="ONLINE_READY",
        model_id="qwen4-35b-a3b-ud-iq4-xs",
        context_length=65536,
        tier=tier,
        is_thinking_model=True,
        pp_tok_s=1230.0,
        tg_tok_s=95.0,
        max_slots=2,
        allow_deep=True,
        effective_slots=2,
        bytes_per_token=3.1,
    )


from tests._test_compat import wire_bytes as _wire_bytes


class TestS2C04HardeningAndReusability(unittest.TestCase):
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

    def test_eight_file_asymmetric_25kb_vs_300b_all_floors_preserved(self) -> None:
        """8-file read: file #1 is 25 KB and files #2..#8 are 300 B each -> ALL 8 retain >=1 block, <= cap."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # File #1: ~25 KB Python file
            mega_lines = ["def mega_entrypoint(ctx: dict) -> dict:"] + [
                f"    mega_row_{i:03d} = ctx.get('mega_key_{i:03d}', '{'X' * 42}')" for i in range(1, 360)
            ] + ["    return ctx"]
            mega_text = "\n".join(mega_lines)
            self.assertGreaterEqual(len(mega_text.encode("utf-8")), 25_000)
            (root / "mega_01.py").write_text(mega_text, encoding="utf-8")

            leaf_names: list[str] = []
            for idx in range(2, 9):
                fn = f"leaf_{idx:02d}.py"
                leaf_names.append(fn)
                body = "\n".join([
                    f"def leaf_handler_{idx:02d}(val: int) -> int:",
                    f"    marker = 'LEAF_MARKER_{idx:02d}_EXACT_PAYLOAD_KEEP'",
                    f"    step_a = val + {idx}  # compact 300B sibling module",
                    f"    step_b = step_a * 2  # must never be crowded out",
                    f"    step_c = len(marker) + step_b  # floor protected",
                    "    return step_c",
                ])
                self.assertGreaterEqual(len(body.encode("utf-8")), 240)
                self.assertLessEqual(len(body.encode("utf-8")), 380)
                (root / fn).write_text(body, encoding="utf-8")

            all_files = ["mega_01.py", *leaf_names]

            def _fake_chat(prof, *, system_prompt, user_prompt, max_tokens, deep, temperature, timeout_s, workers, response_format):
                items = [
                    {"file": "mega_01.py", "start_line": 1, "end_line": 120, "quote": "def mega_entrypoint(ctx: dict) -> dict:", "finding": "mega part 1"},
                    {"file": "mega_01.py", "start_line": 125, "end_line": 240, "quote": "mega_row_125 =", "finding": "mega part 2"},
                    {"file": "mega_01.py", "start_line": 245, "end_line": 359, "quote": "mega_row_245 =", "finding": "mega part 3"},
                ] + [
                    {"file": fn, "start_line": 1, "end_line": 6, "quote": f"LEAF_MARKER_{idx:02d}_EXACT_PAYLOAD_KEEP", "finding": f"leaf {idx}"}
                    for idx, fn in enumerate(leaf_names, start=2)
                ]
                return {
                    "content": json.dumps({"items": items}),
                    "elapsed_s": 0.05, "prompt_tokens": 900, "completion_tokens": 240, "context_truncated_by_server": False,
                }

            with mock.patch.object(core, "discover_backend", return_value=_mock_prof("L")), \
                 mock.patch.object(core, "chat_completion", side_effect=_fake_chat), \
                 mock.patch.object(mcp_stdio, "is_session_gpu_allowed", return_value=True):
                res = mcp_stdio.dispatch_tool_call("apprentice_read", {
                    "repo": str(root),
                    "mode": "answer",
                    "files": all_files,
                    "task": "Inspect mega_entrypoint and all leaf_handler markers",
                })

            self.assertEqual(res["status"], "ok")
            self.assertLessEqual(_wire_bytes(res), grounding.effective_wire_cap_bytes(res))
            self.assertEqual(grounding.effective_wire_cap_bytes(res), grounding.WIRE_ENVELOPE_MAX_CAP_BYTES)
            rep_files = {b.get("file") for b in res.get("blocks", [])}
            self.assertEqual(rep_files, set(all_files))
            self.assertFalse(res.get("unrepresented_files"))
            for idx, fn in enumerate(leaf_names, start=2):
                leaf_blocks = [b for b in res["blocks"] if b.get("file") == fn]
                self.assertTrue(leaf_blocks, f"Missing floor block for {fn}")
                self.assertIn(f"LEAF_MARKER_{idx:02d}_EXACT_PAYLOAD_KEEP", leaf_blocks[0]["text"])

        # Direct wire-trimmer stress with single 25 KB block + seven 300 B blocks across 7500/8200/8800 caps
        direct_payload = {
            "session_id": "SES-asym8",
            "status": "ok",
            "mode": "answer",
            "wave": "4",
            "tier": "L",
            "coverage": "complete",
            "files": ["mega_01.py"] + [f"leaf_{i:02d}.py" for i in range(2, 9)],
            "blocks": [
                {"file": "mega_01.py", "lines": "L1-L350", "labels": ["mega"], "text": "\n".join(f"{i}: MEGA_{i:03d} = '" + ("M" * 60) + "'" for i in range(1, 351))},
            ] + [
                {"file": f"leaf_{i:02d}.py", "lines": "L1-L5", "labels": [f"leaf_{i}"], "text": "\n".join(f"{j}: L_{i}_{j} = 'leaf_300b_content_{i}_{j:02d}_pad'" for j in range(1, 6))}
                for i in range(2, 9)
            ],
        }
        self.assertGreater(_wire_bytes(direct_payload), 27_000)
        for cap in (7500, 8200, 8800):
            capped = grounding.trim_to_wire_budget(direct_payload, max_bytes=cap)
            self.assertLessEqual(_wire_bytes(capped), cap)
            self.assertEqual({b["file"] for b in capped["blocks"]}, set(direct_payload["files"]))
            # All 7 small leaf files must remain completely untruncated (water-filling trims only the 25 KB giant!)
            for b in capped["blocks"]:
                if b["file"].startswith("leaf_"):
                    self.assertFalse(b.get("truncated"), f"Small leaf {b['file']} should stay untruncated at cap={cap}")

    def test_pathological_json_escaping_2x_to_6x_expansion_byte_accurate(self) -> None:
        """Pathological \\\", \\u0000, backslashes, surrogate-adjacent 4B emoji -> byte-accurate <= cap & valid JSON."""
        # 6x expansion: NUL & control chars (\x00 -> \u0000 = 6 bytes per 1 char)
        nul_line = "\x00\x01\x02\x07\x0b\x0e\x1f" * 600
        self.assertGreaterEqual(grounding.json_str_bytes(nul_line) / len(nul_line), 5.5)
        # 2x expansion: quotes & backslashes
        esc_line = ('"\\"\t\r' * 2200)
        self.assertGreaterEqual(grounding.json_str_bytes(esc_line) / len(esc_line), 2.0)
        # Surrogate-adjacent BMP & 4-byte SMP emoji (U+D7FF, U+E000, U+10000, U+1F680, U+10FFFF)
        surrogate_adj = ("\ud7ff\ue000\U00010000\U0001f680\U0001f9e0\U0010ffff\"\\\x00" * 600)
        self.assertGreaterEqual(grounding.json_str_bytes(surrogate_adj) / len(surrogate_adj), 3.0)

        payload = {
            "session_id": "SES-pathesctest",
            "status": "ok",
            "mode": "answer",
            "wave": "4",
            "tier": "L",
            "coverage": "complete",
            "files": ["nul_6x.bin.txt", "quotes_2x.py", "emoji_smp.md"],
            "blocks": [
                {"file": "nul_6x.bin.txt", "lines": "L1-L1", "labels": ["nul6x"], "text": nul_line},
                {"file": "quotes_2x.py", "lines": "L1-L1", "labels": ["esc2x"], "text": esc_line},
                {"file": "emoji_smp.md", "lines": "L1-L1", "labels": ["smp🚀"], "text": surrogate_adj},
            ],
        }
        self.assertGreater(_wire_bytes(payload), 40_000)

        for cap in (7500, 8200, 8800):
            capped = grounding.trim_to_wire_budget(payload, max_bytes=cap)
            raw_bytes = json.dumps(capped, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
            self.assertLessEqual(len(raw_bytes), cap)
            # Strict UTF-8 decode + JSON round-trip must succeed with zero broken codepoints
            parsed = json.loads(raw_bytes.decode("utf-8", errors="strict"))
            self.assertTrue(parsed.get("wire_capped"))
            self.assertEqual({b["file"] for b in parsed["blocks"]}, {"nul_6x.bin.txt", "quotes_2x.py", "emoji_smp.md"})
            for b in parsed["blocks"]:
                b["text"].encode("utf-8", errors="strict")

        # Direct boundary tests on truncate_text_to_json_budget
        sample = '\x00\\"🚀\ud7ff\ue000\U0010ffff' * 20
        for limit in (0, 2, 5, 12, 24, 31, 64, 128, 255):
            out_s = grounding.truncate_text_to_json_budget(sample, limit)
            if limit >= 2:
                self.assertLessEqual(grounding.json_str_bytes(out_s), limit, f"Exceeded limit={limit}")
            json.loads(json.dumps(out_s, ensure_ascii=False).encode("utf-8").decode("utf-8", errors="strict"))

    def test_ll32_honesty_absent_file_still_unrepresented_under_8file_capping(self) -> None:
        """LL-32: Genuinely absent file in an 8-file capped read stays in unrepresented_files and is never fabricated."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "mega_01.py").write_text(
                "\n".join(["def mega_fn():"] + [f"    row_{i} = '{'A' * 55}'" for i in range(360)]),
                encoding="utf-8",
            )
            present_leaves = []
            for idx in range(2, 8):
                fn = f"mod_{idx:02d}.py"
                present_leaves.append(fn)
                (root / fn).write_text(f"TOKEN_{idx:02d} = 'PRESENT_{idx:02d}'\ndef fn_{idx:02d}():\n    return TOKEN_{idx:02d}\n", encoding="utf-8")
            (root / "genuinely_absent.md").write_text("unrelated recipes apples oranges pears\n" * 60, encoding="utf-8")

            def _fake_chat(prof, *, system_prompt, user_prompt, max_tokens, deep, temperature, timeout_s, workers, response_format):
                items = [
                    {"file": "mega_01.py", "start_line": 1, "end_line": 140, "quote": "def mega_fn():", "finding": "mega"},
                    {"file": "mega_01.py", "start_line": 180, "end_line": 320, "quote": "row_180 =", "finding": "mega 2"},
                ] + [
                    {"file": fn, "start_line": 1, "end_line": 3, "quote": f"TOKEN_{idx:02d}", "finding": f"mod {idx}"}
                    for idx, fn in enumerate(present_leaves, start=2)
                ]
                return {
                    "content": json.dumps({"items": items}),
                    "elapsed_s": 0.04, "prompt_tokens": 700, "completion_tokens": 200, "context_truncated_by_server": False,
                }

            with mock.patch.object(core, "discover_backend", return_value=_mock_prof("L")), \
                 mock.patch.object(core, "chat_completion", side_effect=_fake_chat), \
                 mock.patch.object(mcp_stdio, "is_session_gpu_allowed", return_value=True):
                res = mcp_stdio.dispatch_tool_call("apprentice_read", {
                    "repo": str(root),
                    "mode": "answer",
                    "files": ["mega_01.py", *present_leaves, "genuinely_absent.md"],
                    "task": "Find mega_fn and TOKEN_02..TOKEN_07",
                })

            self.assertLessEqual(_wire_bytes(res), grounding.effective_wire_cap_bytes(res))
            self.assertEqual(grounding.effective_wire_cap_bytes(res), grounding.WIRE_ENVELOPE_MAX_CAP_BYTES)
            rep_files = {b["file"] for b in res.get("blocks", [])}
            self.assertEqual(rep_files, {"mega_01.py", *present_leaves})
            self.assertNotIn("genuinely_absent.md", rep_files)
            self.assertEqual(res.get("unrepresented_files"), ["genuinely_absent.md"])
            self.assertEqual(res.get("coverage"), "partial")
            self.assertIn("unrepresented_files", res.get("partial_reasons") or [])

    def test_hook_spilled_mcp_red_team_fifo_symlink_fake_brace_and_ndjson(self) -> None:
        """Malicious FIFO, symlinks, and 100 KB fake-brace / NDJSON logs MUST NOT hang or falsely exempt."""
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            steps = base / ".system_generated" / "steps"
            steps.mkdir(parents=True, exist_ok=True)

            # 1) Malicious FIFO (must NEVER hang!)
            fifo_path = steps / "90" / "output.txt"
            fifo_path.parent.mkdir(parents=True, exist_ok=True)
            if hasattr(os, "mkfifo"):
                os.mkfifo(str(fifo_path))
                t0 = time.perf_counter()
                self.assertFalse(hook._is_spilled_mcp_tool_output(str(fifo_path)))
                self.assertFalse(hook._is_exempt_read(str(fifo_path)))
                self.assertFalse(hook._is_exempt_read(str(fifo_path), file_size=102_400))
                self.assertLess(time.perf_counter() - t0, 0.25, "FIFO probe hung!")

            # 2) Valid spilled JSON target + Malicious Symlink pointing to it
            valid_spill = steps / "91_real" / "output.txt"
            valid_spill.parent.mkdir(parents=True, exist_ok=True)
            valid_spill.write_text(
                json.dumps({"session_id": "SES-validspill", "status": "ok", "blocks": [{"file": "a.py", "text": "x" * 20_000}]}),
                encoding="utf-8",
            )
            self.assertTrue(hook._is_spilled_mcp_tool_output(str(valid_spill)))
            self.assertTrue(hook._is_exempt_read(str(valid_spill)))

            symlink_out = steps / "91" / "output.txt"
            symlink_out.parent.mkdir(parents=True, exist_ok=True)
            os.symlink(str(valid_spill), str(symlink_out))
            self.assertFalse(hook._is_spilled_mcp_tool_output(str(symlink_out)))
            self.assertFalse(hook._is_exempt_read(str(symlink_out)))

            # 3) Five distinct 100 KB fake-brace / non-JSON / NDJSON command logs (MUST NOT exempt!)
            pad_100k = "FAIL: test_regression line detail padding text 1234567890\n" * 1850
            malicious_logs = {
                "fake_brace_banner": "{ BUILD START 2026-12-12 }\n" + pad_100k + "{ BUILD END }\n",
                "fake_json_prefix_bad_tail": '{"step": "pytest", "mode": "verbose"}\n' + pad_100k,
                "fake_json_bookends_corrupt_mid": '{"step": "pytest"}\n' + pad_100k + '{"done": true}\n',
                "ndjson_command_log": "".join(
                    f'{{"ts": {i}, "level": "ERROR", "msg": "failure detail line padding {i:04d} abcdef"}}\n'
                    for i in range(1400)
                ),
                "fake_status_with_exit_code": '{"status": "ok"} Command exited with code 1\n' + pad_100k,
            }
            mal_paths: list[Path] = []
            for idx, (label, content) in enumerate(malicious_logs.items(), start=92):
                p = steps / str(idx) / "output.txt"
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(content, encoding="utf-8")
                self.assertGreaterEqual(p.stat().st_size, 95_000, f"{label} should be ~100 KB")
                self.assertFalse(hook._is_spilled_mcp_tool_output(str(p)), f"Falsely exempted {label}!")
                self.assertFalse(hook._is_exempt_read(str(p)), f"Falsely exempted _is_exempt_read for {label}!")
                mal_paths.append(p)

            # 4) Huge (>256 KB) valid JSON spill exercises fast O(1) path cleanly
            huge_spill = steps / "99" / "output.txt"
            huge_spill.parent.mkdir(parents=True, exist_ok=True)
            huge_spill.write_text(
                json.dumps({"session_id": "SES-huge", "status": "ok", "blob": "Z" * 280_000}),
                encoding="utf-8",
            )
            t0 = time.perf_counter()
            self.assertTrue(hook._is_spilled_mcp_tool_output(str(huge_spill)))
            self.assertTrue(hook._is_exempt_read(str(huge_spill)))
            self.assertLess(time.perf_counter() - t0, 0.1)

            # 5) End-to-end PreInvocation: reading 3 malicious fake-brace 100 KB logs MUST trigger [APPRENTICE NUDGE]!
            tr = base / "transcript.jsonl"
            tr.write_text(
                json.dumps({
                    "step_index": 5, "type": "PLANNER_RESPONSE", "model": "gemini-4-neon-xhigh",
                    "tool_calls": [
                        {"name": "read_file", "args": {"Path": str(mal_paths[0])}},
                        {"name": "read_file", "args": {"Path": str(mal_paths[2])}},
                        {"name": "read_file", "args": {"Path": str(mal_paths[3])}},
                    ],
                }) + "\n",
                encoding="utf-8",
            )
            conv_id = "c04_s2_redteam_conv"
            hook._save_state(conv_id, {
                "session_started_at": 1000.0, "last_reported_ts": 1000.0,
                "enabled": True, "gpu_enabled": True, "state": "ONLINE_READY",
                "model_id": "qwen4-35b-a3b-ud-iq4-xs", "tier": "L", "ctx": 65536, "slots": 2,
                "vram_regime": "full_vram", "pending_notice": False,
                "last_notified_at": 1000.0, "last_notified_step": 1,
                "invocations_since_notice": 1, "invocations_since_nudge": 20,
                "missed_reads": 0, "ignored_nudges": 0, "transcript_offset": 0,
            })
            with mock.patch.object(hook, "discover_backend", return_value=_mock_prof("L")):
                ev = hook.evaluate_hook_event(
                    {"hookEventName": "PreInvocation", "conversationId": conv_id, "transcriptPath": str(tr), "initialNumSteps": 6, "modelName": "gemini-4-neon-xhigh"},
                    now_override=1010.0,
                )
            self.assertIn("[APPRENTICE NUDGE]", json.dumps(ev))

    def test_stage3_reusable_trimmer_map_review_compound_c08a_and_extra_hook(self) -> None:
        """trim_to_wire_budget handles mode='map' (C10), apprentice_review (C05), C08a items, and extra_trimmers cleanly."""
        # 1) C10 mode='map' payload (~18 KB) -> preserves all 8 files, entrypoints, dependency_order, <= 7,800 B & <= 8,800 B
        map_files = [
            {
                "file": f"pkg/mod_{i}.py",
                "lines": 200 + i * 20,
                "symbols": [f"def sym_{i}_{j}(arg_a: int, arg_b: str = 'val') -> dict#L{j*10+1}-L{j*10+8}" for j in range(24)],
            }
            for i in range(8)
        ]
        map_edges = (
            [{"kind": "import", "src": f"pkg/mod_{i}.py", "dst": f"pkg/mod_{i-1}.py", "symbols": [f"sym_{i-1}_{k}" for k in range(8)]} for i in range(1, 8)]
            + [{"kind": "call", "src": f"pkg/mod_{i % 7 + 1}.py", "src_sym": f"sym_{i}", "line": 20 + i, "dst": "pkg/mod_0.py", "dst_sym": "sym_0_0"} for i in range(45)]
        )
        map_payload = {
            "session_id": "SES-maptest",
            "status": "ok",
            "mode": "map",
            "wave": "4",
            "tier": "L",
            "coverage": "complete",
            "files": map_files,
            "edges": map_edges,
            "entrypoints": ["pkg/mod_7.py"],
            "dependency_order": [f"pkg/mod_{i}.py" for i in range(8)],
            "synthesis": "Architectural summary: " + ("cross-module dependency note. " * 60),
        }
        self.assertGreater(_wire_bytes(map_payload), 15_000)
        for cap in (7800, 8800):
            capped_map = grounding.trim_to_wire_budget(map_payload, max_bytes=cap)
            self.assertLessEqual(_wire_bytes(capped_map), cap)
            self.assertTrue(capped_map.get("wire_capped"))
            self.assertEqual([f["file"] for f in capped_map["files"]], [f"pkg/mod_{i}.py" for i in range(8)])
            self.assertEqual(capped_map["entrypoints"], ["pkg/mod_7.py"])
            self.assertEqual(capped_map["dependency_order"], [f"pkg/mod_{i}.py" for i in range(8)])
            self.assertGreater(capped_map.get("omitted_blocks_count", 0), 0)

        # 2) C05 compound apprentice_review payload (~18 KB) -> preserves verdict/alerts/error findings & <= 8,800 B
        findings = (
            [{"file": "core.py", "line": 10 + i, "severity": "error", "issue": f"Critical race condition #{i}: " + ("detail " * 25), "quote": "x = shared[k]", "fix": "lock"} for i in range(3)]
            + [{"file": "hook.py", "line": 50 + i, "severity": "warn", "issue": f"Warning #{i}: " + ("verbose warning context " * 22), "quote": "os.open(p)", "fix": "check"} for i in range(6)]
            + [{"file": "util.py", "line": 90 + i, "severity": "info", "issue": f"Info style note #{i}: " + ("style rationale " * 22), "quote": "pass", "fix": "tidy"} for i in range(8)]
        )
        review_payload = {
            "status": "ok",
            "mode": "compound",
            "focus": "gpu+tests:tests/test_core.py+validators:ruff",
            "wave": "4",
            "tier": "L",
            "verdict": "failed",
            "all_passed": False,
            "failure_reasons": ["tests_failed", "gpu_error_findings"],
            "security_alerts": ["[REPO_VALIDATOR_BLOCKED] Ignored untrusted .apprentice.json"],
            "cpu_checks": {
                "ok": True,
                "git_diff": {
                    "changed_files": ["core.py", "hook.py"],
                    "preview": "\n".join(f"+diff_line_{i}: " + ("D" * 80) for i in range(50)),
                },
            },
            "tests": {
                "ok": False,
                "receipt": "FAIL (unittest): 2 failed",
                "traceback": "\n".join(f"  File 'core.py', line {i}: AssertionError detail " + ("T" * 60) for i in range(65)),
            },
            "validators": {
                "ok": False,
                "results": [
                    {"name": "ruff", "ok": False, "output_tail": "\n".join(f"core.py:{i}:1 E501 line too long " + ("V" * 40) for i in range(40))},
                ],
            },
            "gpu_review": {"status": "ok", "findings": findings, "skipped_files": [f"skip_{i}.md" for i in range(15)]},
            "compound_results": {
                "verdict": "failed",
                "sub_focuses": ["gpu", "tests", "validators"],
                "findings": [dict(f) for f in findings],
                "test_summary": "FAIL traceback summary " + ("S" * 500),
                "validator_summary": "ruff failed " + ("R" * 400),
                "gpu_summary": "3 errors, 6 warnings " + ("G" * 400),
            },
        }
        self.assertGreater(_wire_bytes(review_payload), 15_000)

        with mock.patch.object(mcp_stdio, "run_review", return_value=review_payload), \
             mock.patch.object(mcp_stdio, "is_session_gpu_allowed", return_value=True):
            capped_rev = mcp_stdio.dispatch_tool_call("apprentice_review", {"repo": ".", "focus": "gpu+tests:tests/test_core.py"})

        self.assertLessEqual(_wire_bytes(capped_rev), grounding.WIRE_ENVELOPE_CAP_BYTES)
        self.assertTrue(capped_rev.get("wire_capped"))
        self.assertEqual(capped_rev["verdict"], "failed")
        self.assertFalse(capped_rev["all_passed"])
        self.assertEqual(capped_rev["failure_reasons"], ["tests_failed", "gpu_error_findings"])
        self.assertEqual(capped_rev["security_alerts"], ["[REPO_VALIDATOR_BLOCKED] Ignored untrusted .apprentice.json"])
        # High-severity 'error' findings must survive before lower-severity 'info' findings!
        kept_sevs = [f.get("severity") for f in capped_rev["gpu_review"]["findings"]]
        self.assertGreaterEqual(kept_sevs.count("error"), 3)

        # Normal small review must NOT stamp wire_capped (0-overhead no-op fast path)
        small_rev = {"status": "ok", "wave": "4", "tier": "0-GPU", "all_passed": True, "cpu_checks": {"ok": True}}
        with mock.patch.object(mcp_stdio, "run_review", return_value=small_rev):
            out_small = mcp_stdio.dispatch_tool_call("apprentice_review", {"repo": "."})
        self.assertNotIn("wire_capped", out_small)

        # 3) C08a directory-outline items format ("pkg/f.py (120L, 4KB): sym1, sym2")
        c08a_payload = {
            "session_id": "SES-c08a",
            "status": "ok",
            "mode": "outline",
            "wave": "4",
            "tier": "0-GPU",
            "coverage": "complete",
            "expanded_files_count": 40,
            "items": [
                f"pkg/module_{i:02d}.py ({100 + i}L, 4KB): " + ", ".join(f"handle_symbol_{i:02d}_{k:02d}" for k in range(14))
                for i in range(40)
            ],
        }
        self.assertGreater(_wire_bytes(c08a_payload), 10_000)
        capped_c08a = grounding.trim_to_wire_budget(c08a_payload, max_bytes=7500)
        self.assertLessEqual(_wire_bytes(capped_c08a), 7500)
        self.assertTrue(capped_c08a.get("wire_capped"))

        # 4) Custom extra_trimmers extension hook
        custom_payload = {
            "session_id": "SES-hook",
            "status": "ok",
            "mode": "custom",
            "custom_rows": [{"id": i, "blob": "C" * 300} for i in range(40)],
        }
        def _custom_trimmer(obj: dict, cap_b: int) -> int:
            rows = obj.get("custom_rows")
            dropped = 0
            while isinstance(rows, list) and rows and grounding.serialized_utf8_bytes(obj) > cap_b:
                rows.pop()
                dropped += 1
            return dropped

        capped_custom = grounding.trim_to_wire_budget(custom_payload, max_bytes=4000, extra_trimmers=[_custom_trimmer])
        self.assertLessEqual(_wire_bytes(capped_custom), 4000)
        self.assertTrue(capped_custom.get("wire_capped"))
        self.assertGreater(capped_custom["omitted_blocks_count"], 20)


if __name__ == "__main__":
    unittest.main()
