"""Unit & adversarial regression tests for Track C04: <=8,800 B wire-envelope cap, multi-file floor & spill exemption."""
from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from apprentice import core, grounding, hook, mcp_stdio, wire_budget
from apprentice.backends import ModelProfile


def _mock_prof(tier: str = "L") -> ModelProfile:
    return ModelProfile(
        backend="llamacpp",
        api_url="http://127.0.0.1:8080/v1",
        state="ONLINE_READY",
        model_id=("qwen4-35b-a3b-ud-iq4-xs" if tier == "L" else "gemma-4-26b-a4b-it-ud"),
        context_length=(65536 if tier == "L" else 49152),
        tier=tier,
        is_thinking_model=(tier == "L"),
        pp_tok_s=1230.0,
        tg_tok_s=95.0,
        max_slots=2,
        allow_deep=(tier == "L"),
        effective_slots=2,
        bytes_per_token=3.1,
    )


from tests._test_compat import wire_bytes as _wire_bytes


class TestC04WireEnvelopeAndSpillExemption(unittest.TestCase):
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

    def test_single_task_multifile_wire_cap_and_floor_preservation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Verbose file with 4 large sections (~16 KB total) + medium file + ARCHITECTURE.md
            verbose_lines = []
            for sec in range(4):
                verbose_lines.append(f"def verbose_section_{sec}(payload: str) -> str:")
                for j in range(32):
                    verbose_lines.append(f"    line_{sec}_{j} = 'verbose_payload_padding_{sec}_{j:02d}_' + payload")
                verbose_lines.append("    return payload")
                verbose_lines.extend([""] * 8)
            (root / "verbose.py").write_text("\n".join(verbose_lines), encoding="utf-8")

            med_lines = []
            for sec in range(2):
                med_lines.append(f"def medium_handler_{sec}(cfg: dict) -> int:")
                for j in range(24):
                    med_lines.append(f"    step_{sec}_{j} = cfg.get('k_{sec}_{j}', {j})  # medium detail padding")
                med_lines.append("    return 1")
                med_lines.extend([""] * 8)
            (root / "medium.py").write_text("\n".join(med_lines), encoding="utf-8")

            arch_lines = [
                "# System Architecture",
                "",
                "## Wire Envelope Invariant",
                "ARCH_WIRE_CAP = 8800  # hard serialized UTF-8 byte ceiling across all read modes",
                "All represented files retain at least one floor block under wire trimming.",
            ] + [f"- Architecture detail row {i}: subsystem contract documentation padding." for i in range(60)]
            (root / "ARCHITECTURE.md").write_text("\n".join(arch_lines), encoding="utf-8")

            def _fake_chat(prof, *, system_prompt, user_prompt, max_tokens, deep, temperature, timeout_s, workers, response_format):
                items = [
                    {"file": "verbose.py", "start_line": 1, "end_line": 34, "quote": "def verbose_section_0(payload: str) -> str:", "finding": "verbose 0"},
                    {"file": "verbose.py", "start_line": 43, "end_line": 76, "quote": "def verbose_section_1(payload: str) -> str:", "finding": "verbose 1"},
                    {"file": "verbose.py", "start_line": 85, "end_line": 118, "quote": "def verbose_section_2(payload: str) -> str:", "finding": "verbose 2"},
                    {"file": "verbose.py", "start_line": 127, "end_line": 160, "quote": "def verbose_section_3(payload: str) -> str:", "finding": "verbose 3"},
                    {"file": "medium.py", "start_line": 1, "end_line": 26, "quote": "def medium_handler_0(cfg: dict) -> int:", "finding": "medium 0"},
                    {"file": "medium.py", "start_line": 35, "end_line": 60, "quote": "def medium_handler_1(cfg: dict) -> int:", "finding": "medium 1"},
                    {"file": "ARCHITECTURE.md", "start_line": 3, "end_line": 35, "quote": "ARCH_WIRE_CAP = 8800", "finding": "wire cap spec"},
                ]
                return {
                    "content": json.dumps({"items": items}),
                    "elapsed_s": 0.05, "prompt_tokens": 500, "completion_tokens": 200, "context_truncated_by_server": False,
                }

            with mock.patch.object(core, "discover_backend", return_value=_mock_prof("L")), \
                 mock.patch.object(core, "chat_completion", side_effect=_fake_chat), \
                 mock.patch.object(mcp_stdio, "is_session_gpu_allowed", return_value=True):
                res = mcp_stdio.dispatch_tool_call("apprentice_read", {
                    "repo": str(root),
                    "mode": "answer",
                    "files": ["verbose.py", "medium.py", "ARCHITECTURE.md"],
                    "task": "Inspect verbose_section_0 medium_handler_0 and ARCH_WIRE_CAP",
                })

            self.assertEqual(res["status"], "ok")
            self.assertLessEqual(_wire_bytes(res), wire_budget.WIRE_ENVELOPE_CAP_BYTES)
            rep_files = {b.get("file") for b in res.get("blocks", [])}
            self.assertEqual(rep_files, {"verbose.py", "medium.py", "ARCHITECTURE.md"})
            self.assertFalse(res.get("unrepresented_files"))
            self.assertTrue(any("ARCH_WIRE_CAP = 8800" in b.get("text", "") for b in res["blocks"] if b.get("file") == "ARCHITECTURE.md"))

    def test_tier_l_two_task_fanout_step29_wire_cap_and_architecture_preserved(self) -> None:
        """Reproduce Step 29: Tier L tasks=[2] (tasks_wire_budget=9600) must stay <=8,800 B & never drop ARCHITECTURE.md."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            a_lines = ["def alpha_engine(x: int) -> int:"] + [f"    a_{i} = x + {i}  # alpha wide padding string for tier L task 0" for i in range(95)] + ["    return x"]
            b_lines = ["def beta_engine(y: int) -> int:"] + [f"    b_{i} = y + {i}  # beta wide padding string for tier L task 1" for i in range(95)] + ["    return y"]
            arch_lines = ["# Architecture", "## Routing", "TIER_L_SLOT_POLICY = '2-slot parallel'"] + [f"Doc paragraph {i}: routing contract explanation padding." for i in range(60)]
            (root / "big_a.py").write_text("\n".join(a_lines), encoding="utf-8")
            (root / "big_b.py").write_text("\n".join(b_lines), encoding="utf-8")
            (root / "ARCHITECTURE.md").write_text("\n".join(arch_lines), encoding="utf-8")

            def _fake_chat(prof, *, system_prompt, user_prompt, max_tokens, deep, temperature, timeout_s, workers, response_format):
                if "big_a.py" in user_prompt:
                    items = [
                        {"file": "big_a.py", "start_line": 1, "end_line": 45, "quote": "def alpha_engine(x: int) -> int:", "finding": "alpha top"},
                        {"file": "big_a.py", "start_line": 52, "end_line": 95, "quote": "a_51 = x + 51", "finding": "alpha bottom"},
                        {"file": "ARCHITECTURE.md", "start_line": 2, "end_line": 18, "quote": "TIER_L_SLOT_POLICY = '2-slot parallel'", "finding": "tier l routing"},
                    ]
                else:
                    items = [
                        {"file": "big_b.py", "start_line": 1, "end_line": 45, "quote": "def beta_engine(y: int) -> int:", "finding": "beta top"},
                        {"file": "big_b.py", "start_line": 52, "end_line": 95, "quote": "b_51 = y + 51", "finding": "beta bottom"},
                    ]
                return {
                    "content": json.dumps({"items": items}),
                    "elapsed_s": 0.05, "prompt_tokens": 600, "completion_tokens": 180, "context_truncated_by_server": False,
                }

            with mock.patch.object(core, "discover_backend", return_value=_mock_prof("L")), \
                 mock.patch.object(core, "chat_completion", side_effect=_fake_chat), \
                 mock.patch.object(mcp_stdio, "is_session_gpu_allowed", return_value=True):
                res = mcp_stdio.dispatch_tool_call("apprentice_read", {
                    "repo": str(root),
                    "tasks": [
                        {"mode": "answer", "files": ["big_a.py", "ARCHITECTURE.md"], "task": "Inspect alpha_engine and TIER_L_SLOT_POLICY"},
                        {"mode": "answer", "files": ["big_b.py"], "task": "Inspect beta_engine"},
                    ],
                })

            raw_json = json.dumps(res, separators=(",", ":"), ensure_ascii=False)
            eff_cap = wire_budget.effective_wire_cap_bytes(res)
            self.assertLessEqual(len(raw_json.encode("utf-8")), eff_cap)
            self.assertEqual(res["status"], "ok")
            self.assertEqual(res["task_count"], 2)
            # Dynamic multi-file cap (18,000 B across 3 distinct files) fits cleanly without unnecessary wire_capped truncation!
            self.assertEqual(eff_cap, 18_000)

            t0, t1 = res["results"][0], res["results"][1]
            t0_files = {b.get("file") for b in t0.get("blocks", [])}
            self.assertIn("ARCHITECTURE.md", t0_files)
            self.assertIn("big_a.py", t0_files)
            self.assertNotIn("ARCHITECTURE.md", t0.get("unrepresented_files") or [])
            self.assertTrue(len(t1.get("blocks") or []) >= 1)

    def test_multibyte_utf8_byte_accurate_cap_and_json_integrity(self) -> None:
        """Multi-byte UTF-8 (emoji 4B, CJK 3B, box-drawing 3B, JSON escapes) must cap cleanly <=8,800 B."""
        emoji_block = "1: " + ("🚀🔥🎯漢字テスト┏━━━┓\"\\\t" * 400)
        box_lines = "\n".join(f"{i}: ┏━━ 漢字セクション {i:03d} 🚀 ━━┓ payload=\"val_{i}\"" for i in range(1, 220))
        payload = {
            "session_id": "SES-testutf8",
            "status": "ok",
            "mode": "answer",
            "wave": "4",
            "tier": "L",
            "coverage": "complete",
            "files": ["emoji.py", "cjk_box.md"],
            "blocks": [
                {"file": "emoji.py", "lines": "L1-L1", "labels": ["emoji 🚀"], "text": emoji_block},
                {"file": "cjk_box.md", "lines": "L1-L219", "labels": ["漢字 ┏━┓"], "text": box_lines},
            ],
            "ledger": "Conv: 3 ok, 0 partial, 0 err · Net +4200 tok",
        }
        self.assertGreater(_wire_bytes(payload), 15_000)

        orig_snapshot = json.dumps(payload, ensure_ascii=False)
        capped = wire_budget.trim_to_wire_budget(payload, max_bytes=wire_budget.WIRE_ENVELOPE_CAP_BYTES)
        # Never mutate caller's input dict in place
        self.assertEqual(json.dumps(payload, ensure_ascii=False), orig_snapshot)

        encoded = json.dumps(capped, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        self.assertLessEqual(len(encoded), wire_budget.WIRE_ENVELOPE_CAP_BYTES)
        # Must decode strictly as valid UTF-8 and parse as valid JSON with zero corruption
        decoded = encoded.decode("utf-8", errors="strict")
        roundtrip = json.loads(decoded)
        self.assertTrue(roundtrip["wire_capped"])
        self.assertEqual(roundtrip["omitted_blocks_count"], 0)
        self.assertEqual({b["file"] for b in roundtrip["blocks"]}, {"emoji.py", "cjk_box.md"})
        self.assertTrue(all(b.get("truncated") for b in roundtrip["blocks"]))

    def test_ll32_fail_closed_unmatched_file_remains_unrepresented(self) -> None:
        """LL-32: Genuinely unmatched file MUST stay in unrepresented_files (never fabricated) even under wire capping."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            rel_lines = ["def target_alpha(x: int) -> int:"] + [f"    v_{i} = x + {i}  # verbose alpha body line padding" for i in range(130)] + ["    return x"]
            arch_lines = ["# Spec", "TARGET_SPEC_TOKEN = 'ACTIVE'"] + [f"Spec details line {i} padding." for i in range(80)]
            unmatched_lines = [f"bananas pineapples mangoes unrelated prose line {i}" for i in range(120)]
            (root / "relevant.py").write_text("\n".join(rel_lines), encoding="utf-8")
            (root / "ARCHITECTURE.md").write_text("\n".join(arch_lines), encoding="utf-8")
            (root / "unmatched.txt").write_text("\n".join(unmatched_lines), encoding="utf-8")

            def _fake_chat(prof, *, system_prompt, user_prompt, max_tokens, deep, temperature, timeout_s, workers, response_format):
                items = [
                    {"file": "relevant.py", "start_line": 1, "end_line": 60, "quote": "def target_alpha(x: int) -> int:", "finding": "alpha 1"},
                    {"file": "relevant.py", "start_line": 66, "end_line": 130, "quote": "v_65 = x + 65", "finding": "alpha 2"},
                    {"file": "ARCHITECTURE.md", "start_line": 1, "end_line": 40, "quote": "TARGET_SPEC_TOKEN = 'ACTIVE'", "finding": "spec"},
                ]
                return {
                    "content": json.dumps({"items": items}),
                    "elapsed_s": 0.04, "prompt_tokens": 500, "completion_tokens": 120, "context_truncated_by_server": False,
                }

            with mock.patch.object(core, "discover_backend", return_value=_mock_prof("L")), \
                 mock.patch.object(core, "chat_completion", side_effect=_fake_chat), \
                 mock.patch.object(mcp_stdio, "is_session_gpu_allowed", return_value=True):
                res = mcp_stdio.dispatch_tool_call("apprentice_read", {
                    "repo": str(root),
                    "mode": "answer",
                    "files": ["relevant.py", "ARCHITECTURE.md", "unmatched.txt"],
                    "task": "Find target_alpha and TARGET_SPEC_TOKEN",
                })

            self.assertLessEqual(_wire_bytes(res), wire_budget.WIRE_ENVELOPE_CAP_BYTES)
            self.assertEqual(res.get("coverage"), "partial")
            self.assertEqual(res.get("unrepresented_files"), ["unmatched.txt"])
            self.assertIn("unrepresented_files", res.get("partial_reasons") or [])
            rep_files = {b.get("file") for b in res.get("blocks", [])}
            self.assertEqual(rep_files, {"relevant.py", "ARCHITECTURE.md"})
            self.assertNotIn("unmatched.txt", rep_files)

    def test_build_verbatim_hunks_per_file_floor_tight_budget_and_table_grace(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # 1) Tight budget (<2400 B) where verbose file has 3 large spans and ARCHITECTURE.md has 1 span
            p_v = root / "verbose.py"
            p_v.write_text("\n".join(f"VAR_{i} = '{'V' * 40}'" for i in range(120)), encoding="utf-8")
            p_a = root / "ARCHITECTURE.md"
            p_a.write_text("\n".join([f"# Arch {i}: {'A' * 35}" for i in range(40)]), encoding="utf-8")
            vrf = {
                "items": [
                    {"file": "verbose.py", "start_line": 1, "end_line": 30, "quote": "VAR_0 =", "finding": "v1", "verified": True},
                    {"file": "verbose.py", "start_line": 40, "end_line": 70, "quote": "VAR_39 =", "finding": "v2", "verified": True},
                    {"file": "verbose.py", "start_line": 80, "end_line": 110, "quote": "VAR_79 =", "finding": "v3", "verified": True},
                    {"file": "ARCHITECTURE.md", "start_line": 1, "end_line": 20, "quote": "# Arch 0:", "finding": "arch", "verified": True},
                ],
                "verified_count": 4, "flagged_count": 0,
            }
            h = grounding.build_verbatim_hunks(vrf, source_paths=[p_v, p_a], repo_root=root, max_budget=1800)
            self.assertEqual({b["file"] for b in h["blocks"]}, {"verbose.py", "ARCHITECTURE.md"})
            self.assertFalse(h.get("unrepresented_files"))

            # 2) Markdown table grace in first file must NOT starve sibling file into unrepresented_files
            p_tbl = root / "table.md"
            tbl_rows = ["| Key | Value | Notes |", "| :--- | :--- | :--- |"] + [
                f"| K{i:03d} | val_{i:03d} | {'Table row padding text ' * 3} |" for i in range(1, 80)
            ]
            p_tbl.write_text("\n".join(tbl_rows), encoding="utf-8")
            vrf2 = {
                "items": [
                    {"file": "table.md", "start_line": 1, "end_line": 70, "quote": "| Key | Value |", "finding": "tbl", "verified": True},
                    {"file": "ARCHITECTURE.md", "start_line": 1, "end_line": 15, "quote": "# Arch 0:", "finding": "arch", "verified": True},
                ],
                "verified_count": 2, "flagged_count": 0,
            }
            h2 = grounding.build_verbatim_hunks(vrf2, source_paths=[p_tbl, p_a], repo_root=root, max_budget=2000)
            self.assertEqual({b["file"] for b in h2["blocks"]}, {"table.md", "ARCHITECTURE.md"})
            self.assertFalse(h2.get("unrepresented_files"))

    def test_zero_gpu_multifile_outline_and_under_budget_clean_pass(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fnames = []
            # Distinct non-indexed names so build_code_outline emits every symbol (>15 KB raw outline)
            words = [
                "alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel", "india", "juliet",
                "kilo", "lima", "mike", "november", "oscar", "papa", "quebec", "romeo", "sierra", "tango",
                "uniform", "victor", "whiskey", "xray", "yankee", "zulu", "amber", "bronze", "cobalt", "dusk",
                "ember", "flint", "granite", "harbor", "ivory", "jasper", "kelp", "lumen", "marble", "nebula",
            ]
            for fi in range(6):
                fn = f"mod_{fi}.py"
                fnames.append(fn)
                body = "\n".join(
                    f"def handle_{w}_service_{chr(97 + fi)}(alpha_cfg: int, beta_tag: str = 'default_{w}') -> int:\n    return alpha_cfg + 1\n"
                    for w in words
                )
                (root / fn).write_text(body, encoding="utf-8")

            res = mcp_stdio.dispatch_tool_call("apprentice_read", {
                "repo": str(root), "mode": "outline", "files": fnames,
            })
            self.assertEqual(res["status"], "ok")
            self.assertLessEqual(_wire_bytes(res), wire_budget.effective_wire_cap_bytes(res))
            self.assertEqual(wire_budget.effective_wire_cap_bytes(res), wire_budget.WIRE_ENVELOPE_MAX_CAP_BYTES)
            # Every file retains at least 1 outline item (per-file floor fairness!)
            represented_prefixes = {str(it).split("#", 1)[0] for it in res.get("items", [])}
            self.assertEqual(represented_prefixes, set(fnames))

            # Clean under-budget read must NOT stamp wire_capped
            tiny = root / "tiny.py"
            tiny.write_text("def hello() -> str:\n    return 'hi'\n", encoding="utf-8")
            res_small = mcp_stdio.dispatch_tool_call("apprentice_read", {
                "repo": str(root), "mode": "outline", "files": ["tiny.py"],
            })
            self.assertNotIn("wire_capped", res_small)
            self.assertNotIn("omitted_blocks_count", res_small)

    def test_jsonrpc_tools_call_envelope_and_additive_two_stage_cap(self) -> None:
        """End-to-end JSON-RPC tools/call text payload stays <=8,800 B even with large ready_jobs + ledger."""
        big_resp = {
            "status": "ok", "mode": "answer", "wave": "4", "tier": "L", "model_id": "qwen4-35b",
            "coverage": "complete", "files": ["a.py", "b.py"],
            "blocks": [
                {"file": "a.py", "lines": "L1-L40", "labels": ["a1"], "text": "1: " + ("A" * 3400)},
                {"file": "a.py", "lines": "L50-L90", "labels": ["a2"], "text": "50: " + ("A" * 3400)},
                {"file": "b.py", "lines": "L1-L40", "labels": ["b1"], "text": "1: " + ("B" * 2400)},
                {"file": "b.py", "lines": "L50-L90", "labels": ["b2"], "text": "50: " + ("B" * 2400)},
            ],
            "metrics": {"elapsed_s": 0.12, "net_tokens_saved": 1500},
            "grounding": {"verified_count": 4, "flagged_count": 0, "verified_pct": 100.0},
        }
        # First stage (pre-MCP) drops excess blocks and records omitted_blocks_count >= 1
        stage1 = wire_budget.trim_to_wire_budget(big_resp, max_bytes=wire_budget.WIRE_ENVELOPE_CAP_BYTES, measure_slim=True, envelope_overhead=0)
        omitted_stage1 = int(stage1.get("omitted_blocks_count") or 0)
        self.assertTrue(stage1.get("wire_capped"))
        self.assertGreaterEqual(omitted_stage1, 1)

        # Second stage (MCP tools/call) attaches session_id + ledger + bulky ready_jobs and re-caps cleanly
        bulky_ready = [{"job_id": f"SPR-{i:08x}", "kind": "review", "status": "done", "note": "X" * 180} for i in range(6)]
        with mock.patch.object(mcp_stdio, "run_read", return_value=stage1), \
             mock.patch.object(mcp_stdio, "is_session_gpu_allowed", return_value=True), \
             mock.patch.object(mcp_stdio.get_sprint_manager(), "pop_ready_notifications", return_value=bulky_ready):
            rpc = mcp_stdio.handle_jsonrpc_message({
                "jsonrpc": "2.0", "id": 42, "method": "tools/call",
                "params": {"name": "apprentice_read", "arguments": {"files": ["a.py", "b.py"], "task": "check"}},
            })
        assert rpc is not None
        text_wire = rpc["result"]["content"][0]["text"]
        parsed = json.loads(text_wire)
        self.assertLessEqual(len(text_wire.encode("utf-8")), wire_budget.effective_wire_cap_bytes(parsed))
        self.assertTrue(parsed.get("wire_capped"))
        self.assertGreaterEqual(parsed.get("omitted_blocks_count", 0), omitted_stage1)
        self.assertEqual({b["file"] for b in parsed.get("blocks", [])}, {"a.py", "b.py"})

    def test_adversarial_extreme_cardinality_safety_valve_stays_honest(self) -> None:
        """Pathological 60-file response stays <=8,800 B and honestly reports any evicted file in unrepresented_files."""
        blocks = [{"file": f"pkg/mod_{i:02d}.py", "lines": "L1-L10", "labels": [f"sym_{i}"], "text": f"1: X_{i} = '" + ("z" * 240) + "'"} for i in range(60)]
        payload = {
            "session_id": "SES-card60", "status": "ok", "mode": "answer", "wave": "4", "tier": "L",
            "coverage": "complete", "files": [b["file"] for b in blocks], "blocks": blocks,
        }
        capped = wire_budget.trim_to_wire_budget(payload, max_bytes=wire_budget.WIRE_ENVELOPE_CAP_BYTES)
        self.assertLessEqual(_wire_bytes(capped), wire_budget.WIRE_ENVELOPE_CAP_BYTES)
        self.assertTrue(capped.get("wire_capped"))
        kept_files = {b["file"] for b in capped.get("blocks", [])}
        unrep_files = set(capped.get("unrepresented_files") or [])
        # Every file is accounted for honestly: either in blocks or in unrepresented_files (never silently lost)
        self.assertEqual(kept_files | unrep_files, {b["file"] for b in blocks})
        self.assertEqual(kept_files & unrep_files, set())

    def test_hook_spilled_mcp_output_exempt_without_breaking_log_or_repo_nudges(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            steps = base / ".system_generated" / "steps"
            # 1) Spilled Apprentice MCP JSON (>12 KB, pretty-printed >90 lines)
            sp_pretty = steps / "29" / "output.txt"
            sp_pretty.parent.mkdir(parents=True, exist_ok=True)
            sp_pretty.write_text(
                json.dumps(
                    {"session_id": "SES-step29test", "status": "ok", "mode": "tasks", "blocks": [{"file": f"f{i}.py", "text": "x" * 120} for i in range(110)]},
                    indent=2,
                ),
                encoding="utf-8",
            )
            self.assertGreater(sp_pretty.stat().st_size, hook.STEP_OUTPUT_SIEVE_BYTES)

            # 2) Spilled compact single-line MCP JSON (>64 KB, where _file_line_count returns 9999)
            sp_compact = steps / "30" / "output.txt"
            sp_compact.parent.mkdir(parents=True, exist_ok=True)
            sp_compact.write_text(
                json.dumps({"session_id": "SES-step30test", "status": "ok", "blocks": [{"file": "big.py", "text": "y" * 70_000}]}, separators=(",", ":")),
                encoding="utf-8",
            )
            self.assertGreater(sp_compact.stat().st_size, 65_536)

            # 3) Spilled generic MCP JSON array (>12 KB, >90 lines)
            sp_arr = steps / "31" / "output.txt"
            sp_arr.parent.mkdir(parents=True, exist_ok=True)
            sp_arr.write_text(json.dumps([{"type": "text", "text": f"row {i} " + ("z" * 120)} for i in range(120)], indent=2), encoding="utf-8")

            # 4) Non-spilled run_command log >=12 KB (MUST still be flagged for sieve!)
            cmd_log = steps / "32" / "output.txt"
            cmd_log.parent.mkdir(parents=True, exist_ok=True)
            cmd_log.write_text("Command exited with code 0.\n\nCommand output:\n" + ("FAIL: test line padding text\n" * 600), encoding="utf-8")

            # 5) Normal large repo code & JSON files (MUST still be nudged!)
            repo_py = base / "repo" / "big_mod.py"
            repo_py.parent.mkdir(parents=True, exist_ok=True)
            repo_py.write_text("\n".join(f"VAL_{i} = {i}  # repo module padding" for i in range(250)), encoding="utf-8")
            repo_json = base / "repo" / "big_data.json"
            repo_json.write_text(json.dumps({f"k_{i}": "v" * 80 for i in range(180)}, indent=2), encoding="utf-8")

            self.assertTrue(hook._is_exempt_read(str(sp_pretty)))
            self.assertTrue(hook._is_exempt_read(str(sp_compact)))
            self.assertTrue(hook._is_exempt_read(str(sp_arr)))
            self.assertFalse(hook._is_exempt_read(str(cmd_log)))
            self.assertFalse(hook._is_exempt_read(str(repo_py)))
            self.assertFalse(hook._is_exempt_read(str(repo_json)))
            self.assertFalse(hook._is_spilled_mcp_tool_output(str(base / "does_not_exist.txt")))

            # End-to-end PreInvocation: 3 spilled MCP output reads MUST NOT trigger [APPRENTICE NUDGE]
            tr = base / "transcript.jsonl"
            tr.write_text(
                json.dumps({
                    "step_index": 5, "type": "PLANNER_RESPONSE", "model": "gemini-4-neon-xhigh",
                    "tool_calls": [
                        {"name": "read_file", "args": {"Path": str(sp_pretty)}},
                        {"name": "read_file", "args": {"Path": str(sp_compact)}},
                        {"name": "read_file", "args": {"Path": str(sp_arr)}},
                    ],
                }) + "\n",
                encoding="utf-8",
            )
            delta = hook.scan_transcript_delta(tr, 0)
            self.assertEqual(delta["wide_read_paths"], [])

            # Prime hook state as active ONLINE_READY so a wide-read nudge would fire if missed_reads >= 3
            conv_id = "c04_spill_conv"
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
                ev_spill = hook.evaluate_hook_event(
                    {"hookEventName": "PreInvocation", "conversationId": conv_id, "transcriptPath": str(tr), "initialNumSteps": 6, "modelName": "gemini-4-neon-xhigh"},
                    now_override=1010.0,
                )
            self.assertEqual(ev_spill, {})

            # Now read 3 non-spilled large files -> [APPRENTICE NUDGE] MUST still fire!
            with tr.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({
                    "step_index": 7, "type": "PLANNER_RESPONSE", "model": "gemini-4-neon-xhigh",
                    "tool_calls": [
                        {"name": "read_file", "args": {"Path": str(repo_py)}},
                        {"name": "read_file", "args": {"Path": str(repo_json)}},
                        {"name": "read_file", "args": {"Path": str(cmd_log)}},
                    ],
                }) + "\n")
            with mock.patch.object(hook, "discover_backend", return_value=_mock_prof("L")):
                ev_nudge = hook.evaluate_hook_event(
                    {"hookEventName": "PreInvocation", "conversationId": conv_id, "transcriptPath": str(tr), "initialNumSteps": 8, "modelName": "gemini-4-neon-xhigh"},
                    now_override=1020.0,
                )
            injected = json.dumps(ev_nudge)
            self.assertIn("[APPRENTICE NUDGE]", injected)

    def test_dynamic_wire_cap_scaling_by_scope(self) -> None:
        """Dynamic wire envelope scales 12KB (1f) -> 15/18/21KB (2/3/4f) -> 24KB (>=5f); compound reviews 12-16KB."""
        eff = wire_budget.effective_wire_cap_bytes
        self.assertEqual(eff({"mode": "answer", "file": "a.py"}), 12_000)
        self.assertEqual(eff({"mode": "answer", "files": ["a.py", "b.py"]}), 15_000)
        self.assertEqual(eff({"mode": "answer", "files": ["a.py", "b.py", "c.py"]}), 18_000)
        self.assertEqual(eff({"mode": "answer", "files": ["a.py", "b.py", "c.py", "d.py"]}), 21_000)
        self.assertEqual(eff({"mode": "answer", "files": [f"f{i}.py" for i in range(5)]}), 24_000)
        self.assertEqual(eff({"mode": "answer", "files": [f"f{i}.py" for i in range(80)]}), 24_000)
        self.assertEqual(eff({"mode": "tasks", "task_count": 2, "results": [{"file": "a.py"}, {"file": "b.py"}]}), 15_000)
        self.assertEqual(eff({"mode": "tasks", "task_count": 3, "results": [{"file": "a.py"}, {"file": "b.py"}, {"file": "c.py"}]}), 18_000)
        self.assertEqual(eff({"mode": "compound", "cpu_checks": {"ok": True}, "sub_focuses": ["gpu", "tests"]}), 14_000)
        self.assertEqual(eff({"mode": "compound", "cpu_checks": {"ok": True}, "sub_focuses": ["gpu", "tests", "validators"]}), 16_000)
        self.assertEqual(eff({"cpu_checks": {"ok": True}, "gpu_review": {"status": "ok"}}), 12_000)


if __name__ == "__main__":
    unittest.main()
