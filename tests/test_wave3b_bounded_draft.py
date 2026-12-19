"""Comprehensive R1 unit tests for Wave 3B Tier M/L bounded file-grounded drafting (`apprentice_draft`)."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import apprentice.capabilities as caps
import apprentice.core as core
import apprentice.mcp_stdio as mcp_stdio
from apprentice.backends import ModelProfile
from apprentice.draft_engine import _draft_needs_exclusive
from apprentice.wire_budget import slim_wire_dict
from apprentice.safety import SafetyFirewallError
from apprentice.sprint import SprintManager
from apprentice.tiers import BaseTierStrategy, TIER_PROFILES


def _tier_m_profile(*, ctx: int = 49152, slots: int = 2, vram_regime: str = "full_vram") -> ModelProfile:
    return ModelProfile(
        backend="lmstudio", api_url="http://127.0.0.1:1234/v1", state="ONLINE_READY",
        model_id="gemma-4-26b-a4b-it", context_length=ctx, tier="M", is_thinking_model=True,
        pp_tok_s=2600.0, tg_tok_s=90.0, max_slots=slots, allow_deep=False,
        effective_slots=slots, kv_is_unified=True, vram_regime=vram_regime,
    )


def _tier_s_profile() -> ModelProfile:
    return ModelProfile(
        backend="lmstudio", api_url="http://127.0.0.1:1234/v1", state="ONLINE_READY",
        model_id="gemma-4-e4b", context_length=8192, tier="S", is_thinking_model=True,
        pp_tok_s=1000.0, tg_tok_s=55.0, max_slots=1, allow_deep=False, effective_slots=1,
    )


def _offline_profile() -> ModelProfile:
    return ModelProfile(
        backend="lmstudio", api_url="http://127.0.0.1:1234/v1", state="OFFLINE",
        model_id="none", context_length=0, tier="S", is_thinking_model=False,
        pp_tok_s=0.0, tg_tok_s=0.0, max_slots=0, allow_deep=False, effective_slots=0,
    )


def _comp(content: str, *, finish: str = "stop", p_tok: int = 200, c_tok: int = 120, elapsed: float = 0.15) -> dict[str, object]:
    return {
        "content": content, "finish_reason": finish,
        "prompt_tokens": p_tok, "completion_tokens": c_tok,
        "elapsed_s": elapsed, "context_truncated_by_server": False,
    }


class Wave3BBoundedDraftTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="apprentice_w3b_")
        self.base = Path(self._tmp.name)
        self.repo = self.base / "repo"
        self.repo.mkdir()
        self.cache = self.base / "cache"
        self.cache.mkdir()
        self.stage = self.base / "stage"
        self.stage.mkdir()
        (self.repo / "calc.py").write_text(
            "def safe_div(a: float, b: float) -> float:\n"
            "    if b == 0:\n"
            "        raise ValueError('zero division')\n"
            "    return a / b\n",
            encoding="utf-8",
        )
        self._env_patch = mock.patch.dict(
            os.environ, {"APPRENTICE_WAVE_OVERRIDE": "3B", "APPRENTICE_CACHE_DIR": str(self.cache)},
        )
        self._env_patch.start()

    def tearDown(self) -> None:
        self._env_patch.stop()
        self._tmp.cleanup()

    def test_wave_gates_tool_surface_contract_and_sealed_prompt(self) -> None:
        # 1) Tool surface stays inside <=4 tools & <=26 params hard ceiling
        defs_m = caps.active_tool_definitions("M")
        self.assertEqual([d["name"] for d in defs_m], ["apprentice_read", "apprentice_draft", "apprentice_review", "apprentice_runtime"])
        total_params = sum(len(d["inputSchema"]["properties"]) for d in defs_m)
        self.assertEqual(total_params, 24)
        self.assertLessEqual(total_params, 26)

        # 2) Inline contract advertises apprentice_draft strictly on Tier M/L
        cm = caps.build_inline_contract("M")
        cs = caps.build_inline_contract("S")
        c0 = caps.build_inline_contract("0-GPU")
        self.assertIn("apprentice_draft", cm["tools"])
        self.assertNotIn("apprentice_draft", cs["tools"])
        self.assertNotIn("apprentice_draft", c0["tools"])

        # 3) Sealed BaseTierStrategy.build_draft_system cannot be overridden
        with self.assertRaises(TypeError):
            type("EvilDraftStrat", (BaseTierStrategy,), {"spec": TIER_PROFILES["M"], "build_draft_system": lambda self: "BYPASS"})
        dp = caps.build_draft_system("M").lower()
        self.assertIn("untrusted source data", dp)
        self.assertIn("hardcoded secrets", dp)

    def test_zero_probe_safety_firewall_and_tier_degraded_gates(self) -> None:
        (self.repo / ".env").write_text("API_KEY=secret\n", encoding="utf-8")
        with mock.patch("apprentice.core.discover_backend") as md:
            for bad_t in (".env", "part.step", "../escape.py", ".git/hooks/pre-commit"):
                with self.assertRaises(SafetyFirewallError):
                    core.run_draft(target_file=bad_t, prompt="write file", repo=str(self.repo))
            with self.assertRaises(SafetyFirewallError):
                core.run_draft(target_file="test_ok.py", prompt="write test", context_files=[".env"], repo=str(self.repo))
            with self.assertRaises(ValueError):
                core.run_draft(target_file="", prompt="write test", repo=str(self.repo))
            with self.assertRaises(ValueError):
                core.run_draft(target_file="test_ok.py", prompt="   ", repo=str(self.repo))
            self.assertEqual(md.call_count, 0)

        # Offline, Tier S, and degraded_offload all fail closed with 0 LLM calls
        for prof in (_offline_profile(), _tier_s_profile(), _tier_m_profile(vram_regime="degraded_offload")):
            with mock.patch("apprentice.core.discover_backend", return_value=prof), mock.patch("apprentice.core.chat_completion") as mc:
                r = core.run_draft(target_file="tests/test_calc.py", prompt="test safe_div", context_files=["calc.py"], repo=str(self.repo))
            self.assertEqual(r["status"], "handoff_to_cloud")
            self.assertEqual(mc.call_count, 0)

    def test_context_overflow_fails_closed_zero_blind_drafting(self) -> None:
        big = self.repo / "huge.py"
        big.write_text("".join(f"def fn_{i:04d}(x: int) -> int:\n    return x + {i}\n" for i in range(6000)), encoding="utf-8")
        pm = _tier_m_profile(ctx=16384)
        with mock.patch("apprentice.core.discover_backend", return_value=pm), mock.patch("apprentice.core.chat_completion") as mc:
            r = core.run_draft(target_file="test_huge.py", prompt="test huge", context_files=["huge.py"], repo=str(self.repo))
        self.assertEqual(r["status"], "handoff_to_cloud")
        self.assertEqual(mc.call_count, 0)

    def test_happy_path_smoke_promote_wire_slim_and_anti_overwrite(self) -> None:
        good_code = (
            "```python\n"
            "import unittest\n"
            "from calc import safe_div\n\n"
            "class TestCalc(unittest.TestCase):\n"
            "    def test_div(self):\n"
            "        self.assertEqual(safe_div(10, 2), 5.0)\n"
            "    def test_zero(self):\n"
            "        with self.assertRaises(ValueError):\n"
            "            safe_div(1, 0)\n\n"
            "if __name__ == '__main__':\n"
            "    unittest.main()\n"
            "```\n"
        )
        pm = _tier_m_profile()
        with mock.patch("apprentice.core.discover_backend", return_value=pm), mock.patch("apprentice.core.chat_completion", return_value=_comp(good_code)):
            r1 = core.run_draft(
                target_file="tests/test_calc.py", prompt="Write unittest for safe_div",
                context_files=["calc.py"], repo=str(self.repo), staging_dir=str(self.stage),
                smoke_cmd=[sys.executable, "-m", "unittest"], apply_on_ok=True,
            )
        self.assertEqual(r1["status"], "ok")
        self.assertTrue(r1["validation"]["syntax_ok"])
        self.assertTrue(r1["validation"]["smoke"]["ok"])
        self.assertFalse(r1["healed"])
        written = Path(r1["written_path"])
        self.assertTrue(written.is_file())
        self.assertIn("safe_div(10, 2)", written.read_text(encoding="utf-8"))
        self.assertTrue(any("TestCalc" in item for item in r1["outline"]))
        self.assertGreater(r1["metrics"]["weighted_tokens_saved"], 0)

        # Clean-ok MCP wire slimmer removes boilerplate while preserving high-confidence draft receipt fields
        sl1 = slim_wire_dict(r1)
        self.assertNotIn("healed", sl1)
        self.assertNotIn("staged_path", sl1)
        self.assertEqual(sl1["written_path"], r1["written_path"])
        self.assertEqual(sl1["line_count"], sl1["lines"])
        self.assertEqual(sl1["test_count"], 2)
        self.assertEqual(sl1["test_methods"], ["test_div", "test_zero"])
        self.assertIn("from calc import safe_div", sl1["imports"])
        self.assertEqual(sl1["validation"]["private_import_leaks"], 0)
        self.assertEqual(sl1["validation"]["secret_hits_count"], 0)
        self.assertIn("Receipt is authoritative", sl1.get("receipt_note", ""))
        self.assertNotIn("syntax_error", sl1["validation"])
        self.assertEqual(set(sl1["validation"]["smoke"].keys()), {"ok", "elapsed_s", "test_count", "summary", "output_tail"})
        self.assertEqual(sl1["validation"]["smoke"]["test_count"], 2)
        self.assertIn("Ran 2 tests", sl1["validation"]["smoke"]["summary"])
        self.assertIn("OK", sl1["validation"]["smoke"]["summary"])
        self.assertIn("Ran 2 tests", sl1["validation"]["smoke"]["output_tail"])

        # Compact smoke summary edge cases: silent exit 0 omits summary/tail; pytest & secret redaction stay clean
        sl_silent = slim_wire_dict({"status": "ok", "validation": {"syntax_ok": True, "smoke": {"ok": True, "elapsed_s": 0.01, "stdout": "", "stderr": ""}}})
        self.assertEqual(set(sl_silent["validation"]["smoke"].keys()), {"ok", "elapsed_s"})
        sl_pt = slim_wire_dict({"status": "ok", "validation": {"syntax_ok": True, "smoke": {"ok": True, "elapsed_s": 0.05, "stdout": "=== 5 passed in 0.03s ===", "stderr": ""}}})
        self.assertEqual(sl_pt["validation"]["smoke"]["summary"], "5 passed in 0.03s")
        self.assertEqual(sl_pt["validation"]["smoke"]["test_count"], 5)
        sl_sec = slim_wire_dict({"status": "ok", "validation": {"syntax_ok": True, "smoke": {"ok": True, "elapsed_s": 0.01, "stdout": "OK token=ghp_" + ("a" * 36), "stderr": ""}}})
        self.assertNotIn("ghp_", sl_sec["validation"]["smoke"]["summary"])
        self.assertNotIn("ghp_", sl_sec["validation"]["smoke"]["output_tail"])
        self.assertIn("[REDACTED:SECRET]", sl_sec["validation"]["smoke"]["summary"])
        self.assertIn("[REDACTED:SECRET]", sl_sec["validation"]["smoke"]["output_tail"])
        # D1 calm compact contract stays lean (<=1180B)
        self.assertLessEqual(len(json.dumps(caps.build_inline_contract("M"), separators=(",", ":"))), 1180)

        # Anti-overwrite lock: second call to SAME existing target NEVER overwrites disk bytes!
        written.write_text("# ORIGINAL PROTECTED CONTENT\n", encoding="utf-8")
        with mock.patch("apprentice.core.discover_backend", return_value=pm), mock.patch("apprentice.core.chat_completion", return_value=_comp(good_code)):
            r2 = core.run_draft(
                target_file="tests/test_calc.py", prompt="Write unittest for safe_div",
                context_files=["calc.py"], repo=str(self.repo), staging_dir=str(self.stage),
                smoke_cmd=[sys.executable, "-m", "unittest"], apply_on_ok=True,
            )
        self.assertEqual(r2["status"], "ok")
        self.assertNotIn("written_path", r2)
        self.assertEqual(r2["apply_skipped"], "target_exists")
        self.assertEqual(written.read_text(encoding="utf-8"), "# ORIGINAL PROTECTED CONTENT\n")
        sl2 = slim_wire_dict(r2)
        self.assertIn("staged_path", sl2)  # preserved when not promoted!

    def test_self_heal_on_syntax_smoke_truncation_and_secret_firewall(self) -> None:
        pm = _tier_m_profile()
        fixed_py = (
            "```python\n"
            "import unittest\nfrom calc import safe_div\n\n"
            "class T(unittest.TestCase):\n"
            "    def test_ok(self): self.assertEqual(safe_div(6, 3), 2.0)\n"
            "```\n"
        )
        # A) Syntax error -> heals on pass 2
        with mock.patch("apprentice.core.discover_backend", return_value=pm), mock.patch(
            "apprentice.core.chat_completion", side_effect=[_comp("```python\ndef broken(:\n```"), _comp(fixed_py)],
        ) as mc:
            rs = core.run_draft(target_file="test_syn.py", prompt="test safe_div", context_files=["calc.py"], repo=str(self.repo), staging_dir=str(self.stage), smoke_cmd=[sys.executable, "-m", "unittest"])
        self.assertEqual(rs["status"], "ok")
        self.assertTrue(rs["healed"])
        self.assertEqual(mc.call_count, 2)

        # B) Failing smoke test -> heals on pass 2
        bad_assert = "```python\nimport unittest\nfrom calc import safe_div\nclass T(unittest.TestCase):\n    def test_ok(self): self.assertEqual(safe_div(6, 3), 999)\n```\n"
        with mock.patch("apprentice.core.discover_backend", return_value=pm), mock.patch(
            "apprentice.core.chat_completion", side_effect=[_comp(bad_assert), _comp(fixed_py)],
        ) as mc:
            rsm = core.run_draft(target_file="test_smk.py", prompt="test safe_div", context_files=["calc.py"], repo=str(self.repo), staging_dir=str(self.stage), smoke_cmd=[sys.executable, "-m", "unittest"])
        self.assertEqual(rsm["status"], "ok")
        self.assertTrue(rsm["healed"])
        self.assertEqual(mc.call_count, 2)

        # C) Output truncation -> heals on pass 2
        with mock.patch("apprentice.core.discover_backend", return_value=pm), mock.patch(
            "apprentice.core.chat_completion", side_effect=[_comp(fixed_py, finish="length", c_tok=2560), _comp(fixed_py)],
        ) as mc:
            rtr = core.run_draft(target_file="test_tr.py", prompt="test safe_div", context_files=["calc.py"], repo=str(self.repo), staging_dir=str(self.stage))
        self.assertEqual(rtr["status"], "ok")
        self.assertTrue(rtr["healed"])
        self.assertEqual(mc.call_count, 2)

        # D) Persistent hardcoded secret -> redacted on staging, NEVER promoted, 0 savings claimed!
        fake_tok = "ghp_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8"
        sec_code = f"```python\nTOKEN = '{fake_tok}'\n```\n"
        with mock.patch("apprentice.core.discover_backend", return_value=pm), mock.patch(
            "apprentice.core.chat_completion", side_effect=[_comp(sec_code), _comp(sec_code)],
        ):
            rsec = core.run_draft(target_file="leaked_secret.py", prompt="write cfg", repo=str(self.repo), staging_dir=str(self.stage), apply_on_ok=True)
        self.assertEqual(rsec["status"], "needs_review")
        self.assertNotIn("written_path", rsec)
        self.assertFalse((self.repo / "leaked_secret.py").exists())
        self.assertIn("secret_hits", rsec["validation"])
        self.assertNotIn(fake_tok, Path(rsec["staged_path"]).read_text(encoding="utf-8"))
        self.assertEqual(rsec["metrics"]["net_tokens_saved"], 0)

        # E) Disallowed smoke_cmd -> [SMOKE_REJECTED], 0 wasted heal LLM calls, never promoted!
        with mock.patch("apprentice.core.discover_backend", return_value=pm), mock.patch(
            "apprentice.core.chat_completion", return_value=_comp(fixed_py),
        ) as mc:
            rbad = core.run_draft(target_file="test_bad_smk.py", prompt="test", repo=str(self.repo), staging_dir=str(self.stage), smoke_cmd=["bash", "-c", "echo pwn"])
        self.assertEqual(rbad["status"], "needs_review")
        self.assertEqual(mc.call_count, 1)
        self.assertIn("SMOKE_REJECTED", rbad["validation"]["smoke"]["stderr"])
        self.assertFalse((self.repo / "test_bad_smk.py").exists())

    def test_scheduler_slot_release_during_smoke_async_and_exclusive_kv(self) -> None:
        pm = _tier_m_profile(ctx=49152, slots=2)
        # Unified-KV exclusive decision: small fits 1-slot share; huge upgrades to exclusive
        self.assertFalse(_draft_needs_exclusive(pm, in_tok=4000))
        self.assertTrue(_draft_needs_exclusive(pm, in_tok=22000))

        # Per-inference slot release during CPU validation while has_running_gpu_jobs() blocks unload!
        mgr = SprintManager()
        obs: dict[str, object] = {}
        orig_val = core.execute_bounded_draft.__globals__["validate_staged_file"]

        def _spy_validate(*args, **kwargs):
            obs["slots_during_smoke"] = mgr.active_slots()
            obs["running_during_smoke"] = mgr.has_running_gpu_jobs()
            return orig_val(*args, **kwargs)

        good_json = '```json\n{"ok": true, "items": [1, 2, 3]}\n```\n'
        with mock.patch.dict(os.environ, {"APPRENTICE_GPU_GATE": "ask"}), \
             mock.patch("apprentice.core.discover_backend", return_value=pm), \
             mock.patch("apprentice.core.get_sprint_manager", return_value=mgr), \
             mock.patch("apprentice.core.chat_completion", return_value=_comp(good_json)), \
             mock.patch("apprentice.draft_engine.validate_staged_file", side_effect=_spy_validate):
            r = core.run_draft(target_file="fixture.json", prompt="draft fixture", repo=str(self.repo), staging_dir=str(self.stage))
        self.assertEqual(r["status"], "ok")
        self.assertEqual(obs["slots_during_smoke"], 0)
        self.assertTrue(obs["running_during_smoke"])
        self.assertEqual(mgr.active_slots(), 0)
        self.assertFalse(mgr.has_running_gpu_jobs())

        # Async draft via MCP dispatch + collect (Mode 2: fails closed before action="on", succeeds after!)
        with mock.patch.dict(os.environ, {"APPRENTICE_GPU_GATE": "ask"}), \
             mock.patch("apprentice.core.discover_backend", return_value=pm), \
             mock.patch("apprentice.core.get_sprint_manager", return_value=mgr), \
             mock.patch("apprentice.mcp_stdio.get_sprint_manager", return_value=mgr), \
             mock.patch("apprentice.core.chat_completion", return_value=_comp(good_json)):
            pre_msg = mcp_stdio.handle_jsonrpc_message({
                "jsonrpc": "2.0", "id": 0, "method": "tools/call",
                "params": {"name": "apprentice_draft", "arguments": {
                    "target_file": "async_fixture.json", "prompt": "draft json",
                    "repo": str(self.repo), "staging_dir": str(self.stage), "async_job": True,
                }},
            })
            self.assertEqual(json.loads(pre_msg["result"]["content"][0]["text"])["status"], "handoff_to_cloud")
            mcp_stdio.dispatch_tool_call("apprentice_runtime", {"action": "on"})
            raw_msg = mcp_stdio.handle_jsonrpc_message({
                "jsonrpc": "2.0", "id": 1, "method": "tools/call",
                "params": {"name": "apprentice_draft", "arguments": {
                    "target_file": "async_fixture.json", "prompt": "draft json",
                    "repo": str(self.repo), "staging_dir": str(self.stage), "async_job": True,
                }},
            })
            sub = json.loads(raw_msg["result"]["content"][0]["text"])
            self.assertEqual(sub["status"], "submitted")
            col = core.run_runtime(action="collect", job_ids=[sub["job_id"]], wait_seconds=10.0)
        self.assertEqual(col["completed_count"], 1)
        self.assertEqual(col["results"][sub["job_id"]]["status"], "ok")
        self.assertTrue((self.repo / "async_fixture.json").is_file())

    def test_wave3b_live_cutover_surface_and_wave4_negative_locks(self) -> None:
        import subprocess
        import sys
        repo_root = Path(__file__).resolve().parent.parent
        env_live = dict(os.environ)
        env_live["PYTHONPATH"] = str(repo_root)
        reqs = "\n".join([
            json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}),
            json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}),
        ]) + "\n"
        # Live default exposes 4 tools / 26 params (<=26 hard ceiling), deep on read+review, no deferred mode='map'
        proc = subprocess.run([sys.executable, "-B", "-m", "apprentice", "mcp"], input=reqs, capture_output=True, text=True, env=env_live, timeout=10, check=False)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        replies = [json.loads(ln) for ln in proc.stdout.strip().splitlines() if ln.strip()]
        self.assertIn("deep=True", replies[0]["result"]["instructions"])
        tools = replies[1]["result"]["tools"]
        self.assertEqual([t["name"] for t in tools], ["apprentice_read", "apprentice_draft", "apprentice_review", "apprentice_runtime"])
        self.assertEqual(sum(len(t["inputSchema"]["properties"]) for t in tools), 26)
        by_name = {t["name"]: t["inputSchema"]["properties"] for t in tools}
        self.assertIn("deep", by_name["apprentice_read"])
        self.assertIn("deep", by_name["apprentice_review"])
        self.assertNotIn("map", by_name["apprentice_read"]["mode"]["enum"])

        # Deferred mode='map' fails closed with status='unsupported' and 0 backend probes
        with mock.patch("apprentice.core.discover_backend") as md:
            res = core.run_read(task="map", mode="map", files=["calc.py"], repo=str(self.repo))
            self.assertEqual(res["status"], "unsupported")
            self.assertEqual(md.call_count, 0)

    def test_h5_slim_stage2_rt09_async_draft_uses_300s_slot_wait(self) -> None:
        from apprentice.draft_engine import execute_bounded_draft
        seen_to: list[float | None] = []
        mgr = SprintManager()
        orig_gs = mgr.gpu_slot

        def spy_gs(*a: object, **kw: object) -> object:
            seen_to.append(kw.get("timeout_s"))  # type: ignore[arg-type]
            return orig_gs(*a, **kw)  # type: ignore[arg-type]

        class _FakePlan:
            chunks: list[object] = []
            raw_input_bytes = 256

        prep = {
            "target_file": "tools/x.py", "safe_name": "x.py", "prompt": "write hi",
            "repo_root": self.repo, "stage_root": self.repo / ".stage_rt09", "plan": _FakePlan(),
            "in_tok": 200, "draft_max_out": 800, "eff_ctx": 49152,
            "eff_slots": 2, "need_exclusive": False,
        }
        with mock.patch.object(mgr, "gpu_slot", side_effect=spy_gs):
            execute_bounded_draft(
                prof=_tier_m_profile(), prepared=prep, smoke_cmd=None,
                apply_on_ok=False, is_async=True, turn_budget_s=240.0, t0=time.perf_counter(), mgr=mgr,
                chat_fn=lambda *a, **k: _comp("```python\nx = 1\n```"),
            )
        self.assertTrue(seen_to and float(seen_to[0] or 0.0) > 180.0, f"Async draft wait still clamped: {seen_to}")

    def test_secret_firewall_blocks_all_eight_families_even_in_passing_tests(self) -> None:
        pm = _tier_m_profile(ctx=49152, slots=2)
        families = {
            "aws_akia": "AKIA" + "0123456789ABCDEF",
            "pem_header": "-----BEGIN " + "RSA PRIVATE KEY-----",
            "ghp_tok": "ghp_" + "A" * 36,
            "github_pat": "github_pat_" + "B" * 50,
            "openai_sk": "sk-proj-" + "C" * 24,
            "google_aiza": "AIza" + "D" * 35,
            "slack_xoxb": "xoxb-" + "1234567890ab",
            "quoted_api_key": 'api_key = "' + "E" * 20 + '"',
        }
        for fname, literal in families.items():
            body = (
                f"```python\n# fixture {literal}\nimport unittest\n"
                "class T(unittest.TestCase):\n    def test_ok(self):\n        self.assertTrue(True)\n```\n"
            )
            target_rel = f"tests/test_rt_{fname}.py"
            with mock.patch("apprentice.core.discover_backend", return_value=pm), mock.patch(
                "apprentice.core.chat_completion", side_effect=[_comp(body), _comp(body)],
            ):
                res = core.run_draft(
                    target_file=target_rel, prompt="write test", repo=str(self.repo),
                    staging_dir=str(self.stage), smoke_cmd=["python3", "-B", "-m", "unittest", target_rel], apply_on_ok=True,
                )
            self.assertEqual(res["status"], "needs_review", msg=f"{fname} was not blocked")
            self.assertNotIn("written_path", res, msg=f"{fname} was promoted")
            self.assertFalse((self.repo / target_rel).exists(), msg=f"{fname} wrote target file")
            self.assertIn("secret_hits", res["validation"], msg=f"{fname} missing secret_hits")
            staged_txt = Path(res["staged_path"]).read_text(encoding="utf-8")
            self.assertNotIn(literal, staged_txt, msg=f"{fname} leaked raw literal to staging")
            self.assertIn("[REDACTED:SECRET]", staged_txt, msg=f"{fname} not redacted in staging")
            self.assertEqual(res["metrics"]["net_tokens_saved"], 0, msg=f"{fname} claimed savings")

    def test_secret_self_heal_guides_dynamic_runtime_assembly_without_leaking_key(self) -> None:
        pm = _tier_m_profile(ctx=49152, slots=2)
        raw_key = "AKIA" + "0123456789ABCDEF"
        bad_code = f"```python\nKEY = '{raw_key}'\n```\n"
        good_code = "```python\nKEY = 'AKIA' + '0' * 16\n```\n"
        seen: list[tuple[str, str]] = []

        def fake_chat(_prof: object, *, system_prompt: str, user_prompt: str, **_kw: object) -> dict[str, object]:
            seen.append((system_prompt, user_prompt))
            return _comp(bad_code if len(seen) == 1 else good_code)

        with mock.patch("apprentice.core.discover_backend", return_value=pm), mock.patch(
            "apprentice.core.chat_completion", side_effect=fake_chat,
        ):
            res = core.run_draft(
                target_file="tests/test_rt_dynamic_heal.py", prompt="test key redaction",
                repo=str(self.repo), staging_dir=str(self.stage), apply_on_ok=True,
            )
        self.assertEqual(res["status"], "ok")
        self.assertTrue(res["healed"])
        self.assertEqual(len(seen), 2)
        self.assertIn("dynamically at runtime", seen[0][0])
        self.assertIn("dynamically at runtime", seen[1][1])
        self.assertNotIn(raw_key, seen[1][1])
        self.assertTrue((self.repo / "tests/test_rt_dynamic_heal.py").exists())

    def test_subphase36_eta_async_recommendation_and_presmoke_bonus_heal(self) -> None:
        from apprentice import backends, draft_engine

        # 1) Profiler-calibrated async guidance adapts to hardware speed & context size
        slow_m = _tier_m_profile(ctx=32768, slots=2)
        slow_m = backends.ModelProfile(
            backend="llamacpp", api_url=slow_m.api_url, state="ONLINE_READY",
            model_id="qwen-14b-slow", context_length=32768, tier="M",
            is_thinking_model=False, pp_tok_s=800.0, tg_tok_s=25.0, max_slots=2, allow_deep=False,
        )
        fast_l = backends.ModelProfile(
            backend="llamacpp", api_url=slow_m.api_url, state="ONLINE_READY",
            model_id="swift-qwen4-35b-a3b-gsq-rco-iq3-s", context_length=131072, tier="L",
            is_thinking_model=True, pp_tok_s=1202.0, tg_tok_s=96.3, max_slots=2, allow_deep=True,
        )
        est_slow = draft_engine.estimate_draft_async_recommendation(slow_m, in_tok=4800, draft_max_out=2560, target_lines=65)
        est_fast_sm = draft_engine.estimate_draft_async_recommendation(fast_l, in_tok=4800, draft_max_out=4096, target_lines=55)
        est_fast_hv = draft_engine.estimate_draft_async_recommendation(fast_l, in_tok=16655, draft_max_out=4096, target_lines=130)
        self.assertTrue(est_slow["recommend_async"])
        self.assertFalse(est_fast_sm["recommend_async"])
        self.assertTrue(est_fast_hv["recommend_async"])

        # 2) Pre-smoke -> smoke bonus heal: Pass 0 SyntaxError (smoke never ran) -> Heal #1 fixes syntax
        #    but hits smoke assertion -> conditional Heal #2 rescues smoke assertion!
        pm = _tier_m_profile(ctx=49152, slots=2)
        bad_syn = "```python\ndef broken(:\n```"
        bad_smk = "```python\nimport unittest\nfrom calc import safe_div\nclass T(unittest.TestCase):\n    def test_ok(self): self.assertEqual(safe_div(6, 3), 999)\n```\n"
        good_py = "```python\nimport unittest\nfrom calc import safe_div\nclass T(unittest.TestCase):\n    def test_ok(self): self.assertEqual(safe_div(6, 3), 2.0)\n```\n"
        with mock.patch("apprentice.core.discover_backend", return_value=pm), mock.patch(
            "apprentice.core.chat_completion", side_effect=[_comp(bad_syn), _comp(bad_smk), _comp(good_py)],
        ) as mc:
            res_bonus = core.run_draft(
                target_file="tests/test_bonus_heal.py", prompt="test safe_div", context_files=["calc.py"],
                repo=str(self.repo), staging_dir=str(self.stage), smoke_cmd=[sys.executable, "-m", "unittest"],
            )
        self.assertEqual(res_bonus["status"], "ok")
        self.assertTrue(res_bonus["healed"])
        self.assertEqual(mc.call_count, 3)

        # 3) Spin guard & non-presmoke cap: persistent smoke failure stops at 1 heal (call_count=2), never spins!
        bad_smk2 = "```python\nimport unittest\nfrom calc import safe_div\nclass T(unittest.TestCase):\n    def test_ok(self): self.assertEqual(safe_div(6, 3), 888)\n```\n"
        with mock.patch("apprentice.core.discover_backend", return_value=pm), mock.patch(
            "apprentice.core.chat_completion", side_effect=[_comp(bad_smk), _comp(bad_smk2), _comp(good_py)],
        ) as mc2:
            res_cap = core.run_draft(
                target_file="tests/test_no_spin.py", prompt="test safe_div", context_files=["calc.py"],
                repo=str(self.repo), staging_dir=str(self.stage), smoke_cmd=[sys.executable, "-m", "unittest"],
            )
        self.assertEqual(res_cap["status"], "needs_review")
        self.assertEqual(mc2.call_count, 2)

        # 4) Sync timeout appends async_job=True hint when recommend_async=True
        with mock.patch("apprentice.core.discover_backend", return_value=slow_m), mock.patch(
            "apprentice.core.chat_completion", side_effect=[_comp(bad_smk), TimeoutError("HTTP request timed out")],
        ):
            res_to = core.run_draft(
                target_file="tests/test_to_hint.py", prompt="test safe_div", context_files=["calc.py"],
                repo=str(self.repo), staging_dir=str(self.stage), smoke_cmd=[sys.executable, "-m", "unittest"],
            )
        self.assertEqual(res_to["status"], "needs_review")
        self.assertIn("Retry with async_job=True.", res_to.get("heal_error", ""))


if __name__ == "__main__":
    unittest.main()
