"""Tests for multi-backend auto-discovery, 100%-VRAM Tier S/M/L governance, VRAM speed-regime guard, and 2-Law planner."""
from __future__ import annotations

import http.server
import json
import os
import random
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

from tests._test_compat import try_file_symlink

import apprentice.backends as bk
import apprentice.extractors as ext_mod
import apprentice.mcp_stdio as mcp_mod
import apprentice.planner as pl_mod
import apprentice.__main__ as main_mod
from apprentice.backends import (
    TIER_SEED_DEFAULTS,
    ModelProfile,
    calibrate_profile,
    chat_completion,
    classify_capability_tier,
    discover_backend,
    evaluate_vram_regime,
    get_effective_slots,
    http_json,
    parse_param_billions,
    record_profile_timeout,
    run_lifecycle_action,
    update_profile_ema,
)
from apprentice.extractors import build_code_outline, sieve_log_text
from apprentice.planner import (
    build_execution_plan,
    capture_git_diff,
    compute_context_budgets,
    compute_effective_chunk_cap,
    discover_changed_files,
    format_diff_with_real_lines,
)
from apprentice.safety import SafetyFirewallError, env_float, env_int


class _MockBackendServer:
    """Ephemeral loopback mock server simulating LM Studio, Ollama, or llama.cpp."""

    def __init__(self, mode: str, model_id: str, ctx: int | None, reject_reasoning: bool = False) -> None:
        self.mode = mode
        self.model_id = model_id
        self.ctx = ctx
        self.reject_reasoning = reject_reasoning
        self.last_chat_body: dict[str, Any] | None = None
        parent = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: Any) -> None:
                return

            def _send(self, code: int, obj: dict[str, Any]) -> None:
                raw = json.dumps(obj).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:
                if parent.mode == "lmstudio" and self.path == "/api/v0/models":
                    row: dict[str, Any] = {"id": parent.model_id, "state": "loaded"}
                    if parent.ctx is not None:
                        row["loaded_context_length"] = parent.ctx
                    self._send(200, {"data": [row]})
                    return
                if parent.mode == "ollama" and self.path == "/api/ps":
                    row = {"name": parent.model_id}
                    if parent.ctx is not None:
                        row["context_length"] = parent.ctx
                    self._send(200, {"models": [row]})
                    return
                if parent.mode == "llamacpp" and self.path == "/props":
                    self._send(200, {"default_generation_settings": {"n_ctx": parent.ctx or 8192}})
                    return
                if self.path == "/v1/models":
                    self._send(200, {"data": [{"id": parent.model_id}]})
                    return
                self._send(404, {"error": "not found"})

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                parent.last_chat_body = body
                if parent.reject_reasoning and "reasoning_effort" in body:
                    self._send(400, {"error": "unknown field reasoning_effort"})
                    return
                self._send(
                    200,
                    {
                        "choices": [
                            {
                                "message": {"content": '<think>short thought</think>{"summary":"ok","items":[]}'},
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {"prompt_tokens": 120, "completion_tokens": 45},
                    },
                )

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    @property
    def api_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1"

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


class TestBackendsAndPlanner(unittest.TestCase):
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

    def test_tier_classification_and_tier_l_only_deep_lock(self) -> None:
        # 100%-VRAM-resident S / M / L tier classification
        self.assertEqual(classify_capability_tier("qwen2.5-coder-7b-instruct", 8192), "S")
        self.assertEqual(classify_capability_tier("llama-3.1-8b-instruct", 16384), "S")
        self.assertEqual(classify_capability_tier("gemma-4-e4b-it", 24576), "S")
        self.assertEqual(classify_capability_tier("qwen2.5-14b-instruct", 32768), "M")
        self.assertEqual(classify_capability_tier("gemma-4-26b-a4b-it", 49152), "M")
        self.assertEqual(classify_capability_tier("qwen3-32b-q4", 49152), "L")
        self.assertEqual(classify_capability_tier("gemma-4-26b-a4b-it", 65536), "M")
        self.assertEqual(classify_capability_tier("qwen3.8-27b-q4", 65536), "L")
        self.assertEqual(classify_capability_tier("llama-3.3-70b-instruct", 65536), "L")

        # allow_deep=True is strictly locked to Tier L ONLY
        self.assertFalse(TIER_SEED_DEFAULTS["S"]["allow_deep"])
        self.assertFalse(TIER_SEED_DEFAULTS["M"]["allow_deep"])
        self.assertTrue(TIER_SEED_DEFAULTS["L"]["allow_deep"])

        # parse_param_billions returns clean float | None (no MoE heuristics)
        self.assertIsNone(parse_param_billions("mistral-nemo"))
        self.assertEqual(parse_param_billions("gemma-4-e4b-it"), 4.0)
        self.assertEqual(parse_param_billions("custom-alias", params_string="26B-A4B"), 26.0)
        self.assertEqual(classify_capability_tier("custom-alias", 16384), "S")

    def test_auto_discovery_lmstudio_ollama_llamacpp(self) -> None:
        s1 = _MockBackendServer("lmstudio", "qwen3-8b-q4", 8192)
        try:
            prof = discover_backend(api_url=s1.api_url, backend="lmstudio")
            self.assertEqual((prof.state, prof.model_id, prof.context_length, prof.tier, prof.max_slots, prof.allow_deep), ("ONLINE_READY", "qwen3-8b-q4", 8192, "S", 1, False))
        finally:
            s1.close()

        s2 = _MockBackendServer("ollama", "qwen2.5-coder:14b", 32768)
        try:
            prof = discover_backend(api_url=s2.api_url, backend="ollama")
            self.assertEqual((prof.state, prof.tier, prof.max_slots, prof.allow_deep), ("ONLINE_READY", "M", 2, False))
        finally:
            s2.close()

        s3 = _MockBackendServer("llamacpp", "gemma-3-12b-it", 16384)
        try:
            prof = discover_backend(api_url=s3.api_url, backend="llamacpp")
            self.assertEqual((prof.state, prof.context_length, prof.tier, prof.allow_deep), ("ONLINE_READY", 16384, "M", False))
        finally:
            s3.close()

        s4 = _MockBackendServer("lmstudio", "qwen3-32b-q4", 65536)
        try:
            prof = discover_backend(api_url=s4.api_url, backend="lmstudio")
            self.assertEqual((prof.state, prof.tier, prof.max_slots, prof.allow_deep), ("ONLINE_READY", "L", 3, True))
        finally:
            s4.close()

    def test_reasoning_fallback_and_ema_calibration(self) -> None:
        srv = _MockBackendServer("lmstudio", "qwen3-8b", 16384, reject_reasoning=True)
        try:
            prof = discover_backend(api_url=srv.api_url, backend="lmstudio")
            self.assertTrue(prof.is_thinking_model)
            res = chat_completion(prof, system_prompt="sys", user_prompt="hi", max_tokens=256, deep=False)
            self.assertEqual(res["content"], '{"summary":"ok","items":[]}')
            self.assertNotIn("reasoning_effort", srv.last_chat_body or {})
            update_profile_ema(prof, prompt_tokens=500, completion_tokens=100, elapsed_s=2.0)
            self.assertGreaterEqual(prof.samples, 1)
            self.assertGreater(prof.tg_tok_s, 10.0)
        finally:
            srv.close()

    def test_vram_speed_regime_guard_lock_and_hysteresis_recovery(self) -> None:
        pm = ModelProfile(
            "lmstudio", "http://127.0.0.1:1234/v1", "ONLINE_READY", "gemma-4-26b-a4b-it", 49152, "M",
            True, 1600.0, 55.0, 2, False, effective_slots=2,
        )
        # Sample 1 alone does not trip guard (requires >= 2 samples)
        update_profile_ema(pm, prompt_tokens=2000, completion_tokens=100, elapsed_s=8.0, obs_tg_direct=14.0, obs_pp_direct=200.0, now=1000.0)
        self.assertEqual(pm.vram_regime, "full_vram")

        # Sample 2 with tg < 25 or pp < 400 stamps degraded_offload & locks effective_slots=1 permanently
        update_profile_ema(pm, prompt_tokens=2000, completion_tokens=100, elapsed_s=8.0, obs_tg_direct=14.0, obs_pp_direct=200.0, now=1010.0)
        self.assertEqual(pm.vram_regime, "degraded_offload")
        self.assertEqual(pm.effective_slots, 1)
        self.assertEqual(get_effective_slots(pm, deep=False, now=3000.0), 1)

        # Hysteresis: tg=26 / pp=410 stays degraded_offload until >= 28 tg AND >= 450 pp
        pm.tg_tok_s, pm.pp_tok_s = 26.0, 410.0
        self.assertEqual(evaluate_vram_regime(pm), "degraded_offload")
        pm.tg_tok_s, pm.pp_tok_s = 32.0, 600.0
        self.assertEqual(evaluate_vram_regime(pm), "full_vram")
        self.assertEqual(get_effective_slots(pm, deep=False, now=3010.0), 2)

    def test_dynamic_context_budgets_and_tier_l_only_deep_handoff(self) -> None:
        small = ModelProfile("ollama", "http://127.0.0.1:11434/v1", "ONLINE_READY", "qwen2.5-coder-7b", 8192, "S", False, 1000.0, 55.0, 1, False)
        med = ModelProfile("lmstudio", "http://127.0.0.1:1234/v1", "ONLINE_READY", "qwen2.5-14b", 32768, "M", False, 1600.0, 55.0, 2, False)
        large = ModelProfile("lmstudio", "http://127.0.0.1:1234/v1", "ONLINE_READY", "qwen3-32b", 65536, "L", True, 1800.0, 50.0, 3, True)

        max_out, in_budget, _ = compute_context_budgets(small, deep=False)
        self.assertGreaterEqual(max_out, 512)
        self.assertLess(in_budget + max_out, 8192)

        # Both Tier S and Tier M gracefully hand off deep=True to cloud; Tier L allows it
        for p_no_deep in (small, med):
            plan_d = build_execution_plan(p_no_deep, prompt="deep audit", context_items=[], deep=True)
            self.assertFalse(plan_d.allowed)
            self.assertIn("Tier L", plan_d.handoff_reason or "")
        self.assertTrue(build_execution_plan(large, prompt="deep audit", context_items=[], deep=True).allowed)

        # Dynamic line-preserving chunking splits a ~28KB file cleanly on an 8k ctx model
        f_path = Path(self._tmp.name) / "big.py"
        f_path.write_text("\n".join(f"x_{i} = {i}  # line payload text" for i in range(900)) + "\n", encoding="utf-8")
        plan_std = build_execution_plan(small, prompt="summarize", context_items=[(f_path, None)], deep=False)
        self.assertTrue(plan_std.allowed)
        self.assertGreaterEqual(len(plan_std.chunks), 2)
        for ch in plan_std.chunks:
            self.assertLessEqual(ch.est_tokens, plan_std.single_shot_input_budget)

    def test_prefill_servo_decode_noise_gate_and_staged_timeout(self) -> None:
        now = 1000.0
        p4 = ModelProfile("lmstudio", "http://127.0.0.1:1234/v1", "ONLINE_READY", "qwen3-4b", 16384, "S", False, 1200.0, 110.0, 1, False, effective_slots=1)
        _, b4, _ = compute_context_budgets(p4, deep=False)
        self.assertEqual(compute_effective_chunk_cap(p4, input_budget=b4, deep=False, now=now), b4)

        pm = ModelProfile("lmstudio", "http://127.0.0.1:1234/v1", "ONLINE_READY", "gemma-4-26b-a4b-it", 49152, "M", True, 600.0, 35.0, 2, False, effective_slots=2)
        _, bm, _ = compute_context_budgets(pm, deep=False)
        cap0 = compute_effective_chunk_cap(pm, input_budget=bm, deep=False, now=now)
        for _ in range(5):
            update_profile_ema(pm, prompt_tokens=2000, completion_tokens=150, elapsed_s=7.0, workers=1, deep=False, now=now)
        self.assertEqual(compute_effective_chunk_cap(pm, input_budget=bm, deep=False, now=now), cap0)

        record_profile_timeout(pm, prompt_tokens=cap0, elapsed_s=75.0, workers=2, now=now)
        self.assertEqual(get_effective_slots(pm, deep=False, now=now + 1), 2)
        self.assertLess(pm.safe_chunk_tokens, cap0)

        p_ser = ModelProfile("lmstudio", "http://127.0.0.1:1234/v1", "ONLINE_READY", "ser-32b", 49152, "L", False, 600.0, 35.0, 2, True, effective_slots=2)
        record_profile_timeout(p_ser, prompt_tokens=4000, elapsed_s=65.0, workers=2, now=now)
        self.assertEqual(get_effective_slots(p_ser, deep=False, now=now + 1), 1)
        self.assertEqual(get_effective_slots(p_ser, deep=False, now=now + 901), 2)
        deep_out, deep_in, _ = compute_context_budgets(p_ser, deep=True)
        self.assertEqual(deep_out, 8192)
        self.assertEqual(compute_effective_chunk_cap(p_ser, input_budget=deep_in, deep=True, now=now), deep_in)

    def test_unborn_head_discovery_firewall_and_real_line_diff(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
            (repo / "calc.py").write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
            fake_key = "sk-" + "live1234567890abcdef1234"
            (repo / ".env").write_text(f"API_KEY={fake_key}\n", encoding="utf-8")
            (repo / "part.step").write_text("ISO-10303-21;\nEND-ISO-10303-21;\n", encoding="utf-8")
            subprocess.run(["git", "add", "calc.py", ".env", "part.step"], cwd=repo, check=True)

            changed = discover_changed_files(repo)
            self.assertEqual([p.name for p in changed], ["calc.py"])
            diff_txt = capture_git_diff(repo)
            self.assertIn("return a - b", diff_txt)
            self.assertNotIn(fake_key, diff_txt)
            self.assertNotIn("ISO-10303-21", diff_txt)

            secs = format_diff_with_real_lines(diff_txt)
            self.assertEqual(len(secs), 1)
            self.assertEqual(secs[0][0], "calc.py")
            self.assertTrue(any(ln.startswith("2: +    return a - b") for ln in secs[0][1]))

    def test_bounded_recovery_900s_expiry_and_single_shot_draft(self) -> None:
        now = 2000.0
        pm = ModelProfile("lmstudio", "http://127.0.0.1:59991/v1", "ONLINE_READY", "gemma-4-26b-a4b-it", 49152, "M", True, 600.0, 35.0, 2, False, effective_slots=2)
        record_profile_timeout(pm, prompt_tokens=9000, elapsed_s=55.0, now=now)
        self.assertGreater(pm.safe_chunk_tokens, 0)
        for i in range(1, 26):
            update_profile_ema(pm, prompt_tokens=2400, completion_tokens=400, elapsed_s=14.0, now=now + i * 20)
        self.assertEqual(pm.timeout_ceiling, 0)
        self.assertEqual(pm.safe_chunk_tokens, 0)

        # single_shot=True scales smoothly via Law 2 (pp_tok_s * 30s)
        pm.safe_chunk_tokens = 2477
        pm.pp_tok_s = 600.0
        _, bm, _ = compute_context_budgets(pm, deep=False)
        self.assertEqual(compute_effective_chunk_cap(pm, input_budget=bm, deep=False, single_shot=True, now=now), 18000)
        pl = ModelProfile("lmstudio", "http://127.0.0.1:59993/v1", "ONLINE_READY", "qwen3-72b", 131072, "L", True, 800.0, 40.0, 3, True, effective_slots=3)
        _, bl, _ = compute_context_budgets(pl, deep=False)
        self.assertEqual(compute_effective_chunk_cap(pl, input_budget=bl, deep=False, single_shot=True, now=now), 24000)
        pl_fast = ModelProfile("lmstudio", "http://127.0.0.1:59993/v1", "ONLINE_READY", "qwen3-32b", 131072, "L", True, 2500.0, 70.0, 3, True, effective_slots=3)
        _, blf, _ = compute_context_budgets(pl_fast, deep=False)
        self.assertEqual(compute_effective_chunk_cap(pl_fast, input_budget=blf, deep=False, single_shot=True, now=now), 75000)

        # discover_backend auto-expires >=900s stale timeout_ceiling + safe_chunk_tokens from disk (keyed by runtime_sig)
        srv = _MockBackendServer("lmstudio", "gemma-4-26b-a4b-it", 49152)
        try:
            p0 = discover_backend(api_url=srv.api_url, backend="lmstudio")
            cache_p = Path(os.environ["APPRENTICE_CACHE_DIR"]) / "profiles.json"
            cache_p.parent.mkdir(parents=True, exist_ok=True)
            cache_p.write_text(json.dumps({p0.cache_key(): {"safe_chunk_tokens": 2477, "timeout_ceiling": 7580, "timeout_ceiling_at": time.time() - 1000.0}}), encoding="utf-8")
            prof = discover_backend(api_url=srv.api_url, backend="lmstudio")
            self.assertEqual(prof.safe_chunk_tokens, 0)
            self.assertEqual(prof.timeout_ceiling, 0)
        finally:
            srv.close()

    def test_cache_key_isolation_pp_unfreeze_and_calibrate_reset(self) -> None:
        state = {"quant": "Q4_K_M", "size_vram": 0, "size": 10_000}

        class H(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: Any) -> None:
                return

            def _send(self, obj: dict[str, Any]) -> None:
                raw = json.dumps(obj).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:
                if self.path == "/api/v0/models":
                    self._send({"data": [{"id": "gemma-4-26b-a4b-it", "state": "loaded", "loaded_context_length": 49152, "quantization": state["quant"]}]})
                elif self.path == "/api/ps":
                    self._send({"models": [{"name": "gemma-4-26b-a4b-it", "context_length": 49152, "size": state["size"], "size_vram": state["size_vram"]}]})
                else:
                    self._send({"data": [{"id": "gemma-4-26b-a4b-it"}]})

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                self.rfile.read(length)
                time.sleep(0.15)
                p_tok = max(30, length // 3)
                self._send({"choices": [{"message": {"content": "[1,2]"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": p_tok, "completion_tokens": 25}})

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        url = f"http://127.0.0.1:{srv.server_address[1]}/v1"
        old_slots = os.environ.get("APPRENTICE_SLOTS")
        try:
            p_q4 = discover_backend(api_url=url, backend="lmstudio")
            state["quant"] = "Q8_0"
            p_q8 = discover_backend(api_url=url, backend="lmstudio")
            self.assertNotEqual(p_q4.cache_key(), p_q8.cache_key())

            os.environ["APPRENTICE_SLOTS"] = "1"
            p_s1 = discover_backend(api_url=url, backend="lmstudio")
            os.environ["APPRENTICE_SLOTS"] = "2"
            p_s2 = discover_backend(api_url=url, backend="lmstudio")
            self.assertNotEqual(p_s1.cache_key(), p_s2.cache_key())
            os.environ.pop("APPRENTICE_SLOTS", None)

            p_cpu = discover_backend(api_url=url, backend="ollama")
            state["size_vram"] = 10_000
            p_gpu = discover_backend(api_url=url, backend="ollama")
            self.assertNotEqual(p_cpu.cache_key(), p_gpu.cache_key())

            with mock.patch("apprentice.backends._detect_hw_fingerprint", return_value="deadbeef"):
                p_hw_a = discover_backend(api_url=url, backend="lmstudio")
            with mock.patch("apprentice.backends._detect_hw_fingerprint", return_value="cafebabe"):
                p_hw_b = discover_backend(api_url=url, backend="lmstudio")
            self.assertNotEqual(p_hw_a.cache_key(), p_hw_b.cache_key())

            p_cal = discover_backend(api_url=url, backend="lmstudio")
            p_cal.pp_tok_s, p_cal.tg_tok_s, p_cal.samples = 110.0, 9.0, 12
            p_cal.safe_chunk_tokens, p_cal.timeout_ceiling, p_cal.vram_regime = 2048, 3000, "degraded_offload"
            cal_res = calibrate_profile(p_cal)
            self.assertTrue(cal_res["ok"])
            self.assertGreater(p_cal.pp_tok_s, 1000.0)
            self.assertGreaterEqual(p_cal.samples, 2)
            self.assertEqual(p_cal.vram_regime, "full_vram")
            self.assertEqual(p_cal.safe_chunk_tokens, 0)
        finally:
            if old_slots is None:
                os.environ.pop("APPRENTICE_SLOTS", None)
            else:
                os.environ["APPRENTICE_SLOTS"] = old_slots
            srv.shutdown()
            srv.server_close()

        pm = ModelProfile("lmstudio", "http://127.0.0.1:1234/v1", "ONLINE_READY", "gemma-4-26b-a4b-it", 49152, "M", True, 600.0, 47.0, 2, False, samples=1, effective_slots=2)
        update_profile_ema(pm, prompt_tokens=200, completion_tokens=40, elapsed_s=1.0, obs_pp_direct=1200.0, obs_tg_direct=55.0, workers=1, now=3010.0)
        self.assertGreater(pm.pp_tok_s, 800.0)
        self.assertGreater(pm.tg_tok_s, 47.0)

    def test_proxy_bypass_redirect_lifecycle_file_guard_and_ctx_truncation(self) -> None:
        class RedirectHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: Any) -> None:
                return

            def do_GET(self) -> None:
                if self.path == "/redir":
                    self.send_response(302)
                    self.send_header("Location", "http://example.com/steal")
                    self.end_headers()
                    return
                body = json.dumps({"ok": True}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self) -> None:
                ln = int(self.headers.get("Content-Length") or 0)
                self.rfile.read(ln)
                body = json.dumps({
                    "choices": [{"message": {"content": '{"summary":"x","items":[]}'}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 120, "completion_tokens": 15},
                }).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), RedirectHandler)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{srv.server_address[1]}"
        old_proxy = os.environ.get("HTTP_PROXY")
        os.environ["HTTP_PROXY"] = "http://127.0.0.1:1"
        try:
            self.assertEqual(http_json(f"{base}/ok"), {"ok": True})
            with self.assertRaises(SafetyFirewallError):
                http_json(f"{base}/redir")
            prof = ModelProfile("ollama", f"{base}/v1", "ONLINE_READY", "qwen3-8b", 16384, "S", False, 1000.0, 55.0, 1, False)
            big_prompt = "def fn(): return 1\n" * 600
            comp = chat_completion(prof, system_prompt="sys", user_prompt=big_prompt, max_tokens=128)
            self.assertTrue(comp["context_truncated_by_server"])
        finally:
            if old_proxy is None:
                os.environ.pop("HTTP_PROXY", None)
            else:
                os.environ["HTTP_PROXY"] = old_proxy
            srv.shutdown()
            srv.server_close()

        old_cmd = os.environ.get("APPRENTICE_CMD_START")
        os.environ["APPRENTICE_CMD_START"] = "nonexistent_apprentice_bin_xyz --profile {profile}"
        try:
            for bad_name in ("foo --evil", "--evil-flag"):
                bad_p = run_lifecycle_action("start", profile_name=bad_name, user_confirmed=True)
                self.assertFalse(bad_p["ok"])
                self.assertIn("INVALID_PROFILE", bad_p["error"])
            miss_b = run_lifecycle_action("start", profile_name="dev-1", user_confirmed=True)
            self.assertFalse(miss_b["ok"])
            self.assertIn("failed", miss_b["error"].lower())
        finally:
            if old_cmd is None:
                os.environ.pop("APPRENTICE_CMD_START", None)
            else:
                os.environ["APPRENTICE_CMD_START"] = old_cmd

        with tempfile.TemporaryDirectory() as td:
            big_log = Path(td) / "huge.log"
            big_log.write_text("line\n" * 200, encoding="utf-8")
            prev_const = pl_mod.MAX_FILE_READ_BYTES
            pl_mod.MAX_FILE_READ_BYTES = 256
            try:
                prof = ModelProfile("lmstudio", "http://127.0.0.1:1234/v1", "ONLINE_READY", "qwen3-8b", 16384, "S", False, 1000.0, 55.0, 1, False)
                plan_big = build_execution_plan(prof, prompt="map", context_items=[(big_log, None)], repo_root=Path(td))
                self.assertFalse(plan_big.allowed)
                self.assertIn("FILE_TOO_LARGE", plan_big.handoff_reason or "")
                self.assertTrue(build_execution_plan(prof, prompt="map", context_items=[(big_log, (1, 10))], repo_root=Path(td)).allowed)
            finally:
                pl_mod.MAX_FILE_READ_BYTES = prev_const

        diff_eof = "diff --git a/a.py b/a.py\n@@ -1,2 +1,2 @@\n line1\n+line2\n\\ No newline at end of file\n"
        secs = format_diff_with_real_lines(diff_eof)
        self.assertEqual(len(secs), 1)
        self.assertFalse(any("No newline" in ln for ln in secs[0][1]))

        with tempfile.TemporaryDirectory() as td:
            base_td = Path(td)
            repo = base_td / "repo"
            repo.mkdir()
            outside = base_td / "outside_secret.py"
            outside.write_text("SECRET = 1\n", encoding="utf-8")
            subprocess.run(["git", "-C", str(repo), "init", "-q"], check=False)
            (repo / ".apprentice.json").write_text(json.dumps({"forbidden_segments": ["client_vault"]}), encoding="utf-8")
            (repo / "client_vault").mkdir()
            (repo / "client_vault" / "private.py").write_text("X = 1\n", encoding="utf-8")
            try_file_symlink(outside, repo / "escape_link.py")
            (repo / "safe.py").write_text("OK = 1\n", encoding="utf-8")
            chg_f = discover_changed_files(repo)
            self.assertIn("safe.py", {p.name for p in chg_f})
            self.assertNotIn("outside_secret.py", {p.name for p in chg_f})
            self.assertNotIn("private.py", {p.name for p in chg_f})

    def test_slots_cap_bpt_ema_outline_sieve_and_hunk(self) -> None:
        class _OneSlotLlama(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: Any) -> None:
                return

            def do_GET(self) -> None:
                if self.path == "/props":
                    code, body = 200, json.dumps({"default_generation_settings": {"n_ctx": 32768}, "total_slots": 1}).encode()
                elif self.path == "/v1/models":
                    code, body = 200, json.dumps({"data": [{"id": "qwen3-32b"}]}).encode()
                else:
                    code, body = 404, b"{}"
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self) -> None:
                ln = int(self.headers.get("Content-Length") or 0)
                self.rfile.read(ln)
                body = json.dumps({
                    "choices": [{"message": {"content": '{"summary":"ok","items":[]}'}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 600, "completion_tokens": 40},
                }).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _OneSlotLlama)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            prof = discover_backend(api_url=f"http://127.0.0.1:{srv.server_address[1]}/v1")
            self.assertEqual((prof.tier, prof.max_slots), ("M", 1))
            chat_completion(prof, system_prompt="sys", user_prompt="a" * 2400, max_tokens=64, timeout_s=5.0)
            self.assertGreater(prof.bytes_per_token, 3.1)
        finally:
            srv.shutdown()
            srv.server_close()

        with tempfile.TemporaryDirectory() as td:
            p_py = Path(td) / "mod.py"
            p_py.write_text('LIMIT = 10\n\nclass Box:\n    def open(self):\n        return 1\n\ndef run(a, b):\n    """Run job."""\n    return a + b\n', encoding="utf-8")
            ol = build_code_outline(p_py, repo_root=Path(td))
            self.assertEqual(ol["file"], "mod.py")
            self.assertTrue(any("LIMIT" in x for x in ol["items"]))
            self.assertTrue(any("class Box" in x and "open(" in x for x in ol["items"]))
            self.assertTrue(any("def run(a, b)" in x for x in ol["items"]))

            p_md = Path(td) / "doc.md"
            p_md.write_text("# Title\ntext\n## Section A\n", encoding="utf-8")
            self.assertEqual(len(build_code_outline(p_md, repo_root=Path(td))["items"]), 2)

            p_log = Path(td) / "app.log"
            p_log.write_text("2026-11-21T01:00:00Z INFO ok id=1\n" * 50 + "2026-11-21T01:01:00Z ERROR boom\n", encoding="utf-8")
            sv = sieve_log_text(p_log, repo_root=Path(td))
            self.assertEqual(sv["flagged_lines"], 1)
            self.assertTrue(any("ERROR boom" in x for x in sv["items"]))
            self.assertTrue(any("[x50]" in x for x in sv["items"]))

            lat_log = Path(td) / "latency.log"
            lat_log.write_text(
                "2026-11-21T10:00:01Z INFO req=deadbeef01 sha256=ok latency=12.5ms\n"
                "2026-11-21 10:00:02.123 INFO req=CAFEBABE99 sha256=ok latency=99.1ms\n"
                "2026-11-21T10:00:03Z INFO req=0123456789abcdef sha256=ok latency=0.25ms\n",
                encoding="utf-8",
            )
            sv_lat = sieve_log_text(lat_log, repo_root=Path(td))
            self.assertEqual(sv_lat["unique_shapes"], 1)
            self.assertTrue(any("[x3]" in x for x in sv_lat["items"]))

            big_log = Path(td) / "tail_big.log"
            big_log.write_text(
                "2026-11-21T01:00:00Z FAILED early_test_drain - TimeoutError: 15000ms\n"
                + "".join(f"2026-11-21T01:00:00Z WARNING deprecated #{i}\n" for i in range(1, 200))
                + "".join(f"2026-11-21T01:00:00Z INFO row={i:06d} pad=abcdefghijklmnopqrstuvwxyz\n" for i in range(201, 6000))
                + "2026-11-21T01:05:00Z ERROR final_boom\n",
                encoding="utf-8",
            )
            # Full-stream (<=16MB): catches BOTH early failure (L1) AND final crash (L6000), immune to 199 early warnings!
            sv_full = sieve_log_text(big_log, repo_root=Path(td))
            self.assertFalse(sv_full["tail_only"])
            self.assertEqual(sv_full["coverage"], "complete")
            self.assertTrue(any("early_test_drain" in it for it in sv_full["items"]))
            self.assertTrue(any(it.startswith("L6000:") and "final_boom" in it for it in sv_full["items"]))
            # Tail fallback (>stream_cap): preserves tail_only=True, partial coverage, and exact L6000 offset
            sv_tail = sieve_log_text(big_log, repo_root=Path(td), stream_cap=256 * 1024)
            self.assertTrue(sv_tail["tail_only"])
            self.assertEqual(sv_tail["coverage"], "partial")
            self.assertTrue(any(it.startswith("L6000:") and "final_boom" in it for it in sv_tail["items"]))
            # Single-line giant JSONL & 500-error storm (head+tail preserved + partial coverage)
            one_ln = Path(td) / "one_line.jsonl"
            one_ln.write_text('{"ERROR":true,"blob":"' + ("x" * 300_000) + '"}\n', encoding="utf-8")
            self.assertTrue(any("ERROR" in it for it in sieve_log_text(one_ln, repo_root=Path(td))["items"]))
            storm = Path(td) / "storm.log"
            storm.write_text("".join(f"ERROR transient #{i}\n" for i in range(100)) + "CRITICAL final_crash\n", encoding="utf-8")
            sv_storm = sieve_log_text(storm, repo_root=Path(td))
            self.assertEqual(sv_storm["coverage"], "partial")
            self.assertTrue(any("transient #0" in it for it in sv_storm["items"]) and any("final_crash" in it for it in sv_storm["items"]))

            old_lim = ext_mod.MAX_FILE_READ_BYTES
            ext_mod.MAX_FILE_READ_BYTES = 100
            try:
                with self.assertRaises(ValueError) as cm:
                    build_code_outline(p_py, repo_root=Path(td))
                self.assertIn("FILE_TOO_LARGE", str(cm.exception))
            finally:
                ext_mod.MAX_FILE_READ_BYTES = old_lim

            rep_py = Path(td) / "rep.py"
            rep_py.write_text(
                "def phase1_init():\n    return 1\n"
                "def phase2_run():\n    return 2\n"
                "def phase3_clean():\n    return 3\n"
                "def phase4_done():\n    return 4\n"
                + "".join(f'def handle_v{i}(x):\n    """Helper {i}."""\n    return x + {i}\n' for i in range(1, 56))
                + 'def tail_sentinel(flag):\n    """Must stay visible."""\n    return bool(flag)\n',
                encoding="utf-8",
            )
            ol_full = build_code_outline(rep_py, repo_root=Path(td), include_doc=True)
            self.assertTrue(any("handle_v1..55 (55 similar)" in x for x in ol_full["items"]))
            self.assertTrue(any("tail_sentinel" in x and "Must stay visible." in x for x in ol_full["items"]))
            for ph in ("phase1_init", "phase2_run", "phase3_clean", "phase4_done"):
                self.assertTrue(any(ph in x for x in ol_full["items"]), f"False collapse on {ph}")
            ol_nodoc = build_code_outline(rep_py, repo_root=Path(td), include_doc=False)
            self.assertTrue(any("tail_sentinel(flag)" in x and "Must stay visible." not in x for x in ol_nodoc["items"]))

    def test_chat_completion_response_format_and_400_fallback(self) -> None:
        prof = ModelProfile("lmstudio", "http://127.0.0.1:1234/v1", "ONLINE_READY", "qwen3-32b", 65536, "L", True, 1800.0, 50.0, 3, True)
        rf = {"type": "json_schema", "json_schema": {"name": "t", "strict": True, "schema": {"type": "object"}}}
        seen: list[dict] = []

        def _fake_http(_url, payload=None, **_kw):
            seen.append(dict(payload or {}))
            if "response_format" in (payload or {}) and len(seen) == 1:
                raise RuntimeError("HTTP 400 from http://127.0.0.1:1234/v1/chat/completions: unsupported response_format")
            if "reasoning_effort" in (payload or {}) and len(seen) == 2:
                raise RuntimeError("HTTP 400 from http://127.0.0.1:1234/v1/chat/completions: unsupported reasoning_effort")
            return {"choices": [{"message": {"content": '{"summary":"ok","items":[],"open_questions":[]}'}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 50, "completion_tokens": 20}}

        with mock.patch("apprentice.backends.http_json", side_effect=_fake_http):
            res = chat_completion(prof, system_prompt="sys", user_prompt="hi", max_tokens=256, deep=False, response_format=rf)
            self.assertEqual((res["finish_reason"], len(seen)), ("stop", 3))
            self.assertIn("response_format", seen[0])
            self.assertNotIn("response_format", seen[1])
            self.assertNotIn("reasoning_effort", seen[2])

            seen.clear()
            chat_completion(prof, system_prompt="sys", user_prompt="hi", max_tokens=256, deep=True, response_format=rf)
            # Wave 4: deep=True keeps strict response_format ON first, falling back cleanly on HTTP 400 while preserving high reasoning.
            self.assertIn("response_format", seen[0])
            self.assertEqual(seen[0].get("reasoning_effort"), "high")
            self.assertNotIn("response_format", seen[1])
            self.assertEqual(seen[1].get("reasoning_effort"), "high")

        # Explicit deep reasoning_effort ("low") steps up to "high" on 400, then drops reasoning_effort if "high" also 400s.
        seen_eff: list[dict] = []

        def _fake_eff_http(_url, payload=None, **_kw):
            seen_eff.append(dict(payload or {}))
            if "reasoning_effort" in (payload or {}):
                raise RuntimeError(f"HTTP 400: unsupported reasoning_effort {payload.get('reasoning_effort')!r}")
            return {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 40, "completion_tokens": 10}}

        with mock.patch("apprentice.backends.http_json", side_effect=_fake_eff_http):
            res_eff = chat_completion(prof, system_prompt="sys", user_prompt="hi", max_tokens=128, deep=True, reasoning_effort="low")
            self.assertEqual(res_eff["finish_reason"], "stop")
            self.assertEqual([b.get("reasoning_effort") for b in seen_eff], ["low", "high", None])

        # Cross-family resolve_reasoning_effort matrix (Qwen4/none, Harmony/low, minimal, no-toggle, non-thinking, fail-safe).
        p_harm = ModelProfile("lmstudio", "http://127.0.0.1:1234/v1", "ONLINE_READY", "gpt-oss-20b", 49152, "L", True, 1800.0, 70.0, 2, True, reasoning_off_value="low")
        p_min = ModelProfile("llamacpp", "http://127.0.0.1:8080/v1", "ONLINE_READY", "min-think-32b", 49152, "L", True, 1800.0, 70.0, 2, True, reasoning_off_value="minimal")
        p_notog = ModelProfile("llamacpp", "http://127.0.0.1:8080/v1", "ONLINE_READY", "obs-think-32b", 49152, "L", True, 1800.0, 70.0, 2, True, reasoning_off_value="")
        p_inst = ModelProfile("llamacpp", "http://127.0.0.1:8080/v1", "ONLINE_READY", "qwen3-coder-30b", 49152, "L", False, 1800.0, 70.0, 2, True, reasoning_off_value="none")

        self.assertEqual(bk.resolve_reasoning_effort(prof, deep=False, reasoning_effort="low"), "none")
        self.assertEqual(bk.resolve_reasoning_effort(prof, deep=True, reasoning_effort="low"), "low")
        self.assertEqual(bk.resolve_reasoning_effort(prof, deep=True, reasoning_effort=None), "high")
        self.assertEqual(bk.resolve_reasoning_effort(prof, deep=True, reasoning_effort="none"), "high")
        self.assertEqual(bk.resolve_reasoning_effort(prof, deep=True, reasoning_effort="off"), "high")
        self.assertEqual(bk.resolve_reasoning_effort(p_harm, deep=False, reasoning_effort="low"), "low")
        self.assertEqual(bk.resolve_reasoning_effort(p_harm, deep=True, reasoning_effort="low"), "high")
        self.assertEqual(bk.resolve_reasoning_effort(p_min, deep=False), "minimal")
        self.assertEqual(bk.resolve_reasoning_effort(p_min, deep=True, reasoning_effort="low"), "low")
        self.assertIsNone(bk.resolve_reasoning_effort(p_notog, deep=True, reasoning_effort="low"))
        self.assertIsNone(bk.resolve_reasoning_effort(p_inst, deep=True, reasoning_effort="low"))

        seen_wire: list[dict] = []

        def _fake_wire_http(_url, payload=None, **_kw):
            seen_wire.append(dict(payload or {}))
            return {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 40, "completion_tokens": 10}}

        with mock.patch("apprentice.backends.http_json", side_effect=_fake_wire_http):
            chat_completion(prof, system_prompt="sys", user_prompt="hi", max_tokens=128, deep=False, reasoning_effort="low")
            chat_completion(p_harm, system_prompt="sys", user_prompt="hi", max_tokens=128, deep=True, reasoning_effort="low")
            chat_completion(p_notog, system_prompt="sys", user_prompt="hi", max_tokens=128, deep=True, reasoning_effort="low")
            self.assertEqual([b.get("reasoning_effort") for b in seen_wire], ["none", "high", None])

    def test_v1_capability_discovery_cache_merge_and_reasoning_tags(self) -> None:
        v1_payload = {
            "models": [
                {"type": "embedding", "key": "nomic-embed", "loaded_instances": [{"id": "nomic-embed", "config": {"context_length": 2048}}]},
                {
                    "type": "llm", "key": "custom-quant-26b", "quantization": {"name": "IQ4_NL"},
                    "loaded_instances": [{"id": "custom-quant-26b", "config": {"context_length": 49152, "parallel": 1}}],
                    "capabilities": {"reasoning": {"allowed_options": ["off", "on"], "default": "on"}},
                },
                {
                    "type": "llm", "key": "qwen3-coder-30b-a3b-instruct", "quantization": {"name": "Q4_K_M"},
                    "loaded_instances": [{"id": "qwen3-coder-30b-a3b-instruct", "config": {"context_length": 49152, "parallel": 2}}],
                    "capabilities": {"vision": False, "trained_for_tool_use": True},
                },
            ]
        }
        with mock.patch("apprentice.backends.http_json", return_value=v1_payload):
            p1 = discover_backend(api_url="http://127.0.0.1:1234/v1")
            self.assertEqual((p1.state, p1.model_id, p1.is_thinking_model, p1.max_slots), ("ONLINE_READY", "custom-quant-26b", True, 1))
            self.assertIn("sslots=1", p1.runtime_sig)
            bk._persist_profile(ModelProfile(**{**p1.__dict__, "is_thinking_model": False}))
            self.assertTrue(discover_backend(api_url="http://127.0.0.1:1234/v1").is_thinking_model)

            with mock.patch.dict(os.environ, {"APPRENTICE_MODEL": "qwen3-coder-30b-a3b-instruct"}):
                p2 = discover_backend(api_url="http://127.0.0.1:1234/v1")
                self.assertEqual((p2.model_id, p2.is_thinking_model, p2.max_slots), ("qwen3-coder-30b-a3b-instruct", False, 2))
                bk._persist_profile(ModelProfile(**{**p2.__dict__, "is_thinking_model": True}))
                self.assertFalse(discover_backend(api_url="http://127.0.0.1:1234/v1").is_thinking_model)

        srv = _MockBackendServer("ollama", "gemma-4-26b-a4b-it", 49152)
        try:
            p_ol = discover_backend(api_url=srv.api_url)
            self.assertTrue(p_ol.is_thinking_model)
            bk._persist_profile(ModelProfile(**{**p_ol.__dict__, "is_thinking_model": False}))
            self.assertTrue(discover_backend(api_url=srv.api_url).is_thinking_model)
        finally:
            srv.close()

        prof = ModelProfile("llamacpp", "http://127.0.0.1:8080/v1", "ONLINE_READY", "gemma-4-26b-a4b-it", 65536, "L", True, 1000.0, 65.0, 2, True)
        with mock.patch("apprentice.backends.http_json", return_value={"choices": [{"message": {"content": "<|thought|>step<|thought|>400", "reasoning": ""}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 50, "completion_tokens": 20}}):
            r_tag = chat_completion(prof, system_prompt="sys", user_prompt="q", max_tokens=128, deep=True)
            self.assertEqual((r_tag["saw_thinking"], r_tag["content"]), (True, "400"))

        with mock.patch("apprentice.backends.http_json", return_value={"choices": [{"message": {"content": "400", "reasoning": "computed"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 50, "completion_tokens": 20}}):
            r_alt = chat_completion(prof, system_prompt="sys", user_prompt="q", max_tokens=128, deep=True)
            self.assertEqual((r_alt["saw_thinking"], r_alt["content"]), (True, "400"))

    def test_harmony_reasoning_control_observed_thinking_and_fallback(self) -> None:
        v1_payload = {
            "models": [
                {
                    "type": "llm", "key": "gpt-oss-20b", "quantization": {"name": "MXFP4"}, "params_string": "20B",
                    "loaded_instances": [{"id": "gpt-oss-20b", "config": {"context_length": 49152, "parallel": 2}}],
                    "capabilities": {"vision": False, "trained_for_tool_use": True},
                },
                {
                    "type": "llm", "key": "harmony-tiered-20b", "quantization": {"name": "MXFP4"}, "params_string": "20B",
                    "loaded_instances": [{"id": "harmony-tiered-20b", "config": {"context_length": 49152, "parallel": 2}}],
                    "capabilities": {"reasoning": {"allowed_options": ["low", "medium", "high"], "default": "medium"}},
                },
            ]
        }
        with mock.patch("apprentice.backends.http_json", return_value=v1_payload):
            p_oss = discover_backend(api_url="http://127.0.0.1:1234/v1")
            self.assertEqual((p_oss.model_id, p_oss.is_thinking_model, p_oss.observed_thinking, p_oss.reasoning_off_value), ("gpt-oss-20b", False, False, ""))

        seen_bodies: list[dict] = []

        def _fake_oss_chat(url: str, *, payload: dict | None = None, timeout_s: float = 10.0) -> dict:
            seen_bodies.append(dict(payload or {}))
            return {
                "choices": [{"message": {"content": "OK", "reasoning_content": "checking"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 120, "completion_tokens": 40, "completion_tokens_details": {"reasoning_tokens": 35}},
            }

        with mock.patch("apprentice.backends.http_json", side_effect=_fake_oss_chat):
            res = chat_completion(p_oss, system_prompt="sys", user_prompt="u", max_tokens=128, deep=False)
            self.assertTrue(res["saw_thinking"])
            self.assertNotIn("reasoning_effort", seen_bodies[0])

        with mock.patch("apprentice.backends.http_json", return_value=v1_payload):
            p_oss2 = discover_backend(api_url="http://127.0.0.1:1234/v1")
            self.assertEqual((p_oss2.is_thinking_model, p_oss2.observed_thinking, p_oss2.reasoning_off_value), (True, True, ""))

        seen_bodies.clear()
        with mock.patch("apprentice.backends.http_json", side_effect=_fake_oss_chat):
            chat_completion(p_oss2, system_prompt="sys", user_prompt="u", max_tokens=128, deep=False)
            self.assertNotIn("reasoning_effort", seen_bodies[0])

        with mock.patch("apprentice.backends.http_json", return_value=v1_payload), mock.patch.dict(os.environ, {"APPRENTICE_MODEL": "harmony-tiered-20b"}):
            p_tier = discover_backend(api_url="http://127.0.0.1:1234/v1")
            self.assertEqual((p_tier.is_thinking_model, p_tier.reasoning_off_value), (True, "low"))
        seen_bodies.clear()
        with mock.patch("apprentice.backends.http_json", side_effect=_fake_oss_chat):
            chat_completion(p_tier, system_prompt="sys", user_prompt="u", max_tokens=128, deep=False)
            chat_completion(p_tier, system_prompt="sys", user_prompt="u", max_tokens=128, deep=True)
            self.assertEqual([b.get("reasoning_effort") for b in seen_bodies], ["low", "high"])

        seen_400: list[dict] = []

        def _fake_400_step(url: str, *, payload: dict | None = None, timeout_s: float = 10.0) -> dict:
            seen_400.append(dict(payload or {}))
            if (payload or {}).get("reasoning_effort") == "none":
                raise RuntimeError("HTTP 400: Invalid 'reasoning_effort' value: 'none'. Supported values: low, medium, high.")
            return {
                "choices": [{"message": {"content": "<|channel|>analysis<|message|>plan<|end|><|start|>assistant<|channel|>final<|message|>{\"ok\":1}"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 50, "completion_tokens": 20},
            }

        p_raw = ModelProfile("llamacpp", "http://127.0.0.1:8080/v1", "ONLINE_READY", "gpt-oss-20b", 49152, "M", True, 2000.0, 90.0, 2, False)
        with mock.patch("apprentice.backends.http_json", side_effect=_fake_400_step):
            r_raw = chat_completion(p_raw, system_prompt="sys", user_prompt="u", max_tokens=128, deep=False)
            self.assertEqual([b.get("reasoning_effort") for b in seen_400], ["none", "low"])
            self.assertEqual((r_raw["saw_thinking"], r_raw["content"]), (True, '{"ok":1}'))

    def test_unified_kv_multi_slot_two_law_scaling_and_metadata_tiering(self) -> None:
        now = 4000.0
        for ctx in (4096, 8192, 16384, 24576, 32768, 49152, 65536, 131072):
            for slots in (1, 2, 3, 4):
                if slots > 1 and ctx < slots * 4096:
                    continue
                for pp in (450.0, 1600.0, 4000.0):
                    for kv_u in (True, False):
                        tier = "S" if (ctx <= 12288 or slots == 1) else ("L" if ctx >= 65536 else "M")
                        pm = ModelProfile("lmstudio" if kv_u else "ollama", "http://127.0.0.1:1234/v1", "ONLINE_READY", f"m-{ctx}", ctx, tier, True, pp, 50.0, slots, tier == "L", effective_slots=slots, kv_is_unified=kv_u, bytes_per_token=2.8)
                        max_out, in_b, _ = compute_context_budgets(pm, deep=False)
                        payload_b = max(768, in_b - 128)
                        cap_m = compute_effective_chunk_cap(pm, input_budget=payload_b, deep=False, multi_slot=(slots > 1), now=now)
                        if kv_u:
                            worst = (int(cap_m * 0.90) + max_out + 320 + 128) * slots
                            self.assertLessEqual(worst, ctx)
                        elif slots > 1 and pp >= 4000.0 and ctx in (24576, 32768, 49152):
                            self.assertGreater(cap_m, int(ctx / slots))
                        self.assertGreaterEqual(cap_m, 768)

        # Monotonicity across contexts
        caps_mono = []
        sd_m = TIER_SEED_DEFAULTS["M"]
        for ctx in (8192, 16384, 24576, 32768, 49152, 65536, 131072):
            pm = ModelProfile("lmstudio", "http://127.0.0.1:1234/v1", "ONLINE_READY", "qwen3-14b", ctx, "M", True, float(sd_m["pp_tok_s"]), float(sd_m["tg_tok_s"]), 2, False, effective_slots=2, kv_is_unified=True)
            _, in_b, _ = compute_context_budgets(pm, deep=False)
            caps_mono.append(compute_effective_chunk_cap(pm, input_budget=in_b - 128, deep=False, multi_slot=True, now=now))
        self.assertEqual(caps_mono, sorted(caps_mono))

        # 100%-VRAM classification matrix
        tier_cases = [
            ("qwen3-4b-q4", 8192, None, "S"),
            ("gemma-4-e2b-it", 16384, "E2B", "S"),
            ("gemma-4-e4b-it", 24576, "E4B", "S"),
            ("qwen3-8b-q4", 32768, "8B", "S"),
            ("phi-4-mini", 32768, "3.8B", "S"),
            ("mistral-nemo", 16384, "12B", "M"),
            ("qwen3-14b-q4", 24576, "14B", "M"),
            ("gemma-4-26b-a4b-it", 49152, "26B-A4B", "M"),
            ("qwen3.8-27b-q4", 49152, "27B", "M"),
            ("qwen3-32b-q4", 49152, "32B", "L"),
            ("gemma-4-31b-it", 49152, "31B", "L"),
            ("qwen3.6-35b-a3b", 49152, "35B-A3B", "L"),
            ("gemma-4-26b-a4b-it", 65536, "26B-A4B", "M"),
            ("qwen3.8-27b-q4", 65536, "27B", "L"),
            ("glm-4.7-flash", 65536, "30B-A3B", "L"),
            ("qwen3-32b-q6", 131072, "32B", "L"),
        ]
        for mid, ctx, pstr, exp in tier_cases:
            self.assertEqual(classify_capability_tier(mid, ctx, params_string=pstr), exp, f"Tier mismatch for {mid}")

        # Live backend metadata probe: LM Studio v1 + Ollama + llama.cpp kv_unified
        state = {"kv_gpu": True, "slots": 4, "params": "30B-A3B", "ctx": 65536, "llama_props": {"total_slots": 3, "kv_unified": False, "default_generation_settings": {"n_ctx": 32768}}}

        class MetaHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: Any) -> None:
                return

            def _send(self, obj: dict[str, Any]) -> None:
                raw = json.dumps(obj).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:
                if self.path == "/api/v1/models":
                    self._send({
                        "models": [{
                            "type": "llm", "key": "custom-alias", "params_string": state["params"],
                            "size_bytes": 13_600_000_000, "quantization": {"name": "IQ4_NL"},
                            "capabilities": {"reasoning": {"allowed_options": ["off", "on"]}},
                            "loaded_instances": [{"id": "custom-alias", "config": {"context_length": state["ctx"], "parallel": state["slots"], "offload_kv_cache_to_gpu": state["kv_gpu"]}}],
                        }]
                    })
                elif self.path == "/api/ps":
                    self._send({"models": [{"name": "mistral-nemo", "context_length": 32768, "size": 7_500_000_000, "size_vram": 7_500_000_000, "details": {"parameter_size": "12B", "quantization_level": "Q4_K_M"}}]})
                elif self.path == "/props":
                    self._send(state["llama_props"])
                else:
                    self._send({"data": [{"id": "qwen3-14b-q4"}]})

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), MetaHandler)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        url = f"http://127.0.0.1:{srv.server_address[1]}/v1"
        try:
            p_lm = discover_backend(api_url=url, backend="lmstudio")
            self.assertEqual((p_lm.tier, p_lm.max_slots, p_lm.kv_is_unified, p_lm.allow_deep), ("L", 3, True, True))
            self.assertIn("kvgpu=1", p_lm.runtime_sig)

            state["kv_gpu"] = False
            self.assertNotEqual(p_lm.cache_key(), discover_backend(api_url=url, backend="lmstudio").cache_key())

            state["params"], state["ctx"] = "E4B", 24576
            p_s = discover_backend(api_url=url, backend="lmstudio")
            self.assertEqual((p_s.tier, p_s.max_slots), ("S", 1))

            p_ol = discover_backend(api_url=url, backend="ollama")
            self.assertEqual((p_ol.tier, p_ol.kv_is_unified), ("M", False))

            p_ll = discover_backend(api_url=url, backend="llamacpp")
            self.assertEqual((p_ll.kv_is_unified, p_ll.max_slots), (False, 2))
        finally:
            srv.shutdown()
            srv.server_close()

    def test_vram_calibration_stress_and_salted_probe(self) -> None:
        def _sim_call(p: int, c: int, true_pp: float, true_tg: float, *, jitter: float = 0.0) -> float:
            return max(0.15, (0.25 + (p / true_pp) + (c / true_tg)) * (1.0 + jitter))

        def _mk(mid: str, ctx: int, tier: str, slots: int = 2) -> ModelProfile:
            sd = TIER_SEED_DEFAULTS[tier]
            return ModelProfile("lmstudio", "http://127.0.0.1:1234/v1", "ONLINE_READY", mid, ctx, tier, True, float(sd["pp_tok_s"]), float(sd["tg_tok_s"]), slots, bool(sd["allow_deep"]), effective_slots=slots)

        rng = random.Random(42)
        # 1) Fast 100%-VRAM (true 4000/77) converges smoothly & stays full_vram
        p1 = _mk("gemma-4-26b-a4b-it", 49152, "M", 2)
        for i, (pt, ct) in enumerate([(12000, 350), (1800, 180), (9500, 280), (3500, 420), (14000, 300), (2200, 150), (11000, 500), (6000, 250)]):
            update_profile_ema(p1, prompt_tokens=pt, completion_tokens=ct, elapsed_s=_sim_call(pt, ct, 4000.0, 77.0, jitter=rng.uniform(-0.06, 0.06)), workers=1, now=1000.0 + i * 15)
        self.assertTrue(2000 <= p1.pp_tok_s <= 5200 and 55 <= p1.tg_tok_s <= 95 and p1.vram_regime == "full_vram")

        # 2) Tier L contention timeout -> gradual -1 slot step-down (3->2->1) & gradual +1 recovery every 5 fast calls
        p9 = _mk("qwen3-32b", 131072, "L", 3)
        record_profile_timeout(p9, prompt_tokens=4000, elapsed_s=55.0, workers=3, now=8000.0)
        self.assertEqual(get_effective_slots(p9, deep=False, now=8001.0), 2)
        record_profile_timeout(p9, prompt_tokens=4000, elapsed_s=55.0, workers=2, now=8005.0)
        self.assertEqual(get_effective_slots(p9, deep=False, now=8006.0), 1)
        for i in range(5):
            update_profile_ema(p9, prompt_tokens=3000, completion_tokens=150, elapsed_s=5.0, workers=1, now=8010.0 + i * 5)
        self.assertEqual(get_effective_slots(p9, deep=False, now=8041.0), 2)
        for i in range(5):
            update_profile_ema(p9, prompt_tokens=3000, completion_tokens=150, elapsed_s=5.0, workers=1, now=8050.0 + i * 5)
        self.assertEqual(get_effective_slots(p9, deep=False, now=8080.0), 3)

        # 3) 2-phase salted calibrate_profile defeats KV prefix cache & measures pp_tok_s accurately
        seen_prefixes: set[str] = set()
        fake_clock = [100.0]

        def _kv_http(_url, payload=None, **_kw):
            usr = (payload or {}).get("messages", [{}, {}])[1].get("content", "")
            pfx = usr[:256]
            is_hit = pfx in seen_prefixes
            seen_prefixes.add(pfx)
            p_tok = max(40, len(usr.encode("utf-8")) // 3)
            c_tok = 4 if (payload or {}).get("max_tokens", 100) <= 16 else 140
            fake_clock[0] += (0.01 if is_hit else p_tok / 3000.0) + (c_tok / 80.0)
            return {"choices": [{"message": {"content": "OK"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": p_tok, "completion_tokens": c_tok}}

        p14 = _mk("gemma-4-26b-a4b-it", 49152, "M", 2)
        with mock.patch("apprentice.backends.http_json", side_effect=_kv_http), mock.patch("apprentice.backends.time.perf_counter", side_effect=lambda: fake_clock[0]):
            c_a = calibrate_profile(p14)
            pp_a, tg_a = p14.pp_tok_s, p14.tg_tok_s
            c_b = calibrate_profile(p14)
            pp_b, tg_b = p14.pp_tok_s, p14.tg_tok_s
        self.assertTrue(c_a["ok"] and c_b["ok"] and len(seen_prefixes) == 3)
        self.assertTrue(2700.0 <= pp_a <= 3300.0 and 2700.0 <= pp_b <= 3300.0)
        self.assertTrue(72.0 <= tg_a <= 88.0 and 72.0 <= tg_b <= 88.0)

    def test_tier_review_budgets_multislot_timeout_env_stats_and_roofline_eta(self) -> None:
        # 1) Tier-scaled untracked & git diff limits
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
            subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=repo, check=True)
            subprocess.run(["git", "config", "user.name", "T"], cwd=repo, check=True)
            base = repo / "base.py"
            base.write_text("x = 1\n", encoding="utf-8")
            subprocess.run(["git", "add", "base.py"], cwd=repo, check=True)
            subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=repo, check=True)
            base.write_text("".join(f"v_{i:04d} = {i}  # diff padding line 1234567890\n" for i in range(2400)), encoding="utf-8")
            (repo / "mod_24k.py").write_text("def f(): return 1\n" * 1350, encoding="utf-8")
            (repo / "mod_48k.py").write_text("def g(): return 2\n" * 2700, encoding="utf-8")
            (repo / ".env").write_text("SECRET=1\n", encoding="utf-8")

            self.assertIn("diff truncated at 65536 bytes", capture_git_diff(repo, tier="S"))
            self.assertNotIn("diff truncated", capture_git_diff(repo, tier="M"))

        # 2) Tier L deep=True 0.85 multi-chunk factor
        p_l = ModelProfile("lmstudio", "http://127.0.0.1:1234/v1", "ONLINE_READY", "qwen3-32b", 49152, "L", True, 3500.0, 75.0, 3, True, effective_slots=3, bytes_per_token=2.8)
        big_deep = Path(self._tmp.name) / "deep_140k.py"
        big_deep.write_text("".join(f"def deep_fn_{i:04d}(a, b): return a + b + {i}  # deep audit line\n" for i in range(2200)), encoding="utf-8")
        plan_d = build_execution_plan(p_l, prompt="Deep audit", context_items=[(big_deep, None)], deep=True)
        self.assertTrue(plan_d.allowed and len(plan_d.chunks) == 2)

        # 3) Multi-slot 2-Law timeout classification
        vram_a = ModelProfile("lmstudio", "http://127.0.0.1:1234/v1", "ONLINE_READY", "gemma-4-26b-a4b-it", 49152, "M", True, 4000.0, 77.0, 2, False, effective_slots=2, samples=5)
        record_profile_timeout(vram_a, prompt_tokens=20000, elapsed_s=50.0, workers=2, now=2000.0)
        self.assertEqual(get_effective_slots(vram_a, deep=False, now=2001.0), 2)
        self.assertEqual(vram_a.timeout_ceiling, 17000)

        vram_b = ModelProfile("lmstudio", "http://127.0.0.1:1234/v1", "ONLINE_READY", "gemma-4-26b-a4b-it", 49152, "M", True, 4000.0, 77.0, 2, False, effective_slots=2, samples=5)
        record_profile_timeout(vram_b, prompt_tokens=6000, elapsed_s=50.0, workers=2, now=2000.0)
        self.assertEqual(get_effective_slots(vram_b, deep=False, now=2001.0), 1)

        # 4) Safe env parsing + LM Studio stats.tokens_per_second without TTFT leak
        with mock.patch.dict(os.environ, {"T_INT": "-5", "T_BAD": "abc", "T_NAN": "nan", "T_INF": "inf"}):
            self.assertEqual((env_int("T_INT", 10, minimum=0), env_int("T_BAD", 10, minimum=1), env_float("T_NAN", 65.0, minimum=15.0), env_float("T_INF", 65.0, minimum=15.0)), (0, 10, 65.0, 65.0))

        env_bad = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parent.parent), "APPRENTICE_SYNC_BUDGET_S": "nan", "APPRENTICE_MAX_FILE_BYTES": "not_a_number"}
        proc = subprocess.run([sys.executable, "-B", "-c", "import apprentice.core as c, apprentice.planner as p; print(c.SYNC_TURN_BUDGET_S, p.MAX_FILE_READ_BYTES)"], env=env_bad, capture_output=True, text=True, timeout=10, check=False)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("90.0 4194304", proc.stdout)

        p_st = ModelProfile("lmstudio", "http://127.0.0.1:1234/v1", "ONLINE_READY", "gemma-4-26b-a4b-it", 49152, "M", True, 1600.0, 55.0, 2, False, samples=0, effective_slots=2)
        with mock.patch("apprentice.backends.http_json", return_value={"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 100, "completion_tokens": 50}, "stats": {"tokens_per_second": 74.5, "time_to_first_token": 0.08}}):
            r4 = chat_completion(p_st, system_prompt="s", user_prompt="u", max_tokens=64, deep=False)
        self.assertEqual((r4["obs_tg_direct"], r4["obs_pp_direct"]), (74.5, None))

        # 5) ExecutionPlan & CLI/MCP parity
        p_vram = ModelProfile("lmstudio", "http://127.0.0.1:1234/v1", "ONLINE_READY", "gemma-4-26b-a4b-it", 49152, "M", True, 4000.0, 77.0, 2, False, effective_slots=2, bytes_per_token=2.7)
        f_small = Path(self._tmp.name) / "wt05_small.py"
        f_small.write_text("x = 1\n" * 100, encoding="utf-8")
        pl1 = build_execution_plan(p_vram, prompt="map", context_items=[(f_small, None)], deep=False)
        self.assertTrue(pl1.allowed and len(pl1.chunks) == 1)
        self.assertIn("2-phase", main_mod.build_parser().format_help())
        self.assertIn("26 parameters", mcp_mod.__doc__ or "")

    def test_issue1_pillar1_symmetric_decode_prefill_gate_and_fast_snap(self) -> None:
        def _sim(p: int, c: int, pp: float, tg: float) -> float:
            return round(0.25 + (p / pp) + (c / tg), 3)

        # Vector 1: Healthy Arc Pro B60 (1250/57.5) concise large-prompt reads (17K/120) & clean large reads stay full_vram
        p_b60 = ModelProfile("lmstudio", "http://127.0.0.1:1234/v1", "ONLINE_READY", "gemma-4-26b-q4", 49152, "M", True, 1600.0, 55.0, 2, False, effective_slots=2)
        for i, (pt, ct) in enumerate([(17216, 392), (17000, 120), (15511, 173), (17000, 120), (3984, 353)]):
            update_profile_ema(p_b60, prompt_tokens=pt, completion_tokens=ct, elapsed_s=_sim(pt, ct, 1250.0, 57.5), workers=1, now=1000.0 + i * 25)
        self.assertEqual(p_b60.vram_regime, "full_vram")
        self.assertGreaterEqual(p_b60.tg_tok_s, 45.0)
        self.assertTrue(950.0 <= p_b60.pp_tok_s <= 1550.0, f"B60 pp drifted: {p_b60.pp_tok_s}")

        # Vector 2: Healthy mid-range 100%-VRAM GPU (650/35) stays full_vram across large + mixed prompts
        p_mid = ModelProfile("lmstudio", "http://127.0.0.1:1234/v1", "ONLINE_READY", "qwen-14b", 32768, "M", False, 1600.0, 55.0, 2, False, effective_slots=2)
        for i, (pt, ct) in enumerate([(12000, 200), (14000, 150), (3000, 300), (8000, 250)]):
            update_profile_ema(p_mid, prompt_tokens=pt, completion_tokens=ct, elapsed_s=_sim(pt, ct, 650.0, 35.0), workers=1, now=2000.0 + i * 40)
        self.assertEqual(p_mid.vram_regime, "full_vram")
        self.assertGreaterEqual(p_mid.tg_tok_s, 28.0)

        # Vector 3: Real CPU offload (180/12 large-only) & slow-decode MoE (1200/18) still trip degraded_offload; <10% prefill probe fast-snaps
        p_off = ModelProfile("lmstudio", "http://127.0.0.1:1234/v1", "ONLINE_READY", "big-70b", 49152, "L", False, 1600.0, 55.0, 2, True, effective_slots=2)
        for i in range(3):
            update_profile_ema(p_off, prompt_tokens=12000, completion_tokens=150, elapsed_s=_sim(12000, 150, 180.0, 12.0), workers=1, now=3000.0 + i * 100)
        self.assertEqual(p_off.vram_regime, "degraded_offload")
        p_moe = ModelProfile("lmstudio", "http://127.0.0.1:1234/v1", "ONLINE_READY", "loop-moe", 49152, "M", True, 1600.0, 55.0, 2, False, effective_slots=2)
        for i, (pt, ct) in enumerate([(1500, 250), (800, 300)]):
            update_profile_ema(p_moe, prompt_tokens=pt, completion_tokens=ct, elapsed_s=_sim(pt, ct, 1200.0, 18.0), workers=1, now=4000.0 + i * 30)
        self.assertEqual(p_moe.vram_regime, "degraded_offload")
        p_snap = ModelProfile("lmstudio", "http://127.0.0.1:1234/v1", "ONLINE_READY", "cal-m", 49152, "M", False, 1600.0, 55.0, 2, False, effective_slots=2)
        update_profile_ema(p_snap, prompt_tokens=40, completion_tokens=150, elapsed_s=_sim(40, 150, 1250.0, 82.0), workers=1, now=5000.0)
        self.assertTrue(66.0 <= p_snap.tg_tok_s <= 75.0, f"Fast-snap (alpha=0.85) missed pure decode probe: {p_snap.tg_tok_s}")

    def test_issue1_pillar2_post_timeout_60s_drain_immunity_and_direct_override(self) -> None:
        # Vector 1: Large-prompt post-timeout zombie drain (<60s after timeout_ceiling_at) never corrupts pp/tg or latches degraded_offload
        p_lg = ModelProfile("lmstudio", "http://127.0.0.1:1234/v1", "ONLINE_READY", "b60-m", 49152, "M", True, 1600.0, 55.0, 2, False, effective_slots=2)
        p_lg.timeout_ceiling, p_lg.timeout_ceiling_at = 16206, 1000.0
        update_profile_ema(p_lg, prompt_tokens=17216, completion_tokens=392, elapsed_s=39.0, workers=1, now=1008.0)
        update_profile_ema(p_lg, prompt_tokens=15511, completion_tokens=250, elapsed_s=34.0, workers=1, now=1042.0)
        self.assertEqual((p_lg.vram_regime, p_lg.tg_tok_s), ("full_vram", 55.0))

        # Vector 2: Small decode call hit by 20s zombie server drain inside <60s window never poisons tg_tok_s
        p_sm = ModelProfile("lmstudio", "http://127.0.0.1:1234/v1", "ONLINE_READY", "b60-m", 49152, "M", True, 1600.0, 55.0, 2, False, effective_slots=2)
        p_sm.timeout_ceiling, p_sm.timeout_ceiling_at = 12000, 2000.0
        update_profile_ema(p_sm, prompt_tokens=1500, completion_tokens=150, elapsed_s=24.0, workers=1, now=2010.0)
        update_profile_ema(p_sm, prompt_tokens=1500, completion_tokens=150, elapsed_s=19.0, workers=1, now=2035.0)
        self.assertEqual((p_sm.vram_regime, p_sm.tg_tok_s), ("full_vram", 55.0))

        # Vector 3: After 60s drain window expires, genuine slow offload still latches; direct server telemetry inside <60s still honored immediately
        update_profile_ema(p_sm, prompt_tokens=1500, completion_tokens=150, elapsed_s=24.0, workers=1, now=2070.0)
        update_profile_ema(p_sm, prompt_tokens=1500, completion_tokens=150, elapsed_s=24.0, workers=1, now=2100.0)
        self.assertEqual(p_sm.vram_regime, "degraded_offload")
        p_dir = ModelProfile("llamacpp", "http://127.0.0.1:8080/v1", "ONLINE_READY", "slow-direct", 49152, "M", False, 1600.0, 55.0, 2, False, effective_slots=2)
        p_dir.timeout_ceiling, p_dir.timeout_ceiling_at = 12000, 3000.0
        update_profile_ema(p_dir, prompt_tokens=2000, completion_tokens=100, elapsed_s=12.0, obs_tg_direct=12.0, obs_pp_direct=180.0, workers=1, now=3005.0)
        update_profile_ema(p_dir, prompt_tokens=2000, completion_tokens=100, elapsed_s=12.0, obs_tg_direct=12.0, obs_pp_direct=180.0, workers=1, now=3020.0)
        self.assertEqual(p_dir.vram_regime, "degraded_offload")

    def test_issue1_pillar3_stale_heuristic_degraded_ttl_and_ollama_lock(self) -> None:
        import time as _t
        import apprentice.backends as bmod

        # Seed a cached degraded_offload profile via discover_backend mock
        probe_lm = {"reachable": True, "loaded": [("gemma-4-26b", 49152)], "meta": {"gemma-4-26b": {"kv_is_unified": True, "server_slots": 2}}, "api_url": "http://127.0.0.1:1234/v1", "error": None}
        with mock.patch.object(bmod, "_probe_single_endpoint", return_value=probe_lm):
            base_p = discover_backend(api_url="http://127.0.0.1:1234/v1", backend="lmstudio")
        key = base_p.cache_key()

        # Vector 1: Fresh cached degraded_offload (10 min old < 1800s) stays degraded_offload
        fresh_ts = _t.strftime("%Y-%m-%dT%H:%M:%SZ", _t.gmtime(_t.time() - 600.0))
        bmod._save_cached_profiles({key: {"pp_tok_s": 220.0, "tg_tok_s": 14.0, "samples": 3, "vram_regime": "degraded_offload", "effective_slots": 1, "updated_at": fresh_ts}})
        with mock.patch.object(bmod, "_probe_single_endpoint", return_value=probe_lm):
            p_fresh = discover_backend(api_url="http://127.0.0.1:1234/v1", backend="lmstudio")
        self.assertEqual((p_fresh.vram_regime, p_fresh.effective_slots), ("degraded_offload", 1))

        # Vector 2: Stale cached heuristic degraded_offload (35 min old >= 1800s) self-heals to full_vram / samples=0 / max_slots
        stale_ts = _t.strftime("%Y-%m-%dT%H:%M:%SZ", _t.gmtime(_t.time() - 2100.0))
        bmod._save_cached_profiles({key: {"pp_tok_s": 220.0, "tg_tok_s": 14.0, "samples": 3, "vram_regime": "degraded_offload", "effective_slots": 1, "updated_at": stale_ts}})
        with mock.patch.object(bmod, "_probe_single_endpoint", return_value=probe_lm):
            p_healed = discover_backend(api_url="http://127.0.0.1:1234/v1", backend="lmstudio")
        self.assertEqual((p_healed.vram_regime, p_healed.samples, p_healed.effective_slots), ("full_vram", 0, 2))

        # Vector 3: Ground-truth Ollama partial_vram_offload NEVER expires even when cache is 2 hours old
        probe_ol = {"reachable": True, "loaded": [("big-70b", 32768)], "meta": {"big-70b": {"kv_is_unified": False, "partial_vram_offload": True, "vram_pct": 55}}, "api_url": "http://127.0.0.1:11434/v1", "error": None}
        with mock.patch.object(bmod, "_probe_single_endpoint", return_value=probe_ol):
            p_ol0 = discover_backend(api_url="http://127.0.0.1:11434/v1", backend="ollama")
        old_ts = _t.strftime("%Y-%m-%dT%H:%M:%SZ", _t.gmtime(_t.time() - 7200.0))
        bmod._save_cached_profiles({p_ol0.cache_key(): {"pp_tok_s": 180.0, "tg_tok_s": 10.0, "samples": 4, "vram_regime": "degraded_offload", "effective_slots": 1, "updated_at": old_ts}})
        with mock.patch.object(bmod, "_probe_single_endpoint", return_value=probe_ol):
            p_ol = discover_backend(api_url="http://127.0.0.1:11434/v1", backend="ollama")
        self.assertEqual((p_ol.vram_regime, p_ol.effective_slots), ("degraded_offload", 1))

    def test_issue3_concurrent_sibling_timeout_coalescing(self) -> None:
        # Vector 1: Two large siblings in same parallel batch (23ms apart) count as 1 strike, keep eff_slots=2 & halve ONCE (not 0.25x)
        p1 = ModelProfile("lmstudio", "http://127.0.0.1:1234/v1", "ONLINE_READY", "gemma-4-26b-a4b-it", 49152, "M", True, 1600.0, 55.0, 2, False, effective_slots=2)
        record_profile_timeout(p1, prompt_tokens=19077, elapsed_s=55.0, workers=2, now=1000.0)
        safe_after_1 = p1.safe_chunk_tokens
        record_profile_timeout(p1, prompt_tokens=20873, elapsed_s=55.02, workers=2, now=1000.023)
        self.assertEqual(get_effective_slots(p1, deep=False, now=1001.0), 2)
        self.assertEqual(len(p1.recent_conc_timeouts or []), 1)
        self.assertEqual(p1.safe_chunk_tokens, safe_after_1)

        # Vector 2: Second distinct parallel batch (>=2s later, within 600s) legitimately steps down eff_slots 2->1
        record_profile_timeout(p1, prompt_tokens=15000, elapsed_s=55.0, workers=2, now=1060.0)
        self.assertEqual(get_effective_slots(p1, deep=False, now=1061.0), 1)
        self.assertEqual(len(p1.recent_conc_timeouts or []), 2)

        # Vector 3: Tier L 3-slot small-contention siblings 20ms apart step 3->2 (not 3->1) AND tiny bystander never crushes timeout_ceiling
        p_l = ModelProfile("lmstudio", "http://127.0.0.1:1234/v1", "ONLINE_READY", "qwen3-32b", 65536, "L", False, 1400.0, 45.0, 3, True, effective_slots=3)
        record_profile_timeout(p_l, prompt_tokens=4000, elapsed_s=55.0, workers=3, now=2000.0)
        record_profile_timeout(p_l, prompt_tokens=4000, elapsed_s=55.02, workers=3, now=2000.02)
        record_profile_timeout(p_l, prompt_tokens=4000, elapsed_s=55.04, workers=3, now=2000.04)
        self.assertEqual(get_effective_slots(p_l, deep=False, now=2001.0), 2)

        p_by = ModelProfile("lmstudio", "http://127.0.0.1:1234/v1", "ONLINE_READY", "gemma-4-26b-a4b-it", 49152, "M", True, 1600.0, 55.0, 2, False, effective_slots=2)
        record_profile_timeout(p_by, prompt_tokens=20000, elapsed_s=55.0, workers=2, now=3000.0)
        ceil_1 = p_by.timeout_ceiling
        record_profile_timeout(p_by, prompt_tokens=3000, elapsed_s=55.02, workers=2, now=3000.02)
        self.assertEqual(p_by.timeout_ceiling, ceil_1)

    def test_port02_props_reasoning_discovery_and_cal_off_val_verification(self) -> None:
        from apprentice import backends as bmod
        with tempfile.TemporaryDirectory() as cdir:
            old_cache = os.environ.get("APPRENTICE_CACHE_DIR")
            os.environ["APPRENTICE_CACHE_DIR"] = cdir
            try:
                def fake_http_props(url, **_kw):
                    if url.endswith("/v1/models"):
                        return {"data": [{"id": "custom-mamba-30b", "status": {"value": "loaded"}}]}
                    if "/props" in url:
                        return {
                            "default_generation_settings": {"n_ctx": 131072}, "total_slots": 2, "build_info": "b13417",
                            "chat_template_caps": {"supports_reasoning_effort": True, "reasoning_effort_levels": ["low", "high"], "reasoning_effort_rejected": ["none"]},
                        }
                    raise RuntimeError("HTTP 404")

                with mock.patch.object(bmod, "http_json", side_effect=fake_http_props), mock.patch.object(bmod, "probe_local_gpus", return_value=[]):
                    p = bmod.discover_backend(api_url="http://127.0.0.1:8080/v1", backend="llamacpp")
                self.assertTrue(p.is_thinking_model)
                self.assertEqual(p.reasoning_off_value, "low")

                # Silent-ignore 'none' caught in calibrate_profile and persisted across reload
                prof = ModelProfile(
                    "llamacpp", "http://127.0.0.1:8080/v1", "ONLINE_READY", "silent-think-30b", 131072, "L",
                    True, 1000.0, 50.0, 2, True, runtime_sig="hw=test|slots=2", reasoning_off_value="none",
                )
                efforts = []

                def fake_cal(_url, *, payload=None, **_kw):
                    eff = (payload or {}).get("reasoning_effort")
                    efforts.append(eff)
                    if eff == "low":
                        return {"choices": [{"message": {"content": "[1,2,3]", "reasoning_content": "ok"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 60, "completion_tokens": 25, "completion_tokens_details": {"reasoning_tokens": 8}}, "timings": {"prompt_per_second": 1000.0, "predicted_per_second": 50.0, "predicted_n": 25}}
                    return {"choices": [{"message": {"content": "", "reasoning_content": "x" * 400}, "finish_reason": "length"}], "usage": {"prompt_tokens": 2000 if len(efforts) == 1 else 60, "completion_tokens": 192, "completion_tokens_details": {"reasoning_tokens": 192}}, "timings": {"prompt_per_second": 1000.0, "predicted_per_second": 50.0, "predicted_n": 192}}

                with mock.patch.object(bmod, "http_json", side_effect=fake_cal):
                    bmod.calibrate_profile(prof)
                self.assertEqual(prof.reasoning_off_value, "low")
                self.assertEqual(bmod._load_cached_profiles()[prof.cache_key()]["reasoning_off_value"], "low")
            finally:
                if old_cache is None:
                    os.environ.pop("APPRENTICE_CACHE_DIR", None)
                else:
                    os.environ["APPRENTICE_CACHE_DIR"] = old_cache


if __name__ == "__main__":
    unittest.main()
