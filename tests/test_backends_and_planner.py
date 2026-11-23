"""Tests for multi-backend auto-discovery, Tier S/M/L governance, dynamic ctx math, and EMA calibration."""
from __future__ import annotations

import http.server
import json
import os
import subprocess
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Any

from apprentice.backends import (
    ModelProfile,
    calibrate_profile,
    chat_completion,
    classify_capability_tier,
    discover_backend,
    get_effective_slots,
    record_profile_timeout,
    update_profile_ema,
)
from apprentice.planner import (
    build_execution_plan,
    capture_git_diff,
    compute_context_budgets,
    compute_effective_chunk_cap,
    discover_changed_files,
    format_diff_with_real_lines,
)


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
                                "message": {"content": "<think>short thought</think>{\"summary\":\"ok\",\"items\":[]}"},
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

    def test_tier_classification_across_model_sizes(self) -> None:
        # Compact 7B on 8GB GPU at 8k/16k ctx -> Tier S (NOT silently forced to cpu-bg!)
        self.assertEqual(classify_capability_tier("qwen2.5-coder-7b-instruct", 8192), "S")
        self.assertEqual(classify_capability_tier("llama-3.1-8b-instruct", 16384), "S")
        # 35B MoE at 49k ctx -> Tier M
        self.assertEqual(classify_capability_tier("qwen3.6-35b-a3b", 49152), "M")
        # 14B dense at 32k ctx -> Tier M
        self.assertEqual(classify_capability_tier("qwen2.5-14b-instruct", 32768), "M")
        # 70B dense at 65k ctx -> Tier L
        self.assertEqual(classify_capability_tier("llama-3.3-70b-instruct", 65536), "L")

    def test_auto_discovery_lmstudio_ollama_llamacpp(self) -> None:
        # 1) LM Studio with compact 8B model @ 8192 ctx
        s1 = _MockBackendServer("lmstudio", "qwen3-8b-q4", 8192)
        try:
            prof = discover_backend(api_url=s1.api_url, backend="lmstudio")
            self.assertEqual(prof.state, "ONLINE_READY")
            self.assertEqual(prof.model_id, "qwen3-8b-q4")
            self.assertEqual(prof.context_length, 8192)
            self.assertEqual(prof.tier, "S")
            self.assertEqual(prof.max_slots, 1)
            self.assertFalse(prof.allow_deep)
        finally:
            s1.close()

        # 2) Ollama with 14B model @ 32768 ctx
        s2 = _MockBackendServer("ollama", "qwen2.5-coder:14b", 32768)
        try:
            prof = discover_backend(api_url=s2.api_url, backend="ollama")
            self.assertEqual(prof.state, "ONLINE_READY")
            self.assertEqual(prof.tier, "M")
            self.assertEqual(prof.max_slots, 2)
            self.assertTrue(prof.allow_deep)
        finally:
            s2.close()

        # 3) llama.cpp exposing n_ctx via /props
        s3 = _MockBackendServer("llamacpp", "gemma-3-12b-it", 16384)
        try:
            prof = discover_backend(api_url=s3.api_url, backend="llamacpp")
            self.assertEqual(prof.state, "ONLINE_READY")
            self.assertEqual(prof.context_length, 16384)
            self.assertEqual(prof.tier, "M")
        finally:
            s3.close()

    def test_reasoning_fallback_and_ema_calibration(self) -> None:
        srv = _MockBackendServer("lmstudio", "qwen3-8b", 16384, reject_reasoning=True)
        try:
            prof = discover_backend(api_url=srv.api_url, backend="lmstudio")
            self.assertTrue(prof.is_thinking_model)
            res = chat_completion(prof, system_prompt="sys", user_prompt="hi", max_tokens=256, deep=False)
            # Stripped <think> block and retried cleanly without reasoning_effort
            self.assertEqual(res["content"], '{"summary":"ok","items":[]}')
            self.assertNotIn("reasoning_effort", srv.last_chat_body or {})
            # EMA updated from real sample
            update_profile_ema(prof, prompt_tokens=500, completion_tokens=100, elapsed_s=2.0)
            self.assertGreaterEqual(prof.samples, 1)
            self.assertGreater(prof.tg_tok_s, 10.0)
        finally:
            srv.close()

    def test_dynamic_context_budgets_and_tier_s_deep_handoff(self) -> None:
        small = ModelProfile(
            backend="ollama", api_url="http://127.0.0.1:11434/v1", state="ONLINE_READY",
            model_id="qwen2.5-coder-7b", context_length=8192, tier="S",
            is_thinking_model=False, pp_tok_s=350.0, tg_tok_s=45.0, max_slots=1, allow_deep=False,
        )
        max_out, in_budget, _ = compute_context_budgets(small, deep=False)
        self.assertGreaterEqual(max_out, 512)
        self.assertLess(in_budget + max_out, 8192)

        # Tier S gracefully hands off deep=True to cloud instead of crashing or hanging
        plan_deep = build_execution_plan(small, prompt="deep audit", context_items=[], deep=True)
        self.assertFalse(plan_deep.allowed)
        self.assertIn("Tier S", plan_deep.handoff_reason or "")

        # Dynamic line-preserving chunking splits a ~28KB file cleanly on an 8k ctx model
        f_path = Path(self._tmp.name) / "big.py"
        f_path.write_text("\n".join(f"x_{i} = {i}  # line payload text" for i in range(900)) + "\n", encoding="utf-8")
        plan_std = build_execution_plan(small, prompt="summarize", context_items=[(f_path, None)], deep=False)
        self.assertTrue(plan_std.allowed)
        self.assertGreaterEqual(len(plan_std.chunks), 2)
        for ch in plan_std.chunks:
            self.assertLessEqual(ch.est_tokens, plan_std.single_shot_input_budget)

    def test_round1_prefill_servo_decode_noise_gate_and_staged_timeout(self) -> None:
        now = 1000.0
        # 1) Small 4B @ 16k ctx runs full single-shot (zero artificial chunking)
        p4 = ModelProfile("lmstudio", "http://127.0.0.1:1234/v1", "ONLINE_READY", "qwen3-4b", 16384, "S", False, 1200.0, 110.0, 1, False, effective_slots=1)
        _, b4, _ = compute_context_budgets(p4, deep=False)
        self.assertEqual(compute_effective_chunk_cap(p4, input_budget=b4, deep=False, now=now), b4)

        # 2) 35B MoE @ 49k: small files cause 0 ghost growth; decode-heavy (>=70%) holds cap steady
        p35 = ModelProfile("lmstudio", "http://127.0.0.1:1234/v1", "ONLINE_READY", "qwen3.6-35b-a3b", 49152, "M", True, 600.0, 35.0, 2, True, effective_slots=2)
        _, b35, _ = compute_context_budgets(p35, deep=False)
        cap0 = compute_effective_chunk_cap(p35, input_budget=b35, deep=False, now=now)
        for _ in range(5):
            update_profile_ema(p35, prompt_tokens=2000, completion_tokens=150, elapsed_s=7.0, workers=1, deep=False, now=now)
        self.assertEqual(compute_effective_chunk_cap(p35, input_budget=b35, deep=False, now=now), cap0)
        update_profile_ema(p35, prompt_tokens=5129, completion_tokens=1173, elapsed_s=51.7, workers=1, deep=False, now=now)
        self.assertEqual(compute_effective_chunk_cap(p35, input_budget=b35, deep=False, now=now), cap0)

        # 3) Staged timeout escalation: oversized concurrent timeout keeps 2 slots; safe-prompt concurrent timeout steps 2->1
        record_profile_timeout(p35, prompt_tokens=cap0, elapsed_s=75.0, workers=2, now=now)
        self.assertEqual(get_effective_slots(p35, deep=False, now=now + 1), 2)
        self.assertLess(p35.safe_chunk_tokens, cap0)

        p_ser = ModelProfile("lmstudio", "http://127.0.0.1:1234/v1", "ONLINE_READY", "ser-32b", 49152, "M", False, 600.0, 35.0, 2, True, effective_slots=2)
        record_profile_timeout(p_ser, prompt_tokens=4000, elapsed_s=65.0, workers=2, now=now)
        self.assertEqual(get_effective_slots(p_ser, deep=False, now=now + 1), 1)
        self.assertEqual(get_effective_slots(p_ser, deep=False, now=now + 901), 2)
        # deep=True keeps Single-Shot full input_budget + 8192 output floor
        deep_out, deep_in, _ = compute_context_budgets(p35, deep=True)
        self.assertEqual(deep_out, 8192)
        self.assertEqual(compute_effective_chunk_cap(p35, input_budget=deep_in, deep=True, now=now), deep_in)

    def test_round1_unborn_head_discovery_firewall_and_real_line_diff(self) -> None:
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

    def test_sprint3_bounded_recovery_900s_expiry_and_single_shot_draft(self) -> None:
        now = 2000.0
        # 1) Tier M recovers from timeout_ceiling cleanly over 25 fast calls without runaway compounding
        pm = ModelProfile("lmstudio", "http://127.0.0.1:59991/v1", "ONLINE_READY", "qwen3.6-35b-a3b", 49152, "M", True, 600.0, 25.0, 2, True, effective_slots=2)
        record_profile_timeout(pm, prompt_tokens=9000, elapsed_s=55.0, now=now)
        self.assertGreater(pm.safe_chunk_tokens, 0)
        for i in range(1, 26):
            update_profile_ema(pm, prompt_tokens=2400, completion_tokens=400, elapsed_s=18.0, now=now + i * 20)
        self.assertEqual(pm.timeout_ceiling, 0)
        self.assertEqual(pm.safe_chunk_tokens, 0)

        # 2) Slow Tier S (8k, pp=100) must NOT falsely advance fast_streak when prefill >= 15s
        ps = ModelProfile("llamacpp", "http://127.0.0.1:59992/v1", "ONLINE_READY", "qwen3-4b", 8192, "S", False, 100.0, 12.0, 1, False, effective_slots=1)
        record_profile_timeout(ps, prompt_tokens=4000, elapsed_s=55.0, now=now)
        for i in range(1, 6):
            update_profile_ema(ps, prompt_tokens=2048, completion_tokens=100, elapsed_s=28.0, now=now + i * 30)
        self.assertEqual(ps.fast_streak, 0)
        self.assertGreater(ps.timeout_ceiling, 0)

        # 3) single_shot=True bypasses read safe_chunk_tokens and scales smoothly via Law 2 (pp_tok_s * 30s) with no 24K ceiling
        pm.safe_chunk_tokens = 2477
        _, bm, _ = compute_context_budgets(pm, deep=False)
        self.assertEqual(compute_effective_chunk_cap(pm, input_budget=bm, deep=False, single_shot=True, now=now), 18000)
        pl = ModelProfile("lmstudio", "http://127.0.0.1:59993/v1", "ONLINE_READY", "qwen3-72b", 131072, "L", True, 800.0, 40.0, 3, True, effective_slots=3)
        _, bl, _ = compute_context_budgets(pl, deep=False)
        self.assertEqual(compute_effective_chunk_cap(pl, input_budget=bl, deep=False, single_shot=True, now=now), 24000)
        pl_fast = ModelProfile("lmstudio", "http://127.0.0.1:59993/v1", "ONLINE_READY", "qwen3-32b", 131072, "L", True, 2500.0, 70.0, 3, True, effective_slots=3)
        _, blf, _ = compute_context_budgets(pl_fast, deep=False)
        self.assertEqual(compute_effective_chunk_cap(pl_fast, input_budget=blf, deep=False, single_shot=True, now=now), 75000)

        # 4) discover_backend auto-expires >=900s stale timeout_ceiling + safe_chunk_tokens from disk
        srv = _MockBackendServer("lmstudio", "qwen3.6-35b-a3b", 49152)
        try:
            cache_p = Path(os.environ["APPRENTICE_CACHE_DIR"]) / "profiles.json"
            cache_p.parent.mkdir(parents=True, exist_ok=True)
            cache_p.write_text(json.dumps({"lmstudio|qwen3.6-35b-a3b|49152": {"safe_chunk_tokens": 2477, "timeout_ceiling": 7580, "timeout_ceiling_at": time.time() - 1000.0}}), encoding="utf-8")
            prof = discover_backend(api_url=srv.api_url, backend="lmstudio")
            self.assertEqual(prof.safe_chunk_tokens, 0)
            self.assertEqual(prof.timeout_ceiling, 0)
        finally:
            srv.close()

    def test_cache_key_isolation_pp_unfreeze_and_calibrate_reset(self) -> None:
        # 1) Observable config facets (quantization, APPRENTICE_SLOTS, Ollama size_vram, hardware fingerprint) isolate cache keys
        import http.server
        from unittest import mock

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
                    self._send({"data": [{"id": "qwen3.6-35b-a3b", "state": "loaded", "loaded_context_length": 49152, "quantization": state["quant"]}]})
                elif self.path == "/api/ps":
                    self._send({"models": [{"name": "qwen3.6-35b-a3b", "context_length": 49152, "size": state["size"], "size_vram": state["size_vram"]}]})
                else:
                    self._send({"data": [{"id": "qwen3.6-35b-a3b"}]})

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                self.rfile.read(length)
                time.sleep(0.15)
                self._send({"choices": [{"message": {"content": "[1,2]"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 30, "completion_tokens": 25}})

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

            # 2) calibrate_profile resets stale pp_tok_s / tg_tok_s / samples / locks before micro-probe
            p_cal = discover_backend(api_url=url, backend="lmstudio")
            p_cal.pp_tok_s, p_cal.tg_tok_s, p_cal.samples = 110.0, 9.0, 12
            p_cal.safe_chunk_tokens, p_cal.timeout_ceiling = 2048, 3000
            cal_res = calibrate_profile(p_cal)
            self.assertTrue(cal_res["ok"])
            # Mock POST always returns prompt_tokens=30 -> Phase 2 prefill probe ignored as truncated, keeping reset Tier M seed
            self.assertEqual(p_cal.pp_tok_s, 1600.0)
            self.assertEqual(p_cal.samples, 1)
            self.assertGreater(p_cal.tg_tok_s, 35.0)
            self.assertEqual(p_cal.safe_chunk_tokens, 0)
        finally:
            if old_slots is None:
                os.environ.pop("APPRENTICE_SLOTS", None)
            else:
                os.environ["APPRENTICE_SLOTS"] = old_slots
            srv.shutdown()
            srv.server_close()

        # 3) pp_tok_s unfreezes on large (>=6000 tok) reads even when decode is 60-77% of elapsed, without inflating tg_tok_s
        pm = ModelProfile("lmstudio", "http://127.0.0.1:1234/v1", "ONLINE_READY", "qwen3.6-35b-a3b", 49152, "M", True, 600.0, 47.0, 2, True, samples=1, effective_slots=2)
        update_profile_ema(pm, prompt_tokens=9000, completion_tokens=1000, elapsed_s=30.7, workers=1, deep=False, now=3000.0)
        self.assertGreater(pm.pp_tok_s, 650.0)
        self.assertLess(abs(pm.tg_tok_s - 47.0), 3.0)

        # 4) Exact server timings (when present) calibrate both speeds immediately
        update_profile_ema(pm, prompt_tokens=200, completion_tokens=40, elapsed_s=1.0, obs_pp_direct=1200.0, obs_tg_direct=55.0, workers=1, now=3010.0)
        self.assertGreater(pm.pp_tok_s, 800.0)
        self.assertGreater(pm.tg_tok_s, 47.0)

    def test_sprint4a_proxy_bypass_redirect_lifecycle_file_guard_and_ctx_truncation(self) -> None:
        import http.server
        from apprentice.backends import http_json, run_lifecycle_action
        from apprentice.planner import format_diff_with_real_lines
        from apprentice.safety import SafetyFirewallError

        # D-2: HTTP_PROXY env must NOT hijack loopback requests, and 30x redirects must be refused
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
            # C-11: Silent server context truncation flagged when prompt_tokens << sent text
            prof = ModelProfile("ollama", f"{base}/v1", "ONLINE_READY", "qwen3-8b", 16384, "M", False, 400.0, 30.0, 1, True)
            big_prompt = "def fn(): return 1\n" * 600  # ~11,400 bytes -> lower_bound ~2,700 tok vs 120 returned
            comp = chat_completion(prof, system_prompt="sys", user_prompt=big_prompt, max_tokens=128)
            self.assertTrue(comp["context_truncated_by_server"])
        finally:
            if old_proxy is None:
                os.environ.pop("HTTP_PROXY", None)
            else:
                os.environ["HTTP_PROXY"] = old_proxy
            srv.shutdown()
            srv.server_close()

        # D-9 & D-5: Unsafe profile injection rejected, missing binary caught cleanly
        old_cmd = os.environ.get("APPRENTICE_CMD_START")
        os.environ["APPRENTICE_CMD_START"] = "nonexistent_apprentice_bin_xyz --profile {profile}"
        try:
            bad_p = run_lifecycle_action("start", profile_name="foo --evil", user_confirmed=True)
            self.assertFalse(bad_p["ok"])
            self.assertIn("INVALID_PROFILE", bad_p["error"])
            bad_flag = run_lifecycle_action("start", profile_name="--evil-flag", user_confirmed=True)
            self.assertFalse(bad_flag["ok"])
            self.assertIn("INVALID_PROFILE", bad_flag["error"])
            miss_b = run_lifecycle_action("start", profile_name="dev-1", user_confirmed=True)
            self.assertFalse(miss_b["ok"])
            self.assertIn("failed", miss_b["error"].lower())
        finally:
            if old_cmd is None:
                os.environ.pop("APPRENTICE_CMD_START", None)
            else:
                os.environ["APPRENTICE_CMD_START"] = old_cmd

        # D-8: Oversized file triggers clean handoff before read_text; #L slice still works
        with tempfile.TemporaryDirectory() as td:
            big_log = Path(td) / "huge.log"
            big_log.write_text("line\n" * 200, encoding="utf-8")
            old_cap = os.environ.get("APPRENTICE_MAX_FILE_BYTES")
            import apprentice.planner as pl_mod
            prev_const = pl_mod.MAX_FILE_READ_BYTES
            pl_mod.MAX_FILE_READ_BYTES = 256
            try:
                prof = ModelProfile("lmstudio", "http://127.0.0.1:1234/v1", "ONLINE_READY", "qwen3-8b", 16384, "M", False, 400.0, 30.0, 1, True)
                plan_big = build_execution_plan(prof, prompt="map", context_items=[(big_log, None)], repo_root=Path(td))
                self.assertFalse(plan_big.allowed)
                self.assertIn("FILE_TOO_LARGE", plan_big.handoff_reason or "")
                plan_slice = build_execution_plan(prof, prompt="map", context_items=[(big_log, (1, 10))], repo_root=Path(td))
                self.assertTrue(plan_slice.allowed)
            finally:
                pl_mod.MAX_FILE_READ_BYTES = prev_const
                if old_cap is not None:
                    os.environ["APPRENTICE_MAX_FILE_BYTES"] = old_cap

        # E-9: '\ No newline at end of file' must not be numbered or shift EOF line numbers
        diff_eof = "diff --git a/a.py b/a.py\n@@ -1,2 +1,2 @@\n line1\n+line2\n\\ No newline at end of file\n"
        secs = format_diff_with_real_lines(diff_eof)
        self.assertEqual(len(secs), 1)
        self.assertFalse(any("No newline" in ln for ln in secs[0][1]))

        # D-7 Visible-Light catch: untracked/changed discovery must block symlink escapes & repo forbidden_segments
        import subprocess
        from apprentice.planner import discover_changed_files, discover_untracked_files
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
            os.symlink(outside, repo / "escape_link.py")
            (repo / "safe.py").write_text("OK = 1\n", encoding="utf-8")
            inc_u, _skip_u = discover_untracked_files(repo)
            chg_f = discover_changed_files(repo)
            u_names = {p.name for p in inc_u}
            c_names = {p.name for p in chg_f}
            self.assertIn("safe.py", u_names)
            self.assertNotIn("outside_secret.py", u_names)
            self.assertNotIn("private.py", u_names)
            self.assertNotIn("outside_secret.py", c_names)
            self.assertNotIn("private.py", c_names)

    def test_sprint4b_slots_cap_bpt_ema_outline_sieve_and_hunk(self) -> None:
        from apprentice.planner import build_code_outline, extract_surgical_hunk, sieve_log_text

        # C-10: llama.cpp /props total_slots=1 caps Tier M max_slots to 1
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
            self.assertEqual(prof.tier, "M")
            self.assertEqual(prof.max_slots, 1)
            # E-8: bytes_per_token EMA updates on >=500 prompt tokens and persists
            chat_completion(prof, system_prompt="sys", user_prompt="a" * 2400, max_tokens=64, timeout_s=5.0)
            self.assertGreater(prof.bytes_per_token, 3.1)
        finally:
            srv.shutdown()
            srv.server_close()

        # V2/V3: build_code_outline, sieve_log_text, extract_surgical_hunk
        with tempfile.TemporaryDirectory() as td:
            p_py = Path(td) / "mod.py"
            p_py.write_text("LIMIT = 10\n\nclass Box:\n    def open(self):\n        return 1\n\ndef run(a, b):\n    \"\"\"Run job.\"\"\"\n    return a + b\n", encoding="utf-8")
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

            # Half A-1 catch: unit-suffixed numbers (12.5ms / 99.1ms) collapse cleanly while sha256 stays intact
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

            hunk = extract_surgical_hunk(p_py, 7, 9, max_lines=10)
            self.assertIn("7: def run(a, b):", hunk)
            self.assertEqual(extract_surgical_hunk(p_py, 1, 50, max_lines=10), "")

            # Visible-Light 4B catches: tail_only sieve emits TRUE file line numbers & outline enforces MAX_FILE_READ_BYTES
            big_log = Path(td) / "tail_big.log"
            big_log.write_text("".join(f"2026-11-21T01:00:00Z INFO row={i:06d} pad=abcdefghijklmnopqrstuvwxyz\n" for i in range(1, 6000)) + "2026-11-21T01:05:00Z ERROR final_boom\n", encoding="utf-8")
            sv_tail = sieve_log_text(big_log, repo_root=Path(td))
            self.assertTrue(sv_tail["tail_only"])
            self.assertTrue(any(it.startswith("L6000:") and "final_boom" in it for it in sv_tail["items"]))

            import apprentice.planner as pl_mod
            old_lim = pl_mod.MAX_FILE_READ_BYTES
            pl_mod.MAX_FILE_READ_BYTES = 100
            try:
                with self.assertRaises(ValueError) as cm:
                    build_code_outline(p_py, repo_root=Path(td))
                self.assertIn("FILE_TOO_LARGE", str(cm.exception))
            finally:
                pl_mod.MAX_FILE_READ_BYTES = old_lim

            # Fix #2: Indexed-family outline collapsing (zero false collapses + include_doc toggle + tail symbol recall)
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
        from unittest import mock

        prof = ModelProfile(
            backend="lmstudio", api_url="http://127.0.0.1:1234/v1", state="ONLINE_READY",
            model_id="qwen3.6-35b-a3b", context_length=49152, tier="M",
            is_thinking_model=True, pp_tok_s=600.0, tg_tok_s=45.0, max_slots=2, allow_deep=True,
        )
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
            self.assertEqual(res["finish_reason"], "stop")
            self.assertEqual(len(seen), 3)
            self.assertIn("response_format", seen[0])
            self.assertIn("reasoning_effort", seen[0])
            self.assertNotIn("response_format", seen[1])
            self.assertIn("reasoning_effort", seen[1])
            self.assertNotIn("response_format", seen[2])
            self.assertNotIn("reasoning_effort", seen[2])

            seen.clear()
            chat_completion(prof, system_prompt="sys", user_prompt="hi", max_tokens=256, deep=True, response_format=rf)
            self.assertNotIn("response_format", seen[0])
            self.assertEqual(seen[0].get("reasoning_effort"), "high")

    def test_step2b_v1_capability_discovery_cache_merge_and_reasoning_tags(self) -> None:
        """Step 2B: /api/v1/models capability + parallel slots, non-poisoning cache merge, and portable reasoning extraction."""
        from unittest import mock
        import apprentice.backends as bk

        # 1) /api/v1/models exposes reasoning=True + parallel=2 on custom-named model (zero regex dependence)
        #    and skips embedding models; also overrides false-positive qwen3 name when capabilities.reasoning is absent
        v1_payload = {
            "models": [
                {
                    "type": "embedding", "key": "nomic-embed",
                    "loaded_instances": [{"id": "nomic-embed", "config": {"context_length": 2048}}],
                },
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
            self.assertEqual(p1.state, "ONLINE_READY")
            self.assertEqual(p1.model_id, "custom-quant-26b")
            self.assertTrue(p1.is_thinking_model)
            self.assertEqual(p1.max_slots, 1)  # Honored live config.parallel=1 over Tier M default 2
            self.assertIn("sslots=1", p1.runtime_sig)

            # Seed stale cache with is_thinking_model=False -> authoritative v1 capability MUST still win
            bk._persist_profile(ModelProfile(**{**p1.__dict__, "is_thinking_model": False}))
            p1_reload = discover_backend(api_url="http://127.0.0.1:1234/v1")
            self.assertTrue(p1_reload.is_thinking_model)

            # Non-thinking Qwen3-Coder-Instruct MUST get is_thinking_model=False via v1 capabilities (overrides regex & stale True cache!)
            with mock.patch.dict(os.environ, {"APPRENTICE_MODEL": "qwen3-coder-30b-a3b-instruct"}):
                p2 = discover_backend(api_url="http://127.0.0.1:1234/v1")
                self.assertEqual(p2.model_id, "qwen3-coder-30b-a3b-instruct")
                self.assertFalse(p2.is_thinking_model)
                self.assertEqual(p2.max_slots, 2)
                bk._persist_profile(ModelProfile(**{**p2.__dict__, "is_thinking_model": True}))
                self.assertFalse(discover_backend(api_url="http://127.0.0.1:1234/v1").is_thinking_model)

        # 2) Fallback backends (/api/ps on Ollama): expanded THINKING_HINT_RE matches gemma-4/glm-4.7/nemotron-3
        #    AND stale cached False never erases an updated heuristic match
        srv = _MockBackendServer("ollama", "gemma-4-26b-a4b-it", 49152)
        try:
            p_ol = discover_backend(api_url=srv.api_url)
            self.assertTrue(p_ol.is_thinking_model)
            bk._persist_profile(ModelProfile(**{**p_ol.__dict__, "is_thinking_model": False}))
            p_ol2 = discover_backend(api_url=srv.api_url)
            self.assertTrue(p_ol2.is_thinking_model)
        finally:
            srv.close()

        # 3) Portable chat_completion extracts msg["reasoning"] AND strips Gemma 4 `<|thought|>...<|thought|>`
        prof = ModelProfile(
            backend="llamacpp", api_url="http://127.0.0.1:8080/v1", state="ONLINE_READY",
            model_id="gemma-4-26b-a4b-it", context_length=49152, tier="M",
            is_thinking_model=True, pp_tok_s=1000.0, tg_tok_s=65.0, max_slots=2, allow_deep=True,
        )
        with mock.patch(
            "apprentice.backends.http_json",
            return_value={
                "choices": [{"message": {"content": "<|thought|>step by step<|thought|>400", "reasoning": ""}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 50, "completion_tokens": 20},
            },
        ):
            r_tag = chat_completion(prof, system_prompt="sys", user_prompt="q", max_tokens=128, deep=True)
            self.assertTrue(r_tag["saw_thinking"])
            self.assertEqual(r_tag["content"], "400")

        with mock.patch(
            "apprentice.backends.http_json",
            return_value={
                "choices": [{"message": {"content": "400", "reasoning": "computed 391 + 9"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 50, "completion_tokens": 20},
            },
        ):
            r_alt = chat_completion(prof, system_prompt="sys", user_prompt="q", max_tokens=128, deep=True)
            self.assertTrue(r_alt["saw_thinking"])
            self.assertEqual(r_alt["content"], "400")

    def test_step2d1_unified_kv_multi_slot_slew_guard_and_fit_bpt_splitter(self) -> None:
        now = 4000.0
        # 1) Cross-scale unified-KV invariant (4K forced 2-slot -> 131K 3-slot): worst combined KV NEVER exceeds ctx
        cases = [
            ("qwen3-1.7b", 4096, "S", 2, 300.0, 45.0, 2.9),
            ("qwen3-4b", 8192, "S", 1, 120.0, 14.0, 3.0),
            ("gemma-4-12b-it", 16384, "M", 2, 1800.0, 65.0, 2.65),
            ("qwen3-14b", 32768, "M", 2, 2400.0, 60.0, 2.85),
            ("gemma-4-26b-a4b-it", 49152, "M", 2, 2500.0, 65.0, 2.68),
            ("qwen3.6-35b-a3b", 49152, "M", 2, 200.0, 15.0, 2.96),
            ("nemotron-3-nano-30b", 65536, "L", 3, 1800.0, 50.0, 2.80),
            ("llama-3.3-70b", 131072, "L", 3, 1200.0, 30.0, 3.05),
        ]
        for mid, ctx, tier, slots, pp, tg, bpt in cases:
            p = ModelProfile("lmstudio", "http://127.0.0.1:1234/v1", "ONLINE_READY", mid, ctx, tier, True, pp, tg, slots, tier != "S", effective_slots=slots, bytes_per_token=bpt)
            max_out, in_b, _margin = compute_context_budgets(p, deep=False)
            payload_b = max(768, in_b - 128)
            cap_m = compute_effective_chunk_cap(p, input_budget=payload_b, deep=False, multi_slot=(slots > 1), now=now)
            fit_bpt = max(2.4, min(3.4, bpt * 0.90))
            worst_combined = (int(cap_m * (fit_bpt / bpt)) + max_out + 320 + 128) * slots
            self.assertLessEqual(worst_combined, ctx, f"Unified-KV overflow for {mid} ctx={ctx} slots={slots}: {worst_combined}")
            if slots == 1:
                self.assertEqual(cap_m, compute_effective_chunk_cap(p, input_budget=payload_b, deep=False, multi_slot=False, now=now))

        # 2) Outer parallel multi_slot=True splits 62KB payload under kv_slot_cap while single-task runs 1 shot; fit_bpt applied inside splitter
        p49 = ModelProfile("lmstudio", "http://127.0.0.1:1234/v1", "ONLINE_READY", "gemma-4-26b-a4b-it", 49152, "M", True, 2500.0, 65.0, 2, True, effective_slots=2, bytes_per_token=2.68)
        f_big = Path(self._tmp.name) / "large_mod.py"
        f_big.write_text("\n".join(f"def fn_{i:04d}(alpha, beta): return alpha * {i} + beta  # payload line" for i in range(950)) + "\n", encoding="utf-8")
        plan_single = build_execution_plan(p49, prompt="map", context_items=[(f_big, None)], deep=False, multi_slot=False)
        plan_parallel = build_execution_plan(p49, prompt="map", context_items=[(f_big, None)], deep=False, multi_slot=True)
        self.assertTrue(plan_single.allowed and len(plan_single.chunks) == 1)
        self.assertTrue(plan_parallel.allowed and len(plan_parallel.chunks) >= 2)
        for ch in plan_parallel.chunks:
            self.assertLessEqual(ch.est_tokens, 21000)

        # 3) D2 fast-GPU 1.5s prefill learning, 2.5x slow-CPU cache-spike slew guard, workers>1 upward-only lower bound,
        #    and safe_chunk_tokens stays 0 (never shadows growing default_cap)
        p_slow = ModelProfile("lmstudio", "http://127.0.0.1:1234/v1", "ONLINE_READY", "qwen3.6-35b-a3b", 49152, "M", True, 200.0, 15.0, 2, True, samples=5, effective_slots=2)
        update_profile_ema(p_slow, prompt_tokens=10000, completion_tokens=150, elapsed_s=11.6, workers=1, deep=False, now=now)
        self.assertLessEqual(p_slow.pp_tok_s, 300.0)  # 6250 tok/s KV-cache spike damped by 2.5x slew guard
        # Contended workers=2 slower than current pp_tok_s must NEVER reduce pp_tok_s or touch tg_tok_s
        prev_pp, prev_tg = p_slow.pp_tok_s, p_slow.tg_tok_s
        update_profile_ema(p_slow, prompt_tokens=8000, completion_tokens=150, elapsed_s=60.0, workers=2, deep=False, now=now + 10)
        self.assertEqual(p_slow.pp_tok_s, prev_pp)
        self.assertEqual(p_slow.tg_tok_s, prev_tg)

        # Fast cold GPU (seed=600): workers=2 fast chunk ratchets pp_tok_s UP without touching tg_tok_s,
        # and workers=1 fast read learns pp_tok_s >= 1.5s prefill WITHOUT stamping safe_chunk_tokens
        p_fast = ModelProfile("lmstudio", "http://127.0.0.1:1234/v1", "ONLINE_READY", "gemma-4-26b-a4b-it", 49152, "M", True, 600.0, 35.0, 2, True, samples=0, effective_slots=2)
        update_profile_ema(p_fast, prompt_tokens=8000, completion_tokens=120, elapsed_s=6.0, workers=2, deep=False, now=now)
        self.assertGreater(p_fast.pp_tok_s, 800.0)
        self.assertEqual(p_fast.tg_tok_s, 35.0)
        update_profile_ema(p_fast, prompt_tokens=10000, completion_tokens=180, elapsed_s=6.0, workers=1, deep=False, now=now + 5)
        self.assertGreater(p_fast.pp_tok_s, 1100.0)
        self.assertEqual(p_fast.safe_chunk_tokens, 0)  # Never shadows growing default_cap!
        # Direct server timing above old 4000 ceiling works up to 12000
        update_profile_ema(p_fast, prompt_tokens=500, completion_tokens=40, elapsed_s=1.0, obs_pp_direct=8000.0, workers=1, deep=False, now=now + 10)
        self.assertGreater(p_fast.pp_tok_s, 3000.0)

    def test_sprint5_wave_b_f02_two_law_scaling_and_f04_metadata_tiering(self) -> None:
        import http.server
        from apprentice.backends import TIER_SEED_DEFAULTS

        # 1) F-02 Scale Spectrum (4K..1M ctx x 1..4 slots x 4 speeds x unified vs non-unified KV): 0 KV overflows, 0 collapses
        for ctx in (4096, 8192, 12288, 16384, 24576, 32768, 49152, 65536, 98304, 131072, 262144, 1048576):
            for slots in (1, 2, 3, 4):
                if slots > 1 and ctx < slots * 4096:
                    continue
                for pp in (120.0, 450.0, 1600.0, 4000.0):
                    for kv_u in (True, False):
                        tier = "S" if (ctx <= 12288 or slots == 1) else ("L" if ctx >= 65536 else "M")
                        pm = ModelProfile(
                            "lmstudio" if kv_u else "ollama", "http://127.0.0.1:1234/v1", "ONLINE_READY",
                            f"m-{ctx}", ctx, tier, True, pp, 50.0, slots, tier != "S",
                            effective_slots=slots, kv_is_unified=kv_u, bytes_per_token=2.8,
                        )
                        max_out, in_b, _margin = compute_context_budgets(pm, deep=False)
                        payload_b = max(768, in_b - 128)
                        cap_m = compute_effective_chunk_cap(pm, input_budget=payload_b, deep=False, multi_slot=(slots > 1), now=9000.0)
                        cap_1 = compute_effective_chunk_cap(pm, input_budget=payload_b, deep=False, multi_slot=False, now=9000.0)
                        cap_ss = compute_effective_chunk_cap(pm, input_budget=payload_b, deep=False, single_shot=True, now=9000.0)
                        if kv_u:
                            worst = (int(cap_m * 0.90) + max_out + 320 + 128) * slots
                            self.assertLessEqual(worst, ctx, f"KV overflow ctx={ctx} slots={slots} pp={pp}: {worst}")
                        elif slots > 1 and pp >= 4000.0 and ctx in (24576, 32768, 49152):
                            # Non-unified KV (Ollama) must NOT artificially divide memory by slots when time budget permits!
                            self.assertGreater(cap_m, int(ctx / slots))
                        self.assertGreaterEqual(cap_m, 768)
                        self.assertGreaterEqual(cap_1, 768)
                        self.assertGreaterEqual(cap_ss, 768)

        # 2) F-02 Monotonicity across contexts (NO 16K cliff)
        caps_mono = []
        sd_m = TIER_SEED_DEFAULTS["M"]
        for ctx in (8192, 16384, 24576, 32768, 49152, 65536, 131072):
            pm = ModelProfile("lmstudio", "http://127.0.0.1:1234/v1", "ONLINE_READY", "qwen3-14b", ctx, "M", True,
                              float(sd_m["pp_tok_s"]), float(sd_m["tg_tok_s"]), 2, True, effective_slots=2, kv_is_unified=True)
            _, in_b, _ = compute_context_budgets(pm, deep=False)
            caps_mono.append(compute_effective_chunk_cap(pm, input_budget=in_b - 128, deep=False, multi_slot=True, now=9000.0))
        self.assertEqual(caps_mono, sorted(caps_mono))

        # 3) F-04 18-model metadata & regex classification matrix across 6/8/12/16/24/32 GB pools
        tier_cases = [
            ("qwen3-4b-q4", 8192, None, None, "S"),
            ("gemma-4-e2b-it", 16384, "E2B", None, "S"),
            ("gemma-4-e4b-it", 24576, "E4B", None, "S"),
            ("gemma-4-e4b-it", 24576, None, None, "S"),
            ("qwen3-8b-q4", 32768, "8B", None, "S"),
            ("phi-4-mini", 32768, "3.8B", None, "S"),
            ("mistral-nemo", 16384, "12B", None, "M"),
            ("gemma-4-12b-it-q4", 16384, "12B", None, "M"),
            ("qwen3-14b-q4", 24576, "14B", None, "M"),
            ("gemma-4-26b-a4b-it", 49152, "26B-A4B", True, "M"),
            ("qwen3.6-35b-a3b", 49152, "35B-A3B", True, "M"),
            ("qwen3.8-27b-q4", 49152, "27B", False, "M"),
            ("qwen3-32b-q4", 49152, "32B", False, "L"),
            ("gemma-4-31b-it", 49152, "31B", False, "L"),
            ("qwen3.6-35b-a3b", 65536, "35B-A3B", True, "L"),
            ("gemma-4-26b-a4b-it", 98304, "26B-A4B", True, "L"),
            ("glm-4.7-flash", 65536, "30B-A3B", True, "L"),
            ("qwen3-32b-q6", 131072, "32B", False, "L"),
        ]
        for mid, ctx, pstr, moe_h, exp in tier_cases:
            self.assertEqual(classify_capability_tier(mid, ctx, params_string=pstr, is_moe_hint=moe_h), exp, f"Tier mismatch for {mid}")

        # 4) Live backend metadata probe: LM Studio /api/v1/models (params_string, size_bytes, num_experts, kvgpu) & Ollama kv_is_unified=False
        state = {"kv_gpu": True, "slots": 4, "params": "30B-A3B", "ctx": 65536, "experts": 8}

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
                            "loaded_instances": [{
                                "id": "custom-alias",
                                "config": {
                                    "context_length": state["ctx"], "parallel": state["slots"],
                                    "num_experts": state["experts"], "offload_kv_cache_to_gpu": state["kv_gpu"],
                                },
                            }],
                        }]
                    })
                elif self.path == "/api/ps":
                    self._send({
                        "models": [{
                            "name": "mistral-nemo", "context_length": 32768,
                            "size": 7_500_000_000, "size_vram": 7_500_000_000,
                            "details": {"parameter_size": "12B", "quantization_level": "Q4_K_M"},
                        }]
                    })
                else:
                    self._send({"data": [{"id": "custom-alias"}]})

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), MetaHandler)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        url = f"http://127.0.0.1:{srv.server_address[1]}/v1"
        try:
            p_lm = discover_backend(api_url=url, backend="lmstudio")
            self.assertEqual(p_lm.tier, "L")  # unnamed alias promoted via params_string='30B-A3B' + 65K ctx!
            self.assertEqual(p_lm.max_slots, 4)  # honors explicit server parallel=4 since 65536//4 >= 12288
            self.assertTrue(p_lm.kv_is_unified)
            self.assertEqual(p_lm.model_size_bytes, 13_600_000_000)
            self.assertIn("kvgpu=1", p_lm.runtime_sig)

            state["kv_gpu"] = False
            p_lm_cpu_kv = discover_backend(api_url=url, backend="lmstudio")
            self.assertIn("kvgpu=0", p_lm_cpu_kv.runtime_sig)
            self.assertNotEqual(p_lm.cache_key(), p_lm_cpu_kv.cache_key())

            # Tier S stays strictly locked to 1 slot even if server declares parallel=4
            state["params"], state["ctx"], state["experts"] = "E4B", 24576, 0
            p_s = discover_backend(api_url=url, backend="lmstudio")
            self.assertEqual(p_s.tier, "S")
            self.assertEqual(p_s.max_slots, 1)

            # Ollama sets kv_is_unified=False and uses details.parameter_size='12B' -> Tier M
            p_ol = discover_backend(api_url=url, backend="ollama")
            self.assertEqual(p_ol.tier, "M")
            self.assertFalse(p_ol.kv_is_unified)
            self.assertEqual(p_ol.model_size_bytes, 7_500_000_000)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_sprint5_wave_b_f03_adversarial_calibration_stress(self) -> None:
        import random
        from unittest import mock
        from apprentice.backends import TIER_SEED_DEFAULTS

        def _sim_call(p: int, c: int, true_pp: float, true_tg: float, *, jitter: float = 0.0, kv_hit: float = 0.0) -> float:
            t = 0.25 + (p * (1.0 - kv_hit) / true_pp) + (c / true_tg)
            return max(0.15, t * (1.0 + jitter))

        def _mk(mid: str, ctx: int, tier: str, slots: int = 2) -> ModelProfile:
            sd = TIER_SEED_DEFAULTS[tier]
            return ModelProfile(
                "lmstudio", "http://127.0.0.1:1234/v1", "ONLINE_READY", mid, ctx, tier, True,
                float(sd["pp_tok_s"]), float(sd["tg_tok_s"]), slots, tier != "S", effective_slots=slots,
            )

        rng = random.Random(42)

        # S1: Cold Fast 100%-VRAM (true 4000/77) without calibrate converges smoothly with jitter
        p1 = _mk("gemma-4-26b-a4b-it", 49152, "M", 2)
        for i, (pt, ct) in enumerate([(12000, 350), (1800, 180), (9500, 280), (3500, 420), (14000, 300), (2200, 150), (11000, 500), (6000, 250), (15000, 260), (2500, 300)]):
            update_profile_ema(p1, prompt_tokens=pt, completion_tokens=ct, elapsed_s=_sim_call(pt, ct, 4000.0, 77.0, jitter=rng.uniform(-0.08, 0.08)), workers=1, now=1000.0 + i * 15)
        self.assertTrue(2600 <= p1.pp_tok_s <= 5200 and 62 <= p1.tg_tok_s <= 92 and p1.safe_chunk_tokens == 0)

        # S2 & S3: Cold ultra-slow (180/14) & med (450/32) CPU-offloaded MoEs snap down cleanly from 1600/55 VRAM seed
        p2 = _mk("qwen3.6-35b-a3b", 49152, "M", 2)
        for i, (pt, ct) in enumerate([(8000, 400), (2000, 350), (6500, 220), (1800, 280), (5000, 180), (4500, 300), (1500, 220), (6000, 200)]):
            update_profile_ema(p2, prompt_tokens=pt, completion_tokens=ct, elapsed_s=_sim_call(pt, ct, 180.0, 14.0, jitter=rng.uniform(-0.06, 0.06)), workers=1, now=2000.0 + i * 60)
        self.assertTrue(130 <= p2.pp_tok_s <= 260 and 10.5 <= p2.tg_tok_s <= 18.0)

        p3 = _mk("qwen3.6-35b-a3b", 49152, "M", 2)
        for i, (pt, ct) in enumerate([(9000, 380), (2200, 250), (7500, 280), (1900, 320), (8500, 200), (3000, 400)]):
            update_profile_ema(p3, prompt_tokens=pt, completion_tokens=ct, elapsed_s=_sim_call(pt, ct, 450.0, 32.0, jitter=rng.uniform(-0.06, 0.06)), workers=1, now=3000.0 + i * 40)
        self.assertTrue(340 <= p3.pp_tok_s <= 600 and 24 <= p3.tg_tok_s <= 40)

        # S4: Uniform-ratio slow MoE (no 2x2 spread available) still converges safely
        p4 = _mk("qwen3.6-35b-a3b", 49152, "M", 2)
        for i in range(6):
            pt, ct = 6000 + i * 200, 300 + i * 10
            update_profile_ema(p4, prompt_tokens=pt, completion_tokens=ct, elapsed_s=_sim_call(pt, ct, 200.0, 16.0), workers=1, now=4000.0 + i * 50)
        self.assertTrue(130 <= p4.pp_tok_s <= 380 and 10 <= p4.tg_tok_s <= 26)

        # S5 & S15: Adversarial KV-cache storms (alternating AND consecutive 6-hit bursts) MUST NOT poison pp or tg
        p5 = _mk("qwen3.6-35b-a3b", 49152, "M", 2)
        p5.pp_tok_s, p5.tg_tok_s, p5.samples = 220.0, 18.0, 5
        for i in range(12):
            pt, ct = (10000, 200) if i % 2 == 0 else (2500, 220)
            update_profile_ema(p5, prompt_tokens=pt, completion_tokens=ct, elapsed_s=_sim_call(pt, ct, 220.0, 18.0, kv_hit=0.95 if i % 2 == 0 else 0.0), workers=1, now=5000.0 + i * 20)
        self.assertLessEqual(p5.pp_tok_s, 450.0)
        self.assertTrue(12.0 <= p5.tg_tok_s <= 26.0)

        # S5b: Consecutive 6-hit KV-cache burst on same 10K file after one normal 2.5K read (defeated by monotonicity guard)
        p5b = _mk("qwen3.6-35b-a3b", 49152, "M", 2)
        p5b.pp_tok_s, p5b.tg_tok_s, p5b.samples = 220.0, 18.0, 5
        update_profile_ema(p5b, prompt_tokens=2500, completion_tokens=220, elapsed_s=_sim_call(2500, 220, 220.0, 18.0), workers=1, now=5500.0)
        for i in range(6):
            update_profile_ema(p5b, prompt_tokens=10000, completion_tokens=200, elapsed_s=_sim_call(10000, 200, 220.0, 18.0, kv_hit=0.95), workers=1, now=5520.0 + i * 15)
        self.assertLessEqual(p5b.pp_tok_s, 350.0, f"Consecutive KV burst inflated pp={p5b.pp_tok_s}")
        self.assertTrue(14.0 <= p5b.tg_tok_s <= 24.0, f"Consecutive KV burst inflated tg={p5b.tg_tok_s}")

        # S6 & S7: Mid-session thermal drop (3500/75 -> 700/25) and full recovery after load clears
        p6 = _mk("gemma-4-26b-a4b-it", 49152, "M", 2)
        p6.pp_tok_s, p6.tg_tok_s, p6.samples = 3500.0, 75.0, 10
        for i, (pt, ct) in enumerate([(10000, 250), (2000, 250), (9000, 300), (2500, 300), (11000, 260)]):
            update_profile_ema(p6, prompt_tokens=pt, completion_tokens=ct, elapsed_s=_sim_call(pt, ct, 700.0, 25.0), workers=1, now=6000.0 + i * 30)
        self.assertTrue(450 <= p6.pp_tok_s <= 1050 and 18 <= p6.tg_tok_s <= 35)
        for i, (pt, ct) in enumerate([(12000, 250), (2000, 250), (14000, 300), (2200, 300), (12000, 240), (13000, 260)]):
            update_profile_ema(p6, prompt_tokens=pt, completion_tokens=ct, elapsed_s=_sim_call(pt, ct, 3500.0, 75.0), workers=1, now=6500.0 + i * 15)
        self.assertTrue(p6.pp_tok_s >= 1800 and p6.tg_tok_s >= 55)

        # S8: Decode-heavy storm on slow MoE leaves safe_chunk_tokens=0
        p8 = _mk("qwen3.6-35b-a3b", 49152, "M", 2)
        p8.pp_tok_s, p8.tg_tok_s, p8.samples = 450.0, 28.0, 4
        for i in range(6):
            update_profile_ema(p8, prompt_tokens=4500, completion_tokens=1200, elapsed_s=_sim_call(4500, 1200, 450.0, 28.0), workers=1, now=7000.0 + i * 60)
        self.assertEqual(p8.safe_chunk_tokens, 0)
        self.assertTrue(22 <= p8.tg_tok_s <= 34)

        # S9: Tier L contention timeout -> gradual -1 slot step-down (3->2->1) & gradual +1 recovery every 5 fast calls (1->2->3)
        p9 = _mk("qwen3-32b", 131072, "L", 3)
        record_profile_timeout(p9, prompt_tokens=4000, elapsed_s=55.0, workers=3, now=8000.0)
        self.assertEqual(get_effective_slots(p9, deep=False, now=8001.0), 2)
        record_profile_timeout(p9, prompt_tokens=4000, elapsed_s=55.0, workers=2, now=8005.0)
        self.assertEqual(get_effective_slots(p9, deep=False, now=8006.0), 1)
        for i in range(4):
            update_profile_ema(p9, prompt_tokens=3000, completion_tokens=150, elapsed_s=5.0, workers=1, now=8010.0 + i * 5)
        self.assertEqual(get_effective_slots(p9, deep=False, now=8035.0), 1)
        update_profile_ema(p9, prompt_tokens=3000, completion_tokens=150, elapsed_s=5.0, workers=1, now=8040.0)
        self.assertEqual(get_effective_slots(p9, deep=False, now=8041.0), 2)
        for i in range(5):
            update_profile_ema(p9, prompt_tokens=3000, completion_tokens=150, elapsed_s=5.0, workers=1, now=8050.0 + i * 5)
        self.assertEqual(get_effective_slots(p9, deep=False, now=8080.0), 3)

        # S13: 6GB Tier S fast 4B dense (true 2500/115) converges cleanly
        p13 = _mk("qwen3-4b-q4", 8192, "S", 1)
        for i, (pt, ct) in enumerate([(4200, 180), (1200, 180), (4500, 200), (1400, 220), (4400, 160), (1500, 240)]):
            update_profile_ema(p13, prompt_tokens=pt, completion_tokens=ct, elapsed_s=_sim_call(pt, ct, 2500.0, 115.0), workers=1, now=9500.0 + i * 10)
        self.assertTrue(1400 <= p13.pp_tok_s <= 3500 and 85 <= p13.tg_tok_s <= 140)

        # S14: 2-phase salted calibrate_profile defeats 100% KV prefix cache AND measures pp_tok_s accurately
        seen_prefixes: set[str] = set()
        fake_clock = [100.0]

        def _fake_perf() -> float:
            return fake_clock[0]

        def _kv_http(_url, payload=None, **_kw):
            usr = (payload or {}).get("messages", [{}, {}])[1].get("content", "")
            pfx = usr[:256]
            is_hit = pfx in seen_prefixes
            seen_prefixes.add(pfx)
            p_tok = max(40, len(usr.encode("utf-8")) // 3)
            c_tok = 4 if (payload or {}).get("max_tokens", 100) <= 16 else 140
            # Simulate true pp=3000, tg=80 (or instant 0.01s prefill if cache hit!)
            fake_clock[0] += (0.01 if is_hit else p_tok / 3000.0) + (c_tok / 80.0)
            return {"choices": [{"message": {"content": "OK"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": p_tok, "completion_tokens": c_tok}}

        p14 = _mk("gemma-4-26b-a4b-it", 49152, "M", 2)
        with mock.patch("apprentice.backends.http_json", side_effect=_kv_http), mock.patch("apprentice.backends.time.perf_counter", side_effect=_fake_perf):
            c_a = calibrate_profile(p14)
            pp_a, tg_a = p14.pp_tok_s, p14.tg_tok_s
            c_b = calibrate_profile(p14)
            pp_b, tg_b = p14.pp_tok_s, p14.tg_tok_s
        self.assertTrue(c_a["ok"] and c_b["ok"])
        self.assertEqual(len(seen_prefixes), 3)  # 1 shared decode + 2 DISTINCT salted prefills
        self.assertTrue(2700.0 <= pp_a <= 3300.0 and 2700.0 <= pp_b <= 3300.0, f"pp_a={pp_a}, pp_b={pp_b}")
        self.assertTrue(72.0 <= tg_a <= 88.0 and 72.0 <= tg_b <= 88.0, f"tg_a={tg_a}, tg_b={tg_b}")

    def test_sprint5_wave_c_f09_tier_review_budgets_deep_factor_and_mode_max_out(self) -> None:
        from apprentice.planner import discover_untracked_files

        # 1) Tier-scaled discover_untracked_files & capture_git_diff across S/M/L (with security firewall intact!)
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
            subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=repo, check=True)
            subprocess.run(["git", "config", "user.name", "T"], cwd=repo, check=True)
            base = repo / "base.py"
            base.write_text("x = 1\n", encoding="utf-8")
            subprocess.run(["git", "add", "base.py"], cwd=repo, check=True)
            subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=repo, check=True)
            # Modify tracked file with ~95KB diff (exceeds Tier S 64KB, fits Tier M 160KB & Tier L 320KB!)
            base.write_text("".join(f"v_{i:04d} = {i}  # diff padding line 1234567890\n" for i in range(2400)), encoding="utf-8")
            # Untracked files: 24KB (skipped on S, included on M/L), 48KB (skipped on S/M, included on L), .env (blocked everywhere!)
            (repo / "mod_24k.py").write_text("def f(): return 1\n" * 1350, encoding="utf-8")
            (repo / "mod_48k.py").write_text("def g(): return 2\n" * 2700, encoding="utf-8")
            (repo / ".env").write_text("SECRET=1\n", encoding="utf-8")

            inc_s, skip_s = discover_untracked_files(repo, tier="S")
            inc_m, skip_m = discover_untracked_files(repo, tier="M")
            inc_l, skip_l = discover_untracked_files(repo, tier="L")
            self.assertEqual([p.name for p in inc_s], [])
            self.assertEqual(sorted(skip_s), ["mod_24k.py", "mod_48k.py"])
            self.assertEqual([p.name for p in inc_m], ["mod_24k.py"])
            self.assertEqual(skip_m, ["mod_48k.py"])
            self.assertEqual(sorted(p.name for p in inc_l), ["mod_24k.py", "mod_48k.py"])
            self.assertEqual(skip_l, [])

            d_s = capture_git_diff(repo, tier="S")
            d_m = capture_git_diff(repo, tier="M")
            self.assertIn("diff truncated at 65536 bytes", d_s)
            self.assertNotIn("diff truncated", d_m)

        # 2) deep=True multi-chunk factor 0.85 fills >75% of payload_budget per chunk (vs old 0.65 waste!)
        p49 = ModelProfile("lmstudio", "http://127.0.0.1:1234/v1", "ONLINE_READY", "gemma-4-26b-a4b-it", 49152, "M", True, 3500.0, 75.0, 2, True, effective_slots=2, bytes_per_token=2.8)
        big_deep = Path(self._tmp.name) / "deep_140k.py"
        big_deep.write_text("".join(f"def deep_fn_{i:04d}(a, b): return a + b + {i}  # deep audit line\n" for i in range(2200)), encoding="utf-8")
        plan_d = build_execution_plan(p49, prompt="Deep audit", context_items=[(big_deep, None)], deep=True)
        self.assertTrue(plan_d.allowed and len(plan_d.chunks) == 2, f"Expected 2 deep chunks at 0.85 factor, got {len(plan_d.chunks)}")
        self.assertGreater(plan_d.chunks[0].est_tokens, int(plan_d.single_shot_input_budget * 0.72))

        # 3) Mode-accurate max_output_tokens=768 reclaims unified-KV headroom on 12GB 16K 2-slot while staying mathematically KV-safe!
        p16 = ModelProfile("lmstudio", "http://127.0.0.1:1234/v1", "ONLINE_READY", "gemma-4-12b-it-q4", 16384, "M", True, 1600.0, 55.0, 2, True, effective_slots=2, kv_is_unified=True, bytes_per_token=2.8)
        f_15k = Path(self._tmp.name) / "mod_15k.py"
        f_15k.write_text("".join(f"VAL_{i:03d} = {i}  # line data padding\n" for i in range(420)), encoding="utf-8")
        plan_map = build_execution_plan(p16, prompt="map", context_items=[(f_15k, None)], multi_slot=True)
        plan_ans = build_execution_plan(p16, prompt="find VAL_001", context_items=[(f_15k, None)], multi_slot=True, max_output_tokens=768)
        self.assertEqual(plan_ans.max_output_tokens, 768)
        # Combined worst-case KV across Slot #1 (answer, 768 out) + Slot #2 (map, 2048 out) MUST stay <= 16384!
        slot1_kv = max(c.est_tokens for c in plan_ans.chunks) + plan_ans.max_output_tokens + 320
        slot2_kv = max(c.est_tokens for c in plan_map.chunks) + plan_map.max_output_tokens + 320
        self.assertLessEqual(slot1_kv + slot2_kv, 16384, f"Heterogeneous slot KV overflow: {slot1_kv} + {slot2_kv} > 16384")
        # Answer mode gets higher per-slot chunk cap than map mode (+1280 tok reclaimed)
        self.assertGreater(plan_ans.chunks[0].est_tokens, plan_map.chunks[0].est_tokens)

    def test_sprint5_wt02_multislot_timeout_backoff_across_6_vectors(self) -> None:
        """WT-02 (6 vectors): multi-slot 2-Law timeout classification, gradual step-down, non-unified KV, 600s expiry, Tier S."""
        # Vector 1: Offloaded MoE (pp=450, 2 slots, cap_2slot=6000) 1st oversized timeout keeps 2 slots + sets safe_chunk; 2nd steps to 1
        moe = ModelProfile("lmstudio", "http://127.0.0.1:1234/v1", "ONLINE_READY", "qwen3.6-35b-a3b", 49152, "M", True, 450.0, 32.0, 2, True, effective_slots=2, samples=5)
        record_profile_timeout(moe, prompt_tokens=6000, elapsed_s=75.0, workers=2, now=1000.0)
        self.assertEqual(get_effective_slots(moe, deep=False, now=1001.0), 2)
        self.assertGreater(moe.safe_chunk_tokens, 0)
        self.assertEqual(moe.timeout_ceiling, 5100)
        record_profile_timeout(moe, prompt_tokens=4500, elapsed_s=75.0, workers=2, now=1060.0)
        self.assertEqual(get_effective_slots(moe, deep=False, now=1061.0), 1)

        # Vector 2: Fast 16GB 49K VRAM (pp=4000, 2 slots, cap_2slot=20606): oversized 20K keeps 2 slots; small 6K steps down immediately
        vram_a = ModelProfile("lmstudio", "http://127.0.0.1:1234/v1", "ONLINE_READY", "gemma-4-26b-a4b-it", 49152, "M", True, 4000.0, 77.0, 2, True, effective_slots=2, samples=5)
        record_profile_timeout(vram_a, prompt_tokens=20000, elapsed_s=50.0, workers=2, now=2000.0)
        self.assertEqual(get_effective_slots(vram_a, deep=False, now=2001.0), 2)
        self.assertEqual(vram_a.timeout_ceiling, 17000)
        self.assertGreater(vram_a.safe_chunk_tokens, 0)

        vram_b = ModelProfile("lmstudio", "http://127.0.0.1:1234/v1", "ONLINE_READY", "gemma-4-26b-a4b-it", 49152, "M", True, 4000.0, 77.0, 2, True, effective_slots=2, samples=5)
        record_profile_timeout(vram_b, prompt_tokens=6000, elapsed_s=50.0, workers=2, now=2000.0)
        self.assertEqual(get_effective_slots(vram_b, deep=False, now=2001.0), 1)
        self.assertEqual(vram_b.safe_chunk_tokens, 0)

        # Vector 3: Tier L 4-slot gradual step-down (4->3->2->1) & 900s auto-recovery back to 4
        p_l4 = ModelProfile("lmstudio", "http://127.0.0.1:1234/v1", "ONLINE_READY", "qwen3-32b-q6", 131072, "L", True, 3000.0, 70.0, 4, True, effective_slots=4)
        for idx, exp_s in enumerate((3, 2, 1)):
            record_profile_timeout(p_l4, prompt_tokens=3000, elapsed_s=55.0, workers=exp_s + 1, now=3000.0 + idx * 10)
            self.assertEqual(get_effective_slots(p_l4, deep=False, now=3001.0 + idx * 10), exp_s)
        self.assertEqual(get_effective_slots(p_l4, deep=False, now=4000.0), 4)

        # Vector 4: Non-unified Ollama 12GB 32K (kv_is_unified=False, pp=1600, 2 slots, cap_2slot=21333): 19K is oversized -> keeps 2 slots!
        ol = ModelProfile("ollama", "http://127.0.0.1:11434/v1", "ONLINE_READY", "qwen3-14b-q4", 32768, "M", True, 1600.0, 55.0, 2, True, effective_slots=2, kv_is_unified=False)
        record_profile_timeout(ol, prompt_tokens=19000, elapsed_s=55.0, workers=2, now=5000.0)
        self.assertEqual(get_effective_slots(ol, deep=False, now=5001.0), 2)
        self.assertGreater(ol.safe_chunk_tokens, 0)

        # Vector 5: 600s contention window expiry -> 2nd oversized timeout >600s later still preserves 2 slots!
        p_exp = ModelProfile("lmstudio", "http://127.0.0.1:1234/v1", "ONLINE_READY", "qwen3.6-35b-a3b", 49152, "M", True, 450.0, 32.0, 2, True, effective_slots=2)
        record_profile_timeout(p_exp, prompt_tokens=6000, elapsed_s=75.0, workers=2, now=6000.0)
        self.assertEqual(get_effective_slots(p_exp, deep=False, now=6001.0), 2)
        p_exp.safe_chunk_tokens = 0
        record_profile_timeout(p_exp, prompt_tokens=6000, elapsed_s=75.0, workers=2, now=6650.0)
        self.assertEqual(get_effective_slots(p_exp, deep=False, now=6651.0), 2)

        # Vector 6: Tier S 6GB 8K (workers=1) shrinks safe_chunk cleanly while preserving >=2048 floor & 1 slot
        p_s = ModelProfile("lmstudio", "http://127.0.0.1:1234/v1", "ONLINE_READY", "qwen3-4b-q4", 8192, "S", False, 1000.0, 55.0, 1, False, effective_slots=1)
        record_profile_timeout(p_s, prompt_tokens=5000, elapsed_s=60.0, workers=1, now=7000.0)
        self.assertEqual(get_effective_slots(p_s, deep=False, now=7001.0), 1)
        self.assertEqual(p_s.timeout_ceiling, 4250)
        self.assertGreaterEqual(p_s.safe_chunk_tokens, 2048)
        self.assertLessEqual(p_s.safe_chunk_tokens, 4250)

    def test_sprint5_wt04_safe_env_parsing_and_lmstudio_stats_timings(self) -> None:
        """WT-04 (6 vectors): malformed/NaN/Inf env vars never crash; LM Studio stats.tokens_per_second works without TTFT KV-cache leak."""
        import sys
        from unittest import mock
        from apprentice.safety import env_float, env_int

        # Vector 1: Malformed APPRENTICE_CTX / APPRENTICE_SLOTS never crash discover_backend
        srv = _MockBackendServer("lmstudio", "gemma-4-26b-a4b-it", 49152)
        try:
            with mock.patch.dict(os.environ, {"APPRENTICE_CTX": "16k", "APPRENTICE_SLOTS": "auto"}):
                prof = discover_backend(api_url=srv.api_url, backend="lmstudio")
            self.assertEqual(prof.state, "ONLINE_READY")
            self.assertEqual(prof.context_length, 49152)
            self.assertEqual(prof.max_slots, 2)
        finally:
            srv.close()

        # Vector 2: env_int / env_float reject NaN, Inf, -Inf, negative, and non-numeric cleanly
        with mock.patch.dict(os.environ, {"T_INT": "-5", "T_BAD": "abc", "T_NAN": "nan", "T_INF": "inf", "T_NINF": "-inf"}):
            self.assertEqual(env_int("T_INT", 10, minimum=0), 0)
            self.assertEqual(env_int("T_BAD", 10, minimum=1), 10)
            self.assertEqual(env_float("T_NAN", 65.0, minimum=15.0), 65.0)
            self.assertEqual(env_float("T_INF", 65.0, minimum=15.0), 65.0)
            self.assertEqual(env_float("T_NINF", 65.0, minimum=15.0), 65.0)

        # Vector 3: Subprocess module import survives malformed APPRENTICE_SYNC_BUDGET_S & APPRENTICE_MAX_FILE_BYTES
        env_bad = {
            **os.environ,
            "PYTHONPATH": str(Path(__file__).resolve().parent.parent),
            "APPRENTICE_SYNC_BUDGET_S": "nan",
            "APPRENTICE_MAX_FILE_BYTES": "not_a_number",
        }
        proc = subprocess.run(
            [sys.executable, "-B", "-c", "import apprentice.core as c, apprentice.planner as p; print(c.SYNC_TURN_BUDGET_S, p.MAX_FILE_READ_BYTES)"],
            env=env_bad, capture_output=True, text=True, timeout=10, check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("65.0 4194304", proc.stdout)

        # Vector 4: LM Studio stats.tokens_per_second populates obs_tg_direct & calibrates tg_tok_s
        p_st = ModelProfile("lmstudio", "http://127.0.0.1:1234/v1", "ONLINE_READY", "gemma-4-26b-a4b-it", 49152, "M", True, 1600.0, 55.0, 2, True, samples=0, effective_slots=2)
        with mock.patch("apprentice.backends.http_json", return_value={
            "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 50},
            "stats": {"tokens_per_second": 74.5},
        }):
            r4 = chat_completion(p_st, system_prompt="s", user_prompt="u", max_tokens=64, deep=False)
        self.assertEqual(r4["obs_tg_direct"], 74.5)
        self.assertIsNone(r4["obs_pp_direct"])

        # Vector 5: LM Studio stats.time_to_first_token NEVER bypasses KV-cache guards as obs_pp_direct
        p_kv = ModelProfile("lmstudio", "http://127.0.0.1:1234/v1", "ONLINE_READY", "qwen3.6-35b-a3b", 49152, "M", True, 220.0, 18.0, 2, True, samples=5, effective_slots=2)
        with mock.patch("apprentice.backends.http_json", return_value={
            "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10000, "completion_tokens": 80},
            "stats": {"tokens_per_second": 18.0, "time_to_first_token": 0.08},
        }):
            r5 = chat_completion(p_kv, system_prompt="s", user_prompt="x" * 28000, max_tokens=64, deep=False)
        self.assertEqual(r5["obs_tg_direct"], 18.0)
        self.assertIsNone(r5["obs_pp_direct"])

        # Vector 6: Empty stats {} stays None & llama.cpp timings takes precedence over stats
        with mock.patch("apprentice.backends.http_json", return_value={
            "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 50},
            "stats": {},
        }):
            r6a = chat_completion(p_st, system_prompt="s", user_prompt="u", max_tokens=64, deep=False)
        self.assertIsNone(r6a["obs_tg_direct"])
        with mock.patch("apprentice.backends.http_json", return_value={
            "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 50},
            "timings": {"predicted_per_second": 88.0, "prompt_per_second": 3200.0},
            "stats": {"tokens_per_second": 40.0},
        }):
            r6b = chat_completion(p_st, system_prompt="s", user_prompt="u", max_tokens=64, deep=False)
        self.assertEqual(r6b["obs_tg_direct"], 88.0)
        self.assertEqual(r6b["obs_pp_direct"], 3200.0)

    def test_sprint5_wt05_roofline_eta_and_cli_doc_parity(self) -> None:
        """WT-05 (5 vectors): roofline multi-slot ETA (1x prefill, 1.5x decode) across 1-chunk, VRAM, slow MoE, deep, & CLI/MCP parity."""
        import apprentice.__main__ as main_mod
        import apprentice.mcp_stdio as mcp_mod

        # Vector 1: 1-chunk plan uses exact sequential prefill + decode + 0.5 (no phantom multi-slot discount)
        p_vram = ModelProfile("lmstudio", "http://127.0.0.1:1234/v1", "ONLINE_READY", "gemma-4-26b-a4b-it", 49152, "M", True, 4000.0, 77.0, 2, True, effective_slots=2, bytes_per_token=2.7)
        f_small = Path(self._tmp.name) / "wt05_small.py"
        f_small.write_text("x = 1\n" * 100, encoding="utf-8")
        pl1 = build_execution_plan(p_vram, prompt="map", context_items=[(f_small, None)], deep=False)
        self.assertEqual(len(pl1.chunks), 1)
        exp1 = round(pl1.chunks[0].est_tokens / 4000.0 + 500.0 / 77.0 + 0.5, 2)
        self.assertEqual(pl1.predicted_eta_s, exp1)

        # Vector 2: 2-chunk 70KB VRAM plan preserves full 1.0x aggregate prefill + 1.5x decode overlap
        f_big = Path(self._tmp.name) / "wt05_big.py"
        f_big.write_text("".join(f"def fn_{i:04d}(a, b): return a * {i} + b  # roofline payload\n" for i in range(1200)), encoding="utf-8")
        pl2 = build_execution_plan(p_vram, prompt="map", context_items=[(f_big, None)], deep=False, multi_slot=True)
        self.assertEqual(len(pl2.chunks), 2)
        tot_pf = sum(c.est_tokens for c in pl2.chunks) / 4000.0
        self.assertGreater(pl2.predicted_eta_s, tot_pf + (500.0 / 77.0))
        self.assertTrue(13.0 <= pl2.predicted_eta_s <= 20.0, f"2-chunk VRAM ETA={pl2.predicted_eta_s}")

        # Vector 3: 2-chunk slow CPU-offloaded MoE (200/18) never halves compute-saturated prefill
        p_moe = ModelProfile("lmstudio", "http://127.0.0.1:1234/v1", "ONLINE_READY", "qwen3.6-35b-a3b", 49152, "M", True, 200.0, 18.0, 2, True, effective_slots=2, bytes_per_token=2.9)
        f_med = Path(self._tmp.name) / "wt05_med.py"
        f_med.write_text("".join(f"def m_{i:04d}(v): return v + {i}  # slow moe test\n" for i in range(420)), encoding="utf-8")
        pl_moe = build_execution_plan(p_moe, prompt="map", context_items=[(f_med, None)], deep=False, multi_slot=True)
        self.assertGreaterEqual(len(pl_moe.chunks), 2)
        moe_pf = sum(c.est_tokens for c in pl_moe.chunks) / 200.0
        self.assertGreater(pl_moe.predicted_eta_s, moe_pf + (500.0 / 18.0))

        # Vector 4: deep=True multi-chunk on 3-slot Tier L stays strictly sequential (conc=1, no 2.0x decode discount)
        p_l3 = ModelProfile("lmstudio", "http://127.0.0.1:1234/v1", "ONLINE_READY", "qwen3-32b", 49152, "L", True, 2000.0, 50.0, 3, True, effective_slots=3, bytes_per_token=2.8)
        f_deep = Path(self._tmp.name) / "wt05_deep.py"
        f_deep.write_text("".join(f"def d_{i:04d}(x, y): return x + y + {i}  # deep audit line\n" for i in range(2200)), encoding="utf-8")
        pl_d = build_execution_plan(p_l3, prompt="deep audit", context_items=[(f_deep, None)], deep=True)
        self.assertEqual(len(pl_d.chunks), 2)
        exp_d = round(sum(c.est_tokens for c in pl_d.chunks) / 2000.0 + (2400.0 * 2) / 50.0 + 0.5, 2)
        self.assertEqual(pl_d.predicted_eta_s, exp_d)

        # Vector 5: CLI calibrate help & MCP docstring reflect current 2-phase calibrate and 25 params
        self.assertIn("2-phase", main_mod.build_parser().format_help())
        self.assertIn("25 parameters", mcp_mod.__doc__ or "")

    def test_sprint5_deep_validation_edge_vectors(self) -> None:
        """Deep validation >=2x edge vectors: unknown params, llama.cpp /props kv_unified, solver guards, direct timings, diff truncation."""
        import http.server
        from unittest import mock
        from apprentice.backends import _solve_pp_tg_from_obs, parse_param_billions

        # 1) Unknown-param parse_param_billions (non-MoE & MoE) + Tier S fallback <=16K
        self.assertEqual(parse_param_billions("mistral-nemo"), (None, False))
        self.assertEqual(parse_param_billions("custom-moe-model"), (None, True))
        self.assertEqual(parse_param_billions("custom-alias", is_moe_hint=True), (None, True))
        self.assertEqual(classify_capability_tier("custom-alias", 16384), "S")

        # 2) Ollama details (2nd/3rd distinct models) + llama.cpp /props (top-level & nested kv_unified + total_slots + Tier S clamp)
        cfg: dict[str, Any] = {
            "ollama_name": "qwen3-4b-q4", "ollama_ctx": 8192, "ollama_param": "4B", "ollama_q": "Q4_K_M",
            "llama_props": {"total_slots": 3, "kv_unified": False, "default_generation_settings": {"n_ctx": 32768}},
            "llama_model": "qwen3-14b-q4",
        }

        class EdgeHandler(http.server.BaseHTTPRequestHandler):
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
                if self.path == "/api/ps":
                    self._send({"models": [{
                        "name": cfg["ollama_name"], "context_length": cfg["ollama_ctx"],
                        "size": 3_000_000_000, "size_vram": 3_000_000_000,
                        "details": {"parameter_size": cfg["ollama_param"], "quantization_level": cfg["ollama_q"]},
                    }]})
                elif self.path == "/props":
                    self._send(cfg["llama_props"])
                else:
                    self._send({"data": [{"id": cfg["llama_model"]}]})

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), EdgeHandler)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        url = f"http://127.0.0.1:{srv.server_address[1]}/v1"
        try:
            # Ollama 2 distinct discoveries
            po1 = discover_backend(api_url=url, backend="ollama")
            self.assertEqual((po1.tier, po1.kv_is_unified), ("S", False))
            cfg.update({"ollama_name": "gemma-4-12b-it", "ollama_ctx": 32768, "ollama_param": "12B", "ollama_q": "Q4_0"})
            po2 = discover_backend(api_url=url, backend="ollama")
            self.assertEqual((po2.tier, po2.kv_is_unified), ("M", False))

            # llama.cpp top-level kv_unified False & True (2 hits) + total_slots
            pl1 = discover_backend(api_url=url, backend="llamacpp")
            self.assertFalse(pl1.kv_is_unified)
            self.assertEqual(pl1.max_slots, 3)
            cfg["llama_props"] = {"total_slots": 4, "kv_unified": True, "default_generation_settings": {"n_ctx": 16384}}
            cfg["llama_model"] = "qwen3-4b-q4"  # Tier S with server total_slots=4 -> clamped to 1!
            pl2 = discover_backend(api_url=url, backend="llamacpp")
            self.assertTrue(pl2.kv_is_unified)
            self.assertEqual((pl2.tier, pl2.max_slots), ("S", 1))

            # llama.cpp nested dgs.kv_unified False & True (2 hits)
            cfg["llama_props"] = {"total_slots": 2, "default_generation_settings": {"n_ctx": 49152, "kv_unified": False}}
            cfg["llama_model"] = "gemma-4-26b-a4b-it"
            pl3 = discover_backend(api_url=url, backend="llamacpp")
            self.assertFalse(pl3.kv_is_unified)
            cfg["llama_props"] = {"total_slots": 2, "default_generation_settings": {"n_ctx": 49152, "kv_unified": True}}
            pl4 = discover_backend(api_url=url, backend="llamacpp")
            self.assertTrue(pl4.kv_is_unified)
        finally:
            srv.shutdown()
            srv.server_close()

        # 3) _solve_pp_tg_from_obs corrupt rows & tiny-prefill (<0.8s) rejection (2 distinct pairs each)
        self.assertIsNone(_solve_pp_tg_from_obs([[100, 200], []], cur_p=6000, cur_c=100, cur_t=4.0))
        self.assertIsNone(_solve_pp_tg_from_obs([[4000, 100, 1.40]], cur_p=1000, cur_c=200, cur_t=2.10))
        self.assertIsNone(_solve_pp_tg_from_obs([[4500, 100, 1.45]], cur_p=1000, cur_c=220, cur_t=2.30))

        # 4) update_profile_ema: corrupt recent_obs during monotonicity check, obs_tg_direct cold+warm, & Tier M slot recovery
        pm = ModelProfile("lmstudio", "http://127.0.0.1:1234/v1", "ONLINE_READY", "gemma-4-26b-a4b-it", 49152, "M", True, 400.0, 50.0, 2, True, effective_slots=1, slot_stepdown_at=100.0)
        pm.recent_obs = [[100, 200], []]  # type: ignore[list-item]
        update_profile_ema(pm, prompt_tokens=8000, completion_tokens=100, elapsed_s=4.0, obs_tg_direct=75.0, workers=1, now=200.0)
        self.assertEqual(pm.tg_tok_s, 75.0)
        pm.recent_obs = [[100, 200], []]  # type: ignore[list-item]
        update_profile_ema(pm, prompt_tokens=8000, completion_tokens=100, elapsed_s=4.0, obs_tg_direct=30.0, workers=1, now=210.0)
        self.assertLess(pm.tg_tok_s, 75.0)
        for step in range(5):
            update_profile_ema(pm, prompt_tokens=3000, completion_tokens=100, elapsed_s=3.0, workers=1, now=220.0 + step * 5)
        self.assertEqual(pm.effective_slots, 2)
        self.assertEqual(pm.slot_stepdown_at, 0.0)

        # 5) calibrate_profile: direct obs_pp_direct (2 speeds) & Phase-2 prefill error resilience (2 distinct errors)
        for pp_dir in (3400.0, 5200.0):
            pc = ModelProfile("llamacpp", "http://127.0.0.1:8080/v1", "ONLINE_READY", "gemma-4-26b-a4b-it", 49152, "M", True, 1600.0, 55.0, 2, True, effective_slots=2)
            clk = [100.0]
            def _adv_clk() -> float:
                clk[0] += 0.5
                return clk[0]
            def _dir_http(_u, payload=None, **_kw):
                usr = (payload or {}).get("messages", [{}, {}])[1].get("content", "")
                pt = max(60, len(usr.encode("utf-8")) // 3)
                return {
                    "choices": [{"message": {"content": "OK"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": pt, "completion_tokens": 40},
                    "timings": {"prompt_per_second": pp_dir, "predicted_per_second": 78.0},
                }
            with mock.patch("apprentice.backends.http_json", side_effect=_dir_http), mock.patch("apprentice.backends.time.perf_counter", side_effect=_adv_clk):
                rc = calibrate_profile(pc)
            self.assertTrue(rc["ok"])
            self.assertEqual(pc.pp_tok_s, pp_dir)

        for err_msg in ("timed out during phase 2", "HTTP 500 backend busy"):
            pf = ModelProfile("lmstudio", "http://127.0.0.1:1234/v1", "ONLINE_READY", "gemma-4-26b-a4b-it", 49152, "M", True, 1600.0, 55.0, 2, True, effective_slots=2)
            calls = [0]
            def _fail_p2(_u, payload=None, **_kw):
                calls[0] += 1
                if calls[0] == 2:
                    raise RuntimeError(err_msg)
                return {"choices": [{"message": {"content": "[1,2,3]"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 60, "completion_tokens": 80}}
            with mock.patch("apprentice.backends.http_json", side_effect=_fail_p2):
                rf = calibrate_profile(pf)
            self.assertTrue(rf["ok"])
            self.assertEqual(rf["prefill_prompt_tokens"], 0)

        # 6) capture_git_diff explicit truncation + build_execution_plan(include_git_diff=True) both precomputed & live
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
            subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=repo, check=True)
            subprocess.run(["git", "config", "user.name", "T"], cwd=repo, check=True)
            f = repo / "m.py"
            f.write_text("a = 1\n", encoding="utf-8")
            subprocess.run(["git", "add", "m.py"], cwd=repo, check=True)
            subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=repo, check=True)
            f.write_text("".join(f"x_{i} = {i}\n" for i in range(400)), encoding="utf-8")
            self.assertIn("diff truncated at 1024 bytes", capture_git_diff(repo, max_bytes=1024))
            self.assertIn("diff truncated at 2048 bytes", capture_git_diff(repo, max_bytes=2048))
            p_p = ModelProfile("lmstudio", "http://127.0.0.1:1234/v1", "ONLINE_READY", "gemma-4-26b-a4b-it", 49152, "M", True, 3000.0, 70.0, 2, True, effective_slots=2)
            pl_a = build_execution_plan(p_p, prompt="review", context_items=[], repo_root=repo, include_git_diff=True)
            pl_b = build_execution_plan(p_p, prompt="review", context_items=[], repo_root=repo, include_git_diff=True, precomputed_diff="+x=1\n")
            self.assertTrue(pl_a.allowed and pl_b.allowed)


if __name__ == "__main__":
    unittest.main()
