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

        # 3) single_shot=True bypasses read safe_chunk_tokens on Tier M and caps Tier L at 24576
        pm.safe_chunk_tokens = 2477
        _, bm, _ = compute_context_budgets(pm, deep=False)
        self.assertEqual(compute_effective_chunk_cap(pm, input_budget=bm, deep=False, single_shot=True, now=now), 24576)
        pl = ModelProfile("lmstudio", "http://127.0.0.1:59993/v1", "ONLINE_READY", "qwen3-72b", 131072, "L", True, 800.0, 40.0, 3, True, effective_slots=3)
        _, bl, _ = compute_context_budgets(pl, deep=False)
        self.assertEqual(compute_effective_chunk_cap(pl, input_budget=bl, deep=False, single_shot=True, now=now), 24576)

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
            self.assertEqual(p_cal.pp_tok_s, 600.0)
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
            self.assertLessEqual(ch.est_tokens, 20000)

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


if __name__ == "__main__":
    unittest.main()
