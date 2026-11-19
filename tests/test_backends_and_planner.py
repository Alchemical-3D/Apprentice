"""Tests for multi-backend auto-discovery, Tier S/M/L governance, dynamic ctx math, and EMA calibration."""
from __future__ import annotations

import http.server
import json
import os
import tempfile
import threading
import unittest
from pathlib import Path
from typing import Any

from apprentice.backends import (
    ModelProfile,
    chat_completion,
    classify_capability_tier,
    discover_backend,
    update_profile_ema,
)
from apprentice.planner import build_execution_plan, compute_context_budgets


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


if __name__ == "__main__":
    unittest.main()
