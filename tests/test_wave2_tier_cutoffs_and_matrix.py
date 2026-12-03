"""Wave 2 Tier-Cutoff Hardening (G-2, G-3, G-4) & Parallel Matrix Parity (G-5) tests.

Covers:
  1. Exhaustive Tier S / M / L classification across all installed + cold-storage models (G-3).
  2. Strict auto-discovered tier slot caps (S<=1, M<=2, L<=3), unified-KV step-down & APPRENTICE_SLOTS override (G-2).
  3. 7-vector adversarial attack suite on Call-0 & EMA degraded_offload hardening (G-4).
  4. Code-to-document parity lock between CAPABILITY_MATRIX and TIER_CAPABILITY_MATRIX.md (G-5).
"""
from __future__ import annotations

import http.server
import json
import os
import tempfile
import threading
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

import apprentice.capabilities as capabilities
from apprentice.backends import (
    DEGRADED_PP_FLOOR,
    DEGRADED_TG_FLOOR,
    DEGRADED_VRAM_PCT_FLOOR,
    TIER_SEED_DEFAULTS,
    ModelProfile,
    calibrate_profile,
    classify_capability_tier,
    discover_backend,
    evaluate_vram_regime,
    get_effective_slots,
    parse_active_param_billions,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestWave2TierCutoffsAndMatrix(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self._old_cache = os.environ.get("APPRENTICE_CACHE_DIR")
        self._old_tier = os.environ.pop("APPRENTICE_TIER", None)
        self._old_slots = os.environ.pop("APPRENTICE_SLOTS", None)
        os.environ["APPRENTICE_CACHE_DIR"] = str(Path(self._tmp.name) / "cache")

    def tearDown(self) -> None:
        if self._old_cache is None:
            os.environ.pop("APPRENTICE_CACHE_DIR", None)
        else:
            os.environ["APPRENTICE_CACHE_DIR"] = self._old_cache
        if self._old_tier is not None:
            os.environ["APPRENTICE_TIER"] = self._old_tier
        else:
            os.environ.pop("APPRENTICE_TIER", None)
        if self._old_slots is not None:
            os.environ["APPRENTICE_SLOTS"] = self._old_slots
        else:
            os.environ.pop("APPRENTICE_SLOTS", None)
        self._tmp.cleanup()

    def test_g3_installed_and_cold_storage_model_tier_matrix(self) -> None:
        # Active param parser catches MoE active sizes without matching dense models
        self.assertEqual(parse_active_param_billions("gemma-4-26b-a4b-it"), 4.0)
        self.assertEqual(parse_active_param_billions("Qwen3.6-35B-A3B-Q4_K_M"), 3.0)
        self.assertEqual(parse_active_param_billions("custom", params_string="30B-A3.6B"), 3.6)
        self.assertIsNone(parse_active_param_billions("Qwen3.8-27B-Q4_K_M"))
        self.assertIsNone(parse_active_param_billions("gemma-4-12B-it-Q8_0"))

        # Every installed NVMe + cold-storage library model + 8 GB Tier S models across real contexts
        cases: list[tuple[str, int, str | None, str]] = [
            # 8 GB Tier S models (always S regardless of ctx)
            ("gemma-4-E4B-it", 8192, "E4B", "S"),
            ("gemma-4-E4B-it", 32768, "E4B", "S"),
            ("Qwen3-4B-Instruct", 32768, "4B", "S"),
            ("Qwen3-8B-Q4_K_M", 32768, "8B", "S"),
            ("Llama-3.1-8B-Instruct", 65536, "8B", "S"),
            # 12-20B Tier M workhorses (S when ctx<=12K, M from 16K..131K)
            ("gemma-4-12B-it-Q8_0", 12288, "12B", "S"),
            ("gemma-4-12B-it-Q8_0", 16384, "12B", "M"),
            ("gemma-4-12B-it-Q8_0", 65536, "12B", "M"),
            ("gpt-oss-20b-MXFP4", 12288, "20B", "S"),
            ("gpt-oss-20b-MXFP4", 49152, "20B", "M"),
            ("gpt-oss-20b-MXFP4", 131072, "20B", "M"),
            # Small-active 26B-A4B MoE NEVER falsely promoted to Tier L at 65K+ ctx (G-3!)
            ("gemma-4-26B-A4B-it-UD-IQ4_NL", 8192, "26B-A4B", "S"),
            ("gemma-4-26B-A4B-it-UD-IQ4_NL", 12288, "26B-A4B", "S"),
            ("gemma-4-26B-A4B-it-UD-IQ4_NL", 49152, "26B-A4B", "M"),
            ("gemma-4-26B-A4B-it-UD-IQ4_NL", 65536, "26B-A4B", "M"),
            ("gemma-4-26B-A4B-it-UD-IQ4_NL", 131072, "26B-A4B", "M"),
            ("custom-gemma-alias", 65536, "26B-A4B", "M"),
            # Inkling-2-Mini (26.4B-A3.4B / unknown name without params_string)
            ("Inkling-2-Mini-UD-Q4_K_XL", 16384, None, "S"),
            ("Inkling-2-Mini-UD-Q4_K_XL", 49152, None, "M"),
            ("Inkling-2-Mini-UD-Q4_K_XL", 65536, "26.4B-A3.4B", "M"),
            # Dense 27B: M at <=49K, Tier L at >=65K!
            ("Qwen3.8-27B-Q4_K_M", 32768, "27B", "M"),
            ("Qwen3.8-27B-Q4_K_M", 49152, "27B", "M"),
            ("Qwen3.8-27B-Q4_K_M", 65536, "27B", "L"),
            # Heavy 30B-80B models: M at 32K, Tier L at >=49K (when 100%-VRAM; degraded_offload catches RAM spill!)
            ("Qwen3-Coder-30B-A3B-Instruct-Q4_K_M", 32768, "30B-A3B", "M"),
            ("Qwen3-Coder-30B-A3B-Instruct-Q4_K_M", 49152, "30B-A3B", "L"),
            ("Nemotron-3-Nano-30B-A3B-IQ4_NL", 49152, "30B-A3B", "L"),
            ("GLM-4.7-Flash-UD-Q4_K_XL", 49152, "30B-A3.6B", "L"),
            ("Qwen3.6-35B-A3B-Q4_K_M", 32768, "35B-A3B", "M"),
            ("Qwen3.6-35B-A3B-Q4_K_M", 49152, "35B-A3B", "L"),
            ("Qwen3-Coder-Next-Q4_K_M", 49152, "80B-A3B", "L"),
            ("Llama-3.3-70B-Instruct", 65536, "70B", "L"),
        ]
        for mid, ctx, pstr, exp in cases:
            got = classify_capability_tier(mid, ctx, params_string=pstr)
            self.assertEqual(got, exp, f"Tier mismatch for {mid} (ctx={ctx}, params={pstr}): got={got}, exp={exp}")

        # Explicit user APPRENTICE_TIER override still wins cleanly
        self.assertEqual(classify_capability_tier("gemma-4-26B-A4B-it", 65536, override="L"), "L")

    def test_g2_strict_tier_slot_caps_unified_kv_stepdown_and_user_override(self) -> None:
        state: dict[str, Any] = {"params": "26B-A4B", "ctx": 49152, "parallel": 4}

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: Any) -> None:
                return

            def do_GET(self) -> None:
                body = json.dumps({
                    "models": [{
                        "type": "llm", "key": "test-model", "params_string": state["params"],
                        "loaded_instances": [{"id": "test-model", "config": {"context_length": state["ctx"], "parallel": state["parallel"]}}],
                    }]
                }).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        url = f"http://127.0.0.1:{srv.server_address[1]}/v1"
        try:
            # Tier M stays strictly capped at 2 slots even when server advertises parallel=4!
            pm = discover_backend(api_url=url, backend="lmstudio")
            self.assertEqual((pm.tier, pm.max_slots), ("M", 2))

            # Tier M steps down to 1 slot if unified-KV per-slot ctx < 12K (e.g. 16K / 2 = 8K < 12K)!
            state["ctx"], state["parallel"] = 16384, 4
            pm_tight = discover_backend(api_url=url, backend="lmstudio")
            self.assertEqual((pm_tight.tier, pm_tight.max_slots), ("M", 1))

            # Tier L stays strictly capped at 3 slots even when server advertises parallel=4!
            state["params"], state["ctx"], state["parallel"] = "32B", 65536, 4
            pl = discover_backend(api_url=url, backend="lmstudio")
            self.assertEqual((pl.tier, pl.max_slots), ("L", 3))

            # Server with parallel=1 clamps Tier L downward cleanly to 1
            state["parallel"] = 1
            pl_1 = discover_backend(api_url=url, backend="lmstudio")
            self.assertEqual((pl_1.tier, pl_1.max_slots), ("L", 1))

            # Explicit user APPRENTICE_SLOTS=4 overrides tier ceiling (still bounded by server parallel!)
            state["parallel"] = 4
            with mock.patch.dict(os.environ, {"APPRENTICE_SLOTS": "4"}):
                pl_ov = discover_backend(api_url=url, backend="lmstudio")
                self.assertEqual((pl_ov.tier, pl_ov.max_slots), ("L", 4))
            state["parallel"] = 2
            with mock.patch.dict(os.environ, {"APPRENTICE_SLOTS": "4"}):
                pl_clamped = discover_backend(api_url=url, backend="lmstudio")
                self.assertEqual(pl_clamped.max_slots, 2)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_g4_seven_vector_adversarial_vram_offload_hardening(self) -> None:
        ps_row: dict[str, Any] = {
            "name": "qwen3.6:35b", "context_length": 49152, "size": 20_000_000_000, "size_vram": 14_000_000_000,
            "details": {"parameter_size": "35B", "quantization_level": "Q4_K_M"},
        }

        class OllamaHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: Any) -> None:
                return

            def do_GET(self) -> None:
                body = json.dumps({"models": [ps_row]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), OllamaHandler)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        url = f"http://127.0.0.1:{srv.server_address[1]}/v1"
        try:
            # Vector 1: Call-0 partial CPU offload (70% & 0% VRAM) immediately flags degraded_offload + 1 slot!
            p70 = discover_backend(api_url=url, backend="ollama")
            self.assertEqual((p70.vram_regime, p70.effective_slots, get_effective_slots(p70)), ("degraded_offload", 1, 1))
            ps_row["size_vram"] = 0
            p0 = discover_backend(api_url=url, backend="ollama")
            self.assertEqual((p0.vram_regime, p0.effective_slots), ("degraded_offload", 1))

            # Vector 2: Rounding margin safety (>=85.0% raw stays full_vram; 84.9% triggers degraded_offload!)
            ps_row["size_vram"] = 17_000_000_000  # 85.0% exactly
            self.assertEqual(discover_backend(api_url=url, backend="ollama").vram_regime, "full_vram")
            ps_row["size_vram"] = 18_400_000_000  # 92.0% (typical Ollama CPU metadata margin)
            self.assertEqual(discover_backend(api_url=url, backend="ollama").vram_regime, "full_vram")
            ps_row["size_vram"] = 16_980_000_000  # 84.9% -> below DEGRADED_VRAM_PCT_FLOOR!
            self.assertEqual(discover_backend(api_url=url, backend="ollama").vram_regime, "degraded_offload")

            # Vector 3: Malformed / hostile /api/ps JSON (bools, 0, negative, strings, size_vram > size, None)
            for bad_sz, bad_sv in (
                (1000, False), (True, 0), (0, 0), (-500, 100), (1000, -10), ("20GB", "10GB"), (None, None), (1000, 1500),
            ):
                ps_row["size"], ps_row["size_vram"] = bad_sz, bad_sv
                p_bad = discover_backend(api_url=url, backend="ollama")
                self.assertEqual(p_bad.vram_regime, "full_vram", f"Malformed ({bad_sz}, {bad_sv}) false-flagged!")

            # Vector 4: Unified-memory APU override (vram=60 starts degraded, calibrate proves fast speed -> full_vram persists!)
            ps_row["size"], ps_row["size_vram"] = 20_000_000_000, 12_000_000_000  # 60%
            p_apu = discover_backend(api_url=url, backend="ollama")
            self.assertEqual(p_apu.vram_regime, "degraded_offload")
            def _fast_chat(prof, **kw):
                if kw.get("max_tokens", 100) > 16:
                    prof.tg_tok_s = 65.0
                    prof.samples = 1
                    return {"content": "[1]", "finish_reason": "stop", "prompt_tokens": 50, "completion_tokens": 120, "elapsed_s": 1.8, "saw_thinking": False, "context_truncated_by_server": False, "obs_pp_direct": None, "obs_tg_direct": 65.0}
                return {"content": "OK", "finish_reason": "stop", "prompt_tokens": 2048, "completion_tokens": 2, "elapsed_s": 1.1, "saw_thinking": False, "context_truncated_by_server": False, "obs_pp_direct": 1800.0, "obs_tg_direct": 65.0}
            with mock.patch("apprentice.backends.chat_completion", side_effect=_fast_chat):
                calibrate_profile(p_apu)
            self.assertEqual((p_apu.vram_regime, p_apu.effective_slots), ("full_vram", p_apu.max_slots))
            # Re-discovery loads persisted calibrated samples=2 -> stays full_vram!
            p_apu_re = discover_backend(api_url=url, backend="ollama")
            self.assertEqual(p_apu_re.vram_regime, "full_vram")

            # Vector 5: Hysteresis deadband (tg=26.5, pp=420) stays degraded_offload (zero oscillation!)
            p_hyst = ModelProfile("ollama", url, "ONLINE_READY", "m", 49152, "M", False, 420.0, 26.5, 2, False, samples=2, effective_slots=1, vram_regime="degraded_offload")
            self.assertEqual(evaluate_vram_regime(p_hyst), "degraded_offload")

            # Vector 6: calibrate_profile fails closed on prefill timeout OR slow decode (NEVER falsely promotes to full_vram!)
            p_slow = ModelProfile("lmstudio", url, "ONLINE_READY", "slow-35b", 49152, "L", False, 200.0, 12.0, 3, True, samples=2, effective_slots=1, vram_regime="degraded_offload", runtime_sig="hw=t|slots=3|slow")
            def _timeout_prefill(prof, **kw):
                if kw.get("max_tokens", 100) > 16:
                    prof.tg_tok_s = 12.0
                    prof.samples = 1
                    return {"content": "[1]", "finish_reason": "stop", "prompt_tokens": 50, "completion_tokens": 120, "elapsed_s": 10.0, "saw_thinking": False, "context_truncated_by_server": False, "obs_pp_direct": None, "obs_tg_direct": 12.0}
                raise RuntimeError("Connection failed: timed out")
            with mock.patch("apprentice.backends.chat_completion", side_effect=_timeout_prefill):
                c_res = calibrate_profile(p_slow)
            self.assertIn("prefill_error", c_res)
            self.assertEqual((p_slow.vram_regime, p_slow.effective_slots), ("degraded_offload", 1))

            # Vector 6b: calibrate_profile refuses to promote degraded_offload -> full_vram when server silently truncates prefill!
            p_trunc = ModelProfile("lmstudio", url, "ONLINE_READY", "trunc-35b", 49152, "L", False, 200.0, 12.0, 3, True, samples=2, effective_slots=1, vram_regime="degraded_offload", runtime_sig="hw=t|slots=3|trunc")
            def _trunc_prefill(prof, **kw):
                if kw.get("max_tokens", 100) > 16:
                    prof.tg_tok_s = 65.0
                    prof.samples = 1
                    return {"content": "[1]", "finish_reason": "stop", "prompt_tokens": 50, "completion_tokens": 120, "elapsed_s": 1.8, "saw_thinking": False, "context_truncated_by_server": False, "obs_pp_direct": None, "obs_tg_direct": 65.0}
                return {"content": "OK", "finish_reason": "stop", "prompt_tokens": 30, "completion_tokens": 2, "elapsed_s": 0.15, "saw_thinking": False, "context_truncated_by_server": True, "obs_pp_direct": None, "obs_tg_direct": None}
            with mock.patch("apprentice.backends.chat_completion", side_effect=_trunc_prefill):
                calibrate_profile(p_trunc)
            self.assertEqual((p_trunc.vram_regime, p_trunc.effective_slots), ("degraded_offload", 1))

            # Vector 7: Fixing VRAM offload (70% -> 100%) produces distinct runtime_sig -> fresh full_vram!
            ps_row["size"], ps_row["size_vram"] = 20_000_000_000, 14_000_000_000
            p_bad_vram = discover_backend(api_url=url, backend="ollama")
            ps_row["size"], ps_row["size_vram"] = 20_000_000_000, 20_000_000_000
            p_fixed_vram = discover_backend(api_url=url, backend="ollama")
            self.assertNotEqual(p_bad_vram.cache_key(), p_fixed_vram.cache_key())
            self.assertEqual((p_bad_vram.vram_regime, p_fixed_vram.vram_regime), ("degraded_offload", "full_vram"))
        finally:
            srv.shutdown()
            srv.server_close()

    def test_g5_parallel_tier_capability_matrix_doc_parity_and_portability(self) -> None:
        doc = REPO_ROOT / "TIER_CAPABILITY_MATRIX.md"
        self.assertTrue(doc.is_file(), "TIER_CAPABILITY_MATRIX.md missing from repo root")
        txt = doc.read_text(encoding="utf-8")

        # Every capability registered in CAPABILITY_MATRIX must be explicitly documented in TIER_CAPABILITY_MATRIX.md
        for cap_name in capabilities.CAPABILITY_MATRIX:
            self.assertIn(f"`{cap_name}`", txt, f"Capability {cap_name!r} missing from TIER_CAPABILITY_MATRIX.md")

        # Key locked numeric constants match code truth
        self.assertEqual(capabilities.MIN_READ_FLOOR_BYTES, 4096)
        self.assertEqual(DEGRADED_VRAM_PCT_FLOOR, 85.0)
        self.assertEqual((DEGRADED_TG_FLOOR, DEGRADED_PP_FLOOR), (25.0, 400.0))
        self.assertEqual((TIER_SEED_DEFAULTS["S"]["max_slots"], TIER_SEED_DEFAULTS["M"]["max_slots"], TIER_SEED_DEFAULTS["L"]["max_slots"]), (1, 2, 3))
        for tok in ("4,096 B", "85%", "25.0 tok/s", "400.0 tok/s", "26B-A4B"):
            self.assertIn(tok, txt)
        # Strict public-repo portability (no local home paths)
        for forbidden in ("/home/", "/Users/", "C:\\Users\\"):
            self.assertNotIn(forbidden, txt)

        # Brick 2E (D-1): review.gpu_1file promoted to GPU_TIERS (S scoped <=80L/<=8KB, M <=160KB, L <=320KB); 0-GPU & degraded still blocked!
        self.assertFalse(capabilities.check_allowed("review.gpu_1file", tier="0-GPU", wave="2")[0])
        self.assertFalse(capabilities.check_allowed("review.gpu_1file", tier="S", wave="2", vram_regime="degraded_offload")[0])
        for t_ok in ("S", "M", "L"):
            self.assertTrue(capabilities.check_allowed("review.gpu_1file", tier=t_ok, wave="2")[0])

    def test_p1_p2_prefilter_first_tier_s_rescue_and_zero_turn_loss_auto_fallback(self) -> None:
        from apprentice.core import clear_read_cache, run_read, run_runtime
        from apprentice.sprint import SprintManager

        repo = Path(self._tmp.name) / "repo_p12"
        repo.mkdir()
        # 2-chunk & multi-chunk Python files at 8K ctx
        big_py = repo / "big_mod.py"
        big_py.write_text(
            "def alpha_entry(x: int) -> int:\n    return x + 1\n\n"
            + "def architecture_note() -> str:\n    return 'note'\n\n"
            + "".join(f"def filler_fn_{i:04d}(v: int) -> int:\n    return v + {i}\n\n" for i in range(1800))
            + "def omega_exit(y: int) -> int:\n    return y * 2\n",
            encoding="utf-8",
        )
        ps_fast = ModelProfile("lmstudio", "http://127.0.0.1:1234/v1", "ONLINE_READY", "gemma-4-e4b-it", 8192, "S", False, 3000.0, 140.0, 1, False, effective_slots=1)
        ps_slow = ModelProfile("lmstudio", "http://127.0.0.1:1234/v1", "ONLINE_READY", "slow-4b", 8192, "S", False, 450.0, 26.0, 1, False, effective_slots=1)
        fake_llm = {
            "content": json.dumps({"summary": "Found target.", "items": [{"start_line": 1, "end_line": 2, "quote": "def alpha_entry(x: int) -> int:", "finding": "alpha_entry def"}]}),
            "finish_reason": "stop", "prompt_tokens": 2500, "completion_tokens": 90, "elapsed_s": 0.4, "context_truncated_by_server": False,
        }

        clear_read_cache()
        with mock.patch.dict(os.environ, {"APPRENTICE_WAVE_OVERRIDE": "2"}), \
             mock.patch("apprentice.core.get_sprint_manager", return_value=SprintManager()):
            # 1) P-1: Multi-chunk file targeted at 1 symbol prefilters down to 1 chunk on S_8K and PASSES GPU!
            with mock.patch("apprentice.core.discover_backend", return_value=ps_fast), \
                 mock.patch("apprentice.core.chat_completion", return_value=fake_llm) as m_chat:
                r1 = run_read(task="Explain alpha_entry", mode="auto", files=["big_mod.py"], repo=str(repo))
                self.assertEqual((r1["status"], r1["mode"], r1["metrics"]["chunks"]), ("ok", "answer", 1))
                self.assertGreater(r1["metrics"].get("chunks_prefiltered", 0), 0)
                self.assertEqual(m_chat.call_count, 1)

            # 2) P-1: Targeted across 2 distant chunks (alpha_entry + omega_exit) prefilters down to 2 chunks & PASSES S_8K!
            clear_read_cache()
            with mock.patch("apprentice.core.discover_backend", return_value=ps_fast), \
                 mock.patch("apprentice.core.chat_completion", return_value=fake_llm) as m_chat:
                r2 = run_read(task="Explain alpha_entry and omega_exit", mode="answer", files=["big_mod.py"], repo=str(repo))
                self.assertEqual((r2["status"], r2["mode"], r2["metrics"]["chunks"]), ("ok", "answer", 2))
                self.assertEqual(m_chat.call_count, 2)

            # 3) P-1 Safety: Multi-part prompt with an untargeted conceptual part does NOT drop chunks silently!
            clear_read_cache()
            with mock.patch("apprentice.core.discover_backend", return_value=ps_fast), \
                 mock.patch("apprentice.core.chat_completion") as m_chat:
                r_mp = run_read(task="1. Explain alpha_entry.\n2. Summarize overall error handling architecture.", mode="answer", files=["big_mod.py"], repo=str(repo))
                self.assertEqual(r_mp["status"], "handoff_to_cloud")
                self.assertGreater(r_mp["chunks_needed"], 2)
                m_chat.assert_not_called()

            # 4) P-1 ETA Guard: Slow Tier S 2-chunk query exceeds 25s sync ETA -> auto degrades to 0-GPU extract (0 GPU calls!)
            clear_read_cache()
            with mock.patch("apprentice.core.discover_backend", return_value=ps_slow), \
                 mock.patch("apprentice.core.chat_completion") as m_chat:
                r_eta = run_read(task="Explain alpha_entry and omega_exit", mode="auto", files=["big_mod.py"], repo=str(repo))
                self.assertEqual((r_eta["status"], r_eta["mode"], r_eta["route_reason"]), ("ok", "extract", "fallback_tier_s_eta_cap"))
                m_chat.assert_not_called()

            # 5) P-2 Zero-Turn-Loss: mode='auto' overflow degrades to 0-GPU extract (targeted) or outline (untargeted), sync & async!
            clear_read_cache()
            with mock.patch("apprentice.core.discover_backend", return_value=ps_fast), \
                 mock.patch("apprentice.core.chat_completion") as m_chat:
                r_ov_t = run_read(task="Explain alpha_entry, filler_fn_0450, filler_fn_0900, and omega_exit", mode="auto", files=["big_mod.py"], repo=str(repo))
                self.assertEqual((r_ov_t["status"], r_ov_t["mode"], r_ov_t["fallback_from"], r_ov_t["route_reason"]), ("ok", "extract", "answer", "fallback_tier_s_chunk_cap"))
                r_ov_u = run_read(task="Summarize the overall architecture", mode="auto", files=["big_mod.py"], repo=str(repo))
                self.assertEqual((r_ov_u["status"], r_ov_u["mode"], r_ov_u["fallback_from"], r_ov_u["route_reason"]), ("ok", "outline", "answer", "fallback_tier_s_chunk_cap"))
                # E4B-exposed fix: untargeted outline fallback must return FULL AST symbols (not prose-filtered to architecture_note only!)
                self.assertIn("1803 symbols", r_ov_u.get("summary") or "")
                self.assertTrue(any("alpha_entry" in str(x) for x in (r_ov_u.get("items") or [])))
                self.assertTrue(any("omega_exit" in str(x) for x in (r_ov_u.get("items") or [])))
                s_ov_a = run_read(task="Summarize the overall architecture", mode="auto", files=["big_mod.py"], repo=str(repo), async_job=True)
                self.assertEqual((s_ov_a["status"], s_ov_a["cpu_instant"], s_ov_a["mode"]), ("submitted", True, "outline"))
                c_ov_a = run_runtime(action="collect", job_ids=[s_ov_a["job_id"]], wait_seconds=2.0)["results"][s_ov_a["job_id"]]
                self.assertEqual((c_ov_a["status"], c_ov_a["mode"]), ("ok", "outline"))
                m_chat.assert_not_called()

        # E4B-exposed fix: 2-char engineering tokens (M3, 5V, J1) preserved in _extract_recall_terms while skipping 2x/8k units
        from apprentice.grounding import _extract_recall_terms
        terms = _extract_recall_terms("Extract M3 inserts, 5V rail, J1 header, and 2x speed", exclude_files=set())
        for tok in ("M3", "5V", "J1"):
            self.assertIn(tok, terms)
        self.assertNotIn("2x", terms)


if __name__ == "__main__":
    unittest.main()
