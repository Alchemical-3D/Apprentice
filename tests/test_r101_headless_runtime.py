"""Unit tests for Apprentice r1.0.1 headless runtime probes, engine-build isolation, and regression alarms."""
from __future__ import annotations

import unittest
from unittest.mock import patch

from apprentice.backend_probes import (
    check_vram_weight_headroom,
    detect_perf_regression,
    extract_direct_timings,
    probe_openai_compat_endpoint,
    sanitize_engine_build,
)
from apprentice.backends import (
    DEFAULT_ENDPOINTS,
    ModelProfile,
    _build_runtime_sig,
    evaluate_vram_regime,
)


class TestR101HeadlessRuntime(unittest.TestCase):
    def test_default_endpoints_prioritize_llamacpp(self) -> None:
        self.assertEqual(DEFAULT_ENDPOINTS[0], ("llamacpp", "http://127.0.0.1:8080/v1"))
        names = [b for b, _ in DEFAULT_ENDPOINTS]
        self.assertEqual(names, ["llamacpp", "lmstudio", "ollama"])

    def test_single_model_llamacpp_props_and_engine_build_sig(self) -> None:
        def fake_http(url: str, timeout_s: float = 0.6):
            if url.endswith("/props"):
                return {
                    "build_info": "b12900-441d04598",
                    "total_slots": 2,
                    "kv_unified": True,
                    "default_generation_settings": {"n_ctx": 49152},
                }
            if url.endswith("/running"):
                raise RuntimeError("HTTP 404")
            if url.endswith("/v1/models"):
                return {
                    "data": [
                        {
                            "id": "gemma-4-26b-a4b-it-ud",
                            "meta": {"n_ctx": 49152, "size": 16_995_155_064},
                        }
                    ]
                }
            raise RuntimeError(f"unexpected {url}")

        res = probe_openai_compat_endpoint("llamacpp", "http://127.0.0.1:8080", "http://127.0.0.1:8080/v1", 0.6, fake_http)
        self.assertTrue(res["reachable"])
        self.assertEqual(res["loaded"], [("gemma-4-26b-a4b-it-ud", 49152)])
        meta = res["meta"]["gemma-4-26b-a4b-it-ud"]
        self.assertEqual(meta["engine_build"], "b12900-441d04598")
        self.assertEqual(meta["server_slots"], 2)
        self.assertEqual(meta["model_size_bytes"], 16_995_155_064)

        sig = _build_runtime_sig(2, meta, hw_sig="47a02b41")
        self.assertIn("eng=b12900-441d04598", sig)
        sig2 = _build_runtime_sig(2, {**meta, "engine_build": "b13100-deadbeef"}, hw_sig="47a02b41")
        self.assertNotEqual(sig, sig2)

    def test_router_mode_zero_jit_skips_unloaded_presets(self) -> None:
        calls: list[str] = []

        def fake_http(url: str, timeout_s: float = 0.6):
            calls.append(url)
            if url.endswith("/props") or url.endswith("/running"):
                raise RuntimeError("HTTP 404")
            if url.endswith("/v1/models"):
                return {
                    "data": [
                        {"id": "preset-cold", "status": {"value": "unloaded"}},
                        {"id": "preset-hot", "status": {"value": "loaded"}},
                    ]
                }
            if "/props?model=preset-hot&autoload=false" in url:
                return {
                    "build_info": "b12900-441d04598",
                    "total_slots": 2,
                    "default_generation_settings": {"n_ctx": 32768},
                }
            raise RuntimeError(f"unexpected {url}")

        res = probe_openai_compat_endpoint("llamacpp", "http://127.0.0.1:8080", "http://127.0.0.1:8080/v1", 0.6, fake_http)
        self.assertEqual(res["loaded"], [("preset-hot", 32768)])
        self.assertNotIn("preset-cold", res["meta"])
        self.assertTrue(any("autoload=false" in u for u in calls))

    def test_llama_swap_running_zero_jit_filter(self) -> None:
        def fake_http(url: str, timeout_s: float = 0.6):
            if url.endswith("/props"):
                raise RuntimeError("HTTP 404")
            if url.endswith("/running"):
                return {"running": [{"model": "active-model"}]}
            if url.endswith("/v1/models"):
                return {"data": [{"id": "dormant-model"}, {"id": "active-model", "max_model_len": 65536}]}
            raise RuntimeError("HTTP 404")

        res = probe_openai_compat_endpoint("openai_compat", "http://127.0.0.1:8080", "http://127.0.0.1:8080/v1", 0.6, fake_http)
        self.assertEqual(res["loaded"], [("active-model", 65536)])
        self.assertNotIn("dormant-model", res["meta"])

    def test_vram_weight_headroom_flags_day1_spillover(self) -> None:
        gpu_16g = {"total_gib": 15.92, "used_gib": 0.91, "free_gib": 15.01}
        gpu_24g = {"total_gib": 23.91, "used_gib": 17.48, "free_gib": 6.43}
        meta = {"model_size_bytes": int(15.8 * (1024**3))}
        self.assertIsNotNone(check_vram_weight_headroom(meta, gpu_16g))
        self.assertIsNone(check_vram_weight_headroom(meta, gpu_24g))

    def test_relative_perf_regression_catches_above_static_floor_drop(self) -> None:
        cached = {
            "llamacpp|m1|49152|hw=47a02b41|slots=2|eng=b12900": {
                "model_id": "m1",
                "runtime_sig": "hw=47a02b41|slots=2|eng=b12900",
                "samples": 5,
                "vram_regime": "full_vram",
                "pp_tok_s": 1320.0,
                "tg_tok_s": 58.5,
            }
        }
        prof = ModelProfile(
            backend="llamacpp",
            api_url="http://127.0.0.1:8080/v1",
            state="ONLINE_READY",
            model_id="m1",
            context_length=49152,
            tier="M",
            is_thinking_model=False,
            pp_tok_s=450.0,  # Above static 400.0 floor, but >50% drop from 1320!
            tg_tok_s=28.0,   # Above static 25.0 floor, but >45% drop from 58.5!
            max_slots=2,
            allow_deep=True,
            samples=2,
            effective_slots=2,
            runtime_sig="hw=47a02b41|slots=2|eng=b13000",
        )
        warn = detect_perf_regression(prof, cached)
        self.assertIsNotNone(warn)
        regime = evaluate_vram_regime(prof, all_cached=cached)
        self.assertEqual(regime, "degraded_offload")
        self.assertEqual(prof.effective_slots, 1)
        self.assertIn("regression", (prof.vram_warning or "").lower())

        # Healthy 30K-context prefill dip (pp drops ~2x while tg stays healthy) must NOT false-trigger!
        prof_30k = ModelProfile(
            backend="llamacpp", api_url="http://127.0.0.1:8080/v1", state="ONLINE_READY",
            model_id="m1", context_length=49152, tier="M", is_thinking_model=False,
            pp_tok_s=580.0, tg_tok_s=54.0, max_slots=2, allow_deep=True,
            samples=3, effective_slots=2, runtime_sig="hw=47a02b41|slots=2|eng=b12900",
        )
        self.assertIsNone(detect_perf_regression(prof_30k, cached))

    def test_sanitize_engine_build(self) -> None:
        self.assertEqual(sanitize_engine_build("b12900-441d04598"), "b12900-441d04598")
        self.assertEqual(sanitize_engine_build("  b12900 / dirty  "), "b12900-dirty")
        self.assertEqual(sanitize_engine_build(""), "")

    def test_kv_cache_hit_timings_do_not_poison_pp_ema(self) -> None:
        # Cold 8,672-token prefill -> accepted
        pp_cold, tg_cold = extract_direct_timings(
            {"timings": {"cache_n": 0, "prompt_n": 8672, "prompt_per_second": 1144.3, "predicted_n": 228, "predicted_per_second": 58.4}},
            8672,
        )
        self.assertAlmostEqual(pp_cold or 0.0, 1144.3)
        self.assertAlmostEqual(tg_cold or 0.0, 58.4)
        # KV prefix-cache hit (cache_n=8671, prompt_n=1, prompt_per_second=50.0) -> suppressed to 0.0 sentinel!
        pp_hit, tg_hit = extract_direct_timings(
            {"timings": {"cache_n": 8671, "prompt_n": 1, "prompt_per_second": 50.0, "predicted_n": 228, "predicted_per_second": 58.6}},
            8672,
        )
        self.assertEqual(pp_hit, 0.0)
        self.assertAlmostEqual(tg_hit or 0.0, 58.6)
        # Tiny 2-token "OK" reply -> predicted_n < 16 suppresses tg_direct
        _, tg_tiny = extract_direct_timings(
            {"timings": {"prompt_n": 1000, "prompt_per_second": 1100.0, "predicted_n": 2, "predicted_per_second": 14.0}},
            1000,
        )
        self.assertIsNone(tg_tiny)


if __name__ == "__main__":
    unittest.main()
