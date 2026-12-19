"""Offline unit tests for core setup validation, local-model comparison, and benchmark isolation."""
from __future__ import annotations

import ast
import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from apprentice import __main__ as cli_main  # noqa: E402
from apprentice import setup_compare  # noqa: E402
from apprentice.backends import ModelProfile  # noqa: E402
from scripts import install as install_script  # noqa: E402


def _make_profile(
    *,
    state: str = "ONLINE_READY",
    model_id: str = "test-model-a",
    tier: str = "M",
    ctx: int = 65536,
    pp: float = 1000.0,
    tg: float = 75.0,
    slots: int = 2,
    vram_regime: str = "full_vram",
    samples: int = 3,
    error: str | None = None,
) -> ModelProfile:
    return ModelProfile(
        backend="llamacpp",
        api_url="http://127.0.0.1:8080/v1",
        state=state,
        model_id=model_id,
        context_length=ctx,
        tier=tier,
        is_thinking_model=False,
        pp_tok_s=pp,
        tg_tok_s=tg,
        max_slots=slots,
        allow_deep=(tier == "L"),
        samples=samples,
        error=error,
        effective_slots=slots if state == "ONLINE_READY" else 0,
        vram_regime=vram_regime,
    )


def _good_chat_mock(
    _profile: ModelProfile,
    *,
    system_prompt: str,
    user_prompt: str,
    **_kwargs: object,
) -> dict[str, object]:
    if "items" in system_prompt:
        payload = {
            "summary": "clamp_timeout bounds timeout between MIN_TIMEOUT_S and MAX_TIMEOUT_S and validate_endpoint enforces loopback-only hosts.",
            "items": [
                {
                    "file": "sample_router.py",
                    "start_line": 11,
                    "end_line": 18,
                    "quote": "if value > MAX_TIMEOUT_S:",
                    "finding": "clamp_timeout enforces upper timeout bound",
                },
                {
                    "file": "sample_router.py",
                    "start_line": 21,
                    "end_line": 28,
                    "quote": "if norm not in LOOPBACK_HOSTS:",
                    "finding": "validate_endpoint rejects non-loopback hosts",
                },
            ],
        }
    else:
        payload = {
            "max_retries": 3,
            "default_timeout_s": 15.0,
            "loopback_only": True,
        }
    return {
        "content": json.dumps(payload),
        "finish_reason": "stop",
        "prompt_tokens": 320,
        "completion_tokens": 90,
        "elapsed_s": 0.12,
        "saw_thinking": False,
        "context_truncated_by_server": False,
        "obs_pp_direct": None,
        "obs_tg_direct": None,
    }


def _bad_chat_mock(*_args: object, **_kwargs: object) -> dict[str, object]:
    return {
        "content": "not valid json at all",
        "finish_reason": "stop",
        "prompt_tokens": 100,
        "completion_tokens": 12,
        "elapsed_s": 0.08,
        "saw_thinking": True,
        "context_truncated_by_server": False,
        "obs_pp_direct": None,
        "obs_tg_direct": None,
    }


def _fake_gpus() -> list[dict[str, object]]:
    return [
        {
            "driver": "amdgpu",
            "card": "card0",
            "total_gib": 16.0,
            "used_gib": 4.2,
            "free_gib": 11.8,
        }
    ]


class TestSetupCompareUnit(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="test_setup_cmp_")
        self.tmp = Path(self._tmp.name)
        self._old_cache = os.environ.get("APPRENTICE_CACHE_DIR")
        os.environ["APPRENTICE_CACHE_DIR"] = str(self.tmp / "cache")

    def tearDown(self) -> None:
        if self._old_cache is None:
            os.environ.pop("APPRENTICE_CACHE_DIR", None)
        else:
            os.environ["APPRENTICE_CACHE_DIR"] = self._old_cache
        self._tmp.cleanup()

    def test_zero_gpu_sanity_passes_with_positive_shrinkage(self) -> None:
        res = setup_compare.run_zero_gpu_sanity()
        self.assertTrue(res["passed"], f"0-GPU sanity failed: {res}")
        self.assertGreater(res["wire_shrinkage_pct"], 50.0)
        for key in ("outline", "extract", "sieve"):
            self.assertTrue(res["checks"][key]["passed"], f"{key} failed")
            self.assertGreater(res["checks"][key]["shrink_pct"], 25.0)
            self.assertLess(res["checks"][key]["wire_bytes"], res["checks"][key]["raw_bytes"])

    def test_setup_probe_gpu_policy_off_skips_backend_discovery(self) -> None:
        discover_mock = mock.Mock(side_effect=AssertionError("discover_backend must not be called when gpu_policy=off"))
        out_file = self.tmp / "probe_0gpu.json"
        res = setup_compare.run_setup_probe(
            gpu_policy="off",
            label="cpu-only-host",
            out_path=str(out_file),
            discover_fn=discover_mock,
            gpu_probe_fn=lambda: [],
        )
        self.assertEqual(res["schema_version"], setup_compare.PROBE_SCHEMA_VERSION)
        self.assertEqual(res["status"], "ok")
        self.assertEqual(res["mode"], "0-gpu")
        self.assertEqual(res["label"], "cpu-only-host")
        self.assertFalse(res["gpu_probe"]["executed"])
        self.assertIsNone(res["summary_metrics"]["grounding_accuracy_pct"])
        self.assertIsNone(res["summary_metrics"]["json_validity_pct"])
        self.assertGreater(res["summary_metrics"]["wire_shrinkage_pct"], 50.0)
        self.assertTrue(out_file.is_file())
        saved = json.loads(out_file.read_text(encoding="utf-8"))
        self.assertEqual(saved["label"], "cpu-only-host")
        discover_mock.assert_not_called()

    def test_setup_probe_offline_fallback_and_require_fail_closed(self) -> None:
        offline_prof = _make_profile(state="OFFLINE", model_id="", pp=0.0, tg=0.0, error="connection refused")

        res_auto = setup_compare.run_setup_probe(
            gpu_policy="auto",
            discover_fn=lambda **_kw: offline_prof,
            gpu_probe_fn=_fake_gpus,
        )
        self.assertEqual(res_auto["status"], "ok")
        self.assertEqual(res_auto["mode"], "0-gpu-fallback")
        self.assertFalse(res_auto["gpu_probe"]["executed"])
        self.assertEqual(res_auto["gpu_probe"]["skipped_reason"], "backend_offline")
        self.assertEqual(res_auto["setup"]["hardware"]["driver"], "amdgpu")

        res_req = setup_compare.run_setup_probe(
            gpu_policy="require",
            discover_fn=lambda **_kw: offline_prof,
            gpu_probe_fn=_fake_gpus,
        )
        self.assertEqual(res_req["status"], "unavailable")

        degraded_prof = _make_profile(state="ONLINE_READY", vram_regime="degraded_offload")
        res_deg = setup_compare.run_setup_probe(
            gpu_policy="require",
            calibrate=False,
            discover_fn=lambda **_kw: degraded_prof,
            gpu_probe_fn=_fake_gpus,
        )
        self.assertEqual(res_deg["status"], "unavailable")
        self.assertIn("degraded_offload", res_deg["reason"])

    def test_setup_probe_rejects_non_loopback_api_url(self) -> None:
        res = setup_compare.run_setup_probe(
            api_url="http://192.168.1.50:8080/v1",
            gpu_policy="auto",
            gpu_probe_fn=lambda: [],
        )
        self.assertEqual(res["status"], "error")
        self.assertIn("loopback", res["reason"].lower())

    def test_setup_probe_online_gpu_mock_grounded_and_calibrated(self) -> None:
        prof = _make_profile(model_id="qwen4-35b-a3b-q4", tier="L", ctx=131072, pp=1600.0, tg=92.5, slots=3)

        def _fake_cal(p: ModelProfile) -> dict[str, object]:
            p.pp_tok_s = 1720.0
            p.tg_tok_s = 98.4
            p.samples = 4
            return {"ok": True, "elapsed_s": 0.42, "profile": {}}

        out_path = self.tmp / "run_online.json"
        res = setup_compare.run_setup_probe(
            gpu_policy="auto",
            calibrate=True,
            out_path=str(out_path),
            discover_fn=lambda **_kw: prof,
            calibrate_fn=_fake_cal,
            chat_fn=_good_chat_mock,
            gpu_probe_fn=_fake_gpus,
        )
        self.assertEqual(res["status"], "ok")
        self.assertEqual(res["mode"], "local-gpu")
        self.assertTrue(res["setup"]["calibrated"])
        self.assertEqual(res["setup"]["tier"], "L")
        self.assertEqual(res["summary_metrics"]["pp_tok_s"], 1720.0)
        self.assertEqual(res["summary_metrics"]["tg_tok_s"], 98.4)
        self.assertEqual(res["summary_metrics"]["grounding_accuracy_pct"], 100.0)
        self.assertEqual(res["summary_metrics"]["json_validity_pct"], 100.0)
        self.assertGreater(res["summary_metrics"]["gpu_wire_shrinkage_pct"], 50.0)
        self.assertTrue(out_path.is_file())

    def test_setup_probe_online_gpu_invalid_json_marks_partial(self) -> None:
        prof = _make_profile(model_id="weak-model-4b", tier="S", ctx=16384, pp=420.0, tg=35.0, slots=1)
        res = setup_compare.run_setup_probe(
            gpu_policy="auto",
            calibrate=False,
            discover_fn=lambda **_kw: prof,
            chat_fn=_bad_chat_mock,
            gpu_probe_fn=lambda: [],
        )
        self.assertEqual(res["status"], "partial")
        self.assertEqual(res["summary_metrics"]["grounding_accuracy_pct"], 0.0)
        self.assertEqual(res["summary_metrics"]["json_validity_pct"], 0.0)
        self.assertTrue(res["gpu_probe"]["saw_thinking"])

    def test_compare_probe_reports_exact_deltas_and_weighting(self) -> None:
        run_a = {
            "schema_version": setup_compare.PROBE_SCHEMA_VERSION,
            "label": "model-a-26b",
            "status": "ok",
            "mode": "local-gpu",
            "setup": {
                "backend": "llamacpp",
                "model_id": "model-a-26b",
                "tier": "M",
                "context_length": 65536,
                "vram_regime": "full_vram",
            },
            "gpu_probe": {"executed": True},
            "summary_metrics": {
                "pp_tok_s": 1000.0,
                "tg_tok_s": 60.0,
                "grounding_accuracy_pct": 80.0,
                "json_validity_pct": 100.0,
                "wire_shrinkage_pct": 88.0,
                "gpu_wire_shrinkage_pct": 90.0,
                "probe_latency_ms": 500.0,
                "vram_regime": "full_vram",
                "tier": "M",
                "context_length": 65536,
            },
        }
        run_b = {
            "schema_version": setup_compare.PROBE_SCHEMA_VERSION,
            "label": "model-b-35b",
            "status": "ok",
            "mode": "local-gpu",
            "setup": {
                "backend": "llamacpp",
                "model_id": "model-b-35b",
                "tier": "L",
                "context_length": 131072,
                "vram_regime": "full_vram",
            },
            "gpu_probe": {"executed": True},
            "summary_metrics": {
                "pp_tok_s": 1500.0,
                "tg_tok_s": 90.0,
                "grounding_accuracy_pct": 100.0,
                "json_validity_pct": 100.0,
                "wire_shrinkage_pct": 88.0,
                "gpu_wire_shrinkage_pct": 93.0,
                "probe_latency_ms": 250.0,
                "vram_regime": "full_vram",
                "tier": "L",
                "context_length": 131072,
            },
        }
        cmp_res = setup_compare.compare_probe_reports(run_a, run_b)
        self.assertEqual(cmp_res["status"], "ok")
        self.assertEqual(cmp_res["deltas"]["pp_tok_s"]["delta"], 500.0)
        self.assertEqual(cmp_res["deltas"]["pp_tok_s"]["delta_pct"], 50.0)
        self.assertEqual(cmp_res["deltas"]["tg_tok_s"]["delta"], 30.0)
        self.assertEqual(cmp_res["deltas"]["grounding_accuracy_pct"]["delta"], 20.0)
        self.assertEqual(cmp_res["deltas"]["json_validity_pct"]["better"], "tie")
        self.assertEqual(cmp_res["deltas"]["wire_shrinkage_pct"]["delta"], 3.0)
        self.assertEqual(cmp_res["deltas"]["probe_latency_ms"]["delta"], -250.0)
        self.assertEqual(cmp_res["deltas"]["probe_latency_ms"]["speedup_ratio"], 2.0)
        self.assertEqual(cmp_res["deltas"]["probe_latency_ms"]["better"], "B")
        self.assertEqual(cmp_res["verdict"]["winner"], "B")
        self.assertEqual(cmp_res["verdict"]["winner_label"], "model-b-35b")

        # Accuracy + VRAM health must beat slightly faster degraded offload
        run_degraded = json.loads(json.dumps(run_b))
        run_degraded["label"] = "fast-but-degraded"
        run_degraded["setup"]["vram_regime"] = "degraded_offload"
        run_degraded["summary_metrics"]["vram_regime"] = "degraded_offload"
        run_degraded["summary_metrics"]["grounding_accuracy_pct"] = 50.0
        run_degraded["summary_metrics"]["json_validity_pct"] = 50.0
        cmp_trade = setup_compare.compare_probe_reports(run_a, run_degraded)
        self.assertEqual(cmp_trade["verdict"]["winner"], "A")
        self.assertTrue(cmp_trade["verdict"]["tradeoffs"])

        # Identical reports tie cleanly
        cmp_tie = setup_compare.compare_probe_reports(run_a, run_a)
        self.assertEqual(cmp_tie["verdict"]["winner"], "tie")

    def test_compare_probe_files_errors_fail_closed(self) -> None:
        bad_json = self.tmp / "bad.json"
        bad_json.write_text("{not-json", encoding="utf-8")
        good_json = self.tmp / "good.json"
        good_json.write_text(json.dumps({"summary_metrics": {"pp_tok_s": 100}}), encoding="utf-8")

        r_bad = setup_compare.compare_probe_files(str(bad_json), str(good_json))
        self.assertEqual(r_bad["status"], "error")
        self.assertIn("Invalid JSON", r_bad["reason"])

        r_miss = setup_compare.compare_probe_files(str(self.tmp / "missing.json"), str(good_json))
        self.assertEqual(r_miss["status"], "error")

    def test_cli_compare_models_probe_and_compare_end_to_end(self) -> None:
        file_a = self.tmp / "run_a.json"
        file_b = self.tmp / "run_b.json"
        cmp_out = self.tmp / "cmp.json"

        prof_a = _make_profile(model_id="alpha-26b", tier="M", ctx=65536, pp=1100.0, tg=70.0)
        prof_b = _make_profile(model_id="beta-35b", tier="L", ctx=131072, pp=1650.0, tg=95.0)

        with mock.patch("apprentice.setup_compare.discover_backend", return_value=prof_a), \
             mock.patch("apprentice.setup_compare.chat_completion", side_effect=_good_chat_mock), \
             mock.patch("apprentice.setup_compare.probe_local_gpus", return_value=_fake_gpus()):
            buf_a = io.StringIO()
            with contextlib.redirect_stdout(buf_a):
                rc_a = cli_main.main([
                    "compare-models", "--probe", "--no-calibrate",
                    "--label", "alpha", "--out", str(file_a), "--format", "text",
                ])
        self.assertEqual(rc_a, 0)
        self.assertIn("Apprentice Local Setup Probe", buf_a.getvalue())
        self.assertTrue(file_a.is_file())
        parsed_a = json.loads(file_a.read_text(encoding="utf-8"))
        self.assertEqual(parsed_a["label"], "alpha")
        self.assertEqual(parsed_a["mode"], "local-gpu")
        self.assertEqual(parsed_a["summary_metrics"]["pp_tok_s"], 1100.0)

        with mock.patch("apprentice.setup_compare.discover_backend", return_value=prof_b), \
             mock.patch("apprentice.setup_compare.chat_completion", side_effect=_good_chat_mock), \
             mock.patch("apprentice.setup_compare.probe_local_gpus", return_value=_fake_gpus()):
            buf_b = io.StringIO()
            with contextlib.redirect_stdout(buf_b):
                rc_b = cli_main.main([
                    "compare-models", "--probe", "--no-calibrate",
                    "--label", "beta", "--out", str(file_b), "--format", "json",
                ])
        self.assertEqual(rc_b, 0)
        parsed_b = json.loads(buf_b.getvalue())
        self.assertEqual(parsed_b["label"], "beta")
        self.assertEqual(parsed_b["mode"], "local-gpu")
        self.assertEqual(parsed_b["summary_metrics"]["pp_tok_s"], 1650.0)

        # Compare in text format
        buf_txt = io.StringIO()
        with contextlib.redirect_stdout(buf_txt):
            rc_txt = cli_main.main([
                "compare-models", "--compare", str(file_a), str(file_b), "--format", "text",
            ])
        self.assertEqual(rc_txt, 0)
        txt_out = buf_txt.getvalue()
        self.assertIn("Apprentice Local-Model Comparison", txt_out)
        self.assertIn("Prefill (`pp_tok_s`)", txt_out)
        self.assertIn("**Verdict:**", txt_out)

        # Compare in JSON format saved to --out
        buf_js = io.StringIO()
        with contextlib.redirect_stdout(buf_js):
            rc_js = cli_main.main([
                "compare-models", "--compare", str(file_a), str(file_b),
                "--format", "json", "--out", str(cmp_out),
            ])
        self.assertEqual(rc_js, 0)
        self.assertTrue(cmp_out.is_file())
        cmp_obj = json.loads(cmp_out.read_text(encoding="utf-8"))
        self.assertEqual(cmp_obj["status"], "ok")
        self.assertEqual(cmp_obj["verdict"]["winner"], "B")

        # Mutually exclusive flags fail closed with rc=2
        buf_err = io.StringIO()
        with contextlib.redirect_stdout(buf_err):
            rc_err = cli_main.main(["compare-models", "--probe", "--compare", str(file_a), str(file_b)])
        self.assertEqual(rc_err, 2)

        # Refuses overwriting input probe file with --compare --out
        orig_a_bytes = file_a.read_bytes()
        buf_ow = io.StringIO()
        with contextlib.redirect_stdout(buf_ow):
            rc_ow = cli_main.main(["compare-models", "--compare", str(file_a), str(file_b), "--out", str(file_a)])
        self.assertEqual(rc_ow, 2)
        self.assertEqual(file_a.read_bytes(), orig_a_bytes)

    def test_extras_benchmarks_isolation_and_zero_core_imports(self) -> None:
        # Old top-level benchmarks/ is gone; relocated suite lives in extras/benchmarks/
        self.assertFalse((REPO_ROOT / "benchmarks").exists())
        extras_bench = REPO_ROOT / "extras" / "benchmarks"
        self.assertTrue((extras_bench / "benchmark_suite.py").is_file())
        self.assertTrue((extras_bench / "compare_runs.py").is_file())
        self.assertTrue((extras_bench / "BASELINE_SEAL.json").is_file())
        self.assertTrue((extras_bench / "results" / ".gitkeep").is_file())

        # .geminiignore excludes extras/benchmarks/ and .gitignore covers extras/benchmarks/results/*
        geminiignore = (REPO_ROOT / ".geminiignore").read_text(encoding="utf-8")
        self.assertIn("extras/benchmarks/", geminiignore)
        gitignore = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")
        self.assertIn("extras/benchmarks/results/*", gitignore)
        self.assertIn("!extras/benchmarks/results/.gitkeep", gitignore)

        # Pure stdlib + zero benchmarks imports across apprentice/ and scripts/install.py
        stdlib = set(sys.stdlib_module_names) | set(sys.builtin_module_names) | {"__future__"}
        targets = sorted((REPO_ROOT / "apprentice").rglob("*.py")) + [REPO_ROOT / "scripts" / "install.py"]
        for py_file in targets:
            if "__pycache__" in py_file.parts:
                continue
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".")[0]
                        self.assertNotIn(top, {"benchmarks", "extras"}, f"{py_file} imports {alias.name}")
                        if py_file.is_relative_to(REPO_ROOT / "apprentice"):
                            self.assertIn(top, stdlib | {"apprentice"}, f"{py_file} imports non-stdlib {alias.name}")
                elif isinstance(node, ast.ImportFrom) and not node.level and node.module:
                    top = node.module.split(".")[0]
                    self.assertNotIn(top, {"benchmarks", "extras"}, f"{py_file} imports from {node.module}")
                    if py_file.is_relative_to(REPO_ROOT / "apprentice"):
                        self.assertIn(top, stdlib | {"apprentice"}, f"{py_file} imports non-stdlib {node.module}")

        # Installer bundles contain zero benchmark files
        for kind in ("antigravity", "claude", "cursor"):
            bundle = install_script.build_bundle(kind, repo_root=REPO_ROOT, python_bin=sys.executable)
            for rel in bundle:
                self.assertNotIn("benchmark", rel.lower(), f"Installer {kind} bundled unexpected file {rel}")


if __name__ == "__main__":
    unittest.main()
