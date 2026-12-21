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
    if "has_bug" in system_prompt:
        is_bug = "tokens <= cost" in user_prompt
        content = json.dumps({"has_bug": is_bug, "reason": "overdraft" if is_bug else "clean"})
    elif "clamp_port" in system_prompt:
        content = "def clamp_port(port: int) -> int:\n    return max(1024, min(65535, int(port)))\n"
    elif "policy_aux.py" in user_prompt:
        content = json.dumps({
            "summary": "Both files define min port 1024.",
            "items": [
                {"file": "sample_router.py", "start_line": 22, "end_line": 28, "quote": "if port < 1024 or port > 65535:"},
                {"file": "policy_aux.py", "start_line": 1, "end_line": 3, "quote": "REQUIRED_MIN_PORT = 1024"},
            ],
        })
    elif '"slot"' in user_prompt:
        content = '{"slot": 1, "ok": true}'
    elif "items" in system_prompt:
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
        content = json.dumps(payload)
    else:
        payload = {
            "max_retries": 3,
            "default_timeout_s": 15.0,
            "loopback_only": True,
        }
        content = json.dumps(payload)
    return {
        "content": content,
        "finish_reason": "stop",
        "prompt_tokens": 320,
        "completion_tokens": 90,
        "elapsed_s": 0.12,
        "saw_thinking": False,
        "context_truncated_by_server": False,
        "cached_tokens": 256 if "modulus constant" in user_prompt else 0,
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

    def test_setup_probe_online_gpu_invalid_json_blocks_unless_overridden(self) -> None:
        prof = _make_profile(model_id="weak-model-4b", tier="S", ctx=16384, pp=420.0, tg=35.0, slots=1)
        res = setup_compare.run_setup_probe(
            gpu_policy="auto",
            calibrate=False,
            discover_fn=lambda **_kw: prof,
            chat_fn=_bad_chat_mock,
            gpu_probe_fn=lambda: [],
        )
        self.assertEqual(res["status"], "blocked")
        self.assertEqual(res["setup_verdict"], "blocked")
        self.assertFalse(res["overridden_by_user"])
        self.assertTrue(res["blockers"])
        self.assertEqual(res["summary_metrics"]["grounding_accuracy_pct"], 0.0)
        self.assertEqual(res["summary_metrics"]["json_validity_pct"], 0.0)
        self.assertTrue(res["gpu_probe"]["saw_thinking"])

        # Explicit user override permits proceeding while preserving blockers
        res_ov = setup_compare.run_setup_probe(
            gpu_policy="auto",
            calibrate=False,
            allow_broken=True,
            discover_fn=lambda **_kw: prof,
            chat_fn=_bad_chat_mock,
            gpu_probe_fn=lambda: [],
        )
        self.assertEqual(res_ov["status"], "ok")
        self.assertEqual(res_ov["setup_verdict"], "overridden")
        self.assertTrue(res_ov["overridden_by_user"])
        self.assertTrue(res_ov["blockers"])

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
             mock.patch("apprentice.setup_compare.probe_sse_ttft", return_value={"supported": True, "ttft_ms": 95.0, "first_token_was_reasoning": False, "saw_thinking": False}), \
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
             mock.patch("apprentice.setup_compare.probe_sse_ttft", return_value={"supported": True, "ttft_ms": 72.0, "first_token_was_reasoning": False, "saw_thinking": False}), \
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
        # Both legacy benchmarks/ and extras/benchmarks/ are extracted to standalone Alchemical-Benchmarks
        self.assertFalse((REPO_ROOT / "benchmarks").exists())
        self.assertFalse((REPO_ROOT / "extras" / "benchmarks").exists())
        self.assertTrue((REPO_ROOT / "docs" / "PUBLISHED_METRICS.json").is_file())

        # Pure stdlib + zero benchmarks/homunculus imports across apprentice/ and scripts/install.py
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
                        self.assertNotIn(top, {"benchmarks", "extras", "homunculus"}, f"{py_file} imports {alias.name}")
                        if py_file.is_relative_to(REPO_ROOT / "apprentice"):
                            self.assertIn(top, stdlib | {"apprentice"}, f"{py_file} imports non-stdlib {alias.name}")
                elif isinstance(node, ast.ImportFrom) and not node.level and node.module:
                    top = node.module.split(".")[0]
                    self.assertNotIn(top, {"benchmarks", "extras", "homunculus"}, f"{py_file} imports from {node.module}")
                    if py_file.is_relative_to(REPO_ROOT / "apprentice"):
                        self.assertIn(top, stdlib | {"apprentice"}, f"{py_file} imports non-stdlib {node.module}")

        # Installer bundles contain zero benchmark files
        for kind in ("antigravity", "claude", "cursor"):
            bundle = install_script.build_bundle(kind, repo_root=REPO_ROOT, python_bin=sys.executable)
            for rel in bundle:
                self.assertNotIn("benchmark", rel.lower(), f"Installer {kind} bundled unexpected file {rel}")

    def test_sse_ttft_probe_parses_sse_and_falls_back_gracefully(self) -> None:
        prof = _make_profile(tier="M")

        class _FakeResp:
            def __init__(self, ctype: str, lines: list[bytes]) -> None:
                self.headers = {"Content-Type": ctype}
                self._lines = lines
            def __enter__(self) -> "_FakeResp":
                return self
            def __exit__(self, *_a: object) -> None:
                return None
            def __iter__(self):
                return iter(self._lines)

        sse_lines = [
            b'data: {"choices":[{"delta":{"role":"assistant"}}]}\n',
            b'data: {"choices":[{"delta":{"content":"ok"}}]}\n',
            b"data: [DONE]\n",
        ]
        with mock.patch.object(setup_compare._LOOPBACK_OPENER, "open", return_value=_FakeResp("text/event-stream; charset=utf-8", sse_lines)):
            res_ok = setup_compare.probe_sse_ttft(prof)
        self.assertTrue(res_ok["supported"])
        self.assertIsInstance(res_ok["ttft_ms"], float)
        self.assertGreaterEqual(res_ok["ttft_ms"], 0.0)

        with mock.patch.object(setup_compare._LOOPBACK_OPENER, "open", return_value=_FakeResp("application/json", [b"{}"])):
            res_no = setup_compare.probe_sse_ttft(prof)
        self.assertFalse(res_no["supported"])
        self.assertIsNone(res_no["ttft_ms"])

        bad_prof = _make_profile(tier="M")
        bad_prof.api_url = "http://192.168.1.99:8080/v1"
        res_bad = setup_compare.probe_sse_ttft(bad_prof)
        self.assertFalse(res_bad["supported"])
        self.assertIsNone(res_bad["ttft_ms"])

    def test_tier_aware_probes_s_m_l_and_warm_kv_advice(self) -> None:
        def _rich_chat(_prof: ModelProfile, *, system_prompt: str, user_prompt: str, **_kw: object) -> dict[str, object]:
            if "has_bug" in system_prompt:
                is_bug = "BUG:" in user_prompt or "tokens <= cost" in user_prompt
                content = json.dumps({"has_bug": is_bug, "reason": "overdraft" if is_bug else "clean"})
            elif "clamp_port" in system_prompt:
                content = "def clamp_port(port: int) -> int:\n    return max(1024, min(65535, int(port)))\n"
            elif "policy_aux.py" in user_prompt:
                content = json.dumps({
                    "summary": "Both files define min port 1024.",
                    "items": [
                        {"file": "sample_router.py", "start_line": 22, "end_line": 28, "quote": "if port < 1024 or port > 65535:"},
                        {"file": "policy_aux.py", "start_line": 1, "end_line": 3, "quote": "REQUIRED_MIN_PORT = 1024"},
                    ],
                })
            elif '"slot"' in user_prompt:
                content = '{"slot": 1, "ok": true}'
            else:
                return _good_chat_mock(_prof, system_prompt=system_prompt, user_prompt=user_prompt)
            return {"content": content, "finish_reason": "stop", "prompt_tokens": 200, "completion_tokens": 40, "elapsed_s": 0.05, "saw_thinking": False}

        for tier, slots, expected_ids in (
            ("S", 1, ["diff_critic"]),
            ("M", 2, ["parallel_slots", "diff_critic", "bounded_draft_smoke"]),
            ("L", 3, ["parallel_slots", "diff_critic", "cross_file_anchor", "bounded_draft_smoke"]),
        ):
            prof = _make_profile(tier=tier, slots=slots)
            res = setup_compare.run_setup_probe(
                calibrate=False,
                discover_fn=lambda _p=prof, **_kw: _p,
                chat_fn=_rich_chat,
                sse_fn=lambda _p: {"supported": True, "ttft_ms": 85.5},
                gpu_probe_fn=lambda: [{"driver": "nvidia", "card": "gpu0", "total_gib": 8.0 if tier == "S" else 24.0, "used_gib": 7.1 if tier == "S" else 14.0, "free_gib": 0.9 if tier == "S" else 10.0}],
            )
            self.assertEqual(res["status"], "ok")
            self.assertTrue(res["gpu_probe"]["tier_probes_passed"], f"Tier {tier} probes failed: {res['gpu_probe']['tier_probes']}")
            self.assertEqual([tp["id"] for tp in res["gpu_probe"]["tier_probes"]], expected_ids)
            self.assertEqual(res["summary_metrics"]["ttft_ms"], 85.5)
            if tier == "S":
                syms = " ".join(a["symptom"] for a in res["tuning_advice"])
                self.assertIn("6.5 GiB", syms)

        # Flat cold-vs-warm KV speedup triggers cache-ram advisory
        advice = setup_compare.build_tuning_advice(
            {"tier": "M", "vram_regime": "full_vram", "max_slots": 2, "effective_slots": 1, "context_length": 16384, "hardware": {"total_gib": 16.0, "used_gib": 10.0, "free_gib": 6.0}},
            {"passed": True},
            {"executed": True, "saw_thinking": True, "grounding_accuracy_pct": 100.0, "json_validity_pct": 100.0, "warm_kv_prefix": {"executed": True, "prefill_significant": True, "cache_healthy": False, "cold_ms": 900.0, "warm_ms": 880.0, "speedup_ratio": 1.02}, "tier_probes": []},
        )
        blob = json.dumps(advice)
        self.assertIn("--cache-ram", blob)
        self.assertIn("--jinja", blob)
        self.assertIn("stepped down", blob)

    def test_optional_embeddings_probe_and_compare_extended_metrics(self) -> None:
        def _fake_embed_http(url: str, payload: dict[str, object] | None = None, **_kw: object) -> dict[str, object]:
            if url.endswith("/models"):
                return {"data": [{"id": "nomic-embed-text-v1.5"}]}
            # 5 vectors: doc0 (rel), doc1 (kv), doc2 (hard neg), q_prefixed, q_bare
            vecs = [
                [0.95, 0.30, 0.05, 0.0],
                [0.10, 0.98, 0.10, 0.0],
                [0.40, 0.20, 0.89, 0.0],
                [0.96, 0.27, 0.04, 0.0],
                [0.85, 0.45, 0.25, 0.0],
            ]
            return {"data": [{"index": i, "embedding": v} for i, v in enumerate(vecs)]}

        prof = _make_profile(tier="M", slots=2)
        res_a = setup_compare.run_setup_probe(
            calibrate=False,
            embed_url="http://127.0.0.1:8081/v1",
            discover_fn=lambda **_kw: prof,
            chat_fn=_good_chat_mock,
            sse_fn=lambda _p: {"supported": True, "ttft_ms": 180.0},
            embed_http_fn=_fake_embed_http,
            gpu_probe_fn=lambda: [{"driver": "xe", "card": "card1", "total_gib": 24.0, "used_gib": 22.5, "free_gib": 1.5}],
        )
        ep = res_a["embeddings_probe"]
        self.assertTrue(ep["executed"])
        self.assertTrue(ep["ok"])
        self.assertEqual(ep["model_id"], "nomic-embed-text-v1.5")
        self.assertEqual(ep["vector_dim"], 4)
        self.assertTrue(ep["top1_hit"])
        self.assertGreater(ep["cosine_margin"], 0.4)
        self.assertTrue(any("co-resident" in a["symptom"].lower() for a in res_a["tuning_advice"]))

        # Non-loopback embed URL fails closed
        bad_ep = setup_compare.run_embeddings_probe("http://10.0.0.5:8081/v1", http_fn=_fake_embed_http)
        self.assertFalse(bad_ep["ok"])
        self.assertIn("loopback", bad_ep["error"].lower())

        # Compare includes ttft_ms, warm_kv_speedup, vram_used_gib, and embeddings metrics
        res_b = json.loads(json.dumps(res_a))
        res_b["label"] = "tuned-candidate"
        res_b["summary_metrics"]["ttft_ms"] = 95.0
        res_b["summary_metrics"]["vram_used_gib"] = 18.0
        res_b["summary_metrics"]["embed_cosine_margin"] = 0.65
        cmp_res = setup_compare.compare_probe_reports(res_a, res_b)
        self.assertEqual(cmp_res["deltas"]["ttft_ms"]["better"], "B")
        self.assertEqual(cmp_res["deltas"]["vram_used_gib"]["better"], "B")
        self.assertIn("embed_cosine_margin", cmp_res["deltas"])
        md = setup_compare.format_setup_compare_text(cmp_res)
        self.assertIn("SSE TTFT", md)
        self.assertIn("Embed Cosine Margin", md)

    def test_setup_hard_blockers_soft_warnings_and_portability_repairs(self) -> None:
        # 1) _BUGGY_DIFF has no "# BUG:" spoiler comment
        self.assertNotIn("BUG:", setup_compare._BUGGY_DIFF)

        # 2) Prefill truncation + fallback_8192 + non-llamacpp backend advice
        prof_ol = _make_profile(model_id="qwen-14b", tier="S", ctx=8192, pp=600.0, tg=50.0, slots=1)
        prof_ol.backend = "ollama"
        prof_ol.context_source = "fallback_8192"
        res_ol = setup_compare.run_setup_probe(
            calibrate=True,
            discover_fn=lambda **_kw: prof_ol,
            calibrate_fn=lambda _p: {"ok": True, "elapsed_s": 0.3, "prefill_truncated": True, "profile": {}},
            chat_fn=_good_chat_mock,
            gpu_probe_fn=lambda: [{"driver": "metal", "card": "metal0", "total_gib": 16.0, "used_gib": None, "free_gib": None, "usable_vram_gib": 12.0}],
            host_ram_fn=lambda: 16.0,
        )
        self.assertEqual(res_ol["status"], "blocked")
        self.assertEqual(res_ol["setup_verdict"], "blocked")
        self.assertTrue(any("truncated" in b.lower() for b in res_ol["blockers"]))
        adv_blob = json.dumps(res_ol["tuning_advice"])
        self.assertIn("fallback_8192", adv_blob)
        self.assertIn("num_ctx", adv_blob)
        self.assertIn("static_total_only", adv_blob)
        self.assertNotIn("--ctx-size", adv_blob)
        rendered_blk = setup_compare.format_setup_compare_text(res_ol)
        self.assertIn("--allow-broken", rendered_blk)
        self.assertIn("static total 16.00 GiB (~12.00 GiB usable)", rendered_blk)

        # 3) Multi-GPU worst-card free VRAM triggers soft warning without blocking
        prof_mg = _make_profile(model_id="qwen4-35b", tier="L", ctx=131072, pp=1600.0, tg=90.0, slots=2)
        res_mg = setup_compare.run_setup_probe(
            calibrate=False,
            discover_fn=lambda **_kw: prof_mg,
            chat_fn=_good_chat_mock,
            gpu_probe_fn=lambda: [
                {"driver": "xe", "card": "card1", "total_gib": 24.0, "used_gib": 15.0, "free_gib": 9.0},
                {"driver": "amdgpu", "card": "card0", "total_gib": 16.0, "used_gib": 14.8, "free_gib": 1.2},
            ],
            host_ram_fn=lambda: 64.0,
        )
        self.assertEqual(res_mg["status"], "ok")
        self.assertEqual(res_mg["setup_verdict"], "ready_with_warnings")
        self.assertEqual(res_mg["setup"]["hardware"]["min_free_gib"], 1.2)
        self.assertEqual(res_mg["summary_metrics"]["vram_free_gib"], 9.0)
        self.assertEqual(res_mg["summary_metrics"]["vram_min_free_gib"], 1.2)
        self.assertEqual(len(res_mg["setup"]["hardware"]["gpus"]), 2)
        self.assertTrue(any("1.20 GiB free" in a["symptom"] for a in res_mg["tuning_advice"]))
        mg_txt = setup_compare.format_setup_compare_text(res_mg)
        self.assertIn("min free across 2 GPUs: 1.20 GiB", mg_txt)
        self.assertIn("[card1 / xe / 24.00 GiB]", mg_txt)

        # 3b) Offline fallback with GPUs present reports detected GPUs instead of generic healthy headroom
        from apprentice import backends as _b_mod
        self.assertTrue(callable(_b_mod.probe_host_ram_gib))
        off_prof = _make_profile(state="OFFLINE", model_id="", pp=0.0, tg=0.0)
        res_off_gpu = setup_compare.run_setup_probe(
            calibrate=False,
            discover_fn=lambda **_kw: off_prof,
            gpu_probe_fn=_fake_gpus,
            host_ram_fn=lambda: 32.0,
        )
        self.assertEqual(res_off_gpu["status"], "ok")
        self.assertEqual(res_off_gpu["setup"]["context_source"], "none")
        self.assertTrue(any("OFFLINE" in a["symptom"] and "1 GPU(s)" in a["symptom"] for a in res_off_gpu["tuning_advice"]))

        # 4) Warm-KV uses server-reported cached_tokens even when cold_ms < 350 ms
        def _zero_cache_chat(_p: ModelProfile, *, max_tokens: int = 16, **_kw: object) -> dict[str, object]:
            self.assertEqual(max_tokens, 1)
            return {"content": "stage_001", "finish_reason": "stop", "prompt_tokens": 2500, "completion_tokens": 1, "elapsed_s": 0.05, "saw_thinking": False, "cached_tokens": 0}
        wkv_miss = setup_compare.probe_warm_kv_prefix(prof_mg, chat_fn=_zero_cache_chat)
        self.assertTrue(wkv_miss["executed"])
        self.assertEqual(wkv_miss["cached_tokens"], 0)
        self.assertFalse(wkv_miss["cache_healthy"])

        # 5) SSE TTFT flags first-token reasoning leak
        class _ThinkResp:
            headers = {"Content-Type": "text/event-stream"}
            def __enter__(self): return self
            def __exit__(self, *_a): return None
            def __iter__(self):
                return iter([b'data: {"choices":[{"delta":{"reasoning_content":"hmm"}}]}\n', b"data: [DONE]\n"])
        with mock.patch.object(setup_compare._LOOPBACK_OPENER, "open", return_value=_ThinkResp()):
            sse_leak = setup_compare.probe_sse_ttft(prof_mg)
        self.assertTrue(sse_leak["first_token_was_reasoning"])
        self.assertTrue(sse_leak["saw_thinking"])

        # 6) Non-Nomic embeddings model skips Nomic prefixes cleanly
        seen_inputs: list[str] = []
        def _bge_http(url: str, payload: dict[str, object] | None = None, **_kw: object) -> dict[str, object]:
            if url.endswith("/models"):
                return {"data": [{"id": "bge-m3"}]}
            assert payload is not None
            seen_inputs.extend(payload["input"])  # type: ignore[arg-type]
            vecs = [[0.95, 0.2, 0.0], [0.1, 0.95, 0.0], [0.3, 0.2, 0.9], [0.96, 0.18, 0.0]]
            return {"data": [{"index": i, "embedding": v} for i, v in enumerate(vecs)]}
        ep_bge = setup_compare.run_embeddings_probe("http://127.0.0.1:8081/v1", http_fn=_bge_http, gpu_probe_fn=lambda: [])
        self.assertTrue(ep_bge["ok"])
        self.assertFalse(ep_bge["uses_nomic_prefixes"])
        self.assertIsNone(ep_bge["prefix_sanity_ok"])
        self.assertTrue(all(not s.startswith("search_") for s in seen_inputs))

        # 7) Comparison 5% speed deadband avoids N=1 jitter winner flips + scores tier_probes_passed
        base_r = {
            "schema_version": setup_compare.PROBE_SCHEMA_VERSION, "label": "a", "status": "ok", "mode": "local-gpu",
            "setup": {"backend": "llamacpp", "model_id": "m", "tier": "M", "context_length": 65536, "vram_regime": "full_vram"},
            "gpu_probe": {"executed": True, "tier_probes_passed": True, "saw_thinking": False},
            "summary_metrics": {"pp_tok_s": 1000.0, "tg_tok_s": 80.0, "grounding_accuracy_pct": 100.0, "json_validity_pct": 100.0, "wire_shrinkage_pct": 90.0, "gpu_wire_shrinkage_pct": 90.0, "probe_latency_ms": 500.0, "vram_regime": "full_vram", "tier": "M", "context_length": 65536, "tier_probes_passed": True, "saw_thinking": False},
        }
        jitter_r = json.loads(json.dumps(base_r))
        jitter_r["label"] = "b"
        jitter_r["summary_metrics"]["pp_tok_s"] = 1030.0  # +3% within 5% deadband
        jitter_r["summary_metrics"]["tg_tok_s"] = 82.0    # +2.5% within 5% deadband
        jitter_r["summary_metrics"]["probe_latency_ms"] = 485.0
        self.assertEqual(setup_compare.compare_probe_reports(base_r, jitter_r)["verdict"]["winner"], "tie")
        jitter_r["summary_metrics"]["tier_probes_passed"] = False
        self.assertEqual(setup_compare.compare_probe_reports(base_r, jitter_r)["verdict"]["winner"], "A")

        # 8) CLI --allow-broken exits 2 without override and 0 with override
        bad_prof = _make_profile(model_id="broken-4b", tier="S", ctx=16384, pp=400.0, tg=35.0, slots=1)
        with mock.patch("apprentice.setup_compare.discover_backend", return_value=bad_prof), \
             mock.patch("apprentice.setup_compare.chat_completion", side_effect=_bad_chat_mock), \
             mock.patch("apprentice.setup_compare.probe_sse_ttft", return_value={"supported": False, "ttft_ms": None, "reason": "offline_mock"}), \
             mock.patch("apprentice.setup_compare.probe_local_gpus", return_value=[]):
            with contextlib.redirect_stdout(io.StringIO()):
                rc_blk = cli_main.main(["compare-models", "--probe", "--no-calibrate"])
            with contextlib.redirect_stdout(io.StringIO()):
                rc_ov = cli_main.main(["compare-models", "--probe", "--no-calibrate", "--allow-broken"])
        self.assertEqual(rc_blk, 2)
        self.assertEqual(rc_ov, 0)


if __name__ == "__main__":
    unittest.main()
