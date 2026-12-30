"""Tests for universal signal classification, host-speed GPU breakeven, and single router."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from apprentice.core.router import RuntimeState, decide_and_execute
from apprentice.core.signals import HostProfile, analyze_payload, evaluate_gpu_breakeven


class TestRouterAndSignals(unittest.TestCase):
    def test_host_speed_breakeven_adapts_local_vs_fast_cloud(self) -> None:
        local = HostProfile()
        local.configure_transport("http://127.0.0.1:8081/v1")
        local.record_primary_turn(output_tokens=160, elapsed_s=4.5, input_tokens=2000)
        win_local, _ = evaluate_gpu_breakeven(
            raw_tokens=4500,
            target_out_tokens=500,
            file_count=3,
            has_question=True,
            has_diff=True,
            host=local,
        )
        self.assertTrue(win_local, "Local slower primary should earn GPU synthesis on multi-file diff")

        win_local_3f, _ = evaluate_gpu_breakeven(
            raw_tokens=3400,
            target_out_tokens=600,
            file_count=4,
            has_question=True,
            has_diff=False,
            host=local,
        )
        self.assertTrue(win_local_3f, "Local primary should earn GPU synthesis on multi-file bundle >= 3200 tok")

        win_local_small, _ = evaluate_gpu_breakeven(
            raw_tokens=2500,
            target_out_tokens=500,
            file_count=4,
            has_question=True,
            has_diff=False,
            host=local,
        )
        self.assertFalse(win_local_small, "Small <=3200 tok (<=10KB passthrough) bundle should stay instant 0-GPU")

        cloud = HostProfile()
        cloud.configure_transport("https://api.openai.com/v1")
        cloud.record_primary_turn(output_tokens=200, elapsed_s=1.1, input_tokens=3000)
        win_cloud_small, reason_small = evaluate_gpu_breakeven(
            raw_tokens=4000,
            target_out_tokens=500,
            file_count=3,
            has_question=True,
            has_diff=True,
            host=cloud,
        )
        self.assertFalse(win_cloud_small, f"Fast cloud primary should stay instant below 4500-tok floor: {reason_small}")

        # Efficiency > Speed: large paid-API bundles earn free local GPU compression when sidecar is healthy
        win_cloud_large, _ = evaluate_gpu_breakeven(
            raw_tokens=20000,
            target_out_tokens=1200,
            file_count=4,
            has_question=True,
            has_diff=True,
            host=cloud,
        )
        self.assertTrue(win_cloud_large, "Large cloud API bundle should earn local GPU quota savings")

        # Stalled/crawling sidecar still fails closed even on large bundles
        crawling = HostProfile(primary_is_local=False, sidecar_gen_tps=12.0, sidecar_prefill_tps=500.0)
        win_crawl, _ = evaluate_gpu_breakeven(
            raw_tokens=12000,
            target_out_tokens=1200,
            file_count=4,
            has_question=True,
            has_diff=False,
            host=crawling,
        )
        self.assertFalse(win_crawl, "Crawling sidecar exceeding latency sanity cap must be skipped")

        # When cloud host operates in slower deep-reasoning regime, GPU dynamically re-activates on large bundles
        slow_cloud = HostProfile()
        slow_cloud.configure_transport("https://api.openai.com/v1")
        for _ in range(5):
            slow_cloud.record_primary_turn(output_tokens=150, elapsed_s=5.5, input_tokens=4000)
        win_slow_cloud, _ = evaluate_gpu_breakeven(
            raw_tokens=12000,
            target_out_tokens=500,
            file_count=4,
            has_question=True,
            has_diff=True,
            host=slow_cloud,
        )
        self.assertTrue(win_slow_cloud, "Slower measured cloud reasoning regime should unlock GPU on large bundles")

    def test_payload_classifier_distinguishes_logs_vs_dense_prose(self) -> None:
        log = "\n".join([f"2026-12-28T10:00:{i%60:02d}Z INFO job={i} status=ok ms={i}" for i in range(120)])
        sig_log = analyze_payload(log, ext=".log")
        self.assertTrue(sig_log.is_log_like)
        self.assertFalse(sig_log.is_prose_dense)

        prose = "\n".join(
            [
                f"Section {i}: Unique architectural constraint number {i} mandates explicit cryptographic sealing "
                f"of fixture manifest hash H{i:03d} prior to execution across node cluster {i * 3}."
                for i in range(40)
            ]
        )
        sig_prose = analyze_payload(prose, ext=".md")
        self.assertTrue(sig_prose.is_prose_dense)
        self.assertFalse(sig_prose.is_log_like)

        rep_code = "\n".join(
            [f"def rule_{i:03d}(x: int) -> int:\n    return x + {i}\n" for i in range(120)]
        )
        sig_code = analyze_payload(rep_code, ext=".py")
        self.assertFalse(sig_code.is_log_like)
        self.assertFalse(sig_code.is_prose_dense)

    def test_router_0gpu_never_probes_and_emits_auditable_telemetry(self) -> None:
        rt = RuntimeState(gpu_gate="off")
        st = decide_and_execute({"action": "status"}, rt)
        self.assertTrue(st["ok"])
        self.assertFalse(st["gpu_allowed"])
        self.assertEqual(st["sidecar"]["reason"], "gpu_gate_off")
        self.assertEqual(st["sidecar"]["probe_ms"], 0.0)

        with tempfile.TemporaryDirectory() as td:
            (Path(td) / "a.py").write_text("ALPHA = 1\n", encoding="utf-8")
            (Path(td) / "b.py").write_text("BETA = 2\n", encoding="utf-8")
            res = decide_and_execute(
                {"action": "read", "repo": td, "paths": ["a.py", "b.py"], "question": "List constants"},
                rt,
            )
            self.assertTrue(res["ok"])
            telem = res["telemetry"]
            self.assertEqual(telem["tool"], "apprentice_read")
            self.assertEqual(telem["tier"], "0-GPU")
            self.assertEqual(telem["gpu_elapsed_s"], 0.0)
            self.assertTrue(telem["route_reason"])
            self.assertIn("ALPHA = 1", res["text"])
            self.assertIn("BETA = 2", res["text"])

    def test_router_no_bloat_guard_falls_back_when_gpu_output_exceeds_raw_bytes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            paths = []
            for idx in range(4):
                p = Path(td) / f"mod_{idx}.py"
                p.write_text(
                    "\n".join(f"def helper_{idx}_{i}(x: int) -> int:\n    return x + {i}" for i in range(65)) + "\n",
                    encoding="utf-8",
                )
                paths.append(p.name)

            class _StubSidecar:
                def __init__(self, reply: str) -> None:
                    self._reply = reply

                def synthesize_grounded(self, **_kwargs: object) -> dict[str, object]:
                    return {
                        "text": self._reply,
                        "summary": self._reply,
                        "verified_spans": 4,
                        "invalid_cites": 0,
                        "anchored_pct": 100.0,
                        "gpu_elapsed_s": 1.2,
                        "max_tokens": 900,
                        "partial": False,
                    }

            # Case 1: GPU output is larger than raw input -> must fall back to deterministic 0-GPU
            rt_bloat = RuntimeState(gpu_gate="auto")
            rt_bloat.sidecar = _StubSidecar("x" * 40_000)  # type: ignore[assignment]
            res_bloat = decide_and_execute(
                {"action": "read", "repo": td, "paths": paths, "question": "Summarize helper functions"},
                rt_bloat,
            )
            self.assertTrue(res_bloat["ok"])
            self.assertEqual(res_bloat["telemetry"]["tier"], "0-GPU")
            self.assertNotEqual(res_bloat["telemetry"]["route"], "gpu_synthesis")

            # Case 2: GPU output genuinely shrinks raw input -> returns gpu_synthesis
            rt_lean = RuntimeState(gpu_gate="auto")
            rt_lean.sidecar = _StubSidecar("[apprentice:gpu_verified spans=4]\n- mod_0.py#L1-L2")  # type: ignore[assignment]
            res_lean = decide_and_execute(
                {"action": "read", "repo": td, "paths": paths, "question": "Summarize helper functions"},
                rt_lean,
            )
            self.assertTrue(res_lean["ok"])
            self.assertEqual(res_lean["telemetry"]["route"], "gpu_synthesis")
            self.assertEqual(res_lean["telemetry"]["tier"], "L")
            self.assertGreater(res_lean["telemetry"]["net_tokens_saved"], 0)

    def test_router_no_question_moderate_bundle_returns_lossless_passthrough(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            paths = []
            for idx in range(5):
                p = Path(td) / f"doc_{idx}.md"
                p.write_text(
                    "\n".join(f"Line {i}: distinct specification clause {idx}-{i} with pin PF{i % 9}." for i in range(60)) + "\n",
                    encoding="utf-8",
                )
                paths.append(p.name)
            rt = RuntimeState(gpu_gate="auto")
            res = decide_and_execute({"action": "read", "repo": td, "paths": paths}, rt)
            self.assertTrue(res["ok"])
            self.assertEqual(res["telemetry"]["tier"], "0-GPU")
            self.assertEqual(res["telemetry"]["route"], "passthrough")
            self.assertNotIn("omitted_index", res["text"])
            self.assertIn("doc_4.md#L1-L60", res["text"])

    def test_exhaustive_doc_audit_passthrough_vs_targeted_fallback_telemetry(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            for idx in range(3):
                (p / f"guide_{idx}.md").write_text(
                    "\n".join(f"Paragraph {idx}-{i}: detailed hardware specification and assembly guidance." for i in range(160)) + "\n",
                    encoding="utf-8",
                )
            (p / "hardware.cfg").write_text(
                "\n".join(f"[fan_generic f{i}]\npin: PF{i % 9}\nshutdown_speed: 0" for i in range(40)) + "\n",
                encoding="utf-8",
            )
            class _OfflineSidecar:
                def __init__(self) -> None:
                    self.calls = 0

                def synthesize_grounded(self, **kwargs: object) -> None:
                    self.calls += 1
                    diag = kwargs.get("diag")
                    if isinstance(diag, dict):
                        diag["reason"] = "offline"
                        diag["gpu_elapsed_s"] = 0.0
                    return None

            paths = ["guide_0.md", "guide_1.md", "guide_2.md", "hardware.cfg"]
            rt_ex = RuntimeState(gpu_gate="auto")
            stub_ex = _OfflineSidecar()
            rt_ex.sidecar = stub_ex  # type: ignore[assignment]
            res_ex = decide_and_execute(
                {"action": "read", "repo": td, "paths": paths, "question": "Review docs for contradictions and defects."},
                rt_ex,
            )
            self.assertTrue(res_ex["ok"])
            self.assertEqual(stub_ex.calls, 0)
            self.assertEqual(res_ex["telemetry"]["route"], "passthrough")
            self.assertIn("passthrough_exhaustive", res_ex["telemetry"]["route_reason"])

            rt_tgt = RuntimeState(gpu_gate="auto")
            stub_tgt = _OfflineSidecar()
            rt_tgt.sidecar = stub_tgt  # type: ignore[assignment]
            res_tgt = decide_and_execute(
                {"action": "read", "repo": td, "paths": paths, "question": "Which pin does f0 use?"},
                rt_tgt,
            )
            self.assertTrue(res_tgt["ok"])
            self.assertEqual(stub_tgt.calls, 1)
            self.assertIn("+gpu_fb(", res_tgt["telemetry"]["route_reason"])


if __name__ == "__main__":
    unittest.main()
