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
            raw_tokens=1550,
            target_out_tokens=280,
            file_count=4,
            has_question=True,
            has_diff=False,
            host=local,
        )
        self.assertTrue(win_local_3f, "Local primary should earn concise GPU diagnosis on 3+ file bundle >= 1450 tok")

        win_local_small, _ = evaluate_gpu_breakeven(
            raw_tokens=1150,
            target_out_tokens=280,
            file_count=4,
            has_question=True,
            has_diff=False,
            host=local,
        )
        self.assertFalse(win_local_small, "Small <=1450 tok multi-file bundle should stay instant 0-GPU passthrough")

        cloud = HostProfile()
        cloud.configure_transport("https://api.openai.com/v1")
        cloud.record_primary_turn(output_tokens=200, elapsed_s=1.1, input_tokens=3000)
        win_cloud_mid, reason_mid = evaluate_gpu_breakeven(
            raw_tokens=4500,
            target_out_tokens=500,
            file_count=3,
            has_question=True,
            has_diff=True,
            host=cloud,
        )
        self.assertFalse(win_cloud_mid, f"Fast cloud primary should avoid GPU stall on mid-size payload: {reason_mid}")

        # Fast cloud primary protects against local GPU latency inversion even on large payloads
        win_cloud_large, _ = evaluate_gpu_breakeven(
            raw_tokens=20000,
            target_out_tokens=600,
            file_count=4,
            has_question=True,
            has_diff=True,
            host=cloud,
        )
        self.assertFalse(win_cloud_large, "Fast cloud primary should avoid slower local GPU stall")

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


if __name__ == "__main__":
    unittest.main()
