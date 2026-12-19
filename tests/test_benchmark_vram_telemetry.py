"""Targeted offline hardening tests for Plan A GPU/VRAM telemetry, dual-GPU fingerprinting, inkling thinking hint, and cross-GPU comparison."""
from __future__ import annotations

import ctypes
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from tests._test_compat import make_dir_link, unlink_dir_link

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
BENCH_DIR = REPO_ROOT / "extras" / "benchmarks"
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

from apprentice import backends  # noqa: E402
import benchmark_suite  # noqa: E402
import compare_runs  # noqa: E402


def _pack_xe_mem_regions(regions: list[tuple[int, int, int]]) -> bytes:
    """Build a synthetic struct drm_xe_query_mem_regions payload: list of (mem_class, total_bytes, used_bytes)."""
    buf = bytearray(struct.pack("<II", len(regions), 0))
    for i, (mc, tot, used) in enumerate(regions):
        buf.extend(struct.pack("<HHIQQQQ6Q", mc, i, 4096, tot, used, tot if mc == 1 else 0, used if mc == 1 else 0, 0, 0, 0, 0, 0, 0))
    return bytes(buf)


def _make_fake_xe_ioctl(payload: bytes):
    def _fake_ioctl(_fd: int, _req: int, arg: bytearray, _mutate: bool = True) -> int:
        ext, q, sz, ptr, r0, r1 = struct.unpack("<QIIQ2Q", arg)
        if sz == 0:
            arg[:] = struct.pack("<QIIQ2Q", ext, q, len(payload), ptr, r0, r1)
        else:
            ctypes.memmove(ptr, payload, min(sz, len(payload)))
        return 0
    return _fake_ioctl


def _make_drm_card(root: Path, name: str, vendor: str, device: str, driver: str, *, amd_tot: int = 0, amd_used: int = 0, render_node: str = "") -> Path:
    dev = root / name / "device"
    dev.mkdir(parents=True)
    (dev / "vendor").write_text(vendor + "\n", encoding="utf-8")
    (dev / "device").write_text(device + "\n", encoding="utf-8")
    drv_target = root / "_drivers" / driver
    drv_target.mkdir(parents=True, exist_ok=True)
    if not make_dir_link(drv_target, dev / "driver"):
        raise unittest.SkipTest("Symlink/junction privilege unavailable")
    if amd_tot:
        (dev / "mem_info_vram_total").write_text(f"{amd_tot}\n", encoding="utf-8")
        (dev / "mem_info_vram_used").write_text(f"{amd_used}\n", encoding="utf-8")
    if render_node:
        (dev / "drm" / render_node).mkdir(parents=True)
    return root / name


class TestBenchmarkVramTelemetry(unittest.TestCase):
    def test_v0_xe_ioctl_parsing_and_sysmem_skip(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            drm = Path(td)
            _make_drm_card(drm, "card0", "0x8086", "0xe211", "xe", render_node="renderD129")
            payload = _pack_xe_mem_regions([
                (0, 67_331_801_088, 650_801_152),   # SYSMEM 62.71 GiB (must be ignored)
                (1, 25_669_140_480, 18_844_532_736),  # VRAM 23.91 / 17.55 GiB
            ])
            with mock.patch("apprentice.backends.os.open", return_value=99), \
                 mock.patch("apprentice.backends.os.close"), \
                 mock.patch("apprentice.backends.fcntl.ioctl", side_effect=_make_fake_xe_ioctl(payload)), \
                 mock.patch("apprentice.backends.shutil.which", return_value=None):
                gpus = backends.probe_local_gpus(drm_root=drm)
            self.assertEqual(len(gpus), 1)
            self.assertEqual(gpus[0]["card"], "card0")
            self.assertEqual(gpus[0]["driver"], "xe")
            self.assertEqual(gpus[0]["total_gib"], 23.91)
            self.assertEqual(gpus[0]["used_gib"], 17.55)
            self.assertEqual(gpus[0]["free_gib"], 6.36)

    def test_v1_dual_gpu_bidirectional_selection_and_override(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            drm = Path(td)
            _make_drm_card(drm, "card0", "0x8086", "0xe211", "xe", render_node="renderD129")
            _make_drm_card(drm, "card1", "0x1002", "0x7550", "amdgpu", amd_tot=17_095_983_104, amd_used=1_868_292_096)
            payload_b60_active = _pack_xe_mem_regions([(1, 25_669_140_480, 18_844_532_736)])
            nv_proc = mock.Mock(returncode=0, stdout="0, 16384, 512\n1, 24576, 12288\n")
            with mock.patch("apprentice.backends.os.open", return_value=99), \
                 mock.patch("apprentice.backends.os.close"), \
                 mock.patch("apprentice.backends.fcntl.ioctl", side_effect=_make_fake_xe_ioctl(payload_b60_active)), \
                 mock.patch("apprentice.backends.shutil.which", return_value="/usr/bin/nvidia-smi"), \
                 mock.patch("apprentice.backends.subprocess.run", return_value=nv_proc):
                gpus = backends.probe_local_gpus(drm_root=drm)
            self.assertEqual([g["card"] for g in gpus], ["card0", "card1", "nvidia0", "nvidia1"])
            with mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("APPRENTICE_BENCH_GPU", None)
                # B60 active (17.55 GiB) beats idle RX 9070 XT (1.74 GiB) & nvidia1 (12.0 GiB)
                self.assertEqual(backends.select_active_gpu(gpus)["card"], "card0")
                # Explicit override wins even when lower usage
                self.assertEqual(backends.select_active_gpu(gpus, preferred="card1")["card"], "card1")
                self.assertEqual(backends.select_active_gpu(gpus, preferred="nvidia1")["card"], "nvidia1")
            # Reverse: RX 9070 XT active (13.22 GiB) beats idle B60 (0.05 GiB)
            swapped = [
                {"card": "card0", "driver": "xe", "total_gib": 23.91, "used_gib": 0.05, "free_gib": 23.86},
                {"card": "card1", "driver": "amdgpu", "total_gib": 15.92, "used_gib": 13.22, "free_gib": 2.70},
            ]
            self.assertEqual(backends.select_active_gpu(swapped, preferred="")["card"], "card1")

    def test_v2_adversarial_ioctl_faults_and_cross_os_portability(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            drm = Path(td)
            _make_drm_card(drm, "card0", "0x8086", "0xe211", "xe", render_node="renderD129")
            _make_drm_card(drm, "card1", "0x1002", "0x7550", "amdgpu", amd_tot=17_095_983_104, amd_used=2_147_483_648)
            _make_drm_card(drm, "card2", "0x8086", "0x1234", "amdgpu", amd_tot=2 * 1024**3, amd_used=512 * 1024**2)  # <=4 GiB iGPU skipped
            # 1) PermissionError on xe falls back cleanly to card1
            with mock.patch("apprentice.backends.os.open", side_effect=PermissionError("denied")), \
                 mock.patch("apprentice.backends.shutil.which", return_value=None):
                gpus = backends.probe_local_gpus(drm_root=drm)
            self.assertEqual([g["card"] for g in gpus], ["card1"])
            # 2) Truncated / malformed ioctl bounds (num_regions=99 on 16-byte buffer) fail-closed
            bad_payload = struct.pack("<IIQ", 99, 0, 0)
            with mock.patch("apprentice.backends.os.open", return_value=99), \
                 mock.patch("apprentice.backends.os.close"), \
                 mock.patch("apprentice.backends.fcntl.ioctl", side_effect=_make_fake_xe_ioctl(bad_payload)), \
                 mock.patch("apprentice.backends.shutil.which", return_value=None):
                self.assertIsNone(backends._query_xe_vram_bytes(drm / "card0"))
            # 3) Non-Linux (fcntl=None) skips xe ioctl cleanly without raising
            with mock.patch("apprentice.backends.fcntl", None):
                self.assertIsNone(backends._query_xe_vram_bytes(drm / "card0"))

    def test_v3_multitile_xe_sum_and_dual_gpu_hw_fingerprint_isolation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            drm = Path(td)
            _make_drm_card(drm, "card0", "0x8086", "0xe211", "xe", render_node="renderD129")
            mt_payload = _pack_xe_mem_regions([
                (1, 12 * 1024**3, 8 * 1024**3),
                (1, 12 * 1024**3, 6 * 1024**3),
            ])
            with mock.patch("apprentice.backends.os.open", return_value=99), \
                 mock.patch("apprentice.backends.os.close"), \
                 mock.patch("apprentice.backends.fcntl.ioctl", side_effect=_make_fake_xe_ioctl(mt_payload)):
                tot, used = backends._query_xe_vram_bytes(drm / "card0") or (0, 0)
            self.assertEqual((tot, used), (24 * 1024**3, 14 * 1024**3))

        # Dual-GPU _detect_hw_fingerprint isolates active card0 vs card1 without static cache collision
        old_cache = backends._HW_FINGERPRINT_CACHE
        try:
            backends._HW_FINGERPRINT_CACHE = None
            b60_hot = [
                {"card": "card0", "driver": "xe", "total_gib": 23.91, "used_gib": 17.55, "free_gib": 6.36},
                {"card": "card1", "driver": "amdgpu", "total_gib": 15.92, "used_gib": 1.50, "free_gib": 14.42},
            ]
            rx_hot = [
                {"card": "card0", "driver": "xe", "total_gib": 23.91, "used_gib": 0.05, "free_gib": 23.86},
                {"card": "card1", "driver": "amdgpu", "total_gib": 15.92, "used_gib": 13.20, "free_gib": 2.72},
            ]
            with mock.patch("apprentice.backends.probe_local_gpus", return_value=b60_hot):
                hw_b60 = backends._detect_hw_fingerprint()
            with mock.patch("apprentice.backends.probe_local_gpus", return_value=rx_hot):
                hw_rx = backends._detect_hw_fingerprint()
            self.assertNotEqual(hw_b60, hw_rx)
            self.assertIsNone(backends._HW_FINGERPRINT_CACHE)  # multi-GPU never pins static cache
        finally:
            backends._HW_FINGERPRINT_CACHE = old_cache

    def test_v4_thinking_hint_inkling_and_benchmark_suite_wrapper(self) -> None:
        self.assertIsNotNone(backends.THINKING_HINT_RE.search("inkling-2-mini-ud-q4_k_xl"))
        self.assertIsNotNone(backends.THINKING_HINT_RE.search("Inkling"))
        self.assertIsNone(backends.THINKING_HINT_RE.search("llama-3.3-8b-instruct"))

        fake_gpus = [{"card": "card0", "driver": "xe", "total_gib": 23.91, "used_gib": 17.55, "free_gib": 6.36}]
        with mock.patch("apprentice.backends.probe_local_gpus", return_value=fake_gpus):
            res = benchmark_suite._read_vram_gib()
        self.assertEqual(res, {"card": "card0", "driver": "xe", "total_gib": 23.91, "used_gib": 17.55, "free_gib": 6.36})

    def test_v5_compare_runs_cross_gpu_footer_and_baseline_seal(self) -> None:
        # Cross-GPU footer shows both totals; matched GPU footer stays single total
        svg_cross = "\n".join(compare_runs._svg_footer(
            {"meta": {"wave": "3B", "context_length": 49152, "slots": 2, "vram_total_gib": 23.91, "cand_vram_total_gib": 23.91, "base_vram_total_gib": 15.92}},
            1600, 1000, "note",
        ))
        self.assertIn("23.9 vs 15.9 GiB VRAM", svg_cross)
        svg_same = "\n".join(compare_runs._svg_footer(
            {"meta": {"wave": "3B", "context_length": 49152, "slots": 2, "vram_total_gib": 15.92, "cand_vram_total_gib": 15.92, "base_vram_total_gib": 15.92}},
            1600, 1000, "note",
        ))
        self.assertIn("15.9 GiB VRAM", svg_same)
        self.assertNotIn(" vs ", svg_same)

        ok, _dig, errs = benchmark_suite.verify_seal()
        self.assertTrue(ok, f"BASELINE_SEAL verification failed: {errs}")


if __name__ == "__main__":
    unittest.main()
