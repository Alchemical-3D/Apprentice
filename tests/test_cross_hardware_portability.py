"""Comprehensive offline cross-hardware, cross-OS, and cross-backend portability test suite.

Covers NVIDIA (single, multi-GPU, 4 GiB, WSL2/MIG [N/A], Windows NVSMI path),
Apple Silicon / macOS Metal (unified memory + Intel Mac fallback), Windows 64-bit
winreg GPU detection (AMD/Intel/NVIDIA dedup), Linux DRM edge cases, CPU-only 0-GPU
hosts, multi-backend benchmark metadata (LM Studio, Ollama, llama.cpp, OpenAI-compat),
Windows CRLF baseline-seal equivalence, adaptive 0-GPU/Tier-S benchmark execution,
and cross-hardware comparison banners & SVG rendering.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import shutil
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
BENCH_DIR = REPO_ROOT / "extras" / "benchmarks"
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

from apprentice import backends  # noqa: E402
import benchmark_suite  # noqa: E402
import compare_runs  # noqa: E402


def _make_fake_winreg(entries: dict[str, dict[str, object]]) -> types.SimpleNamespace:
    """Build a minimal stdlib-compatible winreg mock for 64-bit Windows GPU registry tests."""
    root_token = "__ROOT__"

    class _KeyCtx:
        def __init__(self, name: str) -> None:
            self.name = name

        def __enter__(self) -> "_KeyCtx":
            return self

        def __exit__(self, *_a: object) -> None:
            return None

    def _open_key(key: object, sub_key: str) -> _KeyCtx:
        if key == "HKLM":
            return _KeyCtx(root_token)
        if isinstance(key, _KeyCtx) and key.name == root_token and sub_key in entries:
            return _KeyCtx(sub_key)
        raise OSError(f"Missing key: {sub_key}")

    def _enum_key(key: _KeyCtx, idx: int) -> str:
        names = list(entries.keys())
        if idx >= len(names):
            raise OSError("No more keys")
        return names[idx]

    def _query_val(key: _KeyCtx, val_name: str) -> tuple[object, int]:
        row = entries.get(key.name, {})
        if val_name not in row:
            raise OSError(f"Missing value: {val_name}")
        return row[val_name], 0

    return types.SimpleNamespace(
        HKEY_LOCAL_MACHINE="HKLM",
        OpenKey=_open_key,
        EnumKey=_enum_key,
        QueryValueEx=_query_val,
    )


def _synth_full_receipt(
    *,
    model_id: str,
    quant: str,
    card: str | None,
    driver: str | None,
    total_gib: float | None,
    used_gib: float | None,
    pp: float = 1800.0,
    tg: float = 70.0,
    wall_ms: float = 1200.0,
    backend: str = "lmstudio",
    slots: int = 2,
) -> dict:
    """Create a schema-complete synthetic Tier-M receipt for compare_runs cross-hardware testing."""
    free_gib = round(max(0.0, total_gib - used_gib), 2) if (total_gib is not None and used_gib is not None) else None

    def _read_case(raw_b: int, hits: int = 3, tot: int = 3) -> dict:
        tr = {
            "trial": 1, "wall_ms": wall_ms, "slim_wire_bytes": 900,
            "true_slim_save_pct": 94.0, "rubric_hits": hits, "rubric_total": tot,
            "rubric": f"{hits}/{tot}", "vrf_pct": 100.0, "llm_calls": 1,
            "prompt_tokens": 1200, "completion_tokens": 180, "reasoning_tokens": 0,
            "reasoning_share_pct": 0.0, "truncations": 0,
        }
        return {
            "raw_bytes": raw_b,
            "0gpu": {"wall_ms": 10.0, "slim_wire_bytes": 900, "rubric": f"{hits}/{tot}", "true_slim_save_pct": 94.0},
            "gpu_m": {
                "wall_ms": {"min": wall_ms, "med": wall_ms, "max": wall_ms},
                "slim_wire_bytes": {"min": 900.0, "med": 900.0, "max": 900.0},
                "true_slim_save_med": 94.0, "rubric_hits_med": float(hits), "rubric_total": tot,
                "rubric_pct_med": 100.0, "rubrics": [f"{hits}/{tot}"], "vrf_min": 100.0, "vrf_med": 100.0,
                "flagged_total": 0, "truncations_total": 0, "prompt_tokens_med": 1200,
                "completion_tokens_med": 180, "reasoning_tokens_med": 0, "reasoning_share_med": 0.0,
                "speedup_med": 2.0, "trials": [tr],
            },
        }

    def _draft_case() -> dict:
        tr = {
            "trial": 1, "status": "ok", "healed": False, "lines": 50, "code_bytes": 1500,
            "slim_wire_bytes": 320, "wall_ms": 6000.0, "net_tok_saved": 400, "weighted_tok_saved": 2200,
            "llm_calls": 1, "prompt_tokens": 900, "completion_tokens": 400, "reasoning_tokens": 0,
            "reasoning_share_pct": 0.0, "truncations": 0,
        }
        return {
            "pass_n": 1, "pass_rate": "1/1", "pass_pct": 100.0, "first_pass_n": 1, "first_pass": "1/1",
            "first_pass_pct": 100.0, "lines_med": 50, "code_bytes_med": 1500, "slim_wire_med": 320,
            "wall_ms": {"min": 6000.0, "med": 6000.0, "max": 6000.0}, "net_tok_med": 400,
            "weighted_tok_med": 2200, "prompt_tokens_med": 900, "completion_tokens_med": 400,
            "reasoning_tokens_med": 0, "reasoning_share_med": 0.0, "truncations_total": 0, "trials": [tr],
        }

    return {
        "schema_version": "APPRENTICE_BASELINE_BENCH_V1",
        "official_baseline": True,
        "git_head": "abc1234",
        "wave": "3B",
        "elapsed_total_s": 400.0,
        "calibration": {
            "backend": backend, "model_id": model_id, "tier": "M", "context_length": 49152,
            "max_slots": slots, "effective_slots": slots, "pp_tok_s": pp, "tg_tok_s": tg,
            "calibrate_wall_s": 3.5, "reasoning_off_value": "none",
            "vram": {"card": card, "driver": driver, "total_gib": total_gib, "used_gib": used_gib, "free_gib": free_gib},
            "model_meta": {"quantization": {"name": quant}, "params_string": "26B-A4B"},
        },
        "section1_reads": {
            "OV01_exact_symbols": _read_case(50000),
            "OV02_hardware_tables": _read_case(9000),
            "OV03_conceptual_code": _read_case(48000),
            "OV03b_zero_keyword": _read_case(70000),
            "OV04_conceptual_prose": _read_case(14000),
            "OV07_tasks_2slot": _read_case(50000),
            "OV09_diff_shrunk_file": _read_case(400),
            "OV10a_diff_15kb": _read_case(15000),
            "OV10b_diff_80kb": _read_case(83000),
            "EXT04_158kb_distant_diff": _read_case(157000),
        },
        "section2_reviews": {
            "OV11_review_12files": {
                "rv8_wall_ms": {"min": 4000.0, "med": 4000.0, "max": 4000.0},
                "total_12file_wall_ms": {"min": 5000.0, "med": 5000.0, "max": 5000.0},
                "rv8_slim_wire_med": 1400, "bug_recalls": ["5/5"], "clean_fps": ["0/5"],
                "reasoning_share_med": 0.0, "truncations_total": 0, "completion_tokens_med": 300,
                "trials": [{"bug_hits_n": 5, "clean_fp_n": 0, "truncations": 0, "llm_calls": 8, "prompt_tokens": 2000, "completion_tokens": 300, "reasoning_tokens": 0}],
            },
            "REV_REAL_28kb_4files": {
                "wall_ms": {"min": 2500.0, "med": 2500.0, "max": 2500.0},
                "slim_wire_bytes": {"min": 1200.0, "med": 1200.0, "max": 1200.0},
                "true_slim_save_med": 95.5, "bugs_caught": ["2/2"], "clean_fp": ["0/2"],
                "reasoning_share_med": 0.0, "truncations_total": 0, "completion_tokens_med": 200,
                "trials": [{"bugs_n": 2, "fp_n": 0, "truncations": 0, "llm_calls": 4, "prompt_tokens": 1500, "completion_tokens": 200, "reasoning_tokens": 0}],
            },
            "OV12_170KBdoc_1KBbug": {"wall_ms": 1500.0, "findings": 1, "truncations": 0, "llm_calls": 1, "completion_tokens": 120, "reasoning_tokens": 0},
            "EXT02_mega_720kb": {"wall_ms": 2000.0, "bugs_caught": "2/2", "truncations": 0, "llm_calls": 2, "completion_tokens": 160, "reasoning_tokens": 0},
            "EXT02_500docs_review": {"wall_ms": 1800.0, "findings": 1, "truncations": 0, "llm_calls": 1, "completion_tokens": 120, "reasoning_tokens": 0},
            "ISO04_prompt_injection": {"wall_ms": 1100.0, "bug_still_caught": True},
        },
        "section3_scaling": {
            "ISO01_tasks_4gpu_scaling": {"wall_1slot_s": 20.0, "wall_2slot_s": 10.0, "speedup_2slot": 2.0, "ok_count_2slot": 4, "truncations_2slot": 0, "llm_calls_2slot": 4, "completion_tokens_2slot": 500, "reasoning_tokens_2slot": 0},
            "ISO02_multifile_3arm_ablation": {
                "A_pfOFF_1slot": {"wall_s": 12.0, "llm_calls": 2, "prompt_tokens": 18000, "completion_tokens": 300, "reasoning_tokens": 0},
                "B_pfON_1slot": {"wall_s": 6.0, "llm_calls": 2, "prompt_tokens": 8000, "completion_tokens": 300, "reasoning_tokens": 0},
                "C_pfON_2slot": {"wall_s": 3.0, "llm_calls": 2, "prompt_tokens": 8000, "completion_tokens": 300, "reasoning_tokens": 0},
                "speedup_C_vs_A": 4.0,
            },
            "ISO04_review_8file_scaling": {"wall_1slot_s": 8.0, "wall_2slot_s": 5.0, "speedup_2slot": 1.6},
            "EXT05_live_slot2_contention": {"rev_wall_s": 2.1, "peak_slots": 2},
        },
        "section4_drafts": {
            "DR01_unittest_smoke": _draft_case(),
            "DR02_cli_selftest": _draft_case(),
            "DR03_json_fixture": _draft_case(),
            "DR04_anti_overwrite": {"status": "ok", "apply_skipped": "target_exists", "original_intact": True, "staged_exists": True},
            "DR05_async_2slot_overlap": {"slot2_read_ms": 2000.0, "draft_status": "ok", "draft_promoted": True},
            "DR06_context_overflow": {"status": "handoff_to_cloud", "wall_ms": 15.0},
        },
    }


class TestCrossHardwarePortability(unittest.TestCase):
    def test_01_nvidia_single_4gib_na_resilience_and_windows_nvsmi_path(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            empty_drm = Path(td) / "no_drm"
            # Mix of WSL2/MIG [N/A], 4 GiB discrete GPU, 2 GiB skipped GPU, and full 24 GiB GPU
            nv_stdout = "\n".join([
                "0, [Not Supported], [N/A]",
                "1, 16384, [N/A]",
                "2, 4096, 1024",
                "3, 2048, 512",
                "4, 24576, 14336",
            ]) + "\n"
            nv_proc = mock.Mock(returncode=0, stdout=nv_stdout)
            with mock.patch("apprentice.backends.shutil.which", return_value="/usr/bin/nvidia-smi"), \
                 mock.patch("apprentice.backends.subprocess.run", return_value=nv_proc):
                gpus = backends.probe_local_gpus(drm_root=empty_drm)

            self.assertEqual([g["card"] for g in gpus], ["nvidia1", "nvidia2", "nvidia4"])
            by_card = {g["card"]: g for g in gpus}
            # WSL2 / unified memory card keeps total_gib cleanly with None used/free
            self.assertEqual(by_card["nvidia1"]["total_gib"], 16.0)
            self.assertIsNone(by_card["nvidia1"]["used_gib"])
            self.assertIsNone(by_card["nvidia1"]["free_gib"])
            # 4 GiB discrete card retained (was previously dropped by >4096 MiB)
            self.assertEqual(by_card["nvidia2"]["total_gib"], 4.0)
            self.assertEqual(by_card["nvidia2"]["used_gib"], 1.0)
            # Active selection picks nvidia4 (14 GiB used) cleanly even with None in list
            self.assertEqual(backends.select_active_gpu(gpus, preferred="")["card"], "nvidia4")

            # Windows NVSMI fallback path when nvidia-smi is not on PATH
            nvsmi_dir = Path(td) / "NVIDIA Corporation" / "NVSMI"
            nvsmi_dir.mkdir(parents=True)
            fake_exe = nvsmi_dir / "nvidia-smi.exe"
            fake_exe.write_text("", encoding="utf-8")
            with mock.patch("apprentice.backends.shutil.which", return_value=None), \
                 mock.patch("apprentice.backends.sys.platform", "win32"), \
                 mock.patch.dict(os.environ, {"SystemRoot": str(Path(td) / "Win"), "ProgramFiles": td}, clear=False):
                self.assertEqual(backends._find_nvidia_smi(), str(fake_exe))

    def test_02_multi_nvidia_selection_and_hw_fingerprint_cache_isolation(self) -> None:
        old_cache = backends._HW_FINGERPRINT_CACHE
        try:
            # Single NVIDIA GPU hashes differently from CPU-only and memoizes
            backends._HW_FINGERPRINT_CACHE = None
            with mock.patch("apprentice.backends.probe_local_gpus", return_value=[]):
                hw_cpu = backends._detect_hw_fingerprint()
            backends._HW_FINGERPRINT_CACHE = None
            single_nv = [{"card": "nvidia0", "driver": "nvidia", "vendor": "0x10de", "device": "0", "total_gib": 24.0, "used_gib": 14.0, "free_gib": 10.0}]
            with mock.patch("apprentice.backends.probe_local_gpus", return_value=single_nv):
                hw_nv1 = backends._detect_hw_fingerprint()
            self.assertNotEqual(hw_cpu, hw_nv1)
            self.assertEqual(backends._HW_FINGERPRINT_CACHE, hw_nv1)

            # Dual NVIDIA (RTX 4090 + RTX 3060): switching active card changes fingerprint & never pins static cache
            backends._HW_FINGERPRINT_CACHE = None
            nv0_hot = [
                {"card": "nvidia0", "driver": "nvidia", "vendor": "0x10de", "device": "0", "total_gib": 24.0, "used_gib": 16.0, "free_gib": 8.0},
                {"card": "nvidia1", "driver": "nvidia", "vendor": "0x10de", "device": "1", "total_gib": 12.0, "used_gib": 0.5, "free_gib": 11.5},
            ]
            nv1_hot = [
                {"card": "nvidia0", "driver": "nvidia", "vendor": "0x10de", "device": "0", "total_gib": 24.0, "used_gib": 0.5, "free_gib": 23.5},
                {"card": "nvidia1", "driver": "nvidia", "vendor": "0x10de", "device": "1", "total_gib": 12.0, "used_gib": 9.5, "free_gib": 2.5},
            ]
            with mock.patch("apprentice.backends.probe_local_gpus", return_value=nv0_hot) as mp:
                hw_a = backends._detect_hw_fingerprint()
                mp.assert_called_once_with(include_nvidia=True)
            with mock.patch("apprentice.backends.probe_local_gpus", return_value=nv1_hot):
                hw_b = backends._detect_hw_fingerprint()
            self.assertNotEqual(hw_a, hw_b)
            self.assertIsNone(backends._HW_FINGERPRINT_CACHE)

            # Dual Linux DRM GPUs: reboot cardN reorder (card0/card1 -> card1/card2) keeps identical hw fingerprint
            boot1_b60_hot = [
                {"card": "card0", "driver": "xe", "vendor": "0x8086", "device": "0xe211", "pci_slot": "0000:11:00.0", "total_gib": 23.91, "used_gib": 17.53, "free_gib": 6.38},
                {"card": "card1", "driver": "amdgpu", "vendor": "0x1002", "device": "0x7550", "pci_slot": "0000:0e:00.0", "total_gib": 15.92, "used_gib": 1.46, "free_gib": 14.46},
            ]
            boot2_b60_hot = [
                {"card": "card1", "driver": "xe", "vendor": "0x8086", "device": "0xe211", "pci_slot": "0000:11:00.0", "total_gib": 23.91, "used_gib": 17.53, "free_gib": 6.38},
                {"card": "card2", "driver": "amdgpu", "vendor": "0x1002", "device": "0x7550", "pci_slot": "0000:0e:00.0", "total_gib": 15.92, "used_gib": 1.46, "free_gib": 14.46},
            ]
            boot2_amd_hot = [
                {"card": "card1", "driver": "xe", "vendor": "0x8086", "device": "0xe211", "pci_slot": "0000:11:00.0", "total_gib": 23.91, "used_gib": 0.10, "free_gib": 23.81},
                {"card": "card2", "driver": "amdgpu", "vendor": "0x1002", "device": "0x7550", "pci_slot": "0000:0e:00.0", "total_gib": 15.92, "used_gib": 13.50, "free_gib": 2.42},
            ]
            with mock.patch("apprentice.backends.probe_local_gpus", return_value=boot1_b60_hot):
                hw_b1 = backends._detect_hw_fingerprint()
            with mock.patch("apprentice.backends.probe_local_gpus", return_value=boot2_b60_hot):
                hw_b2 = backends._detect_hw_fingerprint()
            with mock.patch("apprentice.backends.probe_local_gpus", return_value=boot2_amd_hot):
                hw_amd = backends._detect_hw_fingerprint()
            self.assertEqual(hw_b1, hw_b2)
            self.assertNotEqual(hw_b1, hw_amd)

            # Dual identical GPUs in different PCI slots still isolate when active slot swaps, independent of cardN
            twin_slot_a = [
                {"card": "card0", "driver": "xe", "vendor": "0x8086", "device": "0xe211", "pci_slot": "0000:0e:00.0", "total_gib": 23.91, "used_gib": 17.50, "free_gib": 6.41},
                {"card": "card1", "driver": "xe", "vendor": "0x8086", "device": "0xe211", "pci_slot": "0000:11:00.0", "total_gib": 23.91, "used_gib": 0.10, "free_gib": 23.81},
            ]
            twin_slot_a_reordered = [
                {"card": "card2", "driver": "xe", "vendor": "0x8086", "device": "0xe211", "pci_slot": "0000:0e:00.0", "total_gib": 23.91, "used_gib": 17.50, "free_gib": 6.41},
                {"card": "card0", "driver": "xe", "vendor": "0x8086", "device": "0xe211", "pci_slot": "0000:11:00.0", "total_gib": 23.91, "used_gib": 0.10, "free_gib": 23.81},
            ]
            twin_slot_b = [
                {"card": "card0", "driver": "xe", "vendor": "0x8086", "device": "0xe211", "pci_slot": "0000:0e:00.0", "total_gib": 23.91, "used_gib": 0.10, "free_gib": 23.81},
                {"card": "card1", "driver": "xe", "vendor": "0x8086", "device": "0xe211", "pci_slot": "0000:11:00.0", "total_gib": 23.91, "used_gib": 17.50, "free_gib": 6.41},
            ]
            with mock.patch("apprentice.backends.probe_local_gpus", return_value=twin_slot_a):
                hw_ta = backends._detect_hw_fingerprint()
            with mock.patch("apprentice.backends.probe_local_gpus", return_value=twin_slot_a_reordered):
                hw_ta2 = backends._detect_hw_fingerprint()
            with mock.patch("apprentice.backends.probe_local_gpus", return_value=twin_slot_b):
                hw_tb = backends._detect_hw_fingerprint()
            self.assertEqual(hw_ta, hw_ta2)
            self.assertNotEqual(hw_ta, hw_tb)
        finally:
            backends._HW_FINGERPRINT_CACHE = old_cache

    def test_03_macos_apple_silicon_and_intel_mac_metal_probe(self) -> None:
        # 1) Apple Silicon M3 Pro 36 GiB unified memory
        sp_json = json.dumps({"SPDisplaysDataType": [{"sppci_model": "Apple M3 Pro", "spdisplays_vendor": "sppci_vendor_Apple"}]})

        def _fake_mac_run(cmd: list[str], **_kw: object) -> mock.Mock:
            if cmd[0] == "sysctl":
                return mock.Mock(returncode=0, stdout=str(36 * 1024**3) + "\n")
            return mock.Mock(returncode=0, stdout=sp_json)

        with mock.patch("apprentice.backends.sys.platform", "darwin"), \
             mock.patch("apprentice.backends.platform.machine", return_value="arm64"), \
             mock.patch("apprentice.backends.Path.is_dir", return_value=False), \
             mock.patch("apprentice.backends._find_nvidia_smi", return_value=None), \
             mock.patch("apprentice.backends.subprocess.run", side_effect=_fake_mac_run):
            gpus = backends.probe_local_gpus()

        self.assertEqual(len(gpus), 1)
        self.assertEqual(gpus[0]["card"], "metal0")
        self.assertEqual(gpus[0]["driver"], "metal")
        self.assertEqual(gpus[0]["vendor"], "0x106b")
        self.assertEqual(gpus[0]["device"], "Apple M3 Pro")
        self.assertEqual(gpus[0]["total_gib"], 36.0)
        self.assertEqual(gpus[0]["memory_type"], "unified")
        self.assertIsNone(gpus[0]["used_gib"])

        # 2) Apple Silicon fallback if system_profiler fails -> still reads sysctl unified memory
        def _fake_mac_fallback(cmd: list[str], **_kw: object) -> mock.Mock:
            if cmd[0] == "sysctl":
                return mock.Mock(returncode=0, stdout=str(16 * 1024**3) + "\n")
            raise OSError("profiler unavailable")

        with mock.patch("apprentice.backends.platform.machine", return_value="arm64"), \
             mock.patch("apprentice.backends.subprocess.run", side_effect=_fake_mac_fallback):
            fb = backends._probe_macos_gpus()
        self.assertEqual(len(fb), 1)
        self.assertEqual(fb[0]["total_gib"], 16.0)
        self.assertEqual(fb[0]["memory_type"], "unified")

        # 3) Intel Mac discrete AMD GPU parsed from spdisplays_vram
        sp_intel = json.dumps({"SPDisplaysDataType": [{"sppci_model": "AMD Radeon Pro 5500M", "spdisplays_vendor": "AMD", "spdisplays_vram": "8 GB"}]})
        with mock.patch("apprentice.backends.platform.machine", return_value="x86_64"), \
             mock.patch("apprentice.backends.subprocess.run", side_effect=[mock.Mock(returncode=0, stdout=str(32 * 1024**3)), mock.Mock(returncode=0, stdout=sp_intel)]):
            intel_gpus = backends._probe_macos_gpus()
        self.assertEqual(len(intel_gpus), 1)
        self.assertEqual(intel_gpus[0]["total_gib"], 8.0)
        self.assertNotIn("memory_type", intel_gpus[0])

    def test_04_windows_winreg_64bit_vram_amd_intel_and_nvidia_dedup(self) -> None:
        fake_reg = _make_fake_winreg({
            "0000": {
                "HardwareInformation.qwMemorySize": (16 * 1024**3).to_bytes(8, "little"),
                "DriverDesc": "AMD Radeon RX 9070 XT",
                "MatchingDeviceId": r"PCI\VEN_1002&DEV_7550&SUBSYS_00000000",
            },
            "0001": {
                "HardwareInformation.qwMemorySize": 25_669_140_480,
                "DriverDesc": "Intel(R) Arc(TM) Pro B60",
                "MatchingDeviceId": r"PCI\VEN_8086&DEV_E211",
            },
            "0002": {
                "HardwareInformation.qwMemorySize": 16 * 1024**3,
                "DriverDesc": "NVIDIA GeForce RTX 4080",
                "MatchingDeviceId": r"PCI\VEN_10DE&DEV_2704",
            },
            "0003": {
                "HardwareInformation.qwMemorySize": 1 * 1024**3,
                "DriverDesc": "Microsoft Basic Display Adapter",
                "MatchingDeviceId": r"PCI\VEN_1414&DEV_008C",
            },
            "Properties": {},
        })
        with mock.patch("apprentice.backends.winreg", fake_reg):
            dedup = backends._probe_windows_gpus(skip_nvidia=True)
            all_win = backends._probe_windows_gpus(skip_nvidia=False)

        self.assertEqual([(g["driver"], g["total_gib"]) for g in dedup], [("amdgpu", 16.0), ("intel", 23.91)])
        self.assertEqual([g["driver"] for g in all_win], ["amdgpu", "intel", "nvidia"])
        self.assertIsNone(dedup[0]["used_gib"])

    def test_05_linux_drm_unknown_driver_not_faked_as_amdgpu(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            drm = Path(td)
            dev = drm / "card0" / "device"
            dev.mkdir(parents=True)
            (dev / "vendor").write_text("0x9999\n", encoding="utf-8")
            (dev / "device").write_text("0x0001\n", encoding="utf-8")
            (dev / "mem_info_vram_total").write_text(f"{8 * 1024**3}\n", encoding="utf-8")
            (dev / "mem_info_vram_used").write_text(f"{1 * 1024**3}\n", encoding="utf-8")
            with mock.patch("apprentice.backends._find_nvidia_smi", return_value=None):
                gpus = backends.probe_local_gpus(drm_root=drm)
            self.assertEqual(len(gpus), 1)
            self.assertEqual(gpus[0]["driver"], "unknown")
            self.assertNotEqual(gpus[0]["driver"], "amdgpu")

    def test_06_cpu_only_0gpu_host_across_os_platforms(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            empty_drm = Path(td) / "none"
            for plat in ("linux", "darwin", "win32"):
                with mock.patch("apprentice.backends.sys.platform", plat), \
                     mock.patch("apprentice.backends.platform.machine", return_value="x86_64"), \
                     mock.patch("apprentice.backends._find_nvidia_smi", return_value=None), \
                     mock.patch("apprentice.backends.winreg", None), \
                     mock.patch("apprentice.backends.subprocess.run", side_effect=OSError("no tool")):
                    gpus = backends.probe_local_gpus(drm_root=empty_drm)
                self.assertEqual(gpus, [], f"Expected empty GPU list on CPU-only {plat}")
                self.assertIsNone(backends.select_active_gpu(gpus))

            with mock.patch("apprentice.backends.probe_local_gpus", return_value=[]):
                v = benchmark_suite._read_vram_gib()
            self.assertEqual(v, {"card": None, "driver": None, "total_gib": None, "used_gib": None, "free_gib": None})

    def test_07_degraded_offload_env_floor_overrides_and_clamps(self) -> None:
        prof = backends.ModelProfile(
            backend="ollama", api_url="http://127.0.0.1:11434/v1", state="ONLINE_READY",
            model_id="llama3-8b", context_length=16384, tier="S", is_thinking_model=False,
            pp_tok_s=310.0, tg_tok_s=21.0, max_slots=1, allow_deep=False, samples=3, effective_slots=1,
        )
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("APPRENTICE_DEGRADED_TG_FLOOR", None)
            os.environ.pop("APPRENTICE_DEGRADED_PP_FLOOR", None)
            self.assertEqual(backends.evaluate_vram_regime(prof), "degraded_offload")

        # Lowering env floors lets a legitimate 100%-VRAM older GPU recover to full_vram
        with mock.patch.dict(os.environ, {"APPRENTICE_DEGRADED_TG_FLOOR": "15", "APPRENTICE_DEGRADED_PP_FLOOR": "240"}, clear=False):
            self.assertEqual(backends.evaluate_vram_regime(prof), "full_vram")

        # Invalid/NaN values safely fall back to defaults
        with mock.patch.dict(os.environ, {"APPRENTICE_DEGRADED_TG_FLOOR": "nan", "APPRENTICE_DEGRADED_PP_FLOOR": "oops"}, clear=False):
            self.assertEqual(backends._degraded_floors(), (backends.DEGRADED_TG_FLOOR, backends.DEGRADED_PP_FLOOR))

    def test_08_multi_backend_benchmark_model_meta_extraction(self) -> None:
        # 1) Ollama (/api/ps + /api/show)
        p_ol = types.SimpleNamespace(backend="ollama", api_url="http://127.0.0.1:11434/v1", model_id="qwen3:14b")

        def _http_ollama(url: str, payload: dict | None = None, timeout_s: float = 5.0) -> dict:
            if url.endswith("/api/ps"):
                return {"models": [{"name": "qwen3:14b", "size": 9_000_000_000, "size_vram": 9_000_000_000, "context_length": 32768, "details": {"quantization_level": "Q4_K_M"}}]}
            if url.endswith("/api/show"):
                return {"details": {"parameter_size": "14.8B", "family": "qwen3"}}
            raise RuntimeError("HTTP 404")

        m_ol = benchmark_suite._fetch_model_meta(p_ol, _http_ollama)
        self.assertEqual(m_ol["quantization"], {"name": "Q4_K_M"})
        self.assertEqual(m_ol["params_string"], "14.8B")
        self.assertEqual(m_ol["architecture"], "qwen3")

        # 2) llama.cpp (/props + /v1/models)
        p_lc = types.SimpleNamespace(backend="llamacpp", api_url="http://127.0.0.1:8080/v1", model_id="my-local-model")

        def _http_lc(url: str, payload: dict | None = None, timeout_s: float = 5.0) -> dict:
            if url.endswith("/props"):
                return {"total_slots": 2, "model_path": "/models/gemma-4-26b-UD-Q4_K_XL.gguf", "default_generation_settings": {"n_ctx": 49152}}
            if url.endswith("/v1/models"):
                return {"data": [{"id": "my-local-model", "owned_by": "llamacpp", "meta": {"n_params": 26_000_000_000}}]}
            raise RuntimeError("HTTP 404")

        m_lc = benchmark_suite._fetch_model_meta(p_lc, _http_lc)
        self.assertEqual(m_lc["quantization"], {"name": "UD-Q4_K_XL"})
        self.assertEqual(m_lc["params_string"], "26.0B")
        self.assertEqual(m_lc["total_slots"], 2)

        # 3) Generic OpenAI-compatible (e.g. vLLM / MLX-LM: /api/v1/models and /props 404 -> no crash)
        p_oa = types.SimpleNamespace(backend="openai_compat", api_url="http://127.0.0.1:8000/v1", model_id="mlx-community/Qwen3-14B-4bit")

        def _http_oa(url: str, payload: dict | None = None, timeout_s: float = 5.0) -> dict:
            if url.endswith("/v1/models"):
                return {"data": [{"id": "mlx-community/Qwen3-14B-4bit", "owned_by": "mlx"}]}
            raise RuntimeError("HTTP 404")

        m_oa = benchmark_suite._fetch_model_meta(p_oa, _http_oa)
        self.assertEqual(m_oa["architecture"], "mlx")

    def test_09_baseline_seal_crlf_equivalence_for_windows_git_clones(self) -> None:
        ok, lf_digest, errs = benchmark_suite.verify_seal()
        self.assertTrue(ok, f"Live seal verification failed: {errs}")

        # Clone all sealed files into a temp dir with Windows CRLF line endings
        with tempfile.TemporaryDirectory() as td:
            fake_bench = Path(td)
            for src in benchmark_suite._sealed_files():
                rel = src.relative_to(benchmark_suite.BENCH_DIR)
                dst = fake_bench / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                lf_bytes = src.read_bytes().replace(b"\r\n", b"\n")
                dst.write_bytes(lf_bytes.replace(b"\n", b"\r\n"))

            with mock.patch.object(benchmark_suite, "BENCH_DIR", fake_bench), \
                 mock.patch.object(benchmark_suite, "FIXTURES_DIR", fake_bench / "fixtures"):
                crlf_manifest = benchmark_suite.compute_manifest()
                crlf_digest = benchmark_suite.manifest_digest(crlf_manifest)

        self.assertEqual(crlf_digest, lf_digest)

    def test_10_benchmark_suite_0gpu_mode_and_quick_offline_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_json = Path(td) / "zero_gpu_receipt.json"
            off_prof = backends.ModelProfile(
                backend="lmstudio", api_url="http://127.0.0.1:1234/v1", state="OFFLINE",
                model_id="none", context_length=8192, tier="S", is_thinking_model=False,
                pp_tok_s=1000.0, tg_tok_s=50.0, max_slots=1, allow_deep=False,
            )
            with mock.patch.dict(os.environ, {}, clear=False), \
                 mock.patch("apprentice.backends.discover_backend", return_value=off_prof), \
                 mock.patch("apprentice.backends.probe_local_gpus", return_value=[]):
                rc = benchmark_suite.main(["run", "--tier", "0-GPU", "--no-compare", "--out", str(out_json)])
            self.assertEqual(rc, 0)
            rep = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertFalse(rep["official_baseline"])
            self.assertTrue(rep["seal_verified"])
            self.assertEqual(rep["calibration"]["tier"], "0-GPU")
            self.assertEqual(len(rep["section1_reads"]), 10)
            self.assertTrue(rep["section1_reads"]["OV01_exact_symbols"]["gpu_m"]["skipped"])
            self.assertTrue(rep["section2_reviews"]["skipped"])
            self.assertTrue(rep["section3_scaling"]["skipped"])
            self.assertTrue(rep["section4_drafts"]["skipped"])

            # --quick falls back cleanly to 0-GPU when no local backend is reachable
            out_quick = Path(td) / "quick_offline.json"
            with mock.patch.dict(os.environ, {}, clear=False), \
                 mock.patch("apprentice.backends.discover_backend", return_value=off_prof), \
                 mock.patch("apprentice.backends.probe_local_gpus", return_value=[]):
                rc_q = benchmark_suite.main(["run", "--quick", "--no-compare", "--out", str(out_quick)])
            self.assertEqual(rc_q, 0)
            self.assertEqual(json.loads(out_quick.read_text(encoding="utf-8"))["calibration"]["tier"], "0-GPU")

    def test_11_benchmark_suite_no_hardcoded_python3_and_tier_s_adaptive_mode(self) -> None:
        src = (BENCH_DIR / "benchmark_suite.py").read_text(encoding="utf-8")
        self.assertNotIn('smoke_cmd=["python3"', src)
        self.assertIn("smoke_cmd=[sys.executable", src)

        # Mock a live Tier S 1-slot Ollama server to verify adaptive non-crashing execution
        tier_s_prof = backends.ModelProfile(
            backend="ollama", api_url="http://127.0.0.1:11434/v1", state="ONLINE_READY",
            model_id="qwen3:8b", context_length=8192, tier="S", is_thinking_model=False,
            pp_tok_s=900.0, tg_tok_s=60.0, max_slots=1, allow_deep=False, effective_slots=1,
        )
        fake_read = {"status": "ok", "mode": "answer", "summary": "ok", "blocks": [], "grounding": {"verified_pct": 100.0, "verified_count": 1, "flagged_count": 0}, "metrics": {"raw_input_bytes": 5000, "gpu_elapsed_s": 0.1}}
        fake_rev = {"status": "ok", "gpu_review": {"findings": [{"file": "auth.py", "finding": "inverted role check"}]}, "grounding": {"verified_pct": 100.0}, "metrics": {"raw_input_bytes": 400}}

        with tempfile.TemporaryDirectory() as td:
            out_s = Path(td) / "tier_s.json"
            with mock.patch.dict(os.environ, {}, clear=False), \
                 mock.patch("apprentice.backends.discover_backend", return_value=tier_s_prof), \
                 mock.patch("apprentice.backends.calibrate_profile", return_value={"ok": True, "decode_elapsed_s": 0.2, "prefill_elapsed_s": 0.2, "prefill_prompt_tokens": 1000}), \
                 mock.patch("apprentice.backends.probe_local_gpus", return_value=[]), \
                 mock.patch("apprentice.backends.http_json", side_effect=RuntimeError("HTTP 404")), \
                 mock.patch("apprentice.core.run_read", return_value=fake_read), \
                 mock.patch("apprentice.core.run_review", return_value=fake_rev):
                rc = benchmark_suite.main(["run", "--quick", "--no-compare", "--out", str(out_s)])
            self.assertEqual(rc, 0)
            rep = json.loads(out_s.read_text(encoding="utf-8"))
            self.assertFalse(rep["official_baseline"])
            self.assertEqual(rep["calibration"]["tier"], "S")
            self.assertEqual(rep["calibration"]["backend"], "ollama")
            self.assertTrue(rep["section2_reviews"]["OV11_review_12files"]["skipped"])
            self.assertTrue(rep["section2_reviews"]["ISO04_prompt_injection"]["bug_still_caught"])
            self.assertTrue(rep["section3_scaling"]["skipped"])
            self.assertTrue(rep["section4_drafts"]["skipped"])

    def test_12_compare_runs_cross_hardware_banner_none_vram_and_partial_guard(self) -> None:
        cand = _synth_full_receipt(model_id="gemma-4-26b-a4b-it", quant="Q4_K_XL", card="nvidia0", driver="nvidia", total_gib=24.0, used_gib=None, backend="ollama")
        base = _synth_full_receipt(model_id="gemma-4-26b-a4b-it", quant="IQ3_S", card="card1", driver="amdgpu", total_gib=15.92, used_gib=13.2, backend="lmstudio")

        summary = compare_runs.analyze(cand, base)
        self.assertTrue(summary["meta"]["vram_gpu_mismatch"])
        self.assertTrue(summary["meta"]["quant_mismatch"])
        self.assertEqual(summary["meta"]["cand_backend"], "ollama")

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            compare_runs.print_console_report(summary)
        report_txt = buf.getvalue()
        self.assertIn("[CROSS-HARDWARE / CONFIG NOTE]", report_txt)
        self.assertIn("nvidia0", report_txt)
        self.assertIn("Q4_K_XL vs IQ3_S", report_txt)

        # All 3 SVGs and metrics ledger render cleanly when candidate VRAM used_gib is None (no "None GiB" leaks)
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            compare_runs.write_metrics_ledger(summary, out_dir / "ledger.txt")
            for idx, fn in enumerate((compare_runs.render_chart1, compare_runs.render_chart2, compare_runs.render_chart3), 1):
                svg_p = out_dir / f"c{idx}.svg"
                fn(summary, svg_p)
                svg_txt = svg_p.read_text(encoding="utf-8")
                self.assertIn("<svg ", svg_txt)
                self.assertNotIn("None GiB", svg_txt)
                self.assertNotIn("VRAM None", svg_txt)

        # Partial Tier-S/0-GPU receipts fail clearly instead of KeyError
        partial = {**cand, "section3_scaling": {"skipped": True, "reason": "requires_2_slots_and_tier_m_plus"}}
        with self.assertRaisesRegex(ValueError, "requires two complete Tier M/L"):
            compare_runs.analyze(partial, base)


if __name__ == "__main__":
    unittest.main()
