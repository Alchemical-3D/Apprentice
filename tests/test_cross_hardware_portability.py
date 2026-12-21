"""Comprehensive offline cross-hardware, cross-OS, and cross-backend portability test suite.

Covers NVIDIA (single, multi-GPU, 4 GiB, WSL2/MIG [N/A], Windows NVSMI path),
Apple Silicon / macOS Metal (unified memory + Intel Mac fallback), Windows 64-bit
winreg GPU detection (AMD/Intel/NVIDIA dedup), Linux DRM edge cases, CPU-only 0-GPU
hosts, and degraded-offload floor overrides.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from apprentice import backends  # noqa: E402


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


if __name__ == "__main__":
    unittest.main()
