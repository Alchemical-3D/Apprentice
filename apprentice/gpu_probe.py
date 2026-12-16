"""Cross-OS pure-stdlib GPU telemetry helpers (Linux Intel xe / AMD DRM, NVIDIA, macOS Metal, Windows winreg)."""
from __future__ import annotations

import contextlib
import ctypes
import json
import os
import re
import struct
import subprocess
from pathlib import Path
from typing import Any

MIN_GPU_VRAM_BYTES, MIN_GPU_VRAM_MIB = int(3.5 * (1024**3)), 3584.0
_WIN_PCI_RE = re.compile(r"ven_([0-9a-f]{4}).*?dev_([0-9a-f]{4})", re.IGNORECASE)
_XE_IOCTL_QUERY = (3 << 30) | (40 << 16) | (ord("d") << 8) | 0x40
_XE_QUERY_MEM_REGIONS, _XE_MEM_VRAM = 1, 1


def make_gpu_entry(
    card: str,
    driver: str,
    vendor: str,
    device: str,
    total_gib: float,
    *,
    used_gib: float | None = None,
    pci_slot: str | None = None,
    memory_type: str | None = None,
) -> dict[str, Any]:
    """Build canonical cross-OS GPU telemetry dict with derived free_gib."""
    free_gib = round(max(0.0, total_gib - used_gib), 2) if used_gib is not None else None
    entry: dict[str, Any] = {
        "card": card,
        "driver": driver,
        "vendor": vendor,
        "device": device,
        "total_gib": total_gib,
        "used_gib": used_gib,
        "free_gib": free_gib,
    }
    if pci_slot:
        entry["pci_slot"] = pci_slot
    if memory_type:
        entry["memory_type"] = memory_type
    return entry


def query_xe_vram_bytes(card_dir: Path, *, fcntl_mod: Any, open_fn: Any, close_fn: Any) -> tuple[int, int] | None:
    """Query Linux Intel `xe` discrete VRAM (total_bytes, used_bytes) via mainline UAPI ioctl."""
    if fcntl_mod is None:
        return None
    nodes = [Path("/dev/dri") / p.name for p in sorted((card_dir / "device" / "drm").glob("renderD*"))]
    nodes.append(Path("/dev/dri") / card_dir.name)
    for node in nodes:
        try:
            fd = open_fn(str(node), os.O_RDONLY)
        except OSError:
            continue
        try:
            q1 = bytearray(struct.pack("<QIIQ2Q", 0, _XE_QUERY_MEM_REGIONS, 0, 0, 0, 0))
            fcntl_mod.ioctl(fd, _XE_IOCTL_QUERY, q1, True)
            sz = struct.unpack("<QIIQ2Q", q1)[2]
            if sz < 8 or sz > 65536:
                continue
            buf = (ctypes.c_ubyte * sz)()
            q2 = bytearray(struct.pack("<QIIQ2Q", 0, _XE_QUERY_MEM_REGIONS, sz, ctypes.addressof(buf), 0, 0))
            fcntl_mod.ioctl(fd, _XE_IOCTL_QUERY, q2, True)
            raw = bytes(buf)
            nreg = struct.unpack_from("<II", raw, 0)[0]
            if nreg <= 0 or 8 + nreg * 88 > len(raw):
                continue
            tot_v = used_v = 0
            for idx in range(nreg):
                mc, _, _, tot, used = struct.unpack_from("<HHIQQ", raw, 8 + idx * 88)
                if mc == _XE_MEM_VRAM:
                    tot_v += tot
                    used_v += used
            if tot_v > 0:
                return (tot_v, used_v)
            continue
        except (OSError, ValueError, struct.error):
            continue
        finally:
            close_fn(fd)
    return None


def find_nvidia_smi(*, which_fn: Any, plat: str) -> str | None:
    if hit := which_fn("nvidia-smi"):
        return str(hit)
    if plat == "win32":
        for cand in (
            Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "nvidia-smi.exe",
            Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "NVIDIA Corporation" / "NVSMI" / "nvidia-smi.exe",
        ):
            if cand.is_file():
                return str(cand)
    return None


def probe_macos_gpus(*, run_fn: Any, arch: str) -> list[dict[str, Any]]:
    """Query Apple Silicon / macOS Metal GPUs via pure-stdlib sysctl + system_profiler."""
    gpus, mem_bytes, displays = [], 0, []
    with contextlib.suppress(OSError, ValueError, subprocess.SubprocessError):
        p = run_fn(["sysctl", "-n", "hw.memsize"], stdin=subprocess.DEVNULL, close_fds=True, capture_output=True, text=True, timeout=3, check=False)
        mem_bytes = int(p.stdout.strip()) if p.returncode == 0 else 0
    with contextlib.suppress(OSError, ValueError, json.JSONDecodeError, subprocess.SubprocessError):
        p = run_fn(["system_profiler", "SPDisplaysDataType", "-json"], stdin=subprocess.DEVNULL, close_fds=True, capture_output=True, text=True, timeout=5, check=False)
        if p.returncode == 0 and p.stdout.strip():
            displays = [d for d in (json.loads(p.stdout).get("SPDisplaysDataType") or []) if isinstance(d, dict)]
    for idx, d in enumerate(displays):
        model = str(d.get("sppci_model") or d.get("_name") or "metal-gpu").strip()
        ven_raw = str(d.get("spdisplays_vendor") or "").lower()
        is_apple = ("apple" in model.lower()) or ("apple" in ven_raw) or (arch.lower() == "arm64")
        tot_b = mem_bytes if is_apple else 0
        if not is_apple and (m := re.search(r"(\d+(?:\.\d+)?)\s*(gb|mb)", str(d.get("spdisplays_vram") or d.get("spdisplays_vram_shared") or ""), re.IGNORECASE)):
            tot_b = int(float(m.group(1)) * (1024**3 if m.group(2).lower() == "gb" else 1024**2))
        if tot_b >= MIN_GPU_VRAM_BYTES:
            gpus.append(make_gpu_entry(f"metal{idx}", "metal", "0x106b" if is_apple else (ven_raw[:16] or "unknown"), model[:48], round(tot_b / (1024**3), 2), memory_type="unified" if is_apple else None))
    if not gpus and arch.lower() == "arm64" and mem_bytes >= MIN_GPU_VRAM_BYTES:
        gpus.append(make_gpu_entry("metal0", "metal", "0x106b", "apple-silicon", round(mem_bytes / (1024**3), 2), memory_type="unified"))
    return gpus


def probe_windows_gpus(*, winreg_mod: Any, skip_nvidia: bool = False) -> list[dict[str, Any]]:
    """Query Windows GPU 64-bit VRAM via stdlib winreg (avoids WMI 4 GiB uint32 overflow)."""
    if winreg_mod is None:
        return []
    gpus: list[dict[str, Any]] = []
    try:
        root_k = winreg_mod.OpenKey(winreg_mod.HKEY_LOCAL_MACHINE, r"SYSTEM\ControlSet001\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}")
    except OSError:
        return []
    with root_k:
        for i in range(32):
            try:
                sub_name = winreg_mod.EnumKey(root_k, i)
            except OSError:
                break
            if not sub_name.isdigit():
                continue
            with contextlib.suppress(OSError, ValueError, TypeError):
                with winreg_mod.OpenKey(root_k, sub_name) as sk:
                    raw_mem = winreg_mod.QueryValueEx(sk, "HardwareInformation.qwMemorySize")[0]
                    tot = int.from_bytes(raw_mem[:8], "little") if isinstance(raw_mem, (bytes, bytearray)) else int(raw_mem)
                    if tot < MIN_GPU_VRAM_BYTES:
                        continue
                    desc = str(winreg_mod.QueryValueEx(sk, "DriverDesc")[0] or "").strip()
                    pnp = ""
                    with contextlib.suppress(OSError):
                        pnp = str(winreg_mod.QueryValueEx(sk, "MatchingDeviceId")[0] or "")
                    m_pci = _WIN_PCI_RE.search(pnp)
                    ven, did = (f"0x{m_pci.group(1).lower()}", f"0x{m_pci.group(2).lower()}") if m_pci else ("", desc[:32])
                    if skip_nvidia and (ven == "0x10de" or "nvidia" in desc.lower()):
                        continue
                    drv = {"0x1002": "amdgpu", "0x8086": "intel", "0x10de": "nvidia"}.get(ven, "wddm")
                    gpus.append(make_gpu_entry(f"win{int(sub_name)}", drv, ven, did, round(tot / (1024**3), 2)))
    return gpus


_DISCRETE_DRM_DRIVERS = frozenset({"xe", "amdgpu", "nvidia", "nouveau"})


def has_unprobed_drm_gpu(probed_gpus: list[dict[str, Any]], drm_root: Path | None = None) -> bool:
    """Return True if /sys/class/drm has a discrete GPU whose VRAM could not be probed (e.g. /dev/dri blocked).

    Excludes cards whose sysfs `mem_info_vram_total` was readable (e.g. <3.5 GiB iGPUs already filtered out)
    and NVIDIA cards already accounted for via `nvidia-smi`.
    """
    drm = drm_root if drm_root is not None else Path("/sys/class/drm")
    if not drm.is_dir():
        return False
    probed_cards = {str(g.get("card") or "") for g in probed_gpus if isinstance(g, dict)}
    probed_drivers = {str(g.get("driver") or "").lower() for g in probed_gpus if isinstance(g, dict)}
    for card in sorted(drm.glob("card[0-9]*")):
        if card.name in probed_cards:
            continue
        dev = card / "device"
        if not dev.is_dir():
            continue
        with contextlib.suppress(OSError, ValueError):
            drv = (dev / "driver").resolve().name.lower() if (dev / "driver").exists() else ""
            if drv not in _DISCRETE_DRM_DRIVERS:
                continue
            if drv == "nvidia" and "nvidia" in probed_drivers:
                continue
            p_tot = dev / "mem_info_vram_total"
            if p_tot.is_file() and int(p_tot.read_text(encoding="utf-8").strip()) > 0:
                continue
            return True
    return False
