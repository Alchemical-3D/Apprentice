"""Cross-OS pure-stdlib GPU telemetry (Linux AMD/Intel xe DRM, NVIDIA, macOS Metal, Windows winreg).

Strictly acyclic Layer-1 module (`[.foundation]`), zero third-party deps, zero workstation-specific hardcoding.
"""
from __future__ import annotations

import contextlib
import ctypes
import json
import math
import os
import platform
import re
import shutil
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any

from .foundation import subprocess_isolation_kwargs

try:
    import fcntl
except ImportError:  # Windows / non-POSIX
    fcntl = None  # type: ignore[assignment]
try:
    import winreg
except ImportError:  # Non-Windows
    winreg = None  # type: ignore[assignment]

MIN_GPU_VRAM_BYTES, MIN_GPU_VRAM_MIB = int(3.5 * (1024**3)), 3584.0
_WIN_PCI_RE = re.compile(r"ven_([0-9a-f]{4}).*?dev_([0-9a-f]{4})", re.IGNORECASE)
_PCI_SLOT_RE = re.compile(r"^[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-9a-f]$", re.I)
_XE_IOCTL_QUERY = (3 << 30) | (40 << 16) | (ord("d") << 8) | 0x40
_XE_QUERY_MEM_REGIONS, _XE_MEM_VRAM = 1, 1
_DISCRETE_DRM_DRIVERS = frozenset({"xe", "amdgpu", "nvidia", "nouveau"})


def parse_float_opt(raw: str) -> float | None:
    """Parse a non-negative finite float string (returns None on `[N/A]` or malformed text)."""
    try:
        v = float(raw.strip())
        return v if math.isfinite(v) and v >= 0.0 else None
    except ValueError:
        return None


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
    usable_vram_gib: float | None = None,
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
    if usable_vram_gib is not None:
        entry["usable_vram_gib"] = usable_vram_gib
    return entry


def gpu_tag(g: dict[str, Any], *, with_pci: bool = False) -> str:
    """Build reboot-stable hardware fingerprint token for a GPU entry."""
    base = f"{g.get('vendor') or g.get('driver') or 'gpu'}:{g.get('device') or g.get('card')}:{int(round(float(g.get('total_gib') or 0.0) * 1024))}"
    pci = str(g.get("pci_slot") or "").strip().lower() if with_pci else ""
    return f"{base}@{pci}" if pci else base


def query_xe_vram_bytes(
    card_dir: Path, *, fcntl_mod: Any = None, open_fn: Any = None, close_fn: Any = None,
) -> tuple[int, int] | None:
    """Query Linux Intel `xe` discrete VRAM (total_bytes, used_bytes) via mainline UAPI ioctl."""
    fc = fcntl if fcntl_mod is None else fcntl_mod
    if fc is None:
        return None
    _open = os.open if open_fn is None else open_fn
    _close = os.close if close_fn is None else close_fn
    nodes = [Path("/dev/dri") / p.name for p in sorted((card_dir / "device" / "drm").glob("renderD*"))]
    nodes.append(Path("/dev/dri") / card_dir.name)
    for node in nodes:
        try:
            fd = _open(str(node), os.O_RDONLY)
        except OSError:
            continue
        try:
            q1 = bytearray(struct.pack("<QIIQ2Q", 0, _XE_QUERY_MEM_REGIONS, 0, 0, 0, 0))
            fc.ioctl(fd, _XE_IOCTL_QUERY, q1, True)
            sz = struct.unpack("<QIIQ2Q", q1)[2]
            if sz < 8 or sz > 65536:
                continue
            buf = (ctypes.c_ubyte * sz)()
            q2 = bytearray(struct.pack("<QIIQ2Q", 0, _XE_QUERY_MEM_REGIONS, sz, ctypes.addressof(buf), 0, 0))
            fc.ioctl(fd, _XE_IOCTL_QUERY, q2, True)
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
        except (OSError, ValueError, struct.error):
            continue
        finally:
            _close(fd)
    return None


def find_nvidia_smi(*, which_fn: Any = None, plat: str | None = None) -> str | None:
    """Locate `nvidia-smi` on PATH or standard Windows NVSMI directories."""
    _which = shutil.which if which_fn is None else which_fn
    _plat = sys.platform if plat is None else plat
    if hit := _which("nvidia-smi"):
        return str(hit)
    if _plat == "win32":
        for cand in (
            Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "nvidia-smi.exe",
            Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "NVIDIA Corporation" / "NVSMI" / "nvidia-smi.exe",
        ):
            if cand.is_file():
                return str(cand)
    return None


def _macos_usable_unified_gib(mem_bytes: int, run_fn: Any) -> float | None:
    """Estimate Apple Silicon usable Metal GPU memory via iogpu.wired_limit_mb (fallback ~75% of RAM)."""
    if mem_bytes < MIN_GPU_VRAM_BYTES:
        return None
    mem_mib = mem_bytes / (1024.0 ** 2)
    with contextlib.suppress(OSError, ValueError, subprocess.SubprocessError):
        p = run_fn(["sysctl", "-n", "iogpu.wired_limit_mb"], stdin=subprocess.DEVNULL, close_fds=True, capture_output=True, text=True, timeout=3, check=False)
        if p.returncode == 0 and p.stdout.strip():
            wired_mb = float(p.stdout.strip())
            if 0.0 < wired_mb < mem_mib:
                return round(wired_mb / 1024.0, 2)
    return round((mem_bytes / (1024.0 ** 3)) * 0.75, 2)


def probe_macos_gpus(*, run_fn: Any = None, arch: str | None = None) -> list[dict[str, Any]]:
    """Query Apple Silicon / macOS Metal GPUs via pure-stdlib sysctl + system_profiler."""
    _run = subprocess.run if run_fn is None else run_fn
    _arch = platform.machine() if arch is None else arch
    gpus, mem_bytes, displays = [], 0, []
    with contextlib.suppress(OSError, ValueError, subprocess.SubprocessError):
        p = _run(["sysctl", "-n", "hw.memsize"], stdin=subprocess.DEVNULL, close_fds=True, capture_output=True, text=True, timeout=3, check=False)
        mem_bytes = int(p.stdout.strip()) if p.returncode == 0 else 0
    with contextlib.suppress(OSError, ValueError, json.JSONDecodeError, subprocess.SubprocessError):
        p = _run(["system_profiler", "SPDisplaysDataType", "-json"], stdin=subprocess.DEVNULL, close_fds=True, capture_output=True, text=True, timeout=5, check=False)
        if p.returncode == 0 and p.stdout.strip():
            displays = [d for d in (json.loads(p.stdout).get("SPDisplaysDataType") or []) if isinstance(d, dict)]
    apple_usable_gib: float | None = None
    for idx, d in enumerate(displays):
        model = str(d.get("sppci_model") or d.get("_name") or "metal-gpu").strip()
        ven_raw = str(d.get("spdisplays_vendor") or "").lower()
        is_apple = ("apple" in model.lower()) or ("apple" in ven_raw) or (_arch.lower() == "arm64")
        tot_b = mem_bytes if is_apple else 0
        if not is_apple and (m := re.search(r"(\d+(?:\.\d+)?)\s*(gb|mb)", str(d.get("spdisplays_vram") or d.get("spdisplays_vram_shared") or ""), re.IGNORECASE)):
            tot_b = int(float(m.group(1)) * (1024**3 if m.group(2).lower() == "gb" else 1024**2))
        if tot_b >= MIN_GPU_VRAM_BYTES:
            if is_apple and apple_usable_gib is None:
                apple_usable_gib = _macos_usable_unified_gib(mem_bytes, _run)
            gpus.append(make_gpu_entry(f"metal{idx}", "metal", "0x106b" if is_apple else (ven_raw[:16] or "unknown"), model[:48], round(tot_b / (1024**3), 2), memory_type="unified" if is_apple else None, usable_vram_gib=apple_usable_gib if is_apple else None))
    if not gpus and _arch.lower() == "arm64" and mem_bytes >= MIN_GPU_VRAM_BYTES:
        apple_usable_gib = _macos_usable_unified_gib(mem_bytes, _run)
        gpus.append(make_gpu_entry("metal0", "metal", "0x106b", "apple-silicon", round(mem_bytes / (1024**3), 2), memory_type="unified", usable_vram_gib=apple_usable_gib))
    return gpus


def probe_windows_gpus(*, winreg_mod: Any = None, skip_nvidia: bool = False) -> list[dict[str, Any]]:
    """Query Windows GPU 64-bit VRAM via stdlib winreg (avoids WMI 4 GiB uint32 overflow)."""
    wreg = winreg if winreg_mod is None else winreg_mod
    if wreg is None:
        return []
    gpus: list[dict[str, Any]] = []
    try:
        root_k = wreg.OpenKey(wreg.HKEY_LOCAL_MACHINE, r"SYSTEM\ControlSet001\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}")
    except OSError:
        return []
    with root_k:
        for i in range(32):
            try:
                sub_name = wreg.EnumKey(root_k, i)
            except OSError:
                break
            if not sub_name.isdigit():
                continue
            with contextlib.suppress(OSError, ValueError, TypeError):
                with wreg.OpenKey(root_k, sub_name) as sk:
                    raw_mem = wreg.QueryValueEx(sk, "HardwareInformation.qwMemorySize")[0]
                    tot = int.from_bytes(raw_mem[:8], "little") if isinstance(raw_mem, (bytes, bytearray)) else int(raw_mem)
                    if tot < MIN_GPU_VRAM_BYTES:
                        continue
                    desc = str(wreg.QueryValueEx(sk, "DriverDesc")[0] or "").strip()
                    pnp = ""
                    with contextlib.suppress(OSError):
                        pnp = str(wreg.QueryValueEx(sk, "MatchingDeviceId")[0] or "")
                    m_pci = _WIN_PCI_RE.search(pnp)
                    ven, did = (f"0x{m_pci.group(1).lower()}", f"0x{m_pci.group(2).lower()}") if m_pci else ("", desc[:32])
                    if skip_nvidia and (ven == "0x10de" or "nvidia" in desc.lower()):
                        continue
                    drv = {"0x1002": "amdgpu", "0x8086": "intel", "0x10de": "nvidia"}.get(ven, "wddm")
                    gpus.append(make_gpu_entry(f"win{int(sub_name)}", drv, ven, did, round(tot / (1024**3), 2)))
    return gpus


def has_unprobed_drm_gpu(probed_gpus: list[dict[str, Any]], drm_root: Path | None = None) -> bool:
    """Return True if /sys/class/drm has a discrete GPU whose VRAM could not be probed (e.g. /dev/dri blocked)."""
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


def probe_local_gpus(
    drm_root: Path | None = None,
    *,
    include_nvidia: bool = True,
    query_xe_fn: Any = None,
    find_nvidia_fn: Any = None,
    probe_macos_fn: Any = None,
    probe_windows_fn: Any = None,
    run_fn: Any = None,
    plat: str | None = None,
) -> list[dict[str, Any]]:
    """Collect GPUs (>=3.5 GiB) across Linux DRM (AMD/Intel xe), NVIDIA nvidia-smi, macOS Metal, and Windows winreg."""
    gpus: list[dict[str, Any]] = []
    _query_xe = query_xe_vram_bytes if query_xe_fn is None else query_xe_fn
    _find_nv = find_nvidia_smi if find_nvidia_fn is None else find_nvidia_fn
    _probe_mac = probe_macos_gpus if probe_macos_fn is None else probe_macos_fn
    _probe_win = probe_windows_gpus if probe_windows_fn is None else probe_windows_fn
    _run = subprocess.run if run_fn is None else run_fn
    _plat = sys.platform if plat is None else plat

    drm = drm_root if drm_root is not None else Path("/sys/class/drm")
    if drm.is_dir():
        for card in sorted(drm.glob("card[0-9]*")):
            dev = card / "device"
            if not dev.is_dir():
                continue
            with contextlib.suppress(OSError, ValueError):
                ven = (dev / "vendor").read_text(encoding="utf-8").strip() if (dev / "vendor").is_file() else ""
                did = (dev / "device").read_text(encoding="utf-8").strip() if (dev / "device").is_file() else ""
                drv = (dev / "driver").resolve().name if (dev / "driver").exists() else ""
                pci = dev.resolve().name.lower() if dev.is_symlink() else ""
                p_tot, p_use = dev / "mem_info_vram_total", dev / "mem_info_vram_used"
                if p_tot.is_file() and p_use.is_file():
                    tot, used = int(p_tot.read_text(encoding="utf-8").strip()), int(p_use.read_text(encoding="utf-8").strip())
                elif drv == "xe":
                    tot, used = _query_xe(card) or (0, 0)
                else:
                    tot, used = 0, 0
                if tot >= MIN_GPU_VRAM_BYTES:
                    tg, ug = round(tot / (1024**3), 2), round(used / (1024**3), 2)
                    gpus.append(make_gpu_entry(card.name, drv or "unknown", ven, did, tg, used_gib=ug, pci_slot=pci if _PCI_SLOT_RE.match(pci) else None))

    nv_smi, has_nv = (_find_nv() if include_nvidia else None), False
    if nv_smi:
        with contextlib.suppress(OSError, subprocess.SubprocessError):
            p = _run(
                [nv_smi, "--query-gpu=index,memory.total,memory.used", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=5, check=False, **subprocess_isolation_kwargs(),
            )
            for line in (p.stdout.splitlines() if p.returncode == 0 else ()):
                cols = [c.strip() for c in line.split(",")]
                if len(cols) < 3 or (tot_mib := parse_float_opt(cols[1])) is None or tot_mib < MIN_GPU_VRAM_MIB:
                    continue
                used_mib = parse_float_opt(cols[2])
                tg = round(tot_mib / 1024.0, 2)
                ug = round(used_mib / 1024.0, 2) if used_mib is not None else None
                gpus.append(make_gpu_entry(f"nvidia{cols[0]}", "nvidia", "0x10de", cols[0], tg, used_gib=ug))
                has_nv = True

    if drm_root is None:
        if _plat == "darwin" and not gpus:
            gpus.extend(_probe_mac())
        elif _plat == "win32":
            gpus.extend(_probe_win(skip_nvidia=has_nv))
    return gpus


def resolve_pinned_gpu(preferred: str | None = None) -> str:
    """Return explicit GPU pin from arg, APPRENTICE_GPU, or legacy APPRENTICE_BENCH_GPU (empty if unpinned)."""
    if preferred is not None:
        return preferred.strip().lower()
    return (os.environ.get("APPRENTICE_GPU", "") or os.environ.get("APPRENTICE_BENCH_GPU", "")).strip().lower()


def filter_pinned_gpus(gpus: list[dict[str, Any]], preferred: str | None = None) -> list[dict[str, Any]]:
    """Scope detected GPUs to explicit APPRENTICE_GPU pin (single or comma-separated card/driver/pci_slot)."""
    if not gpus:
        return []
    pref = resolve_pinned_gpu(preferred)
    if not pref:
        return list(gpus)
    tokens = [tok.strip().lower() for tok in pref.split(",") if tok.strip()]
    if not tokens:
        return list(gpus)
    matched: list[dict[str, Any]] = []
    seen: set[int] = set()
    for tok in tokens:
        for key in ("card", "driver", "pci_slot"):
            for idx, g in enumerate(gpus):
                if idx not in seen and isinstance(g, dict) and str(g.get(key) or "").lower() == tok:
                    matched.append(g)
                    seen.add(idx)
    return matched if matched else list(gpus)


def select_active_gpu(gpus: list[dict[str, Any]], preferred: str | None = None) -> dict[str, Any] | None:
    """Pick the active inference GPU (explicit APPRENTICE_GPU / APPRENTICE_BENCH_GPU pin or highest live VRAM usage)."""
    if not gpus:
        return None
    scoped = filter_pinned_gpus(gpus, preferred=preferred)
    if resolve_pinned_gpu(preferred) and len(scoped) == 1:
        return scoped[0]
    return max(
        scoped,
        key=lambda g: (
            float(g.get("used_gib") or 0.0),
            float(g.get("total_gib") or 0.0),
            str(g.get("pci_slot") or g.get("card") or ""),
        ),
    )


def probe_host_ram_gib(*, plat: str | None = None, run_fn: Any = None) -> float | None:
    """Return total host system RAM in GiB via pure stdlib (Linux /proc/meminfo, macOS sysctl, Windows GlobalMemoryStatusEx)."""
    _plat = sys.platform if plat is None else plat
    _run = subprocess.run if run_fn is None else run_fn
    if _plat.startswith("linux"):
        with contextlib.suppress(OSError, ValueError):
            for ln in Path("/proc/meminfo").read_text(encoding="utf-8", errors="ignore").splitlines():
                if ln.startswith("MemTotal:"):
                    parts = ln.split()
                    if len(parts) >= 2:
                        return round(int(parts[1]) / (1024.0 ** 2), 2)
    elif _plat == "darwin":
        with contextlib.suppress(OSError, ValueError, subprocess.SubprocessError):
            p = _run(["sysctl", "-n", "hw.memsize"], stdin=subprocess.DEVNULL, close_fds=True, capture_output=True, text=True, timeout=3, check=False)
            if p.returncode == 0 and p.stdout.strip():
                return round(int(p.stdout.strip()) / (1024.0 ** 3), 2)
    elif _plat == "win32":
        with contextlib.suppress(AttributeError, OSError, ValueError):
            class _MemStatusEx(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]
            st = _MemStatusEx()
            st.dwLength = ctypes.sizeof(_MemStatusEx)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):  # type: ignore[attr-defined]
                return round(float(st.ullTotalPhys) / (1024.0 ** 3), 2)
    return None


__all__ = [
    "MIN_GPU_VRAM_BYTES",
    "MIN_GPU_VRAM_MIB",
    "filter_pinned_gpus",
    "find_nvidia_smi",
    "gpu_tag",
    "has_unprobed_drm_gpu",
    "make_gpu_entry",
    "parse_float_opt",
    "probe_host_ram_gib",
    "probe_local_gpus",
    "probe_macos_gpus",
    "probe_windows_gpus",
    "query_xe_vram_bytes",
    "resolve_pinned_gpu",
    "select_active_gpu",
]
