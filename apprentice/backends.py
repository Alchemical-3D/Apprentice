"""Multi-backend discovery, EMA speed calibration, VRAM speed-regime guard, and Tier S/M/L governance.

100%-VRAM-resident local model scope ONLY:
  - LM Studio (`lmstudio`, :1234, `/api/v1/models` -> `/api/v0/models`)
  - Ollama (`ollama`, :11434, `/api/ps`)
  - llama.cpp (`llamacpp`, :8080, `/props` + `/v1/models`)
  - Generic OpenAI-compatible (`openai_compat`, `/v1/models`)

Zero hardcoded model/GPU tables, zero legacy CPU-layer-offloaded MoE curve fits.
Passive VRAM Speed-Regime Guard stamps `vram_regime="degraded_offload"` and locks
`effective_slots=1` if live EMA detects slow offload (`tg < 25 tok/s` or `pp < 400 tok/s`).
"""
from __future__ import annotations

import calendar, contextlib, hashlib, json, math, os, platform, re, shutil, subprocess, sys, threading, time, urllib.error, urllib.parse, urllib.request, uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

try:
    import fcntl
except ImportError:  # Windows / non-POSIX
    fcntl = None  # type: ignore[assignment]
try:
    import winreg
except ImportError:  # Non-Windows
    winreg = None  # type: ignore[assignment]

from .backend_probes import check_vram_weight_headroom as _bp_check_vram_headroom, detect_perf_regression as _bp_detect_perf_regression, extract_direct_timings as _bp_extract_timings, probe_openai_compat_endpoint as _bp_probe_openai_compat, probe_result as _bp_probe_result, sanitize_engine_build as _bp_sanitize_eng
from .capabilities import TIER_PROFILES
from .gpu_probe import MIN_GPU_VRAM_BYTES as _MIN_GPU_VRAM_BYTES, MIN_GPU_VRAM_MIB as _MIN_GPU_VRAM_MIB, find_nvidia_smi as _gp_find_nvidia_smi, make_gpu_entry as _gp_make_gpu_entry, probe_macos_gpus as _gp_probe_macos_gpus, probe_windows_gpus as _gp_probe_windows_gpus, query_xe_vram_bytes as _gp_query_xe_vram_bytes
from .grounding import redact_secrets
from .safety import (
    SafetyFirewallError,
    env_float,
    env_int,
    resolve_cache_base,
    safe_subprocess_cwd,
    split_cmd_tokens,
    subprocess_isolation_kwargs,
    validate_loopback_url,
)

DEFAULT_ENDPOINTS: tuple[tuple[str, str], ...] = (
    ("llamacpp", "http://127.0.0.1:8080/v1"),
    ("lmstudio", "http://127.0.0.1:1234/v1"),
    ("ollama", "http://127.0.0.1:11434/v1"),
)

# 100%-VRAM-resident seed speeds derived directly from declarative TIER_PROFILES (single source of truth).
TIER_SEED_DEFAULTS: dict[str, dict[str, Any]] = {
    t: {"pp_tok_s": s.pp_seed, "tg_tok_s": s.tg_seed, "max_slots": s.max_slots, "allow_deep": s.allow_deep}
    for t, s in TIER_PROFILES.items()
    if t != "0-GPU"
}

DEGRADED_TG_FLOOR = 25.0
DEGRADED_PP_FLOOR = 400.0
DEGRADED_MIN_SAMPLES = 2
DEGRADED_VRAM_PCT_FLOOR = 85.0

PARAM_SIZE_RE = re.compile(r"(?:^|[-_/:@])(e)?(\d+(?:\.\d+)?)b(?=$|[-_/:@.]|[-_]a\d)", re.IGNORECASE)
ACTIVE_PARAM_RE = re.compile(r"(?:^|[-_/:@])a(\d+(?:\.\d+)?)b(?=$|[-_/:@.])", re.IGNORECASE)
THINKING_HINT_RE = re.compile(
    r"(?:qwen[34]|gemma-?4|glm-?4\.[567]|nemotron-?3|gpt-?oss|deepseek-r1|inkling|\bqwq\b|\br1\b|thinking|reasoner)",
    re.IGNORECASE,
)
_THINK_BLOCK_RE = re.compile(
    r"<think>.*?</think>|<\|thought\|>.*?<\|thought\|>|"
    r"<\|channel\|>analysis<\|message\|>.*?(?:<\|end\|>(?:<\|start\|>assistant)?)?<\|channel\|>final<\|message\|>",
    re.DOTALL,
)


@dataclass
class ModelProfile:
    """Live discovered and self-calibrated capability profile for a 100%-VRAM local model."""

    backend: str
    api_url: str
    state: str  # ONLINE_READY | UNLOADED | OFFLINE
    model_id: str
    context_length: int
    tier: str  # S | M | L
    is_thinking_model: bool
    pp_tok_s: float
    tg_tok_s: float
    max_slots: int
    allow_deep: bool
    samples: int = 0
    error: str | None = None
    loaded_models: list[str] | None = None
    safe_chunk_tokens: int = 0
    timeout_ceiling: int = 0
    timeout_ceiling_at: float = 0.0
    fast_streak: int = 0
    effective_slots: int = 0
    slot_stepdown_at: float = 0.0
    recent_conc_timeouts: list[float] | None = None
    runtime_sig: str = ""
    bytes_per_token: float = 3.1
    kv_is_unified: bool = True
    vram_regime: str = "full_vram"  # full_vram | degraded_offload
    observed_thinking: bool = False
    reasoning_off_value: str = "none"  # "none" | "minimal" | "low" | "" (no backend toggle)
    vram_warning: str | None = None

    def base_cache_key(self) -> str:
        return f"{self.backend}|{self.model_id}|{self.context_length}"

    def cache_key(self, runtime_sig: str | None = None) -> str:
        base = self.base_cache_key()
        sig = self.runtime_sig if runtime_sig is None else runtime_sig
        return f"{base}|{sig}" if sig else base


def _degraded_floors() -> tuple[float, float]:
    """Return active (tg_floor, pp_floor) respecting optional env overrides."""
    return (
        min(200.0, env_float("APPRENTICE_DEGRADED_TG_FLOOR", DEGRADED_TG_FLOOR, minimum=5.0)),
        min(5000.0, env_float("APPRENTICE_DEGRADED_PP_FLOOR", DEGRADED_PP_FLOOR, minimum=50.0)),
    )


def evaluate_vram_regime(profile: ModelProfile, *, all_cached: dict[str, dict[str, Any]] | None = None) -> str:
    """Passive VRAM speed-regime guard: flag slow offload or relative regression & lock effective_slots=1."""
    tg_floor, pp_floor = _degraded_floors()
    if profile.samples >= DEGRADED_MIN_SAMPLES:
        reg_warn = _bp_detect_perf_regression(profile, all_cached, min_samples=DEGRADED_MIN_SAMPLES) if all_cached else None
        if profile.tg_tok_s < tg_floor or profile.pp_tok_s < pp_floor or reg_warn:
            profile.vram_regime = "degraded_offload"
            profile.effective_slots = 1
            if reg_warn:
                profile.vram_warning = reg_warn
        elif profile.tg_tok_s >= (tg_floor + 3.0) and profile.pp_tok_s >= (pp_floor + 50.0):
            if profile.vram_regime == "degraded_offload":
                profile.effective_slots = profile.max_slots
            profile.vram_regime = "full_vram"
            profile.vram_warning = None
    return profile.vram_regime


def _reconcile_effective_slots(profile: ModelProfile, *, now: float | None = None) -> int:
    """Derive/reconcile effective_slots strictly from (max_slots, vram_regime, active slot_stepdown_at)."""
    if profile.vram_regime == "degraded_offload":
        profile.effective_slots = 1
        return 1
    ts = now if now is not None else time.time()
    eff = profile.effective_slots if profile.effective_slots > 0 else profile.max_slots
    if profile.slot_stepdown_at > 0.0 and (ts - profile.slot_stepdown_at) < 900.0:
        profile.effective_slots = max(1, min(profile.max_slots, eff))
    else:
        profile.slot_stepdown_at = 0.0
        profile.effective_slots = profile.max_slots
    return profile.effective_slots


def get_effective_slots(profile: ModelProfile, *, deep: bool = False, now: float | None = None) -> int:
    """Return active slot count (1 for deep or degraded_offload; auto-recovers stale or expired stepdowns)."""
    if deep or profile.vram_regime == "degraded_offload":
        return 1
    return max(1, _reconcile_effective_slots(profile, now=now))


def tier_effective_slots(profile: ModelProfile, tier_max_slots: int | None = None, *, deep: bool = False) -> int:
    """Return effective GPU slot count clamped to the active tier's max_slots ceiling."""
    return max(1, min(get_effective_slots(profile, deep=deep), tier_max_slots or 1))


def resolve_cache_dir() -> Path:
    """Resolve isolated Apprentice cache directory (respecting bench/test overrides)."""
    base = resolve_cache_base()
    base.mkdir(parents=True, exist_ok=True)
    with contextlib.suppress(OSError):
        os.chmod(base, 0o700)
    return base


def _profiles_path() -> Path:
    return resolve_cache_dir() / "profiles.json"


def _load_cached_profiles() -> dict[str, dict[str, Any]]:
    p = _profiles_path()
    if not p.is_file():
        return {}
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


_ATOMIC_WRITE_STRIPES = tuple(threading.Lock() for _ in range(16))
_WIN_CONTENTION_ERRS = frozenset({5, 32})


def _replace_with_win_retry(tmp: Path, path: Path, *, max_attempts: int = 12) -> None:
    """Replace path atomically; on Windows WinError 5/32 sharing contention, retry with jittered backoff."""
    if os.name != "nt":
        tmp.replace(path)
        return
    stripe = _ATOMIC_WRITE_STRIPES[hash(os.path.normcase(os.path.abspath(path))) & 15]
    with stripe:
        delay = 0.002
        for attempt in range(max_attempts):
            try:
                tmp.replace(path)
                return
            except OSError as exc:
                if getattr(exc, "winerror", None) not in _WIN_CONTENTION_ERRS or attempt == max_attempts - 1:
                    raise
                jitter = ((threading.get_ident() + attempt) % 5) * 0.0005
                time.sleep(min(0.04, delay) + jitter)
                delay *= 1.6


def atomic_write_json(path: Path, data: Any, *, indent: int | None = None) -> bool:
    """Atomically write JSON with PID+TID+nonce temp file, 0600 mode, and guaranteed temp cleanup."""
    tmp: Path | None = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:6]}.tmp")
        txt = json.dumps(data, indent=indent) if indent is not None else json.dumps(data, separators=(",", ":"))
        tmp.write_text(txt + "\n", encoding="utf-8")
        with contextlib.suppress(OSError):
            os.chmod(tmp, 0o600)
        _replace_with_win_retry(tmp, path)
        return True
    except OSError:
        if tmp is not None:
            with contextlib.suppress(OSError):
                tmp.unlink()
        return False


def _save_cached_profiles(data: dict[str, dict[str, Any]]) -> None:
    atomic_write_json(_profiles_path(), data, indent=2)


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Block 30x redirects so a loopback server can never steer requests off-box."""

    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> Any:
        raise SafetyFirewallError(f"[LOOPBACK_REQUIRED] Refusing HTTP {code} redirect to {newurl!r}")


_LOOPBACK_OPENER = urllib.request.build_opener(
    urllib.request.ProxyHandler({}),
    _NoRedirectHandler(),
)
_PROFILE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,63}$")


def http_json(url: str, payload: dict[str, Any] | None = None, *, timeout_s: float = 5.0) -> dict[str, Any]:
    """Perform a loopback-only HTTP GET or POST bypassing env proxies and redirects."""
    validate_loopback_url(url)
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Accept": "application/json", **({"Content-Type": "application/json"} if data is not None else {})}
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data is not None else "GET")
    try:
        with _LOOPBACK_OPENER.open(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            parsed = json.loads(raw) if raw.strip() else {}
    except SafetyFirewallError:
        raise
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Invalid JSON from {url}: {exc}") from exc
    except urllib.error.HTTPError as exc:
        body = ""
        with contextlib.closing(exc), contextlib.suppress(Exception):
            body = exc.read().decode("utf-8", errors="replace")[:400]
        raise RuntimeError(f"HTTP {exc.code} from {url}: {body}") from exc
    except Exception as exc:
        raise RuntimeError(f"Connection failed to {url}: {exc}") from exc
    if not isinstance(parsed, dict):
        raise RuntimeError(f"Invalid JSON object from {url}: expected dict, got {type(parsed).__name__}")
    return parsed


def _parse_param_regex(pattern: re.Pattern[str], group_idx: int, model_id: str, params_string: str | None) -> float | None:
    for src in (params_string or "", model_id or ""):
        if m := pattern.search(src):
            return float(m.group(group_idx))
    return None


def parse_param_billions(model_id: str, *, params_string: str | None = None) -> float | None:
    """Extract parameter size in billions (authoritative backend metadata first, regex fallback)."""
    return _parse_param_regex(PARAM_SIZE_RE, 2, model_id, params_string)


def parse_active_param_billions(model_id: str, *, params_string: str | None = None) -> float | None:
    """Extract MoE active parameter size in billions (e.g. '26B-A4B' -> 4.0), else None."""
    return _parse_param_regex(ACTIVE_PARAM_RE, 1, model_id, params_string)


def classify_capability_tier(
    model_id: str,
    context_length: int,
    *,
    override: str | None = None,
    params_string: str | None = None,
) -> str:
    """Classify any 100%-VRAM-resident local model into portable Tier S, M, or L."""
    ov = (override or os.environ.get("APPRENTICE_TIER", "")).strip().upper()
    if ov in {"S", "M", "L"}:
        return ov

    total_b = parse_param_billions(model_id, params_string=params_string)
    active_b = parse_active_param_billions(model_id, params_string=params_string)
    is_small_active_moe = active_b is not None and active_b <= 6.0
    ctx = max(2048, int(context_length))

    # Tier S (Compact 8 GB): <= 9B models, tight ctx <= 12K, or unknown models <= 16K ctx
    if ctx <= 12288 or (total_b is not None and total_b <= 9.0) or (total_b is None and ctx <= 16384):
        return "S"

    # Tier L (Powerhouse 24-32 GB+): >= 30B @ >= 49K ctx OR >= 27B dense/large-active @ >= 65K ctx
    if total_b is not None and ((ctx >= 49152 and total_b >= 30.0) or (ctx >= 65536 and total_b >= 27.0 and not is_small_active_moe)):
        return "L"

    return "M"


def _root_url(api_url: str) -> str:
    clean = validate_loopback_url(api_url)
    return clean[:-3] if clean.endswith("/v1") else clean


def _infer_backend_name(backend: str, api_url: str) -> str:
    for cand in ((backend or "").strip().lower(), os.environ.get("APPRENTICE_BACKEND", "").strip().lower()):
        if cand and cand != "auto":
            return cand
    return {11434: "ollama", 8080: "llamacpp", 1234: "lmstudio"}.get(urllib.parse.urlparse(api_url).port, "openai_compat")


_HW_FINGERPRINT_CACHE: str | None = None
_PCI_SLOT_RE = re.compile(r"^[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-9a-f]$", re.I)


def _query_xe_vram_bytes(card_dir: Path) -> tuple[int, int] | None:
    return _gp_query_xe_vram_bytes(card_dir, fcntl_mod=fcntl, open_fn=os.open, close_fn=os.close)


def _find_nvidia_smi() -> str | None:
    return _gp_find_nvidia_smi(which_fn=shutil.which, plat=sys.platform)


def _parse_float_opt(raw: str) -> float | None:
    try:
        v = float(raw.strip())
        return v if math.isfinite(v) and v >= 0.0 else None
    except ValueError:
        return None


def _probe_macos_gpus() -> list[dict[str, Any]]:
    return _gp_probe_macos_gpus(run_fn=subprocess.run, arch=platform.machine())


def _probe_windows_gpus(*, skip_nvidia: bool = False) -> list[dict[str, Any]]:
    return _gp_probe_windows_gpus(winreg_mod=winreg, skip_nvidia=skip_nvidia)


def probe_local_gpus(drm_root: Path | None = None, *, include_nvidia: bool = True) -> list[dict[str, Any]]:
    """Collect GPUs (>=3.5 GiB) across Linux DRM (AMD/Intel xe), NVIDIA nvidia-smi, macOS Metal, and Windows winreg."""
    gpus: list[dict[str, Any]] = []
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
                    tot, used = _query_xe_vram_bytes(card) or (0, 0)
                else:
                    tot, used = 0, 0
                if tot >= _MIN_GPU_VRAM_BYTES:
                    tg, ug = round(tot / (1024**3), 2), round(used / (1024**3), 2)
                    gpus.append(_gp_make_gpu_entry(card.name, drv or "unknown", ven, did, tg, used_gib=ug, pci_slot=pci if _PCI_SLOT_RE.match(pci) else None))
    nv_smi, has_nv = (_find_nvidia_smi() if include_nvidia else None), False
    if nv_smi:
        with contextlib.suppress(OSError, subprocess.SubprocessError):
            p = subprocess.run([nv_smi, "--query-gpu=index,memory.total,memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5, check=False, **subprocess_isolation_kwargs())
            for line in (p.stdout.splitlines() if p.returncode == 0 else ()):
                cols = [c.strip() for c in line.split(",")]
                if len(cols) < 3 or (tot_mib := _parse_float_opt(cols[1])) is None or tot_mib < _MIN_GPU_VRAM_MIB:
                    continue
                used_mib = _parse_float_opt(cols[2])
                tg = round(tot_mib / 1024.0, 2)
                ug = round(used_mib / 1024.0, 2) if used_mib is not None else None
                gpus.append(_gp_make_gpu_entry(f"nvidia{cols[0]}", "nvidia", "0x10de", cols[0], tg, used_gib=ug))
                has_nv = True
    if drm_root is None:
        if sys.platform == "darwin" and not gpus:
            gpus.extend(_probe_macos_gpus())
        elif sys.platform == "win32":
            gpus.extend(_probe_windows_gpus(skip_nvidia=has_nv))
    return gpus


def select_active_gpu(gpus: list[dict[str, Any]], preferred: str | None = None) -> dict[str, Any] | None:
    """Pick the active inference GPU (explicit APPRENTICE_BENCH_GPU override or highest live VRAM usage)."""
    if not gpus:
        return None
    pref = (preferred if preferred is not None else os.environ.get("APPRENTICE_BENCH_GPU", "")).strip().lower()
    if pref:
        for key in ("card", "driver", "pci_slot"):
            for g in gpus:
                if str(g.get(key) or "").lower() == pref:
                    return g
    return max(
        gpus,
        key=lambda g: (
            float(g.get("used_gib") or 0.0),
            float(g.get("total_gib") or 0.0),
            str(g.get("pci_slot") or g.get("card") or ""),
        ),
    )


def _gpu_tag(g: dict[str, Any], *, with_pci: bool = False) -> str:
    base = f"{g.get('vendor') or g.get('driver') or 'gpu'}:{g.get('device') or g.get('card')}:{int(round(float(g.get('total_gib') or 0.0) * 1024))}"
    pci = str(g.get("pci_slot") or "").strip().lower() if with_pci else ""
    return f"{base}@{pci}" if pci else base


def _detect_hw_fingerprint() -> str:
    """Pure-stdlib HW fingerprint (memoized on single-GPU; reboot-stable active GPU on multi-GPU)."""
    global _HW_FINGERPRINT_CACHE
    if _HW_FINGERPRINT_CACHE is not None:
        return _HW_FINGERPRINT_CACHE
    parts = [platform.node() or "host", platform.machine() or "arch", str(os.cpu_count() or 1)]
    discrete = probe_local_gpus(include_nvidia=True)
    gpu_tags = [_gpu_tag(g) for g in discrete]
    if gpu_tags:
        parts.extend(sorted(set(gpu_tags)))
    if len(discrete) >= 2:
        active = select_active_gpu(discrete)
        if active:
            parts.append(f"active={_gpu_tag(active, with_pci=True)}")
        return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:8]
    _HW_FINGERPRINT_CACHE = hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:8]
    return _HW_FINGERPRINT_CACHE


def _build_runtime_sig(max_slots: int, meta: dict[str, Any] | None = None, hw_sig: str | None = None) -> str:
    """Build hardware + server-config discriminator for cache isolation."""
    segs = [f"hw={hw_sig or _detect_hw_fingerprint()}", f"slots={max_slots}"]
    if meta:
        q = str(meta.get("quantization") or "").strip()
        if q:
            segs.append(f"q={q}")
        if isinstance(meta.get("vram_pct"), int):
            segs.append(f"vram={meta['vram_pct']}")
        if isinstance(meta.get("kv_on_gpu"), bool):
            segs.append(f"kvgpu={1 if meta['kv_on_gpu'] else 0}")
        if isinstance(meta.get("server_slots"), int) and meta["server_slots"] > 0:
            segs.append(f"sslots={meta['server_slots']}")
        if eng := _bp_sanitize_eng(meta.get("engine_build")):
            segs.append(f"eng={eng}")
    return "|".join(segs)


def _probe_single_endpoint(backend: str, api_url: str, timeout_s: float) -> dict[str, Any]:
    """Probe one loopback backend for loaded models, context_length, and runtime facets."""
    v1_url = validate_loopback_url(api_url)
    if not v1_url.endswith("/v1"):
        v1_url = f"{v1_url}/v1"
    root, loaded, meta_by_id = _root_url(v1_url), [], {}

    if backend in {"lmstudio", "openai_compat"}:
        try:
            v1_data = http_json(f"{root}/api/v1/models", timeout_s=timeout_s)
            if isinstance(v1_data, dict) and isinstance(v1_data.get("models"), list):
                for row in v1_data["models"]:
                    if not isinstance(row, dict) or str(row.get("type") or "llm").lower() != "llm":
                        continue
                    q_obj = row.get("quantization")
                    q_name = str(q_obj.get("name") or "") if isinstance(q_obj, dict) else str(q_obj or "")
                    p_str = str(row.get("params_string") or "").strip()
                    caps, has_r, r_off = row.get("capabilities"), None, None
                    if isinstance(caps, dict):
                        if "reasoning" in caps:
                            rcap = caps.get("reasoning")
                            opts = rcap.get("allowed_options") if isinstance(rcap, dict) else None
                            if isinstance(opts, list):
                                low_opts = [str(o).strip().lower() for o in opts if str(o).strip()]
                                has_r = any(o not in {"off", "none", "false"} for o in low_opts)
                                r_off = (
                                    "none" if any(o in {"off", "none", "false"} for o in low_opts)
                                    else ("minimal" if "minimal" in low_opts else ("low" if "low" in low_opts else ""))
                                )
                            else:
                                has_r = bool(rcap)
                                r_off = "none" if has_r else ""
                        else:
                            has_r, r_off = False, ""
                    for inst in row.get("loaded_instances") or []:
                        if not isinstance(inst, dict) or not (mid := str(inst.get("id") or row.get("key") or "")):
                            continue
                        icfg = inst.get("config") if isinstance(inst.get("config"), dict) else {}
                        ctx = icfg.get("context_length") or row.get("max_context_length")
                        loaded.append((mid, int(ctx) if ctx else None))
                        m_info: dict[str, Any] = {"kv_is_unified": True, **{k: v for k, v in (("quantization", q_name), ("params_string", p_str)) if v}}
                        if isinstance(icfg.get("parallel"), int) and icfg["parallel"] > 0:
                            m_info["server_slots"] = int(icfg["parallel"])
                        if isinstance(icfg.get("offload_kv_cache_to_gpu"), bool):
                            m_info["kv_on_gpu"] = icfg["offload_kv_cache_to_gpu"]
                        if has_r is not None:
                            m_info["has_reasoning"] = has_r
                        if r_off is not None:
                            m_info["reasoning_off_value"] = r_off
                        meta_by_id[mid] = m_info
                return _bp_probe_result(v1_url, loaded=loaded, meta=meta_by_id)
        except RuntimeError as exc:
            if "HTTP 404" not in str(exc) and "HTTP 405" not in str(exc) and backend == "lmstudio":
                return _bp_probe_result(v1_url, error=str(exc))
        try:
            data = http_json(f"{root}/api/v0/models", timeout_s=timeout_s)
            for row in data.get("data") or []:
                if isinstance(row, dict) and str(row.get("state") or "").lower() == "loaded" and (mid := str(row.get("id") or "")):
                    ctx = row.get("loaded_context_length") or row.get("max_context_length")
                    loaded.append((mid, int(ctx) if ctx else None))
                    if row.get("quantization"):
                        meta_by_id[mid] = {"quantization": str(row["quantization"])}
            return _bp_probe_result(v1_url, loaded=loaded, meta=meta_by_id)
        except RuntimeError as exc:
            if "HTTP 404" not in str(exc) and backend == "lmstudio":
                return _bp_probe_result(v1_url, error=str(exc))

    if backend == "ollama":
        try:
            ps = http_json(f"{root}/api/ps", timeout_s=timeout_s)
            for row in ps.get("models") or []:
                if isinstance(row, dict) and (mid := str(row.get("name") or row.get("model") or "")):
                    ctx = row.get("context_length")
                    loaded.append((mid, int(ctx) if ctx else None))
                    m_info = {"kv_is_unified": False}
                    sz, sv = row.get("size"), row.get("size_vram")
                    if (
                        isinstance(sz, (int, float)) and not isinstance(sz, bool)
                        and isinstance(sv, (int, float)) and not isinstance(sv, bool)
                        and math.isfinite(float(sz)) and math.isfinite(float(sv))
                        and float(sz) > 0.0 and float(sv) >= 0.0
                    ):
                        raw_vram_pct = min(100.0, max(0.0, 100.0 * float(sv) / float(sz)))
                        m_info["vram_pct"] = int(round(raw_vram_pct / 10.0) * 10)
                        if raw_vram_pct < DEGRADED_VRAM_PCT_FLOOR:
                            m_info["partial_vram_offload"] = True
                    if isinstance(det := row.get("details"), dict):
                        if det.get("quantization_level"):
                            m_info["quantization"] = str(det["quantization_level"])
                        if det.get("parameter_size"):
                            m_info["params_string"] = str(det["parameter_size"])
                    meta_by_id[mid] = m_info
            return _bp_probe_result(v1_url, loaded=loaded, meta=meta_by_id)
        except RuntimeError as exc:
            return _bp_probe_result(v1_url, error=str(exc))

    return _bp_probe_openai_compat(backend, root, v1_url, timeout_s, http_json)


def discover_backend(
    *, api_url: str | None = None, backend: str = "auto", model_id: str | None = None, timeout_s: float = 0.6,
) -> ModelProfile:
    """Auto-discover live loopback backend, loaded model, context length, and Tier S/M/L."""
    env_url = os.environ.get("APPRENTICE_API_URL", "").strip()
    pref_model = (model_id or os.environ.get("APPRENTICE_MODEL", "")).strip() or None
    env_ctx = env_int("APPRENTICE_CTX", 0, minimum=0)

    candidates: list[tuple[str, str]] = []
    if api_url or env_url:
        target_url = validate_loopback_url(api_url or env_url)
        candidates.append((_infer_backend_name(backend, target_url), target_url))
    elif backend and backend.lower() != "auto":
        b_low = backend.lower()
        candidates.append((b_low, dict(DEFAULT_ENDPOINTS).get(b_low, "http://127.0.0.1:1234/v1")))
    else:
        candidates.extend(DEFAULT_ENDPOINTS)

    last_err: str | None = None
    chosen_backend, chosen_url = candidates[0]
    probe_res: dict[str, Any] | None = None

    for cand_b, cand_url in candidates:
        res = _probe_single_endpoint(cand_b, cand_url, timeout_s=timeout_s)
        if res["reachable"]:
            chosen_backend, chosen_url = cand_b, res["api_url"]
            probe_res = res
            break
        last_err = res["error"]

    def _inactive(st: str, mid: str, err: str | None = None, loaded_m: list[str] | None = None) -> ModelProfile:
        return ModelProfile(
            backend=chosen_backend, api_url=chosen_url, state=st, model_id=mid,
            context_length=env_ctx or 8192, tier="S", is_thinking_model=False,
            pp_tok_s=TIER_SEED_DEFAULTS["S"]["pp_tok_s"], tg_tok_s=TIER_SEED_DEFAULTS["S"]["tg_tok_s"],
            max_slots=1, allow_deep=False, error=err, loaded_models=loaded_m or [],
        )

    if probe_res is None:
        checked = ", ".join(f"{b} ({u})" for b, u in candidates)
        err_summary = (
            f"No local inference backend reachable on loopback (checked: {checked})."
            if len(candidates) > 1
            else (last_err or f"Backend {chosen_backend} unreachable at {chosen_url}.")
        )
        return _inactive("OFFLINE", pref_model or "none", err=err_summary)

    loaded: list[tuple[str, int | None]] = probe_res["loaded"]
    loaded_ids = [mid for mid, _ in loaded]
    if not loaded:
        return _inactive("UNLOADED", pref_model or "none")

    selected_id, selected_ctx = loaded[0]
    if pref_model:
        exact = [row for row in loaded if row[0] == pref_model]
        if exact:
            selected_id, selected_ctx = exact[0]
        else:
            return _inactive("UNLOADED", pref_model, err=f"Preferred model {pref_model!r} not loaded; loaded={loaded_ids}", loaded_m=loaded_ids)

    live_ctx = int(selected_ctx or env_ctx or 8192)
    sel_meta = (probe_res.get("meta") or {}).get(selected_id) or {}
    tier = classify_capability_tier(selected_id, live_ctx, params_string=sel_meta.get("params_string"))
    seeds = TIER_SEED_DEFAULTS[tier]
    kv_unified = bool(sel_meta.get("kv_is_unified", chosen_backend != "ollama"))
    env_slots = env_int("APPRENTICE_SLOTS", 0, minimum=0)
    max_slots = max(1, min(4, env_slots)) if env_slots > 0 else int(seeds["max_slots"])
    srv_slots = sel_meta.get("server_slots")
    if isinstance(srv_slots, int) and not isinstance(srv_slots, bool) and srv_slots > 0:
        max_slots = min(max_slots, srv_slots)
    if kv_unified and env_slots <= 0:
        while max_slots > 1 and (live_ctx // max_slots) < 12288:
            max_slots -= 1
    has_explicit_reasoning = isinstance(sel_meta.get("has_reasoning"), bool)
    is_think = bool(sel_meta["has_reasoning"]) if has_explicit_reasoning else bool(THINKING_HINT_RE.search(selected_id))
    r_off_val = str(sel_meta["reasoning_off_value"]) if "reasoning_off_value" in sel_meta else "none"

    runtime_sig = _build_runtime_sig(max_slots, sel_meta)
    prof = ModelProfile(
        backend=chosen_backend, api_url=chosen_url, state="ONLINE_READY",
        model_id=selected_id, context_length=live_ctx, tier=tier,
        is_thinking_model=is_think, pp_tok_s=float(seeds["pp_tok_s"]),
        tg_tok_s=float(seeds["tg_tok_s"]), max_slots=max_slots,
        allow_deep=bool(seeds["allow_deep"]), loaded_models=loaded_ids,
        effective_slots=max_slots, runtime_sig=runtime_sig,
        kv_is_unified=kv_unified, reasoning_off_value=r_off_val,
    )

    all_cached = _load_cached_profiles()
    cached = all_cached.get(prof.cache_key())
    if isinstance(cached, dict):
        prof.pp_tok_s = float(cached.get("pp_tok_s") or prof.pp_tok_s)
        prof.tg_tok_s = float(cached.get("tg_tok_s") or prof.tg_tok_s)
        if isinstance(cached.get("bytes_per_token"), (int, float)) and 2.0 <= float(cached["bytes_per_token"]) <= 5.0:
            prof.bytes_per_token = round(float(cached["bytes_per_token"]), 2)
        prof.samples = int(cached.get("samples") or 0)
        if cached.get("observed_thinking"):
            prof.is_thinking_model = True
            prof.observed_thinking = True
        elif "is_thinking_model" in cached and not has_explicit_reasoning:
            prof.is_thinking_model = bool(prof.is_thinking_model or cached["is_thinking_model"])
        prof.safe_chunk_tokens, prof.timeout_ceiling = int(cached.get("safe_chunk_tokens") or 0), int(cached.get("timeout_ceiling") or 0)
        prof.timeout_ceiling_at = float(cached.get("timeout_ceiling_at") or 0.0)
        if prof.timeout_ceiling_at > 0.0 and (time.time() - prof.timeout_ceiling_at) >= 900.0:
            prof.timeout_ceiling, prof.timeout_ceiling_at, prof.safe_chunk_tokens = 0, 0.0, 0
        prof.fast_streak, prof.slot_stepdown_at = int(cached.get("fast_streak") or 0), float(cached.get("slot_stepdown_at") or 0.0)
        if cached.get("vram_regime") in {"full_vram", "degraded_offload"}:
            prof.vram_regime = str(cached["vram_regime"])
        if cached.get("effective_slots"):
            prof.effective_slots = max(1, min(prof.max_slots, int(cached["effective_slots"])))
        if prof.vram_regime == "degraded_offload" and not bool(sel_meta.get("partial_vram_offload")):
            upd_s = str(cached.get("updated_at") or "")
            try:
                upd_ts = float(calendar.timegm(time.strptime(upd_s, "%Y-%m-%dT%H:%M:%SZ"))) if upd_s else 0.0
            except ValueError:
                upd_ts = 0.0
            if upd_ts > 0.0 and (time.time() - upd_ts) >= 1800.0:
                prof.vram_regime, prof.samples, prof.effective_slots = "full_vram", 0, prof.max_slots
                prof.pp_tok_s, prof.tg_tok_s = float(seeds["pp_tok_s"]), float(seeds["tg_tok_s"])
        _reconcile_effective_slots(prof)
        evaluate_vram_regime(prof, all_cached=all_cached)
    if sel_meta.get("model_size_bytes") and not (prof.samples >= DEGRADED_MIN_SAMPLES and prof.vram_regime == "full_vram"):
        local_gpus = probe_local_gpus(include_nvidia=True)
        if w_warn := _bp_check_vram_headroom(sel_meta, select_active_gpu(local_gpus), all_gpus=local_gpus):
            sel_meta["partial_vram_offload"] = True
            prof.vram_warning = w_warn
    if prof.samples < DEGRADED_MIN_SAMPLES and bool(sel_meta.get("partial_vram_offload")):
        prof.vram_regime = "degraded_offload"
        prof.effective_slots = 1
        prof.vram_warning = prof.vram_warning or "Partial VRAM offload detected; expect degraded throughput."
    return prof


_PROFILE_CACHE_LOCK = threading.RLock()
_SIG_SLOTS_RE = re.compile(r"(^|\|)slots=\d+(?=$|\|)")


def _persist_profile(profile: ModelProfile, *, now: float | None = None) -> None:
    with _PROFILE_CACHE_LOCK:
        _reconcile_effective_slots(profile, now=now)
        write_sig = profile.runtime_sig
        if write_sig and _SIG_SLOTS_RE.search(write_sig):
            write_sig = _SIG_SLOTS_RE.sub(rf"\1slots={profile.max_slots}", write_sig, count=1)
        write_key = profile.cache_key(write_sig)
        all_cached = _load_cached_profiles()
        all_cached[write_key] = {
            "backend": profile.backend, "model_id": profile.model_id, "context_length": profile.context_length,
            "tier": profile.tier, "runtime_sig": write_sig, "bytes_per_token": profile.bytes_per_token,
            "pp_tok_s": profile.pp_tok_s, "tg_tok_s": profile.tg_tok_s, "is_thinking_model": profile.is_thinking_model,
            "observed_thinking": profile.observed_thinking,
            "samples": profile.samples, "safe_chunk_tokens": profile.safe_chunk_tokens,
            "timeout_ceiling": profile.timeout_ceiling, "timeout_ceiling_at": profile.timeout_ceiling_at,
            "fast_streak": profile.fast_streak, "effective_slots": profile.effective_slots or profile.max_slots,
            "slot_stepdown_at": profile.slot_stepdown_at, "vram_regime": profile.vram_regime,
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        _save_cached_profiles(all_cached)


def ctx_safety_margin(ctx_tokens: int) -> int:
    """Bounded per-slot template/variance cushion (384..2048 tok); proportional slack lives in fit_bpt."""
    return max(384, min(2048, int(max(2048, int(ctx_tokens)) * 0.06)))


def unified_slot_cap(ctx_tokens: int, slots: int, eff_out: int, extra_overhead: int = 448) -> int:
    """Single-source-of-truth per-slot input ceiling on unified-KV backends."""
    slot_ctx = int(max(2048, int(ctx_tokens)) / max(1, int(slots)))
    return max(768, slot_ctx - (int(eff_out) + ctx_safety_margin(slot_ctx) + int(extra_overhead)))


def _std_chunk_bounds(profile: ModelProfile, *, workers: int = 1) -> tuple[int, int]:
    """Compute standard-mode (input_budget, default_chunk_cap) matching 2-Law Memory/Time bounds."""
    live_ctx = max(2048, profile.context_length)
    max_out = min(2048, max(512 if live_ctx < 8192 else 1024, int(live_ctx * 0.18)))
    in_budget = max(1024, live_ctx - max_out - ctx_safety_margin(live_ctx) - 320)
    eff_w = max(1, int(workers))
    mem_cap = (
        min(in_budget, unified_slot_cap(live_ctx, eff_w, max_out))
        if (eff_w > 1 and bool(getattr(profile, "kv_is_unified", True)))
        else in_budget
    )
    slot_div = (1.0 + 0.5 * (eff_w - 1)) if eff_w > 1 else 1.0
    time_cap = max(2048, int((profile.pp_tok_s / slot_div) * 20.0))
    return in_budget, max(min(2048, mem_cap), min(mem_cap, time_cap))


def update_profile_ema(
    profile: ModelProfile, *, prompt_tokens: int, completion_tokens: int, elapsed_s: float,
    saw_thinking: bool = False, workers: int = 1, deep: bool = False,
    obs_pp_direct: float | None = None, obs_tg_direct: float | None = None, now: float | None = None,
) -> ModelProfile:
    """Streamlined VRAM-resident EMA calibration + passive degraded-offload speed guard (thread-safe)."""
    if elapsed_s <= 0.1:
        if saw_thinking and not (profile.is_thinking_model and profile.observed_thinking):
            with _PROFILE_CACHE_LOCK:
                profile.is_thinking_model = True
                profile.observed_thinking = True
                _persist_profile(profile, now=now)
        return profile
    with _PROFILE_CACHE_LOCK:
        return _update_profile_ema_locked(
            profile, prompt_tokens=prompt_tokens, completion_tokens=completion_tokens, elapsed_s=elapsed_s,
            saw_thinking=saw_thinking, workers=workers, deep=deep, obs_pp_direct=obs_pp_direct,
            obs_tg_direct=obs_tg_direct, now=now,
        )


def _update_profile_ema_locked(
    profile: ModelProfile, *, prompt_tokens: int, completion_tokens: int, elapsed_s: float,
    saw_thinking: bool = False, workers: int = 1, deep: bool = False,
    obs_pp_direct: float | None = None, obs_tg_direct: float | None = None, now: float | None = None,
) -> ModelProfile:
    ts = now if now is not None else time.time()
    if saw_thinking:
        profile.is_thinking_model = True
        profile.observed_thinking = True

    if workers > 1:
        # Concurrent prefill is a strict lower bound on single-worker speed (upward-only).
        if not deep:
            est_dec_s = completion_tokens / max(5.0, profile.tg_tok_s)
            obs_prefill_s = elapsed_s - est_dec_s
            raw_pp = float(obs_pp_direct) if (obs_pp_direct and obs_pp_direct > 0) else (
                prompt_tokens / obs_prefill_s if (prompt_tokens >= 4000 and obs_prefill_s >= 0.8 and est_dec_s < elapsed_s * 0.78) else 0.0
            )
            if raw_pp > profile.pp_tok_s:
                ceil = 12000.0 if (obs_pp_direct and obs_pp_direct > 0) else min(12000.0, max(250.0, profile.pp_tok_s * 2.5))
                profile.pp_tok_s = round(0.70 * profile.pp_tok_s + 0.30 * min(ceil, raw_pp), 1)
        evaluate_vram_regime(profile)
        _persist_profile(profile, now=ts)
        return profile

    post_to_drain = (
        obs_tg_direct is None and obs_pp_direct is None
        and profile.timeout_ceiling_at > 0.0 and 0.0 <= (ts - profile.timeout_ceiling_at) < 60.0
    )
    tg_updated = pp_updated = False
    if obs_tg_direct and obs_tg_direct > 0:
        obs_tg = max(2.0, min(500.0, float(obs_tg_direct)))
        alpha = 0.35 if profile.samples > 0 else 1.0
        profile.tg_tok_s = round((1.0 - alpha) * profile.tg_tok_s + alpha * obs_tg, 2)
        tg_updated = True
    elif completion_tokens >= 16:
        raw_est_pf = prompt_tokens / max(50.0, profile.pp_tok_s)
        if prompt_tokens <= max(2048, completion_tokens * 12) and raw_est_pf <= elapsed_s * 0.40:
            decode_s = max(0.15, elapsed_s - raw_est_pf)
            obs_tg = max(2.0, min(500.0, completion_tokens / decode_s))
            if not (post_to_drain and obs_tg < profile.tg_tok_s):
                alpha = 0.85 if (profile.samples == 0 and raw_est_pf <= elapsed_s * 0.10) else 0.35
                profile.tg_tok_s = round((1.0 - alpha) * profile.tg_tok_s + alpha * obs_tg, 2)
                tg_updated = True

    if not deep:
        est_dec_s = completion_tokens / max(5.0, profile.tg_tok_s)
        obs_prefill_s = elapsed_s - est_dec_s
        if obs_pp_direct and obs_pp_direct > 0:
            obs_p = max(50.0, min(12000.0, float(obs_pp_direct)))
            p_alpha = 0.85 if profile.samples <= 1 else (0.65 if obs_p < profile.pp_tok_s * 0.55 else 0.35)
            profile.pp_tok_s = round((1.0 - p_alpha) * profile.pp_tok_s + p_alpha * obs_p, 1)
            pp_updated = True
        elif obs_pp_direct is None and obs_prefill_s >= 0.8 and est_dec_s < elapsed_s * 0.65:
            raw_pp = max(50.0, min(12000.0, prompt_tokens / obs_prefill_s))
            if raw_pp < profile.pp_tok_s and prompt_tokens >= 2000:
                if not post_to_drain:
                    p_alpha = 0.65 if (raw_pp <= profile.pp_tok_s * 0.55 or profile.samples <= 2) else 0.35
                    profile.pp_tok_s = round((1.0 - p_alpha) * profile.pp_tok_s + p_alpha * raw_pp, 1)
                    pp_updated = True
            elif raw_pp >= profile.pp_tok_s and prompt_tokens >= 4000:
                obs_pp = min(12000.0, max(250.0, profile.pp_tok_s * 2.5), raw_pp)
                profile.pp_tok_s = round(0.70 * profile.pp_tok_s + 0.30 * obs_pp, 1)
                pp_updated = True

        in_budget, default_cap = _std_chunk_bounds(profile)
        is_fast = (elapsed_s < 15.0) or (prompt_tokens >= 1024 and elapsed_s < 25.0 and obs_prefill_s < 15.0)
        if is_fast:
            profile.fast_streak += 1
            if profile.fast_streak >= 5:
                profile.timeout_ceiling, profile.timeout_ceiling_at, profile.fast_streak = 0, 0.0, 0
                if profile.vram_regime == "full_vram" and profile.effective_slots > 0 and profile.effective_slots < profile.max_slots:
                    profile.effective_slots += 1
                    if profile.effective_slots >= profile.max_slots:
                        profile.slot_stepdown_at = 0.0
                if profile.safe_chunk_tokens > 0:
                    bumped = min(in_budget, int(profile.safe_chunk_tokens * 1.25))
                    profile.safe_chunk_tokens = 0 if bumped >= default_cap else bumped
        else:
            profile.fast_streak = 0

        if est_dec_s < elapsed_s * 0.60 and completion_tokens < 600:
            cur_cap = profile.safe_chunk_tokens or default_cap
            if obs_prefill_s > 22.0:
                implied = int(prompt_tokens * (15.0 / obs_prefill_s))
                profile.safe_chunk_tokens = max(2048, min(in_budget, int(0.70 * cur_cap + 0.30 * implied)))
            elif profile.safe_chunk_tokens > 0 and obs_prefill_s < 10.0 and prompt_tokens >= int(0.50 * cur_cap) and profile.samples >= 1:
                grown = int(cur_cap * 1.25)
                if profile.timeout_ceiling > 0 and (ts - profile.timeout_ceiling_at) < 900.0:
                    grown = min(grown, profile.timeout_ceiling)
                profile.safe_chunk_tokens = 0 if grown >= default_cap else max(2048, min(in_budget, grown))

    if tg_updated or pp_updated:
        profile.samples += 1
    if not post_to_drain:
        evaluate_vram_regime(profile, all_cached=_load_cached_profiles())
    _persist_profile(profile, now=ts)
    return profile


def record_profile_timeout(
    profile: ModelProfile, *, prompt_tokens: int, elapsed_s: float = 60.0, workers: int = 1, now: float | None = None,
) -> ModelProfile:
    """Staged timeout backoff: compares multi-slot chunks against 2-Law cap & steps down slots gradually (thread-safe)."""
    with _PROFILE_CACHE_LOCK:
        return _record_profile_timeout_locked(profile, prompt_tokens=prompt_tokens, elapsed_s=elapsed_s, workers=workers, now=now)


def _record_profile_timeout_locked(
    profile: ModelProfile, *, prompt_tokens: int, elapsed_s: float = 60.0, workers: int = 1, now: float | None = None,
) -> ModelProfile:
    ts = now if now is not None else time.time()
    profile.fast_streak = 0
    _in_budget, default_1s = _std_chunk_bounds(profile, workers=1)
    cur_1s = profile.safe_chunk_tokens or default_1s
    eff_w = max(1, int(workers))
    slot_div = (1.0 + 0.5 * (eff_w - 1)) if eff_w > 1 else 1.0

    ceil_tok = max(2048, int(prompt_tokens * 0.85))
    if eff_w > 1:
        _, default_multi = _std_chunk_bounds(profile, workers=eff_w)
        ref_multi = min(default_multi, int(profile.safe_chunk_tokens / slot_div)) if profile.safe_chunk_tokens > 0 else default_multi
        recent = [t for t in (profile.recent_conc_timeouts or []) if (ts - t) <= 600.0]
        if recent and 0.0 <= (ts - recent[-1]) < 2.0:
            profile.recent_conc_timeouts = recent
            if profile.timeout_ceiling > 0 and prompt_tokens > int(0.75 * ref_multi):
                profile.timeout_ceiling = min(profile.timeout_ceiling, ceil_tok)
                profile.timeout_ceiling_at = ts
                if profile.safe_chunk_tokens > 0:
                    profile.safe_chunk_tokens = max(2048, min(profile.safe_chunk_tokens, profile.timeout_ceiling))
            _persist_profile(profile, now=ts)
            return profile
        recent.append(ts)
        profile.recent_conc_timeouts = recent
        is_small_contention = prompt_tokens <= int(0.75 * ref_multi)
        if is_small_contention or len(recent) >= 2:
            cur_eff = profile.effective_slots if profile.effective_slots > 0 else profile.max_slots
            profile.effective_slots = max(1, min(profile.max_slots, cur_eff) - 1)
            profile.slot_stepdown_at = ts
            if is_small_contention:
                _persist_profile(profile, now=ts)
                return profile
    profile.timeout_ceiling = min(profile.timeout_ceiling, ceil_tok) if profile.timeout_ceiling > 0 else ceil_tok
    profile.timeout_ceiling_at = ts
    implied_25s = max(2048, int(prompt_tokens * slot_div * (25.0 / max(30.0, elapsed_s))))
    profile.safe_chunk_tokens = max(2048, min(profile.timeout_ceiling, int(cur_1s * 0.50), implied_25s))
    _persist_profile(profile, now=ts)
    return profile


def chat_completion(
    profile: ModelProfile, *, system_prompt: str, user_prompt: str, max_tokens: int,
    deep: bool = False, temperature: float = 0.1, timeout_s: float = 120.0,
    workers: int = 1, workers_fn: Any = None, response_format: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute one OpenAI-compatible chat completion and self-calibrate EMA speed."""
    if profile.state != "ONLINE_READY":
        raise RuntimeError(f"Backend {profile.backend} is {profile.state} ({profile.error or 'not loaded'}).")

    body: dict[str, Any] = {
        "model": profile.model_id,
        "messages": [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
        "max_tokens": int(max_tokens), "temperature": float(temperature), "stream": False,
    }
    if profile.is_thinking_model and profile.reasoning_off_value:
        body["reasoning_effort"] = "high" if deep else profile.reasoning_off_value
    if response_format is not None:
        body["response_format"] = response_format

    t0 = time.perf_counter()
    raw: dict[str, Any] = {}
    for _ in range(4):
        try:
            raw = http_json(f"{profile.api_url}/chat/completions", payload=body, timeout_s=timeout_s)
            break
        except RuntimeError as exc:
            err_s = str(exc)
            if "HTTP 400" not in err_s:
                raise
            err_low = err_s.lower()
            if "response_format" in body and ("response_format" in err_low or "schema" in err_low or "grammar" in err_low or ("reasoning_effort" not in err_low and ("reasoning_effort" not in body or deep))):
                body.pop("response_format", None)
            elif "reasoning_effort" in body:
                if body.get("reasoning_effort") == "none" and "invalid" in err_low and "low" in err_low:
                    body["reasoning_effort"] = "low"
                else:
                    body.pop("reasoning_effort", None)
            else:
                raise
    elapsed_s = round(time.perf_counter() - t0, 3)

    choices = raw.get("choices") or []
    msg = (choices[0].get("message") or {}) if choices else {}
    content = str(msg.get("content") or "")
    reasoning = str(msg.get("reasoning_content") or msg.get("reasoning") or "")
    finish_reason = str((choices[0].get("finish_reason") if choices else None) or "unknown")
    usage = raw.get("usage") or {}
    r_tok = int(((usage.get("completion_tokens_details") or {}).get("reasoning_tokens")) or 0)
    saw_think = (
        bool(reasoning)
        or ("<think>" in content)
        or ("<|thought|>" in content)
        or ("<|channel|>analysis<|message|>" in content)
        or r_tok > 0
    )
    if "<think>" in content or "<|thought|>" in content or "<|channel|>analysis<|message|>" in content:
        content = _THINK_BLOCK_RE.sub("", content).strip()

    p_tok, c_tok = int(usage.get("prompt_tokens") or 0), int(usage.get("completion_tokens") or 0)
    obs_pp_direct, obs_tg_direct = _bp_extract_timings(raw, p_tok)
    sent_bytes = len((system_prompt + user_prompt).encode("utf-8", errors="ignore"))
    lower_bound = max(0, int(sent_bytes / 4.2))
    ctx_trunc = bool(lower_bound >= 2048 and p_tok > 0 and p_tok < int(lower_bound * 0.60))
    if p_tok >= 500 and sent_bytes > 0 and not ctx_trunc:
        obs_bpt = max(2.2, min(4.5, sent_bytes / p_tok))
        profile.bytes_per_token = round(0.75 * profile.bytes_per_token + 0.25 * obs_bpt, 2)
    if p_tok > 0 and c_tok > 0 and not ctx_trunc:
        eff_workers = max(int(workers), int(workers_fn() if callable(workers_fn) else 1))
        update_profile_ema(
            profile, prompt_tokens=p_tok, completion_tokens=c_tok, elapsed_s=elapsed_s,
            saw_thinking=saw_think, workers=eff_workers, deep=deep, obs_pp_direct=obs_pp_direct, obs_tg_direct=obs_tg_direct,
        )

    return {
        "content": content.strip(), "finish_reason": finish_reason, "prompt_tokens": p_tok,
        "completion_tokens": c_tok, "elapsed_s": elapsed_s, "saw_thinking": saw_think,
        "context_truncated_by_server": ctx_trunc,
        "obs_pp_direct": obs_pp_direct if (obs_pp_direct and obs_pp_direct > 0) else None, "obs_tg_direct": obs_tg_direct,
    }


def _build_prefill_probe_text(target_tokens: int) -> str:
    """Build a unique-salted (~3.0 B/tok) code block immune to backend KV prefix-cache reuse."""
    salt = uuid.uuid4().hex[:8]
    lines = [f"# cal_salt={salt}\n"]
    tot = len(lines[0])
    target_bytes = int(max(1024, target_tokens) * 2.95)
    idx = 1
    while tot < target_bytes:
        ln = f"def probe_step_{idx:04d}(val: int, tag: str = '{salt}') -> int: return val + {idx}\n"
        lines.append(ln)
        tot += len(ln)
        idx += 1
    return "".join(lines)


def calibrate_profile(profile: ModelProfile) -> dict[str, Any]:
    """2-phase micro-calibration: (1) decode probe -> exact tg_tok_s, (2) salted prefill probe -> exact pp_tok_s + bpt."""
    if profile.state != "ONLINE_READY":
        return {"ok": False, "error": f"Backend is {profile.state}", "profile": asdict(profile)}
    prev_regime = profile.vram_regime
    seeds = TIER_SEED_DEFAULTS.get(profile.tier, TIER_SEED_DEFAULTS["M"])
    profile.pp_tok_s, profile.tg_tok_s, profile.samples = float(seeds["pp_tok_s"]), float(seeds["tg_tok_s"]), 0
    profile.safe_chunk_tokens, profile.timeout_ceiling, profile.timeout_ceiling_at = 0, 0, 0.0
    profile.fast_streak, profile.effective_slots, profile.slot_stepdown_at = 0, profile.max_slots, 0.0
    profile.vram_regime = prev_regime

    in_budget, _ = _std_chunk_bounds(profile)
    probe_tok = min(4096, max(1024, in_budget // 3))
    pf_elapsed_s, pf_prompt_tok, pf_comp_tok, pf_obs_pp_dir, pf_error, pf_measured, pf_truncated = 0.0, 0, 0, None, None, False, False
    # Phase 1: Salted prefill probe first -> immediately ramps GPU clocks before measuring decode!
    try:
        res_pf = chat_completion(profile, system_prompt="Reply with OK only.", user_prompt=f"{_build_prefill_probe_text(probe_tok)}\nReply with OK.", max_tokens=8, deep=False, temperature=0.0, timeout_s=60.0)
        pf_elapsed_s, pf_prompt_tok, pf_comp_tok = float(res_pf.get("elapsed_s") or 0.0), int(res_pf.get("prompt_tokens") or 0), int(res_pf.get("completion_tokens") or 0)
        pf_truncated, pf_obs_pp_dir = bool(res_pf.get("context_truncated_by_server")), res_pf.get("obs_pp_direct")
    except (RuntimeError, ValueError, OSError) as exc:
        pf_error = str(exc)[:200]

    # Phase 2: Warm-clock decode probe (reset samples=0 so 2-token prefill reply never dilutes exact tg_tok_s)
    profile.samples = 0
    res_dec = chat_completion(profile, system_prompt="Reply concisely with a JSON list of integers and nothing else.", user_prompt="Output integers 1 through 50 as a compact JSON array with all 50 integers and no ellipsis.", max_tokens=192, deep=False, timeout_s=30.0)

    if not pf_error and not pf_truncated and pf_prompt_tok >= 500 and pf_elapsed_s > 0.05:
        if isinstance(pf_obs_pp_dir, (int, float)) and pf_obs_pp_dir > 0:
            measured_pp = float(pf_obs_pp_dir)
        else:
            measured_pp = pf_prompt_tok / max(0.05, pf_elapsed_s - (pf_comp_tok / max(5.0, profile.tg_tok_s)))
        profile.pp_tok_s, profile.samples, pf_measured = round(max(50.0, min(12000.0, measured_pp)), 1), max(profile.samples, DEGRADED_MIN_SAMPLES), True

    tg_floor, pp_floor = _degraded_floors()
    if pf_error or profile.tg_tok_s < tg_floor or (pf_measured and profile.pp_tok_s < pp_floor):
        profile.vram_regime, profile.effective_slots, profile.samples = "degraded_offload", 1, max(profile.samples, DEGRADED_MIN_SAMPLES)
    elif pf_measured:
        evaluate_vram_regime(profile, all_cached=_load_cached_profiles())
    elif not pf_truncated and profile.tg_tok_s >= (tg_floor + 3.0) and profile.pp_tok_s >= (pp_floor + 50.0):
        profile.vram_regime, profile.effective_slots = "full_vram", profile.max_slots
    else:
        profile.vram_regime = prev_regime
        if prev_regime == "degraded_offload":
            profile.effective_slots = 1
    _persist_profile(profile)

    return {
        "ok": True, "elapsed_s": round(float(res_dec["elapsed_s"]) + pf_elapsed_s, 3),
        "decode_elapsed_s": res_dec["elapsed_s"], "prefill_elapsed_s": pf_elapsed_s,
        "completion_tokens": res_dec["completion_tokens"], "prefill_prompt_tokens": pf_prompt_tok,
        **({"prefill_error": pf_error} if pf_error else {}), "profile": asdict(profile),
    }


def validate_lifecycle_request(action: str, *, profile_name: str = "", user_confirmed: bool = False) -> tuple[list[str] | None, dict[str, Any] | None]:
    """Validate lifecycle action, explicit confirmation, safe profile alias, and user env command."""
    act = (action or "").strip().lower()
    if act not in {"start", "load", "unload", "stop"}:
        return None, {"status": "error", "ok": False, "error": f"Unsupported lifecycle action: {action}"}
    if not user_confirmed:
        return None, {"status": "confirmation_required", "ok": False, "confirmation_required": True, "action": act, "message": f"Lifecycle action '{act}' requires explicit user_confirmed=True."}
    safe_prof = (profile_name or "default").strip()
    if not _PROFILE_NAME_RE.match(safe_prof) or ".." in safe_prof:
        return None, {"status": "error", "ok": False, "error": f"[INVALID_PROFILE] Unsafe profile name: {profile_name!r}"}
    env_key = f"APPRENTICE_CMD_{act.upper()}"
    cmd_env = os.environ.get(env_key, "").strip()
    if not cmd_env:
        return None, {"status": "not_configured", "ok": False, "action": act, "env_var": env_key, "message": f"No lifecycle command configured for '{act}'. Set {env_key} or start/load in llama.cpp/LM Studio/Ollama."}
    try:
        cmd_args = [tok.replace("{profile}", safe_prof) for tok in split_cmd_tokens(cmd_env)]
    except ValueError as exc:
        return None, {"status": "error", "ok": False, "error": f"Invalid lifecycle command syntax for '{act}': {exc}"}
    return (cmd_args, None) if cmd_args else (None, {"status": "error", "ok": False, "error": f"Empty lifecycle command for '{act}'."})


def run_lifecycle_action(action: str, *, profile_name: str = "", user_confirmed: bool = False, prevalidated_argv: list[str] | None = None) -> dict[str, Any]:
    """Optional, user-confirmed lifecycle hook for backends with a configured CLI command."""
    act = (action or "").strip().lower()
    if prevalidated_argv is None:
        cmd_args, err_res = validate_lifecycle_request(act, profile_name=profile_name, user_confirmed=user_confirmed)
        if err_res is not None or not cmd_args:
            return err_res or {"status": "error", "ok": False, "error": f"Invalid lifecycle request for '{act}'."}
    else:
        cmd_args = list(prevalidated_argv)
    try:
        proc = subprocess.run(cmd_args, cwd=safe_subprocess_cwd(), capture_output=True, text=True, timeout=60, check=False, **subprocess_isolation_kwargs())
    except (subprocess.TimeoutExpired, OSError) as exc:
        return {"status": "error", "ok": False, "action": act, "error": redact_secrets(f"Lifecycle command '{act}' failed: {exc}")}
    ok = proc.returncode == 0
    return {"status": "ok" if ok else "error", "ok": ok, "action": act, "returncode": proc.returncode, "stdout": redact_secrets(proc.stdout.strip())[-600:], "stderr": redact_secrets(proc.stderr.strip())[-600:]}
