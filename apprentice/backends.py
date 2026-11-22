"""Multi-backend discovery, EMA speed calibration, and Tier S/M/L governance.

Supports any loopback OpenAI-compatible inference server:
  - LM Studio (`lmstudio`, default :1234, `/api/v0/models` anti-JIT probe)
  - Ollama (`ollama`, default :11434, `/api/ps` + `/api/tags`)
  - llama.cpp (`llamacpp`, default :8080, `/props` + `/v1/models`)
  - Generic OpenAI-compatible (`openai_compat`, `/v1/models`)

Zero hardcoded model names, zero hardcoded GPU driver paths, and zero silent
`cpu-bg` downgrades on compact GPU models.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import platform
import re
import shlex
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .safety import SafetyFirewallError, validate_loopback_url

DEFAULT_ENDPOINTS: tuple[tuple[str, str], ...] = (
    ("lmstudio", "http://127.0.0.1:1234/v1"),
    ("ollama", "http://127.0.0.1:11434/v1"),
    ("llamacpp", "http://127.0.0.1:8080/v1"),
)

# Conservative seed speeds before real EMA observations arrive (tok/s)
TIER_SEED_DEFAULTS: dict[str, dict[str, Any]] = {
    "S": {"pp_tok_s": 350.0, "tg_tok_s": 35.0, "max_slots": 1, "allow_deep": False},
    "M": {"pp_tok_s": 600.0, "tg_tok_s": 35.0, "max_slots": 2, "allow_deep": True},
    "L": {"pp_tok_s": 800.0, "tg_tok_s": 40.0, "max_slots": 3, "allow_deep": True},
}

PARAM_SIZE_RE = re.compile(r"(?:^|[-_/:@])(\d+(?:\.\d+)?)b(?=$|[-_/:@.]|[-_]a\d)", re.IGNORECASE)
ACTIVE_MOE_RE = re.compile(r"-a(\d+(?:\.\d+)?)b(?=$|[-_/:@.])", re.IGNORECASE)
THINKING_HINT_RE = re.compile(
    r"(?:qwen3|gemma-?4|glm-?4\.[567]|nemotron-?3|gpt-?oss|deepseek-r1|\bqwq\b|\br1\b|thinking|reasoner)",
    re.IGNORECASE,
)
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>|<\|thought\|>.*?<\|thought\|>", re.DOTALL)


@dataclass
class ModelProfile:
    """Live discovered and self-calibrated capability profile for a local model."""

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

    def base_cache_key(self) -> str:
        return f"{self.backend}|{self.model_id}|{self.context_length}"

    def cache_key(self) -> str:
        base = self.base_cache_key()
        return f"{base}|{self.runtime_sig}" if self.runtime_sig else base


def get_effective_slots(profile: ModelProfile, *, deep: bool = False, now: float | None = None) -> int:
    """Return active slot count (1 for deep; auto-recovers stepped-down slots after 15 min)."""
    if deep:
        return 1
    ts = now if now is not None else time.time()
    eff = profile.effective_slots if profile.effective_slots > 0 else profile.max_slots
    if eff < profile.max_slots and profile.slot_stepdown_at > 0 and (ts - profile.slot_stepdown_at) >= 900.0:
        profile.effective_slots = profile.max_slots
        profile.slot_stepdown_at = 0.0
        eff = profile.max_slots
    return max(1, min(profile.max_slots, eff))


def resolve_cache_dir() -> Path:
    """Resolve isolated Apprentice cache directory (respecting bench/test overrides)."""
    raw = os.environ.get("APPRENTICE_CACHE_DIR", "").strip()
    base = Path(os.path.expanduser(raw)) if raw else (Path.home() / ".cache" / "apprentice")
    base.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(base, 0o700)
    except OSError:
        pass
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


def _save_cached_profiles(data: dict[str, dict[str, Any]]) -> None:
    p = _profiles_path()
    tmp = p.with_suffix(".tmp")
    try:
        tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        os.chmod(tmp, 0o600)
        tmp.replace(p)
    except OSError:
        pass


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
            return json.loads(raw) if raw.strip() else {}
    except SafetyFirewallError:
        raise
    except urllib.error.HTTPError as exc:
        body = ""
        with contextlib.closing(exc), contextlib.suppress(Exception):
            body = exc.read().decode("utf-8", errors="replace")[:400]
        raise RuntimeError(f"HTTP {exc.code} from {url}: {body}") from exc
    except Exception as exc:
        raise RuntimeError(f"Connection failed to {url}: {exc}") from exc


def parse_param_billions(model_id: str) -> tuple[float | None, bool]:
    """Extract total parameter size in billions and MoE flag from model identifier."""
    m = PARAM_SIZE_RE.search(model_id or "")
    total_b = float(m.group(1)) if m else None
    is_moe = bool(ACTIVE_MOE_RE.search(model_id or "")) or ("moe" in (model_id or "").lower())
    return total_b, is_moe


def classify_capability_tier(
    model_id: str,
    context_length: int,
    *,
    override: str | None = None,
) -> str:
    """Classify any local model into portable Tier S (Compact), M (Standard), or L (Heavy)."""
    ov = (override or os.environ.get("APPRENTICE_TIER", "")).strip().upper()
    if ov in {"S", "M", "L"}:
        return ov

    total_b, is_moe = parse_param_billions(model_id)
    ctx = max(2048, int(context_length))

    # Tight context, compact dense models, or unknown <=16k aliases -> Tier S
    if ctx <= 12288 or (total_b is not None and total_b <= 9.0 and not is_moe) or (total_b is None and ctx <= 16384):
        return "S"

    # Large dense models with big context -> Tier L
    if ctx >= 49152 and total_b is not None and total_b >= 40.0 and not is_moe:
        return "L"
    if ctx >= 65536 and total_b is not None and total_b >= 27.0:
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


def _detect_hw_fingerprint() -> str:
    """Return memoized pure-stdlib hardware fingerprint (node, arch, GPUs/VRAM on Linux)."""
    global _HW_FINGERPRINT_CACHE
    if _HW_FINGERPRINT_CACHE is not None:
        return _HW_FINGERPRINT_CACHE
    parts = [platform.node() or "host", platform.machine() or "arch", str(os.cpu_count() or 1)]
    drm = Path("/sys/class/drm")
    if drm.is_dir():
        gpus: list[str] = []
        for dev in sorted(drm.glob("card[0-9]*/device")):
            try:
                ven = (dev / "vendor").read_text(encoding="utf-8").strip()
                did = (dev / "device").read_text(encoding="utf-8").strip()
                vram_p = dev / "mem_info_vram_total"
                vram_mib = int(vram_p.read_text(encoding="utf-8").strip()) // (1024**2) if vram_p.is_file() else 0
                gpus.append(f"{ven}:{did}:{vram_mib}")
            except (OSError, ValueError):
                continue
        if gpus:
            parts.extend(sorted(set(gpus)))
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
        if isinstance(meta.get("server_slots"), int) and meta["server_slots"] > 0:
            segs.append(f"sslots={meta['server_slots']}")
    return "|".join(segs)


def _probe_single_endpoint(backend: str, api_url: str, timeout_s: float) -> dict[str, Any]:
    """Probe one loopback backend for loaded models, context_length, and runtime facets."""
    v1_url = validate_loopback_url(api_url)
    if not v1_url.endswith("/v1"):
        v1_url = f"{v1_url}/v1"
    root = _root_url(v1_url)
    loaded: list[tuple[str, int | None]] = []
    meta_by_id: dict[str, dict[str, Any]] = {}

    if backend in {"lmstudio", "openai_compat"}:
        # Prefer LM Studio /api/v1/models (exposes exact capabilities.reasoning & loaded config.parallel)
        try:
            v1_data = http_json(f"{root}/api/v1/models", timeout_s=timeout_s)
            if isinstance(v1_data, dict) and isinstance(v1_data.get("models"), list):
                for row in v1_data["models"]:
                    if not isinstance(row, dict) or str(row.get("type") or "llm").lower() != "llm":
                        continue
                    q_obj = row.get("quantization")
                    q_name = str(q_obj.get("name") or "") if isinstance(q_obj, dict) else str(q_obj or "")
                    caps = row.get("capabilities")
                    has_r: bool | None = None
                    if isinstance(caps, dict):
                        rcap = caps.get("reasoning")
                        opts = rcap.get("allowed_options") if isinstance(rcap, dict) else None
                        has_r = any(str(o).lower() not in {"", "off", "none", "false"} for o in opts) if isinstance(opts, list) else bool(rcap)
                    for inst in row.get("loaded_instances") or []:
                        if not isinstance(inst, dict):
                            continue
                        mid = str(inst.get("id") or row.get("key") or "")
                        if not mid:
                            continue
                        icfg = inst.get("config") if isinstance(inst.get("config"), dict) else {}
                        ctx = icfg.get("context_length") or row.get("max_context_length")
                        loaded.append((mid, int(ctx) if ctx else None))
                        m_info: dict[str, Any] = {}
                        if q_name:
                            m_info["quantization"] = q_name
                        if isinstance(icfg.get("parallel"), int) and icfg["parallel"] > 0:
                            m_info["server_slots"] = int(icfg["parallel"])
                        if has_r is not None:
                            m_info["has_reasoning"] = has_r
                        if m_info:
                            meta_by_id[mid] = m_info
                return {"reachable": True, "loaded": loaded, "meta": meta_by_id, "api_url": v1_url, "error": None}
        except RuntimeError as exc:
            if "HTTP 404" not in str(exc) and "HTTP 405" not in str(exc) and backend == "lmstudio":
                return {"reachable": False, "loaded": [], "meta": {}, "api_url": v1_url, "error": str(exc)}

        try:
            data = http_json(f"{root}/api/v0/models", timeout_s=timeout_s)
            for row in data.get("data") or []:
                if isinstance(row, dict) and str(row.get("state") or "").lower() == "loaded":
                    mid = str(row.get("id") or "")
                    ctx = row.get("loaded_context_length") or row.get("max_context_length")
                    if mid:
                        loaded.append((mid, int(ctx) if ctx else None))
                        if row.get("quantization"):
                            meta_by_id[mid] = {"quantization": str(row["quantization"])}
            return {"reachable": True, "loaded": loaded, "meta": meta_by_id, "api_url": v1_url, "error": None}
        except RuntimeError as exc:
            if "HTTP 404" not in str(exc) and backend == "lmstudio":
                return {"reachable": False, "loaded": [], "meta": {}, "api_url": v1_url, "error": str(exc)}
            # Fall through to /v1/models on generic OpenAI servers or older endpoints

    if backend == "ollama":
        try:
            ps = http_json(f"{root}/api/ps", timeout_s=timeout_s)
            for row in ps.get("models") or []:
                if isinstance(row, dict):
                    mid = str(row.get("name") or row.get("model") or "")
                    ctx = row.get("context_length")
                    if mid:
                        loaded.append((mid, int(ctx) if ctx else None))
                        m_info: dict[str, Any] = {}
                        sz, sv = row.get("size"), row.get("size_vram")
                        if isinstance(sz, (int, float)) and sz > 0 and isinstance(sv, (int, float)) and sv >= 0:
                            m_info["vram_pct"] = int(round((100.0 * float(sv) / float(sz)) / 10.0) * 10)
                        det = row.get("details")
                        if isinstance(det, dict) and det.get("quantization_level"):
                            m_info["quantization"] = str(det["quantization_level"])
                        if m_info:
                            meta_by_id[mid] = m_info
            return {"reachable": True, "loaded": loaded, "meta": meta_by_id, "api_url": v1_url, "error": None}
        except RuntimeError as exc:
            return {"reachable": False, "loaded": [], "meta": {}, "api_url": v1_url, "error": str(exc)}

    # llama.cpp (/props optional ctx + total_slots) + generic /v1/models
    default_ctx: int | None = None
    srv_slots: int | None = None
    if backend in {"llamacpp", "openai_compat"}:
        try:
            props = http_json(f"{root}/props", timeout_s=timeout_s)
            dgs = props.get("default_generation_settings") or {}
            if isinstance(dgs, dict) and dgs.get("n_ctx"):
                default_ctx = int(dgs["n_ctx"])
            if isinstance(props.get("total_slots"), int) and props["total_slots"] > 0:
                srv_slots = int(props["total_slots"])
        except RuntimeError:
            pass

    try:
        data = http_json(f"{v1_url}/models", timeout_s=timeout_s)
        for row in data.get("data") or []:
            if isinstance(row, dict) and row.get("id"):
                mid = str(row["id"])
                ctx = row.get("loaded_context_length") or row.get("context_length") or default_ctx
                loaded.append((mid, int(ctx) if ctx else None))
                if srv_slots:
                    meta_by_id[mid] = {"server_slots": srv_slots}
        return {"reachable": True, "loaded": loaded, "meta": meta_by_id, "api_url": v1_url, "error": None}
    except RuntimeError as exc:
        return {"reachable": False, "loaded": [], "meta": {}, "api_url": v1_url, "error": str(exc)}


def discover_backend(
    *,
    api_url: str | None = None,
    backend: str = "auto",
    model_id: str | None = None,
    timeout_s: float = 0.6,
) -> ModelProfile:
    """Auto-discover live loopback backend, loaded model, context length, and Tier S/M/L."""
    env_url = os.environ.get("APPRENTICE_API_URL", "").strip()
    pref_model = (model_id or os.environ.get("APPRENTICE_MODEL", "")).strip() or None
    env_ctx = int(os.environ.get("APPRENTICE_CTX", "0") or "0")

    candidates: list[tuple[str, str]] = []
    if api_url or env_url:
        target_url = validate_loopback_url(api_url or env_url)
        candidates.append((_infer_backend_name(backend, target_url), target_url))
    elif backend and backend.lower() != "auto":
        b_low = backend.lower()
        url_map = dict(DEFAULT_ENDPOINTS)
        candidates.append((b_low, url_map.get(b_low, "http://127.0.0.1:1234/v1")))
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
    tier = classify_capability_tier(selected_id, live_ctx)
    seeds = TIER_SEED_DEFAULTS[tier]
    env_slots = int(os.environ.get("APPRENTICE_SLOTS", "0") or "0")
    max_slots = max(1, min(4, env_slots)) if env_slots > 0 else int(seeds["max_slots"])
    sel_meta = (probe_res.get("meta") or {}).get(selected_id)
    if sel_meta and isinstance(sel_meta.get("server_slots"), int) and sel_meta["server_slots"] > 0:
        max_slots = min(max_slots, int(sel_meta["server_slots"]))
    has_explicit_reasoning = isinstance(sel_meta, dict) and isinstance(sel_meta.get("has_reasoning"), bool)
    is_think = bool(sel_meta["has_reasoning"]) if has_explicit_reasoning else bool(THINKING_HINT_RE.search(selected_id))

    runtime_sig = _build_runtime_sig(max_slots, sel_meta)
    prof = ModelProfile(
        backend=chosen_backend, api_url=chosen_url, state="ONLINE_READY",
        model_id=selected_id, context_length=live_ctx, tier=tier,
        is_thinking_model=is_think, pp_tok_s=float(seeds["pp_tok_s"]),
        tg_tok_s=float(seeds["tg_tok_s"]), max_slots=max_slots,
        allow_deep=bool(seeds["allow_deep"]), loaded_models=loaded_ids,
        effective_slots=max_slots, runtime_sig=runtime_sig,
    )

    all_cached = _load_cached_profiles()
    cached = all_cached.get(prof.cache_key())
    if cached is None:
        legacy = all_cached.get(prof.base_cache_key())
        if isinstance(legacy, dict) and "runtime_sig" not in legacy:
            cached = legacy
    if isinstance(cached, dict):
        prof.pp_tok_s = float(cached.get("pp_tok_s") or prof.pp_tok_s)
        prof.tg_tok_s = float(cached.get("tg_tok_s") or prof.tg_tok_s)
        if isinstance(cached.get("bytes_per_token"), (int, float)) and 2.0 <= float(cached["bytes_per_token"]) <= 5.0:
            prof.bytes_per_token = round(float(cached["bytes_per_token"]), 2)
        prof.samples = int(cached.get("samples") or 0)
        if "is_thinking_model" in cached and not has_explicit_reasoning:
            prof.is_thinking_model = bool(prof.is_thinking_model or cached["is_thinking_model"])
        prof.safe_chunk_tokens = int(cached.get("safe_chunk_tokens") or 0)
        prof.timeout_ceiling = int(cached.get("timeout_ceiling") or 0)
        prof.timeout_ceiling_at = float(cached.get("timeout_ceiling_at") or 0.0)
        if prof.timeout_ceiling_at > 0.0 and (time.time() - prof.timeout_ceiling_at) >= 900.0:
            prof.timeout_ceiling, prof.timeout_ceiling_at, prof.safe_chunk_tokens = 0, 0.0, 0
        prof.fast_streak = int(cached.get("fast_streak") or 0)
        if cached.get("effective_slots"):
            prof.effective_slots = max(1, min(prof.max_slots, int(cached["effective_slots"])))
        prof.slot_stepdown_at = float(cached.get("slot_stepdown_at") or 0.0)
    return prof


_PROFILE_CACHE_LOCK = threading.Lock()


def _persist_profile(profile: ModelProfile) -> None:
    with _PROFILE_CACHE_LOCK:
        all_cached = _load_cached_profiles()
        all_cached[profile.cache_key()] = {
            "backend": profile.backend, "model_id": profile.model_id,
            "context_length": profile.context_length, "tier": profile.tier,
            "runtime_sig": profile.runtime_sig,
            "bytes_per_token": profile.bytes_per_token,
            "pp_tok_s": profile.pp_tok_s, "tg_tok_s": profile.tg_tok_s,
            "is_thinking_model": profile.is_thinking_model, "samples": profile.samples,
            "safe_chunk_tokens": profile.safe_chunk_tokens, "timeout_ceiling": profile.timeout_ceiling,
            "timeout_ceiling_at": profile.timeout_ceiling_at, "fast_streak": profile.fast_streak,
            "effective_slots": profile.effective_slots or profile.max_slots,
            "slot_stepdown_at": profile.slot_stepdown_at,
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        _save_cached_profiles(all_cached)


def _std_chunk_bounds(profile: ModelProfile) -> tuple[int, int]:
    """Compute standard-mode (input_budget, default_chunk_cap) from live context and prefill speed."""
    live_ctx = max(2048, profile.context_length)
    max_out = min(2048, max(512 if live_ctx < 8192 else 1024, int(live_ctx * 0.18)))
    in_budget = max(1024, live_ctx - max_out - max(512, int(live_ctx * 0.10)) - 320)
    default_cap = in_budget if live_ctx <= 16384 else min(in_budget, max(2048, int(profile.pp_tok_s * 20)))
    return in_budget, default_cap


def update_profile_ema(
    profile: ModelProfile, *, prompt_tokens: int, completion_tokens: int, elapsed_s: float,
    saw_thinking: bool = False, workers: int = 1, deep: bool = False,
    obs_pp_direct: float | None = None, obs_tg_direct: float | None = None, now: float | None = None,
) -> ModelProfile:
    """Self-calibrate tg/pp speed and prefill-isolated deadband chunk cap without ping-pong."""
    if elapsed_s <= 0.1:
        return profile
    ts = now if now is not None else time.time()
    if saw_thinking:
        profile.is_thinking_model = True
    if workers > 1:
        # Concurrent prefill is a strict lower bound on single-worker speed (upward-only; never touch tg/cap).
        if not deep:
            est_dec_s = completion_tokens / max(5.0, profile.tg_tok_s)
            obs_prefill_s = elapsed_s - est_dec_s
            raw_pp = float(obs_pp_direct) if (obs_pp_direct and obs_pp_direct > 0) else (
                prompt_tokens / obs_prefill_s if (prompt_tokens >= 6000 and obs_prefill_s >= 1.5 and est_dec_s < elapsed_s * 0.78) else 0.0
            )
            if raw_pp > profile.pp_tok_s:
                ceil = 12000.0 if (obs_pp_direct and obs_pp_direct > 0) else min(12000.0, max(250.0, profile.pp_tok_s * 2.5))
                profile.pp_tok_s = round(0.70 * profile.pp_tok_s + 0.30 * min(ceil, raw_pp), 1)
        _persist_profile(profile)
        return profile

    if obs_tg_direct and obs_tg_direct > 0:
        obs_tg = max(2.0, min(500.0, float(obs_tg_direct)))
        alpha = 0.35 if profile.samples > 0 else 0.70
        profile.tg_tok_s = round((1.0 - alpha) * profile.tg_tok_s + alpha * obs_tg, 2)
        profile.samples += 1
    elif completion_tokens >= 16:
        pp_frac = 0.35 if completion_tokens >= 300 else 0.60
        est_prefill = min(prompt_tokens / max(50.0, profile.pp_tok_s), elapsed_s * pp_frac)
        decode_s = max(0.15, elapsed_s - est_prefill)
        obs_tg = max(2.0, min(500.0, completion_tokens / decode_s))
        prefill_uncertain = prompt_tokens > 3000 and est_prefill >= elapsed_s * pp_frac * 0.98
        regime_shift = profile.samples > 0 and not prefill_uncertain and (
            obs_tg >= profile.tg_tok_s * 2.0 or obs_tg <= profile.tg_tok_s * 0.5
        )
        alpha = 0.70 if (profile.samples == 0 or regime_shift) else (0.25 if prefill_uncertain else 0.35)
        profile.tg_tok_s = round((1.0 - alpha) * profile.tg_tok_s + alpha * obs_tg, 2)
        profile.samples += 1

    # Prefill-isolated deadband servo (STANDARD only; Decode-Noise Gate holds cap when decode >= 60%)
    if not deep:
        est_dec_s = completion_tokens / max(5.0, profile.tg_tok_s)
        obs_prefill_s = elapsed_s - est_dec_s
        if obs_pp_direct and obs_pp_direct > 0:
            profile.pp_tok_s = round(0.70 * profile.pp_tok_s + 0.30 * max(50.0, min(12000.0, float(obs_pp_direct))), 1)
        elif prompt_tokens >= 6000 and obs_prefill_s >= 1.5 and est_dec_s < elapsed_s * 0.78:
            obs_pp = max(50.0, min(12000.0, max(250.0, profile.pp_tok_s * 2.5), prompt_tokens / obs_prefill_s))
            profile.pp_tok_s = round(0.70 * profile.pp_tok_s + 0.30 * obs_pp, 1)

        in_budget, default_cap = _std_chunk_bounds(profile)
        is_fast = (elapsed_s < 15.0) or (prompt_tokens >= 1024 and elapsed_s < 25.0 and obs_prefill_s < 15.0)
        if is_fast:
            profile.fast_streak += 1
            if profile.fast_streak >= 5:
                profile.timeout_ceiling, profile.timeout_ceiling_at, profile.fast_streak = 0, 0.0, 0
                if profile.safe_chunk_tokens > 0:
                    bumped = min(in_budget, int(profile.safe_chunk_tokens * 1.25))
                    profile.safe_chunk_tokens = 0 if bumped >= default_cap else bumped
        else:
            profile.fast_streak = 0

        if est_dec_s < elapsed_s * 0.60:
            cur_cap = profile.safe_chunk_tokens or default_cap
            if obs_prefill_s > 22.0:
                implied = int(prompt_tokens * (15.0 / obs_prefill_s))
                profile.safe_chunk_tokens = max(2048, min(in_budget, int(0.70 * cur_cap + 0.30 * implied)))
            elif profile.safe_chunk_tokens > 0 and obs_prefill_s < 10.0 and prompt_tokens >= int(0.50 * cur_cap) and profile.samples >= 1:
                factor = 1.60 if (obs_prefill_s < 8.0 and profile.samples <= 2) else 1.20
                grown = int(cur_cap * factor)
                if profile.timeout_ceiling > 0 and (ts - profile.timeout_ceiling_at) < 900.0:
                    grown = min(grown, profile.timeout_ceiling)
                profile.safe_chunk_tokens = 0 if grown >= default_cap else max(2048, min(in_budget, grown))
    _persist_profile(profile)
    return profile


def record_profile_timeout(
    profile: ModelProfile, *, prompt_tokens: int, elapsed_s: float = 60.0, workers: int = 1, now: float | None = None,
) -> ModelProfile:
    """Staged timeout backoff: preserves --parallel 2 on oversized timeouts; steps down on slot contention."""
    ts = now if now is not None else time.time()
    profile.fast_streak = 0
    _in_budget, default_cap = _std_chunk_bounds(profile)
    cur_cap = profile.safe_chunk_tokens or default_cap

    if workers > 1:
        recent = [t for t in (profile.recent_conc_timeouts or []) if (ts - t) <= 600.0]
        recent.append(ts)
        profile.recent_conc_timeouts = recent
        if prompt_tokens <= int(0.75 * cur_cap) or len(recent) >= 2:
            profile.effective_slots, profile.slot_stepdown_at = 1, ts
            if prompt_tokens <= int(0.75 * cur_cap):
                _persist_profile(profile)
                return profile

    ceil_tok = max(2048, int(prompt_tokens * 0.85))
    profile.timeout_ceiling = min(profile.timeout_ceiling, ceil_tok) if profile.timeout_ceiling > 0 else ceil_tok
    profile.timeout_ceiling_at = ts
    implied_25s = max(2048, int(prompt_tokens * (25.0 / max(30.0, elapsed_s))))
    profile.safe_chunk_tokens = max(2048, min(profile.timeout_ceiling, int(cur_cap * 0.50), implied_25s))
    _persist_profile(profile)
    return profile


def chat_completion(
    profile: ModelProfile, *, system_prompt: str, user_prompt: str, max_tokens: int,
    deep: bool = False, temperature: float = 0.1, timeout_s: float = 120.0,
    workers: int = 1, response_format: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute one OpenAI-compatible chat completion and self-calibrate EMA speed."""
    if profile.state != "ONLINE_READY":
        raise RuntimeError(f"Backend {profile.backend} is {profile.state} ({profile.error or 'not loaded'}).")

    body: dict[str, Any] = {
        "model": profile.model_id,
        "messages": [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
        "max_tokens": int(max_tokens), "temperature": float(temperature), "stream": False,
    }
    if profile.is_thinking_model:
        body["reasoning_effort"] = "high" if deep else "none"
    if response_format is not None and not deep:
        body["response_format"] = response_format

    t0 = time.perf_counter()
    raw: dict[str, Any] = {}
    for _ in range(3):
        try:
            raw = http_json(f"{profile.api_url}/chat/completions", payload=body, timeout_s=timeout_s)
            break
        except RuntimeError as exc:
            err_s = str(exc)
            if "HTTP 400" not in err_s:
                raise
            # Gracefully strip unsupported OpenAI extension fields if a legacy server rejects them
            if "response_format" in body and ("response_format" in err_s or "schema" in err_s or "reasoning_effort" not in body):
                body.pop("response_format", None)
            elif "reasoning_effort" in body:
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
    saw_think = bool(reasoning) or ("<think>" in content) or ("<|thought|>" in content) or r_tok > 0
    if "<think>" in content or "<|thought|>" in content:
        content = _THINK_BLOCK_RE.sub("", content).strip()

    timings = raw.get("timings") if isinstance(raw.get("timings"), dict) else {}
    obs_pp_direct = float(timings["prompt_per_second"]) if isinstance(timings.get("prompt_per_second"), (int, float)) and timings["prompt_per_second"] > 0 else None
    obs_tg_direct = float(timings["predicted_per_second"]) if isinstance(timings.get("predicted_per_second"), (int, float)) and timings["predicted_per_second"] > 0 else None

    p_tok, c_tok = int(usage.get("prompt_tokens") or 0), int(usage.get("completion_tokens") or 0)
    sent_bytes = len((system_prompt + user_prompt).encode("utf-8", errors="ignore"))
    lower_bound = max(0, int(sent_bytes / 4.2))
    ctx_trunc = bool(lower_bound >= 2048 and p_tok > 0 and p_tok < int(lower_bound * 0.60))
    if p_tok >= 500 and sent_bytes > 0 and not ctx_trunc:
        obs_bpt = max(2.2, min(4.5, sent_bytes / p_tok))
        profile.bytes_per_token = round(0.75 * profile.bytes_per_token + 0.25 * obs_bpt, 2)
    if p_tok > 0 and c_tok > 0 and not ctx_trunc:
        update_profile_ema(
            profile, prompt_tokens=p_tok, completion_tokens=c_tok, elapsed_s=elapsed_s,
            saw_thinking=saw_think, workers=workers, deep=deep, obs_pp_direct=obs_pp_direct, obs_tg_direct=obs_tg_direct,
        )

    return {
        "content": content.strip(), "finish_reason": finish_reason, "prompt_tokens": p_tok,
        "completion_tokens": c_tok, "elapsed_s": elapsed_s, "saw_thinking": saw_think,
        "context_truncated_by_server": ctx_trunc,
    }


def calibrate_profile(profile: ModelProfile) -> dict[str, Any]:
    """Run a tiny 1-shot micro-probe to measure real decode speed & reset stale backoff locks."""
    if profile.state != "ONLINE_READY":
        return {"ok": False, "error": f"Backend is {profile.state}", "profile": asdict(profile)}
    seeds = TIER_SEED_DEFAULTS.get(profile.tier, TIER_SEED_DEFAULTS["M"])
    profile.pp_tok_s, profile.tg_tok_s, profile.samples = float(seeds["pp_tok_s"]), float(seeds["tg_tok_s"]), 0
    profile.safe_chunk_tokens, profile.timeout_ceiling, profile.timeout_ceiling_at = 0, 0, 0.0
    profile.effective_slots, profile.slot_stepdown_at = profile.max_slots, 0.0
    res = chat_completion(
        profile,
        system_prompt="Reply concisely with a JSON list of integers and nothing else.",
        user_prompt="Output integers 1 through 50 as a compact JSON array with all 50 integers and no ellipsis.",
        max_tokens=192, deep=False, timeout_s=30.0,
    )
    return {"ok": True, "elapsed_s": res["elapsed_s"], "completion_tokens": res["completion_tokens"], "profile": asdict(profile)}


def run_lifecycle_action(
    action: str,
    *,
    profile_name: str = "",
    user_confirmed: bool = False,
) -> dict[str, Any]:
    """Optional, user-confirmed lifecycle hook for backends with a configured CLI command."""
    act = (action or "").strip().lower()
    if act not in {"start", "load", "unload", "stop"}:
        return {"ok": False, "error": f"Unsupported lifecycle action: {action}"}
    if not user_confirmed:
        return {
            "ok": False,
            "confirmation_required": True,
            "message": f"Lifecycle action '{act}' requires explicit user_confirmed=True.",
        }

    safe_prof = (profile_name or "default").strip()
    if not _PROFILE_NAME_RE.match(safe_prof):
        return {"ok": False, "error": f"[INVALID_PROFILE] Unsafe profile name: {profile_name!r}"}

    # Portable command templates via env (never hardcoded to a single workstation's AppImage)
    cmd_env = os.environ.get(f"APPRENTICE_CMD_{act.upper()}", "").strip()
    if not cmd_env:
        return {
            "ok": False,
            "message": (
                f"No lifecycle command configured for '{act}'. Start/load your local model "
                "in LM Studio, Ollama, or llama.cpp (or set APPRENTICE_CMD_START / APPRENTICE_CMD_LOAD)."
            ),
        }
    try:
        raw_args = shlex.split(cmd_env, posix=(os.name != "nt"))
    except ValueError as exc:
        return {"ok": False, "error": f"Invalid lifecycle command syntax for '{act}': {exc}"}
    cmd_args = [tok.replace("{profile}", safe_prof) for tok in raw_args]
    if not cmd_args:
        return {"ok": False, "error": f"Empty lifecycle command for '{act}'."}
    try:
        proc = subprocess.run(cmd_args, capture_output=True, text=True, timeout=60, check=False)
    except (subprocess.TimeoutExpired, OSError) as exc:
        return {"ok": False, "error": f"Lifecycle command '{act}' failed: {exc}"}
    return {
        "ok": proc.returncode == 0,
        "returncode": proc.returncode,
        "stdout": proc.stdout.strip()[-600:],
        "stderr": proc.stderr.strip()[-600:],
    }
