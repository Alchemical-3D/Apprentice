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
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .safety import SafetyFirewallError, env_int, validate_loopback_url

DEFAULT_ENDPOINTS: tuple[tuple[str, str], ...] = (
    ("lmstudio", "http://127.0.0.1:1234/v1"),
    ("ollama", "http://127.0.0.1:11434/v1"),
    ("llamacpp", "http://127.0.0.1:8080/v1"),
)

# Contained-VRAM-aligned seed speeds before EMA/calibration arrives (tok/s);
# slow CPU-offloaded MoEs snap down on Call #1 via asymmetric downward regime-shift EMA.
TIER_SEED_DEFAULTS: dict[str, dict[str, Any]] = {
    "S": {"pp_tok_s": 1000.0, "tg_tok_s": 55.0, "max_slots": 1, "allow_deep": False},
    "M": {"pp_tok_s": 1600.0, "tg_tok_s": 55.0, "max_slots": 2, "allow_deep": True},
    "L": {"pp_tok_s": 1400.0, "tg_tok_s": 45.0, "max_slots": 3, "allow_deep": True},
}

PARAM_SIZE_RE = re.compile(r"(?:^|[-_/:@])(e)?(\d+(?:\.\d+)?)b(?=$|[-_/:@.]|[-_]a\d)", re.IGNORECASE)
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
    kv_is_unified: bool = True
    model_size_bytes: int = 0
    recent_obs: list[list[float]] | None = None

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
        tmp.replace(path)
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


def parse_param_billions(
    model_id: str, *, params_string: str | None = None, is_moe_hint: bool | None = None,
) -> tuple[float | None, bool]:
    """Extract parameter size in billions and MoE flag (authoritative metadata first, regex fallback)."""
    for src in (params_string or "", model_id or ""):
        m = PARAM_SIZE_RE.search(src)
        if m:
            eff_tag = bool(m.group(1))
            total_b = float(m.group(2))
            is_moe = (
                bool(is_moe_hint)
                if is_moe_hint is not None
                else (not eff_tag and (bool(ACTIVE_MOE_RE.search(src)) or bool(ACTIVE_MOE_RE.search(model_id or "")) or ("moe" in (model_id or "").lower())))
            )
            return total_b, is_moe
    is_moe = bool(is_moe_hint) if is_moe_hint is not None else (bool(ACTIVE_MOE_RE.search(model_id or "")) or ("moe" in (model_id or "").lower()))
    return None, is_moe


def classify_capability_tier(
    model_id: str, context_length: int, *,
    override: str | None = None, params_string: str | None = None, is_moe_hint: bool | None = None,
) -> str:
    """Classify any local model into portable Tier S (Compact), M (Standard), or L (Heavy)."""
    ov = (override or os.environ.get("APPRENTICE_TIER", "")).strip().upper()
    if ov in {"S", "M", "L"}:
        return ov

    total_b, is_moe = parse_param_billions(model_id, params_string=params_string, is_moe_hint=is_moe_hint)
    ctx = max(2048, int(context_length))

    # Compact VRAM pools (6-8 GB): tight ctx, <=9B dense/edge (incl. e2b/e4b), or unknown <=16k aliases -> Tier S
    if ctx <= 12288 or (total_b is not None and total_b <= 9.0 and not is_moe) or (total_b is None and ctx <= 16384):
        return "S"

    # Heavy VRAM pools (24-32 GB): >=30B dense @ >=49k ctx OR >=24B dense/MoE @ >=65k ctx -> Tier L
    if ctx >= 49152 and total_b is not None and total_b >= 30.0 and not is_moe:
        return "L"
    if ctx >= 65536 and total_b is not None and total_b >= 24.0:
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
        if isinstance(meta.get("kv_on_gpu"), bool):
            segs.append(f"kvgpu={1 if meta['kv_on_gpu'] else 0}")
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
                    p_str = str(row.get("params_string") or "").strip()
                    sz_bytes = int(row["size_bytes"]) if isinstance(row.get("size_bytes"), (int, float)) and row["size_bytes"] > 0 else 0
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
                        m_info: dict[str, Any] = {"kv_is_unified": True}
                        for k, v in (("quantization", q_name), ("params_string", p_str), ("size_bytes", sz_bytes)):
                            if v:
                                m_info[k] = v
                        if isinstance(icfg.get("parallel"), int) and icfg["parallel"] > 0:
                            m_info["server_slots"] = int(icfg["parallel"])
                        if isinstance(icfg.get("offload_kv_cache_to_gpu"), bool):
                            m_info["kv_on_gpu"] = icfg["offload_kv_cache_to_gpu"]
                        if isinstance(icfg.get("num_experts"), int) and icfg["num_experts"] > 1:
                            m_info["is_moe"] = True
                        if has_r is not None:
                            m_info["has_reasoning"] = has_r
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
                        m_info: dict[str, Any] = {"kv_is_unified": False}
                        sz, sv = row.get("size"), row.get("size_vram")
                        if isinstance(sz, (int, float)) and sz > 0:
                            m_info["size_bytes"] = int(sz)
                            if isinstance(sv, (int, float)) and sv >= 0:
                                m_info["vram_pct"] = int(round((100.0 * float(sv) / float(sz)) / 10.0) * 10)
                        det = row.get("details")
                        if isinstance(det, dict):
                            if det.get("quantization_level"):
                                m_info["quantization"] = str(det["quantization_level"])
                            if det.get("parameter_size"):
                                m_info["params_string"] = str(det["parameter_size"])
                        meta_by_id[mid] = m_info
            return {"reachable": True, "loaded": loaded, "meta": meta_by_id, "api_url": v1_url, "error": None}
        except RuntimeError as exc:
            return {"reachable": False, "loaded": [], "meta": {}, "api_url": v1_url, "error": str(exc)}

    # llama.cpp (/props optional ctx + total_slots + kv_unified) + generic /v1/models
    default_ctx: int | None = None
    srv_slots: int | None = None
    kv_unified_prop: bool = True
    if backend in {"llamacpp", "openai_compat"}:
        try:
            props = http_json(f"{root}/props", timeout_s=timeout_s)
            dgs = props.get("default_generation_settings") or {}
            if isinstance(dgs, dict) and dgs.get("n_ctx"):
                default_ctx = int(dgs["n_ctx"])
            if isinstance(props.get("total_slots"), int) and props["total_slots"] > 0:
                srv_slots = int(props["total_slots"])
            if isinstance(props.get("kv_unified"), bool):
                kv_unified_prop = props["kv_unified"]
            elif isinstance(dgs, dict) and isinstance(dgs.get("kv_unified"), bool):
                kv_unified_prop = dgs["kv_unified"]
        except RuntimeError:
            pass

    try:
        data = http_json(f"{v1_url}/models", timeout_s=timeout_s)
        for row in data.get("data") or []:
            if isinstance(row, dict) and row.get("id"):
                mid = str(row["id"])
                ctx = row.get("loaded_context_length") or row.get("context_length") or default_ctx
                loaded.append((mid, int(ctx) if ctx else None))
                m_info_l: dict[str, Any] = {"kv_is_unified": kv_unified_prop}
                if srv_slots:
                    m_info_l["server_slots"] = srv_slots
                meta_by_id[mid] = m_info_l
        return {"reachable": True, "loaded": loaded, "meta": meta_by_id, "api_url": v1_url, "error": None}
    except RuntimeError as exc:
        return {"reachable": False, "loaded": [], "meta": {}, "api_url": v1_url, "error": str(exc)}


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
    sel_meta = (probe_res.get("meta") or {}).get(selected_id) or {}
    tier = classify_capability_tier(
        selected_id, live_ctx,
        params_string=sel_meta.get("params_string"),
        is_moe_hint=sel_meta.get("is_moe") if isinstance(sel_meta.get("is_moe"), bool) else None,
    )
    seeds = TIER_SEED_DEFAULTS[tier]
    kv_unified = bool(sel_meta.get("kv_is_unified", chosen_backend != "ollama"))
    env_slots = env_int("APPRENTICE_SLOTS", 0, minimum=0)
    max_slots = max(1, min(4, env_slots)) if env_slots > 0 else int(seeds["max_slots"])
    srv_slots = sel_meta.get("server_slots")
    if isinstance(srv_slots, int) and srv_slots > 0:
        if tier == "S" and env_slots <= 0:
            max_slots = 1
        elif env_slots <= 0 and srv_slots > max_slots and (not kv_unified or (live_ctx // min(4, srv_slots)) >= 12288):
            max_slots = min(4, srv_slots)
        else:
            max_slots = min(max_slots, srv_slots)
    has_explicit_reasoning = isinstance(sel_meta.get("has_reasoning"), bool)
    is_think = bool(sel_meta["has_reasoning"]) if has_explicit_reasoning else bool(THINKING_HINT_RE.search(selected_id))
    size_bytes = int(sel_meta.get("size_bytes") or 0)

    runtime_sig = _build_runtime_sig(max_slots, sel_meta)
    prof = ModelProfile(
        backend=chosen_backend, api_url=chosen_url, state="ONLINE_READY",
        model_id=selected_id, context_length=live_ctx, tier=tier,
        is_thinking_model=is_think, pp_tok_s=float(seeds["pp_tok_s"]),
        tg_tok_s=float(seeds["tg_tok_s"]), max_slots=max_slots,
        allow_deep=bool(seeds["allow_deep"]), loaded_models=loaded_ids,
        effective_slots=max_slots, runtime_sig=runtime_sig,
        kv_is_unified=kv_unified, model_size_bytes=size_bytes,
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
        prof.safe_chunk_tokens, prof.timeout_ceiling = int(cached.get("safe_chunk_tokens") or 0), int(cached.get("timeout_ceiling") or 0)
        prof.timeout_ceiling_at = float(cached.get("timeout_ceiling_at") or 0.0)
        if prof.timeout_ceiling_at > 0.0 and (time.time() - prof.timeout_ceiling_at) >= 900.0:
            prof.timeout_ceiling, prof.timeout_ceiling_at, prof.safe_chunk_tokens = 0, 0.0, 0
        prof.fast_streak, prof.slot_stepdown_at = int(cached.get("fast_streak") or 0), float(cached.get("slot_stepdown_at") or 0.0)
        if cached.get("effective_slots"):
            prof.effective_slots = max(1, min(prof.max_slots, int(cached["effective_slots"])))
        if isinstance(cached.get("recent_obs"), list):
            prof.recent_obs = [r for r in cached["recent_obs"][-6:] if isinstance(r, list) and len(r) == 3]
    return prof


_PROFILE_CACHE_LOCK = threading.Lock()


def _persist_profile(profile: ModelProfile) -> None:
    with _PROFILE_CACHE_LOCK:
        all_cached = _load_cached_profiles()
        all_cached[profile.cache_key()] = {
            "backend": profile.backend, "model_id": profile.model_id, "context_length": profile.context_length,
            "tier": profile.tier, "runtime_sig": profile.runtime_sig, "bytes_per_token": profile.bytes_per_token,
            "pp_tok_s": profile.pp_tok_s, "tg_tok_s": profile.tg_tok_s, "is_thinking_model": profile.is_thinking_model,
            "samples": profile.samples, "safe_chunk_tokens": profile.safe_chunk_tokens,
            "timeout_ceiling": profile.timeout_ceiling, "timeout_ceiling_at": profile.timeout_ceiling_at,
            "fast_streak": profile.fast_streak, "effective_slots": profile.effective_slots or profile.max_slots,
            "slot_stepdown_at": profile.slot_stepdown_at, "recent_obs": (profile.recent_obs or [])[-6:],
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


def _solve_pp_tg_from_obs(
    obs: list[list[float]], *, cur_p: int, cur_c: int, cur_t: float,
) -> tuple[float, float] | None:
    """Well-conditioned 2x2 solver for P/pp + C/tg = T (rejects decode-dominated catastrophic cancellation)."""
    if cur_c < 16 or cur_t < 0.5:
        return None
    cur_r = cur_p / float(cur_c)
    cands_pp: list[float] = []
    cands_tg: list[float] = []
    for row in obs[-6:]:
        if len(row) != 3:
            continue
        p1, c1, t1 = float(row[0]), float(row[1]), float(row[2])
        if c1 < 16 or t1 < 0.5 or max(p1, cur_p) < 4000 or abs(p1 - cur_p) < 2500:
            continue
        r1 = p1 / c1
        if max(r1, cur_r) / max(1e-6, min(r1, cur_r)) < 2.0:
            continue
        det = p1 * cur_c - cur_p * c1
        num_a = t1 * cur_c - cur_t * c1
        num_b = p1 * cur_t - cur_p * t1
        scale_a = max(1e-9, abs(t1 * cur_c), abs(cur_t * c1))
        scale_b = max(1e-9, abs(p1 * cur_t), abs(cur_p * t1))
        # Condition-number guard: reject pairs with >78% numerator cancellation (noise amplification)
        if (abs(num_a) / scale_a) < 0.22 or (abs(num_b) / scale_b) < 0.22:
            continue
        a, b = num_a / det, num_b / det  # 1/pp, 1/tg
        if a <= 0.0 or b <= 0.0:
            continue
        # At least one sample must have meaningful prefill share (>=25% of wall and >=0.8s)
        pf_hi = max(a * p1 / t1, a * cur_p / cur_t)
        pf_s_hi = max(a * p1, a * cur_p)
        if pf_hi < 0.25 or pf_s_hi < 0.8:
            continue
        pp, tg = 1.0 / a, 1.0 / b
        if 50.0 <= pp <= 12000.0 and 2.0 <= tg <= 500.0:
            cands_pp.append(pp)
            cands_tg.append(tg)
    if not cands_pp:
        return None
    cands_pp.sort()
    cands_tg.sort()
    mid = len(cands_pp) // 2
    return cands_pp[mid], cands_tg[mid]


def update_profile_ema(
    profile: ModelProfile, *, prompt_tokens: int, completion_tokens: int, elapsed_s: float,
    saw_thinking: bool = False, workers: int = 1, deep: bool = False,
    obs_pp_direct: float | None = None, obs_tg_direct: float | None = None, now: float | None = None,
) -> ModelProfile:
    """Self-calibrate tg/pp speed (2-point linear disambiguation + asymmetric slew guard) and prefill-isolated chunk cap."""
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
                prompt_tokens / obs_prefill_s if (prompt_tokens >= 4000 and obs_prefill_s >= 0.8 and est_dec_s < elapsed_s * 0.78) else 0.0
            )
            if raw_pp > profile.pp_tok_s:
                ceil = 12000.0 if (obs_pp_direct and obs_pp_direct > 0) else min(12000.0, max(250.0, profile.pp_tok_s * 2.5))
                profile.pp_tok_s = round(0.70 * profile.pp_tok_s + 0.30 * min(ceil, raw_pp), 1)
        _persist_profile(profile)
        return profile

    # Monotonicity prefix-cache hit detector (runs BEFORE tg/pp updates so cache hits cannot inflate either):
    # if a much larger prompt finishes prefilling faster than a recent smaller prompt, it is a KV prefix-cache hit.
    likely_kv_hit = False
    if not deep and not (obs_pp_direct and obs_pp_direct > 0) and prompt_tokens >= 4000:
        pre_dec_s = completion_tokens / max(5.0, profile.tg_tok_s)
        pre_pf_s = elapsed_s - pre_dec_s
        if pre_pf_s > 0.0 and (prompt_tokens / pre_pf_s) > profile.pp_tok_s * 1.4:
            for row in (profile.recent_obs or [])[-3:]:
                if len(row) != 3:
                    continue
                rp, rc, rt = float(row[0]), float(row[1]), float(row[2])
                if 1000.0 <= rp <= prompt_tokens * 0.75:
                    r_pf = rt - (rc / max(5.0, profile.tg_tok_s))
                    if r_pf >= 1.5 and r_pf >= pre_pf_s * 0.90:
                        likely_kv_hit = True
                        break

    solved = (
        None
        if (deep or likely_kv_hit or (obs_pp_direct and obs_tg_direct))
        else _solve_pp_tg_from_obs(profile.recent_obs or [], cur_p=prompt_tokens, cur_c=completion_tokens, cur_t=elapsed_s)
    )
    tg_regime_shift = False
    if obs_tg_direct and obs_tg_direct > 0:
        obs_tg = max(2.0, min(500.0, float(obs_tg_direct)))
        tg_regime_shift = profile.samples > 0 and (obs_tg >= profile.tg_tok_s * 2.0 or obs_tg <= profile.tg_tok_s * 0.5)
        alpha = 0.35 if profile.samples > 0 else 1.0
        profile.tg_tok_s = round((1.0 - alpha) * profile.tg_tok_s + alpha * obs_tg, 2)
        profile.samples += 1
    elif solved is not None:
        _s_pp, s_tg = solved
        tg_regime_shift = profile.samples > 0 and (s_tg >= profile.tg_tok_s * 2.0 or s_tg <= profile.tg_tok_s * 0.5)
        alpha = 0.65 if profile.samples <= 3 else 0.45
        profile.tg_tok_s = round((1.0 - alpha) * profile.tg_tok_s + alpha * s_tg, 2)
        profile.samples += 1
    elif completion_tokens >= 16 and not likely_kv_hit:
        pp_frac = 0.35 if completion_tokens >= 300 else 0.60
        est_prefill = min(prompt_tokens / max(50.0, profile.pp_tok_s), elapsed_s * pp_frac)
        decode_s = max(0.15, elapsed_s - est_prefill)
        obs_tg = max(2.0, min(500.0, completion_tokens / decode_s))
        # Large prompt with unverified cold pp seed is also prefill-uncertain (prevents tg collapse on slow MoEs!)
        prefill_uncertain = prompt_tokens > 3000 and (profile.samples == 0 or est_prefill >= elapsed_s * pp_frac * 0.98)
        tg_regime_shift = profile.samples > 0 and not prefill_uncertain and (
            obs_tg >= profile.tg_tok_s * 2.0 or obs_tg <= profile.tg_tok_s * 0.5
        )
        if profile.samples == 0:
            alpha = 0.35 if prefill_uncertain else (1.0 if prompt_tokens < 500 else 0.90)
        elif tg_regime_shift:
            alpha = 0.70
        else:
            alpha = 0.25 if prefill_uncertain else 0.35
        profile.tg_tok_s = round((1.0 - alpha) * profile.tg_tok_s + alpha * obs_tg, 2)
        profile.samples += 1

    if not deep and not likely_kv_hit and completion_tokens >= 16 and elapsed_s >= 0.4:
        hist = [] if tg_regime_shift else list(profile.recent_obs or [])
        hist.append([float(prompt_tokens), float(completion_tokens), round(float(elapsed_s), 3)])
        profile.recent_obs = hist[-6:]

    # Prefill-isolated deadband servo (STANDARD only; Decode-Noise Gate holds cap when decode >= 60%)
    if not deep:
        est_dec_s = completion_tokens / max(5.0, profile.tg_tok_s)
        obs_prefill_s = elapsed_s - est_dec_s
        if obs_pp_direct and obs_pp_direct > 0:
            obs_p = max(50.0, min(12000.0, float(obs_pp_direct)))
            p_alpha = 0.85 if profile.samples <= 1 else (0.65 if obs_p < profile.pp_tok_s * 0.55 else 0.35)
            profile.pp_tok_s = round((1.0 - p_alpha) * profile.pp_tok_s + p_alpha * obs_p, 1)
        elif solved is not None and not likely_kv_hit:
            s_pp, _s_tg = solved
            if s_pp < profile.pp_tok_s:
                p_alpha = 0.70 if (s_pp <= profile.pp_tok_s * 0.55 or profile.samples <= 3) else 0.40
                profile.pp_tok_s = round((1.0 - p_alpha) * profile.pp_tok_s + p_alpha * s_pp, 1)
            else:
                obs_pp = min(12000.0, max(250.0, profile.pp_tok_s * 2.5), s_pp)
                profile.pp_tok_s = round(0.65 * profile.pp_tok_s + 0.35 * obs_pp, 1)
        elif obs_prefill_s >= 0.8 and est_dec_s < elapsed_s * 0.78:
            raw_pp = max(50.0, min(12000.0, prompt_tokens / obs_prefill_s))
            if (
                raw_pp < profile.pp_tok_s
                and est_dec_s < elapsed_s * 0.60
                and (prompt_tokens >= 4000 or (prompt_tokens >= 1000 and obs_prefill_s >= 2.0))
            ):
                # Downward shift cannot be a KV-cache illusion, but MUST obey 60% decode-noise gate so slow decode cannot masquerade as slow prefill
                p_alpha = 0.70 if (raw_pp <= profile.pp_tok_s * 0.55 or profile.samples <= 2) else 0.35
                profile.pp_tok_s = round((1.0 - p_alpha) * profile.pp_tok_s + p_alpha * raw_pp, 1)
            elif (
                raw_pp >= profile.pp_tok_s
                and not likely_kv_hit
                and (prompt_tokens >= 6000 or (prompt_tokens >= 4000 and est_dec_s < elapsed_s * 0.60))
            ):
                # Upward shift stays 2.5x slew-guarded against KV prefix-cache spikes
                obs_pp = min(12000.0, max(250.0, profile.pp_tok_s * 2.5), raw_pp)
                profile.pp_tok_s = round(0.70 * profile.pp_tok_s + 0.30 * obs_pp, 1)

        in_budget, default_cap = _std_chunk_bounds(profile)
        is_fast = (elapsed_s < 15.0) or (prompt_tokens >= 1024 and elapsed_s < 25.0 and obs_prefill_s < 15.0)
        if is_fast:
            profile.fast_streak += 1
            if profile.fast_streak >= 5:
                profile.timeout_ceiling, profile.timeout_ceiling_at, profile.fast_streak = 0, 0.0, 0
                if profile.effective_slots > 0 and profile.effective_slots < profile.max_slots:
                    profile.effective_slots += 1
                    if profile.effective_slots >= profile.max_slots:
                        profile.slot_stepdown_at = 0.0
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
    """Staged timeout backoff: compares multi-slot chunks against 2-Law multi-slot cap & steps down slots gradually."""
    ts = now if now is not None else time.time()
    profile.fast_streak = 0
    _in_budget, default_1s = _std_chunk_bounds(profile, workers=1)
    cur_1s = profile.safe_chunk_tokens or default_1s
    eff_w = max(1, int(workers))
    slot_div = (1.0 + 0.5 * (eff_w - 1)) if eff_w > 1 else 1.0

    if eff_w > 1:
        _, default_multi = _std_chunk_bounds(profile, workers=eff_w)
        ref_multi = min(default_multi, int(profile.safe_chunk_tokens / slot_div)) if profile.safe_chunk_tokens > 0 else default_multi
        recent = [t for t in (profile.recent_conc_timeouts or []) if (ts - t) <= 600.0]
        recent.append(ts)
        profile.recent_conc_timeouts = recent
        is_small_contention = prompt_tokens <= int(0.75 * ref_multi)
        if is_small_contention or len(recent) >= 2:
            cur_eff = profile.effective_slots if profile.effective_slots > 0 else profile.max_slots
            profile.effective_slots = max(1, min(profile.max_slots, cur_eff) - 1)
            profile.slot_stepdown_at = ts
            if is_small_contention:
                _persist_profile(profile)
                return profile

    ceil_tok = max(2048, int(prompt_tokens * 0.85))
    profile.timeout_ceiling = min(profile.timeout_ceiling, ceil_tok) if profile.timeout_ceiling > 0 else ceil_tok
    profile.timeout_ceiling_at = ts
    implied_25s = max(2048, int(prompt_tokens * slot_div * (25.0 / max(30.0, elapsed_s))))
    profile.safe_chunk_tokens = max(2048, min(profile.timeout_ceiling, int(cur_1s * 0.50), implied_25s))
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
    stats = raw.get("stats") if isinstance(raw.get("stats"), dict) else {}
    obs_pp_direct = float(timings["prompt_per_second"]) if isinstance(timings.get("prompt_per_second"), (int, float)) and timings["prompt_per_second"] > 0 else None
    obs_tg_direct = float(timings["predicted_per_second"]) if isinstance(timings.get("predicted_per_second"), (int, float)) and timings["predicted_per_second"] > 0 else None
    if obs_tg_direct is None and isinstance(stats.get("tokens_per_second"), (int, float)) and stats["tokens_per_second"] > 0:
        obs_tg_direct = float(stats["tokens_per_second"])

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
        "context_truncated_by_server": ctx_trunc, "obs_pp_direct": obs_pp_direct, "obs_tg_direct": obs_tg_direct,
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
    seeds = TIER_SEED_DEFAULTS.get(profile.tier, TIER_SEED_DEFAULTS["M"])
    profile.pp_tok_s, profile.tg_tok_s, profile.samples = float(seeds["pp_tok_s"]), float(seeds["tg_tok_s"]), 0
    profile.safe_chunk_tokens, profile.timeout_ceiling, profile.timeout_ceiling_at = 0, 0, 0.0
    profile.fast_streak, profile.effective_slots, profile.slot_stepdown_at = 0, profile.max_slots, 0.0
    profile.recent_obs = []

    # Phase 1: Tiny-prompt decode probe -> isolates tg_tok_s with negligible prefill
    res_dec = chat_completion(
        profile,
        system_prompt="Reply concisely with a JSON list of integers and nothing else.",
        user_prompt="Output integers 1 through 50 as a compact JSON array with all 50 integers and no ellipsis.",
        max_tokens=192, deep=False, timeout_s=30.0,
    )

    # Phase 2: Unique-salted prefill probe (max_tokens=8) -> isolates pp_tok_s & bytes_per_token without KV-cache illusion
    in_budget, _ = _std_chunk_bounds(profile)
    probe_tok = min(4096, max(1024, in_budget // 3))
    pf_elapsed_s = 0.0
    pf_prompt_tok = 0
    pf_error: str | None = None
    try:
        res_pf = chat_completion(
            profile,
            system_prompt="Reply with OK only.",
            user_prompt=f"{_build_prefill_probe_text(probe_tok)}\nReply with OK.",
            max_tokens=8, deep=False, temperature=0.0, timeout_s=60.0,
        )
        pf_elapsed_s = float(res_pf.get("elapsed_s") or 0.0)
        pf_prompt_tok = int(res_pf.get("prompt_tokens") or 0)
        pf_comp_tok = int(res_pf.get("completion_tokens") or 0)
        if not res_pf.get("context_truncated_by_server") and pf_prompt_tok >= 500 and pf_elapsed_s > 0.05:
            obs_pp_dir = res_pf.get("obs_pp_direct")
            if isinstance(obs_pp_dir, (int, float)) and obs_pp_dir > 0:
                measured_pp = float(obs_pp_dir)
            else:
                est_dec_s = pf_comp_tok / max(5.0, profile.tg_tok_s)
                pure_pf_s = max(0.05, pf_elapsed_s - est_dec_s)
                measured_pp = pf_prompt_tok / pure_pf_s
            profile.pp_tok_s = round(max(50.0, min(12000.0, measured_pp)), 1)
            _persist_profile(profile)
    except (RuntimeError, ValueError, OSError) as exc:
        pf_error = str(exc)[:200]

    return {
        "ok": True,
        "elapsed_s": round(float(res_dec["elapsed_s"]) + pf_elapsed_s, 3),
        "decode_elapsed_s": res_dec["elapsed_s"],
        "prefill_elapsed_s": pf_elapsed_s,
        "completion_tokens": res_dec["completion_tokens"],
        "prefill_prompt_tokens": pf_prompt_tok,
        **({"prefill_error": pf_error} if pf_error else {}),
        "profile": asdict(profile),
    }


def run_lifecycle_action(
    action: str, *, profile_name: str = "", user_confirmed: bool = False,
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
