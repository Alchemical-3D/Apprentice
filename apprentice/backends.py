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

import json
import os
import re
import shlex
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .safety import validate_loopback_url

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
THINKING_HINT_RE = re.compile(r"(?:qwen3|deepseek-r1|\bqwq\b|\br1\b|thinking|reasoner)", re.IGNORECASE)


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

    def cache_key(self) -> str:
        return f"{self.backend}|{self.model_id}|{self.context_length}"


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


def http_json(
    url: str,
    payload: dict[str, Any] | None = None,
    *,
    timeout_s: float = 5.0,
) -> dict[str, Any]:
    """Perform a loopback-only HTTP GET or POST returning parsed JSON."""
    validate_loopback_url(url)
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Accept": "application/json"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data is not None else "GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return json.loads(raw) if raw.strip() else {}
    except urllib.error.HTTPError as exc:
        body = ""
        try:
            body = exc.read().decode("utf-8", errors="replace")[:400]
        except Exception:
            pass
        finally:
            try:
                exc.close()
            except Exception:
                pass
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

    # Tight context or compact dense models -> Tier S (focus on high-ROI lightwork)
    if ctx <= 12288:
        return "S"
    if total_b is not None and total_b <= 9.0 and not is_moe:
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
    b = (backend or "").strip().lower()
    if b and b != "auto":
        return b
    env_b = os.environ.get("APPRENTICE_BACKEND", "").strip().lower()
    if env_b and env_b != "auto":
        return env_b
    port = urllib.parse.urlparse(api_url).port
    if port == 11434:
        return "ollama"
    if port == 8080:
        return "llamacpp"
    if port == 1234:
        return "lmstudio"
    return "openai_compat"


def _probe_single_endpoint(
    backend: str,
    api_url: str,
    preferred_model: str | None,
    timeout_s: float,
) -> dict[str, Any]:
    """Probe one loopback backend for loaded models and live context_length."""
    v1_url = validate_loopback_url(api_url)
    if not v1_url.endswith("/v1"):
        v1_url = f"{v1_url}/v1"
    root = _root_url(v1_url)
    loaded: list[tuple[str, int | None]] = []

    if backend in {"lmstudio", "openai_compat"}:
        try:
            data = http_json(f"{root}/api/v0/models", timeout_s=timeout_s)
            for row in data.get("data") or []:
                if isinstance(row, dict) and str(row.get("state") or "").lower() == "loaded":
                    mid = str(row.get("id") or "")
                    ctx = row.get("loaded_context_length") or row.get("max_context_length")
                    if mid:
                        loaded.append((mid, int(ctx) if ctx else None))
            return {"reachable": True, "loaded": loaded, "api_url": v1_url, "error": None}
        except RuntimeError as exc:
            if "HTTP 404" not in str(exc) and backend == "lmstudio":
                return {"reachable": False, "loaded": [], "api_url": v1_url, "error": str(exc)}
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
            return {"reachable": True, "loaded": loaded, "api_url": v1_url, "error": None}
        except RuntimeError as exc:
            return {"reachable": False, "loaded": [], "api_url": v1_url, "error": str(exc)}

    # llama.cpp (/props optional ctx) + generic /v1/models
    default_ctx: int | None = None
    if backend == "llamacpp":
        try:
            props = http_json(f"{root}/props", timeout_s=timeout_s)
            dgs = props.get("default_generation_settings") or {}
            if isinstance(dgs, dict) and dgs.get("n_ctx"):
                default_ctx = int(dgs["n_ctx"])
        except RuntimeError:
            pass

    try:
        data = http_json(f"{v1_url}/models", timeout_s=timeout_s)
        for row in data.get("data") or []:
            if isinstance(row, dict) and row.get("id"):
                mid = str(row["id"])
                ctx = row.get("loaded_context_length") or row.get("context_length") or default_ctx
                loaded.append((mid, int(ctx) if ctx else None))
        return {"reachable": True, "loaded": loaded, "api_url": v1_url, "error": None}
    except RuntimeError as exc:
        return {"reachable": False, "loaded": [], "api_url": v1_url, "error": str(exc)}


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
        res = _probe_single_endpoint(cand_b, cand_url, pref_model, timeout_s=timeout_s)
        if res["reachable"]:
            chosen_backend, chosen_url = cand_b, res["api_url"]
            probe_res = res
            break
        last_err = res["error"]

    if probe_res is None:
        checked = ", ".join(f"{b} ({u})" for b, u in candidates)
        err_summary = (
            f"No local inference backend reachable on loopback (checked: {checked})."
            if len(candidates) > 1
            else (last_err or f"Backend {chosen_backend} unreachable at {chosen_url}.")
        )
        return ModelProfile(
            backend=chosen_backend,
            api_url=chosen_url,
            state="OFFLINE",
            model_id=pref_model or "none",
            context_length=env_ctx or 8192,
            tier="S",
            is_thinking_model=False,
            pp_tok_s=TIER_SEED_DEFAULTS["S"]["pp_tok_s"],
            tg_tok_s=TIER_SEED_DEFAULTS["S"]["tg_tok_s"],
            max_slots=1,
            allow_deep=False,
            error=err_summary,
            loaded_models=[],
        )

    loaded: list[tuple[str, int | None]] = probe_res["loaded"]
    loaded_ids = [mid for mid, _ in loaded]
    if not loaded:
        return ModelProfile(
            backend=chosen_backend,
            api_url=chosen_url,
            state="UNLOADED",
            model_id=pref_model or "none",
            context_length=env_ctx or 8192,
            tier="S",
            is_thinking_model=False,
            pp_tok_s=TIER_SEED_DEFAULTS["S"]["pp_tok_s"],
            tg_tok_s=TIER_SEED_DEFAULTS["S"]["tg_tok_s"],
            max_slots=1,
            allow_deep=False,
            loaded_models=[],
        )

    selected_id, selected_ctx = loaded[0]
    if pref_model:
        exact = [row for row in loaded if row[0] == pref_model]
        if exact:
            selected_id, selected_ctx = exact[0]
        else:
            return ModelProfile(
                backend=chosen_backend,
                api_url=chosen_url,
                state="UNLOADED",
                model_id=pref_model,
                context_length=env_ctx or 8192,
                tier="S",
                is_thinking_model=False,
                pp_tok_s=TIER_SEED_DEFAULTS["S"]["pp_tok_s"],
                tg_tok_s=TIER_SEED_DEFAULTS["S"]["tg_tok_s"],
                max_slots=1,
                allow_deep=False,
                error=f"Preferred model {pref_model!r} not loaded; loaded={loaded_ids}",
                loaded_models=loaded_ids,
            )

    live_ctx = int(selected_ctx or env_ctx or 8192)
    tier = classify_capability_tier(selected_id, live_ctx)
    seeds = TIER_SEED_DEFAULTS[tier]
    is_think = bool(THINKING_HINT_RE.search(selected_id))

    prof = ModelProfile(
        backend=chosen_backend,
        api_url=chosen_url,
        state="ONLINE_READY",
        model_id=selected_id,
        context_length=live_ctx,
        tier=tier,
        is_thinking_model=is_think,
        pp_tok_s=float(seeds["pp_tok_s"]),
        tg_tok_s=float(seeds["tg_tok_s"]),
        max_slots=int(seeds["max_slots"]),
        allow_deep=bool(seeds["allow_deep"]),
        loaded_models=loaded_ids,
    )

    # Apply learned EMA calibration if cached for this exact (backend, model, ctx)
    cached = _load_cached_profiles().get(prof.cache_key())
    if isinstance(cached, dict):
        prof.pp_tok_s = float(cached.get("pp_tok_s") or prof.pp_tok_s)
        prof.tg_tok_s = float(cached.get("tg_tok_s") or prof.tg_tok_s)
        prof.samples = int(cached.get("samples") or 0)
        if "is_thinking_model" in cached:
            prof.is_thinking_model = bool(cached["is_thinking_model"])
    return prof


def update_profile_ema(
    profile: ModelProfile,
    *,
    prompt_tokens: int,
    completion_tokens: int,
    elapsed_s: float,
    saw_thinking: bool = False,
) -> ModelProfile:
    """Continuously self-calibrate tg_tok_s (and thinking flag) via rolling EMA."""
    if elapsed_s <= 0.1 or completion_tokens < 16:
        return profile
    # Approximate decode rate after subtracting estimated prefill time
    est_prefill = max(0.0, prompt_tokens / max(50.0, profile.pp_tok_s))
    decode_s = max(0.15, elapsed_s - min(est_prefill, elapsed_s * 0.65))
    obs_tg = max(2.0, min(500.0, completion_tokens / decode_s))

    alpha = 0.35 if profile.samples > 0 else 0.70
    profile.tg_tok_s = round((1.0 - alpha) * profile.tg_tok_s + alpha * obs_tg, 2)
    profile.samples += 1
    if saw_thinking:
        profile.is_thinking_model = True

    all_cached = _load_cached_profiles()
    all_cached[profile.cache_key()] = {
        "backend": profile.backend,
        "model_id": profile.model_id,
        "context_length": profile.context_length,
        "tier": profile.tier,
        "pp_tok_s": profile.pp_tok_s,
        "tg_tok_s": profile.tg_tok_s,
        "is_thinking_model": profile.is_thinking_model,
        "samples": profile.samples,
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    _save_cached_profiles(all_cached)
    return profile


def chat_completion(
    profile: ModelProfile,
    *,
    system_prompt: str,
    user_prompt: str,
    max_tokens: int,
    deep: bool = False,
    temperature: float = 0.1,
    timeout_s: float = 120.0,
) -> dict[str, Any]:
    """Execute one OpenAI-compatible chat completion and self-calibrate EMA speed."""
    if profile.state != "ONLINE_READY":
        raise RuntimeError(f"Backend {profile.backend} is {profile.state} ({profile.error or 'not loaded'}).")

    body: dict[str, Any] = {
        "model": profile.model_id,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "max_tokens": int(max_tokens),
        "temperature": float(temperature),
        "stream": False,
    }
    if profile.is_thinking_model:
        body["reasoning_effort"] = "high" if deep else "none"

    t0 = time.perf_counter()
    try:
        raw = http_json(f"{profile.api_url}/chat/completions", payload=body, timeout_s=timeout_s)
    except RuntimeError as exc:
        # Gracefully retry once without reasoning_effort if a backend rejects the field
        if "HTTP 400" in str(exc) and "reasoning_effort" in body:
            body.pop("reasoning_effort", None)
            raw = http_json(f"{profile.api_url}/chat/completions", payload=body, timeout_s=timeout_s)
        else:
            raise
    elapsed_s = round(time.perf_counter() - t0, 3)

    choices = raw.get("choices") or []
    msg = (choices[0].get("message") or {}) if choices else {}
    content = str(msg.get("content") or "")
    reasoning = str(msg.get("reasoning_content") or "")
    finish_reason = str((choices[0].get("finish_reason") if choices else None) or "unknown")
    saw_think = bool(reasoning) or ("<think>" in content)

    # Strip <think>...</think> wrappers if a server leaks them into content
    if "<think>" in content and "</think>" in content:
        content = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()

    usage = raw.get("usage") or {}
    p_tok = int(usage.get("prompt_tokens") or 0)
    c_tok = int(usage.get("completion_tokens") or 0)
    if p_tok > 0 and c_tok > 0:
        update_profile_ema(
            profile,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            elapsed_s=elapsed_s,
            saw_thinking=saw_think,
        )

    return {
        "content": content.strip(),
        "finish_reason": finish_reason,
        "prompt_tokens": p_tok,
        "completion_tokens": c_tok,
        "elapsed_s": elapsed_s,
        "saw_thinking": saw_think,
    }


def calibrate_profile(profile: ModelProfile) -> dict[str, Any]:
    """Run a tiny 1-shot micro-probe to measure real decode speed & thinking behavior."""
    if profile.state != "ONLINE_READY":
        return {"ok": False, "error": f"Backend is {profile.state}", "profile": asdict(profile)}
    res = chat_completion(
        profile,
        system_prompt="Reply concisely with a JSON list of 20 integers.",
        user_prompt="Output [1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20].",
        max_tokens=96,
        deep=False,
        timeout_s=30.0,
    )
    return {
        "ok": True,
        "elapsed_s": res["elapsed_s"],
        "completion_tokens": res["completion_tokens"],
        "profile": asdict(profile),
    }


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
    cmd_args = shlex.split(cmd_env.replace("{profile}", profile_name or "default"))
    if not cmd_args:
        return {"ok": False, "error": f"Empty lifecycle command for '{act}'."}
    proc = subprocess.run(cmd_args, capture_output=True, text=True, timeout=60, check=False)
    return {
        "ok": proc.returncode == 0,
        "returncode": proc.returncode,
        "stdout": proc.stdout.strip()[-600:],
        "stderr": proc.stderr.strip()[-600:],
    }
