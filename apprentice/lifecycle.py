"""User-confirmed local inference backend lifecycle commands (`start`/`load`/`unload`/`stop`).

Extracted from `backends.py` so optional user-configured CLI lifecycle hooks stay
decoupled from model discovery, VRAM regime detection, and OpenAI chat execution.
"""
from __future__ import annotations

import os
import re
import subprocess
from typing import Any

from ._fs_io import resolve_cache_dir
from ._proc_utils import safe_subprocess_cwd, split_cmd_tokens, subprocess_isolation_kwargs
from ._text_safety import redact_extended_secrets
from .hook_cache import invalidate_backend_probe_cache

PROFILE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,63}$")


def validate_lifecycle_request(
    action: str,
    *,
    profile_name: str = "",
    user_confirmed: bool = False,
    split_fn: Any = None,
) -> tuple[list[str] | None, dict[str, Any] | None]:
    """Validate lifecycle action, explicit confirmation, safe profile alias, and user env command."""
    act = (action or "").strip().lower()
    if act not in {"start", "load", "unload", "stop"}:
        return None, {"status": "error", "ok": False, "error": f"Unsupported lifecycle action: {action}"}
    if not user_confirmed:
        return None, {
            "status": "confirmation_required", "ok": False, "confirmation_required": True, "action": act,
            "message": f"Lifecycle action '{act}' requires explicit user_confirmed=True.",
        }
    safe_prof = (profile_name or "default").strip()
    if not PROFILE_NAME_RE.match(safe_prof) or ".." in safe_prof:
        return None, {"status": "error", "ok": False, "error": f"[INVALID_PROFILE] Unsafe profile name: {profile_name!r}"}
    env_key = f"APPRENTICE_CMD_{act.upper()}"
    cmd_env = os.environ.get(env_key, "").strip()
    if not cmd_env:
        return None, {
            "status": "not_configured", "ok": False, "action": act, "env_var": env_key,
            "message": f"No lifecycle command configured for '{act}'. Set {env_key} or start/load in llama.cpp/LM Studio/Ollama.",
        }
    splitter = split_fn or split_cmd_tokens
    try:
        cmd_args = [tok.replace("{profile}", safe_prof) for tok in splitter(cmd_env)]
    except ValueError as exc:
        return None, {"status": "error", "ok": False, "error": redact_extended_secrets(f"Invalid lifecycle command syntax for '{act}': {exc}")}
    return (cmd_args, None) if cmd_args else (None, {"status": "error", "ok": False, "error": f"Empty lifecycle command for '{act}'."})


def run_lifecycle_action(
    action: str,
    *,
    profile_name: str = "",
    user_confirmed: bool = False,
    prevalidated_argv: list[str] | None = None,
    split_fn: Any = None,
) -> dict[str, Any]:
    """Optional, user-confirmed lifecycle hook for backends with a configured CLI command."""
    act = (action or "").strip().lower()
    if prevalidated_argv is None:
        cmd_args, err_res = validate_lifecycle_request(
            act, profile_name=profile_name, user_confirmed=user_confirmed, split_fn=split_fn,
        )
        if err_res is not None or not cmd_args:
            return err_res or {"status": "error", "ok": False, "error": f"Invalid lifecycle request for '{act}'."}
    else:
        cmd_args = list(prevalidated_argv)
    try:
        proc = subprocess.run(
            cmd_args, cwd=safe_subprocess_cwd(), capture_output=True, text=True,
            timeout=60, check=False, **subprocess_isolation_kwargs(),
        )
    except (subprocess.TimeoutExpired, OSError) as exc:
        return {"status": "error", "ok": False, "action": act, "error": redact_extended_secrets(f"Lifecycle command '{act}' failed: {exc}")}
    ok = proc.returncode == 0
    if ok:
        invalidate_backend_probe_cache(cache_dir=resolve_cache_dir())
    return {
        "status": "ok" if ok else "error",
        "ok": ok,
        "action": act,
        "returncode": proc.returncode,
        "stdout": redact_extended_secrets(proc.stdout.strip())[-600:],
        "stderr": redact_extended_secrets(proc.stderr.strip())[-600:],
    }
