"""Layer-0 shared environment parsing, subprocess isolation & timeout classification helpers.

Consolidates subprocess isolation, PATH sanitization, scrubbed environments,
POSIX CPU rlimits, and timeout error classification cleanly outside `safety.py` and `grounding.py`.
"""
from __future__ import annotations

import math
import os
import shlex
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from ._fs_io import is_path_within


class BackendTimeoutError(RuntimeError):
    """Raised when a local inference HTTP request times out."""


def is_timeout_error(exc_or_msg: BaseException | str) -> bool:
    """Single-source timeout classifier across HTTP, subprocess, and runtime errors."""
    if isinstance(exc_or_msg, (TimeoutError, BackendTimeoutError, subprocess.TimeoutExpired)):
        return True
    low = str(exc_or_msg or "").lower()
    return "timed out" in low or "timeout" in low


def env_int(name: str, default: int, *, minimum: int | None = None) -> int:
    """Parse integer environment variable safely (never crashes on malformed strings)."""
    raw = (os.environ.get(name) or "").strip()
    try:
        val = int(raw) if raw else default
    except ValueError:
        val = default
    return max(minimum, val) if minimum is not None else val


def env_float(name: str, default: float, *, minimum: float | None = None) -> float:
    """Parse finite float environment variable safely (rejects NaN/Inf/malformed strings)."""
    raw = (os.environ.get(name) or "").strip()
    try:
        val = float(raw) if raw else default
        if not math.isfinite(val):
            val = default
    except ValueError:
        val = default
    return max(minimum, val) if minimum is not None else val


def current_user_tag(*, os_mod: Any = None) -> str:
    """Return a filesystem-safe per-user identifier (POSIX UID or sanitized username)."""
    mod = os_mod if os_mod is not None else os
    if hasattr(mod, "getuid"):
        return str(mod.getuid())
    env = getattr(mod, "environ", {})
    raw = env.get("USERNAME") or env.get("USER") or "user"
    cleaned = "".join(ch for ch in raw if ch.isalnum() or ch in "._-").strip(".")
    return cleaned or "user"


def safe_subprocess_cwd(preferred: Path | None = None) -> str:
    """Return an existing directory for subprocess cwd even if the caller's cwd was unlinked."""
    for cand in (preferred, Path.home(), Path(tempfile.gettempdir())):
        if cand is not None:
            try:
                if cand.is_dir():
                    return str(cand)
            except OSError:
                continue
    return tempfile.gettempdir()


def unquote_nonposix_token(tok: str) -> str:
    """Strip matching outer quotes retained by shlex.split(..., posix=False) on Windows."""
    if len(tok) >= 2 and tok[0] == tok[-1] and tok[0] in {'"', "'"}:
        return tok[1:-1]
    if "=" in tok:
        k, v = tok.split("=", 1)
        if len(v) >= 2 and v[0] == v[-1] and v[0] in {'"', "'"}:
            return f"{k}={v[1:-1]}"
    return tok


def split_cmd_tokens(cmd: str, *, split_fn: Any = None) -> list[str]:
    """Split a command string cross-OS, unquoting Windows non-POSIX tokens safely."""
    use_posix = os.name != "nt"
    splitter = split_fn or shlex.split
    tokens = splitter(cmd, posix=use_posix)
    return tokens if use_posix else [unquote_nonposix_token(t) for t in tokens]


def subprocess_isolation_kwargs() -> dict[str, Any]:
    """Return cross-OS subprocess kwargs that sever inherited MCP STDIO stdin handles."""
    kw: dict[str, Any] = {"stdin": subprocess.DEVNULL, "close_fds": True}
    if os.name == "nt" and hasattr(subprocess, "CREATE_NO_WINDOW"):
        kw["creationflags"] = subprocess.CREATE_NO_WINDOW
    return kw


def sanitize_exec_path(raw_path: str, repo_root: Path | None = None) -> str:
    """Drop empty, relative ('.'), and untrusted repo-local entries from PATH to prevent binary hijacking."""
    repo_res = repo_root.resolve(strict=False) if repo_root is not None else None
    safe_entries: list[str] = []
    for raw_entry in (raw_path or "").split(os.pathsep):
        entry = raw_entry.strip()
        if not entry or entry in {".", "./"}:
            continue
        p = Path(entry)
        if not p.is_absolute():
            continue
        if repo_res is not None and is_path_within(p, repo_res):
            continue
        safe_entries.append(entry)
    return os.pathsep.join(safe_entries) or "/usr/bin:/bin"


def smoke_rlimits(timeout_s: float) -> Any:
    """Return a POSIX preexec_fn applying CPU bounds, or None on Windows."""
    if os.name != "posix":
        return None
    cpu_lim = max(5, int(timeout_s) + 5)

    def _apply() -> None:
        try:
            import resource

            resource.setrlimit(resource.RLIMIT_CPU, (cpu_lim, cpu_lim))
        except (ImportError, OSError, ValueError):
            pass

    return _apply


def build_scrubbed_env(
    repo_root: Path | None,
    *,
    isolated_home: Path | None = None,
    include_cache_dir: bool = True,
) -> dict[str, str]:
    """Build a secret-free minimal subprocess environment for validators, test runners, and smoke sandboxes."""
    tmp = tempfile.gettempdir()
    if isolated_home is not None:
        sd = str(isolated_home)
        env: dict[str, str] = {
            "PATH": sanitize_exec_path(os.environ.get("PATH", "/usr/bin:/bin"), repo_root),
            "HOME": sd,
            "USERPROFILE": sd,
            "TMPDIR": sd,
            "TEMP": sd,
            "TMP": sd,
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        passthrough = ("LANG", "LC_ALL", "SYSTEMROOT", "COMSPEC", "PATHEXT", "WINDIR")
    else:
        env = {
            "PATH": sanitize_exec_path(os.environ.get("PATH", "/usr/bin:/bin"), repo_root),
            "HOME": os.environ.get("HOME", tmp),
            "TMPDIR": os.environ.get("TMPDIR", tmp),
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        passthrough = (
            "LANG", "LC_ALL", "SYSTEMROOT", "COMSPEC", "PATHEXT", "WINDIR",
            "USERPROFILE", "HOMEDRIVE", "HOMEPATH", "TEMP", "TMP", "LOCALAPPDATA", "APPDATA",
            *(("APPRENTICE_CACHE_DIR",) if include_cache_dir else ()),
        )
    for k in passthrough:
        if os.environ.get(k):
            env[k] = os.environ[k]
    if repo_root is not None and repo_root.is_dir():
        env["PYTHONPATH"] = str(repo_root)
        env["APPRENTICE_REPO_ROOT"] = str(repo_root)
    return env
