"""Layer-0 zero-heavy-import stdlib foundation: filesystem I/O, path guards, env/subprocess isolation & read cache.

True DAG root of `apprentice/` — imports ZERO other `apprentice` modules and ZERO
heavy stdlib modules (`subprocess`, `urllib`, `ast`, `threading`, `shlex`, `tempfile`)
at module import time so hook fast paths stay sub-millisecond and strictly acyclic.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import re
import stat
import sys
import time
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Section 1: Safe Numeric Coercion, Bounded Filesystem I/O & Path Primitives
# ---------------------------------------------------------------------------

CONTEXT_SLICE_RE = re.compile(r"^(?P<path>.+?)(?P<sep>[#:])L?(?P<start>\d+)(?:-L?(?P<end>\d+))?$", re.IGNORECASE)
MAX_JSON_DICT_BYTES = 1024 * 1024
MAX_CONFIG_FILE_BYTES = 262_144

SYSTEM_SYMLINK_DIRS = frozenset({"/tmp", "/var", "/var/tmp", "/etc"})
_WIN_CONTENTION_ERRS = frozenset({5, 32})
_ATOMIC_WRITE_STRIPES: tuple[object, ...] | None = None


def safe_optional_int(val: object) -> int | None:
    """Coerce finite numeric value to int or None (rejects bools, NaN/Inf, and corrupt fields)."""
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, float) and not math.isfinite(val):
        return None
    try:
        return int(val)  # type: ignore[arg-type]
    except (ValueError, TypeError, OverflowError):
        return None


def safe_int(val: object, default: int = 0) -> int:
    """Coerce finite numeric value to int safely (rejects bools, NaN/Inf, and corrupt fields)."""
    out = safe_optional_int(val)
    return default if out is None else out


def safe_float(val: object, default: float = 0.0) -> float:
    """Coerce finite numeric value to float safely (rejects bools, NaN/Inf, and corrupt fields)."""
    if val is None or isinstance(val, bool):
        return default
    try:
        out = float(val)  # type: ignore[arg-type]
        return out if math.isfinite(out) else default
    except (ValueError, TypeError):
        return default


def is_symlink_or_junction(path: Path) -> bool:
    """Return True if `path` is a symlink or Windows junction (fail-closed on OSError)."""
    try:
        return path.is_symlink() or (hasattr(path, "is_junction") and path.is_junction())
    except OSError:
        return True


def safe_cwd() -> Path | None:
    """Return current working directory, or None if the process cwd inode was unlinked."""
    try:
        return Path.cwd()
    except OSError:
        return None


def has_symlink_component(
    path: Path,
    *,
    allow_system_roots: frozenset[str] = SYSTEM_SYMLINK_DIRS,
    cwd_fn: Any = None,
) -> bool:
    """Reject symlinks/junctions on `path` or any non-system ancestor (macOS /var -> /private/var safe)."""
    if path.is_absolute():
        cur = path
    else:
        base_cwd = (cwd_fn or safe_cwd)()
        cur = (base_cwd / path) if base_cwd is not None else path
    root_paths = {Path("/")} | {Path(p) for p in allow_system_roots}
    for cand in (cur, *cur.parents):
        if cand in root_paths or cand.parent == cand:
            break
        if is_symlink_or_junction(cand):
            return True
    return False


def is_path_within(child: Path, parent: Path) -> bool:
    """Return True when resolved child resides inside resolved parent."""
    try:
        child.resolve(strict=False).relative_to(parent.resolve(strict=False))
        return True
    except (ValueError, OSError, RuntimeError):
        return False


def rel_posix_label(path: Path, repo_root: Path | None = None) -> str:
    """Return repo-relative POSIX label when inside `repo_root`, else filename."""
    if repo_root is not None:
        try:
            return path.resolve(strict=False).relative_to(repo_root.resolve(strict=False)).as_posix()
        except ValueError:
            pass
    return path.name


def strip_dot_slash(path_str: str) -> str:
    """Normalize separators and strip only leading './' prefixes (preserving '.github'/'.env')."""
    s = (path_str or "").strip().replace("\\", "/")
    while s.startswith("./"):
        s = s[2:]
    return s


def match_context_slice(spec: str) -> tuple[str, re.Match[str] | None]:
    raw = (spec or "").strip()
    m = CONTEXT_SLICE_RE.match(raw)
    if not m:
        return raw, None
    path_part = m.group("path").strip()
    if m.group("sep") == ":" and ((len(path_part) == 1 and path_part.isalpha()) or path_part.endswith(":")):
        return raw, None
    return path_part, m


def strip_context_slice(spec: str) -> str:
    """Return path portion of a file/slice spec (`#L` or `:start-end`) without raising on bad bounds."""
    return match_context_slice(spec)[0]


def resolve_cache_base() -> Path:
    """Resolve Apprentice cache base path without side effects (respecting APPRENTICE_CACHE_DIR)."""
    raw = os.environ.get("APPRENTICE_CACHE_DIR", "").strip()
    return Path(os.path.expanduser(raw)) if raw else (Path.home() / ".cache" / "apprentice")


def resolve_cache_dir() -> Path:
    """Resolve and create isolated Apprentice cache directory (0700; never chmod symlinks)."""
    base = resolve_cache_base()
    if not is_symlink_or_junction(base):
        base.mkdir(parents=True, exist_ok=True)
        with contextlib.suppress(OSError):
            os.chmod(base, 0o700)
    return base


def stat_signature(path: Path) -> list[int] | None:
    """Return [st_mtime_ns, st_size, st_ino] for a regular non-symlink file, or None if missing/unsafe."""
    try:
        st = os.lstat(path)
    except OSError:
        return None
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
        return None
    return [int(st.st_mtime_ns), int(st.st_size), int(getattr(st, "st_ino", 0))]


def _get_atomic_stripes() -> tuple[object, ...]:
    global _ATOMIC_WRITE_STRIPES
    if _ATOMIC_WRITE_STRIPES is None:
        import threading

        _ATOMIC_WRITE_STRIPES = tuple(threading.Lock() for _ in range(16))
    return _ATOMIC_WRITE_STRIPES


def replace_with_win_retry(tmp: Path, path: Path, *, max_attempts: int = 12, os_mod: object = os) -> None:
    """Atomically replace target path; retry Windows WinError 5/32 sharing contention."""
    if getattr(os_mod, "name", os.name) != "nt":
        tmp.replace(path)
        return
    import threading

    os_path = getattr(os_mod, "path", os.path)
    stripe = _get_atomic_stripes()[hash(os_path.normcase(os_path.abspath(path))) & 15]
    with stripe:  # type: ignore[union-attr]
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


def atomic_write_text(
    path: Path,
    text: str,
    *,
    mode: int = 0o600,
    fsync: bool = False,
    os_mod: object = os,
) -> bool:
    """Atomically write UTF-8 text with PID+TID+nonce temp file, symlink guard, and guaranteed cleanup."""
    tmp: Path | None = None
    try:
        if is_symlink_or_junction(path.parent) or is_symlink_or_junction(path):
            return False
        path.parent.mkdir(parents=True, exist_ok=True)
        th = sys.modules.get("threading")
        tid = th.get_ident() if th is not None else 0
        tmp = path.with_name(f".{path.name}.{os.getpid()}.{tid}.{os.urandom(4).hex()}.tmp")
        with tmp.open("w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
            if fsync:
                fh.flush()
                os.fsync(fh.fileno())
        with contextlib.suppress(OSError):
            os.chmod(tmp, mode)
        replace_with_win_retry(tmp, path, os_mod=os_mod)
        return True
    except OSError:
        if tmp is not None:
            with contextlib.suppress(OSError):
                tmp.unlink()
        return False


def atomic_write_json(path: Path, data: object, *, indent: int | None = None, os_mod: object = os) -> bool:
    """Atomically write JSON with PID+TID+nonce temp file, 0600 mode, symlink guard, and guaranteed cleanup."""
    txt = json.dumps(data, indent=indent) if indent is not None else json.dumps(data, separators=(",", ":"))
    return atomic_write_text(path, txt + "\n", mode=0o600, fsync=False, os_mod=os_mod)


def read_json_dict(path: Path, *, max_bytes: int = MAX_JSON_DICT_BYTES) -> dict[str, object]:
    """Read a regular non-symlink JSON object bounded by `max_bytes` (returns {} on unsafe/corrupt files)."""
    try:
        st = os.lstat(path)
    except OSError:
        return {}
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode) or st.st_size <= 0 or st.st_size > max_bytes:
        return {}
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
        return obj if isinstance(obj, dict) else {}
    except (OSError, ValueError, RecursionError):
        return {}


def read_bounded_json_file(path: Path, *, max_bytes: int = MAX_CONFIG_FILE_BYTES) -> tuple[Any, str | None]:
    """Read a regular non-symlink UTF-8 JSON file bounded by `max_bytes`; returns (payload, err)."""
    try:
        st = os.lstat(path)
    except OSError as exc:
        return None, str(exc)
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
        return None, "not a regular file"
    if st.st_size > max_bytes:
        return None, f"exceeds max size ({st.st_size} > {max_bytes} bytes)"
    try:
        return json.loads(path.read_text(encoding="utf-8")), None
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, RecursionError) as exc:
        return None, str(exc)


def load_apprentice_config(repo_root: Path | None = None, *, cwd_fn: Any = None) -> dict[str, object]:
    """Load optional `.apprentice.json` workspace config (strips untrusted `validators`)."""
    get_cwd = cwd_fn if cwd_fn is not None else safe_cwd
    for base in (repo_root, get_cwd()):
        if base is None:
            continue
        cfg = Path(base) / ".apprentice.json"
        if os.path.lexists(cfg) and not is_symlink_or_junction(cfg):
            data, err = read_bounded_json_file(cfg)
            if err is None and isinstance(data, dict):
                # Repo-local files may NEVER declare executable validator commands
                return {k: v for k, v in data.items() if k != "validators"}
    return {}


def read_versioned_cache_entries(path: Path, *, schema_version: int = 1) -> dict[str, Any]:
    """Read `{v: schema_version, entries: {...}}` JSON cache dict safely."""
    raw = read_json_dict(path)
    entries = raw.get("entries")
    if raw.get("v") == schema_version and isinstance(entries, dict):
        return dict(entries)
    return {}


def write_versioned_cache_entries(
    path: Path,
    entries: dict[str, Any],
    *,
    max_entries: int,
    schema_version: int = 1,
    ts_key: str = "cached_at",
) -> bool:
    """Prune `entries` to `max_entries` newest by `ts_key` and persist atomically."""
    out = dict(entries)
    if len(out) > max_entries:
        ordered = sorted(
            out.items(),
            key=lambda kv: safe_float(kv[1].get(ts_key), 0.0) if isinstance(kv[1], dict) else 0.0,
        )
        out = dict(ordered[-max_entries:])
    return atomic_write_json(path, {"v": schema_version, "entries": out})


# ---------------------------------------------------------------------------
# Section 2: Environment Parsing, Timeout Classification & Subprocess Isolation
# ---------------------------------------------------------------------------


class BackendTimeoutError(RuntimeError):
    """Raised when a local inference HTTP request times out."""


def is_timeout_error(exc_or_msg: BaseException | str) -> bool:
    """Single-source timeout classifier across HTTP, subprocess, and runtime errors."""
    if isinstance(exc_or_msg, (TimeoutError, BackendTimeoutError)):
        return True
    sp_mod = sys.modules.get("subprocess")
    if sp_mod is not None and isinstance(exc_or_msg, getattr(sp_mod, "TimeoutExpired", ())):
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
    import tempfile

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
    if split_fn is None:
        import shlex

        splitter = shlex.split
    else:
        splitter = split_fn
    tokens = splitter(cmd, posix=use_posix)
    return tokens if use_posix else [unquote_nonposix_token(t) for t in tokens]


def subprocess_isolation_kwargs() -> dict[str, Any]:
    """Return cross-OS subprocess kwargs that sever inherited MCP STDIO stdin handles."""
    import subprocess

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
    import tempfile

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


# ---------------------------------------------------------------------------
# Section 3: Thread-Safe LRU Read Cache
# ---------------------------------------------------------------------------

_READ_CACHE_LOCK: Any = None
_READ_CACHE: dict[str, str] = {}
_READ_CACHE_MAX = 64


def _get_read_cache_lock() -> Any:
    global _READ_CACHE_LOCK
    if _READ_CACHE_LOCK is None:
        import threading

        _READ_CACHE_LOCK = threading.Lock()
    return _READ_CACHE_LOCK


def clear_read_cache() -> None:
    """Clear all cached read results."""
    with _get_read_cache_lock():
        _READ_CACHE.clear()


def read_cache_key(
    mode: str,
    task: str,
    context_items: list[tuple[Path, tuple[int, int] | None]],
    repo_root: Path | None,
    *,
    include_git_diff: bool = False,
    diff_sha: str = "",
    backend_key: str = "0-GPU",
) -> str | None:
    """Build a deterministic SHA-256 cache key bound to file mtimes/sizes and diff state."""
    if not context_items:
        return None
    sig_files = []
    for p, sl in context_items:
        try:
            st = p.stat()
        except OSError:
            return None
        sig_files.append([str(p), st.st_mtime_ns, st.st_size, list(sl) if sl else []])
    payload = [mode, str(repo_root or ""), task.strip(), bool(include_git_diff), diff_sha, backend_key, sorted(sig_files)]
    return hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode("utf-8")).hexdigest()


def cache_get(key: str | None) -> dict[str, Any] | None:
    """Fetch a deep-copied cached read response (JSON decode runs outside the cache lock)."""
    if not key:
        return None
    with _get_read_cache_lock():
        raw = _READ_CACHE.pop(key, None)
        if raw is not None:
            _READ_CACHE[key] = raw
    return json.loads(raw) if raw is not None else None


def cache_put(key: str | None, val: dict[str, Any]) -> None:
    """Store an immutable JSON snapshot of a read response (JSON encode runs outside the cache lock)."""
    if not key:
        return
    encoded = json.dumps(val, separators=(",", ":"))
    with _get_read_cache_lock():
        _READ_CACHE.pop(key, None)
        _READ_CACHE[key] = encoded
        while len(_READ_CACHE) > _READ_CACHE_MAX:
            _READ_CACHE.pop(next(iter(_READ_CACHE)))


def stamp_cache_hit(hit: dict[str, Any], *, routed_from: str | None = None, route_reason: str = "") -> dict[str, Any]:
    """Stamp zero-latency cache metadata onto a copied response."""
    hit["cached"] = True
    if routed_from:
        hit["routed_from"] = routed_from
        hit["route_reason"] = route_reason
    if isinstance(hit.get("metrics"), dict):
        hit["metrics"].update({"elapsed_s": 0.0, "gpu_elapsed_s": 0.0, "cached": True})
    return hit


# ---------------------------------------------------------------------------
# Section 5: Canonical ModelProfile View Schema & Unified-KV Math (Zero-Heavy)
# ---------------------------------------------------------------------------

VALID_PROFILE_STATES = frozenset({"ONLINE_READY", "UNLOADED", "OFFLINE"})
VALID_PROFILE_TIERS = frozenset({"S", "M", "L", "0-GPU"})
VALID_VRAM_REGIMES = frozenset({"full_vram", "degraded_offload"})

# Declarative profile view schema: (field_name, kind, required_in_cache, default_value)
PROFILE_VIEW_FIELDS: tuple[tuple[str, str, bool, object], ...] = (
    ("backend", "str", True, ""),
    ("api_url", "str", True, ""),
    ("state", "str", True, "OFFLINE"),
    ("model_id", "str", True, "none"),
    ("context_length", "int", True, 0),
    ("tier", "str", True, "S"),
    ("is_thinking_model", "bool", False, False),
    ("pp_tok_s", "float", False, 0.0),
    ("tg_tok_s", "float", False, 0.0),
    ("max_slots", "int", True, 1),
    ("allow_deep", "bool", False, False),
    ("effective_slots", "int", False, 0),
    ("slot_stepdown_at", "float", False, 0.0),
    ("bytes_per_token", "float", False, 3.1),
    ("kv_is_unified", "bool", False, True),
    ("vram_regime", "str", False, "full_vram"),
    ("runtime_sig", "str", False, ""),
    ("error", "raw", False, None),
)


def coerce_profile_field(name: str, kind: str, val: object, default: object) -> object:
    """Validate and coerce one profile view field fail-closed."""
    if kind == "raw":
        if val is not None and not isinstance(val, str):
            raise TypeError(f"expected str|None for {name}")
        return val
    if kind == "bool":
        if val is None:
            return bool(default)
        if not isinstance(val, bool):
            raise TypeError(f"expected bool for {name}")
        return val
    if kind == "str":
        if val is None:
            return str(default)
        if not isinstance(val, str):
            raise TypeError(f"expected str for {name}")
        return val or str(default)
    if kind == "int":
        raw = default if val is None else val
        if isinstance(raw, bool) or not isinstance(raw, int):
            raise TypeError(f"expected int for {name}")
        if name == "max_slots" and not (1 <= raw <= 64):
            raise ValueError(f"out-of-range max_slots: {raw}")
        if name == "effective_slots" and not (0 <= raw <= 64):
            raise ValueError(f"out-of-range effective_slots: {raw}")
        if name == "context_length" and not (0 <= raw <= 16_777_216):
            raise ValueError(f"out-of-range context_length: {raw}")
        return raw
    raw_f = default if val is None else val
    if isinstance(raw_f, bool) or not isinstance(raw_f, (int, float)):
        raise TypeError(f"expected float for {name}")
    out = float(raw_f)
    if not math.isfinite(out) or out < 0.0:
        raise ValueError(f"invalid float for {name}: {out}")
    if name == "bytes_per_token" and out <= 0.0:
        raise ValueError(f"non-positive bytes_per_token: {out}")
    return out


def serialize_profile_view(prof: object) -> dict[str, object]:
    """Extract a validated JSON-serializable view dict from any ModelProfile-like object."""
    return {
        name: coerce_profile_field(name, kind, getattr(prof, name, default), default)
        for name, kind, _req, default in PROFILE_VIEW_FIELDS
    }


def ctx_safety_margin(ctx_tokens: int) -> int:
    """Bounded per-slot template/variance cushion (384..2048 tok); proportional slack lives in fit_bpt."""
    return max(384, min(2048, int(max(2048, int(ctx_tokens)) * 0.06)))


def unified_slot_cap(ctx_tokens: int, slots: int, eff_out: int, extra_overhead: int = 448) -> int:
    """Single-source-of-truth per-slot input ceiling on unified-KV backends."""
    slot_ctx = int(max(2048, int(ctx_tokens)) / max(1, int(slots)))
    return max(768, slot_ctx - (int(eff_out) + ctx_safety_margin(slot_ctx) + int(extra_overhead)))
