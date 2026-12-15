"""Layer-0 zero-heavy-import stdlib filesystem I/O, path guards, config & numeric coercion.

Imported freely by every layer (including hook fast paths) with zero imports of
`core`, `backends`, `grounding`, `safety`, `capabilities`, `sprint`, or `urllib`.
"""
from __future__ import annotations

import contextlib
import json
import math
import os
import re
import stat
import sys
import time
from pathlib import Path
from typing import Any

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
    """Coerce finite numeric value to float safely (rejects bools, NaN/Inf, corrupt fields)."""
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
