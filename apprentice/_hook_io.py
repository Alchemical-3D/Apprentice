"""Zero-heavy-import stdlib I/O, wave, config, session-control, and active-job primitives.

Shared by `hook_fastpath.py`, `hook_cache.py`, `hook.py`, `_telemetry_core.py`,
`backends.py`, `safety.py`, `capabilities.py`, and `sprint.py` so hook fast paths never
import `core`, `backends`, `urllib`, `concurrent.futures`, or `sprint`.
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

DEFAULT_ENABLED_WAVE: int | str = "4"
WAVE_RANK: dict[str, int] = {"0": 0, "1": 1, "2": 2, "3A": 3, "3B": 4, "4": 5}
WAVE_ALIASES: dict[str, str] = {"0": "0", "1": "1", "2": "2", "3": "3A", "3a": "3A", "3b": "3B", "4": "4"}
CONTEXT_SLICE_RE = re.compile(r"^(?P<path>.+?)(?P<sep>[#:])L?(?P<start>\d+)(?:-L?(?P<end>\d+))?$", re.IGNORECASE)

_WIN_CONTENTION_ERRS = frozenset({5, 32})
_ATOMIC_WRITE_STRIPES: tuple[object, ...] | None = None


def safe_int(val: object, default: int = 0) -> int:
    """Coerce finite numeric value to int safely (rejects bools, NaN/Inf, and corrupt fields)."""
    if val is None or isinstance(val, bool):
        return default
    if isinstance(val, float) and not math.isfinite(val):
        return default
    try:
        return int(val)  # type: ignore[arg-type]
    except (ValueError, TypeError, OverflowError):
        return default


def safe_float(val: object, default: float = 0.0) -> float:
    """Coerce finite numeric value to float safely (rejects bools, NaN/Inf, corrupt fields)."""
    if val is None or isinstance(val, bool):
        return default
    try:
        out = float(val)  # type: ignore[arg-type]
        return out if math.isfinite(out) else default
    except (ValueError, TypeError):
        return default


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


def _replace_with_win_retry(tmp: Path, path: Path, *, max_attempts: int = 12, os_mod: object = os) -> None:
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


def atomic_write_json(path: Path, data: object, *, indent: int | None = None, os_mod: object = os) -> bool:
    """Atomically write JSON with PID+TID+nonce temp file, 0600 mode, symlink guard, and guaranteed cleanup."""
    tmp: Path | None = None
    try:
        if is_symlink_or_junction(path.parent) or is_symlink_or_junction(path):
            return False
        path.parent.mkdir(parents=True, exist_ok=True)
        th = sys.modules.get("threading")
        tid = th.get_ident() if th is not None else 0
        tmp = path.with_name(f".{path.name}.{os.getpid()}.{tid}.{os.urandom(4).hex()}.tmp")
        txt = json.dumps(data, indent=indent) if indent is not None else json.dumps(data, separators=(",", ":"))
        tmp.write_text(txt + "\n", encoding="utf-8")
        with contextlib.suppress(OSError):
            os.chmod(tmp, 0o600)
        _replace_with_win_retry(tmp, path, os_mod=os_mod)
        return True
    except OSError:
        if tmp is not None:
            with contextlib.suppress(OSError):
                tmp.unlink()
        return False


MAX_JSON_DICT_BYTES = 1024 * 1024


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


def safe_cwd() -> Path | None:
    """Return current working directory, or None if the process cwd inode was unlinked."""
    try:
        return Path.cwd()
    except OSError:
        return None


MAX_CONFIG_FILE_BYTES = 262_144


def is_symlink_or_junction(path: Path) -> bool:
    """Return True if `path` is a symlink or Windows junction (fail-closed on OSError)."""
    try:
        return path.is_symlink() or (hasattr(path, "is_junction") and path.is_junction())
    except OSError:
        return True


def is_path_within(child: Path, parent: Path) -> bool:
    """Return True when resolved child resides inside resolved parent."""
    try:
        child.resolve(strict=False).relative_to(parent.resolve(strict=False))
        return True
    except (ValueError, OSError, RuntimeError):
        return False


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


def load_apprentice_config(repo_root: Path | None = None) -> dict[str, object]:
    """Load optional `.apprentice.json` workspace config (strips untrusted `validators`)."""
    safety_mod = sys.modules.get("apprentice.safety")
    cwd_fn = getattr(safety_mod, "safe_cwd", safe_cwd) if safety_mod is not None else safe_cwd
    for base in (repo_root, cwd_fn()):
        if base is None:
            continue
        cfg = Path(base) / ".apprentice.json"
        if os.path.lexists(cfg) and not is_symlink_or_junction(cfg):
            data, err = read_bounded_json_file(cfg)
            if err is None and isinstance(data, dict):
                # Repo-local files may NEVER declare executable validator commands
                return {k: v for k, v in data.items() if k != "validators"}
    return {}


def normalize_wave(val: int | str | None, *, default_wave: int | str | None = None) -> str:
    if default_wave is None:
        cap_mod = sys.modules.get("apprentice.capabilities")
        default_wave = getattr(cap_mod, "ENABLED_WAVE", DEFAULT_ENABLED_WAVE) if cap_mod is not None else DEFAULT_ENABLED_WAVE
    return WAVE_ALIASES.get(str(default_wave if val is None else val).strip().lower(), "0")


def wave_rank(val: int | str | None) -> int:
    return WAVE_RANK[normalize_wave(val)]


def get_active_wave(*, default_wave: int | str | None = None) -> str:
    """Return active wave (honors APPRENTICE_WAVE_OVERRIDE strictly when valid)."""
    raw_ov = os.environ.get("APPRENTICE_WAVE_OVERRIDE", "").strip().lower()
    return WAVE_ALIASES[raw_ov] if raw_ov in WAVE_ALIASES else normalize_wave(None, default_wave=default_wave)


def is_wave_enabled(min_wave: int | str, *, wave: int | str | None = None) -> bool:
    cur = get_active_wave() if wave is None else normalize_wave(wave)
    return WAVE_RANK.get(cur, 0) >= WAVE_RANK.get(normalize_wave(min_wave), 0)


def wave0_profile_dict(wave: str = "0") -> dict[str, object]:
    """Return canonical synthetic 0-GPU profile dict for Wave 0 / GPU-off status & ledgers."""
    return {"state": "WAVE_0_READY", "wave": wave, "tier": "0-GPU", "model_id": "0-gpu-python", "context_length": 0}


def is_pid_alive(pid: int) -> bool:
    """Return False only when `pid` is confirmed dead (cross-OS stdlib; fail-open on permission/unknown)."""
    if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0:
        return True
    if os.name == "posix":
        try:
            os.kill(pid, 0)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
    if os.name == "nt":
        try:
            import ctypes

            h = ctypes.windll.kernel32.OpenProcess(0x1000, False, pid)
            if not h:
                return False
            try:
                code = ctypes.c_ulong()
                ok = ctypes.windll.kernel32.GetExitCodeProcess(h, ctypes.byref(code))
                return (not ok) or (code.value == 259)
            finally:
                ctypes.windll.kernel32.CloseHandle(h)
        except Exception:
            return True
    return True


def safe_session_id(session_id: str) -> str:
    return "".join(ch for ch in (session_id or "") if ch.isalnum() or ch in "._-")[:64]


def resolve_gpu_gate(*, config_fn: object | None = None) -> str:
    """Resolve Mode 2 GPU gate policy (`auto` default, `ask`, or `off`; invalid fails closed to `ask`)."""
    raw = (os.environ.get("APPRENTICE_GPU_GATE") or "").strip().lower()
    if not raw:
        if config_fn is not None:
            cfg = config_fn()  # type: ignore[operator]
        else:
            sprint_mod = sys.modules.get("apprentice.sprint")
            cfg = sprint_mod.load_apprentice_config() if sprint_mod is not None else load_apprentice_config()
        raw = str((cfg or {}).get("gpu_gate") or "").strip().lower()
    return "auto" if not raw else (raw if raw in {"auto", "ask", "off"} else "ask")


def get_session_control(session_id: str, *, cache_dir: Path | None = None) -> dict[str, object]:
    """Read atomic per-session On/Off control state (`enabled`, `gpu_enabled`, `forced`, `updated_at`)."""
    safe = safe_session_id(session_id)
    if not safe:
        return {}
    cdir = cache_dir if cache_dir is not None else resolve_cache_dir()
    sdir = cdir / "sessions"
    if is_symlink_or_junction(cdir) or is_symlink_or_junction(sdir):
        return {}
    return read_json_dict(sdir / f"{safe}.json")


def set_session_control(
    session_id: str, *, enabled: bool | None = None, gpu_enabled: bool | None = None,
    forced: bool | None = None, declined: bool | None = None, pid: int | None = None, cache_dir: Path | None = None,
) -> dict[str, object]:
    """Persist per-session 2-axis (`enabled`, `gpu_enabled`) state atomically (0600, RO-safe)."""
    safe = safe_session_id(session_id)
    if not safe:
        return {}
    cdir = cache_dir if cache_dir is not None else resolve_cache_dir()
    cur = get_session_control(safe, cache_dir=cdir)
    for key, val in (("enabled", enabled), ("gpu_enabled", gpu_enabled), ("forced", forced), ("declined", declined)):
        if val is not None:
            cur[key] = bool(val)
    if pid is not None and not isinstance(pid, bool) and int(pid) > 0:
        cur["pid"] = int(pid)
    cur["session_id"], cur["updated_at"] = safe, round(time.time(), 3)
    sdir = cdir / "sessions"
    if is_symlink_or_junction(cdir) or is_symlink_or_junction(sdir):
        return cur
    p = sdir / f"{safe}.json"
    with contextlib.suppress(OSError):
        sdir.mkdir(parents=True, exist_ok=True)
        atomic_write_json(p, cur)
    return cur


def get_host_tier_gate(*, cache_dir: Path | None = None) -> dict[str, object]:
    """Read latest hook host-tier GPU gate marker (`host_tier`, `gpu_allowed`, `updated_at`)."""
    cdir = cache_dir if cache_dir is not None else resolve_cache_dir()
    sdir = cdir / "sessions"
    if is_symlink_or_junction(cdir) or is_symlink_or_junction(sdir):
        return {}
    return read_json_dict(sdir / "_host_gate.json")


def set_host_tier_gate(host_tier: str, *, gpu_allowed: bool, now: float | None = None, cache_dir: Path | None = None) -> dict[str, object]:
    """Persist atomic hook host-tier Turn-1 cutoff marker (`0600`, RO-safe)."""
    cdir = cache_dir if cache_dir is not None else resolve_cache_dir()
    rec: dict[str, object] = {
        "host_tier": str(host_tier or "unknown"),
        "gpu_allowed": bool(gpu_allowed),
        "updated_at": round(time.time() if now is None else float(now), 3),
    }
    sdir = cdir / "sessions"
    if is_symlink_or_junction(cdir) or is_symlink_or_junction(sdir):
        return rec
    p = sdir / "_host_gate.json"
    with contextlib.suppress(OSError):
        sdir.mkdir(parents=True, exist_ok=True)
        atomic_write_json(p, rec)
    return rec


def has_any_active_job_files(cache_dir: Path) -> bool:
    """Fast O(1)-exit live directory check via os.scandir (never TTL-cached, symlink-safe)."""
    aj_dir = cache_dir / "active_jobs"
    if is_symlink_or_junction(cache_dir) or is_symlink_or_junction(aj_dir):
        return False
    try:
        with os.scandir(aj_dir) as it:
            return any(entry.name.endswith(".json") and entry.is_file(follow_symlinks=False) for entry in it)
    except OSError:
        return False


def read_live_active_jobs(
    *, now: float | None = None, ttl_s: float = 600.0, session_ids: set[str] | None = None,
    job_ids: set[str] | None = None, cache_dir: Path | None = None, pid_alive_fn: object | None = None,
) -> list[dict[str, object]]:
    """Read uncollected live sprint jobs via os.scandir, pruning dead PIDs (never TTL-cached, symlink-safe)."""
    cdir = cache_dir if cache_dir is not None else resolve_cache_dir()
    aj_dir = cdir / "active_jobs"
    if is_symlink_or_junction(cdir) or is_symlink_or_junction(aj_dir):
        return []
    files: list[Path] = []
    try:
        with os.scandir(aj_dir) as it:
            files = [Path(e.path) for e in it if e.name.endswith(".json") and e.is_file(follow_symlinks=False)]
    except OSError:
        return []
    if not files:
        return []
    files.sort(key=lambda p: p.name)
    ts = now if now is not None else time.time()
    check_pid = pid_alive_fn if pid_alive_fn is not None else is_pid_alive
    live: list[dict[str, object]] = []
    for fp in files:
        rows, r_err = read_bounded_json_file(fp, max_bytes=MAX_JSON_DICT_BYTES)
        if r_err is not None:
            continue
        file_live = 0
        for j in rows if isinstance(rows, list) else []:
            if not isinstance(j, dict) or j.get("collected"):
                continue
            upd = safe_float(j.get("updated_at"), 0.0)
            if upd > 0.0 and (ts - upd) > ttl_s:
                continue
            pid = j.get("pid")
            if isinstance(pid, int) and not isinstance(pid, bool) and pid > 0 and not check_pid(pid):  # type: ignore[operator]
                continue
            file_live += 1
            sid = j.get("session_id")
            if sid and (job_ids is not None or session_ids is not None):
                if (job_ids is not None and j.get("job_id") not in job_ids) or (job_ids is None and (not session_ids or sid not in session_ids)):
                    continue
            live.append(j)
        if file_live == 0:
            with contextlib.suppress(OSError):
                fp.unlink()
    return live


def clean_arg(val: Any) -> str:
    """Strip whitespace and matching outer double quotes from a hook/transcript tool argument."""
    s = str(val or "").strip()
    return s[1:-1] if len(s) >= 2 and s[0] == '"' and s[-1] == '"' else s


def parse_json_args(raw: Any) -> Any:
    """Parse a JSON-encoded tool argument string, returning {} on invalid JSON or raw otherwise."""
    if isinstance(raw, str):
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return {}
    return raw


def merge_recent_ids(prev_ids: list[str] | None, new_ids: list[str] | None, limit: int) -> list[str]:
    """Preserve chronological recency (LRU) so active session/job IDs are never evicted lexicographically."""
    seen: dict[str, None] = {}
    for item in prev_ids or []:
        if item:
            seen[str(item)] = None
    for item in new_ids or []:
        if item:
            s = str(item)
            seen.pop(s, None)
            seen[s] = None
    return list(seen.keys())[-limit:]


WORKSPACE_LIST_KEYS = (
    "workspaceRoots",
    "workspace_roots",
    "workspacePaths",
    "workspace_paths",
    "workspaceFolders",
    "workspace_folders",
)
WORKSPACE_STR_KEYS = ("workspacePath", "workspace_path", "workspaceDir", "workspace_dir", "cwd")


def extract_workspace_candidates(payload: dict[str, Any]) -> list[str]:
    """Extract ordered workspace/cwd path candidates across Antigravity, Claude Code & VSCode payloads."""
    out: list[str] = []
    seen: set[str] = set()

    def _add(val: Any) -> None:
        if isinstance(val, str):
            s = val.strip()
            if s and s not in seen:
                seen.add(s)
                out.append(s)
        elif isinstance(val, dict):
            for k in ("path", "fsPath", "uri"):
                v = val.get(k)
                if isinstance(v, str) and v.strip():
                    _add(v)
                    break

    for list_key in WORKSPACE_LIST_KEYS:
        raw_list = payload.get(list_key)
        if isinstance(raw_list, list):
            for item in raw_list[:8]:
                _add(item)
        elif isinstance(raw_list, (str, dict)):
            _add(raw_list)

    for str_key in WORKSPACE_STR_KEYS:
        _add(payload.get(str_key))

    return out
