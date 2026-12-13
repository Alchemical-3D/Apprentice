"""Fail-closed safety firewalls for Apprentice.

Enforces:
  1. Loopback-only inference endpoints (127.0.0.1 / localhost / ::1).
  2. Binary/CAD file guard (.step/.stp/.stl/.3mf/.iges/.igs/.fcstd blocked).
  3. Zero credential/secret file access (.env*, private keys, token/oauth JSONs).
  4. Single-repo containment & configurable workspace forbidden path segments
     (loaded from env or `.apprentice.json` — zero hardcoded private client names).
  5. Safe isolated staging directory resolution (rejecting bare TMPDIR or repo roots).
  6. User-owned external validator registry (`~/.config/apprentice/validators.json`
     ONLY — UID-owned, non-symlink, non-group/world-writable; NEVER loaded from repo).
"""
from __future__ import annotations

import json, math, os, re, shlex, stat, subprocess, tempfile, urllib.parse
from pathlib import Path
from typing import Any, Iterable

LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
FORBIDDEN_CAD_EXTENSIONS = frozenset({".step", ".stp", ".stl", ".3mf", ".iges", ".igs", ".fcstd"})

BINARY_EXTENSIONS = frozenset({
    ".png", ".jpg", ".jpeg", ".gif", ".webp", ".ico", ".bmp", ".tif", ".tiff", ".psd",
    ".pdf", ".zip", ".tar", ".gz", ".bz2", ".xz", ".7z", ".rar", ".whl", ".jar", ".class",
    ".pyc", ".pyo", ".so", ".dll", ".dylib", ".exe", ".o", ".a", ".lib", ".wasm",
    ".sqlite", ".sqlite3", ".db", ".bin", ".dat", ".gguf", ".onnx", ".pt", ".pth", ".safetensors",
    ".mp3", ".mp4", ".wav", ".flac", ".avi", ".mov", ".mkv", ".ttf", ".otf", ".woff", ".woff2",
})

DEFAULT_FORBIDDEN_DIRS = frozenset({".ssh", ".gnupg", ".aws", "credentials"})

PRIVATE_KEY_PREFIXES = ("id_rsa", "id_ed25519", "id_ecdsa", "id_dsa", "id_xmss")
SECRET_EXTENSIONS = frozenset({".pem", ".key", ".p12", ".pfx", ".kdbx"})
SECRET_FILENAMES = frozenset(
    {".netrc", "_netrc", ".git-credentials", ".npmrc", ".pypirc", "mcp_config.json"}
)
SECRET_NAME_MARKER_RE = re.compile(
    r"(?:^|[^a-z0-9])(?:secrets?|oauth|tokens?|credentials?|private[_-]?key|local-identity|cloud-account)(?:$|[^a-z0-9])",
    re.IGNORECASE,
)
SECRET_TEXT_EXTENSIONS = frozenset(
    {".json", ".yaml", ".yml", ".toml", ".ini", ".cfg", ".conf", ".txt"}
)

CONTEXT_SLICE_RE = re.compile(
    r"^(?P<path>.+?)(?P<sep>[#:])L?(?P<start>\d+)(?:-L?(?P<end>\d+))?$", re.IGNORECASE
)
VALIDATOR_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,47}$")


def strip_dot_slash(path_str: str) -> str:
    """Normalize separators and strip only leading './' prefixes (never corrupting '.github' or '.env')."""
    s = (path_str or "").strip().replace("\\", "/")
    while s.startswith("./"):
        s = s[2:]
    return s


class SafetyFirewallError(ValueError):
    """Raised when a URL, file path, validator config, or staging target violates a safety boundary."""


def validate_loopback_url(url: str) -> str:
    """Ensure inference URL targets strictly http:// on loopback."""
    raw = (url or "").strip().rstrip("/")
    if not raw:
        raise SafetyFirewallError("[LOOPBACK_REQUIRED] Empty inference API URL.")
    parsed = urllib.parse.urlparse(raw)
    host = (parsed.hostname or "").lower()
    if parsed.scheme != "http" or host not in LOOPBACK_HOSTS:
        raise SafetyFirewallError(
            f"[LOOPBACK_REQUIRED] Refusing non-loopback endpoint: {url!r}"
        )
    if parsed.username or parsed.password:
        raise SafetyFirewallError("[LOOPBACK_REQUIRED] Credentials in URL rejected.")
    return raw


def is_path_within(child: Path, parent: Path) -> bool:
    """Return True when resolved child resides inside resolved parent."""
    try:
        child.resolve(strict=False).relative_to(parent.resolve(strict=False))
        return True
    except (ValueError, OSError, RuntimeError):
        return False


def is_symlink_or_junction(path: Path) -> bool:
    """Return True if `path` is a symlink or Windows junction (fail-closed on OSError)."""
    try:
        return path.is_symlink() or (hasattr(path, "is_junction") and path.is_junction())
    except OSError:
        return True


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


MAX_CONFIG_FILE_BYTES = 262_144
MAX_JSON_DICT_BYTES = 1024 * 1024
UNTRUSTED_REPO_VALIDATOR_FILES = (".apprentice-validators.json",)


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


def read_json_dict(path: Path, *, max_bytes: int = MAX_JSON_DICT_BYTES) -> dict[str, Any]:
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


def safe_cwd() -> Path | None:
    """Return current working directory, or None if the process cwd inode was unlinked."""
    try:
        return Path.cwd()
    except OSError:
        return None


def load_apprentice_config(repo_root: Path | None = None) -> dict[str, object]:
    """Load optional `.apprentice.json` workspace config (strips untrusted `validators`)."""
    for base in (repo_root, safe_cwd()):
        if base is None:
            continue
        cfg = Path(base) / ".apprentice.json"
        if os.path.lexists(cfg) and not is_symlink_or_junction(cfg):
            data, err = read_bounded_json_file(cfg)
            if err is None and isinstance(data, dict):
                # Repo-local files may NEVER declare executable validator commands
                return {k: v for k, v in data.items() if k != "validators"}
    return {}


def has_untrusted_repo_validators(repo_root: Path | None) -> bool:
    """Return True if a repo attempts to declare forbidden validators (`.apprentice.json` or `.apprentice-validators.json`)."""
    if repo_root is None:
        return False
    for fname in UNTRUSTED_REPO_VALIDATOR_FILES:
        if os.path.lexists(repo_root / fname):
            return True
    cfg = repo_root / ".apprentice.json"
    if not os.path.lexists(cfg) or is_symlink_or_junction(cfg):
        return False
    data, err = read_bounded_json_file(cfg)
    return err is None and isinstance(data, dict) and "validators" in data


def load_forbidden_segments(repo_root: Path | None = None) -> frozenset[str]:
    """Load optional `.apprentice.json` / env forbidden path segments without hardcoding private names."""
    segs = set(DEFAULT_FORBIDDEN_DIRS)
    env_raw = os.environ.get("APPRENTICE_FORBIDDEN_SEGMENTS", "").strip()
    if env_raw:
        for tok in env_raw.split(","):
            clean = tok.strip().lower()
            if clean:
                segs.add(clean)

    data = load_apprentice_config(repo_root)
    for key in ("forbidden_segments", "forbidden_dirs"):
        raw = data.get(key)
        if isinstance(raw, list):
            for item in raw:
                if isinstance(item, str) and item.strip():
                    segs.add(item.strip().lower())
    return frozenset(segs)


def inspect_path_security(
    raw_path: str | Path,
    *,
    forbidden_segments: frozenset[str] | None = None,
) -> str | None:
    """Return a concise violation reason if path is blocked, else None."""
    p = Path(os.path.expanduser(str(raw_path)))
    res = p.resolve(strict=False)
    forbid = forbidden_segments if forbidden_segments is not None else load_forbidden_segments()

    name_low = res.name.lower()
    suffix_low = res.suffix.lower()

    if suffix_low in FORBIDDEN_CAD_EXTENSIONS:
        return f"ZERO_ADHOC_CAD_PARSING blocks raw CAD/mesh file: {res.name}"

    if (
        name_low == ".env"
        or name_low.startswith(".env.")
        or (suffix_low == ".env" and not name_low.endswith((".example.env", ".sample.env", ".template.env")))
    ):
        return f"Credential file blocked: {res.name}"

    if name_low in SECRET_FILENAMES or suffix_low in SECRET_EXTENSIONS:
        return f"Secret/key file blocked: {res.name}"

    if any(name_low.startswith(pref) for pref in PRIVATE_KEY_PREFIXES) and suffix_low != ".pub":
        return f"Private SSH key blocked: {res.name}"

    if suffix_low in SECRET_TEXT_EXTENSIONS and SECRET_NAME_MARKER_RE.search(res.stem):
        return f"Potential credential config blocked: {res.name}"

    for candidate in (p, res):
        parts_low = {part.lower() for part in candidate.parts}
        hit = parts_low & forbid
        if hit:
            return f"Forbidden path segment {sorted(hit)} in {raw_path}"

    return None


def detect_text_encoding(path: Path, *, sample_bytes: int = 8192) -> str | None:
    """Return text encoding ('utf-8', 'utf-8-sig', 'utf-16', 'utf-32') or None if binary."""
    if path.suffix.lower() in BINARY_EXTENSIONS:
        return None
    try:
        with path.open("rb") as fh:
            sample = fh.read(sample_bytes)
    except OSError:
        return None
    if not sample:
        return "utf-8"
    if sample.startswith((b"\xff\xfe\x00\x00", b"\x00\x00\xfe\xff")):
        return "utf-32"
    if sample.startswith((b"\xff\xfe", b"\xfe\xff")):
        return "utf-16"
    if b"\x00" in sample:
        return None
    return "utf-8-sig" if sample.startswith(b"\xef\xbb\xbf") else "utf-8"


def is_binary_file(path: Path, *, sample_bytes: int = 8192) -> bool:
    """Return True when path has a known binary extension or NUL bytes (non-UTF-16/32)."""
    return detect_text_encoding(path, sample_bytes=sample_bytes) is None


def _match_context_slice(spec: str) -> tuple[str, re.Match[str] | None]:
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
    return _match_context_slice(spec)[0]


def parse_context_spec(spec: str) -> tuple[str, tuple[int, int] | None]:
    """Parse 'path/to/file.py#L10-L40' or 'path/to/file.py:10-40' into (path_str, (start, end) | None)."""
    path_part, m = _match_context_slice(spec)
    if m is None:
        return path_part, None
    start, end = int(m.group("start")), int(m.group("end") or m.group("start"))
    if start < 1 or end < start:
        raise SafetyFirewallError(f"Invalid line slice in {spec!r} (start={start}, end={end}).")
    return path_part, (start, end)


def resolve_context_items(
    specs: Iterable[str],
    *,
    repo_root: Path | None = None,
    require_exists: bool = True,
) -> list[tuple[Path, tuple[int, int] | None]]:
    """Validate and resolve file/slice specs, enforcing security and repo containment."""
    repo_res = repo_root.resolve(strict=False) if repo_root is not None else None
    allow_outside = os.environ.get("APPRENTICE_ALLOW_OUTSIDE_REPO", "").strip().lower() in {"1", "true", "yes"}
    extra_roots = [
        Path(os.path.expanduser(p.strip())).resolve(strict=False)
        for p in os.environ.get("APPRENTICE_ALLOW_PATHS", "").split(os.pathsep)
        if p.strip()
    ]
    raw_cwd = safe_cwd()
    cwd_res = raw_cwd.resolve(strict=False) if raw_cwd is not None else None
    forbid = load_forbidden_segments(repo_res)
    items: list[tuple[Path, tuple[int, int] | None]] = []

    def _to_resolved(path_str: str, raw_label: str) -> Path:
        p = Path(os.path.expanduser(path_str))
        if not p.is_absolute():
            base_dir = repo_res if repo_res is not None else cwd_res
            if base_dir is None:
                raise SafetyFirewallError(
                    f"[MISSING_REPO] Relative path {raw_label!r} requires explicit `repo` (process cwd unavailable)."
                )
            p = base_dir / p
        return p.resolve(strict=False)

    def _in_boundary(res_p: Path) -> bool:
        if repo_res is not None:
            return is_path_within(res_p, repo_res)
        return allow_outside or (cwd_res is not None and is_path_within(res_p, cwd_res)) or any(is_path_within(res_p, r) for r in extra_roots)

    for raw in specs:
        raw_s = (raw or "").strip()
        if not raw_s:
            continue
        if ":" in raw_s and "#l" not in raw_s.lower():
            lit_res = _to_resolved(raw_s, raw)
            if _in_boundary(lit_res) and not inspect_path_security(lit_res, forbidden_segments=forbid) and lit_res.is_file():
                items.append((lit_res, None))
                continue
        path_part, line_slice = parse_context_spec(raw_s)
        if not path_part:
            continue
        res = _to_resolved(path_part, raw)

        reason = inspect_path_security(res, forbidden_segments=forbid)
        if reason:
            raise SafetyFirewallError(f"[SAFETY_FIREWALL] {reason}")

        if repo_res is not None:
            if not is_path_within(res, repo_res):
                raise SafetyFirewallError(
                    f"[REPO_BOUNDARY] Path escapes target repo {repo_res}: {raw}"
                )
        elif not _in_boundary(res):
            raise SafetyFirewallError(
                f"[REPO_BOUNDARY] Path outside cwd {cwd_res or '<unavailable>'} without `repo` or APPRENTICE_ALLOW_PATHS: {raw}"
            )
        if require_exists and not res.is_file():
            raise SafetyFirewallError(f"[MISSING_FILE] File not found: {res}")

        items.append((res, line_slice))
    return items


def _has_unsafe_symlink_component(path: Path) -> bool:
    """Reject symlinks on path or its non-system ancestors (preserving OS /var -> /private/var)."""
    if path.is_absolute():
        cur = path
    else:
        base_cwd = safe_cwd()
        cur = (base_cwd / path) if base_cwd is not None else path
    os_roots = {Path("/"), Path("/var"), Path("/tmp"), Path("/etc")}
    for cand in (cur, *cur.parents):
        if cand in os_roots or cand.parent == cand:
            break
        if cand.is_symlink() or (hasattr(cand, "is_junction") and cand.is_junction()):
            return True
    return False


def resolve_user_validators_path() -> Path:
    """Return user-owned validator registry path (APPRENTICE_VALIDATORS_CONFIG or ~/.config/apprentice/validators.json)."""
    env_p = os.environ.get("APPRENTICE_VALIDATORS_CONFIG", "").strip()
    if env_p:
        return Path(os.path.expanduser(env_p))
    return Path.home() / ".config" / "apprentice" / "validators.json"


def load_user_validators_config(*, config_path: Path | None = None) -> dict[str, dict[str, Any]]:
    """Load user-owned external validators strictly fail-closed (UID, non-symlink, mode 0600/0644 non-group/world-writable).

    Returns `{name: spec}` or `{}` if config file does not exist.
    Raises `SafetyFirewallError` on symlink, foreign UID, group/world-writable file,
    world-writable parent directory, or invalid schema.
    """
    raw_path = config_path if config_path is not None else resolve_user_validators_path()
    # Check symlink on target and non-system ancestors BEFORE exists() so dangling symlinks are also rejected!
    if raw_path.is_symlink() or _has_unsafe_symlink_component(raw_path):
        raise SafetyFirewallError(
            f"[VALIDATOR_CONFIG_UNSAFE] Refusing symlinked validators config or ancestor: {raw_path}"
        )
    if not raw_path.exists():
        return {}

    try:
        st = os.lstat(raw_path)
    except OSError as exc:
        raise SafetyFirewallError(f"[VALIDATOR_CONFIG_UNSAFE] Cannot stat {raw_path}: {exc}") from exc

    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
        raise SafetyFirewallError(f"[VALIDATOR_CONFIG_UNSAFE] Validators config is not a regular file: {raw_path}")

    if hasattr(os, "getuid"):
        my_uid = os.getuid()
        if st.st_uid != my_uid:
            raise SafetyFirewallError(
                f"[VALIDATOR_CONFIG_UNSAFE] Validators config owned by uid {st.st_uid} != {my_uid}: {raw_path}"
            )
        if (st.st_mode & 0o022) != 0:
            raise SafetyFirewallError(
                f"[VALIDATOR_CONFIG_UNSAFE] Validators config must not be group/world-writable (chmod 600): {raw_path}"
            )
        try:
            pst = os.lstat(raw_path.parent)
            if (pst.st_mode & 0o002) != 0:
                raise SafetyFirewallError(
                    f"[VALIDATOR_CONFIG_UNSAFE] Validators config parent dir is world-writable: {raw_path.parent}"
                )
        except OSError as exc:
            raise SafetyFirewallError(f"[VALIDATOR_CONFIG_UNSAFE] Cannot stat parent dir: {exc}") from exc

    if st.st_size > MAX_CONFIG_FILE_BYTES:
        raise SafetyFirewallError(
            f"[VALIDATOR_CONFIG_INVALID] Validators config exceeds {MAX_CONFIG_FILE_BYTES} bytes: {raw_path}"
        )

    try:
        payload = json.loads(raw_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, RecursionError) as exc:
        raise SafetyFirewallError(f"[VALIDATOR_CONFIG_INVALID] Failed parsing {raw_path}: {exc}") from exc

    if not isinstance(payload, dict):
        raise SafetyFirewallError(f"[VALIDATOR_CONFIG_INVALID] Root must be JSON object: {raw_path}")

    if "validators" in payload:
        raw_map = payload["validators"]
        if not isinstance(raw_map, dict):
            raise SafetyFirewallError(f"[VALIDATOR_CONFIG_INVALID] 'validators' must be a JSON object: {raw_path}")
    else:
        raw_map = payload

    out: dict[str, dict[str, Any]] = {}
    for name, spec in raw_map.items():
        if not isinstance(name, str) or not VALIDATOR_NAME_RE.match(name):
            raise SafetyFirewallError(f"[VALIDATOR_CONFIG_INVALID] Invalid validator name: {name!r}")
        if not isinstance(spec, dict):
            raise SafetyFirewallError(f"[VALIDATOR_CONFIG_INVALID] Validator '{name}' spec must be an object.")
        cmd = spec.get("cmd")
        if (
            not isinstance(cmd, list)
            or not cmd
            or not all(isinstance(tok, str) and tok.strip() and "\x00" not in tok for tok in cmd)
        ):
            raise SafetyFirewallError(f"[VALIDATOR_CONFIG_INVALID] Validator '{name}' requires non-empty string list `cmd`.")
        raw_to = spec.get("timeout_s", 30.0)
        try:
            to_s = float(raw_to)
            if isinstance(raw_to, bool) or not math.isfinite(to_s):
                to_s = 30.0
        except (TypeError, ValueError):
            to_s = 30.0
        raw_pmb = spec.get("pass_max_bytes", 240)
        if raw_pmb is None:
            pmb = 240
        elif isinstance(raw_pmb, bool):
            raise SafetyFirewallError(f"[VALIDATOR_CONFIG_INVALID] Validator '{name}' pass_max_bytes must be an integer.")
        else:
            try:
                pmb = int(raw_pmb)
            except (TypeError, ValueError) as exc:
                raise SafetyFirewallError(
                    f"[VALIDATOR_CONFIG_INVALID] Validator '{name}' invalid pass_max_bytes: {raw_pmb!r}"
                ) from exc
        exts = [str(e).lower() for e in (spec.get("file_extensions") or []) if isinstance(e, str) and e.startswith(".")]
        out[name] = {
            "cmd": list(cmd),
            "timeout_s": max(1.0, min(120.0, to_s)),
            "description": str(spec.get("description") or "")[:140],
            "file_extensions": exts,
            "pass_max_bytes": max(80, min(250, pmb)),
        }
    return out


def resolve_cache_base() -> Path:
    """Resolve Apprentice cache base path without side effects (respecting APPRENTICE_CACHE_DIR)."""
    raw = os.environ.get("APPRENTICE_CACHE_DIR", "").strip()
    return Path(os.path.expanduser(raw)) if raw else (Path.home() / ".cache" / "apprentice")


def current_user_tag() -> str:
    """Return a filesystem-safe per-user identifier (POSIX UID or sanitized username)."""
    if hasattr(os, "getuid"):
        return str(os.getuid())
    raw = os.environ.get("USERNAME") or os.environ.get("USER") or "user"
    cleaned = "".join(ch for ch in raw if ch.isalnum() or ch in "._-").strip(".")
    return cleaned or "user"


def resolve_staging_dir(
    staging_dir: str | Path | None = None,
    *,
    repo_root: Path | None = None,
) -> Path:
    """Validate and create a private isolated staging directory outside Git repos and bare TMPDIR."""
    raw_dir = Path(os.path.expanduser(str(staging_dir))) if staging_dir else (resolve_cache_base() / "staging")
    if _has_unsafe_symlink_component(raw_dir):
        raise SafetyFirewallError(f"[STAGING_UNSAFE] Refusing symlink staging_dir or ancestor: {raw_dir}")
    res = raw_dir.resolve(strict=False)
    tmp_root = Path(tempfile.gettempdir()).resolve(strict=False)

    if res == tmp_root or res.parent == res or res == Path.home().resolve(strict=False):
        raise SafetyFirewallError(
            f"[STAGING_UNSAFE] Refusing bare root/home/TMPDIR as staging_dir: {res}"
        )
    if repo_root is not None and is_path_within(res, repo_root):
        raise SafetyFirewallError(
            f"[STAGING_UNSAFE] Staging dir must stay outside live repo {repo_root}: {res}"
        )
    reason = inspect_path_security(res)
    if reason:
        raise SafetyFirewallError(f"[SAFETY_FIREWALL] {reason}")

    try:
        res.mkdir(parents=True, exist_ok=True)
    except OSError:
        if staging_dir:
            raise
        fb_raw = tmp_root / f"apprentice_staging_{current_user_tag()}"
        if fb_raw.is_symlink() or (hasattr(fb_raw, "is_junction") and fb_raw.is_junction()):
            raise SafetyFirewallError(f"[STAGING_UNSAFE] Refusing symlink/junction fallback staging_dir: {fb_raw}")
        res = fb_raw.resolve(strict=False)
        res.mkdir(parents=True, exist_ok=True)

    st = os.lstat(res)
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode) or (hasattr(res, "is_junction") and res.is_junction()):
        raise SafetyFirewallError(f"[STAGING_UNSAFE] Staging target is not a real directory: {res}")
    if hasattr(os, "getuid") and st.st_uid != os.getuid():
        raise SafetyFirewallError(f"[STAGING_UNSAFE] Staging dir owned by uid {st.st_uid} != {os.getuid()}: {res}")
    try:
        os.chmod(res, 0o700)
    except OSError:
        pass
    return res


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


def _unquote_nonposix_token(tok: str) -> str:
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
    return tokens if use_posix else [_unquote_nonposix_token(t) for t in tokens]


def subprocess_isolation_kwargs() -> dict[str, Any]:
    """Return cross-OS subprocess kwargs that sever inherited MCP STDIO stdin handles."""
    kw: dict[str, Any] = {"stdin": subprocess.DEVNULL, "close_fds": True}
    if os.name == "nt" and hasattr(subprocess, "CREATE_NO_WINDOW"):
        kw["creationflags"] = subprocess.CREATE_NO_WINDOW
    return kw
