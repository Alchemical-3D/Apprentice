"""Fail-closed safety firewalls for Apprentice v4.0.

Enforces:
  1. Loopback-only inference endpoints (127.0.0.1 / localhost / ::1).
  2. Binary/CAD file guard (.step/.stp/.stl/.3mf/.iges/.igs/.fcstd blocked).
  3. Zero credential/secret file access (.env*, private keys, token/oauth JSONs).
  4. Single-repo containment & configurable workspace forbidden path segments
     (loaded from env or `.apprentice.json` — zero hardcoded private client names).
  5. Safe isolated staging directory resolution (rejecting bare TMPDIR or repo roots).
"""
from __future__ import annotations

import json
import math
import os
import re
import stat
import tempfile
import urllib.parse
from pathlib import Path
from typing import Iterable

LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})

FORBIDDEN_CAD_EXTENSIONS = frozenset(
    {".step", ".stp", ".stl", ".3mf", ".iges", ".igs", ".fcstd"}
)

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
    r"^(?P<path>.+?)#L(?P<start>\d+)(?:-L?(?P<end>\d+))?$", re.IGNORECASE
)


def strip_dot_slash(path_str: str) -> str:
    """Normalize separators and strip only leading './' prefixes (never corrupting '.github' or '.env')."""
    s = (path_str or "").strip().replace("\\", "/")
    while s.startswith("./"):
        s = s[2:]
    return s


class SafetyFirewallError(ValueError):
    """Raised when a URL, file path, or staging target violates a safety boundary."""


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
    except ValueError:
        return False


def load_apprentice_config(repo_root: Path | None = None) -> dict[str, object]:
    """Load optional `.apprentice.json` workspace config (repo_root first, cwd fallback)."""
    for base in [p for p in (repo_root, Path.cwd()) if p is not None]:
        cfg = base / ".apprentice.json"
        if cfg.is_file():
            try:
                data = json.loads(cfg.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return data
            except (OSError, json.JSONDecodeError):
                pass
    return {}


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

    if name_low == ".env" or name_low.startswith(".env."):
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


def parse_context_spec(spec: str) -> tuple[str, tuple[int, int] | None]:
    """Parse 'path/to/file.py#L10-L40' into (path_str, (start, end) | None)."""
    raw = (spec or "").strip()
    m = CONTEXT_SLICE_RE.match(raw)
    if not m:
        return raw, None
    start = int(m.group("start"))
    end = int(m.group("end")) if m.group("end") else start
    if start < 1 or end < start:
        raise SafetyFirewallError(f"Invalid line slice in {spec!r} (start={start}, end={end}).")
    return m.group("path").strip(), (start, end)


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
    cwd_res = Path.cwd().resolve(strict=False)
    forbid = load_forbidden_segments(repo_res)
    items: list[tuple[Path, tuple[int, int] | None]] = []

    for raw in specs:
        path_part, line_slice = parse_context_spec(raw)
        if not path_part:
            continue
        p = Path(os.path.expanduser(path_part))
        if not p.is_absolute():
            p = (repo_res if repo_res is not None else cwd_res) / p
        res = p.resolve(strict=False)

        reason = inspect_path_security(res, forbidden_segments=forbid)
        if reason:
            raise SafetyFirewallError(f"[SAFETY_FIREWALL] {reason}")

        if repo_res is not None:
            if not is_path_within(res, repo_res):
                raise SafetyFirewallError(
                    f"[REPO_BOUNDARY] Path escapes target repo {repo_res}: {raw}"
                )
        elif not allow_outside and not is_path_within(res, cwd_res) and not any(is_path_within(res, r) for r in extra_roots):
            raise SafetyFirewallError(
                f"[REPO_BOUNDARY] Path outside cwd {cwd_res} without `repo` or APPRENTICE_ALLOW_PATHS: {raw}"
            )
        if require_exists and not res.is_file():
            raise SafetyFirewallError(f"[MISSING_FILE] File not found: {res}")

        items.append((res, line_slice))
    return items


def _has_unsafe_symlink_component(path: Path) -> bool:
    """Reject symlinks on path or its non-system ancestors (preserving OS /var -> /private/var)."""
    cur = path if path.is_absolute() else (Path.cwd() / path)
    os_roots = {Path("/"), Path("/var"), Path("/tmp"), Path("/etc")}
    for cand in (cur, *cur.parents):
        if cand in os_roots:
            break
        if cand.is_symlink():
            return True
    return False


def resolve_staging_dir(
    staging_dir: str | Path | None = None,
    *,
    repo_root: Path | None = None,
) -> Path:
    """Validate and create a private isolated staging directory outside Git repos and bare TMPDIR."""
    if staging_dir:
        raw_dir = Path(os.path.expanduser(str(staging_dir)))
    else:
        cache_env = os.environ.get("APPRENTICE_CACHE_DIR", "").strip()
        cache_base = Path(os.path.expanduser(cache_env)) if cache_env else (Path.home() / ".cache" / "apprentice")
        raw_dir = cache_base / "staging"
    if _has_unsafe_symlink_component(raw_dir):
        raise SafetyFirewallError(f"[STAGING_UNSAFE] Refusing symlink staging_dir or ancestor: {raw_dir}")
    res = raw_dir.resolve(strict=False)
    tmp_root = Path(tempfile.gettempdir()).resolve(strict=False)

    if res == tmp_root or res == Path("/") or res == Path.home().resolve(strict=False):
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
        uid_sfx = str(os.getuid()) if hasattr(os, "getuid") else "user"
        fb_raw = tmp_root / f"apprentice_staging_{uid_sfx}"
        if fb_raw.is_symlink():
            raise SafetyFirewallError(f"[STAGING_UNSAFE] Refusing symlink fallback staging_dir: {fb_raw}")
        res = fb_raw.resolve(strict=False)
        res.mkdir(parents=True, exist_ok=True)

    st = os.lstat(res)
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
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
