"""Fail-closed safety firewalls for Apprentice.

Enforces:
  1. Loopback-only inference endpoints (127.0.0.1 / localhost / ::1).
  2. Binary/CAD file guard (.step/.stp/.stl/.3mf/.iges/.igs/.fcstd blocked).
  3. Zero credential/secret file access (.env*, private keys, token/oauth JSONs).
  4. Single-repo containment & configurable workspace forbidden path segments
     (loaded from env or `.apprentice.json` — zero hardcoded private client names).
"""
from __future__ import annotations

import os
import re
import urllib.parse
from pathlib import Path
from typing import Iterable

from ._fs_io import (
    MAX_CONFIG_FILE_BYTES,
    has_symlink_component,
    is_path_within,
    is_symlink_or_junction,
    load_apprentice_config,
    match_context_slice as _match_context_slice,
    read_bounded_json_file,
    resolve_cache_base,
    safe_cwd,
    strip_context_slice,
    strip_dot_slash,
)
from ._proc_utils import (
    current_user_tag as _proc_current_user_tag,
    env_float,
    env_int,
    safe_subprocess_cwd,
    sanitize_exec_path,
    split_cmd_tokens,
    subprocess_isolation_kwargs,
    unquote_nonposix_token as _unquote_nonposix_token,
)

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


def check_path_name_security(cand: Path) -> str | None:
    """Check filename/extension/credential markers on a single Path candidate."""
    name_low = cand.name.lower()
    suffix_low = cand.suffix.lower()

    if suffix_low in FORBIDDEN_CAD_EXTENSIONS:
        return f"ZERO_ADHOC_CAD_PARSING blocks raw CAD/mesh file: {cand.name}"

    if (
        name_low == ".env"
        or name_low.startswith(".env.")
        or (suffix_low == ".env" and not name_low.endswith((".example.env", ".sample.env", ".template.env")))
    ):
        return f"Credential file blocked: {cand.name}"

    if name_low in SECRET_FILENAMES or suffix_low in SECRET_EXTENSIONS:
        return f"Secret/key file blocked: {cand.name}"

    if any(name_low.startswith(pref) for pref in PRIVATE_KEY_PREFIXES) and suffix_low != ".pub":
        return f"Private SSH key blocked: {cand.name}"

    if suffix_low in SECRET_TEXT_EXTENSIONS and SECRET_NAME_MARKER_RE.search(cand.stem):
        return f"Potential credential config blocked: {cand.name}"

    return None


def inspect_path_security(
    raw_path: str | Path,
    *,
    forbidden_segments: frozenset[str] | None = None,
) -> str | None:
    """Return a concise violation reason if path is blocked, else None."""
    p = Path(os.path.expanduser(str(raw_path)))
    try:
        res = p.resolve(strict=False)
    except (OSError, RuntimeError):
        return f"Unresolvable or cyclic symlink path blocked: {raw_path}"
    forbid = forbidden_segments if forbidden_segments is not None else load_forbidden_segments()

    if reason := check_path_name_security(res):
        return reason
    if p.name != res.name and (reason := check_path_name_security(p)):
        return reason

    for candidate in (p, res):
        parts_low = {part.lower() for part in candidate.parts}
        hit = parts_low & forbid
        if hit:
            return f"Forbidden path segment {sorted(hit)} in {raw_path}"

    return None


def is_blocked_secret_path(
    raw_path: str | Path,
    *,
    forbidden_segments: frozenset[str] | None = None,
) -> bool:
    """Return True when path is blocked by Apprentice secret/CAD/forbidden-segment firewalls."""
    return inspect_path_security(raw_path, forbidden_segments=forbidden_segments) is not None


def detect_text_encoding_from_bytes(sample: bytes, *, suffix: str = "") -> str | None:
    """Detect text encoding ('utf-8', 'utf-8-sig', 'utf-16', 'utf-32') from raw bytes or None if binary."""
    if suffix and suffix.lower() in BINARY_EXTENSIONS:
        return None
    if not sample:
        return "utf-8"
    if sample.startswith((b"\xff\xfe\x00\x00", b"\x00\x00\xfe\xff")):
        return "utf-32"
    if sample.startswith((b"\xff\xfe", b"\xfe\xff")):
        return "utf-16"
    if b"\x00" in sample[:8192]:
        return None
    return "utf-8-sig" if sample.startswith(b"\xef\xbb\xbf") else "utf-8"


def detect_text_encoding(path: Path, *, sample_bytes: int = 8192) -> str | None:
    """Return text encoding ('utf-8', 'utf-8-sig', 'utf-16', 'utf-32') or None if binary."""
    if path.suffix.lower() in BINARY_EXTENSIONS:
        return None
    try:
        with path.open("rb") as fh:
            sample = fh.read(sample_bytes)
    except OSError:
        return None
    return detect_text_encoding_from_bytes(sample, suffix=path.suffix)


def is_binary_file(path: Path, *, sample_bytes: int = 8192) -> bool:
    """Return True when path has a known binary extension or NUL bytes (non-UTF-16/32)."""
    return detect_text_encoding(path, sample_bytes=sample_bytes) is None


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
    return has_symlink_component(path, cwd_fn=safe_cwd)


def current_user_tag() -> str:
    """Return a filesystem-safe per-user identifier (preserves `safety.os` mock seam)."""
    return _proc_current_user_tag(os_mod=os)
