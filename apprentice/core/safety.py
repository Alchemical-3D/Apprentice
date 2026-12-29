"""Immutable security, containment, binary detection, and secret redaction."""

from __future__ import annotations

import os
import re
from pathlib import Path

SENSITIVE_BASENAMES = frozenset(
    {
        ".env",
        ".netrc",
        ".npmrc",
        ".pypirc",
        "id_rsa",
        "id_dsa",
        "id_ecdsa",
        "id_ed25519",
        "credentials",
        "credentials.json",
        "secrets.json",
        "token.json",
        "oauth_token.json",
    }
)

SENSITIVE_SUFFIXES = (".pem", ".key", ".p12", ".pfx", ".jks", ".keystore")
SENSITIVE_GLOB_RE = re.compile(
    r"(?i)^(?:\.env\..+|client_secret.*\.json|.*(?:oauth|service.?account|credential).*\.json|id_(?:rsa|ed25519|ecdsa).*)$"
)
SENSITIVE_DIR_PARTS = frozenset({".ssh", ".gnupg", ".aws"})
_PI_SKILL_REL_RE = re.compile(r"^(?:[^/\\]+[/\\])?skills[/\\]")


def pi_skill_rel_path(resolved: Path) -> str | None:
    """Return portable `.pi/agent/...` rel path if `resolved` is inside Pi's skills tree, else None."""
    env_dir = os.environ.get("PI_CODING_AGENT_DIR")
    agent_dir = Path(env_dir).expanduser() if env_dir else (Path.home() / ".pi" / "agent")
    try:
        agent_real = Path(os.path.realpath(str(agent_dir)))
        rel = resolved.relative_to(agent_real).as_posix()
    except (OSError, ValueError):
        return None
    if _PI_SKILL_REL_RE.match(rel):
        return f".pi/agent/{rel}"
    return None

_SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("PEM_KEY", re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----")),
    ("OPENAI_KEY", re.compile(r"\bsk-(?:proj-|live-|test-)?[A-Za-z0-9_-]{20,}\b")),
    ("GITHUB_TOKEN", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b")),
    ("AWS_ACCESS_KEY", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("GOOGLE_API_KEY", re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b")),
    ("SLACK_TOKEN", re.compile(r"\bxox[baprs]-[0-9A-Za-z-]{16,}\b")),
    ("BEARER_TOKEN", re.compile(r"(?i)\b(Bearer\s+)[A-Za-z0-9._~+/-]{20,}={0,2}\b")),
    (
        "INLINE_SECRET",
        re.compile(
            r"(?i)\b((?:api[_-]?key|secret[_-]?key|access[_-]?token|auth[_-]?token|client[_-]?secret|password|passwd)\s*[:=]\s*['\"]?)([^\s'\",;}{]{8,})(['\"]?)"
        ),
    ),
)


class ContainmentError(PermissionError):
    """Raised when a path escapes workspace containment or hits a sensitive file."""


def is_sensitive_path(path: Path) -> bool:
    """Return True when the path targets a credential, private key, or env secret."""
    name = path.name
    low = name.lower()
    if low in SENSITIVE_BASENAMES or low.endswith(SENSITIVE_SUFFIXES):
        return True
    if SENSITIVE_GLOB_RE.match(name):
        return True
    return any(part.lower() in SENSITIVE_DIR_PARTS for part in path.parts)


def resolve_contained_path(repo_root: str | Path, raw_path: str | Path) -> Path:
    """Resolve `raw_path` strictly inside `repo_root` with symlink and secret guards."""
    raw_str = str(raw_path)
    if "\x00" in raw_str:
        raise ContainmentError("Blocked invalid null-byte path")
    root = Path(os.path.realpath(str(repo_root)))
    candidate = Path(raw_str)
    if not candidate.is_absolute():
        candidate = root / candidate
    if is_sensitive_path(candidate):
        raise ContainmentError(f"Blocked sensitive path: {candidate.name}")

    resolved = Path(os.path.realpath(str(candidate)))
    if is_sensitive_path(resolved):
        raise ContainmentError(f"Blocked sensitive symlink target: {resolved.name}")

    try:
        resolved.relative_to(root)
    except ValueError as exc:
        if pi_skill_rel_path(resolved) is None:
            raise ContainmentError(f"Path escapes workspace root: {raw_path}") from exc
    return resolved


def is_binary_bytes(sample: bytes) -> bool:
    """Detect binary blobs conservatively without false-positives on UTF-8 text."""
    if not sample:
        return False
    head = sample[:4096]
    if b"\x00" in head:
        return True
    try:
        head.decode("utf-8")
        return False
    except UnicodeDecodeError:
        non_text = sum(1 for b in head if b < 9 or (13 < b < 32) or b == 127)
        return (non_text / len(head)) > 0.15


def redact_secrets(text: str) -> tuple[str, int]:
    """Redact credential/token patterns in-place and return `(sanitized, count)`."""
    if not text:
        return text, 0
    total = 0
    out = text
    for kind, pat in _SECRET_PATTERNS:
        if kind == "BEARER_TOKEN":
            out, n = pat.subn(r"\1[REDACTED:BEARER_TOKEN]", out)
        elif kind == "INLINE_SECRET":
            out, n = pat.subn(r"\1[REDACTED:SECRET]\3", out)
        else:
            out, n = pat.subn(f"[REDACTED:{kind}]", out)
        total += n
    return out, total


def read_safe_text(repo_root: str | Path, raw_path: str | Path, *, max_bytes: int = 2_000_000) -> tuple[Path, str, int]:
    """Read a workspace-contained UTF-8 file with binary & secret guards."""
    resolved = resolve_contained_path(repo_root, raw_path)
    if not resolved.is_file():
        raise FileNotFoundError(f"Not a file: {raw_path}")
    size = resolved.stat().st_size
    if size > max_bytes:
        with resolved.open("rb") as fh:
            data = fh.read(max_bytes)
        truncated_note = f"\n[TRUNCATED: file size {size}B exceeded {max_bytes}B safety cap]\n"
    else:
        data = resolved.read_bytes()
        truncated_note = ""
    if is_binary_bytes(data):
        raise ValueError(f"Binary file skipped: {resolved.name} ({size}B)")
    text = data.decode("utf-8", errors="replace") + truncated_note
    clean, redacted = redact_secrets(text)
    return resolved, clean, redacted
