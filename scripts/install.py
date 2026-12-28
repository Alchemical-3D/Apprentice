#!/usr/bin/env python3
"""Fail-closed installer for Apprentice v2 with explicit ownership guards ([INV-05])."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

OWNER_SENTINEL = ".apprentice-managed.json"
OWNER_TAG = "apprentice-v2"


class OwnershipError(PermissionError):
    """Raised when a target path exists and is not owned by Apprentice."""


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def _repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _default_pi_target() -> Path:
    return Path.home() / ".pi" / "agent" / "extensions" / "apprentice"


def _verify_ownership(target: Path, source_entry: Path) -> str:
    """Return 'missing', 'owned_symlink', or 'owned_dir'; raise OwnershipError otherwise."""
    if not target.exists() and not target.is_symlink():
        return "missing"
    if target.is_symlink():
        resolved = Path(os.path.realpath(str(target)))
        if resolved == source_entry.parent.resolve() or resolved == source_entry.resolve():
            return "owned_symlink"
        raise OwnershipError(f"Refusing to modify foreign symlink: {target} -> {resolved}")
    if target.is_dir():
        marker = target / OWNER_SENTINEL
        if marker.is_file():
            try:
                data = json.loads(marker.read_text(encoding="utf-8"))
                if isinstance(data, dict) and data.get("owner") == OWNER_TAG:
                    return "owned_dir"
            except (OSError, json.JSONDecodeError):
                pass
    raise OwnershipError(
        f"Refusing to overwrite unmanaged path '{target}' (missing valid {OWNER_SENTINEL} ownership marker)."
    )


def install_pi_extension(
    *,
    repo_root: Path,
    target_dir: Path,
    mode: str = "copy",
    dry_run: bool = False,
) -> dict[str, object]:
    src_entry = (repo_root / "clients" / "pi" / "index.ts").resolve()
    if not src_entry.is_file():
        raise FileNotFoundError(f"Missing Pi extension entrypoint: {src_entry}")

    state = _verify_ownership(target_dir, src_entry)
    sha = _sha256_file(src_entry)
    manifest = {
        "owner": OWNER_TAG,
        "source_repo": str(repo_root.resolve()),
        "entry_sha256": sha,
        "mode": mode,
        "installed_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }

    if dry_run:
        return {"ok": True, "dry_run": True, "state": state, "target": str(target_dir), "manifest": manifest}

    target_dir.parent.mkdir(parents=True, exist_ok=True)
    if state == "owned_symlink":
        target_dir.unlink()
    elif state == "owned_dir":
        shutil.rmtree(target_dir)

    if mode == "symlink":
        target_dir.symlink_to(src_entry.parent)
    else:
        target_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_entry, target_dir / "index.ts")
        (target_dir / OWNER_SENTINEL).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    return {"ok": True, "dry_run": False, "state": state, "target": str(target_dir), "manifest": manifest}


def uninstall_pi_extension(*, repo_root: Path, target_dir: Path, dry_run: bool = False) -> dict[str, object]:
    src_entry = (repo_root / "clients" / "pi" / "index.ts").resolve()
    state = _verify_ownership(target_dir, src_entry)
    if state == "missing":
        return {"ok": True, "removed": False, "state": "missing", "target": str(target_dir)}
    if dry_run:
        return {"ok": True, "dry_run": True, "removed": True, "state": state, "target": str(target_dir)}
    if state == "owned_symlink":
        target_dir.unlink()
    else:
        shutil.rmtree(target_dir)
    return {"ok": True, "removed": True, "state": state, "target": str(target_dir)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fail-closed Apprentice v2 Pi extension installer")
    parser.add_argument("--target-dir", type=Path, default=_default_pi_target(), help="Target extension directory")
    parser.add_argument("--mode", choices=("copy", "symlink"), default="copy", help="Install strategy")
    parser.add_argument("--uninstall", action="store_true", help="Remove an Apprentice-owned installation")
    parser.add_argument("--dry-run", action="store_true", help="Validate ownership without writing")
    args = parser.parse_args(argv)

    repo = _repo_root()
    try:
        res = (
            uninstall_pi_extension(repo_root=repo, target_dir=args.target_dir, dry_run=args.dry_run)
            if args.uninstall
            else install_pi_extension(repo_root=repo, target_dir=args.target_dir, mode=args.mode, dry_run=args.dry_run)
        )
    except (OwnershipError, FileNotFoundError, OSError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, indent=2), file=sys.stderr)
        return 1

    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
