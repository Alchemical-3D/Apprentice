"""Cross-OS test helpers for Windows unprivileged symlink/junction compatibility."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Callable


def unlink_dir_link(dst: Path) -> None:
    """Safely remove a directory symlink or Windows NTFS junction without touching its target."""
    for fn in (os.rmdir, os.unlink):
        try:
            fn(dst)
            return
        except OSError:
            pass


def make_dir_link(
    src: Path,
    dst: Path,
    *,
    add_cleanup: Callable[..., object] | None = None,
) -> bool:
    """Create a directory symlink, falling back to an NTFS junction on Windows WinError 1314."""
    try:
        os.symlink(src, dst, target_is_directory=True)
        return True
    except OSError as exc:
        if getattr(exc, "winerror", None) != 1314:
            raise
    try:
        import _winapi  # type: ignore[import-not-found]
        create_junction = getattr(_winapi, "CreateJunction", None)
    except ImportError:
        create_junction = None
    if create_junction is None:
        return False
    create_junction(str(src), str(dst))
    if add_cleanup is not None:
        add_cleanup(unlink_dir_link, dst)
    return True


def try_file_symlink(src: Path, dst: Path) -> bool:
    """Create a file symlink; return False only on Windows WinError 1314 privilege denial."""
    try:
        os.symlink(src, dst)
        return True
    except OSError as exc:
        if getattr(exc, "winerror", None) == 1314:
            return False
        raise
