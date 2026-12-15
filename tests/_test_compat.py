"""Cross-OS test helpers for symlink/junction compatibility, git repos, wire budgeting & mock profiles."""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Any, Callable


def wire_bytes(obj: Any) -> int:
    """Return canonical compact UTF-8 JSON wire byte count matching Apprentice's wire budget."""
    return len(json.dumps(obj, separators=(",", ":"), ensure_ascii=False).encode("utf-8"))


def run_git(repo: Path, *args: str) -> subprocess.CompletedProcess[str]:
    """Run a deterministic git command inside `repo` with isolated test author/committer identity."""
    return subprocess.run(
        ["git", *args],
        cwd=str(repo),
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env={
            **os.environ,
            "GIT_AUTHOR_NAME": "Test",
            "GIT_AUTHOR_EMAIL": "t@test.local",
            "GIT_COMMITTER_NAME": "Test",
            "GIT_COMMITTER_EMAIL": "t@test.local",
        },
    )


def init_git_repo(repo: Path, files: dict[str, str] | None = None, *, commit_msg: str = "init") -> Path:
    """Initialize a clean git repo at `repo`, optionally writing & committing `files`."""
    repo.mkdir(parents=True, exist_ok=True)
    run_git(repo, "init")
    if files:
        for rel, content in files.items():
            p = repo / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8")
        run_git(repo, "add", ".")
        run_git(repo, "commit", "-m", commit_msg)
    return repo


def make_mock_profile(
    tier: str = "L",
    *,
    state: str = "ONLINE_READY",
    backend: str = "llamacpp",
    api_url: str = "http://127.0.0.1:8080/v1",
    model_id: str | None = None,
    context_length: int | None = None,
    max_slots: int | None = None,
    effective_slots: int | None = None,
    bytes_per_token: float = 3.6,
    prefill_tok_s: float | None = None,
    gen_tok_s: float | None = None,
    vram_regime: str = "full_vram",
    **extra: Any,
) -> Any:
    """Build a canonical `ModelProfile` fixture with sensible tier defaults."""
    from apprentice.backends import ModelProfile

    t = str(tier).upper()
    ctx = context_length if context_length is not None else (131072 if t == "L" else (65536 if t == "M" else 32768))
    slots = max_slots if max_slots is not None else (2 if t in {"M", "L"} else 1)
    eff = effective_slots if effective_slots is not None else slots
    pp = prefill_tok_s if prefill_tok_s is not None else (1200.0 if t == "L" else (700.0 if t == "M" else 400.0))
    tg = gen_tok_s if gen_tok_s is not None else (50.0 if t == "L" else (35.0 if t == "M" else 25.0))
    mid = model_id if model_id is not None else (f"mock-{t.lower()}-model" if state == "ONLINE_READY" else "")
    return ModelProfile(
        backend=backend,
        api_url=api_url,
        state=state,
        model_id=mid,
        context_length=ctx,
        tier=t,
        max_slots=slots,
        effective_slots=eff,
        bytes_per_token=bytes_per_token,
        prefill_tok_s=pp,
        gen_tok_s=tg,
        vram_regime=vram_regime,
        **extra,
    )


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
