"""Shared helpers for unsealed Tier S and Tier L benchmark suites.

Does NOT touch any file sealed by `extras/benchmarks/BASELINE_SEAL.json`.
Pure Python 3.10+ stdlib.
"""
from __future__ import annotations

import contextlib
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Iterator


def read_gpu_vram(*, preferred: str | None = None, include_nvidia: bool = True) -> dict[str, Any]:
    """Read active local GPU VRAM telemetry via Apprentice's public backend facade."""
    from apprentice.backends import probe_local_gpus, select_active_gpu

    gpus = probe_local_gpus(include_nvidia=include_nvidia)
    active = select_active_gpu(gpus, preferred=preferred)
    if not active:
        return {
            "used_gib": None,
            "total_gib": None,
            "free_gib": None,
            "driver": None,
            "card": None,
            "gpu_count": len(gpus),
        }
    return {
        "used_gib": active.get("used_gib"),
        "total_gib": active.get("total_gib"),
        "free_gib": active.get("free_gib"),
        "driver": active.get("driver"),
        "card": active.get("card"),
        "gpu_count": len(gpus),
    }


def make_isolated_git_repo(
    dst: Path,
    *,
    copy_from: Path | None = None,
    copy_subdir: str | None = None,
    files: dict[str, str] | None = None,
    branch: str | None = None,
    user_name: str = "ApprenticeBench",
    user_email: str = "bench@example.local",
) -> Path:
    """Create a clean isolated git repository at `dst` for benchmark diff/draft runs."""
    dst.mkdir(parents=True, exist_ok=True)
    if copy_from is not None:
        target = (dst / copy_subdir) if copy_subdir else dst
        shutil.copytree(copy_from, target, dirs_exist_ok=(copy_subdir is None))
    if files:
        for rel, content in files.items():
            p = dst / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8")
    init_cmd = ["git", "init", "-q"]
    if branch:
        init_cmd.extend(["-b", branch])
    subprocess.run(init_cmd, cwd=dst, check=True)
    subprocess.run(["git", "config", "user.email", user_email], cwd=dst, check=True)
    subprocess.run(["git", "config", "user.name", user_name], cwd=dst, check=True)
    subprocess.run(["git", "add", "."], cwd=dst, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=dst, check=True)
    return dst


@contextlib.contextmanager
def isolated_bench_env(
    *, prefix: str = "apprentice_bench_", wave_override: str | None = None,
) -> Iterator[Path]:
    """Isolate `APPRENTICE_CACHE_DIR`, `TMPDIR`, and optional `APPRENTICE_WAVE_OVERRIDE` in a temp root."""
    iso_root = Path(tempfile.mkdtemp(prefix=prefix))
    prev = {
        "APPRENTICE_CACHE_DIR": os.environ.get("APPRENTICE_CACHE_DIR"),
        "TMPDIR": os.environ.get("TMPDIR"),
        "APPRENTICE_WAVE_OVERRIDE": os.environ.get("APPRENTICE_WAVE_OVERRIDE"),
    }
    cache_dir = iso_root / "cache"
    tmp_dir = iso_root / "tmp"
    cache_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    os.environ["APPRENTICE_CACHE_DIR"] = str(cache_dir)
    os.environ["TMPDIR"] = str(tmp_dir)
    if wave_override is not None:
        os.environ["APPRENTICE_WAVE_OVERRIDE"] = wave_override
    try:
        yield iso_root
    finally:
        for key, old_val in prev.items():
            if old_val is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old_val
        shutil.rmtree(iso_root, ignore_errors=True)


def collect_all_jobs(core_mod: Any, job_ids: list[str], *, max_wait_s: float = 240.0) -> dict[str, Any]:
    """Poll `core.run_runtime(action='collect')` until all `job_ids` complete or `max_wait_s` expires."""
    collected: dict[str, Any] = {}
    deadline = time.perf_counter() + max_wait_s
    while len(collected) < len(job_ids) and time.perf_counter() < deadline:
        pending = [jid for jid in job_ids if jid not in collected]
        col = core_mod.run_runtime(action="collect", job_ids=pending, wait_seconds=45.0)
        for jid, res in (col.get("results") or {}).items():
            collected[jid] = res
    return collected
