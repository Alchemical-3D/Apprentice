#!/usr/bin/env python3
"""Apprentice Safe Cross-Platform Installer (Linux / macOS / Windows).

Pure Python 3.10+ stdlib — 0 pip installs, 0 venvs, BOM-free UTF-8 JSON,
safe path quoting, dangerous-target firewall, inode-preserving in-place sync,
and manifest-tracked --uninstall.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

if sys.version_info < (3, 10):
    sys.stderr.write(
        f"[ERROR] Apprentice requires Python 3.10+ (found {sys.version_info.major}.{sys.version_info.minor}).\n"
    )
    raise SystemExit(1)

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from apprentice.foundation import (  # noqa: E402
    has_symlink_component as _has_symlink_component,
    is_path_within as _is_within,
    replace_with_win_retry as _replace_with_win_retry,
)

_FALLBACK_VERSION = "1.3.0"
MANIFEST_NAME = ".apprentice-manifest.json"
VALID_CLIENTS = ("antigravity", "claude", "cursor", "generic", "pi", "all")
MIN_WIRE_CAP_BYTES = 4_096
MAX_WIRE_CAP_BYTES = 65_536

_POSIX_SYSTEM_ROOTS = frozenset({
    "/bin", "/boot", "/dev", "/etc", "/home", "/lib", "/lib64", "/opt", "/proc",
    "/root", "/run", "/sbin", "/srv", "/sys", "/tmp", "/usr", "/var",
    "/System", "/Library", "/Applications", "/Users", "/Volumes",
})
_WIN_SYSTEM_NAMES = frozenset({
    "windows", "program files", "program files (x86)", "programdata", "users",
})


class InstallSafetyError(ValueError):
    """Raised when a target installation or uninstall directory fails safety guards."""


def _default_target(kind: str, *, home: Path | None = None, cwd: Path | None = None) -> Path:
    h = home if home is not None else Path.home()
    c = cwd if cwd is not None else Path.cwd()
    if kind == "antigravity":
        return h / ".gemini" / "config" / "plugins" / "apprentice"
    if kind == "claude":
        return h / ".claude" / "apprentice"
    if kind == "cursor":
        return h / ".cursor" / "apprentice"
    if kind == "generic":
        return c / ".apprentice-plugin"
    if kind == "pi":
        return h / ".pi" / "agent" / "extensions" / "apprentice"
    raise ValueError(f"Unknown client: {kind!r}")


def _is_apprentice_owned_dir(target: Path) -> bool:
    pj = target / "plugin.json"
    if not pj.is_file() or pj.is_symlink():
        return False
    try:
        data = json.loads(pj.read_text(encoding="utf-8"))
        return isinstance(data, dict) and data.get("name") == "apprentice"
    except (OSError, json.JSONDecodeError):
        return False


def validate_target_dir(
    raw_target: str | Path,
    *,
    repo_root: Path = REPO_ROOT,
    home: Path | None = None,
    cwd: Path | None = None,
    allow_missing: bool = True,
) -> Path:
    """Fail-closed target directory guard against /, $HOME, $PWD, repo root, system dirs & foreign dirs."""
    raw_s = str(raw_target or "").strip()
    if not raw_s:
        raise InstallSafetyError("[INSTALL_BLOCKED] Empty target directory.")
    raw_p = Path(os.path.expanduser(raw_s))
    if raw_p.is_symlink() or _has_symlink_component(raw_p):
        raise InstallSafetyError(f"[INSTALL_BLOCKED] Refusing symlinked target or ancestor: {raw_p}")

    res = raw_p.resolve(strict=False)
    h_res = (home if home is not None else Path.home()).resolve(strict=False)
    r_res = repo_root.resolve(strict=False)
    tmp_res = Path(tempfile.gettempdir()).resolve(strict=False)
    try:
        c_res: Path | None = (cwd if cwd is not None else Path.cwd()).resolve(strict=False)
    except OSError:
        c_res = None

    if res.parent == res or str(res) in {"/", "\\"}:
        raise InstallSafetyError(f"[INSTALL_BLOCKED] Refusing filesystem root as target: {res}")
    if res == h_res:
        raise InstallSafetyError(f"[INSTALL_BLOCKED] Refusing home directory as target: {res}")
    if c_res is not None and res == c_res:
        raise InstallSafetyError(f"[INSTALL_BLOCKED] Refusing current working directory as target: {res}")
    if res == tmp_res:
        raise InstallSafetyError(f"[INSTALL_BLOCKED] Refusing bare temp directory as target: {res}")
    if res == r_res or _is_within(r_res, res):
        raise InstallSafetyError(f"[INSTALL_BLOCKED] Refusing Apprentice repo root or ancestor as target: {res}")

    # Block OS system roots & shared client plugin parent folders
    res_posix = res.as_posix().rstrip("/")
    if res_posix in _POSIX_SYSTEM_ROOTS:
        raise InstallSafetyError(f"[INSTALL_BLOCKED] Refusing system directory as target: {res}")
    if len(res.parts) == 2 and res.parts[1].lower() in _WIN_SYSTEM_NAMES:
        raise InstallSafetyError(f"[INSTALL_BLOCKED] Refusing Windows system directory as target: {res}")

    forbidden_parents = {
        (h_res / ".gemini").resolve(strict=False),
        (h_res / ".gemini" / "config").resolve(strict=False),
        (h_res / ".gemini" / "config" / "plugins").resolve(strict=False),
        (h_res / ".claude").resolve(strict=False),
        (h_res / ".cursor").resolve(strict=False),
        (h_res / ".pi").resolve(strict=False),
        (h_res / ".pi" / "agent").resolve(strict=False),
        (h_res / ".pi" / "agent" / "extensions").resolve(strict=False),
    }
    if res in forbidden_parents:
        raise InstallSafetyError(
            f"[INSTALL_BLOCKED] Refusing parent client config dir (pass a dedicated 'apprentice' subdir): {res}"
        )

    if res.exists():
        if not res.is_dir():
            raise InstallSafetyError(f"[INSTALL_BLOCKED] Target exists and is not a directory: {res}")
        has_entries = any(res.iterdir())
        if has_entries and not _is_apprentice_owned_dir(res):
            raise InstallSafetyError(
                f"[INSTALL_BLOCKED] Target directory is non-empty and not owned by Apprentice (missing plugin.json name='apprentice'): {res}"
            )
    elif not allow_missing:
        raise InstallSafetyError(f"[INSTALL_BLOCKED] Target directory does not exist: {res}")
    return res


def _build_hook_command(repo_root: Path, python_bin: str, *, target_os: str) -> str:
    repo_posix = repo_root.resolve(strict=False).as_posix()
    if target_os == "windows":
        py_win = python_bin.replace("\\", "/")
        repo_esc = repo_posix.replace("\\", "\\\\").replace("'", "\\'")
        return (
            f'"{py_win}" -B -c '
            f'"import sys; sys.path.insert(0, \'{repo_esc}\'); '
            f'from apprentice.hook import run_hook_cli; raise SystemExit(run_hook_cli())"'
        )
    return f"env PYTHONPATH={shlex.quote(repo_posix)} {shlex.quote(python_bin)} -B -m apprentice hook"


def _render_template_json(
    tpl_path: Path, *, repo_posix: str, py_bin: str, hook_cmd: str | None = None
) -> bytes:
    """Parse template JSON and substitute structured values safely (zero raw string-into-JSON corruption)."""
    data = json.loads(tpl_path.read_text(encoding="utf-8"))

    def _walk(node: Any) -> Any:
        if isinstance(node, dict):
            return {k: _walk(v) for k, v in node.items()}
        if isinstance(node, list):
            return [_walk(v) for v in node]
        if isinstance(node, str):
            if hook_cmd is not None and "apprentice hook" in node and "{{APPRENTICE_REPO_ROOT}}" in node:
                return hook_cmd
            return node.replace("{{APPRENTICE_REPO_ROOT}}", repo_posix).replace("{{PYTHON_BIN}}", py_bin)
        return node

    rendered = _walk(data)
    return (json.dumps(rendered, indent=2, ensure_ascii=False) + "\n").encode("utf-8")


def _probe_repo_git(repo_root: Path) -> dict[str, Any]:
    """Read-only git provenance check; falls back cleanly to 'archive' when .git or git CLI is absent."""
    if not (repo_root / ".git").exists():
        return {
            "install_method": "archive",
            "git_sha": None,
            "git_branch": None,
            "git_tag": None,
            "worktree_dirty": None,
            "dirty_files": [],
        }

    def _git(*args: str) -> tuple[int, str]:
        try:
            proc = subprocess.run(
                ["git", "-C", str(repo_root), *args],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            return proc.returncode, proc.stdout
        except (OSError, subprocess.SubprocessError):
            return 1, ""

    rc_sha, out_sha = _git("rev-parse", "--short=12", "HEAD")
    rc_br, out_br = _git("rev-parse", "--abbrev-ref", "HEAD")
    rc_tag, out_tag = _git("describe", "--tags", "--exact-match", "HEAD")
    rc_st, out_st = _git("status", "--porcelain")
    dirty_files = [ln.strip() for ln in out_st.splitlines() if ln.strip()] if rc_st == 0 else []
    return {
        "install_method": "git",
        "git_sha": out_sha.strip() if rc_sha == 0 and out_sha.strip() else None,
        "git_branch": out_br.strip() if rc_br == 0 and out_br.strip() else None,
        "git_tag": out_tag.strip() if rc_tag == 0 and out_tag.strip() else None,
        "worktree_dirty": bool(dirty_files) if rc_st == 0 else None,
        "dirty_files": dirty_files,
    }


def _normalize_wire_cap(val: int | str | None) -> int | None:
    """Validate optional portable APPRENTICE_WIRE_CAP_BYTES (0/None clears; else 4096..65536)."""
    if val is None or val == "":
        return None
    if isinstance(val, bool):
        raise InstallSafetyError(f"[INVALID_WIRE_CAP] Invalid --wire-cap value: {val!r}")
    try:
        iv = int(val)
    except (TypeError, ValueError) as exc:
        raise InstallSafetyError(f"[INVALID_WIRE_CAP] Invalid --wire-cap value: {val!r}") from exc
    if iv == 0:
        return None
    if not (MIN_WIRE_CAP_BYTES <= iv <= MAX_WIRE_CAP_BYTES):
        raise InstallSafetyError(
            f"[INVALID_WIRE_CAP] --wire-cap must be 0 (clear) or between "
            f"{MIN_WIRE_CAP_BYTES} and {MAX_WIRE_CAP_BYTES} bytes, got: {iv}"
        )
    return iv


def build_bundle(
    kind: str,
    *,
    repo_root: Path = REPO_ROOT,
    python_bin: str | None = None,
    target_os: str | None = None,
    wire_cap_bytes: int | None = None,
) -> dict[str, bytes]:
    """Render all plugin bundle files in memory as BOM-free UTF-8 bytes."""
    eff_os = target_os or ("windows" if os.name == "nt" else "posix")
    eff_wire_cap = _normalize_wire_cap(wire_cap_bytes)
    py_bin = (python_bin or sys.executable).strip()
    _reject_python_stub(py_bin)
    if eff_os == "windows":
        py_bin = py_bin.replace("\\", "/")
    repo_posix = repo_root.resolve(strict=False).as_posix()
    plugin_dir = repo_root / "plugin"
    hook_cmd = _build_hook_command(repo_root, py_bin, target_os=eff_os)

    plugin_json_bytes = (plugin_dir / "plugin.json").read_bytes()
    plugin_meta = json.loads(plugin_json_bytes.decode("utf-8"))
    agents_bytes = (plugin_dir / "rules" / "AGENTS.md").read_bytes()
    skill_bytes = (plugin_dir / "skills" / "apprentice" / "SKILL.md").read_bytes()
    git_info = _probe_repo_git(repo_root)

    if kind == "pi":
        pi_src = repo_root / "clients" / "pi"
        if not pi_src.is_dir():
            raise InstallSafetyError(f"[INSTALL_BLOCKED] Pi client source directory missing: {pi_src}")
        files = {
            "plugin.json": plugin_json_bytes,
        }
        for ts_file in sorted(pi_src.glob("*.ts")):
            if ts_file.is_file() and not ts_file.is_symlink():
                files[ts_file.name] = ts_file.read_bytes()
        if "index.ts" not in files:
            raise InstallSafetyError(f"[INSTALL_BLOCKED] Pi client entrypoint missing: {pi_src / 'index.ts'}")
        rt_cfg: dict[str, Any] = {
            "repo_root": repo_posix,
            "python_bin": py_bin,
        }
        if eff_wire_cap is not None:
            rt_cfg["wire_cap_bytes"] = eff_wire_cap
        files["runtime-config.json"] = (json.dumps(rt_cfg, indent=2) + "\n").encode("utf-8")
        digest = _compute_bundle_digest(files)
        manifest: dict[str, Any] = {
            "installer": "apprentice",
            "version": str(plugin_meta.get("version") or _FALLBACK_VERSION),
            "client": kind,
            "repo_root": repo_posix,
            "python_bin": py_bin,
            "git_sha": git_info["git_sha"],
            "bundle_digest": digest,
            "files": sorted([*files.keys(), MANIFEST_NAME]),
        }
        if eff_wire_cap is not None:
            manifest["wire_cap_bytes"] = eff_wire_cap
        files[MANIFEST_NAME] = (json.dumps(manifest, indent=2) + "\n").encode("utf-8")
        return files

    mcp_bytes = _render_template_json(
        plugin_dir / "mcp_config.json.template", repo_posix=repo_posix, py_bin=py_bin
    )
    if eff_wire_cap is not None:
        mcp_obj = json.loads(mcp_bytes.decode("utf-8"))
        sidecar = mcp_obj.setdefault("mcpServers", {}).setdefault("sidecar", {})
        sidecar.setdefault("env", {})["APPRENTICE_WIRE_CAP_BYTES"] = str(eff_wire_cap)
        mcp_bytes = (json.dumps(mcp_obj, indent=2) + "\n").encode("utf-8")

    files: dict[str, bytes] = {
        "plugin.json": plugin_json_bytes,
        "rules/AGENTS.md": agents_bytes,
        "skills/apprentice/SKILL.md": skill_bytes,
        "mcp_config.json": mcp_bytes,
    }

    if kind == "antigravity":
        files["hooks.json"] = _render_template_json(
            plugin_dir / "hooks.json.template", repo_posix=repo_posix, py_bin=py_bin, hook_cmd=hook_cmd
        )
    elif kind == "claude":
        files["hooks.json"] = _render_template_json(
            plugin_dir / "claude_hooks.json.template", repo_posix=repo_posix, py_bin=py_bin, hook_cmd=hook_cmd
        )
    elif kind == "cursor":
        ver = str(plugin_meta.get("version") or _FALLBACK_VERSION)
        header = f"---\ndescription: Apprentice r{ver} local sidecar gate\nalwaysApply: true\n---\n\n"
        files["rules/apprentice.mdc"] = (header + agents_bytes.decode("utf-8")).encode("utf-8")

    digest = _compute_bundle_digest(files)
    manifest: dict[str, Any] = {
        "installer": "apprentice",
        "version": str(plugin_meta.get("version") or _FALLBACK_VERSION),
        "client": kind,
        "repo_root": repo_posix,
        "python_bin": py_bin,
        "git_sha": git_info["git_sha"],
        "bundle_digest": digest,
        "files": sorted([*files.keys(), MANIFEST_NAME]),
    }
    if eff_wire_cap is not None:
        manifest["wire_cap_bytes"] = eff_wire_cap
    files[MANIFEST_NAME] = (json.dumps(manifest, indent=2) + "\n").encode("utf-8")
    return files


def _compute_bundle_digest(files: dict[str, bytes]) -> str:
    """Compute a deterministic 12-hex SHA-256 digest over rendered bundle files (excluding manifest)."""
    h = hashlib.sha256()
    for rel in sorted(k for k in files if k != MANIFEST_NAME):
        h.update(rel.encode("utf-8"))
        h.update(b"\0")
        h.update(files[rel])
        h.update(b"\0")
    return h.hexdigest()[:12]


def _is_windows_store_python_stub(py_path: str) -> bool:
    norm = (py_path or "").strip().replace("\\", "/").lower()
    return "/microsoft/windowsapps/python" in norm


def _reject_python_stub(py_path: str) -> None:
    if _is_windows_store_python_stub(py_path):
        raise InstallSafetyError(
            f"[PYTHON_STUB_REJECTED] Refusing Microsoft Store Python alias stub: {py_path}. "
            "Use `py -3` or pass `--python <real python.exe>`."
        )


def _replace_file_with_retry(src: str, dst: Path, *, max_attempts: int = 12) -> None:
    """Atomically replace dst; on Windows WinError 5/32 sharing contention, retry with backoff."""
    _replace_with_win_retry(Path(src), dst, max_attempts=max_attempts, os_mod=os)


def _bundle_matches_disk(target: Path, bundle: dict[str, bytes]) -> bool:
    if not target.is_dir():
        return False
    expected_rels = set(bundle.keys())
    actual_rels: set[str] = set()
    for p in target.rglob("*"):
        if p.is_symlink():
            return False
        if p.is_file():
            actual_rels.add(p.relative_to(target).as_posix())
    if actual_rels != expected_rels:
        return False
    for rel, content in bundle.items():
        try:
            if (target / rel).read_bytes() != content:
                return False
        except OSError:
            return False
    return True


def install_bundle(
    kind: str,
    target_dir: str | Path,
    *,
    repo_root: Path = REPO_ROOT,
    python_bin: str | None = None,
    target_os: str | None = None,
    wire_cap_bytes: int | None = None,
    dry_run: bool = False,
    home: Path | None = None,
    cwd: Path | None = None,
) -> dict[str, Any]:
    """Install or update Apprentice in-place, preserving target_dir inode and never touching foreign dirs."""
    dst = validate_target_dir(target_dir, repo_root=repo_root, home=home, cwd=cwd, allow_missing=True)
    bundle = build_bundle(
        kind, repo_root=repo_root, python_bin=python_bin, target_os=target_os, wire_cap_bytes=wire_cap_bytes
    )

    if _bundle_matches_disk(dst, bundle):
        return {"status": "in_sync", "client": kind, "target": str(dst), "files": len(bundle)}

    if dry_run:
        return {"status": "dry_run", "client": kind, "target": str(dst), "files": sorted(bundle.keys())}

    dst.mkdir(parents=True, exist_ok=True)
    expected_files = {(dst / rel).resolve(strict=False) for rel in bundle}
    expected_dirs: set[Path] = {dst}
    for rel in bundle:
        cur = (dst / rel).parent
        while cur != dst and _is_within(cur, dst):
            expected_dirs.add(cur.resolve(strict=False))
            cur = cur.parent

    # Write/update all bundle files atomically first (inode of dst is never disturbed)
    for rel, content in bundle.items():
        out_p = dst / rel
        out_p.parent.mkdir(parents=True, exist_ok=True)
        if out_p.is_symlink():
            out_p.unlink()
        tmp_name: str | None = None
        try:
            with tempfile.NamedTemporaryFile(dir=out_p.parent, prefix=f".{out_p.name}.", suffix=".tmp", delete=False) as tf:
                tmp_name = tf.name
                tf.write(content)
            _replace_file_with_retry(tmp_name, out_p)
            tmp_name = None
        finally:
            if tmp_name is not None:
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass

    # Remove stale files/dirs strictly inside verified Apprentice-owned dst (bottom-up, never touching dst itself)
    removed: list[str] = []
    for p in sorted(dst.rglob("*"), key=lambda x: len(x.parts), reverse=True):
        res_p = p.resolve(strict=False)
        if p.is_symlink() or p.is_file():
            if res_p not in expected_files:
                p.unlink()
                removed.append(p.relative_to(dst).as_posix())
        elif p.is_dir() and res_p not in expected_dirs:
            try:
                p.rmdir()
            except OSError:
                shutil.rmtree(p)
            removed.append(p.relative_to(dst).as_posix() + "/")

    return {"status": "installed", "client": kind, "target": str(dst), "files": len(bundle), "removed": removed}


def uninstall_bundle(
    target_dir: str | Path,
    *,
    repo_root: Path = REPO_ROOT,
    dry_run: bool = False,
    home: Path | None = None,
    cwd: Path | None = None,
) -> dict[str, Any]:
    """Remove only manifest-tracked Apprentice files from a verified Apprentice install dir."""
    dst = validate_target_dir(target_dir, repo_root=repo_root, home=home, cwd=cwd, allow_missing=False)
    if not _is_apprentice_owned_dir(dst):
        raise InstallSafetyError(f"[UNINSTALL_BLOCKED] Target is not owned by Apprentice: {dst}")

    manifest_p = dst / MANIFEST_NAME
    default_tracked = [
        "plugin.json", "mcp_config.json", "hooks.json",
        "rules/AGENTS.md", "rules/apprentice.mdc", "skills/apprentice/SKILL.md", MANIFEST_NAME,
    ]
    tracked = default_tracked
    if manifest_p.is_file() and not manifest_p.is_symlink():
        try:
            mdata = json.loads(manifest_p.read_text(encoding="utf-8"))
            if isinstance(mdata, dict) and isinstance(mdata.get("files"), list):
                tracked = [str(f) for f in mdata["files"] if isinstance(f, str)] or default_tracked
        except (OSError, json.JSONDecodeError):
            tracked = default_tracked

    to_remove: list[Path] = []
    for rel in tracked:
        cand = (dst / rel).resolve(strict=False)
        if _is_within(cand, dst) and cand != dst and (cand.is_file() or cand.is_symlink()):
            to_remove.append(cand)

    if dry_run:
        return {"status": "dry_run_uninstall", "target": str(dst), "would_remove": [p.relative_to(dst).as_posix() for p in to_remove]}

    removed: list[str] = []
    for p in to_remove:
        p.unlink()
        removed.append(p.relative_to(dst).as_posix())

    for sub in ("skills/apprentice", "skills", "rules"):
        sp = dst / sub
        if sp.is_dir() and not sp.is_symlink() and not any(sp.iterdir()):
            sp.rmdir()
    if not any(dst.iterdir()):
        dst.rmdir()
    return {"status": "uninstalled", "target": str(dst), "removed": removed}


def _resolve_client_python(recorded: str | None, override: str | None) -> str:
    """Choose explicit --python override, else valid non-stub recorded python_bin, else current interpreter."""
    if override and override.strip():
        cand = override.strip()
        _reject_python_stub(cand)
        return cand
    if recorded and recorded.strip():
        rec = recorded.strip()
        if not _is_windows_store_python_stub(rec) and Path(rec).is_file():
            return rec
    return sys.executable


def _read_repo_version(repo_root: Path = REPO_ROOT) -> str:
    try:
        meta = json.loads((repo_root / "plugin" / "plugin.json").read_text(encoding="utf-8"))
        val = str(meta.get("version") or "").strip()
        return val or _FALLBACK_VERSION
    except (OSError, json.JSONDecodeError, AttributeError):
        return _FALLBACK_VERSION


def inspect_installs(
    *,
    repo_root: Path = REPO_ROOT,
    python_bin: str | None = None,
    target_os: str | None = None,
    wire_cap_bytes: int | None = None,
    clear_wire_cap: bool = False,
    home: Path | None = None,
    cwd: Path | None = None,
) -> dict[str, Any]:
    """Read-only inventory of repo provenance and all Apprentice-owned client installs on this machine."""
    explicit_cap = None if clear_wire_cap else _normalize_wire_cap(wire_cap_bytes)
    repo_version = _read_repo_version(repo_root)
    git_info = _probe_repo_git(repo_root)
    installed: list[dict[str, Any]] = []

    for c in ("antigravity", "claude", "cursor", "generic", "pi"):
        dst = _default_target(c, home=home, cwd=cwd)
        if not dst.exists() or dst.is_symlink() or _has_symlink_component(dst) or not _is_apprentice_owned_dir(dst):
            continue
        mdata: dict[str, Any] = {}
        mp = dst / MANIFEST_NAME
        if mp.is_file() and not mp.is_symlink():
            try:
                raw_m = json.loads(mp.read_text(encoding="utf-8"))
                if isinstance(raw_m, dict):
                    mdata = raw_m
            except (OSError, json.JSONDecodeError):
                mdata = {}
        pj_ver = "unknown"
        try:
            pj_raw = json.loads((dst / "plugin.json").read_text(encoding="utf-8"))
            if isinstance(pj_raw, dict) and pj_raw.get("version"):
                pj_ver = str(pj_raw["version"])
        except (OSError, json.JSONDecodeError):
            pass

        rec_py = str(mdata.get("python_bin") or "").strip() or None
        eff_py = _resolve_client_python(rec_py, python_bin)
        try:
            rec_cap = _normalize_wire_cap(mdata.get("wire_cap_bytes"))
        except InstallSafetyError:
            rec_cap = None
        eff_cap = None if clear_wire_cap else (explicit_cap if explicit_cap is not None else rec_cap)
        expected = build_bundle(
            c, repo_root=repo_root, python_bin=eff_py, target_os=target_os, wire_cap_bytes=eff_cap
        )
        exp_manifest = json.loads(expected[MANIFEST_NAME].decode("utf-8"))
        in_sync = _bundle_matches_disk(dst, expected)
        sync_diff: list[str] = []
        if not in_sync:
            if mdata.get("repo_root") != exp_manifest["repo_root"]:
                sync_diff.append("repo_root")
            if rec_py != exp_manifest["python_bin"]:
                sync_diff.append("python_bin")
            if rec_cap != exp_manifest.get("wire_cap_bytes"):
                sync_diff.append("wire_cap_bytes")
            if mdata.get("bundle_digest") != exp_manifest["bundle_digest"]:
                sync_diff.append("bundle_files")
            if not sync_diff:
                sync_diff.append("disk_drift")
        installed.append(
            {
                "client": c,
                "target": dst.resolve(strict=False).as_posix(),
                "installed_version": pj_ver if pj_ver != "unknown" else str(mdata.get("version") or "unknown"),
                "installed_repo_root": mdata.get("repo_root"),
                "installed_python_bin": rec_py,
                "installed_wire_cap_bytes": rec_cap,
                "installed_git_sha": mdata.get("git_sha"),
                "installed_bundle_digest": mdata.get("bundle_digest"),
                "repo_bundle_digest": exp_manifest["bundle_digest"],
                "in_sync": in_sync,
                "sync_diff": sync_diff,
            }
        )

    return {
        "repo_root": repo_root.resolve(strict=False).as_posix(),
        "repo_version": repo_version,
        "install_method": git_info["install_method"],
        "git_sha": git_info["git_sha"],
        "git_branch": git_info["git_branch"],
        "git_tag": git_info["git_tag"],
        "worktree_dirty": git_info["worktree_dirty"],
        "dirty_files": git_info["dirty_files"],
        "installed_clients": installed,
    }


def sync_installed_bundles(
    *,
    repo_root: Path = REPO_ROOT,
    python_bin: str | None = None,
    target_os: str | None = None,
    wire_cap_bytes: int | None = None,
    clear_wire_cap: bool = False,
    dry_run: bool = False,
    home: Path | None = None,
    cwd: Path | None = None,
) -> dict[str, Any]:
    """Re-sync every detected Apprentice-owned client install, preserving recorded Python paths & wire caps."""
    explicit_cap = None if clear_wire_cap else _normalize_wire_cap(wire_cap_bytes)
    info = inspect_installs(
        repo_root=repo_root,
        python_bin=python_bin,
        target_os=target_os,
        wire_cap_bytes=explicit_cap,
        clear_wire_cap=clear_wire_cap,
        home=home,
        cwd=cwd,
    )
    clients = info["installed_clients"]
    if not clients:
        return {
            "status": "no_installed_clients",
            "repo_version": info["repo_version"],
            "results": [],
        }
    results: list[dict[str, Any]] = []
    for entry in clients:
        eff_py = _resolve_client_python(entry.get("installed_python_bin"), python_bin)
        eff_cap = None if clear_wire_cap else (
            explicit_cap if explicit_cap is not None else entry.get("installed_wire_cap_bytes")
        )
        res = install_bundle(
            entry["client"],
            entry["target"],
            repo_root=repo_root,
            python_bin=eff_py,
            target_os=target_os,
            wire_cap_bytes=eff_cap,
            dry_run=dry_run,
            home=home,
            cwd=cwd,
        )
        results.append(res)
    return {
        "status": "dry_run" if dry_run else "synced",
        "repo_version": info["repo_version"],
        "results": results,
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="install.py",
        description=f"Apprentice r{_read_repo_version()} Safe Cross-Platform Installer (Linux / macOS / Windows)",
    )
    p.add_argument("--client", "--host", dest="client", choices=VALID_CLIENTS, default="antigravity", help="Target AI client/host.")
    p.add_argument("--target", dest="target_opt", default="", help="Optional custom target directory.")
    p.add_argument("target_pos", nargs="?", default="", help="Optional positional custom target directory.")
    p.add_argument("--python", dest="python_bin", default="", help="Explicit Python 3.10+ binary path.")
    p.add_argument(
        "--wire-cap",
        dest="wire_cap",
        type=int,
        default=None,
        help="Optional portable APPRENTICE_WIRE_CAP_BYTES override in mcp_config.json (4096..65536, or 0 to clear).",
    )
    p.add_argument("--bundle", action="store_true", help="Build and print JSON bundle inventory without modifying disk.")
    p.add_argument("--uninstall", action="store_true", help="Safely remove Apprentice-owned files from target.")
    p.add_argument("--inspect", action="store_true", help="Read-only JSON inventory of repo & installed Apprentice clients.")
    p.add_argument("--sync-installed", action="store_true", help="Re-sync all currently installed Apprentice clients in-place.")
    p.add_argument("--dry-run", action="store_true", help="Preview actions without modifying disk.")
    p.add_argument("--os", dest="target_os", choices=("posix", "windows"), default=None, help=argparse.SUPPRESS)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.target_opt and args.target_pos:
        sys.stderr.write("[ERROR] Specify either --target or positional TARGET_DIR, not both.\n")
        return 2
    custom_target = (args.target_opt or args.target_pos or "").strip()
    if args.inspect and (args.uninstall or args.sync_installed or args.bundle):
        sys.stderr.write("[ERROR] --inspect cannot be combined with --uninstall, --sync-installed, or --bundle.\n")
        return 2
    if args.bundle and (args.uninstall or args.sync_installed or custom_target):
        sys.stderr.write("[ERROR] --bundle cannot be combined with --uninstall, --sync-installed, or a custom TARGET_DIR.\n")
        return 2
    if args.sync_installed and (args.uninstall or custom_target):
        sys.stderr.write("[ERROR] --sync-installed cannot be combined with --uninstall or a custom TARGET_DIR.\n")
        return 2
    if args.client == "all" and custom_target:
        sys.stderr.write("[ERROR] Custom TARGET_DIR cannot be combined with --client all.\n")
        return 2

    explicit_py = (args.python_bin or os.environ.get("APPRENTICE_PYTHON") or "").strip() or None
    py_bin = explicit_py or sys.executable
    clear_wire_cap = args.wire_cap == 0
    try:
        wire_cap = None if clear_wire_cap else _normalize_wire_cap(args.wire_cap)
    except InstallSafetyError as exc:
        sys.stderr.write(f"[ERROR] {exc}\n")
        return 1

    if args.bundle:
        clients = ["antigravity", "claude", "cursor"] if args.client == "all" else [args.client]
        ver = _read_repo_version()
        out_bundles: list[dict[str, Any]] = []
        try:
            for c in clients:
                b = build_bundle(c, python_bin=py_bin, target_os=args.target_os, wire_cap_bytes=wire_cap)
                mf = json.loads(b[MANIFEST_NAME].decode("utf-8"))
                out_bundles.append({
                    "client": c,
                    "version": ver,
                    "repo_root": mf["repo_root"],
                    "python_bin": mf["python_bin"],
                    "wire_cap_bytes": mf.get("wire_cap_bytes"),
                    "bundle_digest": mf["bundle_digest"],
                    "file_count": len(b),
                    "total_bytes": sum(len(v) for v in b.values()),
                    "files": {k: len(v) for k, v in sorted(b.items())},
                })
        except InstallSafetyError as exc:
            sys.stderr.write(f"[ERROR] {exc}\n")
            return 1
        print(json.dumps(out_bundles[0] if len(out_bundles) == 1 else {"bundles": out_bundles}, indent=2))
        return 0

    if args.inspect:
        try:
            info = inspect_installs(
                python_bin=explicit_py,
                target_os=args.target_os,
                wire_cap_bytes=wire_cap,
                clear_wire_cap=clear_wire_cap,
            )
        except InstallSafetyError as exc:
            sys.stderr.write(f"[ERROR] {exc}\n")
            return 1
        print(json.dumps(info, indent=2))
        return 0

    if args.sync_installed:
        try:
            sync_res = sync_installed_bundles(
                python_bin=explicit_py,
                target_os=args.target_os,
                wire_cap_bytes=wire_cap,
                clear_wire_cap=clear_wire_cap,
                dry_run=args.dry_run,
            )
        except InstallSafetyError as exc:
            sys.stderr.write(f"[ERROR] {exc}\n")
            return 1
        if sync_res["status"] == "no_installed_clients":
            sys.stderr.write(
                "[ERROR] No installed Apprentice clients found in default locations. "
                "Install explicitly with --client <antigravity|claude|cursor|generic|all>.\n"
            )
            return 1
        ver = sync_res["repo_version"]
        for r in sync_res["results"]:
            if r["status"] == "in_sync":
                print(f"[OK] Apprentice r{ver} ({r['client']}) already in sync: {r['target']}")
            elif r["status"] == "dry_run":
                print(f"[DRY-RUN] Would sync Apprentice r{ver} ({r['client']}) to: {r['target']} ({len(r['files'])} files)")
            else:
                print(f"[OK] Synced Apprentice r{ver} ({r['client']}) to: {r['target']}")
        print(f"     Repo  : {REPO_ROOT}")
        return 0

    clients = ["antigravity", "claude", "cursor"] if args.client == "all" else [args.client]
    ver = _read_repo_version()

    try:
        for c in clients:
            dst = Path(custom_target) if custom_target else _default_target(c)
            if args.uninstall:
                res = uninstall_bundle(dst, dry_run=args.dry_run)
                print(f"[OK] {res['status']} Apprentice r{ver} ({c}): {res['target']}")
            else:
                res = install_bundle(
                    c,
                    dst,
                    python_bin=py_bin,
                    target_os=args.target_os,
                    wire_cap_bytes=wire_cap,
                    dry_run=args.dry_run,
                )
                if res["status"] == "in_sync":
                    print(f"[OK] Apprentice r{ver} ({c}) already in sync: {res['target']}")
                elif res["status"] == "dry_run":
                    print(f"[DRY-RUN] Would install Apprentice r{ver} ({c}) to: {res['target']} ({len(res['files'])} files)")
                else:
                    print(f"[OK] Installed Apprentice r{ver} ({c}) to: {res['target']}")
    except InstallSafetyError as exc:
        sys.stderr.write(f"[ERROR] {exc}\n")
        return 1

    if not args.uninstall:
        print(f"     Python: {py_bin} (pure stdlib, 0 venv required)")
        print(f"     Repo  : {REPO_ROOT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
