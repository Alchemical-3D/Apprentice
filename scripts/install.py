#!/usr/bin/env python3
"""Apprentice r1.0.1 Safe Cross-Platform Installer (Linux / macOS / Windows).

Pure Python 3.10+ stdlib — 0 pip installs, 0 venvs, BOM-free UTF-8 JSON,
safe path quoting, dangerous-target firewall, inode-preserving in-place sync,
and manifest-tracked --uninstall.
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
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
MANIFEST_NAME = ".apprentice-manifest.json"
VALID_CLIENTS = ("antigravity", "claude", "cursor", "generic", "all")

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


def _is_within(child: Path, parent: Path) -> bool:
    try:
        child.resolve(strict=False).relative_to(parent.resolve(strict=False))
        return True
    except ValueError:
        return False


def _has_symlink_component(path: Path) -> bool:
    cur = path if path.is_absolute() else (Path.cwd() / path)
    os_roots = {Path("/"), Path("/var"), Path("/tmp"), Path("/etc")}
    for cand in (cur, *cur.parents):
        if cand in os_roots or cand.parent == cand:
            break
        if cand.is_symlink() or (hasattr(cand, "is_junction") and cand.is_junction()):
            return True
    return False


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


def build_bundle(
    kind: str,
    *,
    repo_root: Path = REPO_ROOT,
    python_bin: str | None = None,
    target_os: str | None = None,
) -> dict[str, bytes]:
    """Render all plugin bundle files in memory as BOM-free UTF-8 bytes."""
    eff_os = target_os or ("windows" if os.name == "nt" else "posix")
    py_bin = (python_bin or sys.executable).strip()
    if eff_os == "windows":
        py_bin = py_bin.replace("\\", "/")
    repo_posix = repo_root.resolve(strict=False).as_posix()
    plugin_dir = repo_root / "plugin"
    hook_cmd = _build_hook_command(repo_root, py_bin, target_os=eff_os)

    plugin_json_bytes = (plugin_dir / "plugin.json").read_bytes()
    plugin_meta = json.loads(plugin_json_bytes.decode("utf-8"))
    agents_bytes = (plugin_dir / "rules" / "AGENTS.md").read_bytes()
    skill_bytes = (plugin_dir / "skills" / "apprentice" / "SKILL.md").read_bytes()

    files: dict[str, bytes] = {
        "plugin.json": plugin_json_bytes,
        "rules/AGENTS.md": agents_bytes,
        "skills/apprentice/SKILL.md": skill_bytes,
        "mcp_config.json": _render_template_json(
            plugin_dir / "mcp_config.json.template", repo_posix=repo_posix, py_bin=py_bin
        ),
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
        header = "---\ndescription: Apprentice r1.0.1 local sidecar gate\nalwaysApply: true\n---\n\n"
        files["rules/apprentice.mdc"] = (header + agents_bytes.decode("utf-8")).encode("utf-8")

    manifest = {
        "installer": "apprentice",
        "version": str(plugin_meta.get("version") or "1.0.1"),
        "client": kind,
        "files": sorted([*files.keys(), MANIFEST_NAME]),
    }
    files[MANIFEST_NAME] = (json.dumps(manifest, indent=2) + "\n").encode("utf-8")
    return files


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
    dry_run: bool = False,
    home: Path | None = None,
    cwd: Path | None = None,
) -> dict[str, Any]:
    """Install or update Apprentice in-place, preserving target_dir inode and never touching foreign dirs."""
    dst = validate_target_dir(target_dir, repo_root=repo_root, home=home, cwd=cwd, allow_missing=True)
    bundle = build_bundle(kind, repo_root=repo_root, python_bin=python_bin, target_os=target_os)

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
            os.replace(tmp_name, out_p)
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


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="install.py",
        description="Apprentice r1.0.1 Safe Cross-Platform Installer (Linux / macOS / Windows)",
    )
    p.add_argument("--client", choices=VALID_CLIENTS, default="antigravity", help="Target AI client.")
    p.add_argument("--target", dest="target_opt", default="", help="Optional custom target directory.")
    p.add_argument("target_pos", nargs="?", default="", help="Optional positional custom target directory.")
    p.add_argument("--python", dest="python_bin", default="", help="Explicit Python 3.10+ binary path.")
    p.add_argument("--uninstall", action="store_true", help="Safely remove Apprentice-owned files from target.")
    p.add_argument("--dry-run", action="store_true", help="Preview actions without modifying disk.")
    p.add_argument("--os", dest="target_os", choices=("posix", "windows"), default=None, help=argparse.SUPPRESS)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.target_opt and args.target_pos:
        sys.stderr.write("[ERROR] Specify either --target or positional TARGET_DIR, not both.\n")
        return 2
    custom_target = (args.target_opt or args.target_pos or "").strip()
    if args.client == "all" and custom_target:
        sys.stderr.write("[ERROR] Custom TARGET_DIR cannot be combined with --client all.\n")
        return 2

    py_bin = (args.python_bin or os.environ.get("APPRENTICE_PYTHON") or sys.executable).strip()
    clients = ["antigravity", "claude", "cursor"] if args.client == "all" else [args.client]

    try:
        for c in clients:
            dst = Path(custom_target) if custom_target else _default_target(c)
            if args.uninstall:
                res = uninstall_bundle(dst, dry_run=args.dry_run)
                print(f"[OK] {res['status']} Apprentice r1.0.1 ({c}): {res['target']}")
            else:
                res = install_bundle(c, dst, python_bin=py_bin, target_os=args.target_os, dry_run=args.dry_run)
                if res["status"] == "in_sync":
                    print(f"[OK] Apprentice r1.0.1 ({c}) already in sync: {res['target']}")
                elif res["status"] == "dry_run":
                    print(f"[DRY-RUN] Would install Apprentice r1.0.1 ({c}) to: {res['target']} ({len(res['files'])} files)")
                else:
                    print(f"[OK] Installed Apprentice r1.0.1 ({c}) to: {res['target']}")
    except InstallSafetyError as exc:
        sys.stderr.write(f"[ERROR] {exc}\n")
        return 1

    if not args.uninstall:
        print(f"     Python: {py_bin} (pure stdlib, 0 venv required)")
        print(f"     Repo  : {REPO_ROOT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
