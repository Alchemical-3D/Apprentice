"""Bounded draft staging, fenced-code extraction, repo mirror, and smoke validation.

Extracted from `grounding.py` and `safety.py` so draft oracle validation, staging
isolation, and bwrap/read-only mirror execution live in one cohesive module.
"""
from __future__ import annotations

import ast
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path
from typing import Any

from ._fs_io import has_symlink_component, is_path_within, resolve_cache_base, safe_cwd
from ._proc_utils import (
    build_scrubbed_env as _build_scrubbed_env,
    current_user_tag,
    safe_subprocess_cwd,
    smoke_rlimits as _smoke_rlimits,
    split_cmd_tokens,
    subprocess_isolation_kwargs,
)
from ._text_safety import redact_extended_secrets
from .safety import SafetyFirewallError, inspect_path_security, load_forbidden_segments
from .validators import check_text_syntax

FENCED_BLOCK_RE = re.compile(r"```[a-zA-Z0-9_+-]*\s*\n(.*?)```", re.DOTALL)
ALLOWED_SMOKE_MODULES = frozenset({"unittest", "pytest"})
ALLOWED_PYTHON_BINS = frozenset({"python", "python3", "py", "python.exe", "python3.exe", "py.exe"})
_PY_LAUNCHER_VER_RE = re.compile(r"^-3(?:\.\d+)?(?:-\d+)?$")
_SMOKE_MIRROR_MAX_FILE_BYTES = 2 * 1024 * 1024
_SMOKE_MIRROR_MAX_TOTAL_BYTES = 16 * 1024 * 1024
_BWRAP_OK_CACHE: bool | None = None


def resolve_staging_dir(
    staging_dir: str | Path | None = None,
    *,
    repo_root: Path | None = None,
    user_tag_fn: Any = None,
) -> Path:
    """Validate and create a private isolated staging directory outside Git repos and bare TMPDIR."""
    raw_dir = Path(os.path.expanduser(str(staging_dir))) if staging_dir else (resolve_cache_base() / "staging")
    if has_symlink_component(raw_dir, cwd_fn=safe_cwd):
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
    forbid = load_forbidden_segments(repo_root) if repo_root is not None else None
    reason = inspect_path_security(res, forbidden_segments=forbid)
    if reason:
        raise SafetyFirewallError(f"[SAFETY_FIREWALL] {reason}")

    try:
        res.mkdir(parents=True, exist_ok=True)
    except OSError:
        if staging_dir:
            raise
        tag = (user_tag_fn or current_user_tag)()
        fb_raw = tmp_root / f"apprentice_staging_{tag}"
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


def extract_fenced_code(raw_text: str) -> str:
    """Extract outermost fenced block (safe for nested ``` inside Markdown) or strip unclosed fence."""
    text = (raw_text or "").strip()
    m_open = re.search(r"(?m)^(`{3,})[a-zA-Z0-9_+-]*[ \t]*\r?\n", text)
    if m_open:
        pre, ticks, body = text[:m_open.start()].strip(), m_open.group(1), text[m_open.end():]
        closes = list(re.finditer(rf"(?m)^[ \t]*{re.escape(ticks)}[ \t]*$", body))
        post = body[closes[-1].end():].strip() if closes else ""
        if (pre and re.search(r"(?m)^(?:#{1,6}\s|---\s*$|[-*]\s|\d+\.\s|\|\s)", pre)) or (post and re.search(r"(?m)^(?:#{1,6}\s|---\s*$|[-*]\s|\d+\.\s|\|\s)", post)):
            return text + "\n"
        if closes:
            return body[:closes[-1].start()].strip() + "\n"
        return re.sub(rf"\r?\n?{re.escape(ticks)}\s*$", "", body).strip() + "\n"
    m = FENCED_BLOCK_RE.search(text)
    return (m.group(1) if m else text).strip() + "\n"


def build_allowlisted_smoke_cmd(
    staged_path: Path,
    smoke_cmd: list[str] | str,
    *,
    split_fn: Any = None,
) -> tuple[list[str] | None, str | None]:
    """Allowlist smoke execution strictly to Python running staged_path or -m unittest/pytest."""
    if staged_path.suffix.lower() != ".py":
        return None, "[SMOKE_REJECTED] Only Python (.py) staged artifacts may run smoke_cmd."
    splitter = split_fn or split_cmd_tokens
    try:
        args = splitter(smoke_cmd) if isinstance(smoke_cmd, str) else [str(a) for a in smoke_cmd]
    except ValueError as exc:
        return None, f"[SMOKE_REJECTED] Invalid smoke_cmd syntax: {exc}"
    if not args:
        return [sys.executable, "-B", str(staged_path)], None

    bin_name = Path(args[0].replace("\\", "/")).name.lower()
    if bin_name in ALLOWED_PYTHON_BINS:
        args = args[1:]
        if bin_name in {"py", "py.exe"} and args and _PY_LAUNCHER_VER_RE.match(args[0]):
            args = args[1:]
        while args and args[0] in {"-B", "-u", "-I"}:
            args = args[1:]
    if not args:
        return [sys.executable, "-B", str(staged_path)], None

    if args[0] == "-m":
        if len(args) < 2 or args[1] not in ALLOWED_SMOKE_MODULES:
            mod = args[1] if len(args) >= 2 else ""
            return None, f"[SMOKE_REJECTED] Disallowed python -m module {mod!r} (allowed: unittest, pytest)."
        mod_name = args[1]
        is_disc = mod_name == "unittest" and "discover" in args[2:]
        extra: list[str] = []
        take_val = False
        for a in args[2:]:
            if take_val:
                extra.append(a)
                take_val = False
                continue
            if is_disc:
                if a in {"-k"}:
                    extra.append(a)
                    take_val = True
                elif a in {"-v", "--verbose", "-f", "--failfast", "-c", "--catch", "-b", "--buffer", "-q", "--quiet", "--locals"} or a.startswith("-k="):
                    extra.append(a)
                continue
            tok = a.replace("{file}", staged_path.name)
            if mod_name == "pytest" and "::" in tok and Path(tok.split("::", 1)[0].replace("\\", "/")).name == staged_path.name:
                tok = f"{staged_path.name}::{tok.split('::', 1)[1]}"
            elif Path(tok.replace("\\", "/")).name == staged_path.name or (mod_name == "unittest" and tok.endswith(f".{staged_path.stem}")):
                tok = staged_path.name
            extra.append(tok)
        has_target = any(x in {staged_path.name, str(staged_path)} or x.startswith((f"{staged_path.stem}.", f"{staged_path.name}::")) for x in extra)
        if not has_target:
            extra.append(staged_path.name)
        return [sys.executable, "-B", "-m", mod_name, *extra], None

    if args[0] in {"-c", "-e"}:
        return None, "[SMOKE_REJECTED] Inline code flags (-c/-e) are forbidden in smoke_cmd."
    if args[0] in {"{file}", str(staged_path), staged_path.name} or Path(args[0].replace("\\", "/")).name == staged_path.name:
        return [sys.executable, "-B", str(staged_path), *[a.replace("{file}", str(staged_path)) for a in args[1:]]], None
    if args[0].startswith("-"):
        return [sys.executable, "-B", str(staged_path), *args], None
    return None, f"[SMOKE_REJECTED] Arbitrary executable {args[0]!r} is forbidden in smoke_cmd."


def scrubbed_smoke_env(stage_dir: Path, repo_root: Path | None) -> dict[str, str]:
    """Build a secret-free minimal environment for executing Python checks/smoke commands."""
    return _build_scrubbed_env(repo_root, isolated_home=stage_dir, include_cache_dir=False)


def get_win_create_junction() -> Any:
    """Return CPython's Windows _winapi.CreateJunction if available, else None."""
    try:
        import _winapi  # type: ignore[import-not-found]
        return getattr(_winapi, "CreateJunction", None)
    except ImportError:
        return None


def unlink_smoke_junctions(junctions: list[Path]) -> None:
    """Remove any created Windows directory junctions prior to TemporaryDirectory teardown."""
    for j in reversed(junctions):
        try:
            os.rmdir(j)
        except OSError:
            try:
                j.unlink()
            except OSError:
                pass
    junctions.clear()


def _bwrap_ro_available() -> bool:
    """Probe Linux bwrap kernel RO-bind availability once (cached; safe under nested sandboxes)."""
    global _BWRAP_OK_CACHE
    if _BWRAP_OK_CACHE is not None:
        return _BWRAP_OK_CACHE
    bw = shutil.which("bwrap") if os.name == "posix" else None
    try:
        _BWRAP_OK_CACHE = bool(
            bw and subprocess.run(
                [bw, "--ro-bind", "/", "/", "--", "/bin/true"],
                capture_output=True, timeout=3, check=False, **subprocess_isolation_kwargs(),
            ).returncode == 0
        )
    except (OSError, subprocess.TimeoutExpired):
        _BWRAP_OK_CACHE = False
    return _BWRAP_OK_CACHE


def _copy_ro_file(src: Path, dst: Path) -> None:
    shutil.copy2(src, dst)
    try:
        os.chmod(dst, 0o444)
    except OSError:
        pass


def populate_smoke_mirror(
    repo_root: Path,
    mroot: Path,
    target_rel: str,
    staged_path: Path,
    *,
    cleanup_junctions: list[Path] | None = None,
    readonly_copy: bool = False,
    get_junction_fn: Any = None,
) -> Path | None:
    """Build an ephemeral repo mirror at staged_path's real relative depth (never exposes .git/secrets/escapes)."""
    raw = Path(target_rel)
    repo_res = repo_root.resolve(strict=False)
    try:
        rel = raw.resolve(strict=False).relative_to(repo_res) if raw.is_absolute() else raw
    except ValueError:
        return None
    if rel.is_absolute() or not rel.parts or ".." in rel.parts or any(p.lower() == ".git" for p in rel.parts) or rel.name != staged_path.name:
        return None
    local_junctions: list[Path] = []
    symlink_ok = True
    copied_bytes = 0
    forbid = load_forbidden_segments(repo_res)
    junc_getter = get_junction_fn or get_win_create_junction
    try:
        cur_src, cur_dst = repo_res, mroot
        for i, part in enumerate(rel.parts):
            if cur_src.is_dir():
                for idx, ent in enumerate(cur_src.iterdir()):
                    if idx >= 512:
                        break
                    if ent.name == part or ent.name.lower() == ".git" or inspect_path_security(ent, forbidden_segments=forbid) is not None:
                        continue
                    if not is_path_within(ent.resolve(strict=False), repo_res):
                        continue
                    dst_ent = cur_dst / ent.name
                    if readonly_copy:
                        if ent.is_file() and not ent.is_symlink():
                            sz = ent.stat().st_size
                            if sz <= _SMOKE_MIRROR_MAX_FILE_BYTES and copied_bytes + sz <= _SMOKE_MIRROR_MAX_TOTAL_BYTES:
                                _copy_ro_file(ent, dst_ent)
                                copied_bytes += sz
                            continue
                        if ent.is_dir() and not ent.is_symlink():
                            def _copy_ro(sd: Path, dd: Path) -> None:
                                nonlocal copied_bytes
                                dd.mkdir(parents=True, exist_ok=True)
                                for ci, ch in enumerate(sd.iterdir()):
                                    if (
                                        ci >= 512 or ch.is_symlink()
                                        or ch.name in {".git", "__pycache__", ".pytest_cache"}
                                        or inspect_path_security(ch, forbidden_segments=forbid) is not None
                                        or not is_path_within(ch.resolve(strict=False), repo_res)
                                    ):
                                        continue
                                    tc = dd / ch.name
                                    if ch.is_dir():
                                        _copy_ro(ch, tc)
                                    elif ch.is_file() and (csz := ch.stat().st_size) <= _SMOKE_MIRROR_MAX_FILE_BYTES and copied_bytes + csz <= _SMOKE_MIRROR_MAX_TOTAL_BYTES:
                                        _copy_ro_file(ch, tc)
                                        copied_bytes += csz
                            _copy_ro(ent, dst_ent)
                            continue
                    if symlink_ok:
                        try:
                            os.symlink(ent, dst_ent, target_is_directory=ent.is_dir())
                            continue
                        except OSError as exc:
                            if getattr(exc, "winerror", None) != 1314:
                                raise
                            symlink_ok = False
                    if ent.is_dir():
                        create_junction = junc_getter()
                        if create_junction is None:
                            raise OSError("Windows CreateJunction fallback unavailable")
                        create_junction(str(ent), str(dst_ent))
                        local_junctions.append(dst_ent)
                        if cleanup_junctions is not None:
                            cleanup_junctions.append(dst_ent)
                    elif ent.is_file():
                        sz = ent.stat().st_size
                        if sz <= _SMOKE_MIRROR_MAX_FILE_BYTES and copied_bytes + sz <= _SMOKE_MIRROR_MAX_TOTAL_BYTES:
                            shutil.copy2(ent, dst_ent)
                            copied_bytes += sz
            if i < len(rel.parts) - 1:
                cur_src, cur_dst = cur_src / part, cur_dst / part
                cur_dst.mkdir(parents=True, exist_ok=True)
        dst = cur_dst / rel.name
        dst.write_bytes(staged_path.read_bytes())
        return dst
    except OSError:
        unlink_smoke_junctions(local_junctions)
        if cleanup_junctions is not None:
            cleanup_junctions.clear()
        return None


def validate_staged_file(
    staged_path: Path,
    *,
    smoke_cmd: list[str] | str | None = None,
    repo_root: Path | None = None,
    target_rel: str | None = None,
    timeout_s: float = 20.0,
    staged_text: str | None = None,
) -> dict[str, Any]:
    """Run deterministic syntax validation + allowlisted, env-scrubbed smoke check on a staged artifact."""
    result: dict[str, Any] = {"syntax_ok": True, "syntax_error": None, "smoke": None}
    suffix = staged_path.suffix.lower()

    if suffix in {".py", ".json"}:
        txt = staged_text if staged_text is not None else staged_path.read_text(encoding="utf-8")
        if (err := check_text_syntax(txt, suffix, str(staged_path))) is not None:
            ln, msg = err
            return {**result, "syntax_ok": False, "syntax_error": f"Line {ln}: {msg}" if suffix == ".py" else f"{msg}: line {ln}"}
    elif suffix == ".md":
        md_txt = staged_text if staged_text is not None else staged_path.read_text(encoding="utf-8", errors="replace")
        if not md_txt.strip():
            return {**result, "syntax_ok": False, "syntax_error": "Empty markdown draft"}
        if len(re.findall(r"(?m)^[ \t]*```", md_txt)) % 2 == 1:
            return {**result, "syntax_ok": False, "syntax_error": "Unclosed markdown code fence (possible truncation)"}

    if smoke_cmd:
        with ExitStack() as stack:
            exec_path, mirror_root = staged_path, None
            if target_rel and repo_root is not None and repo_root.is_dir():
                try:
                    td = Path(stack.enter_context(tempfile.TemporaryDirectory(dir=staged_path.parent, prefix=".smoke_")))
                    smoke_junctions: list[Path] = []
                    stack.callback(unlink_smoke_junctions, smoke_junctions)
                    use_bwrap = _bwrap_ro_available()
                    if (mir := populate_smoke_mirror(repo_root, td, target_rel, staged_path, cleanup_junctions=smoke_junctions, readonly_copy=(not use_bwrap))) is not None:
                        exec_path, mirror_root = mir, td
                except OSError:
                    pass
            cmd, reject_reason = build_allowlisted_smoke_cmd(exec_path, smoke_cmd)
            if reject_reason or not cmd:
                result["smoke"] = {"ran": False, "ok": False, "returncode": -1, "elapsed_s": 0.0, "stdout": "", "stderr": reject_reason or "[SMOKE_REJECTED] Disallowed smoke_cmd."}
                return result
            env = scrubbed_smoke_env(staged_path.parent, repo_root)
            if mirror_root is not None:
                env["PYTHONPATH"] = f"{mirror_root}{os.pathsep}{env.get('PYTHONPATH', '')}".rstrip(os.pathsep)
            is_mod_cmd = len(cmd) >= 3 and cmd[2] == "-m"
            base_root = mirror_root or repo_root
            run_cwd = exec_path.parent if (is_mod_cmd or base_root is None or not base_root.is_dir()) else base_root
            t0 = time.perf_counter()
            try:
                run_cmd = (
                    [*cmd[:4], "--locals", *cmd[4:]]
                    if (len(cmd) >= 4 and cmd[2] == "-m" and cmd[3] == "unittest" and "--locals" not in cmd)
                    else list(cmd)
                )
                eff_cmd = list(run_cmd)
                if _bwrap_ro_available() and base_root is not None and base_root.is_dir():
                    sp_dir = str(staged_path.parent.resolve())
                    rb_dir = str(repo_root.resolve()) if (repo_root is not None and repo_root.is_dir()) else None
                    bw = [shutil.which("bwrap") or "bwrap", "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc", "--tmpfs", "/tmp", "--bind", sp_dir, sp_dir, "--unshare-net"]
                    eff_cmd = bw + (["--ro-bind", rb_dir, rb_dir] if (rb_dir and rb_dir != sp_dir) else []) + ["--", *run_cmd]
                proc = subprocess.run(
                    eff_cmd, cwd=safe_subprocess_cwd(run_cwd), env=env, capture_output=True,
                    text=True, encoding="utf-8", errors="replace", timeout=timeout_s,
                    check=False, preexec_fn=_smoke_rlimits(timeout_s), **subprocess_isolation_kwargs(),
                )
                vacuous_zero = bool(("unittest" in cmd) and re.search(r"\bRan 0 tests\b", f"{proc.stdout}\n{proc.stderr}"))
                raw_err = redact_extended_secrets(proc.stderr.strip())
                if proc.returncode != 0 and len(raw_err) > 1600:
                    raw_err = "\n".join((ln[:320] + "... [truncated]" if len(ln) > 320 else ln) for ln in raw_err.splitlines())
                err_txt = raw_err[-1600:]
                if vacuous_zero and "[VACUOUS_TEST]" not in err_txt:
                    err_txt = (err_txt + "\n[VACUOUS_TEST] unittest ran 0 tests; define unittest.TestCase test_* methods.").strip()[-1600:]
                result["smoke"] = {
                    "ran": True, "ok": (proc.returncode == 0) and not vacuous_zero,
                    "returncode": proc.returncode, "elapsed_s": round(time.perf_counter() - t0, 3),
                    "stdout": redact_extended_secrets(proc.stdout.strip())[-1200:], "stderr": err_txt,
                }
            except (subprocess.TimeoutExpired, OSError) as exc:
                is_to = isinstance(exc, subprocess.TimeoutExpired)
                result["smoke"] = {
                    "ran": True, "ok": False, "returncode": -1,
                    "elapsed_s": timeout_s if is_to else round(time.perf_counter() - t0, 3),
                    "stderr": f"Smoke command timed out after {timeout_s}s." if is_to else f"Smoke command failed: {redact_extended_secrets(str(exc))}",
                }
    return result


_PROMPT_IDENT_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]{1,64}\b")


def _dotted_mod(fp: Path, repo_root: Path | None) -> str:
    if repo_root is None:
        return fp.stem
    try:
        parts = list(fp.resolve(strict=False).relative_to(repo_root.resolve(strict=False)).parts)
    except ValueError:
        return fp.stem
    if not parts:
        return fp.stem
    parts = parts[:-1] if parts[-1] == "__init__.py" else [*parts[:-1], parts[-1].removesuffix(".py")]
    return ".".join(p for p in parts if p)


def _resolve_rel_py(base_file: Path, level: int, module: str) -> Path | None:
    anchor = base_file.parent
    for _ in range(max(0, level - 1)):
        anchor = anchor.parent
    parts = [p for p in (module or "").split(".") if p]
    cands = [anchor / "__init__.py"] if not parts else [anchor.joinpath(*parts[:-1], parts[-1] + ".py"), anchor.joinpath(*parts, "__init__.py")]
    return next((c for c in cands if c.is_file()), None)


def resolve_facade_reexports(
    context_items: list[tuple[Path, tuple[int, int] | None]],
    prompt: str,
    repo_root: Path | None,
    *,
    max_hops: int = 2,
    max_chars: int = 5200,
) -> tuple[str, dict[tuple[str, str], tuple[str, str]]]:
    """Single-pass <=2-hop AST re-export resolver returning (prompt_context_str, origin_to_facade_map)."""
    if not context_items:
        return "", {}
    want = set(_PROMPT_IDENT_RE.findall(prompt or ""))
    forbid = load_forbidden_segments(repo_root)
    repo_res = repo_root.resolve(strict=False) if repo_root is not None else None
    file_cache: dict[Path, tuple[list[str], ast.Module | None]] = {}
    reexport_map: dict[tuple[str, str], tuple[str, str]] = {}
    chunks: list[str] = []
    used = 0
    seen_ctx: set[tuple[str, str]] = set()

    def _load(p: Path) -> tuple[list[str], ast.Module | None]:
        if p not in file_cache:
            try:
                raw = p.read_text(encoding="utf-8", errors="replace")
                file_cache[p] = (raw.splitlines(), ast.parse(raw))
            except (OSError, SyntaxError):
                file_cache[p] = ([], None)
        return file_cache[p]

    def _safe_origin(cand: Path | None) -> Path | None:
        if cand is None or has_symlink_component(cand, cwd_fn=safe_cwd):
            return None
        res = cand.resolve(strict=False)
        if (repo_res is not None and not is_path_within(res, repo_res)) or inspect_path_security(res, forbidden_segments=forbid):
            return None
        return res

    def _walk(cur_fp: Path, pub_mod: str, exported: str, sym: str, hops_left: int, seen_p: set[Path], need_body: bool) -> tuple[str, Path] | None:
        if cur_fp in seen_p:
            return None
        seen_p.add(cur_fp)
        lines, tree = _load(cur_fp)
        if tree is None:
            return None
        if need_body:
            for node in tree.body:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name == sym:
                    end_ln = min(getattr(node, "end_lineno", None) or (node.lineno + 44), node.lineno + 44)
                    return "\n".join(lines[node.lineno - 1 : end_ln]), cur_fp
                if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == sym for t in node.targets):
                    end_ln = min(getattr(node, "end_lineno", None) or node.lineno, node.lineno + 15)
                    return "\n".join(lines[node.lineno - 1 : end_ln]), cur_fp
        if hops_left <= 0:
            return None
        for node in tree.body:
            if not isinstance(node, ast.ImportFrom) or node.level < 1 or not node.module:
                continue
            for alias in node.names:
                if alias.name == "*" or (alias.asname or alias.name) != sym:
                    continue
                nxt = _safe_origin(_resolve_rel_py(cur_fp, node.level, node.module))
                if nxt is None:
                    continue
                nxt_mod = _dotted_mod(nxt, repo_root)
                if nxt_mod != pub_mod:
                    reexport_map.setdefault((nxt_mod, alias.name), (pub_mod, exported))
                if found := _walk(nxt, pub_mod, exported, alias.name, hops_left - 1, seen_p, need_body):
                    return found
        return None

    for fp, _sl in context_items:
        if fp.suffix.lower() != ".py" or not fp.is_file():
            continue
        _lines, tree = _load(fp)
        if tree is None:
            continue
        defined_here = {n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))}
        pub_mod = _dotted_mod(fp, repo_root)
        for node in tree.body:
            if not isinstance(node, ast.ImportFrom) or node.level < 1 or not node.module:
                continue
            nxt = _safe_origin(_resolve_rel_py(fp, node.level, node.module))
            if nxt is None:
                continue
            nxt_mod = _dotted_mod(nxt, repo_root)
            for alias in node.names:
                if alias.name == "*":
                    continue
                exported = alias.asname or alias.name
                if exported.startswith("_") or exported in defined_here:
                    continue
                if nxt_mod != pub_mod:
                    reexport_map.setdefault((nxt_mod, alias.name), (pub_mod, exported))
                need_body = (exported in want) and (max_chars > 0) and ((pub_mod, exported) not in seen_ctx)
                found = _walk(nxt, pub_mod, exported, alias.name, max_hops - 1, {fp.resolve(strict=False)}, need_body)
                if found and need_body:
                    body, origin_fp = found
                    block = f"# [PUBLIC FACADE `{pub_mod}.{exported}` — import from `{pub_mod}`, NEVER from `{_dotted_mod(origin_fp, repo_root)}`]\n{body}"
                    if used + len(block) + 2 <= max_chars:
                        seen_ctx.add((pub_mod, exported))
                        chunks.append(block)
                        used += len(block) + 2
    return "\n\n".join(chunks), reexport_map


def check_facade_import_leaks(
    code_text: str,
    *,
    reexport_map: dict[tuple[str, str], tuple[str, str]],
    prompt: str = "",
) -> list[str]:
    """Fail-closed AST gate catching drafts that bypass a public facade to import from internal origin modules."""
    if not code_text.strip() or not reexport_map:
        return []
    try:
        tree = ast.parse(code_text)
    except SyntaxError:
        return []
    prompt_low = (prompt or "").lower()
    grouped: dict[tuple[str, str], list[str]] = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.ImportFrom) or not node.module:
            continue
        mod = node.module
        if mod.lower() in prompt_low or mod.replace(".", "/").lower() in prompt_low:
            continue
        for alias in node.names:
            if (hit := reexport_map.get((mod, alias.name))) is None:
                continue
            pub_mod, exported = hit
            if any(seg.startswith("_") for seg in mod.split(".")) or pub_mod.lower() in prompt_low or pub_mod.replace(".", "/").lower() in prompt_low:
                grouped.setdefault((mod, pub_mod), []).append(exported)
    return [
        f"[FACADE_IMPORT_LEAK] Imported {sorted(set(syms))} from internal module `{orig}`; import from public facade `{pub}` instead."
        for (orig, pub), syms in sorted(grouped.items())
    ]


def extract_draft_import_summary(code_text: str, *, max_items: int = 8) -> list[str]:
    """Return compact non-stdlib import summary lines for draft wire receipts."""
    try:
        tree = ast.parse(code_text)
    except SyntaxError:
        return []
    out: list[str] = []
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module and node.module.split(".")[0] not in sys.stdlib_module_names:
            out.append(f"imports: from {node.module} import {', '.join((a.asname or a.name) for a in node.names[:16])}")
        if len(out) >= max_items:
            break
    return out


def extract_draft_receipt_details(code_text: str) -> dict[str, Any]:
    """Single-pass AST receipt extractor for Python drafts (imports, test_methods, private_imports)."""
    try:
        tree = ast.parse(code_text)
    except SyntaxError:
        return {"imports": [], "test_methods": [], "private_imports": []}
    imports: list[str] = []
    private_imports: list[str] = []
    for node in tree.body:
        if isinstance(node, ast.Import):
            names = [f"{a.name} as {a.asname}" if a.asname else a.name for a in node.names[:12]]
            if len(imports) < 16:
                imports.append(f"import {', '.join(names)}")
            for a in node.names:
                if any(seg.startswith("_") for seg in a.name.split(".") if seg):
                    private_imports.append(a.name)
        elif isinstance(node, ast.ImportFrom):
            mod = ("." * node.level) + (node.module or "")
            names = [f"{a.name} as {a.asname}" if a.asname else a.name for a in node.names[:16]]
            if len(imports) < 16:
                imports.append(f"from {mod} import {', '.join(names)}")
            if node.module and any(seg.startswith("_") for seg in node.module.split(".") if seg):
                private_imports.append(node.module)
    tests_found: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_"):
            tests_found.append((int(getattr(node, "lineno", 0)), node.name))
    tests_found.sort(key=lambda pair: (pair[0], pair[1]))
    seen_t: set[str] = set()
    test_methods: list[str] = []
    for _, nm in tests_found:
        if nm not in seen_t:
            seen_t.add(nm)
            test_methods.append(nm)
            if len(test_methods) >= 64:
                break
    return {
        "imports": imports,
        "test_methods": test_methods,
        "private_imports": sorted(set(private_imports)),
    }
