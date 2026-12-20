"""Module 5: Bounded File-Grounded Draft Engine (`apprentice_draft`).

Single consolidated, strictly acyclic module combining staging/mirror isolation,
deterministic oracle & smoke validation, 2-hop AST facade grounding, profiler-
calibrated async ETA guidance, bounded self-healing, and high-confidence receipts.
"""
from __future__ import annotations

import ast
import math
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import time
import uuid
from contextlib import ExitStack
from pathlib import Path
from typing import Any, Callable

from .backends import ModelProfile, mark_low_reasoning_unbounded, tier_effective_slots
from .extractors import AST_OUTLINE_SUFFIXES, build_code_outline, extract_failing_symbol_bodies as _extract_failing_symbol_bodies
from .foundation import (
    build_scrubbed_env as _build_scrubbed_env, ctx_safety_margin, current_user_tag,
    has_symlink_component, is_path_within, resolve_cache_base, safe_cwd, safe_subprocess_cwd,
    smoke_rlimits as _smoke_rlimits, split_cmd_tokens, subprocess_isolation_kwargs, unified_slot_cap,
)
from .planner import build_execution_plan, compute_call_timeout_s, compute_gate_wait_s, estimate_call_eta_s, estimate_tokens
from .safety import (
    SECRET_PATTERN_RE, SafetyFirewallError, inspect_path_security, load_forbidden_segments,
    redact_extended_secrets, redact_secrets, resolve_context_items,
)
from .sprint import record_telemetry_event
from .tiers import build_draft_system, get_tier_profile
from .validators import check_text_syntax
from .wire_budget import _compact_smoke_summary, _extract_smoke_test_count, measure_slim_wire_bytes

FENCED_BLOCK_RE = re.compile(r"```[a-zA-Z0-9_+-]*\s*\n(.*?)```", re.DOTALL)
ALLOWED_SMOKE_MODULES = frozenset({"unittest", "pytest"})
ALLOWED_PYTHON_BINS = frozenset({"python", "python3", "py", "python.exe", "python3.exe", "py.exe"})
_PY_LAUNCHER_VER_RE = re.compile(r"^-3(?:\.\d+)?(?:-\d+)?$")
_PROMPT_IDENT_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]{1,64}\b")
_MD_PROSE_RE = re.compile(r"(?m)^(?:#{1,6}\s|---\s*$|[-*]\s|\d+\.\s|\|\s)")
_UT_DISCOVER_FLAGS = frozenset({"-v", "--verbose", "-f", "--failfast", "-c", "--catch", "-b", "--buffer", "-q", "--quiet", "--locals"})
_MIRROR_SKIP_DIRS = frozenset({".git", "__pycache__", ".pytest_cache"})
_SMOKE_MIRROR_MAX_FILE_BYTES = 2 * 1024 * 1024
_SMOKE_MIRROR_MAX_TOTAL_BYTES = 16 * 1024 * 1024
_BWRAP_OK_CACHE: bool | None = None

DEFAULT_MAX_DRAFT_HEALS = 1
PRESMOKE_BONUS_HEAL = 1
DRAFT_HEAL_REASONING_EFFORT = "low"
DRAFT_EST_TOK_PER_LINE = 11.5
DRAFT_SYNC_PASS1_ETA_LIMIT_S = 22.0
DRAFT_SYNC_HEAL_BUDGET_FRACTION = 0.55


# ---------------------------------------------------------------------------
# Section 1: Staging Isolation, Fenced Extraction, Cross-OS Mirror & Smoke Gate
# ---------------------------------------------------------------------------

def resolve_staging_dir(
    staging_dir: str | Path | None = None, *, repo_root: Path | None = None, user_tag_fn: Any = None,
) -> Path:
    """Validate and create a private isolated staging directory outside Git repos and bare TMPDIR."""
    raw_dir = Path(os.path.expanduser(str(staging_dir))) if staging_dir else (resolve_cache_base() / "staging")
    if has_symlink_component(raw_dir, cwd_fn=safe_cwd):
        raise SafetyFirewallError(f"[STAGING_UNSAFE] Refusing symlink staging_dir or ancestor: {raw_dir}")
    res = raw_dir.resolve(strict=False)
    tmp_root = Path(tempfile.gettempdir()).resolve(strict=False)
    if res in {tmp_root, Path.home().resolve(strict=False)} or res.parent == res:
        raise SafetyFirewallError(f"[STAGING_UNSAFE] Refusing bare root/home/TMPDIR as staging_dir: {res}")
    if repo_root is not None and is_path_within(res, repo_root):
        raise SafetyFirewallError(f"[STAGING_UNSAFE] Staging dir must stay outside live repo {repo_root}: {res}")
    if reason := inspect_path_security(res, forbidden_segments=(load_forbidden_segments(repo_root) if repo_root is not None else None)):
        raise SafetyFirewallError(f"[SAFETY_FIREWALL] {reason}")
    try:
        res.mkdir(parents=True, exist_ok=True)
    except OSError:
        if staging_dir:
            raise
        fb_raw = tmp_root / f"apprentice_staging_{(user_tag_fn or current_user_tag)()}"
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
    if m_open := re.search(r"(?m)^(`{3,})[a-zA-Z0-9_+-]*[ \t]*\r?\n", text):
        pre, ticks, body = text[:m_open.start()].strip(), m_open.group(1), text[m_open.end():]
        closes = list(re.finditer(rf"(?m)^[ \t]*{re.escape(ticks)}[ \t]*$", body))
        post = body[closes[-1].end():].strip() if closes else ""
        if (pre and _MD_PROSE_RE.search(pre)) or (post and _MD_PROSE_RE.search(post)):
            return text + "\n"
        inner = body[:closes[-1].start()] if closes else re.sub(rf"\r?\n?{re.escape(ticks)}\s*$", "", body)
        return inner.strip() + "\n"
    m = FENCED_BLOCK_RE.search(text)
    return (m.group(1) if m else text).strip() + "\n"


def build_allowlisted_smoke_cmd(
    staged_path: Path, smoke_cmd: list[str] | str, *, split_fn: Any = None,
) -> tuple[list[str] | None, str | None]:
    """Allowlist smoke execution strictly to Python running staged_path or -m unittest/pytest."""
    if staged_path.suffix.lower() != ".py":
        return None, "[SMOKE_REJECTED] Only Python (.py) staged artifacts may run smoke_cmd."
    try:
        args = (split_fn or split_cmd_tokens)(smoke_cmd) if isinstance(smoke_cmd, str) else [str(a) for a in smoke_cmd]
    except ValueError as exc:
        return None, f"[SMOKE_REJECTED] Invalid smoke_cmd syntax: {exc}"
    if args and (bin_name := Path(args[0].replace("\\", "/")).name.lower()) in ALLOWED_PYTHON_BINS:
        args = args[1:]
        if bin_name in {"py", "py.exe"} and args and _PY_LAUNCHER_VER_RE.match(args[0]):
            args = args[1:]
        while args and args[0] in {"-B", "-u", "-I"}:
            args = args[1:]
    if not args:
        return [sys.executable, "-B", str(staged_path)], None
    if args[0] == "-m":
        if len(args) < 2 or args[1] not in ALLOWED_SMOKE_MODULES:
            return None, f"[SMOKE_REJECTED] Disallowed python -m module {args[1] if len(args) >= 2 else ''!r} (allowed: unittest, pytest)."
        mod_name, is_disc, extra, take_val = args[1], (args[1] == "unittest" and "discover" in args[2:]), [], False
        for a in args[2:]:
            if take_val:
                extra.append(a)
                take_val = False
            elif is_disc:
                if a == "-k":
                    extra.append(a)
                    take_val = True
                elif a in _UT_DISCOVER_FLAGS or a.startswith("-k="):
                    extra.append(a)
            else:
                tok = a.replace("{file}", staged_path.name)
                if mod_name == "pytest" and "::" in tok and Path(tok.split("::", 1)[0].replace("\\", "/")).name == staged_path.name:
                    tok = f"{staged_path.name}::{tok.split('::', 1)[1]}"
                elif Path(tok.replace("\\", "/")).name == staged_path.name or (mod_name == "unittest" and tok.endswith(f".{staged_path.stem}")):
                    tok = staged_path.name
                extra.append(tok)
        if not any(x in {staged_path.name, str(staged_path)} or x.startswith((f"{staged_path.stem}.", f"{staged_path.name}::")) for x in extra):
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
        for fn in (os.rmdir, Path.unlink):
            try:
                fn(j)
                break
            except OSError:
                continue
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


def populate_smoke_mirror(
    repo_root: Path, mroot: Path, target_rel: str, staged_path: Path, *,
    cleanup_junctions: list[Path] | None = None, readonly_copy: bool = False, get_junction_fn: Any = None,
) -> Path | None:
    """Build an ephemeral repo mirror at staged_path's real relative depth (never exposes .git/secrets/escapes)."""
    raw, repo_res = Path(target_rel), repo_root.resolve(strict=False)
    try:
        rel = raw.resolve(strict=False).relative_to(repo_res) if raw.is_absolute() else raw
    except ValueError:
        return None
    if rel.is_absolute() or not rel.parts or ".." in rel.parts or any(p.lower() == ".git" for p in rel.parts) or rel.name != staged_path.name:
        return None

    local_junctions: list[Path] = []
    symlink_ok, copied_bytes, forbid = True, 0, load_forbidden_segments(repo_res)
    junc_getter = get_junction_fn or get_win_create_junction

    def _safe(ent: Path, *, skip: frozenset[str] = frozenset({".git"}), no_sym: bool = False) -> bool:
        return (
            (not no_sym or not ent.is_symlink()) and ent.name.lower() not in skip
            and inspect_path_security(ent, forbidden_segments=forbid) is None
            and is_path_within(ent.resolve(strict=False), repo_res)
        )

    def _copy_file(src: Path, dst: Path, ro: bool) -> None:
        nonlocal copied_bytes
        sz = src.stat().st_size
        if sz <= _SMOKE_MIRROR_MAX_FILE_BYTES and copied_bytes + sz <= _SMOKE_MIRROR_MAX_TOTAL_BYTES:
            shutil.copy2(src, dst)
            if ro:
                try:
                    os.chmod(dst, 0o444)
                except OSError:
                    pass
            copied_bytes += sz

    def _copy_ro_dir(sd: Path, dd: Path) -> None:
        dd.mkdir(parents=True, exist_ok=True)
        for ci, ch in enumerate(sd.iterdir()):
            if ci >= 512 or not _safe(ch, skip=_MIRROR_SKIP_DIRS, no_sym=True):
                continue
            (_copy_ro_dir(ch, dd / ch.name) if ch.is_dir() else _copy_file(ch, dd / ch.name, True) if ch.is_file() else None)

    try:
        cur_src, cur_dst = repo_res, mroot
        for i, part in enumerate(rel.parts):
            for idx, ent in enumerate(cur_src.iterdir() if cur_src.is_dir() else ()):
                if idx >= 512 or ent.name == part or not _safe(ent):
                    continue
                dst_ent = cur_dst / ent.name
                if readonly_copy:
                    if not ent.is_symlink():
                        (_copy_file(ent, dst_ent, True) if ent.is_file() else _copy_ro_dir(ent, dst_ent) if ent.is_dir() else None)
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
                    _copy_file(ent, dst_ent, False)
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
    staged_path: Path, *, smoke_cmd: list[str] | str | None = None, repo_root: Path | None = None,
    target_rel: str | None = None, timeout_s: float = 20.0, staged_text: str | None = None,
) -> dict[str, Any]:
    """Run deterministic syntax validation + allowlisted, env-scrubbed smoke check on a staged artifact."""
    result: dict[str, Any] = {"syntax_ok": True, "syntax_error": None, "smoke": None}
    suffix = staged_path.suffix.lower()
    if suffix in {".py", ".json"}:
        txt = staged_text if staged_text is not None else staged_path.read_text(encoding="utf-8")
        if (err := check_text_syntax(txt, suffix, str(staged_path))) is not None:
            return {**result, "syntax_ok": False, "syntax_error": f"Line {err[0]}: {err[1]}" if suffix == ".py" else f"{err[1]}: line {err[0]}"}
    elif suffix == ".md":
        md_txt = staged_text if staged_text is not None else staged_path.read_text(encoding="utf-8", errors="replace")
        if not md_txt.strip():
            return {**result, "syntax_ok": False, "syntax_error": "Empty markdown draft"}
        if len(re.findall(r"(?m)^[ \t]*```", md_txt)) % 2 == 1:
            return {**result, "syntax_ok": False, "syntax_error": "Unclosed markdown code fence (possible truncation)"}
    if not smoke_cmd:
        return result

    with ExitStack() as stack:
        exec_path, mirror_root, use_bwrap = staged_path, None, _bwrap_ro_available()
        if target_rel and repo_root is not None and repo_root.is_dir():
            try:
                td = Path(stack.enter_context(tempfile.TemporaryDirectory(dir=staged_path.parent, prefix=".smoke_")))
                juncs: list[Path] = []
                stack.callback(unlink_smoke_junctions, juncs)
                if (mir := populate_smoke_mirror(repo_root, td, target_rel, staged_path, cleanup_junctions=juncs, readonly_copy=(not use_bwrap))) is not None:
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
        base_root = mirror_root or repo_root
        run_cwd = exec_path.parent if ((len(cmd) >= 3 and cmd[2] == "-m") or base_root is None or not base_root.is_dir()) else base_root
        run_cmd = [*cmd[:4], "--locals", *cmd[4:]] if (len(cmd) >= 4 and cmd[2] == "-m" and cmd[3] == "unittest" and "--locals" not in cmd) else list(cmd)
        eff_cmd = list(run_cmd)
        if use_bwrap and base_root is not None and base_root.is_dir():
            sp_dir = str(staged_path.parent.resolve())
            rb_dir = str(repo_root.resolve()) if (repo_root is not None and repo_root.is_dir()) else None
            eff_cmd = [shutil.which("bwrap") or "bwrap", "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc", "--tmpfs", "/tmp", "--bind", sp_dir, sp_dir, "--unshare-net"] + (["--ro-bind", rb_dir, rb_dir] if (rb_dir and rb_dir != sp_dir) else []) + ["--", *run_cmd]
        t0 = time.perf_counter()
        try:
            proc = subprocess.run(
                eff_cmd, cwd=safe_subprocess_cwd(run_cwd), env=env, capture_output=True, text=True,
                encoding="utf-8", errors="replace", timeout=timeout_s, check=False,
                preexec_fn=_smoke_rlimits(timeout_s), **subprocess_isolation_kwargs(),
            )
            vacuous = bool(("unittest" in cmd) and re.search(r"\bRan 0 tests\b", f"{proc.stdout}\n{proc.stderr}"))
            raw_err = redact_extended_secrets(proc.stderr.strip())
            if proc.returncode != 0 and len(raw_err) > 1600:
                raw_err = "\n".join((ln[:320] + "... [truncated]" if len(ln) > 320 else ln) for ln in raw_err.splitlines())
            err_txt = raw_err[-1600:]
            if vacuous and "[VACUOUS_TEST]" not in err_txt:
                err_txt = (err_txt + "\n[VACUOUS_TEST] unittest ran 0 tests; define unittest.TestCase test_* methods.").strip()[-1600:]
            result["smoke"] = {
                "ran": True, "ok": (proc.returncode == 0) and not vacuous, "returncode": proc.returncode,
                "elapsed_s": round(time.perf_counter() - t0, 3),
                "stdout": redact_extended_secrets(proc.stdout.strip())[-1200:], "stderr": err_txt,
            }
        except (subprocess.TimeoutExpired, OSError) as exc:
            is_to = isinstance(exc, subprocess.TimeoutExpired)
            result["smoke"] = {
                "ran": True, "ok": False, "returncode": -1, "elapsed_s": timeout_s if is_to else round(time.perf_counter() - t0, 3),
                "stderr": f"Smoke command timed out after {timeout_s}s." if is_to else f"Smoke command failed: {redact_extended_secrets(str(exc))}",
            }
    return result


# ---------------------------------------------------------------------------
# Section 2: <=2-Hop AST Facade Grounding, Leak Gate & Receipt Extraction
# ---------------------------------------------------------------------------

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
    context_items: list[tuple[Path, tuple[int, int] | None]], prompt: str, repo_root: Path | None, *,
    max_hops: int = 2, max_chars: int = 5200,
) -> tuple[str, dict[tuple[str, str], tuple[str, str]]]:
    """Single-pass <=2-hop AST re-export resolver returning (prompt_context_str, origin_to_facade_map)."""
    if not context_items:
        return "", {}
    want, forbid = set(_PROMPT_IDENT_RE.findall(prompt or "")), load_forbidden_segments(repo_root)
    repo_res = repo_root.resolve(strict=False) if repo_root is not None else None
    cache: dict[Path, tuple[list[str], ast.Module | None]] = {}
    reexport_map: dict[tuple[str, str], tuple[str, str]] = {}
    chunks, used, seen_ctx = [], 0, set()

    def _load(p: Path) -> tuple[list[str], ast.Module | None]:
        if p not in cache:
            try:
                raw = p.read_text(encoding="utf-8", errors="replace")
                cache[p] = (raw.splitlines(), ast.parse(raw))
            except (OSError, SyntaxError):
                cache[p] = ([], None)
        return cache[p]

    def _rel_imports(cur_fp: Path, tree: ast.Module):
        for node in tree.body:
            if not isinstance(node, ast.ImportFrom) or node.level < 1 or not node.module:
                continue
            cand = _resolve_rel_py(cur_fp, node.level, node.module)
            if cand is None or has_symlink_component(cand, cwd_fn=safe_cwd):
                continue
            res = cand.resolve(strict=False)
            if (repo_res is not None and not is_path_within(res, repo_res)) or inspect_path_security(res, forbidden_segments=forbid):
                continue
            nxt_mod = _dotted_mod(res, repo_root)
            for a in node.names:
                if a.name != "*":
                    yield res, nxt_mod, a.name, (a.asname or a.name)

    def _walk(cur_fp: Path, pub_mod: str, exported: str, sym: str, hops: int, seen_p: set[Path], need_body: bool) -> tuple[str, Path] | None:
        if cur_fp in seen_p:
            return None
        seen_p.add(cur_fp)
        lines, tree = _load(cur_fp)
        if tree is None:
            return None
        if need_body:
            for n in tree.body:
                if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and n.name == sym:
                    return "\n".join(lines[n.lineno - 1 : min(getattr(n, "end_lineno", None) or (n.lineno + 44), n.lineno + 44)]), cur_fp
                if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == sym for t in n.targets):
                    return "\n".join(lines[n.lineno - 1 : min(getattr(n, "end_lineno", None) or n.lineno, n.lineno + 15)]), cur_fp
        if hops <= 0:
            return None
        for nxt, nxt_mod, orig, bound in _rel_imports(cur_fp, tree):
            if bound == sym:
                if nxt_mod != pub_mod:
                    reexport_map.setdefault((nxt_mod, orig), (pub_mod, exported))
                if found := _walk(nxt, pub_mod, exported, orig, hops - 1, seen_p, need_body):
                    return found
        return None

    for fp, _sl in context_items:
        if fp.suffix.lower() != ".py" or not fp.is_file() or (tree := _load(fp)[1]) is None:
            continue
        defined = {n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))}
        pub_mod = _dotted_mod(fp, repo_root)
        for nxt, nxt_mod, orig, exported in _rel_imports(fp, tree):
            if exported.startswith("_") or exported in defined:
                continue
            if nxt_mod != pub_mod:
                reexport_map.setdefault((nxt_mod, orig), (pub_mod, exported))
            need_body = (exported in want) and (max_chars > 0) and ((pub_mod, exported) not in seen_ctx)
            if (found := _walk(nxt, pub_mod, exported, orig, max_hops - 1, {fp.resolve(strict=False)}, need_body)) and need_body:
                block = f"# [PUBLIC FACADE `{pub_mod}.{exported}` — import from `{pub_mod}`, NEVER from `{_dotted_mod(found[1], repo_root)}`]\n{found[0]}"
                if used + len(block) + 2 <= max_chars:
                    seen_ctx.add((pub_mod, exported))
                    chunks.append(block)
                    used += len(block) + 2
    return "\n\n".join(chunks), reexport_map


def check_facade_import_leaks(
    code_text: str, *, reexport_map: dict[tuple[str, str], tuple[str, str]], prompt: str = "",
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
        for a in node.names:
            if (hit := reexport_map.get((mod, a.name))) is None:
                continue
            pub_mod, exported = hit
            if any(seg.startswith("_") for seg in mod.split(".")) or pub_mod.lower() in prompt_low or pub_mod.replace(".", "/").lower() in prompt_low:
                grouped.setdefault((mod, pub_mod), []).append(exported)
    return [f"[FACADE_IMPORT_LEAK] Imported {sorted(set(s))} from internal module `{o}`; import from public facade `{p}` instead." for (o, p), s in sorted(grouped.items())]


def extract_draft_import_summary(code_text: str, *, max_items: int = 8) -> list[str]:
    """Return compact non-stdlib import summary lines for draft wire receipts."""
    try:
        tree = ast.parse(code_text)
    except SyntaxError:
        return []
    return [
        f"imports: from {n.module} import {', '.join((a.asname or a.name) for a in n.names[:16])}"
        for n in tree.body
        if isinstance(n, ast.ImportFrom) and n.module and n.module.split(".")[0] not in sys.stdlib_module_names
    ][:max_items]


def extract_draft_receipt_details(code_text: str) -> dict[str, Any]:
    """Single-pass AST receipt extractor for Python drafts (imports, test_methods, private_imports)."""
    try:
        tree = ast.parse(code_text)
    except SyntaxError:
        return {"imports": [], "test_methods": [], "private_imports": []}
    imports, priv = [], []
    for n in tree.body:
        if isinstance(n, ast.Import):
            if len(imports) < 16:
                imports.append(f"import {', '.join(f'{a.name} as {a.asname}' if a.asname else a.name for a in n.names[:12])}")
            priv.extend(a.name for a in n.names if any(seg.startswith("_") for seg in a.name.split(".") if seg))
        elif isinstance(n, ast.ImportFrom):
            mod = ("." * n.level) + (n.module or "")
            if len(imports) < 16:
                imports.append(f"from {mod} import {', '.join(f'{a.name} as {a.asname}' if a.asname else a.name for a in n.names[:16])}")
            if n.module and any(seg.startswith("_") for seg in n.module.split(".") if seg):
                priv.append(n.module)
    tests = sorted(((int(getattr(n, "lineno", 0)), n.name) for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name.startswith("test_")))
    return {"imports": imports, "test_methods": list(dict.fromkeys(nm for _, nm in tests))[:64], "private_imports": sorted(set(priv))}


# ---------------------------------------------------------------------------
# Section 3: Context Planning, Profiler ETA Async Guidance & Promotion
# ---------------------------------------------------------------------------

def _is_draft_truncated(finish_reason: str, comp_tokens: int, max_tokens: int) -> bool:
    return (finish_reason or "").strip().lower() == "length" or bool(max_tokens >= 256 and comp_tokens >= int(max_tokens * 0.98))


def _scan_secret_lines(text: str) -> list[int]:
    return [idx for idx, ln in enumerate(text.splitlines(), start=1) if SECRET_PATTERN_RE.search(ln)]


def _compute_draft_max_out(profile: ModelProfile, in_tok: int, *, shared_slot: bool) -> tuple[int, int, int]:
    spec = get_tier_profile(profile.tier)
    eff_slots = tier_effective_slots(profile, spec.max_slots)
    eff_ctx = int(profile.context_length / eff_slots) if (shared_slot and getattr(profile, "kv_is_unified", True) and eff_slots > 1) else max(2048, int(profile.context_length))
    avail_out = eff_ctx - in_tok - ctx_safety_margin(eff_ctx) - 384
    return min(int(spec.draft_max_out or 2560), max(0, avail_out)), eff_ctx, avail_out


def _draft_needs_exclusive(profile: ModelProfile, in_tok: int) -> bool:
    spec = get_tier_profile(profile.tier)
    eff_slots = tier_effective_slots(profile, spec.max_slots)
    if not bool(getattr(profile, "kv_is_unified", True)) or eff_slots <= 1:
        return False
    return (in_tok + 384) > unified_slot_cap(profile.context_length, eff_slots, int(spec.draft_max_out or 2560))


def estimate_draft_async_recommendation(
    profile: ModelProfile, in_tok: int, draft_max_out: int, *, target_lines: int | None = None, sync_budget_s: float = 90.0,
) -> dict[str, Any]:
    """Profiler-calibrated sync vs async guidance via `planner.estimate_call_eta_s` (replaces rigid line cutoffs)."""
    est_lines = target_lines if (target_lines is not None and target_lines > 0) else (105 if profile.tier == "L" else 65)
    out_est = min(float(draft_max_out), max(256.0, float(est_lines) * DRAFT_EST_TOK_PER_LINE))
    eta1 = estimate_call_eta_s(profile, in_tok, out_est, workers=1, deep=False)
    deep_h = bool(getattr(profile, "allow_deep", False) and getattr(profile, "is_thinking_model", False))
    eta_heal = estimate_call_eta_s(profile, in_tok + out_est, min(float(draft_max_out), out_est * (1.6 if deep_h else 1.0)), workers=1, deep=deep_h)
    eta_total = round(eta1 + eta_heal + 1.5, 2)
    return {
        "recommend_async": bool(eta1 > DRAFT_SYNC_PASS1_ETA_LIMIT_S or eta_total > float(sync_budget_s) * DRAFT_SYNC_HEAL_BUDGET_FRACTION),
        "eta_pass1_s": eta1, "eta_with_heal_s": eta_total,
    }


def _promote_brand_new_target(repo_root: Path | None, target_file: str, code_text: str) -> tuple[str | None, str | None]:
    """Atomic, fail-closed promotion to a BRAND-NEW path inside repo_root (never overwrites existing files)."""
    if repo_root is None or not target_file.strip():
        return None, None
    raw = Path(target_file)
    dst_raw = raw if raw.is_absolute() else (repo_root / raw)
    if has_symlink_component(dst_raw):
        return None, "unsafe_target_path"
    dst = dst_raw.resolve(strict=False)
    if not is_path_within(dst, repo_root) or any(p.lower() == ".git" for p in dst.parts):
        return None, "unsafe_target_path"
    if inspect_path_security(dst, forbidden_segments=load_forbidden_segments(repo_root)):
        return None, "safety_blocked"
    if dst.exists():
        return None, "target_exists"
    try:
        dst.parent.mkdir(parents=True, exist_ok=True)
        with dst.open("x", encoding="utf-8") as fh:
            fh.write(code_text)
        return str(dst), None
    except FileExistsError:
        return None, "target_exists"
    except OSError as exc:
        return None, f"write_failed:{exc.errno}"


def _draft_quota_metrics(
    *, draft_ok: bool, promoted: bool = True, code_bytes: int, raw_context_bytes: int, prompt: str, resp_wire_obj: dict[str, Any],
) -> dict[str, Any]:
    """Honest post-slim draft quota accounting (0 savings claimed on failed or unpromoted drafts)."""
    code_tok, ctx_tok = (math.ceil(code_bytes / 3.5) if code_bytes > 0 else 0), int(raw_context_bytes / 3.5) if raw_context_bytes > 0 else 0
    native_base, wire_bytes = code_tok + ctx_tok, measure_slim_wire_bytes(resp_wire_obj)
    if not draft_ok or not promoted or native_base <= 0:
        return {"native_baseline_tokens": native_base, "wire_bytes": wire_bytes, "net_tokens_saved": 0, "weighted_tokens_saved": 0, "net_savings_pct": 0.0}
    wire_tok = math.ceil(wire_bytes / 3.4) + 40 + math.ceil(len(prompt.encode("utf-8", errors="ignore")) / 3.4)
    net_tok = native_base - wire_tok
    return {
        "native_baseline_tokens": native_base, "wire_bytes": wire_bytes,
        "net_tokens_saved": net_tok, "weighted_tokens_saved": (5 * code_tok) + ctx_tok - wire_tok,
        "net_savings_pct": round(100.0 * net_tok / native_base, 1),
    }


def validate_draft_inputs(
    *, target_file: str, prompt: str, context_files: list[str] | None, repo_root: Path | None, staging_dir: str | None,
) -> dict[str, Any]:
    """Fail-closed 0-probe validation of target path, prompt, staging dir, and context files."""
    t_clean, p_clean = (target_file or "").strip(), (prompt or "").strip()
    if not t_clean:
        raise ValueError("apprentice_draft requires a non-empty `target_file`.")
    if not p_clean:
        raise ValueError("apprentice_draft requires a non-empty `prompt`.")
    raw_t = Path(t_clean)
    safe_name = raw_t.name
    if not safe_name or safe_name in {".", ".."} or ".." in raw_t.parts or any(p.lower() == ".git" for p in raw_t.parts):
        raise SafetyFirewallError(f"[STAGING_UNSAFE] Invalid target_file: {target_file!r}")
    forbid = load_forbidden_segments(repo_root)
    if sec_t := inspect_path_security(t_clean, forbidden_segments=forbid):
        raise SafetyFirewallError(f"[SAFETY_FIREWALL] {sec_t}")
    if repo_root is not None and not is_path_within((raw_t if raw_t.is_absolute() else (repo_root / raw_t)).resolve(strict=False), repo_root):
        raise SafetyFirewallError(f"[REPO_BOUNDARY] target_file escapes repo {repo_root}: {target_file!r}")
    stage_root = resolve_staging_dir(staging_dir, repo_root=repo_root)
    probe_out = (stage_root / safe_name).resolve(strict=False)
    if not is_path_within(probe_out, stage_root):
        raise SafetyFirewallError(f"[STAGING_UNSAFE] Staged output escapes staging_dir: {target_file!r}")
    if sec_o := inspect_path_security(probe_out, forbidden_segments=forbid):
        raise SafetyFirewallError(f"[SAFETY_FIREWALL] {sec_o}")
    return {
        "target_file": t_clean, "safe_name": safe_name, "prompt": p_clean, "repo_root": repo_root,
        "stage_root": stage_root, "context_items": resolve_context_items(context_files or [], repo_root=repo_root, require_exists=True),
    }


def prepare_draft_request(*, prof: ModelProfile, validated: dict[str, Any]) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Build a fail-closed single-shot draft plan (max_chunks=1; never drops overflow context silently)."""
    p_clean, repo_root, context_items = validated["prompt"], validated["repo_root"], validated["context_items"]
    spec = get_tier_profile(prof.tier)
    plan = build_execution_plan(
        prof, prompt=p_clean, context_items=context_items, repo_root=repo_root,
        include_git_diff=False, deep=False, single_shot=True, max_output_tokens=int(spec.draft_max_out or 2560), max_chunks=1,
    )
    if not plan.allowed:
        return None, {
            "status": "handoff_to_cloud", "tier": prof.tier, "capability": "draft.bounded",
            "reason": plan.handoff_reason or "Draft context exceeds single-shot Tier budget; narrow `context_files` or pass #L slices.",
            **({"chunks_needed": len(plan.chunks), "max_chunks": 1} if plan.chunks else {}),
        }
    base_in_tok = plan.chunks[0].est_tokens if plan.chunks else plan.est_input_tokens
    full_avail = max(0, int(prof.context_length) - base_in_tok - ctx_safety_margin(int(prof.context_length)) - 1024)
    reexport_ctx, reexport_map = resolve_facade_reexports(context_items, p_clean, repo_root, max_hops=2, max_chars=min(5200, max(0, int(full_avail * 2.5))))
    in_tok = base_in_tok + (estimate_tokens(reexport_ctx, code_heavy=True) if reexport_ctx else 0)
    need_excl, eff_slots = _draft_needs_exclusive(prof, in_tok), tier_effective_slots(prof, spec.max_slots)
    shared = (eff_slots > 1) and not need_excl
    draft_max_out, eff_ctx, avail_out = _compute_draft_max_out(prof, in_tok, shared_slot=shared)
    if avail_out < 512 and shared:
        need_excl = True
        draft_max_out, eff_ctx, avail_out = _compute_draft_max_out(prof, in_tok, shared_slot=False)
    if avail_out < 512:
        return None, {
            "status": "handoff_to_cloud", "tier": prof.tier, "capability": "draft.bounded",
            "reason": f"Context ({in_tok} tok) leaves <512 output tokens in ctx={eff_ctx}; narrow `context_files` or pass #L slices.",
        }
    async_est = estimate_draft_async_recommendation(prof, in_tok, draft_max_out)
    return {
        "target_file": validated["target_file"], "safe_name": validated["safe_name"], "prompt": p_clean,
        "repo_root": repo_root, "stage_root": validated["stage_root"], "plan": plan,
        "in_tok": in_tok, "draft_max_out": draft_max_out, "eff_ctx": eff_ctx, "eff_slots": eff_slots,
        "need_exclusive": need_excl, "reexport_ctx": reexport_ctx, "reexport_map": reexport_map,
        "recommend_async": async_est["recommend_async"], "est_eta_s": async_est["eta_pass1_s"],
    }, None


# ---------------------------------------------------------------------------
# Section 4: Bounded Draft Execution, Self-Heal Loop & High-Confidence Receipt
# ---------------------------------------------------------------------------

def _is_external_repo_env_error(smoke_stderr: str, staged_name: str) -> bool:
    if not smoke_stderr or ("ModuleNotFoundError:" not in smoke_stderr and "ImportError:" not in smoke_stderr):
        return False
    frames = re.findall(r'File "([^"]+)", line \d+', smoke_stderr)
    deepest = Path(frames[-1]).name if frames else ""
    return bool(deepest and deepest != staged_name and deepest not in {"loader.py", "__init__.py", "importlib.py", "_bootstrap.py"})


def _build_heal_prompt(
    *, prof: ModelProfile, safe_name: str, prompt: str, code_text: str, ctx_text: str,
    in_tok: int, draft_max_out: int, eff_ctx: int, validation: dict[str, Any], secret_lns: list[int], was_trunc: bool,
) -> tuple[str, bool]:
    sm = validation.get("smoke") or {}
    smoke_failed = bool(sm and sm.get("ran") and not sm.get("ok"))
    facade_leaks = list(validation.get("facade_import_leaks") or [])
    err_parts = ([
        f"Hardcoded secret literal detected on line(s) {secret_lns[:8]}; never write contiguous secret-shaped literals--"
        "assemble synthetic test fixtures dynamically at runtime (e.g. 'AKIA' + '0' * 16, 'sk-' + 'test' * 6, or '-----BEGIN ' + 'PRIVATE KEY-----')."
    ] if secret_lns else []) + ([str(validation["syntax_error"])] if validation.get("syntax_error") else []) + facade_leaks + (
        ["\n".join(p for p in (sm.get("stderr"), sm.get("stdout")) if p)[-1800:] or "smoke failed"] if smoke_failed else []
    )
    err_detail = "\n".join(err_parts) or "validation failed"
    code_est = 0 if was_trunc else estimate_tokens(code_text, code_heavy=True)
    ctx_ref = f"\nREFERENCE CONTEXT:\n{ctx_text}\n" if (ctx_text and (in_tok + code_est + draft_max_out + 512) <= eff_ctx) else "\n"
    if was_trunc:
        return (
            f"Previous draft of `{safe_name}` was TRUNCATED at {len(code_text.splitlines())} lines (max_tokens={draft_max_out}). "
            f"Rewrite the COMPLETE file concisely (keep all required assertions/cases, drop verbose comments/docstrings).\nORIGINAL TASK: {prompt}{ctx_ref}"
        ), False
    prev_safe = "\n".join(redact_secrets(ln) for ln in code_text.splitlines()) if secret_lns else code_text
    pinned = _extract_failing_symbol_bodies(err_detail, code_text, ctx_text) if smoke_failed else ""
    behav = bool(smoke_failed and pinned and validation["syntax_ok"] and not facade_leaks and not secret_lns and not any(e in err_detail for e in ("ImportError", "ModuleNotFoundError", "AttributeError", "NameError")))
    use_deep = bool(behav and prof.allow_deep and prof.is_thinking_model and not getattr(prof, "low_reasoning_unbounded", False))
    pin_ref = f"\nEXACT TARGET DEFINITIONS FOR FAILING TEST(S):\n{pinned}\n" if pinned else ""
    heal_ctx_ref = "\n" if (behav and len(ctx_text) > 16000) else ctx_ref
    return (
        f"Fix the failure in `{safe_name}` and return ONLY ONE complete fenced code block. "
        f"Check EXACT TARGET DEFINITIONS and failing traceback/locals carefully (input formats, length/validation guards, return shapes, prefixes). "
        f"Fix the root cause without weakening or inverting test assertions, and never emit real credential literals.\n"
        f"ORIGINAL TASK: {prompt}\nERROR:\n{err_detail}{pin_ref}{heal_ctx_ref}PREVIOUS CODE:\n```\n{prev_safe}\n```"
    ), use_deep


def _build_draft_outline(out_path: Path, stage_dir: Path, test_methods: list[str]) -> list[str]:
    try:
        raw_ol = list(build_code_outline(out_path, repo_root=stage_dir, include_doc=False).get("items") or [])
    except (ValueError, OSError):
        return []
    if not (t_set := set(test_methods)):
        return raw_ol[:12]
    out: list[str] = []
    for it in raw_ol:
        if any(f"def {tm}(" in it for tm in t_set):
            continue
        out.append(f"{it.split(': class ', 1)[0]}: class {it.split(': class ', 1)[1].split(':', 1)[0]}" if (": class " in it and any(f"{tm}(" in it for tm in t_set)) else it)
    return out[:12]


def execute_bounded_draft(
    *, prof: ModelProfile, prepared: dict[str, Any], smoke_cmd: list[str] | str | None,
    apply_on_ok: bool, is_async: bool, turn_budget_s: float, chat_fn: Callable[..., dict[str, Any]],
    mgr: Any, t0: float, max_heals: int = DEFAULT_MAX_DRAFT_HEALS,
) -> dict[str, Any]:
    """Execute staged single-shot draft with per-call GPU slots, oracle checks, bounded self-heal, and brand-new promote."""
    target_file, safe_name, prompt = prepared["target_file"], prepared["safe_name"], prepared["prompt"]
    repo_root, stage_root, plan = prepared["repo_root"], prepared["stage_root"], prepared["plan"]
    in_tok, draft_max_out, eff_ctx = prepared["in_tok"], prepared["draft_max_out"], prepared["eff_ctx"]
    eff_slots, need_excl = prepared["eff_slots"], prepared["need_exclusive"]

    sys_prompt = build_draft_system(prof.tier)
    base_ctx = plan.chunks[0].text if (plan.chunks and plan.chunks[0].text) else ""
    reexport_ctx, reexport_map = str(prepared.get("reexport_ctx") or ""), prepared.get("reexport_map") or {}
    ctx_text = f"{base_ctx}\n\n{reexport_ctx}" if (base_ctx and reexport_ctx) else (base_ctx or reexport_ctx)
    user_msg = f"TARGET FILE: {safe_name}\nTASK: {prompt}\n" + (f"\nREFERENCE CONTEXT:\n{ctx_text}\n" if ctx_text else "")

    stage_dir = stage_root / f"d_{uuid.uuid4().hex[:8]}"
    stage_dir.mkdir(parents=True, exist_ok=True)
    try:
        old = sorted((d for d in stage_root.iterdir() if d.is_dir() and not d.is_symlink() and d.name.startswith("d_") and d != stage_dir), key=lambda p: p.stat().st_mtime)
        for stale_d in old[:-31]:
            shutil.rmtree(stale_d, ignore_errors=True)
    except OSError:
        pass
    out_path = stage_dir / safe_name
    gpu_elapsed_s, prompt_tok, comp_tok = 0.0, 0, 0

    def _call_gpu(u_prompt: str, *, use_deep: bool = False) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
        nonlocal gpu_elapsed_s, prompt_tok, comp_tok
        rem = turn_budget_s - (time.perf_counter() - t0)
        if rem < 8.0:
            return None, {"status": "timeout", "tier": prof.tier, "model_id": prof.model_id, "error": "Draft turn budget exhausted before GPU call."}
        call_to = compute_call_timeout_s(prof, in_tokens=in_tok, max_output_tokens=draft_max_out, expected_out_tokens=float(draft_max_out), workers=max(1, mgr.active_slots()), is_async=is_async, deep=use_deep, rem_budget_s=rem)
        slot_wait = compute_gate_wait_s(prof, in_tok, out_tokens=float(draft_max_out), is_async=is_async, rem_budget_s=rem)
        with mgr.gpu_slot(priority=(1 if is_async else 0), is_deep=(need_excl or use_deep), timeout_s=slot_wait, max_slots=eff_slots) as (acq, owner):
            if not acq:
                return None, {"status": "busy", "tier": prof.tier, "owner": owner, "reason": f"Local GPU gate busy ({owner}); retry shortly or draft natively."}
            try:
                comp = chat_fn(
                    prof, system_prompt=sys_prompt, user_prompt=u_prompt, max_tokens=draft_max_out, deep=use_deep, timeout_s=call_to,
                    workers=max(1, mgr.active_slots()),
                    **({"workers_fn": mgr.peak_active_slots} if hasattr(mgr, "peak_active_slots") else {}),
                    **({"reasoning_effort": DRAFT_HEAL_REASONING_EFFORT} if use_deep else {}),
                )
            except Exception as exc:
                st = "timeout" if (isinstance(exc, TimeoutError) or "timed out" in str(exc).lower() or "timeout" in str(exc).lower()) else "error"
                return None, {"status": st, "tier": prof.tier, "model_id": prof.model_id, "error": redact_extended_secrets(str(exc))}
        gpu_elapsed_s += float(comp.get("elapsed_s") or 0.0)
        prompt_tok += int(comp.get("prompt_tokens") or 0)
        comp_tok += int(comp.get("completion_tokens") or 0)
        return comp, None

    def _stage_and_validate(raw_content: str) -> tuple[str, dict[str, Any], list[int]]:
        code = extract_fenced_code(raw_content)
        if not code.strip():
            out_path.write_text("", encoding="utf-8")
            return "", {"syntax_ok": False, "syntax_error": "Empty draft output", "smoke": None}, []
        sec = _scan_secret_lines(code)
        staged_txt = "\n".join(redact_secrets(ln) for ln in code.splitlines()) + "\n" if sec else code
        out_path.write_text(staged_txt, encoding="utf-8")
        val = validate_staged_file(out_path, smoke_cmd=smoke_cmd, repo_root=repo_root, target_rel=target_file, staged_text=staged_txt)
        if sec:
            val["secret_hits"] = sec[:8]
        if val.get("syntax_ok") and (leaks := check_facade_import_leaks(code, reexport_map=reexport_map, prompt=prompt)):
            val["facade_import_leaks"] = leaks
        return code, val, sec

    def _is_passing(val: dict[str, Any], sec: list[int], trunc: bool) -> bool:
        sm_c = val.get("smoke") or {}
        return bool(val["syntax_ok"] and not sec and not val.get("facade_import_leaks") and not trunc and (not sm_c or sm_c.get("ok")))

    comp1, err1 = _call_gpu(user_msg)
    if err1 is not None or comp1 is None:
        fail = err1 or {"status": "error", "tier": prof.tier, "error": "Draft inference failed."}
        record_telemetry_event({"tool": "draft", "status": fail.get("status", "error"), "tier": prof.tier, "model_id": prof.model_id, "deep": False, "elapsed_s": round(time.perf_counter() - t0, 4), "gpu_elapsed_s": round(gpu_elapsed_s, 3), **({"async_job": True} if is_async else {})})
        return fail

    code_text, validation, secret_lns = _stage_and_validate(str(comp1.get("content") or ""))
    was_trunc = _is_draft_truncated(str(comp1.get("finish_reason") or ""), int(comp1.get("completion_tokens") or 0), draft_max_out)
    pass0_presmoke_blocked = bool(smoke_cmd and (was_trunc or not validation["syntax_ok"]))

    healed, heal_err, used_deep = False, "", False
    heal_limit, bonus_granted, think_fallback_used, heal_idx = max(0, int(max_heals)), False, False, 0

    while heal_idx < heal_limit and not _is_passing(validation, secret_lns, was_trunc):
        sm = validation.get("smoke") or {}
        if sm and not sm.get("ran") and not sm.get("ok"):
            break
        if sm and sm.get("ran") and not sm.get("ok") and _is_external_repo_env_error(str(sm.get("stderr") or ""), safe_name):
            heal_err = "external_repo_import_error"
            break
        if (turn_budget_s - (time.perf_counter() - t0)) <= (25.0 if bonus_granted else 12.0):
            break
        fix_prompt, use_deep_h = _build_heal_prompt(
            prof=prof, safe_name=safe_name, prompt=prompt, code_text=code_text, ctx_text=ctx_text,
            in_tok=in_tok, draft_max_out=draft_max_out, eff_ctx=eff_ctx, validation=validation, secret_lns=secret_lns, was_trunc=was_trunc,
        )
        used_deep = used_deep or use_deep_h
        prev_code = code_text
        comp_h, err_h = _call_gpu(fix_prompt, use_deep=use_deep_h)
        heal_idx += 1
        if comp_h is None:
            if err_h is not None:
                heal_err = str(err_h.get("error") or err_h.get("reason") or err_h.get("status"))
                if not is_async and err_h.get("status") == "timeout" and prepared.get("recommend_async"):
                    heal_err = f"{heal_err} Retry with async_job=True."
            break
        raw_h = str(comp_h.get("content") or "")
        trunc_h = _is_draft_truncated(str(comp_h.get("finish_reason") or ""), int(comp_h.get("completion_tokens") or 0), draft_max_out)
        cand_h = extract_fenced_code(raw_h)
        r_tok_h = int(comp_h.get("reasoning_tokens") or 0)
        if use_deep_h and r_tok_h >= max(2048, int(draft_max_out * 0.65)):
            mark_low_reasoning_unbounded(prof)
        if use_deep_h and trunc_h and (not cand_h.strip() or r_tok_h >= 1024) and (comp_h.get("saw_thinking") or r_tok_h > 0):
            mark_low_reasoning_unbounded(prof)
            if not think_fallback_used and (turn_budget_s - (time.perf_counter() - t0)) > 12.0:
                think_fallback_used = True
                comp_fb, _ = _call_gpu(fix_prompt, use_deep=False)
                if comp_fb is not None and extract_fenced_code(str(comp_fb.get("content") or "")).strip():
                    code_text, validation, secret_lns = _stage_and_validate(str(comp_fb.get("content") or ""))
                    was_trunc = _is_draft_truncated(str(comp_fb.get("finish_reason") or ""), int(comp_fb.get("completion_tokens") or 0), draft_max_out)
                    if _is_passing(validation, secret_lns, was_trunc):
                        healed = True
                    break
            heal_err = "reasoning_starved_heal"
            break
        if not cand_h.strip() and prev_code.strip():
            break
        code_text, validation, secret_lns = _stage_and_validate(raw_h)
        was_trunc = trunc_h
        if _is_passing(validation, secret_lns, was_trunc):
            healed = True
            break
        if code_text.strip() == prev_code.strip():
            break
        sm_post = validation.get("smoke") or {}
        if (not bonus_granted and PRESMOKE_BONUS_HEAL > 0 and heal_idx == heal_limit and pass0_presmoke_blocked
                and validation["syntax_ok"] and not was_trunc and not secret_lns and not validation.get("facade_import_leaks")
                and bool(sm_post and sm_post.get("ran") and not sm_post.get("ok"))):
            bonus_granted, heal_limit = True, heal_limit + PRESMOKE_BONUS_HEAL

    elapsed_s, gpu_elapsed_s = round(time.perf_counter() - t0, 4), round(gpu_elapsed_s, 3)
    sm_final = validation.get("smoke") or {}
    draft_ok = _is_passing(validation, secret_lns, was_trunc)
    written_path, apply_skip = _promote_brand_new_target(repo_root, target_file, code_text) if (draft_ok and apply_on_ok) else (None, None)

    code_bytes, line_count = len(code_text.encode("utf-8", errors="ignore")), len(code_text.splitlines())
    outline: list[str] = []
    receipt_details: dict[str, Any] = {"imports": [], "test_methods": [], "private_imports": []}
    if draft_ok and code_bytes > 0 and out_path.suffix.lower() in AST_OUTLINE_SUFFIXES:
        if out_path.suffix.lower() == ".py":
            receipt_details = extract_draft_receipt_details(code_text)
        outline = _build_draft_outline(out_path, stage_dir, list(receipt_details.get("test_methods") or []))

    facade_leaks = list(validation.get("facade_import_leaks") or [])
    priv_leaks = len(facade_leaks) if facade_leaks else len(receipt_details.get("private_imports") or [])
    validation.update({"private_import_leaks": priv_leaks, "secret_hits_count": len(secret_lns)})
    test_methods = list(receipt_details.get("test_methods") or [])
    sm_cnt = _extract_smoke_test_count(sm_final) if (isinstance(sm_final, dict) and sm_final.get("ok") is True) else None
    test_count = sm_cnt if sm_cnt is not None else (len(test_methods) if test_methods else None)
    receipt_note: str | None = None
    if draft_ok and written_path:
        sm_sum = _compact_smoke_summary(sm_final) if (isinstance(sm_final, dict) and sm_final.get("ok") is True) else ""
        sm_clause = (f", smoke passed ({sm_sum})" if sm_sum else ", smoke passed") if (isinstance(sm_final, dict) and sm_final.get("ok") is True) else ""
        receipt_note = f"Receipt is authoritative ({line_count}L, 0 secrets, {priv_leaks} priv-leaks{sm_clause}); skip re-read/re-smoke unless editing."

    resp: dict[str, Any] = {
        "status": "ok" if draft_ok else "needs_review", "tier": prof.tier, "model_id": prof.model_id,
        "target_file": target_file, "staged_path": str(out_path),
        **({"written_path": written_path} if written_path else {}), **({"apply_skipped": apply_skip} if apply_skip else {}),
        "bytes": code_bytes, "lines": line_count, "line_count": line_count, "healed": healed, "validation": validation,
        **({"imports": receipt_details["imports"]} if receipt_details["imports"] else {}),
        **({"test_count": test_count} if test_count is not None else {}),
        **({"test_methods": test_methods} if test_methods else {}),
        **({"outline": outline} if outline else {}), **({"receipt_note": receipt_note} if receipt_note else {}),
        **({"output_truncated": True} if was_trunc else {}), **({"heal_error": heal_err} if heal_err else {}),
    }
    quota = _draft_quota_metrics(draft_ok=draft_ok, promoted=bool(written_path), code_bytes=code_bytes, raw_context_bytes=plan.raw_input_bytes, prompt=prompt, resp_wire_obj=resp)
    resp["metrics"] = {
        "elapsed_s": elapsed_s, "gpu_elapsed_s": gpu_elapsed_s, "raw_input_bytes": plan.raw_input_bytes,
        "prompt_tokens": prompt_tok, "completion_tokens": comp_tok, **({"async_job": True} if is_async else {}), **quota,
    }
    record_telemetry_event({
        "tool": "draft", "status": resp["status"], "tier": prof.tier, "model_id": prof.model_id, "deep": used_deep,
        "elapsed_s": elapsed_s, "gpu_elapsed_s": gpu_elapsed_s, "verified_count": 1 if draft_ok else 0,
        "flagged_count": 0 if draft_ok else 1, "healed": healed, **({"async_job": True} if is_async else {}),
        "net_tokens_saved": int(quota.get("net_tokens_saved") or 0), "weighted_tokens_saved": int(quota.get("weighted_tokens_saved") or 0),
        "native_baseline_tokens": int(quota.get("native_baseline_tokens") or 0),
    })
    return resp
