"""0-GPU deterministic validators, syntax/secret checks, test receipt distiller, and user validator registry."""
from __future__ import annotations

import ast
import json
import math
import os
import re
import shlex
import stat
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from ._fs_io import (
    MAX_CONFIG_FILE_BYTES,
    has_symlink_component,
    is_path_within,
    is_symlink_or_junction,
    read_bounded_json_file,
    safe_cwd,
)
from ._proc_utils import (
    build_scrubbed_env as _build_scrubbed_env,
    env_float,
    env_int,
    safe_subprocess_cwd,
    sanitize_exec_path as _sanitize_exec_path,
    smoke_rlimits as _smoke_rlimits,
    split_cmd_tokens,
    subprocess_isolation_kwargs,
    unquote_nonposix_token as _unquote_nonposix_token,
)
from ._text_safety import (
    SECRET_PATTERN_RE,
    cap_utf8_bytes as _cap_utf8_bytes,
    clean_wire_text as _clean_wire_text,
)
from .diff_triage import (
    classify_diff_risk,
    classify_path_diff_skip,
    compact_cpu_checks_diff,
    count_diff_lines,
    triage_diff_manifest,
)
from .git_diff import capture_git_diff, format_diff_with_real_lines
from .safety import (
    BINARY_EXTENSIONS,
    SafetyFirewallError,
    detect_text_encoding_from_bytes,
    inspect_path_security,
    load_forbidden_segments,
)

VALIDATOR_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,47}$")
UNTRUSTED_REPO_VALIDATOR_FILES = (".apprentice-validators.json",)

_SAFE_TEST_FLAGS = frozenset({"-v", "--verbose", "-q", "--quiet", "-f", "--failfast", "-c", "--catch", "-b", "--buffer", "-x", "--exitfirst", "discover"})
_SAFE_TEST_VAL_FLAGS = frozenset({"-k", "-s", "-p", "--pattern", "--start-directory", "--tb", "--maxfail"})
_SAFE_TEST_PATH_VAL_FLAGS = frozenset({"-s", "--start-directory"})
_PY_MODULE_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.]*$")
_UNITTEST_RAN_RE = re.compile(r"Ran\s+(\d+)\s+tests?\s+in\s+([0-9.]+s)")
_PYTEST_SUM_RE = re.compile(r"(\d+\s+(?:passed|failed|error|skipped)[^\n]{0,120})", re.I)
_FAIL_HDR_RE = re.compile(r"^(?:={4,}\s*$|FAIL:|ERROR:|FAILED\b|Traceback\b|AssertionError\b|[A-Za-z_]*Error:|E\s{3,})")


def _clean_env(repo_root: Path) -> dict[str, str]:
    return _build_scrubbed_env(repo_root, isolated_home=None, include_cache_dir=True)


def check_text_syntax(text: str, suffix: str, filename: str) -> tuple[int | None, str] | None:
    """Return (lineno, error_msg) if `.py` or `.json` text fails deterministic syntax parsing, else None."""
    if suffix == ".py":
        try:
            ast.parse(text, filename=filename)
        except SyntaxError as exc:
            return exc.lineno, str(exc.msg)
    elif suffix == ".json":
        try:
            json.loads(text)
        except json.JSONDecodeError as exc:
            return exc.lineno, str(exc.msg)
    return None


def run_deterministic_review_checks(
    repo_root: Path,
    target_files: list[Path],
) -> dict[str, Any]:
    """Run portable sub-second CPU checks (Python AST, JSON syntax, and secret literal scan)."""
    t0 = time.perf_counter()
    py_errors: list[dict[str, Any]] = []
    json_errors: list[dict[str, Any]] = []
    secret_hits: list[dict[str, Any]] = []

    max_scan_bytes = env_int("APPRENTICE_MAX_FILE_BYTES", 4 * 1024 * 1024, minimum=65536)
    repo_res = repo_root.resolve(strict=False)
    checked_cnt = 0
    for fp in target_files:
        if not fp.is_file() or fp.suffix.lower() in BINARY_EXTENSIONS:
            continue
        try:
            if fp.stat().st_size > max_scan_bytes:
                continue
            raw_bytes = fp.read_bytes()
        except OSError:
            continue
        enc = detect_text_encoding_from_bytes(raw_bytes, suffix=fp.suffix)
        if enc is None:
            continue
        text = raw_bytes.decode(enc, errors="replace")
        checked_cnt += 1
        rel = fp.resolve(strict=False).relative_to(repo_res).as_posix() if is_path_within(fp, repo_res) else fp.name

        suf = fp.suffix.lower()
        if suf in {".py", ".json"} and (err := check_text_syntax(text, suf, rel)) is not None:
            (py_errors if suf == ".py" else json_errors).append({"file": rel, "line": err[0], "error": err[1]})

        for ln_no, ln in enumerate(text.splitlines(), start=1):
            if SECRET_PATTERN_RE.search(ln):
                secret_hits.append({"file": rel, "line": ln_no, "type": "POTENTIAL_SECRET_LITERAL"})

    cpu_ok = not py_errors and not json_errors and not secret_hits
    return {
        "ok": cpu_ok,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "checked_files": checked_cnt,
        "py_syntax_errors": py_errors,
        "json_errors": json_errors,
        "secret_hits": secret_hits,
    }


def has_untrusted_repo_validators(repo_root: Path | None) -> bool:
    """Return True if a repo attempts to declare forbidden validators (`.apprentice.json` or `.apprentice-validators.json`)."""
    if repo_root is None:
        return False
    for fname in UNTRUSTED_REPO_VALIDATOR_FILES:
        if os.path.lexists(repo_root / fname):
            return True
    cfg = repo_root / ".apprentice.json"
    if not os.path.lexists(cfg) or is_symlink_or_junction(cfg):
        return False
    data, err = read_bounded_json_file(cfg)
    return err is None and isinstance(data, dict) and "validators" in data


def resolve_user_validators_path() -> Path:
    """Return user-owned validator registry path (APPRENTICE_VALIDATORS_CONFIG or ~/.config/apprentice/validators.json)."""
    env_p = os.environ.get("APPRENTICE_VALIDATORS_CONFIG", "").strip()
    if env_p:
        return Path(os.path.expanduser(env_p))
    return Path.home() / ".config" / "apprentice" / "validators.json"


def load_user_validators_config(*, config_path: Path | None = None) -> dict[str, dict[str, Any]]:
    """Load user-owned external validators strictly fail-closed (UID, non-symlink, mode 0600/0644 non-group/world-writable)."""
    raw_path = config_path if config_path is not None else resolve_user_validators_path()
    if has_symlink_component(raw_path, cwd_fn=safe_cwd):
        raise SafetyFirewallError(
            f"[VALIDATOR_CONFIG_UNSAFE] Refusing symlinked validators config or ancestor: {raw_path}"
        )
    if not raw_path.exists():
        return {}

    try:
        st = os.lstat(raw_path)
    except OSError as exc:
        raise SafetyFirewallError(f"[VALIDATOR_CONFIG_UNSAFE] Cannot stat {raw_path}: {exc}") from exc

    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
        raise SafetyFirewallError(f"[VALIDATOR_CONFIG_UNSAFE] Validators config is not a regular file: {raw_path}")

    if hasattr(os, "getuid"):
        my_uid = os.getuid()
        if st.st_uid != my_uid:
            raise SafetyFirewallError(
                f"[VALIDATOR_CONFIG_UNSAFE] Validators config owned by uid {st.st_uid} != {my_uid}: {raw_path}"
            )
        if (st.st_mode & 0o022) != 0:
            raise SafetyFirewallError(
                f"[VALIDATOR_CONFIG_UNSAFE] Validators config must not be group/world-writable (chmod 600): {raw_path}"
            )
        try:
            pst = os.lstat(raw_path.parent)
            if (pst.st_mode & 0o002) != 0:
                raise SafetyFirewallError(
                    f"[VALIDATOR_CONFIG_UNSAFE] Validators config parent dir is world-writable: {raw_path.parent}"
                )
        except OSError as exc:
            raise SafetyFirewallError(f"[VALIDATOR_CONFIG_UNSAFE] Cannot stat parent dir: {exc}") from exc

    if st.st_size > MAX_CONFIG_FILE_BYTES:
        raise SafetyFirewallError(
            f"[VALIDATOR_CONFIG_INVALID] Validators config exceeds {MAX_CONFIG_FILE_BYTES} bytes: {raw_path}"
        )

    try:
        payload = json.loads(raw_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, RecursionError) as exc:
        raise SafetyFirewallError(f"[VALIDATOR_CONFIG_INVALID] Failed parsing {raw_path}: {exc}") from exc

    if not isinstance(payload, dict):
        raise SafetyFirewallError(f"[VALIDATOR_CONFIG_INVALID] Root must be JSON object: {raw_path}")

    if "validators" in payload:
        raw_map = payload["validators"]
        if not isinstance(raw_map, dict):
            raise SafetyFirewallError(f"[VALIDATOR_CONFIG_INVALID] 'validators' must be a JSON object: {raw_path}")
    else:
        raw_map = payload

    out: dict[str, dict[str, Any]] = {}
    for name, spec in raw_map.items():
        if not isinstance(name, str) or not VALIDATOR_NAME_RE.match(name):
            raise SafetyFirewallError(f"[VALIDATOR_CONFIG_INVALID] Invalid validator name: {name!r}")
        if not isinstance(spec, dict):
            raise SafetyFirewallError(f"[VALIDATOR_CONFIG_INVALID] Validator '{name}' spec must be an object.")
        cmd = spec.get("cmd")
        if (
            not isinstance(cmd, list)
            or not cmd
            or not all(isinstance(tok, str) and tok.strip() and "\x00" not in tok for tok in cmd)
        ):
            raise SafetyFirewallError(f"[VALIDATOR_CONFIG_INVALID] Validator '{name}' requires non-empty string list `cmd`.")
        raw_to = spec.get("timeout_s", 30.0)
        try:
            to_s = float(raw_to)
            if isinstance(raw_to, bool) or not math.isfinite(to_s):
                to_s = 30.0
        except (TypeError, ValueError):
            to_s = 30.0
        raw_pmb = spec.get("pass_max_bytes", 240)
        if raw_pmb is None:
            pmb = 240
        elif isinstance(raw_pmb, bool):
            raise SafetyFirewallError(f"[VALIDATOR_CONFIG_INVALID] Validator '{name}' pass_max_bytes must be an integer.")
        else:
            try:
                pmb = int(raw_pmb)
            except (TypeError, ValueError) as exc:
                raise SafetyFirewallError(
                    f"[VALIDATOR_CONFIG_INVALID] Validator '{name}' invalid pass_max_bytes: {raw_pmb!r}"
                ) from exc
        exts = [str(e).lower() for e in (spec.get("file_extensions") or []) if isinstance(e, str) and e.startswith(".")]
        out[name] = {
            "cmd": list(cmd),
            "timeout_s": max(1.0, min(120.0, to_s)),
            "description": str(spec.get("description") or "")[:140],
            "file_extensions": exts,
            "pass_max_bytes": max(80, min(250, pmb)),
        }
    return out


def run_builtin_cpu_checks(
    repo_root: Path, target_files: list[Path], *, include_git_diff: bool = True,
    include_diff_preview: bool = True, max_diff_chars: int = 4000, scope_diff_to_targets: bool = False,
    precomputed_diff: str | None = None,
) -> dict[str, Any]:
    """Run <250 ms AST/JSON/secret checks plus optional real-line `@@ +new @@` git diff summary."""
    base = run_deterministic_review_checks(repo_root, target_files)
    if not include_git_diff:
        return base
    skipped_summary: dict[str, int] = {}
    if precomputed_diff is not None:
        diff_txt = precomputed_diff
    else:
        scoped = target_files if (scope_diff_to_targets and target_files) else None
        code_paths, doc_paths, skipped, had_manifest = triage_diff_manifest(repo_root, paths=scoped)
        if code_paths:
            diff_txt = capture_git_diff(repo_root, paths=code_paths)
            for s in skipped:
                skipped_summary[s["reason"]] = skipped_summary.get(s["reason"], 0) + 1
        elif doc_paths:
            diff_txt = capture_git_diff(repo_root, paths=doc_paths)
            for s in skipped:
                if s["reason"] != "non_code_diff:doc_only":
                    skipped_summary[s["reason"]] = skipped_summary.get(s["reason"], 0) + 1
        elif not had_manifest:
            diff_txt = capture_git_diff(repo_root, paths=scoped)
        else:
            diff_txt = ""
            for s in skipped:
                skipped_summary[s["reason"]] = skipped_summary.get(s["reason"], 0) + 1
    if not diff_txt.strip():
        gd_empty: dict[str, Any] = {
            "has_changes": bool(skipped_summary), "files": [], "added_lines": 0, "removed_lines": 0,
            **({"skipped_summary": skipped_summary} if skipped_summary else {}),
        }
        return {**base, "git_diff": gd_empty}
    sections = format_diff_with_real_lines(diff_txt)
    added = removed = 0
    for _, lns, _ in sections:
        a, r = count_diff_lines(lns[1:])
        added += a
        removed += r
    all_files = [s[0] for s in sections]
    files_meta: dict[str, Any] = {
        "files": all_files[:20],
        **({"files_more": len(all_files) - 20} if len(all_files) > 20 else {}),
        **({"skipped_summary": skipped_summary} if skipped_summary else {}),
    }
    if not include_diff_preview:
        return {**base, "git_diff": {"has_changes": True, **files_meta, "added_lines": added, "removed_lines": removed}}
    previews, used, truncated = [], 0, False
    for fname, lns, rbytes in sections:
        body = "\n".join(lns[1:])
        if used + len(body) > max_diff_chars:
            if (room := max(0, max_diff_chars - used)) >= 120:
                previews.append({"file": fname, "bytes": rbytes, "truncated": True, "diff": body[:room] + "\n... [diff preview truncated]"})
            truncated = True
            break
        used += len(body)
        previews.append({"file": fname, "bytes": rbytes, "truncated": False, "diff": body})
    return {
        **base,
        "git_diff": {
            "has_changes": True, **files_meta, "added_lines": added, "removed_lines": removed,
            "truncated": truncated or ("\n... [diff truncated at " in diff_txt), "sections": previews,
        },
    }


def _normalize_test_focus_backslashes(rest: str) -> str:
    """Convert unquoted Windows path backslashes (e.g. `tests\\test_a.py`) to `/` before POSIX shlex."""
    if "\\" not in rest:
        return rest
    out: list[str] = []
    quote: str | None = None
    n = len(rest)
    for i, ch in enumerate(rest):
        if quote is not None:
            out.append(ch)
            if ch == quote:
                quote = None
        elif ch in ("'", '"'):
            quote = ch
            out.append(ch)
        elif ch == "\\" and (i + 1 < n) and rest[i + 1] not in (" ", "\t", "'", '"'):
            out.append("/")
        else:
            out.append(ch)
    return "".join(out)


def _parse_test_focus(repo_root: Path, focus: str) -> tuple[str, list[str] | None, str | None]:
    rest = focus.split(":", 1)[1].strip() if ":" in focus else ""
    if "\x00" in rest:
        return "unittest", None, "[TEST_REJECTED] Invalid test focus: NUL byte not permitted."
    if not rest:
        args = ["discover", "-s", "tests"] if (repo_root / "tests").is_dir() else ["discover"]
        return "unittest", [sys.executable, "-B", "-m", "unittest", *args], None
    norm_rest = _normalize_test_focus_backslashes(rest) if os.name != "nt" else rest
    try:
        tokens = split_cmd_tokens(norm_rest, split_fn=shlex.split)
    except ValueError as exc:
        return "unittest", None, f"[TEST_REJECTED] Invalid test focus syntax: {exc}"
    runner = tokens.pop(0).lower() if (tokens and tokens[0].lower() in {"unittest", "pytest"}) else "unittest"
    forbid, safe_args, expect_flag = load_forbidden_segments(repo_root), [], ""

    def _check_flag_val(flag_name: str, val: str, raw_tok: str) -> str | None:
        if not val or any(c in val for c in (";", "|", "&", "`", "$", "\x00")):
            return f"[TEST_REJECTED] Unsafe flag value: {raw_tok!r}"
        if flag_name in _SAFE_TEST_PATH_VAL_FLAGS:
            cand_dir = (repo_root / val.replace("\\", "/")).resolve(strict=False)
            if not is_path_within(cand_dir, repo_root):
                return f"[TEST_REJECTED] Test path escapes repo: {raw_tok!r}"
            if (sec_dir := inspect_path_security(cand_dir, forbidden_segments=forbid)) is not None:
                return f"[TEST_REJECTED] {sec_dir}"
        return None

    for tok in tokens:
        if expect_flag:
            if tok.startswith("-"):
                return runner, None, f"[TEST_REJECTED] Unsafe flag value: {tok!r}"
            if (val_err := _check_flag_val(expect_flag, tok, tok)) is not None:
                return runner, None, val_err
            safe_args.append(tok)
            expect_flag = ""
            continue
        if tok in _SAFE_TEST_FLAGS:
            safe_args.append(tok)
            continue
        if (eq_flag := next((f for f in _SAFE_TEST_VAL_FLAGS if tok.startswith(f + "=")), None)) is not None:
            if (val_err := _check_flag_val(eq_flag, tok.split("=", 1)[1], tok)) is not None:
                return runner, None, val_err
            safe_args.append(tok)
            continue
        if tok in _SAFE_TEST_VAL_FLAGS:
            safe_args.append(tok)
            expect_flag = tok
            continue
        if tok.startswith("-"):
            return runner, None, f"[TEST_REJECTED] Disallowed test flag: {tok!r}"
        norm_tok = re.sub(r"/+", "/", tok.replace("\\", "/"))
        path_part = norm_tok.split("::", 1)[0] if (runner == "pytest" and "::" in norm_tok) else norm_tok
        try:
            cand = (repo_root / path_part).resolve(strict=False)
            exists = cand.exists()
        except (OSError, ValueError):
            return runner, None, f"[TEST_REJECTED] Invalid test target: {tok!r}"
        if exists:
            if not is_path_within(cand, repo_root):
                return runner, None, f"[TEST_REJECTED] Test path escapes repo: {tok!r}"
            if (sec := inspect_path_security(cand, forbidden_segments=forbid)) is not None:
                return runner, None, f"[TEST_REJECTED] {sec}"
            safe_args.append(norm_tok)
        elif _PY_MODULE_RE.match(tok):
            safe_args.append(tok)
        else:
            return runner, None, f"[TEST_REJECTED] Unknown or out-of-repo test target: {tok!r}"
    if expect_flag:
        return runner, None, "[TEST_REJECTED] Missing value after test flag."
    if runner == "pytest" and "-q" not in safe_args and "-v" not in safe_args:
        safe_args.insert(0, "-q")
    return runner, [sys.executable, "-B", "-m", runner, *safe_args], None


def _clean_output(text: str) -> str:
    return _clean_wire_text(text, keep_newlines=True)


def _distill_test_output(runner: str, rc: int, stdout: str, stderr: str, elapsed_s: float) -> tuple[str, list[str]]:
    combined = _clean_output((stdout + "\n" + stderr).strip())
    if rc == 0:
        if (m_u := _UNITTEST_RAN_RE.search(combined)):
            return f"PASS ({runner}): Ran {m_u.group(1)} test(s) in {m_u.group(2)} (rc=0)."[:250], []
        if (m_p := _PYTEST_SUM_RE.search(combined)):
            return f"PASS ({runner}): {m_p.group(1).strip()[:180]} (rc=0)."[:250], []
        last = next((ln.strip() for ln in reversed(combined.splitlines()) if ln.strip()), "OK")
        return f"PASS ({runner}): {last[:180]} ({elapsed_s:.2f}s, rc=0)."[:250], []
    lines, failures, ctx = combined.splitlines(), [], 0
    for ln in lines:
        s = ln.rstrip()
        if _FAIL_HDR_RE.match(s.strip()):
            failures.append(s[:220])
            ctx = 8
        elif ctx > 0 and s.strip():
            failures.append(s[:220])
            ctx -= 1
        elif not s.strip():
            ctx = 0
        if len(failures) >= 60:
            break
    failures = failures or [ln[:220] for ln in lines[-30:] if ln.strip()]
    tail = "\n".join(failures)
    if len(tail) > 2400:
        tail = tail[:2360] + "\n... [truncated]"
    return f"FAIL ({runner}, rc={rc}, {elapsed_s:.2f}s): {len(failures)} diagnostic line(s)."[:250], tail.splitlines()


def run_test_distiller(repo_root: Path, *, focus: str = "tests", timeout_s: float | None = None) -> dict[str, Any]:
    """Run allowlisted unittest/pytest and distill into <=250 B pass receipt or surgical fail tracebacks."""
    runner, argv, err = _parse_test_focus(repo_root, focus)
    if err or not argv:
        return {"ok": False, "runner": runner, "ran": False, "returncode": -1, "receipt": err or "[TEST_REJECTED]", "failures": []}
    eff_to = env_float("APPRENTICE_SYNC_BUDGET_S", 90.0, minimum=15.0) if timeout_s is None else float(timeout_s)
    t0 = time.perf_counter()
    try:
        with tempfile.TemporaryDirectory(prefix="apprentice_test_cache_") as tmp_cache:
            test_env = _clean_env(repo_root)
            test_env["APPRENTICE_CACHE_DIR"] = tmp_cache
            proc = subprocess.run(
                argv,
                cwd=safe_subprocess_cwd(repo_root),
                env=test_env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=eff_to,
                check=False,
                preexec_fn=_smoke_rlimits(eff_to),
                **subprocess_isolation_kwargs(),
            )
        elapsed_s = round(time.perf_counter() - t0, 3)
        raw_b = len((proc.stdout + proc.stderr).encode("utf-8", errors="ignore"))
        receipt, failures = _distill_test_output(runner, proc.returncode, proc.stdout, proc.stderr, elapsed_s)
        return {
            "ok": proc.returncode == 0, "runner": runner, "ran": True, "returncode": proc.returncode,
            "elapsed_s": elapsed_s, "raw_output_bytes": raw_b, "receipt": receipt,
            **({"failures": failures} if failures else {}),
        }
    except subprocess.TimeoutExpired as exc:
        elapsed_s = round(time.perf_counter() - t0, 3)
        raw_parts = [
            b.decode("utf-8", errors="replace") if isinstance(b, bytes) else (b or "")
            for b in (exc.stdout, exc.stderr)
        ]
        partial_txt = "\n".join(p for p in raw_parts if p)
        _, partial_failures = _distill_test_output(runner, -1, partial_txt, "", elapsed_s) if partial_txt.strip() else ("", [])
        hint = f"FAIL ({runner}): timed out after {eff_to:g}s; retry with targeted focus='tests:<file>' or async_job=True."
        return {
            "ok": False, "runner": runner, "ran": True, "returncode": -1, "elapsed_s": elapsed_s,
            "receipt": hint[:250], "failures": partial_failures[:20] + [_clean_output(str(exc))[:300]],
        }
    except OSError as exc:
        clean_err = _clean_output(str(exc))
        return {
            "ok": False, "runner": runner, "ran": True, "returncode": -1,
            "elapsed_s": round(time.perf_counter() - t0, 3),
            "receipt": f"FAIL ({runner}): {clean_err[:200]}", "failures": [clean_err[:400]],
        }


def list_registered_validators(*, config_path: Path | None = None) -> tuple[list[str], str | None]:
    try:
        return sorted(load_user_validators_config(config_path=config_path).keys()), None
    except SafetyFirewallError as exc:
        return [], str(exc)


def _expand_validator_argv(cmd: list[str], repo_root: Path, files: list[Path]) -> list[str]:
    out: list[str] = []
    for tok in cmd:
        if tok == "{files}":
            out.extend(str(f) for f in files)
        elif tok == "{python}":
            out.append(sys.executable)
        elif tok == "{repo}":
            out.append(str(repo_root))
        else:
            out.append(tok.replace("{python}", sys.executable).replace("{repo}", str(repo_root)))
    return out


def _distill_validator_pass(name: str, combined: str, elapsed_ms: float, max_bytes: int) -> str:
    clean = _clean_output(combined).strip()
    if (m_vrf := re.search(r"(VRF-[0-9a-fA-F]{6,24}|SBX-[0-9A-Za-z_-]{8,32})", clean)):
        return _cap_utf8_bytes(f"PASS [{name}] ({elapsed_ms:.1f}ms) {m_vrf.group(1)}", max_bytes, suffix="")
    if (m_u := _UNITTEST_RAN_RE.search(clean)):
        return _cap_utf8_bytes(f"PASS [{name}] ({elapsed_ms:.1f}ms): Ran {m_u.group(1)} test(s) in {m_u.group(2)}", max_bytes, suffix="")
    tail = next((ln.strip() for ln in reversed(clean.splitlines()) if ln.strip()), "OK")
    return _cap_utf8_bytes(f"PASS [{name}] ({elapsed_ms:.1f}ms): {tail}", max_bytes, suffix="")


def run_user_validators(
    repo_root: Path, target_files: list[Path], *, focus: str = "validators", config_path: Path | None = None,
) -> dict[str, Any]:
    """Run user-owned allowlisted validators from ~/.config/apprentice/validators.json (0 repo-file trust)."""
    try:
        registry = load_user_validators_config(config_path=config_path)
    except SafetyFirewallError as exc:
        return {"ok": False, "error": str(exc), "results": []}
    rest = focus.split(":", 1)[1].strip() if ":" in focus else ""
    explicit_request = ":" in focus
    requested = [x.strip() for x in rest.split(",") if x.strip()] if rest else ([] if explicit_request else sorted(registry.keys()))
    if explicit_request and not requested:
        return {
            "ok": False, "configured": bool(registry),
            "error": f"Invalid empty validator selection in focus: {focus!r}", "results": [],
        }
    if not registry:
        if requested:
            return {
                "ok": False, "configured": False,
                "error": f"Unknown validator(s): {requested}. No user validators configured in ~/.config/apprentice/validators.json.",
                "results": [],
            }
        return {"ok": True, "configured": False, "message": "No user validators configured in ~/.config/apprentice/validators.json.", "results": []}
    if unknown := [n for n in requested if n not in registry]:
        return {"ok": False, "configured": True, "error": f"Unknown validator(s): {unknown}. Registered: {sorted(registry.keys())}", "results": []}

    def _run_one_validator(name: str) -> dict[str, Any]:
        spec = registry[name]
        exts = spec["file_extensions"]
        matched = [f for f in target_files if f.suffix.lower() in exts] if exts else list(target_files)
        if exts and not matched:
            return {"name": name, "ok": True, "skipped": True, "receipt": f"SKIP [{name}]: no matching {exts} files."}
        argv, t0 = _expand_validator_argv(spec["cmd"], repo_root, matched), time.perf_counter()
        try:
            proc = subprocess.run(
                argv, cwd=safe_subprocess_cwd(repo_root), env=_clean_env(repo_root),
                capture_output=True, text=True, encoding="utf-8", errors="replace",
                timeout=spec["timeout_s"], check=False, preexec_fn=_smoke_rlimits(spec["timeout_s"]),
                **subprocess_isolation_kwargs(),
            )
            ms = round((time.perf_counter() - t0) * 1000.0, 2)
            comb = (proc.stdout + "\n" + proc.stderr).strip()
            raw_b = len(comb.encode("utf-8", errors="ignore"))
            if proc.returncode == 0:
                return {"name": name, "ok": True, "returncode": 0, "elapsed_ms": ms, "raw_output_bytes": raw_b, "receipt": _distill_validator_pass(name, comb, ms, spec["pass_max_bytes"])}
            return {"name": name, "ok": False, "returncode": proc.returncode, "elapsed_ms": ms, "raw_output_bytes": raw_b, "receipt": f"FAIL [{name}] (rc={proc.returncode}, {ms:.1f}ms)", "tail": _clean_output(comb)[-1200:]}
        except (subprocess.TimeoutExpired, OSError) as exc:
            return {"name": name, "ok": False, "returncode": -1, "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2), "receipt": f"FAIL [{name}]: {_clean_output(str(exc))[:200]}"}

    if len(requested) > 1:
        with ThreadPoolExecutor(max_workers=min(4, len(requested)), thread_name_prefix="apprentice-val") as pool:
            results = list(pool.map(_run_one_validator, requested))
    else:
        results = [_run_one_validator(name) for name in requested]
    all_ok = all(bool(r.get("ok")) for r in results)
    return {"ok": all_ok, "configured": True, "results": results}
