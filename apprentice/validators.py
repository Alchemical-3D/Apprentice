"""0-GPU deterministic validators, test receipt distiller, and user validator registry."""
from __future__ import annotations

import os, re, shlex, subprocess, sys, tempfile, time
from pathlib import Path
from typing import Any

from ._text_safety import (
    INJECTION_TAG_RE as _INJECTION_TAG_RE,
    cap_utf8_bytes as _cap_utf8_bytes,
    redact_extended_secrets as _redact_extended_secrets,
    strip_ansi_and_ctrl as _strip_ansi_and_ctrl,
    strip_bidi_and_invisible as _strip_bidi_and_invisible,
    strip_private_key_blocks_bytes as _strip_private_key_blocks,
)
from .grounding import _smoke_rlimits, run_deterministic_review_checks
from .planner import capture_git_diff, discover_diff_manifest, format_diff_with_real_lines
from .safety import (
    SafetyFirewallError,
    _unquote_nonposix_token,
    env_float,
    inspect_path_security,
    is_path_within,
    load_forbidden_segments,
    load_user_validators_config,
    safe_subprocess_cwd,
    sanitize_exec_path as _sanitize_exec_path,
    split_cmd_tokens,
    subprocess_isolation_kwargs,
)

_SAFE_TEST_FLAGS = frozenset({"-v", "--verbose", "-q", "--quiet", "-f", "--failfast", "-c", "--catch", "-b", "--buffer", "-x", "--exitfirst", "discover"})
_SAFE_TEST_VAL_FLAGS = frozenset({"-k", "-s", "-p", "--pattern", "--start-directory", "--tb", "--maxfail"})
_SAFE_TEST_PATH_VAL_FLAGS = frozenset({"-s", "--start-directory"})
_PY_MODULE_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.]*$")
_UNITTEST_RAN_RE = re.compile(r"Ran\s+(\d+)\s+tests?\s+in\s+([0-9.]+s)")
_PYTEST_SUM_RE = re.compile(r"(\d+\s+(?:passed|failed|error|skipped)[^\n]{0,120})", re.I)
_FAIL_HDR_RE = re.compile(r"^(?:={4,}\s*$|FAIL:|ERROR:|FAILED\b|Traceback\b|AssertionError\b|[A-Za-z_]*Error:|E\s{3,})")


def _clean_env(repo_root: Path) -> dict[str, str]:
    tmp = tempfile.gettempdir()
    env: dict[str, str] = {
        "PATH": _sanitize_exec_path(os.environ.get("PATH", "/usr/bin:/bin"), repo_root),
        "HOME": os.environ.get("HOME", tmp),
        "TMPDIR": os.environ.get("TMPDIR", tmp), "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONPATH": str(repo_root), "APPRENTICE_REPO_ROOT": str(repo_root),
    }
    for k in (
        "LANG", "LC_ALL", "SYSTEMROOT", "COMSPEC", "PATHEXT", "WINDIR",
        "USERPROFILE", "HOMEDRIVE", "HOMEPATH", "TEMP", "TMP", "LOCALAPPDATA", "APPDATA",
        "APPRENTICE_CACHE_DIR",
    ):
        if os.environ.get(k):
            env[k] = os.environ[k]
    return env


_DOC_ONLY_SUFFIXES = frozenset({".md", ".mdx", ".txt", ".rst"})
_LOCKFILE_NAMES = frozenset({
    "package-lock.json", "yarn.lock", "pnpm-lock.yaml", "poetry.lock",
    "cargo.lock", "uv.lock", "gemfile.lock", "composer.lock", "pipfile.lock",
    "go.sum", "flake.lock",
})
_GENERATED_SUFFIXES = frozenset({".lock", ".svg", ".map"})
_MINIFIED_ENDINGS = (".min.js", ".min.css")
_HASH_COMMENT_SUFFIXES = frozenset({".py", ".sh", ".bash", ".zsh", ".cfg", ".ini", ".toml", ".yaml", ".yml"})
_SLASH_COMMENT_SUFFIXES = frozenset({".js", ".ts", ".tsx", ".jsx", ".c", ".cc", ".cpp", ".h", ".hpp", ".go", ".rs", ".java"})
_ADDED_DIFF_LINE_RE = re.compile(r"^(\d+):\s*\+(.*)$")
_NUMBERED_DIFF_LINE_RE = re.compile(r"^(\d+):\s?(.*)$")


def count_diff_lines(diff_lines: list[str]) -> tuple[int, int]:
    """Count (+added, -removed) lines in formatted real-line diff lines (<0.05 ms, precompiled regex)."""
    add_n = sum(1 for ln in diff_lines if _ADDED_DIFF_LINE_RE.match(ln))
    rem_n = sum(1 for ln in diff_lines if ln.startswith("-: -"))
    return add_n, rem_n


def classify_path_diff_skip(fname: str) -> str | None:
    """Single-source-of-truth path triage (<0.05 ms): return skip reason for docs/lockfiles/generated assets, else None."""
    p = Path(fname)
    low_name = p.name.lower()
    suf = p.suffix.lower()
    if suf in _DOC_ONLY_SUFFIXES:
        return "doc_only"
    if low_name in _LOCKFILE_NAMES or suf in _GENERATED_SUFFIXES or low_name.endswith(_MINIFIED_ENDINGS):
        return "lockfile_or_generated"
    return None


def classify_diff_risk(fname: str, diff_section_lines: list[str]) -> tuple[bool, str, int, set[int]]:
    """Stage-1 0-GPU Risk-Triage (<1 ms): skip GPU on empty/doc/lockfile/whitespace/comment diffs & extract changed line anchors."""
    body = diff_section_lines[1:] if (diff_section_lines and diff_section_lines[0].startswith("=== FILE:")) else list(diff_section_lines)
    changed_texts: list[str] = []
    changed_lines: set[int] = set()
    pending_del = False
    last_ln: int | None = None
    for ln in body:
        if ln.startswith("# @@ "):
            if pending_del and last_ln is not None:
                changed_lines.add(last_ln)
            pending_del = False
            continue
        if ln.startswith("-: -"):
            changed_texts.append(ln[4:])
            pending_del = True
            continue
        if (m_add := _ADDED_DIFF_LINE_RE.match(ln)):
            ln_no = int(m_add.group(1))
            changed_lines.add(ln_no)
            changed_texts.append(m_add.group(2))
            last_ln, pending_del = ln_no, False
            continue
        if (m_num := _NUMBERED_DIFF_LINE_RE.match(ln)):
            ln_no = int(m_num.group(1))
            if pending_del:
                changed_lines.add(ln_no)
                pending_del = False
            last_ln = ln_no
    if pending_del and last_ln is not None:
        changed_lines.add(last_ln)

    chg_cnt = len(changed_texts)
    if chg_cnt == 0:
        return False, "empty_diff", 0, set()
    if (path_skip := classify_path_diff_skip(fname)) is not None:
        return False, path_skip, chg_cnt, changed_lines
    suf = Path(fname).suffix.lower()
    non_blank = [t.strip() for t in changed_texts if t.strip()]
    if not non_blank:
        return False, "whitespace_only", chg_cnt, changed_lines
    if suf in _HASH_COMMENT_SUFFIXES and all(t.startswith(("#", ";")) if suf in {".ini", ".cfg"} else t.startswith("#") for t in non_blank):
        return False, "comment_only", chg_cnt, changed_lines
    if suf in _SLASH_COMMENT_SUFFIXES and all(t.startswith(("//", "/*", "*", "*/")) for t in non_blank):
        return False, "comment_only", chg_cnt, changed_lines
    return True, "code_or_config", chg_cnt, changed_lines


def triage_diff_manifest(
    repo_root: Path, *, paths: list[Path] | None = None,
) -> tuple[list[Path], list[Path], list[dict[str, Any]], bool]:
    """Single-source-of-truth (<3 ms) diff manifest partition into (code_paths, doc_paths, skipped_entries, had_manifest)."""
    manifest = discover_diff_manifest(repo_root, paths=paths)
    if not manifest:
        return [], [], [], False
    code_paths: list[Path] = []
    doc_paths: list[Path] = []
    skipped: list[dict[str, Any]] = []
    for entry in manifest:
        rel, cand, chg_n = str(entry["file"]), entry["path"], int(entry["changed_lines"])
        if entry["is_binary"]:
            skipped.append({"file": rel, "reason": "non_code_diff:binary", "changed_lines": 0})
            continue
        if not entry["exists"]:
            skipped.append({"file": rel, "reason": "deleted_file", "changed_lines": chg_n})
            continue
        if (path_skip := classify_path_diff_skip(rel)) is not None:
            skipped.append({"file": rel, "reason": f"non_code_diff:{path_skip}", "changed_lines": chg_n})
            if path_skip == "doc_only":
                doc_paths.append(cand)
            continue
        code_paths.append(cand)
    return code_paths, doc_paths, skipped, True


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
        added += a; removed += r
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
            truncated = True; break
        used += len(body)
        previews.append({"file": fname, "bytes": rbytes, "truncated": False, "diff": body})
    return {
        **base,
        "git_diff": {
            "has_changes": True, **files_meta, "added_lines": added, "removed_lines": removed,
            "truncated": truncated or ("\n... [diff truncated at " in diff_txt), "sections": previews,
        },
    }


def compact_cpu_checks_diff(cpu_checks: dict[str, Any]) -> dict[str, Any]:
    """Return non-mutating copy of `cpu_checks` with `git_diff` reduced to compact summary (no raw `sections`)."""
    if not isinstance(cpu_checks, dict):
        return cpu_checks
    gd = cpu_checks.get("git_diff")
    if not isinstance(gd, dict) or ("sections" not in gd and "truncated" not in gd):
        return cpu_checks
    compact_gd = {k: v for k, v in gd.items() if k not in {"sections", "truncated"}}
    return {**cpu_checks, "git_diff": compact_gd}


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
            safe_args.append(tok); expect_flag = ""; continue
        if tok in _SAFE_TEST_FLAGS:
            safe_args.append(tok); continue
        if (eq_flag := next((f for f in _SAFE_TEST_VAL_FLAGS if tok.startswith(f + "=")), None)) is not None:
            if (val_err := _check_flag_val(eq_flag, tok.split("=", 1)[1], tok)) is not None:
                return runner, None, val_err
            safe_args.append(tok); continue
        if tok in _SAFE_TEST_VAL_FLAGS:
            safe_args.append(tok); expect_flag = tok; continue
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
    raw = _strip_bidi_and_invisible(_strip_ansi_and_ctrl(text, keep_newlines=True))
    if "PRIVATE KEY-----" in raw:
        raw = _strip_private_key_blocks(raw.encode("utf-8", errors="replace")).decode("utf-8", errors="replace")
    return _INJECTION_TAG_RE.sub("[STRIPPED:TAG]", _redact_extended_secrets(raw))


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
            failures.append(s[:220]); ctx = 8
        elif ctx > 0 and s.strip():
            failures.append(s[:220]); ctx -= 1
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
        return {"ok": proc.returncode == 0, "runner": runner, "ran": True, "returncode": proc.returncode, "elapsed_s": elapsed_s, "raw_output_bytes": raw_b, "receipt": receipt, **({"failures": failures} if failures else {})}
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
            "ok": False,
            "runner": runner,
            "ran": True,
            "returncode": -1,
            "elapsed_s": elapsed_s,
            "receipt": hint[:250],
            "failures": partial_failures[:20] + [_clean_output(str(exc))[:300]],
        }
    except OSError as exc:
        clean_err = _clean_output(str(exc))
        return {"ok": False, "runner": runner, "ran": True, "returncode": -1, "elapsed_s": round(time.perf_counter() - t0, 3), "receipt": f"FAIL ({runner}): {clean_err[:200]}", "failures": [clean_err[:400]]}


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
            "ok": False,
            "configured": bool(registry),
            "error": f"Invalid empty validator selection in focus: {focus!r}",
            "results": [],
        }
    if not registry:
        if requested:
            return {
                "ok": False,
                "configured": False,
                "error": f"Unknown validator(s): {requested}. No user validators configured in ~/.config/apprentice/validators.json.",
                "results": [],
            }
        return {"ok": True, "configured": False, "message": "No user validators configured in ~/.config/apprentice/validators.json.", "results": []}
    if unknown := [n for n in requested if n not in registry]:
        return {"ok": False, "configured": True, "error": f"Unknown validator(s): {unknown}. Registered: {sorted(registry.keys())}", "results": []}

    results, all_ok = [], True
    for name in requested:
        spec = registry[name]
        exts = spec["file_extensions"]
        matched = [f for f in target_files if f.suffix.lower() in exts] if exts else list(target_files)
        if exts and not matched:
            results.append({"name": name, "ok": True, "skipped": True, "receipt": f"SKIP [{name}]: no matching {exts} files."})
            continue
        argv, t0 = _expand_validator_argv(spec["cmd"], repo_root, matched), time.perf_counter()
        try:
            proc = subprocess.run(
                argv,
                cwd=safe_subprocess_cwd(repo_root),
                env=_clean_env(repo_root),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=spec["timeout_s"],
                check=False,
                preexec_fn=_smoke_rlimits(spec["timeout_s"]),
                **subprocess_isolation_kwargs(),
            )
            ms = round((time.perf_counter() - t0) * 1000.0, 2)
            comb = (proc.stdout + "\n" + proc.stderr).strip()
            raw_b = len(comb.encode("utf-8", errors="ignore"))
            if proc.returncode == 0:
                results.append({"name": name, "ok": True, "returncode": 0, "elapsed_ms": ms, "raw_output_bytes": raw_b, "receipt": _distill_validator_pass(name, comb, ms, spec["pass_max_bytes"])})
            else:
                all_ok = False
                results.append({"name": name, "ok": False, "returncode": proc.returncode, "elapsed_ms": ms, "raw_output_bytes": raw_b, "receipt": f"FAIL [{name}] (rc={proc.returncode}, {ms:.1f}ms)", "tail": _clean_output(comb)[-1200:]})
        except (subprocess.TimeoutExpired, OSError) as exc:
            all_ok = False
            results.append({"name": name, "ok": False, "returncode": -1, "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2), "receipt": f"FAIL [{name}]: {_clean_output(str(exc))[:200]}"})
    return {"ok": all_ok, "configured": True, "results": results}
