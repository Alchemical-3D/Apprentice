"""Deterministic grounding, code checks, and optional Homunculus oracle bridge.

Core Philosophy (#1 Accuracy & Truth without 500-line regex/LLM repair loops):
  1. Ask local models for compact structured JSON items containing exact
     `file`, `start_line`, `end_line`, `quote`, and `finding`.
  2. Verify every line span and quote in <1 ms pure Python against the real
     files (using longest-matching POSIX path suffix per PRIN-06, with ±2 line
     auto-snap on exact quote matches).
  3. Validate drafted code via `ast.parse`/`py_compile` + optional smoke command.
  4. Automatically plug in Homunculus CPU oracles (`audit_data_boundary.py`,
     `audit_repo_docs.py`) when `HOMUNCULUS_ROOT` is present — and degrade
     cleanly to built-in stdlib checks when running standalone.
"""
from __future__ import annotations

import ast
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path
from typing import Any

from .safety import is_path_within, safe_subprocess_cwd, strip_dot_slash

FENCED_BLOCK_RE = re.compile(r"```(?:[a-zA-Z0-9_+-]*)\r?\n(.*?)```", re.DOTALL)
_JSON_ESCAPE_FIX_RE = re.compile(r'\\(["\\/bfnrt]|u[0-9a-fA-F]{4}|.)')
_QUOTE_PREFIX_RE = re.compile(r"^\s*(?:\d+:\s*)?(?:[+-](?![+-])\s*)?")
SECRET_PATTERN_RE = re.compile(
    r"(?:"
    r"AKIA[0-9A-Z]{16}"
    r"|-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----"
    r"|gh[pousr]_[A-Za-z0-9]{36,}"
    r"|github_pat_[A-Za-z0-9_]{50,}"
    r"|sk-(?:ant-[A-Za-z0-9_-]{20,}|proj-[A-Za-z0-9_-]{20,}|[A-Za-z0-9_-]{20,})"
    r"|AIza[0-9A-Za-z_-]{35}"
    r"|xox[abprs]-[0-9A-Za-z-]{10,}"
    r"|(?i:(?:api[_-]?key|secret[_-]?key|access[_-]?token|auth[_-]?token|client[_-]?secret)\s*[:=]\s*['\"][A-Za-z0-9_./+=-]{16,}['\"])"
    r")"
)
ALLOWED_SMOKE_MODULES = frozenset({"unittest", "pytest"})
ALLOWED_PYTHON_BINS = frozenset({"python", "python3", Path(sys.executable).name.lower()})


def redact_secrets(text: str) -> str:
    """Replace any detected secret literals before returning text to the cloud."""
    if not text:
        return text
    return SECRET_PATTERN_RE.sub("[REDACTED:SECRET]", text)


def _fix_invalid_json_escapes(text: str) -> str:
    return _JSON_ESCAPE_FIX_RE.sub(
        lambda m: m.group(0) if (m.group(1)[0] in '"\\/bfnrt' or len(m.group(1)) == 5) else ("\\\\" + m.group(1)),
        text,
    )


def parse_structured_response(raw_text: str) -> dict[str, Any]:
    """Parse structured JSON response from local model with raw_decode & escape recovery."""
    txt = (raw_text or "").strip()
    candidates = [m.group(1).strip() for m in FENCED_BLOCK_RE.finditer(txt)]
    candidates.append(txt)
    brace_start, brace_end = txt.find("{"), txt.rfind("}")
    if brace_start != -1:
        if brace_end > brace_start:
            candidates.append(txt[brace_start : brace_end + 1])
        candidates.append(txt[brace_start:])

    for cand in dict.fromkeys(candidates):
        if not cand.startswith("{"):
            continue
        for attempt_str, strict_flag in ((cand, True), (_fix_invalid_json_escapes(cand), False)):
            try:
                obj, _ = json.JSONDecoder(strict=strict_flag).raw_decode(attempt_str)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict) and ("items" in obj or "summary" in obj or "open_questions" in obj):
                return {
                    "parsed_json": True,
                    "summary": str(obj.get("summary") or "").strip(),
                    "items": obj.get("items") if isinstance(obj.get("items"), list) else [],
                    "open_questions": obj.get("open_questions") if isinstance(obj.get("open_questions"), list) else [],
                }
    return {"parsed_json": False, "summary": txt[:400], "items": [], "open_questions": [], "raw_fallback": txt}


def _build_source_index(
    source_paths: list[Path],
    repo_root: Path | None = None,
    virtual_sources: dict[str, list[str]] | None = None,
) -> tuple[dict[str, tuple[str, list[str]] | None], dict[str, list[tuple[str, list[str]]]]]:
    """Index files by POSIX path suffixes (longest match first, None on collision) and basename fallback."""
    by_suffix: dict[str, tuple[str, list[str]] | None] = {}
    by_basename: dict[str, list[tuple[str, list[str]]]] = {}

    def _put_suffix(key: str, val: tuple[str, list[str]]) -> None:
        if key not in by_suffix:
            by_suffix[key] = val
        elif by_suffix[key] is not None and by_suffix[key][0] != val[0]:
            by_suffix[key] = None

    def _register(rel_posix: str, lines: list[str]) -> None:
        norm = strip_dot_slash(rel_posix)
        low = norm.lower()
        parts = [p for p in low.split("/") if p]
        for k in range(2, min(len(parts), 5) + 1):
            _put_suffix("/".join(parts[-k:]), (norm, lines))
        by_suffix[low] = (norm, lines)
        bn = parts[-1] if parts else low
        by_basename.setdefault(bn, []).append((norm, lines))

    seen: set[Path] = set()
    for p in source_paths:
        res = p.resolve(strict=False)
        if res in seen or not res.is_file():
            continue
        seen.add(res)
        rel = (
            res.relative_to(repo_root.resolve(strict=False)).as_posix()
            if (repo_root is not None and is_path_within(res, repo_root))
            else res.name
        )
        try:
            lines = res.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        _register(rel, lines)

    for vname, vlines in (virtual_sources or {}).items():
        _register(vname, vlines)

    return by_suffix, by_basename


def _normalize_ws(text: str) -> str:
    # Collapse literal \n/\t escapes, Python adjacent string joins (`" "` / `' '`), Markdown backticks,
    # and multi-line bracket padding (`(\n  arg,\n)` -> `(arg)`) without touching identifiers/numbers/operators.
    cleaned = (text or "").replace("\\n", " ").replace("\\t", " ")
    cleaned = re.sub(r'"\s+"|\'\s+\'', "", cleaned)
    cleaned = cleaned.replace("`", "")
    cleaned = " ".join(cleaned.split()).lower()
    cleaned = re.sub(r"([(\[{])\s+", r"\1", cleaned)
    cleaned = re.sub(r",?\s+([)\]}])", r"\1", cleaned)
    return cleaned


def _quote_matches_in_order(
    quote: str, window_norm: str, *, strip_md_bold: bool = False, normalize_quotes: bool = False,
) -> tuple[bool, bool]:
    """Check exact contiguous match, or ordered verbatim match across `...` elided fragments."""
    q_norm = _normalize_ws(_QUOTE_PREFIX_RE.sub("", quote or "").strip())
    if strip_md_bold:
        q_norm, window_norm = q_norm.replace("**", ""), window_norm.replace("**", "")
    if normalize_quotes:
        q_norm, window_norm = q_norm.replace("'", '"'), window_norm.replace("'", '"')
    if not q_norm:
        return False, False
    if q_norm in window_norm:
        return True, False
    if "..." in q_norm or "…" in q_norm:
        # Handle `( ... )` elided parameter lists & multi-line `...` joins strictly in order
        parts = [re.sub(r"^[):,\s]+", "", seg).strip(" (") for seg in re.split(r"\.{3,}|…", q_norm)]
        meaningful = [p for p in parts if len(p) >= 4]
        if meaningful:
            pos = 0
            for frag in meaningful:
                idx = window_norm.find(frag, pos)
                if idx == -1:
                    return False, True
                pos = idx + len(frag)
            return True, True
    return False, False


def verify_grounded_items(
    items: list[Any], *, source_paths: list[Path], repo_root: Path | None = None, virtual_sources: dict[str, list[str]] | None = None,
) -> dict[str, Any]:
    """Deterministically verify line anchors and quotes in <1 ms pure Python (location only)."""
    t0 = time.perf_counter()
    by_suffix, by_basename = _build_source_index(source_paths, repo_root, virtual_sources)
    verified_items: list[dict[str, Any]] = []
    verified_cnt = flagged_cnt = 0

    for raw in items:
        if not isinstance(raw, dict):
            continue
        f_raw = strip_dot_slash(str(raw.get("file") or ""))
        f_low = f_raw.lower()
        try:
            s_ln, e_ln = int(raw.get("start_line") or 0), int(raw.get("end_line") or raw.get("start_line") or 0)
        except (TypeError, ValueError):
            s_ln, e_ln = 0, 0
        quote, finding = str(raw.get("quote") or "").strip(), str(raw.get("finding") or "").strip()
        entry: dict[str, Any] = {
            "file": f_raw, "start_line": s_ln, "end_line": e_ln,
            "quote": redact_secrets(quote), "finding": redact_secrets(finding),
            "severity": str(raw.get("severity") or "info").strip().lower(),
            "verified": False, "verify_note": "",
        }

        matched: tuple[str, list[str]] | None = None
        if f_low in by_suffix:
            matched = by_suffix[f_low]
            if matched is None:
                entry["verify_note"] = f"AMBIGUOUS_SUFFIX:{f_raw}"
        else:
            bn = Path(f_low).name if f_low else ""
            cands = by_basename.get(bn) or []
            if len(cands) == 1:
                matched = cands[0]
            elif len(cands) > 1:
                entry["verify_note"] = f"AMBIGUOUS_BASENAME:{bn}"

        fail_note = ""
        if matched is None:
            fail_note = entry["verify_note"] or f"UNKNOWN_FILE:{f_raw}"
        else:
            canonical_rel, lines = matched
            entry["file"], total = canonical_rel, len(lines)
            span = e_ln - s_ln + 1
            q_clean = _QUOTE_PREFIX_RE.sub("", quote).strip()
            q_norm = _normalize_ws(q_clean)
            if s_ln < 1 or e_ln < s_ln or e_ln > total:
                fail_note = f"OUT_OF_BOUNDS:{s_ln}-{e_ln} (max={total})"
            elif span > 160 or (s_ln == 1 and e_ln == total and total > 40):
                fail_note = f"SPAN_TOO_WIDE:{s_ln}-{e_ln} ({span}L)"
            elif not quote:
                fail_note = "NO_QUOTE"
            elif len(q_norm) < 6 or (len(q_norm) < 8 and len(q_norm.split()) < 2):
                fail_note = "QUOTE_TOO_SHORT"
        if fail_note:
            entry["verify_note"] = fail_note
            flagged_cnt += 1
            verified_items.append(entry)
            continue

        window_text = _normalize_ws("\n".join(lines[s_ln - 1 : e_ln]))
        ok_win, was_elided = _quote_matches_in_order(quote, window_text)
        if ok_win:
            entry["verified"], entry["verify_note"] = True, ("EXACT_ELIDED_SEGMENTS" if was_elided else "EXACT_ANCHOR_AND_QUOTE")
        elif _quote_matches_in_order(quote, window_text, normalize_quotes=True)[0]:
            entry["verified"], entry["verify_note"] = True, "EXACT_QUOTE_STYLE_NORMALIZED"
        elif canonical_rel.lower().endswith(".md") and _quote_matches_in_order(quote, window_text, strip_md_bold=True)[0]:
            entry["verified"], entry["verify_note"] = True, "EXACT_MD_EMPHASIS_NORMALIZED"
        else:
            # Auto-snap within ±3 lines if the exact quote shifted slightly
            lo, hi = max(1, s_ln - 3), min(total, e_ln + 3)
            wide_text = _normalize_ws("\n".join(lines[lo - 1 : hi]))
            if _quote_matches_in_order(quote, wide_text)[0] or _quote_matches_in_order(quote, wide_text, normalize_quotes=True)[0]:
                anchor_frag = _normalize_ws(re.split(r"\.{3,}|…", q_clean)[0]).replace("'", '"')[:24]
                snapped_s, snapped_e = s_ln, e_ln
                for idx in range(lo, hi + 1):
                    if anchor_frag and anchor_frag in _normalize_ws(lines[idx - 1]).replace("'", '"'):
                        snapped_s, snapped_e = idx, min(total, idx + (e_ln - s_ln))
                        break
                entry["start_line"], entry["end_line"] = snapped_s, snapped_e
                entry["verified"], entry["verify_note"] = True, f"SNAPPED_QUOTE:{snapped_s}-{snapped_e}"
            else:
                entry["verify_note"] = "QUOTE_MISMATCH"

        if entry["verified"]:
            verified_cnt += 1
        else:
            flagged_cnt += 1
        verified_items.append(entry)

    total_checked = verified_cnt + flagged_cnt
    return {
        "items": verified_items, "verified_count": verified_cnt, "flagged_count": flagged_cnt,
        "verified_pct": round(100.0 * verified_cnt / total_checked, 1) if total_checked > 0 else None,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def extract_fenced_code(raw_text: str) -> str:
    """Extract outermost fenced block (safe for nested ``` inside Markdown) or strip unclosed fence."""
    text = (raw_text or "").strip()
    m_open = re.search(r"(?m)^(`{3,})[a-zA-Z0-9_+-]*[ \t]*\r?\n", text)
    if m_open:
        ticks, body = m_open.group(1), text[m_open.end():]
        closes = list(re.finditer(rf"(?m)^[ \t]*{re.escape(ticks)}[ \t]*$", body))
        if closes:
            return body[:closes[-1].start()].strip() + "\n"
        return re.sub(rf"\r?\n?{re.escape(ticks)}\s*$", "", body).strip() + "\n"
    m = FENCED_BLOCK_RE.search(text)
    return (m.group(1) if m else text).strip() + "\n"


def _build_allowlisted_smoke_cmd(staged_path: Path, smoke_cmd: list[str] | str) -> tuple[list[str] | None, str | None]:
    """Allowlist smoke execution strictly to Python running staged_path or -m unittest/pytest."""
    if staged_path.suffix.lower() != ".py":
        return None, "[SMOKE_REJECTED] Only Python (.py) staged artifacts may run smoke_cmd."
    try:
        args = shlex.split(smoke_cmd, posix=(os.name != "nt")) if isinstance(smoke_cmd, str) else [str(a) for a in smoke_cmd]
    except ValueError as exc:
        return None, f"[SMOKE_REJECTED] Invalid smoke_cmd syntax: {exc}"
    if not args:
        return [sys.executable, "-B", str(staged_path)], None

    # Strip an explicit python/python3/sys.executable prefix and validate the remainder
    if Path(args[0]).name.lower() in ALLOWED_PYTHON_BINS or args[0] == sys.executable:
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


def _scrubbed_smoke_env(stage_dir: Path, repo_root: Path | None) -> dict[str, str]:
    """Build a secret-free minimal environment for executing LLM-drafted smoke checks."""
    sd = str(stage_dir)
    env: dict[str, str] = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": sd, "TMPDIR": sd, "TEMP": sd, "TMP": sd, "PYTHONDONTWRITEBYTECODE": "1"}
    for k in ("LANG", "LC_ALL", "SYSTEMROOT", "COMSPEC"):
        if os.environ.get(k):
            env[k] = os.environ[k]
    if repo_root is not None and repo_root.is_dir():
        env["PYTHONPATH"] = str(repo_root)
        env["APPRENTICE_REPO_ROOT"] = str(repo_root)
    return env


def _smoke_rlimits(timeout_s: float) -> Any:
    """Return a POSIX preexec_fn applying CPU bounds, or None on Windows."""
    if os.name != "posix":
        return None
    cpu_lim = max(5, int(timeout_s) + 5)
    def _apply() -> None:
        try:
            import resource
            resource.setrlimit(resource.RLIMIT_CPU, (cpu_lim, cpu_lim))
        except (ImportError, OSError, ValueError):
            pass
    return _apply


def _populate_smoke_mirror(repo_root: Path, mroot: Path, target_rel: str, staged_path: Path) -> Path | None:
    """Build an ephemeral symlinked repo mirror placing staged_path at its real relative depth."""
    raw = Path(target_rel)
    try:
        rel = raw.resolve(strict=False).relative_to(repo_root.resolve(strict=False)) if raw.is_absolute() else raw
    except ValueError:
        return None
    if rel.is_absolute() or not rel.parts or ".." in rel.parts or ".git" in rel.parts or rel.name != staged_path.name:
        return None
    try:
        cur_src, cur_dst = repo_root.resolve(strict=False), mroot
        for i, part in enumerate(rel.parts):
            if cur_src.is_dir():
                for idx, ent in enumerate(cur_src.iterdir()):
                    if idx >= 512:
                        break
                    if ent.name != part:
                        os.symlink(ent, cur_dst / ent.name)
            if i < len(rel.parts) - 1:
                cur_src, cur_dst = cur_src / part, cur_dst / part
                cur_dst.mkdir(parents=True, exist_ok=True)
        dst = cur_dst / rel.name
        dst.write_bytes(staged_path.read_bytes())
        return dst
    except OSError:
        return None


def validate_staged_file(
    staged_path: Path, *, smoke_cmd: list[str] | str | None = None, repo_root: Path | None = None,
    target_rel: str | None = None, timeout_s: float = 20.0,
) -> dict[str, Any]:
    """Run deterministic syntax validation + allowlisted, env-scrubbed smoke check on a staged artifact."""
    result: dict[str, Any] = {"syntax_ok": True, "syntax_error": None, "smoke": None}
    suffix = staged_path.suffix.lower()

    if suffix == ".py":
        try:
            ast.parse(staged_path.read_text(encoding="utf-8"), filename=str(staged_path))
        except SyntaxError as exc:
            return {**result, "syntax_ok": False, "syntax_error": f"Line {exc.lineno}: {exc.msg}"}
    elif suffix == ".json":
        try:
            json.loads(staged_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            return {**result, "syntax_ok": False, "syntax_error": str(exc)}
    elif suffix == ".md":
        md_txt = staged_path.read_text(encoding="utf-8", errors="replace")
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
                    if (mir := _populate_smoke_mirror(repo_root, td, target_rel, staged_path)) is not None:
                        exec_path, mirror_root = mir, td
                except OSError:
                    pass
            cmd, reject_reason = _build_allowlisted_smoke_cmd(exec_path, smoke_cmd)
            if reject_reason or not cmd:
                result["smoke"] = {"ran": False, "ok": False, "returncode": -1, "elapsed_s": 0.0, "stdout": "", "stderr": reject_reason or "[SMOKE_REJECTED] Disallowed smoke_cmd."}
                return result
            env = _scrubbed_smoke_env(staged_path.parent, repo_root)
            if mirror_root is not None:
                env["PYTHONPATH"] = f"{mirror_root}{os.pathsep}{env.get('PYTHONPATH', '')}".rstrip(os.pathsep)
            is_mod_cmd = len(cmd) >= 3 and cmd[2] == "-m"
            base_root = mirror_root or repo_root
            run_cwd = exec_path.parent if (is_mod_cmd or base_root is None or not base_root.is_dir()) else base_root
            t0 = time.perf_counter()
            try:
                proc = subprocess.run(cmd, cwd=safe_subprocess_cwd(run_cwd), env=env, capture_output=True, text=True, timeout=timeout_s, check=False, preexec_fn=_smoke_rlimits(timeout_s))
                result["smoke"] = {"ran": True, "ok": proc.returncode == 0, "returncode": proc.returncode, "elapsed_s": round(time.perf_counter() - t0, 3), "stdout": proc.stdout.strip()[-1200:], "stderr": proc.stderr.strip()[-1200:]}
            except (subprocess.TimeoutExpired, OSError) as exc:
                is_to = isinstance(exc, subprocess.TimeoutExpired)
                result["smoke"] = {"ran": True, "ok": False, "returncode": -1, "elapsed_s": timeout_s if is_to else round(time.perf_counter() - t0, 3), "stderr": f"Smoke command timed out after {timeout_s}s." if is_to else f"Smoke command failed: {exc}"}
    return result


def _resolve_optional_homunculus_root(repo_root: Path | None = None) -> Path | None:
    """Locate optional sibling/configured Homunculus repo without hardcoding developer paths."""
    env_h = os.environ.get("HOMUNCULUS_ROOT", "").strip()
    cands = ([Path(os.path.expanduser(env_h))] if env_h else []) + ([repo_root.parent / "Homunculus"] if repo_root is not None else [])
    for c in cands:
        if (c / "scripts" / "audit_data_boundary.py").is_file():
            return c.resolve(strict=False)
    return None


def run_deterministic_review_checks(
    repo_root: Path,
    target_files: list[Path],
) -> dict[str, Any]:
    """Run sub-second CPU checks (AST, secrets, + optional Homunculus oracles if present)."""
    t0 = time.perf_counter()
    py_errors: list[dict[str, Any]] = []
    secret_hits: list[dict[str, Any]] = []

    for fp in target_files:
        if not fp.is_file():
            continue
        rel = fp.resolve(strict=False).relative_to(repo_root.resolve(strict=False)).as_posix() if is_path_within(fp, repo_root) else fp.name
        try:
            text = fp.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue

        if fp.suffix.lower() == ".py":
            try:
                ast.parse(text, filename=rel)
            except SyntaxError as exc:
                py_errors.append({"file": rel, "line": exc.lineno, "error": exc.msg})

        for ln_no, ln in enumerate(text.splitlines(), start=1):
            if SECRET_PATTERN_RE.search(ln):
                secret_hits.append({"file": rel, "line": ln_no, "type": "POTENTIAL_SECRET_LITERAL"})

    hom_root = _resolve_optional_homunculus_root(repo_root)
    hom_oracles: dict[str, Any] = {"available": hom_root is not None}

    def _run_oracle(args: list[str]) -> dict[str, Any]:
        try:
            proc = subprocess.run(args, cwd=safe_subprocess_cwd(repo_root), capture_output=True, text=True, timeout=20, check=False)
            lim = 240 if proc.returncode == 0 else 600
            return {"ok": proc.returncode == 0, "returncode": proc.returncode, "tail": (proc.stdout + "\n" + proc.stderr).strip()[-lim:]}
        except (subprocess.TimeoutExpired, OSError) as exc:
            return {"ok": False, "error": str(exc)}

    if hom_root is not None:
        boundary_script = hom_root / "scripts" / "audit_data_boundary.py"
        if boundary_script.is_file():
            hom_oracles["data_boundary"] = _run_oracle([sys.executable, "-B", str(boundary_script), "--repo", str(repo_root), "--worktree"])
        docs_script = hom_root / "skills" / "doc-and-card-studio" / "scripts" / "audit_repo_docs.py"
        if docs_script.is_file() and any(fp.suffix.lower() == ".md" for fp in target_files):
            hom_oracles["repo_docs"] = _run_oracle([sys.executable, "-B", str(docs_script), str(repo_root), "--skip-image-check"])

    cpu_ok = not py_errors and not secret_hits and hom_oracles.get("data_boundary", {}).get("ok", True)
    return {
        "ok": cpu_ok, "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "py_syntax_errors": py_errors, "secret_hits": secret_hits, "homunculus_oracles": hom_oracles,
    }
