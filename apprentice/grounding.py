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
import time
from pathlib import Path
from typing import Any

from .safety import is_path_within, safe_subprocess_cwd

FENCED_BLOCK_RE = re.compile(r"```(?:[a-zA-Z0-9_+-]*)\r?\n(.*?)```", re.DOTALL)
_JSON_ESCAPE_FIX_RE = re.compile(r'\\(["\\/bfnrt]|u[0-9a-fA-F]{4}|.)')
SECRET_PATTERN_RE = re.compile(
    r"(?:AKIA[0-9A-Z]{16}|-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----|ghp_[A-Za-z0-9]{36}|sk-[A-Za-z0-9]{20,})"
)


def _fix_invalid_json_escapes(text: str) -> str:
    return _JSON_ESCAPE_FIX_RE.sub(
        lambda m: m.group(0) if (m.group(1)[0] in '"\\/bfnrt' or len(m.group(1)) == 5) else ("\\\\" + m.group(1)),
        text,
    )


def parse_structured_response(raw_text: str) -> dict[str, Any]:
    """Parse structured JSON response from local model with graceful fallback."""
    txt = (raw_text or "").strip()
    candidates: list[str] = []
    for m in FENCED_BLOCK_RE.finditer(txt):
        candidates.append(m.group(1).strip())
    candidates.append(txt)

    # Also try extracting outermost {...} object
    brace_start = txt.find("{")
    brace_end = txt.rfind("}")
    if brace_start != -1 and brace_end > brace_start:
        candidates.append(txt[brace_start : brace_end + 1])

    for cand in candidates:
        if not cand.startswith("{"):
            continue
        for attempt_str, strict_flag in ((cand, True), (_fix_invalid_json_escapes(cand), False)):
            try:
                obj = json.loads(attempt_str, strict=strict_flag)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                return {
                    "parsed_json": True,
                    "summary": str(obj.get("summary") or "").strip(),
                    "items": obj.get("items") if isinstance(obj.get("items"), list) else [],
                    "open_questions": obj.get("open_questions") if isinstance(obj.get("open_questions"), list) else [],
                }

    return {
        "parsed_json": False,
        "summary": txt[:400],
        "items": [],
        "open_questions": [],
        "raw_fallback": txt,
    }


def _build_source_index(
    source_paths: list[Path],
    repo_root: Path | None = None,
    virtual_sources: dict[str, list[str]] | None = None,
) -> tuple[dict[str, tuple[str, list[str]]], dict[str, list[tuple[str, list[str]]]]]:
    """Index files by POSIX path suffixes (longest match first) and basename fallback."""
    by_suffix: dict[str, tuple[str, list[str]]] = {}
    by_basename: dict[str, list[tuple[str, list[str]]]] = {}

    def _register(rel_posix: str, lines: list[str]) -> None:
        norm = rel_posix.replace("\\", "/").lstrip("./")
        low = norm.lower()
        parts = [p for p in low.split("/") if p]
        for k in range(2, min(len(parts), 5) + 1):
            by_suffix["/".join(parts[-k:])] = (norm, lines)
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
    # Collapse Python adjacent string joins (`" "` / `' '`), Markdown backticks,
    # and multi-line bracket padding (`(\n  arg,\n)` -> `(arg)`) without touching identifiers/numbers/operators.
    cleaned = re.sub(r'"\s+"|\'\s+\'', "", text or "")
    cleaned = cleaned.replace("`", "")
    cleaned = " ".join(cleaned.split()).lower()
    cleaned = re.sub(r"([(\[{])\s+", r"\1", cleaned)
    cleaned = re.sub(r",?\s+([)\]}])", r"\1", cleaned)
    return cleaned


def _quote_matches_in_order(quote: str, window_norm: str, *, strip_md_bold: bool = False) -> tuple[bool, bool]:
    """Check exact contiguous match, or ordered verbatim match across `...` elided fragments."""
    cleaned = re.sub(r"^\s*(?:\d+:\s*)?(?:[+-](?![+-])\s*)?", "", quote or "").strip()
    q_norm = _normalize_ws(cleaned)
    if strip_md_bold:
        q_norm = q_norm.replace("**", "")
        window_norm = window_norm.replace("**", "")
    if not q_norm:
        return False, False
    if q_norm in window_norm:
        return True, False
    if "..." in q_norm or "…" in q_norm:
        # Handle `( ... )` elided parameter lists & multi-line `...` joins strictly in order
        parts = [
            re.sub(r"^[):,\s]+", "", seg).strip(" (")
            for seg in re.split(r"\.{3,}|…", q_norm)
        ]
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
    items: list[Any],
    *,
    source_paths: list[Path],
    repo_root: Path | None = None,
    virtual_sources: dict[str, list[str]] | None = None,
) -> dict[str, Any]:
    """Deterministically verify line anchors and quotes in <1 ms pure Python."""
    t0 = time.perf_counter()
    by_suffix, by_basename = _build_source_index(source_paths, repo_root, virtual_sources)
    verified_items: list[dict[str, Any]] = []
    verified_cnt = 0
    flagged_cnt = 0

    for raw in items:
        if not isinstance(raw, dict):
            continue
        f_raw = str(raw.get("file") or "").strip().replace("\\", "/").lstrip("./")
        f_low = f_raw.lower()
        try:
            s_ln = int(raw.get("start_line") or 0)
            e_ln = int(raw.get("end_line") or s_ln)
        except (TypeError, ValueError):
            s_ln, e_ln = 0, 0
        quote = str(raw.get("quote") or "").strip()
        finding = str(raw.get("finding") or "").strip()
        severity = str(raw.get("severity") or "info").strip().lower()

        entry: dict[str, Any] = {
            "file": f_raw,
            "start_line": s_ln,
            "end_line": e_ln,
            "quote": quote,
            "finding": finding,
            "severity": severity,
            "verified": False,
            "verify_note": "",
        }

        matched: tuple[str, list[str]] | None = None
        if f_low in by_suffix:
            matched = by_suffix[f_low]
        else:
            bn = Path(f_low).name if f_low else ""
            cands = by_basename.get(bn) or []
            if len(cands) == 1:
                matched = cands[0]
            elif len(cands) > 1:
                entry["verify_note"] = f"AMBIGUOUS_BASENAME:{bn}"

        if matched is None:
            if not entry["verify_note"]:
                entry["verify_note"] = f"UNKNOWN_FILE:{f_raw}"
            flagged_cnt += 1
            verified_items.append(entry)
            continue

        canonical_rel, lines = matched
        entry["file"] = canonical_rel
        total = len(lines)

        if s_ln < 1 or e_ln < s_ln or e_ln > total:
            entry["verify_note"] = f"OUT_OF_BOUNDS:{s_ln}-{e_ln} (max={total})"
            flagged_cnt += 1
            verified_items.append(entry)
            continue

        if quote:
            window_text = _normalize_ws("\n".join(lines[s_ln - 1 : e_ln]))
            ok_win, was_elided = _quote_matches_in_order(quote, window_text)
            if ok_win:
                entry["verified"] = True
                entry["verify_note"] = "EXACT_ELIDED_SEGMENTS" if was_elided else "EXACT_ANCHOR_AND_QUOTE"
            elif canonical_rel.lower().endswith(".md") and _quote_matches_in_order(quote, window_text, strip_md_bold=True)[0]:
                entry["verified"] = True
                entry["verify_note"] = "EXACT_MD_EMPHASIS_NORMALIZED"
            else:
                # Auto-snap within ±3 lines if the exact quote shifted slightly
                lo = max(1, s_ln - 3)
                hi = min(total, e_ln + 3)
                wide_text = _normalize_ws("\n".join(lines[lo - 1 : hi]))
                ok_wide, _ = _quote_matches_in_order(quote, wide_text)
                if ok_wide:
                    anchor_frag = _normalize_ws(re.split(r"\.{3,}|…", re.sub(r"^\s*\d+:\s*", "", quote))[0])[:24]
                    snapped_s, snapped_e = s_ln, e_ln
                    for idx in range(lo, hi + 1):
                        if anchor_frag and anchor_frag in _normalize_ws(lines[idx - 1]):
                            snapped_s = idx
                            snapped_e = min(total, idx + (e_ln - s_ln))
                            break
                    entry["start_line"] = snapped_s
                    entry["end_line"] = snapped_e
                    entry["verified"] = True
                    entry["verify_note"] = f"SNAPPED_QUOTE:{snapped_s}-{snapped_e}"
                else:
                    entry["verify_note"] = "QUOTE_MISMATCH"
        else:
            entry["verified"] = True
            entry["verify_note"] = "BOUNDS_OK"

        if entry["verified"]:
            verified_cnt += 1
        else:
            flagged_cnt += 1
        verified_items.append(entry)

    total_checked = verified_cnt + flagged_cnt
    pct = round(100.0 * verified_cnt / total_checked, 1) if total_checked > 0 else 100.0
    return {
        "items": verified_items,
        "verified_count": verified_cnt,
        "flagged_count": flagged_cnt,
        "verified_pct": pct,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def extract_fenced_code(raw_text: str) -> str:
    """Extract the first fenced code block, gracefully stripping unclosed fences on truncation."""
    text = (raw_text or "").strip()
    m = FENCED_BLOCK_RE.search(text)
    if m:
        return m.group(1).strip() + "\n"
    m_open = re.search(r"```[a-zA-Z0-9_+-]*\s*\n(.*)", text, re.DOTALL)
    if m_open:
        text = re.sub(r"\n?```\s*$", "", m_open.group(1))
    return text.strip() + "\n"


def validate_staged_file(
    staged_path: Path,
    *,
    smoke_cmd: list[str] | str | None = None,
    repo_root: Path | None = None,
    timeout_s: float = 20.0,
) -> dict[str, Any]:
    """Run deterministic syntax validation + optional smoke command on a staged artifact."""
    result: dict[str, Any] = {"syntax_ok": True, "syntax_error": None, "smoke": None}
    suffix = staged_path.suffix.lower()

    if suffix == ".py":
        try:
            ast.parse(staged_path.read_text(encoding="utf-8"), filename=str(staged_path))
        except SyntaxError as exc:
            result["syntax_ok"] = False
            result["syntax_error"] = f"Line {exc.lineno}: {exc.msg}"
            return result
    elif suffix == ".json":
        try:
            json.loads(staged_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            result["syntax_ok"] = False
            result["syntax_error"] = str(exc)
            return result

    if smoke_cmd:
        args = shlex.split(smoke_cmd) if isinstance(smoke_cmd, str) else list(smoke_cmd)
        # Replace {file} placeholder or pass staged_path directly if args start with flags
        if any("{file}" in a for a in args):
            cmd = [a.replace("{file}", str(staged_path)) for a in args]
        elif suffix == ".py" and args[:1] == ["-m"]:
            cmd = [sys.executable, "-B", *args, staged_path.name]
        elif suffix == ".py" and (not args or args[0].startswith("-")):
            cmd = [sys.executable, "-B", str(staged_path), *args]
        else:
            cmd = args

        env = dict(os.environ)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        if repo_root is not None and repo_root.is_dir():
            existing_pp = env.get("PYTHONPATH", "")
            env["PYTHONPATH"] = f"{repo_root}{os.pathsep}{existing_pp}" if existing_pp else str(repo_root)

        t0 = time.perf_counter()
        try:
            proc = subprocess.run(
                cmd,
                cwd=safe_subprocess_cwd(staged_path.parent),
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
            result["smoke"] = {
                "ran": True,
                "ok": proc.returncode == 0,
                "returncode": proc.returncode,
                "elapsed_s": round(time.perf_counter() - t0, 3),
                "stdout": proc.stdout.strip()[-1200:],
                "stderr": proc.stderr.strip()[-1200:],
            }
        except subprocess.TimeoutExpired:
            result["smoke"] = {
                "ran": True,
                "ok": False,
                "returncode": -1,
                "elapsed_s": timeout_s,
                "stderr": f"Smoke command timed out after {timeout_s}s.",
            }
    return result


def _resolve_optional_homunculus_root(repo_root: Path | None = None) -> Path | None:
    """Locate optional sibling/configured Homunculus repo without hardcoding developer paths."""
    env_h = os.environ.get("HOMUNCULUS_ROOT", "").strip()
    cands: list[Path] = []
    if env_h:
        cands.append(Path(os.path.expanduser(env_h)))
    if repo_root is not None:
        cands.append(repo_root.parent / "Homunculus")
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
        rel = fp.relative_to(repo_root).as_posix() if is_path_within(fp, repo_root) else fp.name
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

    if hom_root is not None:
        boundary_script = hom_root / "scripts" / "audit_data_boundary.py"
        if boundary_script.is_file():
            bp = subprocess.run(
                [sys.executable, "-B", str(boundary_script), "--repo", str(repo_root), "--worktree"],
                cwd=safe_subprocess_cwd(repo_root),
                capture_output=True,
                text=True,
                timeout=20,
                check=False,
            )
            hom_oracles["data_boundary"] = {
                "ok": bp.returncode == 0,
                "returncode": bp.returncode,
                "tail": (bp.stdout + "\n" + bp.stderr).strip()[-600:],
            }

        docs_script = hom_root / "skills" / "doc-and-card-studio" / "scripts" / "audit_repo_docs.py"
        has_md = any(fp.suffix.lower() == ".md" for fp in target_files)
        if docs_script.is_file() and has_md:
            dp = subprocess.run(
                [sys.executable, "-B", str(docs_script), str(repo_root), "--skip-image-check"],
                cwd=safe_subprocess_cwd(repo_root),
                capture_output=True,
                text=True,
                timeout=20,
                check=False,
            )
            hom_oracles["repo_docs"] = {
                "ok": dp.returncode == 0,
                "returncode": dp.returncode,
                "tail": (dp.stdout + "\n" + dp.stderr).strip()[-600:],
            }

    cpu_ok = (
        not py_errors
        and not secret_hits
        and hom_oracles.get("data_boundary", {}).get("ok", True)
    )
    return {
        "ok": cpu_ok,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "py_syntax_errors": py_errors,
        "secret_hits": secret_hits,
        "homunculus_oracles": hom_oracles,
    }
