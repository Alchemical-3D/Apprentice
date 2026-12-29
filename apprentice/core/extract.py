"""AST-aware and structural multi-file + git diff extractor with verbatim #L spans."""

from __future__ import annotations

import ast
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

from apprentice.core.safety import ContainmentError, pi_skill_rel_path, read_safe_text, redact_secrets, resolve_contained_path
from apprentice.core.signals import analyze_payload, estimate_tokens

_STOP_WORDS = frozenset(
    {
        "the", "and", "for", "with", "that", "this", "from", "into", "what", "when", "where",
        "which", "how", "why", "are", "was", "were", "have", "has", "had", "not", "but", "can",
        "should", "would", "could", "all", "any", "only", "find", "check", "show", "read",
        "file", "files", "code", "line", "lines", "list", "return", "value", "values", "exact",
    }
)

_MD_HEAD_RE = re.compile(r"^#{1,6}\s+\S")
_DOC_EXTS = frozenset({".md", ".rst", ".adoc"})
_STRUCT_HEAD_RE = re.compile(
    r"^(?:(?:export\s+)?(?:async\s+)?(?:function|class|interface|type|const|enum)\s+[A-Za-z_]\w*|"
    r"(?:pub\s+)?(?:async\s+)?(?:fn|struct|enum|trait|impl|mod)\s+[A-Za-z_]\w*|"
    r"func\s+(?:\([^)]+\)\s+)?[A-Za-z_]\w*|"
    r"\[[^\]]+\]\s*$)"
)
_DIFF_HUNK_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@")
_DIFF_FILE_RE = re.compile(r"^\+\+\+ b/(.+)$")


@dataclass(frozen=True)
class LoadedFile:
    rel_path: str
    abs_path: Path
    text: str
    lines: list[str]
    redacted_count: int


@dataclass(frozen=True)
class CodeBlock:
    rel_path: str
    name: str
    start_line: int
    end_line: int
    text: str
    score: float


def extract_query_terms(question: str | None) -> list[str]:
    if not question:
        return []
    raw_tokens = re.findall(r"[A-Za-z0-9_./-]{2,}", question)
    terms: list[str] = []
    seen: set[str] = set()
    for tok in raw_tokens:
        parts = [tok] + re.split(r"[_./-]+", tok)
        parts.extend(re.findall(r"[A-Z]?[a-z]+|[A-Z]+(?=[A-Z]|$)|\d+", tok))
        for p in parts:
            low = p.lower()
            if len(low) >= 2 and low not in _STOP_WORDS and low not in seen:
                seen.add(low)
                terms.append(low)
    return terms[:32]


def expand_target_paths(repo_root: Path, raw_paths: list[str], *, max_files: int = 24) -> list[Path]:
    root = repo_root.resolve()
    out: list[Path] = []
    seen: set[Path] = set()

    def _add(cand: str | Path, *, ignore_blocked: bool) -> bool:
        try:
            resolved = resolve_contained_path(root, cand)
        except ContainmentError:
            if ignore_blocked:
                return False
            raise
        if resolved not in seen:
            seen.add(resolved)
            out.append(resolved)
        return len(out) >= max_files

    for item in raw_paths:
        if not item:
            continue
        if any(ch in item for ch in "*?["):
            p_item = Path(item)
            if p_item.is_absolute() or ".." in p_item.parts or "\x00" in item:
                raise ContainmentError(f"Blocked non-contained glob pattern: {item}")
            for cand in sorted(root.glob(item)):
                if cand.is_file() and _add(cand, ignore_blocked=True):
                    return out
            continue
        resolved = resolve_contained_path(root, item)
        if resolved.is_dir():
            for child in sorted(resolved.rglob("*")):
                if not child.is_file() or any(p in (".git", "__pycache__", "node_modules") for p in child.parts):
                    continue
                if _add(child, ignore_blocked=True):
                    return out
        elif _add(resolved, ignore_blocked=False):
            return out
    return out


def collect_git_diff(repo_root: Path, *, max_bytes: int = 60_000) -> tuple[str, dict[str, set[int]]]:
    """Capture workspace git diff (unstaged + staged fallback) and touched line sets."""
    diff_text = ""
    for args in (["git", "diff", "--no-color"], ["git", "diff", "--cached", "--no-color"]):
        try:
            proc = subprocess.run(
                args,
                cwd=str(repo_root),
                capture_output=True,
                text=True,
                timeout=6.0,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                diff_text, _ = redact_secrets(proc.stdout[:max_bytes])
                break
        except (OSError, subprocess.SubprocessError):
            break

    touched: dict[str, set[int]] = {}
    cur_file = ""
    for ln in diff_text.splitlines():
        m_file = _DIFF_FILE_RE.match(ln)
        if m_file:
            cur_file = m_file.group(1)
            touched.setdefault(cur_file, set())
            continue
        m_hunk = _DIFF_HUNK_RE.match(ln)
        if m_hunk and cur_file:
            start = int(m_hunk.group(1))
            count = int(m_hunk.group(2) or "1")
            touched[cur_file].update(range(start, start + max(1, count)))
    return diff_text, touched


def load_files(repo_root: Path, raw_paths: list[str], *, max_files: int = 24) -> tuple[list[LoadedFile], list[str]]:
    root = repo_root.resolve()
    files: list[LoadedFile] = []
    warnings: list[str] = []
    for path in expand_target_paths(root, raw_paths, max_files=max_files):
        try:
            res, text, red_n = read_safe_text(root, path)
            try:
                rel = res.relative_to(root).as_posix()
            except ValueError:
                rel = pi_skill_rel_path(res) or res.as_posix()
            files.append(LoadedFile(rel, res, text, text.splitlines(), red_n))
        except (ContainmentError, ValueError, FileNotFoundError, OSError) as exc:
            warnings.append(str(exc))
    return files, warnings


def _slice_python_blocks(lf: LoadedFile) -> list[tuple[str, int, int]]:
    try:
        tree = ast.parse(lf.text)
    except SyntaxError:
        return _slice_generic_blocks(lf)
    spans: list[tuple[str, int, int]] = []
    pending_start = 0
    pending_end = 0
    pending_names: list[str] = []

    def _flush_pending() -> None:
        nonlocal pending_start, pending_end, pending_names
        if pending_start > 0:
            label = ",".join(pending_names[:3]) if pending_names else f"module_L{pending_start}"
            spans.append((label, pending_start, pending_end))
            pending_start = 0
            pending_end = 0
            pending_names = []

    for node in tree.body:
        start = getattr(node, "lineno", 1)
        end = getattr(node, "end_lineno", start)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            _flush_pending()
            spans.append((node.name, start, end))
        else:
            if pending_start == 0:
                pending_start = start
            pending_end = max(pending_end, end)
            if isinstance(node, ast.Assign):
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name):
                        pending_names.append(tgt.id)
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                pending_names.append(node.target.id)
    _flush_pending()
    return spans or [("module", 1, max(1, len(lf.lines)))]


def _slice_generic_blocks(lf: LoadedFile, *, chunk_lines: int = 60) -> list[tuple[str, int, int]]:
    total = len(lf.lines)
    if total == 0:
        return []
    pat = _MD_HEAD_RE if lf.abs_path.suffix.lower() in _DOC_EXTS else _STRUCT_HEAD_RE
    anchors = [i + 1 for i, ln in enumerate(lf.lines) if pat.match(ln)]
    if not anchors:
        return [(f"chunk_{s}", s, min(total, s + chunk_lines - 1)) for s in range(1, total + 1, chunk_lines)]
    if anchors[0] > 1:
        anchors.insert(0, 1)
    spans: list[tuple[str, int, int]] = []
    for i, start in enumerate(anchors):
        end = (anchors[i + 1] - 1) if (i + 1 < len(anchors)) else total
        label = lf.lines[start - 1].strip()[:48] or f"section_{start}"
        spans.append((label, start, max(start, end)))
    return spans


def _score_block(
    lf: LoadedFile, name: str, start: int, end: int, terms: list[str], diff_lines: set[int]
) -> CodeBlock:
    body = "\n".join(lf.lines[start - 1 : end])
    low_name = name.lower()
    low_body = body.lower()
    score = 0.0
    for t in terms:
        if t in low_name:
            score += 4.0
        hits = low_body.count(t)
        if hits:
            score += min(4.0, 1.0 + 0.5 * hits)
    if diff_lines and any(ln in diff_lines for ln in range(start, end + 1)):
        score += 6.0
    if start == 1:
        score += 0.5
    return CodeBlock(lf.rel_path, name, start, end, body, score)


def _number_lines(lines: list[str], start: int = 1) -> str:
    return "\n".join(f"{i}: {ln}" for i, ln in enumerate(lines, start=start))


def extract_bundle(
    files: list[LoadedFile],
    *,
    question: str | None = None,
    diff_text: str = "",
    diff_touched: dict[str, set[int]] | None = None,
    token_budget: int = 6000,
    passthrough_bytes: int = 10_000,
    all_dense: bool | None = None,
) -> tuple[str, dict[str, int | float | str]]:
    """Produce a #L-grounded bundle: verbatim passthrough when lean/dense, ranked AST/structural extract when large."""
    touched_map = diff_touched or {}
    total_raw_bytes = sum(len(f.text.encode("utf-8", errors="replace")) for f in files) + len(
        diff_text.encode("utf-8", errors="replace")
    )

    # Lossless passthrough for small batches or dense prose document bundles (<= 36 KB)
    if all_dense is None:
        all_dense = (
            bool(files)
            and not diff_text
            and total_raw_bytes <= 36_000
            and all(analyze_payload(f.text, ext=f.abs_path.suffix).is_prose_dense for f in files)
        )
    if total_raw_bytes <= passthrough_bytes or all_dense:
        parts: list[str] = []
        if diff_text:
            parts.append(f"=== git_diff ===\n{diff_text.rstrip()}")
        for lf in files:
            end_ln = max(1, len(lf.lines))
            numbered = _number_lines(lf.lines, start=1) if lf.lines else ""
            parts.append(f"=== {lf.rel_path}#L1-L{end_ln} ===\n{numbered}")
        out = "\n\n".join(parts)
        return out, {
            "strategy": "passthrough_dense" if all_dense else "passthrough_small",
            "blocks_kept": len(files),
            "blocks_total": len(files),
            "anchored_pct": 100.0,
        }

    terms = extract_query_terms(question)
    blocks: list[CodeBlock] = []
    for lf in files:
        spans = _slice_python_blocks(lf) if lf.abs_path.suffix == ".py" else _slice_generic_blocks(lf)
        dl = touched_map.get(lf.rel_path, set())
        for name, start, end in spans:
            blocks.append(_score_block(lf, name, start, end, terms, dl))

    ranked = sorted(blocks, key=lambda b: (-b.score, b.rel_path, b.start_line))
    used_tok = 0
    kept: list[CodeBlock] = []
    omitted: list[CodeBlock] = []
    if diff_text:
        diff_cap = min(len(diff_text), max(2000, token_budget))
        diff_slice = diff_text[:diff_cap]
        used_tok += estimate_tokens(diff_slice)
    else:
        diff_slice = ""

    for blk in ranked:
        btok = estimate_tokens(blk.text) + 12
        if used_tok + btok <= token_budget or not kept:
            kept.append(blk)
            used_tok += btok
        else:
            omitted.append(blk)

    kept.sort(key=lambda b: (b.rel_path, b.start_line))
    parts = []
    if diff_slice:
        parts.append(f"=== git_diff ===\n{diff_slice.rstrip()}")
    for blk in kept:
        numbered_blk = _number_lines(blk.text.splitlines(), start=blk.start_line)
        parts.append(f"=== {blk.rel_path}#L{blk.start_line}-L{blk.end_line} ({blk.name}) ===\n{numbered_blk}")
    if omitted:
        om_summary = ", ".join(f"{b.rel_path}#L{b.start_line}-L{b.end_line}({b.name})" for b in omitted[:24])
        extra = f" (+{len(omitted) - 24} more)" if len(omitted) > 24 else ""
        parts.append(f"=== omitted_index ({len(omitted)} blocks) ===\n{om_summary}{extra}")

    return "\n\n".join(parts), {
        "strategy": "structural_extract",
        "blocks_kept": len(kept),
        "blocks_total": len(blocks),
        "anchored_pct": 100.0,
    }
