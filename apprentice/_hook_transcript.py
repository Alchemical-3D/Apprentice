"""Dual-dialect (Antigravity + Claude Code) incremental JSONL transcript scanner & spilled-JSON detector.

Extracted from `hook.py` so `hook.py` stays focused on lifecycle policy, nudges,
and state transitions while keeping all transcript parsing, review-verdict replay,
and POSIX spilled-output sniffing in one cohesive module.
"""
from __future__ import annotations

import json
import os
import re
import stat
from pathlib import Path
from typing import Any

from ._fs_io import strip_context_slice, strip_dot_slash
from ._review_focus import parse_review_focus

DRAFT_MIN_BYTES = 1200
DRAFT_MIN_LINES = 30
DRAFT_MAX_LINES = 95
MAX_TAIL_SCAN_BYTES = 512 * 1024
CPU_FAST_FLOOR_BYTES = 4096
COMPACTION_TYPES = frozenset({"CHECKPOINT", "compact_boundary"})
READ_TOOLS = frozenset({"read_file", "Read", "view_file"})
ZERO_GPU_READ_MODES = frozenset({"extract", "outline", "sieve", "slice"})
WRITE_TOOLS = frozenset({"write_file", "Write"})
EDIT_TOOLS = frozenset({"edit_file", "Edit", "write_file", "Write"})

_MCP_JSON_HDR_RE = re.compile(r'^\{\s*"(?:session_id"\s*:\s*"(SES-[A-Za-z0-9_-]{4,32})"|status"\s*:)')
_SPILLED_JSON_OBJ_RE = re.compile(r'^\{\s*"[^"\\\n\r]{1,80}"\s*:')
_SPILLED_JSON_ARR_RE = re.compile(r'^\[\s*(?:\{\s*"[^"\\\n\r]{1,80}"\s*:|"[^"\n\r]*"\s*[,\]])')
_SPILLED_JSON_OBJ_TAIL_RE = re.compile(r'(?:["}\]\d]|true|false|null)\s*\}$')
_SPILLED_JSON_ARR_TAIL_RE = re.compile(r'(?:["}\]\d]|true|false|null)\s*\]$')
_SPILLED_NDJSON_BOUNDARY_RE = re.compile(r"\}\s*\r?\n\s*\{")
_SPILLED_JSON_EXACT_VERIFY_MAX_BYTES = 262_144
_SPILLED_JSON_MAX_DEPTH = 64
_SPILLED_JSON_STR_RE = re.compile(r'"[^"\\]*(?:\\.[^"\\]*)*"')
_SES_ID_RE = re.compile(r'"(SES-[A-Za-z0-9_-]{4,32})"')
_SPR_ID_RE = re.compile(r'"(SPR-[0-9a-f]{8})"')
_WIN_DRIVE_RE = re.compile(r"^[A-Za-z]:/")
_DRAFT_SCRATCH_RE = re.compile(r"(?:^|/)(?:scratch|tools|scripts)/")
_DRAFT_TEST_RE = re.compile(r"(?:^|/)(?:tests/|test_)")
_DRAFT_FIXTURE_RE = re.compile(r"(?:^|/)(?:fixtures|templates)/")
_RESEARCH_EXEMPT_RE = re.compile(
    r"search_web|https?://|web\s+search|release\s+notes|blind\s+discover|unknown\s+repo",
    re.IGNORECASE,
)
_GIT_COMMIT_RE = re.compile(r"\bgit\b.*\bcommit\b")
_GIT_ADD_RE = re.compile(r"\bgit\b.*\badd\b")

READ_EXEMPT_SEGS = ("/.cache/apprentice/", "/apprentice_staging/")
STEP_OUTPUT_SIEVE_BYTES = 12_288
MEDIA_EXEMPT_EXTS = frozenset({
    ".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".ico", ".pdf",
    ".mp3", ".wav", ".mp4", ".mov", ".zip", ".tar", ".gz",
})
MEMORY_BULK_INDEX_BYTES = 16_384
MEMORY_BULK_SEGS = ("/memory/directory/", "/memory/tasks/", "/memory/templates/", "/memory/standards_and_specs/")
CODE_EXEMPT_SEGS = (
    "/scratch/", "/memory/", "/.cache/", "/.system_generated/",
    "/.gemini/", "/.claude/", "/.cursor/", "/.agents/", "/brain/", "/artifacts/",
)
CODE_REPO_EXTENSIONS = frozenset({
    ".py", ".js", ".ts", ".tsx", ".jsx", ".mjs", ".cjs", ".go", ".rs",
    ".c", ".cc", ".cpp", ".h", ".hpp", ".java", ".sh", ".ps1",
    ".json", ".yaml", ".yml", ".toml", ".sql",
})

_PY_BIN_RE = r"(?:python3?(?:\.\d+)?|py)(?:\.exe)?"
_QUOTED_OR_BARE_PY = (
    rf"(?:\"(?:[^\"\r\n]+[/\\])?{_PY_BIN_RE}\""
    rf"|'(?:[^'\r\n]+[/\\])?{_PY_BIN_RE}'"
    rf"|(?:(?:[A-Za-z]:)?[\w./\\-]+[/\\])?{_PY_BIN_RE})"
)
_QUOTED_OR_BARE_PYTEST = (
    r"(?:\"(?:[^\"\r\n]+[/\\])?pytest(?:\.exe)?\""
    r"|'(?:[^'\r\n]+[/\\])?pytest(?:\.exe)?'"
    r"|(?:(?:[A-Za-z]:)?[\w./\\-]+[/\\])?pytest(?:\.exe)?\b)"
)
_NATIVE_TEST_CMD_RE = re.compile(
    rf"(?:^|[;&|])\s*(?:&\s*)?(?:[A-Za-z_]\w*=\S+\s+)*(?:{_QUOTED_OR_BARE_PY}(?:\s+-[A-Za-z0-9.]+)*\s+-m\s+(?:unittest|pytest)\b|{_QUOTED_OR_BARE_PYTEST})",
    re.IGNORECASE,
)
_NATIVE_TEST_EXEMPT_RE = re.compile(r"\b(?:sandbox_runner\.py|bwrap|benchmark_suite\.py)\b", re.IGNORECASE)

_NON_CLEARING_GPU_STATUSES = frozenset(
    {"degraded", "skipped_0gpu", "handoff_to_cloud", "wave_disabled", "error", "timeout", "busy", "partial"}
)
_NON_CLEARING_TOP_STATUSES = frozenset({"error", "degraded", "handoff_to_cloud", "wave_disabled"})


def clean_arg(val: Any) -> str:
    """Strip whitespace and matching outer double quotes from a hook/transcript tool argument."""
    s = str(val or "").strip()
    return s[1:-1] if len(s) >= 2 and s[0] == '"' and s[-1] == '"' else s


def parse_json_args(raw: Any) -> Any:
    """Parse a JSON-encoded tool argument string, returning {} on invalid JSON or raw otherwise."""
    if isinstance(raw, str):
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return {}
    return raw


def matches_path_ref(full_path: str, ref: str, *, repo: str = "") -> bool:
    nf, nr = full_path.replace("\\", "/"), strip_dot_slash(ref.replace("\\", "/")).lstrip("/")
    if not nr:
        return False
    rrepo = repo.replace("\\", "/").rstrip("/")
    ref_norm = ref.replace("\\", "/")
    is_abs_ref = ref_norm.startswith("/") or bool(_WIN_DRIVE_RE.match(ref_norm))
    if rrepo and rrepo != "." and not is_abs_ref:
        scoped = f"{rrepo}/{nr}"
        return nf == scoped or nf.endswith("/" + scoped.lstrip("/"))
    return nf == nr or nf.endswith("/" + nr)


def is_native_test_cmd(cmd: str) -> bool:
    return bool(cmd and _NATIVE_TEST_CMD_RE.search(cmd) and not _NATIVE_TEST_EXEMPT_RE.search(cmd))


def _extract_mcp_identities(content: Any) -> tuple[list[str], list[str], bool]:
    txt = (
        "\n".join(str(b.get("text") or b.get("content") or "") for b in content if isinstance(b, dict))
        if isinstance(content, list)
        else str(content or "")
    )
    if not txt or "Command exited with code " in txt[:180] or "Showing lines " in txt[:180]:
        return [], [], False
    for ln in reversed(txt.splitlines()):
        s = ln.strip()
        if (m := _MCP_JSON_HDR_RE.match(s)):
            sid = m.group(1) or (sm.group(1) if (sm := _SES_ID_RE.search(s)) else None)
            has_on_contract = ('"enabled":true' in s or '"enabled": true' in s) and '"contract":' in s
            return ([sid] if sid else []), _SPR_ID_RE.findall(s), has_on_contract
    return [], [], False


def _int_arg(val: Any) -> int | None:
    try:
        return int(s) if (s := clean_arg(val)) else None
    except ValueError:
        return None


def _is_code_repo_path(fp: str) -> bool:
    norm = fp.replace("\\", "/").lower()
    return bool(norm) and not any(k in norm for k in CODE_EXEMPT_SEGS) and (Path(norm).suffix in CODE_REPO_EXTENSIONS)


def _safe_file_size(fp: str, file_size: int | None = None) -> int:
    if file_size is not None:
        return file_size
    try:
        return os.path.getsize(fp) if os.path.exists(fp) else 0
    except OSError:
        return 0


def _spilled_json_too_deep(text: str, max_depth: int = _SPILLED_JSON_MAX_DEPTH, *, full_body: bool = False) -> bool:
    """Reject adversarial deeply-nested JSON payloads before json.loads (guards against RecursionError & stack bombs)."""
    if full_body:
        stripped = _SPILLED_JSON_STR_RE.sub("", text)
        depth = 0
        for ch in stripped:
            if ch in "{[":
                depth += 1
                if depth > max_depth:
                    return True
            elif ch in "}]" and depth > 0:
                depth -= 1
        return False
    depth = 0
    in_str = False
    esc = False
    for ch in text:
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch in "{[":
            depth += 1
            if depth > max_depth:
                return True
        elif ch in "}]" and depth > 0:
            depth -= 1
    return False


def is_spilled_mcp_tool_output(fp: str) -> bool:
    """Detect spilled structured JSON MCP/tool outputs under .system_generated/steps/*/output.txt safely."""
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOFOLLOW", 0)
    fd: int | None = None
    try:
        fd = os.open(fp, flags)
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_size <= 0:
            return False
        raw_head = os.read(fd, 512)
        if st.st_size > 512:
            os.lseek(fd, max(0, st.st_size - 128), os.SEEK_SET)
            raw_tail = os.read(fd, 128)
        else:
            raw_tail = raw_head
        head = raw_head.decode("utf-8", errors="replace").lstrip("\ufeff \t\r\n")
        tail = raw_tail.decode("utf-8", errors="replace").rstrip(" \t\r\n")
        if not head or not tail:
            return False
        if "Command exited with code " in head or "Command exited with code " in tail:
            return False
        if _SPILLED_NDJSON_BOUNDARY_RE.search(head) or _SPILLED_NDJSON_BOUNDARY_RE.search(tail):
            return False
        if _spilled_json_too_deep(head):
            return False

        is_obj_cand = bool(_SPILLED_JSON_OBJ_RE.match(head) and _SPILLED_JSON_OBJ_TAIL_RE.search(tail))
        is_arr_cand = bool(_SPILLED_JSON_ARR_RE.match(head) and _SPILLED_JSON_ARR_TAIL_RE.search(tail))
        hdr_line_idx = -1
        if not (is_obj_cand or is_arr_cand):
            for idx_ln, ln in enumerate(head.splitlines()[:6]):
                if _MCP_JSON_HDR_RE.match(ln.strip()) and _SPILLED_JSON_OBJ_TAIL_RE.search(tail):
                    hdr_line_idx = idx_ln
                    break
            if hdr_line_idx < 0:
                return False

        cand_head = "\n".join(head.splitlines()[hdr_line_idx:]).lstrip() if hdr_line_idx > 0 else head
        if st.st_size > 512:
            try:
                _, end_idx = json.JSONDecoder().raw_decode(cand_head)
            except (json.JSONDecodeError, ValueError, RecursionError):
                end_idx = -1
            if end_idx >= 0 and cand_head[end_idx:].strip():
                return False

        if st.st_size <= _SPILLED_JSON_EXACT_VERIFY_MAX_BYTES:
            os.lseek(fd, 0, os.SEEK_SET)
            chunks: list[bytes] = []
            remaining = st.st_size
            while remaining > 0:
                buf = os.read(fd, min(65536, remaining))
                if not buf:
                    break
                chunks.append(buf)
                remaining -= len(buf)
            body = b"".join(chunks).decode("utf-8", errors="replace").lstrip("\ufeff \t\r\n")
            if hdr_line_idx > 0:
                body = "\n".join(body.splitlines()[hdr_line_idx:]).strip()
            if _spilled_json_too_deep(body, full_body=True):
                return False
            try:
                parsed = json.loads(body)
            except (json.JSONDecodeError, ValueError, RecursionError):
                return False
            return isinstance(parsed, (dict, list))
        return True
    except OSError:
        return False
    finally:
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass


def is_exempt_read(fp: str, *, file_size: int | None = None) -> bool:
    norm = fp.replace("\\", "/").lower()
    if Path(norm).suffix in MEDIA_EXEMPT_EXTS:
        return True
    if any(s in norm for s in READ_EXEMPT_SEGS) or norm.endswith(("/skill.md", "/agents.md", "/claude.md")):
        return True
    if "/.system_generated/" in norm:
        if "/.system_generated/steps/" in norm and norm.endswith((".txt", ".log")):
            try:
                lst = os.lstat(fp)
            except OSError:
                lst = None
            if lst is not None:
                if not stat.S_ISREG(lst.st_mode):
                    return False
                eff_size = file_size if file_size is not None else lst.st_size
                if eff_size < STEP_OUTPUT_SIEVE_BYTES:
                    return True
                return is_spilled_mcp_tool_output(fp)
            if _safe_file_size(fp, file_size) < STEP_OUTPUT_SIEVE_BYTES:
                return True
            return is_spilled_mcp_tool_output(fp)
        return True
    if norm.endswith((".md", ".mdc")) and any(k in norm for k in ("/rules/", "/.gemini/", "/.claude/", "/.cursor/")):
        return True
    if "/memory/" in norm and norm.endswith(".md") and "/archive/" not in norm and "/version_logs/" not in norm:
        if any(seg in norm for seg in MEMORY_BULK_SEGS):
            return _safe_file_size(fp, file_size) < MEMORY_BULK_INDEX_BYTES
        return True
    return False


def _file_line_count(fp: str) -> int:
    try:
        if os.path.getsize(fp) > 65536:
            return 9999
        data = Path(fp).read_bytes()
        return data.count(b"\n") + (0 if not data or data.endswith(b"\n") else 1)
    except OSError:
        return 0


def extract_mapped_files(args: dict[str, Any]) -> list[str]:
    raw = parse_json_args(args.get("Arguments"))
    pl = raw if isinstance(raw, dict) else args
    repo = clean_arg(pl.get("repo")).replace("\\", "/").rstrip("/")
    specs = [(repo, str(f)) for f in (pl.get("files") or [])]
    for sub in pl.get("tasks") or []:
        if isinstance(sub, dict):
            sr = clean_arg(sub.get("repo")).replace("\\", "/").rstrip("/") or repo
            specs.extend((sr, str(f)) for f in (sub.get("files") or []))
    out: list[str] = []
    for r, s in specs:
        if (base := strip_context_slice(s).replace("\\", "/")):
            is_abs = base.startswith("/") or bool(_WIN_DRIVE_RE.match(base))
            out.append(base if (is_abs or not r) else f"{r}/{strip_dot_slash(base)}")
    return out


def is_substantial_draft(fp: str, args: dict[str, Any]) -> bool:
    norm = fp.replace("\\", "/")
    if "/memory/" in norm or "/.gemini/" in norm or "/brain/" in norm:
        return False
    draft_path = (
        (bool(_DRAFT_SCRATCH_RE.search(norm)) and norm.endswith((".py", ".sh", ".json", ".yaml", ".yml")))
        or (bool(_DRAFT_TEST_RE.search(norm)) and norm.endswith(".py"))
        or (bool(_DRAFT_FIXTURE_RE.search(norm)) and norm.endswith((".py", ".json", ".yaml", ".yml", ".md")))
    )
    if not draft_path:
        return False
    txt = args.get("Content") if "Content" in args else args.get("content")
    if isinstance(txt, str) and txt:
        size, lns = len(txt), len(txt.splitlines())
    elif os.path.exists(fp):
        size, lns = os.path.getsize(fp), _file_line_count(fp)
    else:
        return False
    return (size >= DRAFT_MIN_BYTES or lns >= DRAFT_MIN_LINES) and lns <= DRAFT_MAX_LINES


def _safe_pos_int(val: Any) -> int:
    if isinstance(val, bool) or val is None:
        return 0
    try:
        n = int(val)
        return n if n > 0 else 0
    except (ValueError, TypeError):
        return 0


def _extract_transcript_usage(obj: dict[str, Any]) -> dict[str, int | None] | None:
    """Extract per-invocation cloud token usage from Antigravity or Claude Code transcript records."""
    tp = str(obj.get("type") or "")
    if tp == "PLANNER_RESPONSE":
        inp = _safe_pos_int(obj.get("input_tokens"))
        cache_r = _safe_pos_int(obj.get("cache_read_tokens"))
        out_t = _safe_pos_int(obj.get("output_tokens"))
        raw_think = obj.get("thinking_tokens") if "thinking_tokens" in obj else obj.get("reasoning_tokens")
        think_t = _safe_pos_int(raw_think) if (isinstance(raw_think, int) and not isinstance(raw_think, bool)) else None
        if inp or cache_r or out_t:
            return {"input_tokens": inp, "cache_read_tokens": cache_r, "output_tokens": out_t, "thinking_tokens": think_t}
        return None
    if tp == "assistant" and isinstance(obj.get("message"), dict):
        u = obj["message"].get("usage")
        if isinstance(u, dict):
            inp = _safe_pos_int(u.get("input_tokens")) + _safe_pos_int(u.get("cache_creation_input_tokens"))
            cache_r = _safe_pos_int(u.get("cache_read_input_tokens"))
            out_t = _safe_pos_int(u.get("output_tokens"))
            raw_think = u.get("thinking_tokens") if "thinking_tokens" in u else u.get("reasoning_tokens")
            think_t = _safe_pos_int(raw_think) if (isinstance(raw_think, int) and not isinstance(raw_think, bool)) else None
            if inp or cache_r or out_t:
                return {"input_tokens": inp, "cache_read_tokens": cache_r, "output_tokens": out_t, "thinking_tokens": think_t}
    return None


def _extract_transcript_ctx_tokens(obj: dict[str, Any]) -> int:
    usage = _extract_transcript_usage(obj)
    return (int(usage["input_tokens"] or 0) + int(usage["cache_read_tokens"] or 0)) if usage else 0


def _iter_transcript_tool_results(obj: dict[str, Any]) -> list[tuple[str, Any]]:
    """Extract `(tool_call_id, content)` pairs from Antigravity or Claude Code tool-result transcript lines."""
    tp = str(obj.get("type") or "")
    if tp in {"USER_INPUT", "PLANNER_RESPONSE", "SYSTEM_MESSAGE", "CHECKPOINT", "compact_boundary", "assistant"}:
        return []
    if tp == "user" and isinstance(obj.get("message"), dict):
        content = obj["message"].get("content")
        if isinstance(content, list):
            out: list[tuple[str, Any]] = []
            for blk in content:
                if isinstance(blk, dict) and blk.get("type") == "tool_result":
                    out.append((str(blk.get("tool_use_id") or blk.get("tool_call_id") or ""), blk.get("content")))
            return out
        return []
    src = obj.get("content") if "content" in obj else (obj.get("output") if "output" in obj else obj.get("result"))
    if src is None:
        return []
    cid = str(obj.get("tool_call_id") or obj.get("tool_use_id") or obj.get("id") or "")
    return [(cid, src)]


def _verdict_from_review_obj(obj: dict[str, Any]) -> bool | None:
    has_rev_keys = (
        "gpu_reviewed" in obj
        or isinstance(obj.get("gpu_review"), dict)
        or isinstance(obj.get("compound_results"), dict)
        or isinstance(obj.get("cpu_checks"), dict)
    )
    if not has_rev_keys:
        if str(obj.get("status") or "").strip().lower() in _NON_CLEARING_TOP_STATUSES and (
            obj.get("mode") in {"compound", "review", "gpu"} or "review" in str(obj.get("capability") or "")
        ):
            return False
        return None
    if obj.get("gpu_reviewed") is False:
        return False
    gr = obj.get("gpu_review")
    if isinstance(gr, dict) and str(gr.get("status") or "").strip().lower() in _NON_CLEARING_GPU_STATUSES:
        return False
    cr = obj.get("compound_results")
    if isinstance(cr, dict) and cr.get("gpu_reviewed") is False:
        return False
    if str(obj.get("status") or "").strip().lower() in _NON_CLEARING_TOP_STATUSES:
        return False
    return True


def _parse_review_result_clearing(content: Any) -> bool | None:
    """Return False if tool result shows failed/unreviewed GPU review, True if clearing, None if not a review JSON."""
    if isinstance(content, dict):
        if isinstance(content.get("content"), list):
            return _parse_review_result_clearing(content["content"])
        return _verdict_from_review_obj(content)
    txt = (
        "\n".join(str(b.get("text") or b.get("content") or "") for b in content if isinstance(b, dict))
        if isinstance(content, list)
        else str(content or "")
    )
    if not txt or "{" not in txt:
        return None
    stripped = txt.strip()
    if stripped.startswith("{") and stripped.endswith("}"):
        try:
            whole = json.loads(stripped)
        except (json.JSONDecodeError, ValueError):
            whole = None
        if isinstance(whole, dict):
            verdict = _verdict_from_review_obj(whole)
            if verdict is not None:
                return verdict
    for ln in reversed(txt.splitlines()):
        s = ln.strip()
        if not s.startswith("{"):
            continue
        try:
            obj = json.loads(s)
        except (json.JSONDecodeError, ValueError):
            continue
        if isinstance(obj, dict):
            verdict = _verdict_from_review_obj(obj)
            if verdict is not None:
                return verdict
    return None


def _apply_review_result_verdict(
    review_recs: list[dict[str, Any]],
    call_id: str,
    verdict: bool,
) -> None:
    """Bind a tool-result clearing verdict to its matching review call (by ID first, else earliest unmatched)."""
    if call_id:
        for rec in review_recs:
            if rec.get("id") == call_id:
                rec["cleared"] = verdict
                rec["matched"] = True
                return
    for rec in review_recs:
        if not rec.get("matched"):
            rec["cleared"] = verdict
            rec["matched"] = True
            return


def _iter_transcript_tool_calls(obj: dict[str, Any]) -> tuple[str | None, list[tuple[str, dict[str, Any], str]]]:
    tp = str(obj.get("type") or "")
    if tp == "PLANNER_RESPONSE":
        return (
            str(obj.get("model") or "").strip() or None,
            [
                (
                    str(tc.get("name") or ""),
                    tc.get("args") if isinstance(tc.get("args"), dict) else {},
                    str(tc.get("id") or tc.get("tool_call_id") or ""),
                )
                for tc in (obj.get("tool_calls") or [])
                if isinstance(tc, dict)
            ],
        )
    if tp == "assistant" and isinstance(obj.get("message"), dict):
        msg = obj["message"]
        return (
            str(msg.get("model") or "").strip() or None,
            [
                (
                    str(b.get("name") or ""),
                    b.get("input") if isinstance(b.get("input"), dict) else {},
                    str(b.get("id") or ""),
                )
                for b in (msg.get("content") or [])
                if isinstance(b, dict) and b.get("type") == "tool_use"
            ],
        )
    return None, []


def _replay_code_edit_timeline(timeline: list[tuple[str, Any]], out: dict[str, Any]) -> list[str]:
    """Replay chronological edit/review/commit events (skipping fail-closed non-clearing reviews)."""
    active_edits: list[str] = []
    for kind, item in timeline:
        if kind == "edit":
            active_edits.append(item)
        elif kind == "review":
            if not item.get("cleared", True):
                continue
            out["code_review_used"] = True
            rrepo = str(item.get("repo") or "").replace("\\", "/").rstrip("/")
            clean_rf = item.get("files") or []
            if clean_rf:
                out["code_review_files"].extend(clean_rf)
                out["code_review_file_specs"].extend((rrepo, rf) for rf in clean_rf)
                active_edits = [fp for fp in active_edits if not any(matches_path_ref(fp, rf, repo=rrepo) for rf in clean_rf)]
            else:
                out["code_review_all"] = True
                active_edits = []
        elif kind == "commit":
            out["committed"] = True
            active_edits = []
    return active_edits


def _process_apprentice_call(
    tname: str,
    name: str,
    args: dict[str, Any],
    call_id: str,
    out: dict[str, Any],
    review_recs: list[dict[str, Any]],
    timeline: list[tuple[str, Any]],
) -> int:
    """Process one Apprentice MCP tool call; return 1 if it was a synchronous GPU read, else 0."""
    out["apprentice_used"] = True
    sync_read = 0
    if "runtime" in tname:
        out["runtime_used"] = True
    if tname == "apprentice_read":
        raw_a = parse_json_args(args.get("Arguments") if name == "call_mcp_tool" else args)
        rmode = str(raw_a.get("mode") or "auto").strip().lower() if isinstance(raw_a, dict) else "auto"
        if isinstance(raw_a, dict) and not raw_a.get("tasks") and not raw_a.get("async_job") and rmode not in ZERO_GPU_READ_MODES:
            sync_read = 1
    if "read" in tname:
        out["mapped_files"].extend(extract_mapped_files(args))
    if "review" in tname:
        out["review_used"] = True
        rev_a = parse_json_args(args.get("Arguments") if name == "call_mcp_tool" else args)
        rfocus = str(rev_a.get("focus") or "").strip() if isinstance(rev_a, dict) else ""
        parsed_rf = parse_review_focus(rfocus)
        if parsed_rf.wants_tests:
            out["test_review_used"] = True
        has_code_review = parsed_rf.wants_gpu or parsed_rf.wants_diff or (
            not parsed_rf.wants_tests and not parsed_rf.wants_validators
        )
        if has_code_review:
            rrepo = clean_arg(rev_a.get("repo")) if isinstance(rev_a, dict) else ""
            rfiles = rev_a.get("files") if isinstance(rev_a, dict) else None
            clean_rf = [
                strip_dot_slash(strip_context_slice(x.strip()))
                for x in (rfiles if isinstance(rfiles, list) else [])
                if isinstance(x, str) and x.strip()
            ]
            rec = {"id": call_id, "repo": rrepo, "files": clean_rf, "cleared": True, "matched": False}
            review_recs.append(rec)
            timeline.append(("review", rec))
    if "draft" in tname:
        out["draft_used"] = True
    return sync_read


def scan_transcript_delta(transcript_path: str | Path | None, prev_offset: int) -> dict[str, Any]:
    """Incremental JSONL scan (<0.3ms) across Antigravity & Claude Code transcripts."""
    out: dict[str, Any] = {
        "compacted": False, "new_offset": prev_offset, "wide_read_paths": [], "mapped_files": [], "scratch_drafts": 0,
        "code_edits": [], "pending_code_edits": [], "precommit_seen": False, "committed": False,
        "apprentice_used": False, "runtime_used": False, "review_used": False,
        "code_review_used": False, "code_review_all": False, "code_review_files": [], "code_review_file_specs": [],
        "test_review_used": False, "draft_used": False,
        "session_ids": [], "owned_job_ids": [], "latest_host_model": None, "on_contract_seen": False,
        "latest_ctx_tokens": 0, "serial_multi_reads": 0, "native_test_runs": 0, "local_research_subagents": 0,
        "user_input_seen": False, "apprentice_read_calls": 0, "apprentice_read_rounds": 0,
        "cloud_usage": {"turns": 0, "input_tokens": 0, "cache_read_tokens": 0, "output_tokens": 0, "thinking_tokens": None},
    }
    if not transcript_path:
        return out
    p = Path(transcript_path)
    try:
        size = p.stat().st_size
    except OSError:
        return out
    if size < prev_offset:
        return {**out, "compacted": True, "new_offset": size}
    if size == prev_offset:
        return out

    start_off = prev_offset if (size - prev_offset) <= MAX_TAIL_SCAN_BYTES else max(0, size - MAX_TAIL_SCAN_BYTES)
    new_offset = start_off
    timeline: list[tuple[str, Any]] = []
    review_recs: list[dict[str, Any]] = []
    try:
        with p.open("rb") as fh:
            fh.seek(start_off)
            if start_off > prev_offset:
                fh.readline()
                new_offset = fh.tell()
            while True:
                line_start = fh.tell()
                if not (raw := fh.readline()):
                    break
                if not raw.endswith(b"\n"):
                    new_offset = line_start
                    break
                new_offset = fh.tell()
                is_comp = (b"CHECKPOINT" in raw) or (b"compact_boundary" in raw)
                is_user_inp = b'"USER_INPUT"' in raw
                is_pr = (b'"PLANNER_RESPONSE"' in raw) or (b'"assistant"' in raw)
                is_mcp = (b"SES-" in raw) or (b"SPR-" in raw)
                is_rev_res = (
                    (b"gpu_reviewed" in raw)
                    or (b"gpu_review" in raw)
                    or (b"compound_results" in raw)
                    or (b"handoff_to_cloud" in raw)
                    or (b"wave_disabled" in raw)
                )
                if not (is_comp or is_user_inp or is_pr or is_mcp or is_rev_res):
                    continue
                try:
                    obj = json.loads(raw.decode("utf-8", errors="replace"))
                except json.JSONDecodeError:
                    continue
                if not isinstance(obj, dict):
                    continue
                tp = obj.get("type")
                if tp == "USER_INPUT":
                    out["user_input_seen"] = True
                    out["apprentice_read_calls"] = 0
                    out["apprentice_read_rounds"] = 0
                if tp in COMPACTION_TYPES or obj.get("subtype") == "compact_boundary":
                    out["compacted"] = True
                if is_mcp and tp not in {"USER_INPUT", "PLANNER_RESPONSE", "SYSTEM_MESSAGE", "CHECKPOINT", "compact_boundary"}:
                    src = (obj.get("message") or {}).get("content") if tp == "user" and isinstance(obj.get("message"), dict) else obj.get("content")
                    s_found, j_found, on_c = _extract_mcp_identities(src)
                    out["session_ids"].extend(s_found)
                    out["owned_job_ids"].extend(j_found)
                    out["on_contract_seen"] = out["on_contract_seen"] or on_c
                usage = _extract_transcript_usage(obj)
                if usage is not None:
                    cu = out["cloud_usage"]
                    cu["turns"] += 1
                    cu["input_tokens"] += int(usage["input_tokens"] or 0)
                    cu["cache_read_tokens"] += int(usage["cache_read_tokens"] or 0)
                    cu["output_tokens"] += int(usage["output_tokens"] or 0)
                    if usage["thinking_tokens"] is not None:
                        cu["thinking_tokens"] = int(cu["thinking_tokens"] or 0) + int(usage["thinking_tokens"])
                    ctx_t = int(usage["input_tokens"] or 0) + int(usage["cache_read_tokens"] or 0)
                    if ctx_t > 0:
                        out["latest_ctx_tokens"] = ctx_t
                host_m, calls = _iter_transcript_tool_calls(obj)
                if host_m and host_m.lower() != "auto":
                    out["latest_host_model"] = host_m
                sync_reads_turn = 0
                reads_in_msg = 0
                for name, args, call_id in calls:
                    tname = clean_arg(args.get("ToolName")) if name == "call_mcp_tool" else name
                    if "apprentice_" in tname:
                        if "apprentice_read" in tname:
                            reads_in_msg += 1
                        sync_reads_turn += _process_apprentice_call(tname, name, args, call_id, out, review_recs, timeline)
                    elif name in READ_TOOLS:
                        fp = clean_arg(args.get("Path") or args.get("file_path"))
                        if "pre-commit-gate" in fp:
                            out["precommit_seen"] = True
                        if fp and os.path.exists(fp):
                            fsize = os.path.getsize(fp)
                            if not is_exempt_read(fp, file_size=fsize) and fsize >= CPU_FAST_FLOOR_BYTES:
                                sl, el = _int_arg(args.get("StartLine") or args.get("offset")), _int_arg(args.get("EndLine"))
                                if ((el - sl + 1) if (sl is not None and el is not None) else _file_line_count(fp)) > 90:
                                    out["wide_read_paths"].append(fp)
                    elif name in EDIT_TOOLS:
                        fp = clean_arg(args.get("Path") or args.get("file_path"))
                        if name in WRITE_TOOLS and is_substantial_draft(fp, args):
                            out["scratch_drafts"] += 1
                        if _is_code_repo_path(fp):
                            out["code_edits"].append(fp)
                            timeline.append(("edit", fp))
                    elif name in {"invoke_subagent", "Agent", "Task"}:
                        st_type = clean_arg(args.get("TypeName") or args.get("subagent_type")).lower()
                        ws_mode = clean_arg(args.get("Workspace")).lower()
                        sprompt = clean_arg(args.get("Prompt") or args.get("prompt"))
                        if st_type in {"research", "explore"} and ws_mode != "branch" and not _RESEARCH_EXEMPT_RE.search(sprompt):
                            out["local_research_subagents"] += 1
                    elif name in {"run_command", "Bash"}:
                        cmd = clean_arg(args.get("CommandLine") or args.get("command"))
                        if _GIT_COMMIT_RE.search(cmd):
                            timeline.append(("commit", None))
                        elif _GIT_ADD_RE.search(cmd):
                            out["precommit_seen"] = True
                        if is_native_test_cmd(cmd):
                            out["native_test_runs"] += 1
                if reads_in_msg > 0:
                    out["apprentice_read_calls"] += reads_in_msg
                    out["apprentice_read_rounds"] += 1
                if sync_reads_turn >= 2:
                    out["serial_multi_reads"] += 1
                if (is_mcp or is_rev_res) and review_recs:
                    for cid_ref, r_content in _iter_transcript_tool_results(obj):
                        verdict = _parse_review_result_clearing(r_content)
                        if verdict is not None:
                            _apply_review_result_verdict(review_recs, cid_ref, verdict)
    except OSError:
        return out

    out["new_offset"] = new_offset
    out["pending_code_edits"] = _replay_code_edit_timeline(timeline, out)
    return out
