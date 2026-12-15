"""Portable, user-engaged, wave-aware lifecycle hook adapter for Apprentice."""
from __future__ import annotations

import json, os, re, stat, time
from pathlib import Path
from typing import Any

from ._fs_io import (
    atomic_write_json,
    is_symlink_or_junction,
    load_apprentice_config,
    read_json_dict,
    resolve_cache_dir,
    safe_float as _safe_float,
    safe_int as _safe_int,
    strip_context_slice,
    strip_dot_slash,
)
from ._review_focus import parse_review_focus
from ._session_store import (
    get_session_control as _io_get_session_control,
    is_pid_alive,
    read_live_active_jobs as _io_read_live_active_jobs,
    resolve_gpu_gate,
    set_host_tier_gate as _io_set_host_tier_gate,
    set_session_control as _io_set_session_control,
)
from ._telemetry_core import format_conversation_ledger as _format_conversation_ledger
from ._wave import get_active_wave, is_wave_enabled, wave0_profile_dict
from .hook_cache import CachedBackendProfile, load_backend_probe_cache, save_backend_probe_cache, summarize_goal_metrics_cached
from .hook_fastpath import (
    MAX_HOOK_STDIN_BYTES as _MAX_HOOK_STDIN_BYTES,
    RAW_LOOPBACK_INFERENCE_RE,
    format_hook_output as _format_hook_output,
    normalize_hook_payload as _normalize_hook_payload,
    read_hook_stdin,
    safe_conv_id as _safe_conv_id,
    try_fast_extension_or_unknown,
    try_fast_pretooluse,
    write_hook_stdout,
)


def _clean_arg(val: Any) -> str:
    """Strip whitespace and matching outer double quotes from a hook/transcript tool argument."""
    s = str(val or "").strip()
    return s[1:-1] if len(s) >= 2 and s[0] == '"' and s[-1] == '"' else s


def _parse_json_args(raw: Any) -> Any:
    """Parse a JSON-encoded tool argument string, returning {} on invalid JSON or raw otherwise."""
    if isinstance(raw, str):
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return {}
    return raw


def _merge_recent_ids(prev_ids: list[str] | None, new_ids: list[str] | None, limit: int) -> list[str]:
    """Preserve chronological recency (LRU) so active session/job IDs are never evicted lexicographically."""
    seen: dict[str, None] = {}
    for item in prev_ids or []:
        if item:
            seen[str(item)] = None
    for item in new_ids or []:
        if item:
            s = str(item)
            seen.pop(s, None)
            seen[s] = None
    return list(seen.keys())[-limit:]


def _default_discover_backend(*args: Any, **kwargs: Any) -> Any:
    from .backends import discover_backend as _real_discover_backend
    return _real_discover_backend(*args, **kwargs)


discover_backend = _default_discover_backend


def read_live_active_jobs(
    *, now: float | None = None, ttl_s: float = 600.0,
    session_ids: set[str] | None = None, job_ids: set[str] | None = None,
) -> list[dict[str, Any]]:
    return _io_read_live_active_jobs(now=now, ttl_s=ttl_s, session_ids=session_ids, job_ids=job_ids, cache_dir=resolve_cache_dir(), pid_alive_fn=is_pid_alive)


def get_session_control(session_id: str) -> dict[str, Any]:
    return _io_get_session_control(session_id, cache_dir=resolve_cache_dir())


def set_session_control(
    session_id: str, *, enabled: bool | None = None, gpu_enabled: bool | None = None,
    forced: bool | None = None, declined: bool | None = None, pid: int | None = None,
) -> dict[str, Any]:
    return _io_set_session_control(session_id, enabled=enabled, gpu_enabled=gpu_enabled, forced=forced, declined=declined, pid=pid, cache_dir=resolve_cache_dir())


def set_host_tier_gate(host_tier: str, *, gpu_allowed: bool, now: float | None = None) -> dict[str, Any]:
    return _io_set_host_tier_gate(host_tier, gpu_allowed=gpu_allowed, now=now, cache_dir=resolve_cache_dir())

IDLE_RENOTIFY_S = 900.0
STEP_CADENCE = 80
NUDGE_BASE_COOLDOWN = 10
SECOND_EYES_IMMEDIATE_FILES = 4
SECOND_EYES_MAX_BATCH_FILES = 8
NATIVE_TEST_NUDGE_THRESHOLD = 2
DRAFT_MIN_BYTES = 1200
DRAFT_MIN_LINES = 30
DRAFT_MAX_LINES = 95
MAX_TAIL_SCAN_BYTES = 512 * 1024
CPU_FAST_FLOOR_BYTES = 4096
COMPACT_COMMIT_CTX_FLOOR = 180_000
COMPACT_CEILING_CTX_FLOOR = 300_000
COMPACT_COMMIT_MIN_DELTA = 20_000
COMPACT_CEILING_MIN_DELTA = 120_000
COMPACTION_TYPES = frozenset({"CHECKPOINT", "compact_boundary"})
READ_TOOLS = frozenset({"read_file", "Read", "view_file"})
_ZERO_GPU_READ_MODES = frozenset({"extract", "outline", "sieve", "slice"})
WRITE_TOOLS = frozenset({"write_file", "Write"})
EDIT_TOOLS = frozenset({"edit_file", "Edit", "write_file", "Write"})
_MCP_JSON_HDR_RE = re.compile(r'^\{\s*"(?:session_id"\s*:\s*"(SES-[A-Za-z0-9_-]{4,32})"|status"\s*:)')
_SPILLED_JSON_OBJ_RE = re.compile(r'^\{\s*"[^"\\\n\r]{1,80}"\s*:')
_SPILLED_JSON_ARR_RE = re.compile(r'^\[\s*(?:\{\s*"[^"\\\n\r]{1,80}"\s*:|"[^"\n\r]*"\s*[,\]])')
_SPILLED_JSON_OBJ_TAIL_RE = re.compile(r'(?:["}\]\d]|true|false|null)\s*\}$')
_SPILLED_JSON_ARR_TAIL_RE = re.compile(r'(?:["}\]\d]|true|false|null)\s*\]$')
_SPILLED_NDJSON_BOUNDARY_RE = re.compile(r'\}\s*\r?\n\s*\{')
_SPILLED_JSON_EXACT_VERIFY_MAX_BYTES = 262_144
_SPILLED_JSON_MAX_DEPTH = 64
_SPILLED_JSON_STR_RE = re.compile(r'"[^"\\]*(?:\\.[^"\\]*)*"')
_SES_ID_RE = re.compile(r'"(SES-[A-Za-z0-9_-]{4,32})"')
_SPR_ID_RE = re.compile(r'"(SPR-[0-9a-f]{8})"')
READ_EXEMPT_SEGS = ("/.cache/apprentice/", "/apprentice_staging/")
STEP_OUTPUT_SIEVE_BYTES = 12_288
MEDIA_EXEMPT_EXTS = frozenset({".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".ico", ".pdf", ".mp3", ".wav", ".mp4", ".mov", ".zip", ".tar", ".gz"})
MEMORY_BULK_INDEX_BYTES = 16_384
MEMORY_BULK_SEGS = ("/memory/directory/", "/memory/tasks/", "/memory/templates/", "/memory/standards_and_specs/")
CODE_EXEMPT_SEGS = ("/scratch/", "/memory/", "/.cache/", "/.system_generated/", "/.gemini/", "/.claude/", "/.cursor/", "/.agents/", "/brain/", "/artifacts/")
CODE_REPO_EXTENSIONS = frozenset({".py", ".js", ".ts", ".tsx", ".jsx", ".mjs", ".cjs", ".go", ".rs", ".c", ".cc", ".cpp", ".h", ".hpp", ".java", ".sh", ".ps1", ".json", ".yaml", ".yml", ".toml", ".sql"})
_DEFAULT_MID_DEEP_TOKENS = ("neon", "carbon", "argon", "opus", "fable")
_DEFAULT_LIGHT_TOKENS = ("hydrogen", "haiku", "sonnet", "flash", "mini", "nano", "spark", "lite")
_OFFER_WORK_RE = re.compile(r"\b(?:audit|refactor|review|debug|implement|test|tests|suite|log|logs|trace|diff|schema|codebase|multi[- ]?file|entire|all files|files?)\b", re.IGNORECASE)
_OFFER_CODE_FILE_RE = re.compile(r"\b[A-Za-z0-9_.-]+\.(?:py|ts|tsx|js|rs|go|c|cpp|h|json|toml|cfg|ini|log|jsonl|sh)\b", re.IGNORECASE)
_OFFER_CODE_VERB_RE = re.compile(r"\b(?:fix|bug|summarize|architecture|benchmark|extract|inspect|check|verify|outline|triage)\b", re.IGNORECASE)
_OFFER_PATH_RE, _QUICK_LOOKUP_RE = re.compile(r"(?:[A-Za-z]:\\|/)[^\s\"'`,;:)]+"), re.compile(r"\bquick\s+lookup\b", re.IGNORECASE)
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


_EXHAUSTIVE_AUDIT_RE = re.compile(
    r"\b(?:exhaustive(?:ly)?|(?:list|trace|audit|map|document)\s+(?:every|all)\s+(?:cap|constant|limit|line|function|endpoint|rule|invariant|field|symbol)s?|(?:every|all)\s+(?:cap|constant|limit|invariant)(?:/[a-z]+)?s?)\b",
    re.IGNORECASE,
)


def _is_exhaustive_multifile_audit(prompt: str) -> bool:
    if not isinstance(prompt, str) or not prompt.strip():
        return False
    if not _EXHAUSTIVE_AUDIT_RE.search(prompt):
        return False
    files_named = {f.lower() for f in _OFFER_CODE_FILE_RE.findall(prompt.replace("\\", "/"))}
    return len(files_named) >= 3


def _matches_path_ref(full_path: str, ref: str, *, repo: str = "") -> bool:
    nf, nr = full_path.replace("\\", "/"), strip_dot_slash(ref.replace("\\", "/")).lstrip("/")
    if not nr:
        return False
    rrepo = repo.replace("\\", "/").rstrip("/")
    is_abs_ref = ref.replace("\\", "/").startswith("/") or bool(re.match(r"^[A-Za-z]:/", ref.replace("\\", "/")))
    if rrepo and rrepo != "." and not is_abs_ref:
        scoped = f"{rrepo}/{nr}"
        return nf == scoped or nf.endswith("/" + scoped.lstrip("/"))
    return nf == nr or nf.endswith("/" + nr)


def _is_native_test_cmd(cmd: str) -> bool:
    return bool(cmd and _NATIVE_TEST_CMD_RE.search(cmd) and not _NATIVE_TEST_EXEMPT_RE.search(cmd))


def _format_work_nudge(*, wave: str, zero_gpu_only: bool, reads_due: bool, draft_due: bool, tests_due: bool) -> str:
    if tests_due and not reads_due and not draft_due:
        return "[APPRENTICE NUDGE] Native test runs detected: offload via 0-GPU `apprentice_review(repo=..., focus='tests:<path>')`."
    r_hint = (
        "offload via 0-GPU `apprentice_read(mode='extract'|'outline'|'sieve')`"
        if zero_gpu_only
        else ("offload via Wave 0 `apprentice_read(mode='outline'|'extract'|'sieve')`" if wave == "0" else "offload via `apprentice_read`")
    )
    hints = (
        ([r_hint] if reads_due else [])
        + (["offload bounded drafts via `apprentice_draft`"] if draft_due else [])
        + (["offload test runs via 0-GPU `apprentice_review(focus='tests:<path>')`"] if tests_due else [])
    )
    kinds = ([k for k, on in (("reads", reads_due), ("drafts", draft_due), ("tests", tests_due)) if on])
    return f"[APPRENTICE NUDGE] Wide native {'/'.join(kinds)} detected: {' and '.join(hints)}."


def _token_boundary_re(tokens: list[str]) -> re.Pattern[str] | None:
    clean = [re.escape(t.strip().lower()) for t in tokens if t and t.strip()]
    return re.compile(rf"(?<![a-z0-9])(?:{'|'.join(clean)})(?![a-z0-9])", re.IGNORECASE) if clean else None


def classify_host_model(raw_model: str | None, *, cfg: dict[str, Any] | None = None) -> tuple[str, str]:
    """Classify host model into ('mid_deep' | 'light' | 'orchestrator' | 'unknown', clean_model)."""
    clean = str(raw_model or "").strip()
    low = clean.lower()
    if not low or low == "auto":
        return "unknown", clean
    conf = cfg if cfg is not None else load_apprentice_config()
    extra_deny = [str(x) for x in (conf.get("model_denylist") or []) if isinstance(x, str)] + [t for t in os.environ.get("APPRENTICE_MODEL_DENYLIST", "").split(",") if t.strip()]
    extra_allow = [str(x) for x in (conf.get("model_allowlist") or []) if isinstance(x, str)] + [t for t in os.environ.get("APPRENTICE_MODEL_ALLOWLIST", "").split(",") if t.strip()]
    if "orchestrator" in low:
        return "orchestrator", clean
    if (deny_re := _token_boundary_re([*_DEFAULT_LIGHT_TOKENS, *extra_deny])) and deny_re.search(low):
        return "light", clean
    if (allow_re := _token_boundary_re([*_DEFAULT_MID_DEEP_TOKENS, *extra_allow])) and allow_re.search(low):
        return "mid_deep", clean
    return "unknown", clean


def _hook_state_path(conv_id: str) -> Path:
    base = resolve_cache_dir()
    d = base / "hook_state"
    if not is_symlink_or_junction(base) and not is_symlink_or_junction(d):
        d.mkdir(parents=True, exist_ok=True)
    return d / f"{_safe_conv_id(conv_id)}.json"


def _load_state(conv_id: str) -> dict[str, Any]:
    try:
        return read_json_dict(_hook_state_path(conv_id))
    except OSError:
        return {}


def _save_state(conv_id: str, data: dict[str, Any]) -> None:
    try:
        atomic_write_json(_hook_state_path(conv_id), data, indent=2)
    except OSError:
        pass


def _other_conv_session_ids(conv_id: str, now: float) -> set[str]:
    own = f"{_safe_conv_id(conv_id)}.json"
    out: set[str] = set()
    state_dir = resolve_cache_dir() / "hook_state"
    if is_symlink_or_junction(state_dir):
        return out
    try:
        with os.scandir(state_dir) as it:
            paths = [Path(e.path) for e in it if e.name.endswith(".json") and e.is_file(follow_symlinks=False)]
    except OSError:
        return out
    for p in paths:
        if p.name == own:
            continue
        obj = read_json_dict(p)
        if obj and (now - _safe_float(obj.get("updated_at"), 0.0)) <= 86400.0:
            out.update(s for s in (obj.get("session_ids") or []) if isinstance(s, str))
    return out


def _extract_mcp_identities(content: Any) -> tuple[list[str], list[str], bool]:
    txt = "\n".join(str(b.get("text") or b.get("content") or "") for b in content if isinstance(b, dict)) if isinstance(content, list) else str(content or "")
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
        return int(s) if (s := _clean_arg(val)) else None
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


def _is_spilled_mcp_tool_output(fp: str) -> bool:
    """Detect spilled structured JSON MCP/tool outputs under .system_generated/steps/*/output.txt safely.

    Non-blocking regular-file-only (`O_NONBLOCK | O_NOFOLLOW` + `S_ISREG`) O(1) head+tail sniff
    with nesting-depth & early-document-termination guards, followed by exact `json.loads`
    verification for candidates <= 256 KB so deeply-nested JSON DoS, fake-brace command logs,
    NDJSON logs, FIFOs, and symlinks can never hang, crash, or falsely bypass the >= 12 KB nudge.
    """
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


def _is_exempt_read(fp: str, *, file_size: int | None = None) -> bool:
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
                return _is_spilled_mcp_tool_output(fp)
            if _safe_file_size(fp, file_size) < STEP_OUTPUT_SIEVE_BYTES:
                return True
            return _is_spilled_mcp_tool_output(fp)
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


def _extract_mapped_files(args: dict[str, Any]) -> list[str]:
    raw = _parse_json_args(args.get("Arguments"))
    pl = raw if isinstance(raw, dict) else args
    repo = _clean_arg(pl.get("repo")).replace("\\", "/").rstrip("/")
    specs = [(repo, str(f)) for f in (pl.get("files") or [])]
    for sub in pl.get("tasks") or []:
        if isinstance(sub, dict):
            sr = _clean_arg(sub.get("repo")).replace("\\", "/").rstrip("/") or repo
            specs.extend((sr, str(f)) for f in (sub.get("files") or []))
    out: list[str] = []
    for r, s in specs:
        if (base := strip_context_slice(s).replace("\\", "/")):
            is_abs = base.startswith("/") or bool(re.match(r"^[A-Za-z]:/", base))
            out.append(base if (is_abs or not r) else f"{r}/{strip_dot_slash(base)}")
    return out


def _is_substantial_draft(fp: str, args: dict[str, Any]) -> bool:
    norm = fp.replace("\\", "/")
    if "/memory/" in norm or "/.gemini/" in norm or "/brain/" in norm:
        return False
    draft_path = (
        (bool(re.search(r"(?:^|/)(?:scratch|tools|scripts)/", norm)) and norm.endswith((".py", ".sh", ".json", ".yaml", ".yml")))
        or (bool(re.search(r"(?:^|/)(?:tests/|test_)", norm)) and norm.endswith(".py"))
        or (bool(re.search(r"(?:^|/)(?:fixtures|templates)/", norm)) and norm.endswith((".py", ".json", ".yaml", ".yml", ".md")))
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


def _extract_transcript_ctx_tokens(obj: dict[str, Any]) -> int:
    tp = str(obj.get("type") or "")
    if tp == "PLANNER_RESPONSE":
        return _safe_pos_int(obj.get("input_tokens")) + _safe_pos_int(obj.get("cache_read_tokens"))
    if tp == "assistant" and isinstance(obj.get("message"), dict):
        u = obj["message"].get("usage")
        if isinstance(u, dict):
            return (
                _safe_pos_int(u.get("input_tokens"))
                + _safe_pos_int(u.get("cache_read_input_tokens"))
                + _safe_pos_int(u.get("cache_creation_input_tokens"))
            )
    return 0


def _compact_hint_msg(eff_ctx: int, *, committed: bool, prev_advised: int) -> tuple[str | None, int]:
    if eff_ctx <= 0:
        return None, prev_advised
    k_tok = eff_ctx // 1000
    if committed and eff_ctx >= COMPACT_COMMIT_CTX_FLOOR and eff_ctx >= (prev_advised + COMPACT_COMMIT_MIN_DELTA):
        return (
            f"[APPRENTICE COMPACT HINT] Context at ~{k_tok}K tok after commit — run `/compact` before pausing to avoid a ~{k_tok}K cold-cache re-ingest.",
            eff_ctx,
        )
    if eff_ctx >= COMPACT_CEILING_CTX_FLOOR and eff_ctx >= (prev_advised + COMPACT_CEILING_MIN_DELTA):
        return (
            f"[APPRENTICE COMPACT HINT] Context at ~{k_tok}K tok — consider `/compact` at the next milestone to avoid a ~{k_tok}K cold-cache re-ingest.",
            eff_ctx,
        )
    return None, prev_advised


_NON_CLEARING_GPU_STATUSES = frozenset(
    {"degraded", "skipped_0gpu", "handoff_to_cloud", "wave_disabled", "error", "timeout", "busy", "partial"}
)
_NON_CLEARING_TOP_STATUSES = frozenset({"error", "degraded", "handoff_to_cloud", "wave_disabled"})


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
                active_edits = [fp for fp in active_edits if not any(_matches_path_ref(fp, rf, repo=rrepo) for rf in clean_rf)]
            else:
                out["code_review_all"] = True
                active_edits = []
        elif kind == "commit":
            out["committed"] = True
            active_edits = []
    return active_edits


def scan_transcript_delta(transcript_path: str | Path | None, prev_offset: int) -> dict[str, Any]:
    """Incremental JSONL scan (<0.3ms) across Antigravity & Claude Code transcripts."""
    out: dict[str, Any] = {
        "compacted": False, "new_offset": prev_offset, "wide_read_paths": [], "mapped_files": [], "scratch_drafts": 0,
        "code_edits": [], "pending_code_edits": [], "precommit_seen": False, "committed": False, "apprentice_used": False, "runtime_used": False, "review_used": False,
        "code_review_used": False, "code_review_all": False, "code_review_files": [], "code_review_file_specs": [], "test_review_used": False, "draft_used": False,
        "session_ids": [], "owned_job_ids": [], "latest_host_model": None, "on_contract_seen": False,
        "latest_ctx_tokens": 0, "serial_multi_reads": 0, "native_test_runs": 0, "local_research_subagents": 0,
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
                fh.readline(); new_offset = fh.tell()
            while True:
                line_start = fh.tell()
                if not (raw := fh.readline()):
                    break
                if not raw.endswith(b"\n"):
                    new_offset = line_start; break
                new_offset = fh.tell()
                is_comp = (b"CHECKPOINT" in raw) or (b"compact_boundary" in raw)
                is_pr = (b'"PLANNER_RESPONSE"' in raw) or (b'"assistant"' in raw)
                is_mcp = (b"SES-" in raw) or (b"SPR-" in raw)
                is_rev_res = (
                    (b"gpu_reviewed" in raw)
                    or (b"gpu_review" in raw)
                    or (b"compound_results" in raw)
                    or (b"handoff_to_cloud" in raw)
                    or (b"wave_disabled" in raw)
                )
                if not (is_comp or is_pr or is_mcp or is_rev_res):
                    continue
                try:
                    obj = json.loads(raw.decode("utf-8", errors="replace"))
                except json.JSONDecodeError:
                    continue
                if not isinstance(obj, dict):
                    continue
                tp = obj.get("type")
                if tp in COMPACTION_TYPES or obj.get("subtype") == "compact_boundary":
                    out["compacted"] = True
                if is_mcp and tp not in {"USER_INPUT", "PLANNER_RESPONSE", "SYSTEM_MESSAGE", "CHECKPOINT", "compact_boundary"}:
                    src = (obj.get("message") or {}).get("content") if tp == "user" and isinstance(obj.get("message"), dict) else obj.get("content")
                    s_found, j_found, on_c = _extract_mcp_identities(src)
                    out["session_ids"].extend(s_found); out["owned_job_ids"].extend(j_found)
                    out["on_contract_seen"] = out["on_contract_seen"] or on_c
                ctx_t = _extract_transcript_ctx_tokens(obj)
                if ctx_t > 0:
                    out["latest_ctx_tokens"] = ctx_t
                host_m, calls = _iter_transcript_tool_calls(obj)
                if host_m and host_m.lower() != "auto":
                    out["latest_host_model"] = host_m
                sync_reads_turn = 0
                for name, args, call_id in calls:
                    tname = _clean_arg(args.get("ToolName")) if name == "call_mcp_tool" else name
                    if "apprentice_" in tname:
                        out["apprentice_used"] = True
                        if "runtime" in tname:
                            out["runtime_used"] = True
                        if tname == "apprentice_read":
                            raw_a = _parse_json_args(args.get("Arguments") if name == "call_mcp_tool" else args)
                            rmode = str(raw_a.get("mode") or "auto").strip().lower() if isinstance(raw_a, dict) else "auto"
                            if isinstance(raw_a, dict) and not raw_a.get("tasks") and not raw_a.get("async_job") and rmode not in _ZERO_GPU_READ_MODES:
                                sync_reads_turn += 1
                        if "read" in tname:
                            out["mapped_files"].extend(_extract_mapped_files(args))
                        if "review" in tname:
                            out["review_used"] = True
                            rev_a = _parse_json_args(args.get("Arguments") if name == "call_mcp_tool" else args)
                            rfocus = str(rev_a.get("focus") or "").strip() if isinstance(rev_a, dict) else ""
                            parsed_rf = parse_review_focus(rfocus)
                            if parsed_rf.wants_tests:
                                out["test_review_used"] = True
                            has_code_review = parsed_rf.wants_gpu or parsed_rf.wants_diff or (
                                not parsed_rf.wants_tests and not parsed_rf.wants_validators
                            )
                            if has_code_review:
                                rrepo = _clean_arg(rev_a.get("repo")) if isinstance(rev_a, dict) else ""
                                rfiles = rev_a.get("files") if isinstance(rev_a, dict) else None
                                clean_rf = [strip_dot_slash(strip_context_slice(x.strip())) for x in (rfiles if isinstance(rfiles, list) else []) if isinstance(x, str) and x.strip()]
                                rec = {"id": call_id, "repo": rrepo, "files": clean_rf, "cleared": True, "matched": False}
                                review_recs.append(rec)
                                timeline.append(("review", rec))
                        if "draft" in tname:
                            out["draft_used"] = True
                    elif name in READ_TOOLS:
                        fp = _clean_arg(args.get("Path") or args.get("file_path"))
                        if "pre-commit-gate" in fp:
                            out["precommit_seen"] = True
                        if fp and os.path.exists(fp):
                            fsize = os.path.getsize(fp)
                            if not _is_exempt_read(fp, file_size=fsize) and fsize >= CPU_FAST_FLOOR_BYTES:
                                sl, el = _int_arg(args.get("StartLine") or args.get("offset")), _int_arg(args.get("EndLine"))
                                if ((el - sl + 1) if (sl is not None and el is not None) else _file_line_count(fp)) > 90:
                                    out["wide_read_paths"].append(fp)
                    elif name in EDIT_TOOLS:
                        fp = _clean_arg(args.get("Path") or args.get("file_path"))
                        if name in WRITE_TOOLS and _is_substantial_draft(fp, args):
                            out["scratch_drafts"] += 1
                        if _is_code_repo_path(fp):
                            out["code_edits"].append(fp)
                            timeline.append(("edit", fp))
                    elif name in {"invoke_subagent", "Agent", "Task"}:
                        st_type = _clean_arg(args.get("TypeName") or args.get("subagent_type")).lower()
                        ws_mode = _clean_arg(args.get("Workspace")).lower()
                        sprompt = _clean_arg(args.get("Prompt") or args.get("prompt"))
                        if st_type in {"research", "explore"} and ws_mode != "branch" and not re.search(r"search_web|https?://|web\s+search|release\s+notes|blind\s+discover|unknown\s+repo", sprompt, re.I):
                            out["local_research_subagents"] += 1
                    elif name in {"run_command", "Bash"}:
                        cmd = _clean_arg(args.get("CommandLine") or args.get("command"))
                        if re.search(r"\bgit\b.*\bcommit\b", cmd):
                            timeline.append(("commit", None))
                        elif re.search(r"\bgit\b.*\badd\b", cmd):
                            out["precommit_seen"] = True
                        if _is_native_test_cmd(cmd):
                            out["native_test_runs"] += 1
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


def _single_chunk_hint_kb(prof: Any) -> int:
    from .backends import get_effective_slots
    from .planner import compute_context_budgets, compute_effective_chunk_cap

    _max_out, in_budget, _margin = compute_context_budgets(prof, deep=False)
    eff_slots = max(1, get_effective_slots(prof, deep=False))
    cap_tok = compute_effective_chunk_cap(prof, input_budget=max(768, in_budget - 128), deep=False, multi_slot=(eff_slots > 1))
    bpt = max(2.2, min(4.5, float(getattr(prof, "bytes_per_token", 2.8) or 2.8)))
    return max(4, min(128, int((cap_tok * bpt * 0.85) / 1024.0)))


def _build_routing_hint(prof: Any | None, *, wave: str | None = None) -> str:
    from .capabilities import build_tier_routing_hint

    cur = get_active_wave() if wave is None else wave
    if cur == "0" or prof is None:
        return build_tier_routing_hint(wave=cur, tier="0-GPU", kb=0, eff_slots=0)
    from .backends import get_effective_slots

    kb, eff_slots = _single_chunk_hint_kb(prof), max(1, get_effective_slots(prof, deep=False))
    return build_tier_routing_hint(wave=cur, tier=prof.tier, kb=kb, eff_slots=eff_slots, vram_regime=prof.vram_regime)


def _build_compaction_recap(prof: Any | None, *, wave: str) -> str:
    base = _build_routing_hint(prof, wave=wave)
    if wave == "0" or prof is None or prof.state != "ONLINE_READY" or prof.vram_regime == "degraded_offload":
        return base
    from .capabilities import build_inline_contract

    tools = build_inline_contract(wave=wave, tier=prof.tier, vram_regime=prof.vram_regime).get("tools") or {}
    sigs = " | ".join(f"{k}: {v}" for k, v in tools.items() if k != "apprentice_runtime")
    return f"{base}\n[CONTRACT RECAP] {sigs} | collect: apprentice_runtime(action='collect')"


def _sync_session_control(prev: dict[str, Any], bound_sids: list[str], *, gpu_gate: str) -> tuple[bool, bool, bool, bool, float]:
    enabled = bool(prev.get("enabled", True))
    default_gpu = (gpu_gate == "auto")
    gpu_enabled = bool(prev.get("gpu_enabled", default_gpu)) if "gpu_enabled" in prev else (bool(prev.get("enabled")) if "enabled" in prev else default_gpu)
    forced, declined, ctrl_ts = bool(prev.get("forced", False)), bool(prev.get("declined", False)), _safe_float(prev.get("control_updated_at"), 0.0)
    for sid in bound_sids:
        sc = get_session_control(sid)
        sc_ts = _safe_float(sc.get("updated_at"), 0.0)
        if sc and sc_ts > ctrl_ts:
            ctrl_ts = sc_ts
            if "enabled" in sc:
                enabled = bool(sc["enabled"])
            if "gpu_enabled" in sc:
                gpu_enabled = bool(sc["gpu_enabled"])
            elif "enabled" in sc:
                gpu_enabled = bool(sc["enabled"])
            if "forced" in sc:
                forced = bool(sc["forced"])
            if "declined" in sc:
                declined = bool(sc["declined"])
    if gpu_gate == "off":
        gpu_enabled = False
    return enabled, gpu_enabled, forced, declined, ctrl_ts


def _should_offer_apprentice(prompt: str, delta: dict[str, Any]) -> bool:
    if delta["wide_read_paths"] or delta["scratch_drafts"] or len(delta["code_edits"]) >= 2:
        return True
    p = (prompt or "").strip()
    if _QUICK_LOOKUP_RE.search(p):
        return False
    if _OFFER_WORK_RE.search(p) or (_OFFER_CODE_FILE_RE.search(p) and _OFFER_CODE_VERB_RE.search(p)):
        return True
    return len(_OFFER_PATH_RE.sub("", p).strip()) >= 140


def _filter_owned_jobs(
    jobs: list[dict[str, Any]], *, session_ids: set[str] | None, job_ids: set[str] | None,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for j in jobs:
        sid = j.get("session_id")
        if sid and (job_ids is not None or session_ids is not None):
            if (job_ids is not None and j.get("job_id") not in job_ids) or (job_ids is None and (not session_ids or sid not in session_ids)):
                continue
        out.append(j)
    return out


def _update_read_tracking(prev: dict[str, Any], delta: dict[str, Any]) -> tuple[set[str], int, int, int]:
    prev_mapped = prev.get("mapped_files") if isinstance(prev.get("mapped_files"), list) else []
    mapped_files = {str(x) for x in prev_mapped if isinstance(x, str)} | set(delta["mapped_files"])
    new_wide = sum(1 for fp in delta["wide_read_paths"] if not any(fp.replace("\\", "/") == m or fp.replace("\\", "/").endswith("/" + m.lstrip("/")) for m in mapped_files))
    missed_reads = 0 if delta["apprentice_used"] else _safe_int(prev.get("missed_reads"), 0) + new_wide
    ignored_nudges = 0 if delta["apprentice_used"] else _safe_int(prev.get("ignored_nudges"), 0)
    inv_nudge = 999 if prev.get("invocations_since_nudge") is None else _safe_int(prev.get("invocations_since_nudge"), 0) + 1
    return mapped_files, missed_reads, ignored_nudges, inv_nudge


def _partition_done_jobs(prev: dict[str, Any], live_jobs: list[dict[str, Any]]) -> tuple[set[str], list[dict[str, Any]]]:
    live_ids = {j.get("job_id") for j in live_jobs if j.get("job_id")}
    prev_ann = prev.get("announced_done_jobs") if isinstance(prev.get("announced_done_jobs"), list) else []
    announced_done = {jid for jid in prev_ann if isinstance(jid, str) and jid in live_ids}
    newly_done = [j for j in live_jobs if j.get("status") in {"done", "error"} and j.get("job_id") not in announced_done]
    return announced_done, newly_done


def _ctx_window_state(prev: dict[str, Any], delta: dict[str, Any], *, compacted: bool) -> tuple[int, int]:
    if compacted:
        return 0, 0
    return (delta["latest_ctx_tokens"] or _safe_int(prev.get("last_ctx_tokens"), 0)), _safe_int(prev.get("compact_advised_at_ctx"), 0)


def evaluate_hook_event(payload: dict[str, Any], *, api_url: str | None = None, now_override: float | None = None) -> dict[str, Any]:
    """Evaluate SessionStart, PreInvocation/UserPromptSubmit, PreToolUse, PostToolUse, or extension events."""
    if not payload:
        return {}
    fast_ptu = try_fast_pretooluse(payload)
    if fast_ptu is not None:
        return fast_ptu
    fast_ext = try_fast_extension_or_unknown(payload)
    if fast_ext is not None:
        return fast_ext
    norm = _normalize_hook_payload(payload)
    dialect, event, conv_id = norm["dialect"], norm["event"], norm["conv_id"]
    if event == "PostToolUse":
        from .post_tool_sieve import evaluate_post_tool_use

        return evaluate_post_tool_use(payload, dialect=dialect)

    prev, now = _load_state(conv_id), (now_override if now_override is not None else time.time())
    if event == "SessionStart":
        prev_started = _safe_float(prev.get("session_started_at"), 0.0)
        _save_state(conv_id, {**prev, "session_started_at": prev_started if prev_started > 0.0 else now, "pending_notice": True, "pending_compaction": ("session_started_at" in prev) or bool(prev.get("pending_compaction")), "updated_at": now})
        return {}

    prev_started = _safe_float(prev.get("session_started_at"), 0.0)
    started_at = prev_started if prev_started > 0.0 else now
    last_reported_ts, tr_path = _safe_float(prev.get("last_reported_ts"), 0.0), norm["tr_path"]
    delta = scan_transcript_delta(tr_path, _safe_int(prev.get("transcript_offset"), 0))
    prev_sids = prev.get("session_ids") if isinstance(prev.get("session_ids"), list) else []
    prev_jids = prev.get("owned_job_ids") if isinstance(prev.get("owned_job_ids"), list) else []
    bound_sids = _merge_recent_ids(prev_sids, delta["session_ids"], 8)
    owned_jids = _merge_recent_ids(prev_jids, delta["owned_job_ids"], 64)
    raw_model = norm["model_raw"] if (norm["model_raw"] and norm["model_raw"].lower() != "auto") else (delta["latest_host_model"] or str(prev.get("host_model") or "") or os.environ.get("APPRENTICE_HOST_MODEL", "").strip())
    host_tier, host_model = classify_host_model(raw_model)
    gpu_gate = resolve_gpu_gate()
    enabled, gpu_enabled, forced, declined, ctrl_ts = _sync_session_control(prev, bound_sids, gpu_gate=gpu_gate)
    offered, compacted, wave = bool(prev.get("offered", False)), delta["compacted"] or bool(prev.get("pending_compaction")), get_active_wave()
    prev_gpu_enabled = bool(prev.get("gpu_enabled", False))

    def _base(**extra: Any) -> dict[str, Any]:
        return {**prev, "session_started_at": started_at, "last_reported_ts": last_reported_ts, "enabled": enabled, "gpu_enabled": gpu_enabled, "forced": forced, "declined": declined, "offered": offered, "control_updated_at": ctrl_ts, "host_model": host_model, "host_tier": host_tier, "pending_compaction": False, "session_ids": bound_sids, "owned_job_ids": owned_jids, "transcript_offset": delta["new_offset"], "updated_at": now, **extra}

    if not enabled:
        _save_state(conv_id, _base(gpu_enabled=False, state=None, pending_notice=True))
        return {}

    if host_tier in {"light", "orchestrator"} and not forced:
        set_host_tier_gate(host_tier, gpu_allowed=False)
        if gpu_enabled:
            for sid in bound_sids:
                sc_w = set_session_control(sid, enabled=True, gpu_enabled=False, forced=False)
                ctrl_ts = max(ctrl_ts, float(sc_w.get("updated_at") or 0.0))
            gpu_enabled, forced = False, False
            if prev_gpu_enabled or bool(bound_sids):
                msg_p = f"[APPRENTICE GPU PAUSED — 0-GPU ACTIVE] Host switched to {host_tier} model ({host_model}). Local GPU paused; 0-GPU extract/outline/sieve/slice & CPU review remain active (call `apprentice_runtime(action='on', user_confirmed=True)` to override)."
                _save_state(conv_id, _base(gpu_enabled=False, forced=False, offered=False, state=None, pending_notice=True))
                return _format_hook_output(dialect, msg=msg_p)
            if gpu_gate == "auto" and not prev.get("auto_light_warned"):
                msg_a = f"[APPRENTICE 0-GPU ONLY] Host is {host_tier} ({host_model}) under APPRENTICE_GPU_GATE=auto: use 0-GPU modes (`extract`|`outline`|`sieve`|`slice`) or call `apprentice_runtime(action='0gpu')`."
                _save_state(conv_id, _base(gpu_enabled=False, forced=False, auto_light_warned=True, state=None, pending_notice=True))
                return _format_hook_output(dialect, msg=msg_a)
            _save_state(conv_id, _base(gpu_enabled=False, forced=False, state=None, pending_notice=True))
            return {}
    elif host_tier == "unknown" and gpu_gate == "auto" and not forced and not prev_gpu_enabled and ctrl_ts <= 0.0:
        set_host_tier_gate("unknown", gpu_allowed=False)
        gpu_enabled = False
    elif host_tier == "mid_deep" and gpu_gate != "off":
        set_host_tier_gate("mid_deep", gpu_allowed=True)
        if gpu_gate == "auto" and not gpu_enabled and not declined:
            gpu_enabled = True
            if bound_sids:
                sc_r = set_session_control(bound_sids[-1], enabled=True, gpu_enabled=True, forced=False)
                ctrl_ts = max(ctrl_ts, float(sc_r.get("updated_at") or 0.0))

    if gpu_enabled and gpu_gate == "ask" and bound_sids:
        active_sid = bound_sids[-1]
        active_sc = get_session_control(active_sid)
        active_live_gpu = bool(active_sc.get("gpu_enabled", active_sc.get("enabled", False))) and (
            not isinstance(active_sc.get("pid"), int) or active_sc["pid"] <= 0 or is_pid_alive(int(active_sc["pid"]))
        )
        gpu_ctrls = [sc for sid in bound_sids if (sc := get_session_control(sid)) and bool(sc.get("gpu_enabled", sc.get("enabled", False)))]
        all_dead = bool(gpu_ctrls) and all(isinstance(sc.get("pid"), int) and sc["pid"] > 0 and not is_pid_alive(int(sc["pid"])) for sc in gpu_ctrls)
        if (not active_live_gpu) and (all_dead or not active_sc):
            rebind_msg = None
            rb_key = f"{active_sid}:{ctrl_ts}"
            if str(prev.get("rebind_notified_key") or "") != rb_key:
                args_s = '{"action":"on","user_confirmed":true}' if forced else '{"action":"on"}'
                rebind_msg = f'[APPRENTICE GPU REBIND] MCP server restarted after user GPU approval. Call `call_mcp_tool(ServerName="apprentice_sidecar", ToolName="apprentice_runtime", Arguments={args_s})` once to restore GPU (0 ask-first).'
            _save_state(conv_id, _base(state=None, pending_notice=True, rebind_notified_key=rb_key))
            return _format_hook_output(dialect, msg=rebind_msg)

    if not (gpu_enabled or (wave == "0" and ctrl_ts > 0.0 and enabled)):
        mapped_files, missed_reads, ignored_nudges, inv_nudge = _update_read_tracking(prev, delta)
        used_any = bool(prev.get("used_any", False)) or bool(delta["apprentice_used"]) or bool(mapped_files)
        live_jobs = read_live_active_jobs(now=now, session_ids=set(bound_sids) if bound_sids else None, job_ids=set(owned_jids) if tr_path else None) if is_wave_enabled("2", wave=wave) else []
        announced_done, newly_done = _partition_done_jobs(prev, live_jobs)
        msg = None
        if compacted and used_any:
            msg = f"[COMPACTION RE-SYNC] {_build_routing_hint(None, wave='0')}"
        elif newly_done:
            done_txt = ", ".join(f"{j['job_id']} ({j['kind']}:{j['status']})" for j in newly_done[:4])
            msg = f"[APPRENTICE READY] Uncollected sprint job(s) finished: {done_txt}. Call `apprentice_runtime(action='collect')` to retrieve."
            announced_done.update(j["job_id"] for j in newly_done if j.get("job_id"))
        elif host_tier == "mid_deep" and not offered and not declined and wave != "0" and gpu_gate == "ask" and _should_offer_apprentice(norm["prompt"], delta):
            offered = True
            msg = (
                f'[APPRENTICE 0-GPU ACTIVE | GPU OFF] Mid-Deep host ({host_model}): 0-GPU `apprentice_read`/`apprentice_review` are LIVE now (0 ask-first). '
                'Stay 0-GPU/native for <4KB files & exact lookups; ask once `"Engage local GPU?"` only for multi-file >=4KB conceptual synthesis, '
                'large code-diff critic (`focus="gpu"`), or >=4KB-grounded `apprentice_draft`, then call '
                '`call_mcp_tool(ServerName="apprentice_sidecar", ToolName="apprentice_runtime", Arguments={"action":"on"})` directly (skip SKILL.md/*.json).'
            )
        eff_ctx_0, prev_adv_0 = _ctx_window_state(prev, delta, compacted=compacted)
        new_adv_0 = prev_adv_0
        missed_tests_0 = 0 if delta["test_review_used"] else _safe_int(prev.get("missed_tests"), 0) + int(delta.get("native_test_runs") or 0)
        tests_due_0 = missed_tests_0 >= NATIVE_TEST_NUDGE_THRESHOLD
        if msg is None:
            if inv_nudge >= NUDGE_BASE_COOLDOWN * (2 ** min(ignored_nudges, 2)) and (missed_reads >= 3 or tests_due_0):
                msg = _format_work_nudge(wave=wave, zero_gpu_only=True, reads_due=(missed_reads >= 3), draft_due=False, tests_due=tests_due_0)
                missed_reads = missed_tests_0 = 0; ignored_nudges += 1; inv_nudge = 0
            else:
                c_msg, new_adv_0 = _compact_hint_msg(eff_ctx_0, committed=bool(delta["committed"]), prev_advised=prev_adv_0)
                if c_msg:
                    msg = c_msg
        _save_state(conv_id, _base(offered=offered, used_any=used_any, state=None, pending_notice=True, missed_reads=missed_reads, missed_tests=missed_tests_0, ignored_nudges=ignored_nudges, invocations_since_nudge=inv_nudge, last_ctx_tokens=eff_ctx_0, compact_advised_at_ctx=new_adv_0, mapped_files=sorted(mapped_files)[-32:], announced_done_jobs=sorted(announced_done)[-32:]))
        return _format_hook_output(dialect, msg=msg)

    # Always check live sprint jobs first (os.scandir, never TTL-cached) so ready_jobs is never missed.
    all_live_jobs = read_live_active_jobs(now=now) if is_wave_enabled("2", wave=wave) else []
    live_jobs = _filter_owned_jobs(all_live_jobs, session_ids=set(bound_sids) if bound_sids else None, job_ids=set(owned_jids) if tr_path else None)
    announced_done, newly_done = _partition_done_jobs(prev, live_jobs)

    first_or_pending = (not prev.get("state")) or bool(prev.get("pending_notice"))
    cur_step = norm["cur_step"]
    raw_last_step = prev.get("last_notified_step")
    last_step = _safe_int(raw_last_step, -1) if raw_last_step is not None else None
    if last_step == -1 and raw_last_step != -1:
        last_step = None
    last_notified_at = _safe_float(prev.get("last_notified_at"), 0.0)
    inv_since = _safe_int(prev.get("invocations_since_notice"), 0) + 1
    step_due = cur_step is not None and last_step is not None and (int(cur_step) - int(last_step)) >= STEP_CADENCE
    idle_elapsed = (last_notified_at > 0.0) and ((now - last_notified_at) >= IDLE_RENOTIFY_S)

    # Wave 0 stays strictly 0-GPU (no backend discovery); Wave 1+ uses TTL/profiles.json-keyed intra-turn cache
    # on mid-turn invocations and probes live on Turn 0, compaction, drift, ready_jobs, runtime calls, or mocked discover_backend.
    prof: Any | None = None
    if wave != "0":
        cache_dir = resolve_cache_dir()
        discover_is_patched = (discover_backend is not _default_discover_backend)
        can_use_backend_cache = (
            not discover_is_patched
            and not first_or_pending
            and not compacted
            and not newly_done
            and not delta.get("runtime_used")
            and not step_due
            and not ((cur_step is None) and inv_since >= 25)
            and not idle_elapsed
        )
        if can_use_backend_cache:
            prof = load_backend_probe_cache(cache_dir=cache_dir, api_url=api_url, now=now)
        if prof is None:
            prof = discover_backend(api_url=api_url, timeout_s=0.25)
            if not discover_is_patched and prof is not None:
                save_backend_probe_cache(cache_dir=cache_dir, api_url=api_url, now=now, prof=prof)

    if prof is None:
        p_dict = wave0_profile_dict("0")
    elif isinstance(prof, CachedBackendProfile):
        p_dict = prof.to_dict(wave=wave)
    else:
        from dataclasses import asdict

        p_dict = {**asdict(prof), "wave": wave}
    state_ready = (prof is None) or (prof.state == "ONLINE_READY")
    degraded = bool(prof is not None and prof.vram_regime == "degraded_offload")

    metrics_pair: tuple[dict[str, Any], dict[str, Any] | None] | None = None

    def _get_metrics() -> tuple[dict[str, Any], dict[str, Any] | None]:
        nonlocal metrics_pair
        if metrics_pair is None:
            sid_kw = (
                {"session_ids": set(bound_sids)}
                if bound_sids
                else {"exclude_session_ids": _other_conv_session_ids(conv_id, now)}
            )
            metrics_pair = summarize_goal_metrics_cached(
                started_at=started_at,
                last_reported_ts=last_reported_ts,
                now=now,
                cache_dir=resolve_cache_dir(),
                **sid_kw,
            )
        return metrics_pair

    def _get_ledger_line() -> str:
        s_m, d_m = _get_metrics()
        return _format_conversation_ledger(p_dict, s_m, d_m)

    mapped_files, missed_reads, ignored_nudges, inv_nudge = _update_read_tracking(prev, delta)
    eff_tier = prof.tier if (prof is not None and prof.state == "ONLINE_READY") else "0-GPU"
    eff_vram = prof.vram_regime if prof is not None else "full_vram"
    prev_missed_drafts = _safe_int(prev.get("missed_drafts"), 0)
    if delta["draft_used"] or (prev_missed_drafts == 0 and delta["scratch_drafts"] == 0):
        missed_drafts = 0
    else:
        from .capabilities import check_allowed

        can_draft = check_allowed("draft.bounded", tier=eff_tier, wave=wave, vram_regime=eff_vram)[0]
        missed_drafts = 0 if not can_draft else prev_missed_drafts + delta["scratch_drafts"]
    missed_tests = 0 if delta["test_review_used"] else _safe_int(prev.get("missed_tests"), 0) + int(delta.get("native_test_runs") or 0)
    raw_prev_cf = prev.get("unreviewed_code_files") if isinstance(prev.get("unreviewed_code_files"), list) else []
    prev_cf = set() if (delta["code_review_all"] or delta["committed"] or not is_wave_enabled("3A", wave=wave)) else {str(x) for x in raw_prev_cf if isinstance(x, str)}
    if delta.get("code_review_file_specs"):
        prev_cf = {fp for fp in prev_cf if not any(_matches_path_ref(fp, rf, repo=rp) for rp, rf in delta["code_review_file_specs"])}
    elif delta["code_review_files"]:
        prev_cf = {fp for fp in prev_cf if not any(_matches_path_ref(fp, rf) for rf in delta["code_review_files"])}
    pending_edits = delta.get("pending_code_edits", delta["code_edits"])
    code_files = prev_cf | (set(pending_edits) if is_wave_enabled("3A", wave=wave) else set())

    prev_slots = prev.get("slots")
    slots_changed = prof is not None and prev_slots is not None and _safe_int(prev_slots, -1) != int(prof.max_slots)
    cap_changed = bool(prev.get("state")) and prev_gpu_enabled and (
        (prev.get("state"), prev.get("model_id"), prev.get("tier"), prev.get("ctx")) != (p_dict["state"], p_dict["model_id"], p_dict["tier"], p_dict["context_length"])
        or slots_changed
        or ((prev.get("vram_regime") or "full_vram") != eff_vram)
    )
    just_delivered_on = bool(delta.get("on_contract_seen")) and first_or_pending and state_ready and not compacted and not cap_changed and not newly_done
    time_due = False
    if idle_elapsed:
        if delta["apprentice_used"]:
            time_due = True
        else:
            _, delta_metrics = _get_metrics()
            time_due = bool((delta_metrics or {}).get("calls", 0) > 0)
    drift_due = (step_due or ((cur_step is None) and inv_since >= 25) or time_due) if state_ready else False

    cooldown_inv = NUDGE_BASE_COOLDOWN * (2 ** min(ignored_nudges, 2))
    nudged_count = 0 if not code_files else min(_safe_int(prev.get("second_eyes_nudged_count"), 0), len(code_files))
    new_unreviewed = max(0, len(code_files) - nudged_count)
    se_max_files = SECOND_EYES_MAX_BATCH_FILES
    can_se = False
    if code_files and is_wave_enabled("3A", wave=wave) and not degraded and prof is not None:
        from .capabilities import get_tier_profile

        se_spec = get_tier_profile(prof.tier)
        if se_spec is not None:
            if is_wave_enabled("4", wave=wave) and se_spec.review_max_gpu_files:
                se_max_files = int(se_spec.review_max_gpu_files)
            can_se = bool(se_spec.allow_second_eyes_nudge)
    se_force = can_se and ((bool(delta["precommit_seen"]) and len(code_files) >= 1) or (len(code_files) > se_max_files and new_unreviewed >= 1))
    second_eyes_due = can_se and ((len(code_files) >= 2 and new_unreviewed >= 2) or se_force)
    second_eyes_urgent = se_force or (second_eyes_due and ((dialect != "agy") or not delta["code_edits"]) and new_unreviewed >= SECOND_EYES_IMMEDIATE_FILES)
    draft_due = False  # Disabled: empirical A/B proved 30-80L draft delegation adds cloud round-trips (+47-72% WTok5x).
    tests_due = missed_tests >= NATIVE_TEST_NUDGE_THRESHOLD
    nudge_candidate = state_ready and not degraded and ((inv_nudge >= cooldown_inv and (missed_reads >= 3 or draft_due or tests_due or second_eyes_due)) or second_eyes_urgent)
    if nudge_candidate:
        gpu_busy = any(j.get("status") in {"queued", "running"} for j in all_live_jobs)
        if not gpu_busy:
            sess_metrics, _ = _get_metrics()
            gpu_busy = bool(sess_metrics.get("recent_failure"))
        nudge_due = not gpu_busy
    else:
        nudge_due = False

    eff_ctx, prev_adv = _ctx_window_state(prev, delta, compacted=compacted)
    new_adv = prev_adv
    compact_msg, cand_adv = (None, prev_adv) if compacted else _compact_hint_msg(eff_ctx, committed=bool(delta["committed"]), prev_advised=prev_adv)
    par_inv = 999 if prev.get("invocations_since_parallel_hint") is None else _safe_int(prev.get("invocations_since_parallel_hint"), 0) + 1
    can_parallel = state_ready and (not degraded) and is_wave_enabled("3A", wave=wave) and (prof is not None and int(prof.max_slots) >= 2)
    parallel_due = can_parallel and int(delta.get("serial_multi_reads") or 0) >= 1 and par_inv >= 10
    research_sub_due = can_parallel and int(delta.get("local_research_subagents") or 0) >= 1 and par_inv >= 10

    out_msg: str | None = None
    if just_delivered_on:
        last_notified_at, last_reported_ts, inv_since = now, now, 0
        if cur_step is not None:
            last_step = int(cur_step)
    elif first_or_pending or cap_changed or compacted or newly_done or drift_due or nudge_due:
        job_sfx = (" | Uncollected sprint jobs: " + ", ".join(f"{j['job_id']} ({j['kind']}:{j['status']})" for j in live_jobs[:4])) if live_jobs else ""
        emitted_notice = emitted_conv_ledger = False
        if not state_ready and prof is not None:
            out_msg, emitted_notice = f"APPRENTICE={prof.state} ({prof.backend} at {prof.api_url}). Wave 0 0-GPU tools remain active; start/load model for GPU waves.", True
        elif compacted:
            out_msg, emitted_notice, emitted_conv_ledger = f"APPRENTICE={_get_ledger_line()}{job_sfx}\n[COMPACTION RE-SYNC] {_build_compaction_recap(prof, wave=wave)}", True, True
        elif first_or_pending or cap_changed:
            ex_sfx = (
                " [EXHAUSTIVE AUDIT: use native `read_file` directly — do not run exploratory `apprentice_read` first.]"
                if (first_or_pending and wave != "0" and _is_exhaustive_multifile_audit(norm.get("prompt") or ""))
                else ""
            )
            out_msg, emitted_notice, emitted_conv_ledger = f"APPRENTICE={_get_ledger_line()}{job_sfx}\n{_build_routing_hint(prof, wave=wave)}{ex_sfx}", True, True
        elif newly_done:
            done_txt = ", ".join(f"{j['job_id']} ({j['kind']}:{j['status']})" for j in newly_done[:4])
            emitted_notice = emitted_conv_ledger = drift_due
            out_msg = f"{f'APPRENTICE={_get_ledger_line()}\n' if drift_due else ''}[APPRENTICE READY] Uncollected sprint job(s) finished: {done_txt}. Call `apprentice_runtime(action='collect')` to retrieve."
        elif nudge_due and not drift_due:
            if second_eyes_due:
                split_sfx = f" (split into <={se_max_files}-file batches via `files=[...]`)" if len(code_files) > se_max_files else ""
                out_msg = f"[APPRENTICE SECOND-EYES] {len(code_files)} modified code file(s) with 0 reviews. Launch `apprentice_review(repo=..., focus='gpu', async_job=True)` while finishing tests/edits{split_sfx}."
                nudged_count = len(code_files)
                if not second_eyes_urgent:
                    ignored_nudges += 1; inv_nudge = 0
            else:
                out_msg = _format_work_nudge(wave=wave, zero_gpu_only=False, reads_due=(missed_reads >= 3), draft_due=draft_due, tests_due=tests_due)
                missed_reads = missed_drafts = missed_tests = 0
                ignored_nudges += 1; inv_nudge = 0
        else:
            out_msg, emitted_notice, emitted_conv_ledger = f"APPRENTICE={_get_ledger_line()}{job_sfx}\n{_build_routing_hint(prof, wave=wave)}", True, True
        if state_ready and newly_done:
            announced_done.update(j["job_id"] for j in newly_done if j.get("job_id"))
        if emitted_notice:
            last_notified_at, inv_since = now, 0
            if cur_step is not None:
                last_step = int(cur_step)
        if emitted_conv_ledger:
            last_reported_ts = now
    elif compact_msg:
        out_msg = compact_msg
        new_adv = cand_adv
    elif parallel_due:
        eff_slots = max(2, int(prof.max_slots if prof is not None else 2))
        slot_phrase = "both GPU slots" if eff_slots == 2 else f"all {eff_slots} GPU slots"
        out_msg = f"[APPRENTICE PARALLEL HINT] 2+ separate `apprentice_read` calls in one turn serialize on the host MCP client — pack them into one `apprentice_read(tasks=[...])` call (or `async_job=True`) to use {slot_phrase} concurrently."
        par_inv = 0
    elif research_sub_due:
        eff_slots = max(2, int(prof.max_slots if prof is not None else 2))
        tier_lbl = prof.tier if prof is not None else "M/L"
        out_msg = f"[APPRENTICE RESEARCH HINT] Local-codebase `research` subagent detected while {eff_slots}-slot Tier {tier_lbl} GPU is ONLINE_READY — for known local files, pack 2-{min(4, eff_slots + 1)} sub-tasks into `apprentice_read(tasks=[...], async_job=True)` (keep cloud subagents for web search, blind discovery, or >8-file synthesis)."
        par_inv = 0

    _save_state(conv_id, _base(
        state=p_dict["state"], model_id=p_dict["model_id"], tier=p_dict["tier"], ctx=p_dict["context_length"],
        slots=(prof.max_slots if prof is not None else 0), vram_regime=eff_vram, pending_notice=False, last_notified_at=last_notified_at,
        last_notified_step=last_step, invocations_since_notice=inv_since, invocations_since_nudge=inv_nudge,
        missed_reads=missed_reads, missed_drafts=missed_drafts, missed_tests=missed_tests, ignored_nudges=ignored_nudges,
        last_ctx_tokens=eff_ctx, compact_advised_at_ctx=new_adv, invocations_since_parallel_hint=par_inv,
        second_eyes_nudged_count=nudged_count,
        unreviewed_code_files=sorted(code_files)[-32:], mapped_files=sorted(mapped_files)[-32:], announced_done_jobs=sorted(announced_done)[-32:],
    ))
    return _format_hook_output(dialect, msg=out_msg)


def run_hook_cli() -> int:
    payload = read_hook_stdin()
    return write_hook_stdout(evaluate_hook_event(payload))
