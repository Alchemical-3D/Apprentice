"""Zero-daemon async Shadow Diff Critic for PostToolUse(edit_file|write_file) -> PreInvocation (G2.1).

Strictly feature-flagged (`APPRENTICE_SHADOW_CRITIC=on`) during r1.4 prototyping.
Enqueue runs on the PostToolUse critical path (<15 ms, zero heavy imports) and spawns
at most ONE detached self-terminating one-shot worker per conversation (`_shadow-critic`)
with per-conversation flock coalescing.
"""
from __future__ import annotations

import contextlib
import hashlib
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

from ._fs_io import (
    atomic_write_json,
    has_symlink_component,
    is_path_within,
    is_symlink_or_junction,
    read_json_dict,
    resolve_cache_dir,
    safe_float,
    safe_int,
)
from ._hook_state import safe_conv_id
from ._session_store import has_any_active_job_files, is_pid_alive, resolve_gpu_gate
from ._text_safety import (
    INJECTION_TAG_RE,
    cap_utf8_bytes,
    has_prompt_injection,
    redact_extended_secrets,
    strip_ansi_and_ctrl,
    strip_bidi_and_invisible,
)

if os.name == "nt":
    import importlib

    msvcrt: Any = importlib.import_module("msvcrt")
else:
    import fcntl

EDIT_HOOK_TOOLS = frozenset({"edit_file", "write_file", "Edit", "Write"})
SHADOW_CODE_EXTENSIONS = frozenset({
    ".py", ".js", ".ts", ".tsx", ".jsx", ".mjs", ".cjs", ".go", ".rs",
    ".c", ".cc", ".cpp", ".h", ".hpp", ".java", ".sh", ".ps1",
    ".json", ".yaml", ".yml", ".toml", ".sql",
})
SHADOW_EXEMPT_SEGS = (
    "/scratch/", "/memory/", "/.cache/", "/.system_generated/",
    "/.gemini/", "/.claude/", "/.cursor/", "/.agents/", "/brain/", "/artifacts/",
)
SHADOW_ALERT_TTL_S = 300.0
SHADOW_WORKER_STALE_S = 45.0
SHADOW_MAX_ALERT_BYTES = 480
SHADOW_MAX_FINDINGS = 3
SHADOW_MAX_PENDING_FILES = 12
SHADOW_MAX_CYCLES = 2
_TRUTHY = frozenset({"1", "true", "on", "yes"})
_FALSY = frozenset({"0", "false", "off", "no"})
_SHADOW_FORBIDDEN_DIRS = frozenset({".ssh", ".gnupg", ".aws", "credentials"})
_SHADOW_SECRET_RE = re.compile(
    r"(?:^|[^a-z0-9])(?:secrets?|oauth|tokens?|credentials?|private[_-]?key|local-identity|cloud-account)(?:$|[^a-z0-9])",
    re.IGNORECASE,
)


def is_shadow_critic_enabled() -> bool:
    return os.environ.get("APPRENTICE_SHADOW_CRITIC", "on").strip().lower() not in _FALSY


def is_shadow_critic_stop_enabled() -> bool:
    return is_shadow_critic_enabled() and (
        os.environ.get("APPRENTICE_SHADOW_CRITIC_STOP", "").strip().lower() in _TRUTHY
    )


def _shadow_level() -> str:
    raw = os.environ.get("APPRENTICE_SHADOW_CRITIC_LEVEL", "error").strip().lower()
    return "warn" if raw == "warn" else "error"


def _shadow_debounce_s() -> float:
    raw = os.environ.get("APPRENTICE_SHADOW_CRITIC_DEBOUNCE_S", "0.4").strip()
    try:
        val = float(raw)
    except ValueError:
        return 0.4
    return max(0.0, min(2.0, val))


def _shadow_dir(cache_dir: Path | None = None) -> Path | None:
    base = cache_dir if cache_dir is not None else resolve_cache_dir()
    if is_symlink_or_junction(base):
        return None
    sdir = base / "shadow_critic"
    if is_symlink_or_junction(sdir):
        return None
    return sdir


def shadow_alert_path(conv_id: str, *, cache_dir: Path | None = None) -> Path | None:
    sdir = _shadow_dir(cache_dir)
    if sdir is None or not conv_id:
        return None
    target = sdir / f"{safe_conv_id(conv_id)}.alert.json"
    if is_symlink_or_junction(target) or not is_path_within(target, sdir):
        return None
    return target


def shadow_state_path(conv_id: str, *, cache_dir: Path | None = None) -> Path | None:
    sdir = _shadow_dir(cache_dir)
    if sdir is None or not conv_id:
        return None
    target = sdir / f"{safe_conv_id(conv_id)}.state.json"
    if is_symlink_or_junction(target) or not is_path_within(target, sdir):
        return None
    return target


def shadow_alert_exists(conv_id: str, *, cache_dir: Path | None = None) -> bool:
    """Sub-0.05 ms existence beacon check for hook_fastpath."""
    if not conv_id:
        return False
    p = shadow_alert_path(conv_id, cache_dir=cache_dir)
    return bool(p is not None and p.is_file())


@contextlib.contextmanager
def _conv_lock(sdir: Path, conv_key: str) -> Any:
    sdir.mkdir(parents=True, exist_ok=True)
    lpath = sdir / f"{conv_key}.lock"
    if is_symlink_or_junction(lpath):
        yield False
        return
    flags = os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
    fd = -1
    fh: Any = None
    locked = False
    try:
        fd = os.open(str(lpath), flags, 0o600)
        fh, fd = os.fdopen(fd, "r+b"), -1
        if os.name == "nt":
            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        locked = True
        yield True
    except OSError:
        yield False
    finally:
        if locked and fh is not None:
            with contextlib.suppress(OSError):
                if os.name == "nt":
                    fh.seek(0)
                    msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        if fh is not None:
            with contextlib.suppress(OSError):
                fh.close()
        elif fd >= 0:
            with contextlib.suppress(OSError):
                os.close(fd)


def _find_git_root(file_path: Path) -> Path | None:
    cur = file_path.parent
    for _ in range(10):
        git_marker = cur / ".git"
        if git_marker.is_dir() or git_marker.is_file():
            return cur
        if cur.parent == cur:
            break
        cur = cur.parent
    return None


def _file_fingerprint(path: Path) -> dict[str, int] | None:
    try:
        st = os.lstat(path)
    except OSError:
        return None
    if is_symlink_or_junction(path):
        return None
    return {"mtime_ns": int(st.st_mtime_ns), "size": int(st.st_size)}


def _extract_edited_path(payload: dict[str, Any]) -> str:
    tc = payload.get("toolCall") if isinstance(payload.get("toolCall"), dict) else {}
    tc_args = tc.get("args") if isinstance(tc.get("args"), dict) else {}
    ti = payload.get("tool_input") if isinstance(payload.get("tool_input"), dict) else {}
    for raw in (tc_args.get("Path"), tc_args.get("path"), tc_args.get("TargetFile"), ti.get("file_path"), ti.get("path")):
        if isinstance(raw, str) and raw.strip():
            return raw.strip()
    return ""


_SHADOW_LOCKFILES = frozenset({
    "package-lock.json", "yarn.lock", "pnpm-lock.yaml", "poetry.lock", "cargo.lock", "uv.lock",
})
_SHADOW_MINIFIED = (".min.js", ".min.css")


def _is_eligible_code_file(path: Path) -> bool:
    norm = path.as_posix().lower()
    if any(seg in norm for seg in SHADOW_EXEMPT_SEGS):
        return False
    low_parts = {part.lower() for part in path.parts}
    if low_parts & _SHADOW_FORBIDDEN_DIRS:
        return False
    name_low = path.name.lower()
    if name_low == ".env" or name_low.startswith(".env.") or _SHADOW_SECRET_RE.search(name_low):
        return False
    if name_low in _SHADOW_LOCKFILES or name_low.endswith(_SHADOW_MINIFIED):
        return False
    if path.suffix.lower() not in SHADOW_CODE_EXTENSIONS:
        return False
    return True


def _shadow_gpu_allowed_by_state(cache_dir: Path, conv_id: str, *, now: float) -> bool:
    """Zero-heavy-import Mode-2 gate check: honors hook_state(enabled/gpu_enabled) + _host_gate.json (300s TTL)."""
    hook_st = read_json_dict(cache_dir / "hook_state" / f"{safe_conv_id(conv_id)}.json")
    if hook_st.get("enabled") is False or hook_st.get("gpu_enabled") is False:
        return False
    if hook_st.get("gpu_enabled") is True:
        return True
    hgate = read_json_dict(cache_dir / "sessions" / "_host_gate.json")
    if hgate:
        ts = safe_float(hgate.get("updated_at"), 0.0)
        if (ts <= 0.0 or (now - ts) <= 300.0) and hgate.get("gpu_enabled") is False:
            return False
    return True


def _cached_backend_blocks_shadow(cache_dir: Path, *, now: float) -> bool:
    """Zero-heavy-import check against hook_backend_cache.json (avoids importing hook_cache/capabilities)."""
    cache_path = cache_dir / "hook_backend_cache.json"
    if is_symlink_or_junction(cache_path) or not cache_path.is_file():
        return False
    data = read_json_dict(cache_path)
    entries = data.get("entries") if isinstance(data.get("entries"), dict) else {}
    for entry in entries.values():
        if not isinstance(entry, dict):
            continue
        ts = safe_float(entry.get("ts"), 0.0)
        if ts <= 0.0 or (now - ts) > 30.0:
            continue
        prof = entry.get("profile") if isinstance(entry.get("profile"), dict) else {}
        st = str(prof.get("state") or "")
        vram = str(prof.get("vram_regime") or "full_vram")
        if st and (st != "ONLINE_READY" or vram == "degraded_offload"):
            return True
    return False


def _is_gpu_gate_locked(cache_dir: Path) -> bool:
    """Sub-0.1 ms non-blocking check whether another process holds gpu_gate.lock (sync OR async foreground GPU)."""
    lpath = cache_dir / "gpu_gate.lock"
    if is_symlink_or_junction(lpath) or not lpath.is_file():
        return False
    flags = os.O_RDWR | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
    fd = -1
    fh: Any = None
    try:
        fd = os.open(str(lpath), flags, 0o600)
        fh, fd = os.fdopen(fd, "r+b"), -1
        if os.name == "nt":
            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        return False
    except OSError:
        return True
    finally:
        if fh is not None:
            with contextlib.suppress(OSError):
                fh.close()
        elif fd >= 0:
            with contextlib.suppress(OSError):
                os.close(fd)


def _sanitize_short(text: str, *, max_chars: int = 120) -> str:
    s = strip_bidi_and_invisible(strip_ansi_and_ctrl(text, keep_newlines=True, replace_with=" "))
    s = " ".join(redact_extended_secrets(s).split())
    if not s:
        return ""
    if has_prompt_injection(s):
        return "[UNTRUSTED_TEXT_REDACTED]"
    s = INJECTION_TAG_RE.sub("", s)
    return s[:max_chars]


def _spawn_detached_worker(conv_id: str, cache_dir: Path) -> int | None:
    cmd = [sys.executable, "-B", "-m", "apprentice", "_shadow-critic", "--conv-id", conv_id]
    env = dict(os.environ)
    env["APPRENTICE_CACHE_DIR"] = str(cache_dir)
    kw: dict[str, Any] = {
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
        "close_fds": True,
        "env": env,
    }
    if os.name == "nt":
        kw["creationflags"] = (
            getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
            | getattr(subprocess, "DETACHED_PROCESS", 0)
        )
    else:
        kw["start_new_session"] = True
    try:
        proc = subprocess.Popen(cmd, **kw)
    except OSError:
        return None
    return int(proc.pid)


def enqueue_shadow_critic(
    payload: dict[str, Any],
    *,
    cache_dir: Path | None = None,
    now_override: float | None = None,
    spawn_fn: Any | None = None,
) -> dict[str, Any]:
    """PostToolUse(edit_file|write_file) zero-heavy-import trigger. Always returns {}."""
    if not is_shadow_critic_enabled():
        return {}
    if payload.get("error") or payload.get("is_error"):
        return {}

    gate = resolve_gpu_gate()
    if gate in {"off", "ask"}:
        return {}

    conv_id = str(payload.get("conversationId") or payload.get("session_id") or "").strip()
    if not conv_id:
        return {}

    raw_path = _extract_edited_path(payload)
    if not raw_path or "\x00" in raw_path:
        return {}
    cand = Path(os.path.expanduser(raw_path))
    if not cand.is_absolute():
        cwd = str(payload.get("cwd") or "").strip()
        if not cwd:
            return {}
        cand = Path(cwd) / cand
    if has_symlink_component(cand, allow_system_roots=frozenset({"/var", "/tmp", "/etc"}) if os.name != "nt" else frozenset()):
        return {}
    try:
        resolved = cand.resolve(strict=True)
    except OSError:
        return {}
    if not resolved.is_file() or not _is_eligible_code_file(resolved):
        return {}

    repo_root = _find_git_root(resolved)
    if repo_root is None or not is_path_within(resolved, repo_root):
        return {}

    cdir = cache_dir if cache_dir is not None else resolve_cache_dir()
    now = now_override if now_override is not None else time.time()
    if not _shadow_gpu_allowed_by_state(cdir, conv_id, now=now):
        return {}
    if _cached_backend_blocks_shadow(cdir, now=now):
        return {}

    fp = _file_fingerprint(resolved)
    if fp is None:
        return {}

    sdir = _shadow_dir(cdir)
    st_path = shadow_state_path(conv_id, cache_dir=cdir)
    if sdir is None or st_path is None:
        return {}

    conv_key = safe_conv_id(conv_id)
    with _conv_lock(sdir, conv_key) as acquired:
        if not acquired:
            return {}
        state = read_json_dict(st_path)
        pending = state.get("pending_files") if isinstance(state.get("pending_files"), dict) else {}
        rel = resolved.relative_to(repo_root).as_posix()
        pending[resolved.as_posix()] = {
            "repo": repo_root.as_posix(),
            "rel": rel,
            "mtime_ns": fp["mtime_ns"],
            "size": fp["size"],
        }
        if len(pending) > SHADOW_MAX_PENDING_FILES:
            keep_keys = list(pending.keys())[-SHADOW_MAX_PENDING_FILES:]
            pending = {k: pending[k] for k in keep_keys}

        gen = safe_int(state.get("generation"), 0) + 1
        prev_pid = safe_int(state.get("worker_pid"), 0)
        prev_started = safe_float(state.get("worker_started_at"), 0.0)
        worker_alive = (
            prev_pid > 0
            and (now - prev_started) < SHADOW_WORKER_STALE_S
            and is_pid_alive(prev_pid)
        )

        new_state: dict[str, Any] = {
            **state,
            "conv_id": conv_id,
            "repo": repo_root.as_posix(),
            "generation": gen,
            "last_edit_ts": now,
            "pending_files": pending,
        }
        if not worker_alive:
            launcher = spawn_fn if spawn_fn is not None else _spawn_detached_worker
            pid = launcher(conv_key, cdir)
            new_state["worker_pid"] = pid
            new_state["worker_started_at"] = now if pid else 0.0
        with contextlib.suppress(OSError):
            atomic_write_json(st_path, new_state)
    return {}


def _collect_verified_defects(
    review_res: dict[str, Any], *, level: str,
) -> list[dict[str, Any]]:
    defects: list[dict[str, Any]] = []
    cpu = review_res.get("cpu_checks") if isinstance(review_res.get("cpu_checks"), dict) else {}
    for err in cpu.get("py_syntax_errors") or []:
        if isinstance(err, dict):
            defects.append({
                "file": str(err.get("file") or ""),
                "line": safe_int(err.get("line"), 1),
                "severity": "error",
                "finding": _sanitize_short(f"SyntaxError: {err.get('error') or err.get('msg') or 'invalid syntax'}"),
            })
    for err in cpu.get("json_errors") or []:
        if isinstance(err, dict):
            defects.append({
                "file": str(err.get("file") or ""),
                "line": safe_int(err.get("line"), 1),
                "severity": "error",
                "finding": _sanitize_short(f"JSONError: {err.get('error') or 'invalid JSON'}"),
            })
    for hit in cpu.get("secret_hits") or []:
        if isinstance(hit, dict):
            defects.append({
                "file": str(hit.get("file") or ""),
                "line": safe_int(hit.get("line"), 1),
                "severity": "error",
                "finding": _sanitize_short(f"Secret leak detected ({hit.get('type') or 'SECRET'})"),
            })

    gr = review_res.get("gpu_review") if isinstance(review_res.get("gpu_review"), dict) else {}
    allowed_sevs = {"error", "warn"} if level == "warn" else {"error"}
    seen_locs = {(d["file"], d["line"]) for d in defects}
    for item in gr.get("findings") or []:
        if not isinstance(item, dict) or not item.get("verified"):
            continue
        sev = str(item.get("severity") or "").lower()
        if sev not in allowed_sevs:
            continue
        f_lbl = _sanitize_short(str(item.get("file") or ""), max_chars=64)
        ln_no = safe_int(item.get("start_line"), 1)
        if (f_lbl, ln_no) in seen_locs:
            continue
        seen_locs.add((f_lbl, ln_no))
        quote = _sanitize_short(str(item.get("quote") or ""), max_chars=48)
        msg = _sanitize_short(str(item.get("finding") or ""), max_chars=110)
        detail = f"`{quote}` — {msg}" if quote else msg
        defects.append({
            "file": f_lbl,
            "line": ln_no,
            "severity": sev,
            "finding": detail,
        })
    return defects[:SHADOW_MAX_FINDINGS]


def _format_alert_payload(defects: list[dict[str, Any]], *, elapsed_s: float) -> tuple[str, str]:
    files = list(dict.fromkeys(d["file"] for d in defects if d.get("file")))
    head_files = ", ".join(files[:2]) + (f" (+{len(files) - 2})" if len(files) > 2 else "")
    lines = [f"[SHADOW CRITIC ALERT] {head_files} ({len(defects)} verified defect(s) in recent edit):"]
    for d in defects[:SHADOW_MAX_FINDINGS]:
        lines.append(f"- {d['file']}:L{d['line']} [{d['severity']}]: {d['finding']}")
    lines.append("Verify & fix before finishing (re-checked automatically on next edit).")
    msg = cap_utf8_bytes("\n".join(lines), SHADOW_MAX_ALERT_BYTES, suffix="...")
    umd = f"**Apprentice Shadow Critic** flagged {len(defects)} verified defect(s) in `{head_files}` (local B60 `{elapsed_s:.1f}s`, 0 cloud turns)."
    return msg, umd


def _fingerprints_still_match(fingerprints: dict[str, dict[str, int]]) -> bool:
    if not fingerprints:
        return False
    for raw_p, expected in fingerprints.items():
        cur = _file_fingerprint(Path(raw_p))
        if cur is None:
            return False
        if cur["mtime_ns"] != safe_int(expected.get("mtime_ns"), -1) or cur["size"] != safe_int(expected.get("size"), -1):
            return False
    return True



def _is_trivial_comment_or_ws_diff(diff_text: str) -> bool:
    """Return True iff every changed (+/-) hunk line is blank or a comment (zero logic change)."""
    changed = 0
    for ln in diff_text.splitlines():
        if not ln or ln.startswith(("+++", "---", "@@", "diff ", "index ", chr(92))):
            continue
        if ln[0] in ("+", "-"):
            body = ln[1:].strip()
            if not body:
                continue
            changed += 1
            if not body.startswith(("#", "//", "/*", "*", "*/", "--")):
                return False
    return True


def _diff_fingerprint(repo_root: Path, rels: list[str], fps: dict[str, dict[str, int]]) -> str:
    h = hashlib.sha256()
    for k in sorted(fps.keys()):
        v = fps[k]
        h.update(f"{k}:{v['mtime_ns']}:{v['size']}\n".encode("utf-8", errors="replace"))
    for rel in sorted(rels):
        h.update(f"rel:{rel}\n".encode("utf-8", errors="replace"))
    return h.hexdigest()[:16]


def run_shadow_critic_worker(
    conv_id: str,
    *,
    cache_dir: Path | None = None,
    api_url: str | None = None,
    debounce_s: float | None = None,
    max_wall_s: float = 25.0,
    review_fn: Any | None = None,
) -> dict[str, Any]:
    """Self-terminating one-shot shadow worker (max 2 coalesced cycles, hard wall cap)."""
    t_start = time.monotonic()
    cdir = cache_dir if cache_dir is not None else resolve_cache_dir()
    sdir = _shadow_dir(cdir)
    st_path = shadow_state_path(conv_id, cache_dir=cdir)
    al_path = shadow_alert_path(conv_id, cache_dir=cdir)
    if sdir is None or st_path is None or al_path is None:
        return {"status": "skipped", "reason": "unsafe_cache_dir"}

    conv_key = safe_conv_id(conv_id)
    wait_s = _shadow_debounce_s() if debounce_s is None else max(0.0, float(debounce_s))
    wait_ev = threading.Event()
    last_status: dict[str, Any] = {"status": "clean"}

    try:
        for _cycle in range(SHADOW_MAX_CYCLES):
            if (time.monotonic() - t_start) >= max_wall_s:
                last_status = {"status": "timeout"}
                break
            if wait_s > 0.0:
                wait_ev.wait(timeout=min(wait_s, max(0.0, max_wall_s - (time.monotonic() - t_start))))

            state = read_json_dict(st_path)
            gen_snap = safe_int(state.get("generation"), 0)
            pending = state.get("pending_files") if isinstance(state.get("pending_files"), dict) else {}
            if not pending:
                last_status = {"status": "empty"}
                break

            # Yield immediately if ANY foreground sync or async MCP GPU job is active.
            if has_any_active_job_files(cdir) or _is_gpu_gate_locked(cdir):
                last_status = {"status": "yielded_busy"}
                break

            # Group by most recent repo root in pending batch.
            target_repo = str(state.get("repo") or "")
            batch_rels: list[str] = []
            batch_fps: dict[str, dict[str, int]] = {}
            for abs_p, meta in pending.items():
                if not isinstance(meta, dict) or str(meta.get("repo") or "") != target_repo:
                    continue
                cur_fp = _file_fingerprint(Path(abs_p))
                if cur_fp is None:
                    continue
                batch_rels.append(str(meta.get("rel") or ""))
                batch_fps[abs_p] = cur_fp

            batch_rels = [r for r in batch_rels if r]
            if not target_repo or not batch_rels:
                last_status = {"status": "empty"}
                break

            dfp = _diff_fingerprint(Path(target_repo), batch_rels, batch_fps)
            if dfp == str(state.get("last_reviewed_hash") or ""):
                last_status = {"status": "dedup_clean"}
                break

            # CPU pre-skip: trivial comment/whitespace-only diffs never touch foreground B60 GPU slots.
            if review_fn is None:
                from .git_diff import capture_git_diff as _cap_gd

                raw_gd = _cap_gd(
                    Path(target_repo),
                    max_bytes=16384,
                    paths=[Path(target_repo) / r for r in batch_rels],
                    context_lines=0,
                )
                if (not raw_gd or not raw_gd.strip()) or _is_trivial_comment_or_ws_diff(raw_gd):
                    last_status = {"status": "empty_or_untracked" if (not raw_gd or not raw_gd.strip()) else "trivial_clean", "elapsed_s": 0.0}
                    now = time.time()
                    with _conv_lock(sdir, conv_key) as acquired:
                        cur_st = read_json_dict(st_path) if acquired else state
                        clean_map = cur_st.get("clean_fingerprints") if isinstance(cur_st.get("clean_fingerprints"), dict) else {}
                        for abs_p, fp in batch_fps.items():
                            clean_map[abs_p] = fp
                        cur_st["clean_fingerprints"] = dict(list(clean_map.items())[-24:])
                        cur_st["last_reviewed_hash"] = dfp
                        cur_st["last_reviewed_at"] = now
                        cur_st["pending_files"] = {}
                        with contextlib.suppress(OSError):
                            atomic_write_json(st_path, cur_st)
                    break

            t_rev = time.perf_counter()
            if review_fn is None:
                from .core import run_review as _core_run_review

                rev_res = _core_run_review(
                    repo=target_repo,
                    files=batch_rels,
                    include_git_diff=True,
                    focus="gpu",
                    async_job=False,
                    api_url=api_url,
                    gpu_allowed=True,
                )
            else:
                rev_res = review_fn(
                    repo=target_repo,
                    files=batch_rels,
                    focus="gpu",
                    api_url=api_url,
                )
            elapsed_s = time.perf_counter() - t_rev

            # Re-check freshness before writing any alert.
            latest_state = read_json_dict(st_path)
            latest_gen = safe_int(latest_state.get("generation"), 0)
            if latest_gen != gen_snap or not _fingerprints_still_match(batch_fps):
                last_status = {"status": "stale_coalescing"}
                continue

            if not isinstance(rev_res, dict) or rev_res.get("status") in {"busy", "error", "handoff_to_cloud", "wave_disabled"}:
                last_status = {"status": str((rev_res or {}).get("status") or "skipped")}
                break

            defects = _collect_verified_defects(rev_res, level=_shadow_level())
            now = time.time()
            with _conv_lock(sdir, conv_key) as acquired:
                cur_st = read_json_dict(st_path) if acquired else latest_state
                if defects:
                    msg, umd = _format_alert_payload(defects, elapsed_s=elapsed_s)
                    atomic_write_json(
                        al_path,
                        {
                            "conv_id": conv_id,
                            "created_at": now,
                            "elapsed_s": round(elapsed_s, 3),
                            "diff_hash": dfp,
                            "fingerprints": batch_fps,
                            "defects": defects,
                            "message": msg,
                            "user_markdown": umd,
                        },
                    )
                    last_status = {"status": "alert", "count": len(defects), "elapsed_s": round(elapsed_s, 3)}
                else:
                    with contextlib.suppress(OSError):
                        al_path.unlink(missing_ok=True)
                    clean_map = cur_st.get("clean_fingerprints") if isinstance(cur_st.get("clean_fingerprints"), dict) else {}
                    for abs_p, fp in batch_fps.items():
                        clean_map[abs_p] = fp
                    cur_st["clean_fingerprints"] = dict(list(clean_map.items())[-24:])
                    last_status = {"status": "clean", "elapsed_s": round(elapsed_s, 3)}
                cur_st["last_reviewed_hash"] = dfp
                cur_st["last_reviewed_at"] = now
                cur_st["pending_files"] = {}
                with contextlib.suppress(OSError):
                    atomic_write_json(st_path, cur_st)
            break
    finally:
        with _conv_lock(sdir, conv_key) as acquired:
            if acquired and st_path.is_file():
                fin_st = read_json_dict(st_path)
                if safe_int(fin_st.get("worker_pid"), 0) == os.getpid():
                    fin_st["worker_pid"] = None
                    with contextlib.suppress(OSError):
                        atomic_write_json(st_path, fin_st)
    return last_status


def pop_shadow_critic_alert(
    conv_id: str,
    *,
    cache_dir: Path | None = None,
    now: float | None = None,
) -> tuple[str | None, str | None]:
    """Atomically consume a fresh verified alert for PreInvocation, discarding stale ones silently."""
    if not conv_id:
        return None, None
    al_path = shadow_alert_path(conv_id, cache_dir=cache_dir)
    if al_path is None or not al_path.is_file():
        return None, None
    data = read_json_dict(al_path)
    with contextlib.suppress(OSError):
        al_path.unlink(missing_ok=True)
    if not data:
        return None, None
    ts = now if now is not None else time.time()
    created = safe_float(data.get("created_at"), 0.0)
    if created <= 0.0 or (ts - created) > SHADOW_ALERT_TTL_S:
        return None, None
    fps = data.get("fingerprints") if isinstance(data.get("fingerprints"), dict) else {}
    if not _fingerprints_still_match(fps):
        return None, None
    msg = str(data.get("message") or "").strip()
    umd = str(data.get("user_markdown") or "").strip() or None
    return (msg or None), umd


def get_shadow_clean_paths(conv_id: str, *, cache_dir: Path | None = None) -> set[str]:
    """Return file paths cleanly verified by Shadow Critic at their current on-disk fingerprint."""
    st_path = shadow_state_path(conv_id, cache_dir=cache_dir)
    if st_path is None or not st_path.is_file():
        return set()
    data = read_json_dict(st_path)
    clean_map = data.get("clean_fingerprints") if isinstance(data.get("clean_fingerprints"), dict) else {}
    verified_clean: set[str] = set()
    for abs_p, fp in clean_map.items():
        if isinstance(fp, dict) and _fingerprints_still_match({abs_p: fp}):
            verified_clean.add(abs_p)
    return verified_clean


def evaluate_shadow_critic_stop(
    payload: dict[str, Any], *, cache_dir: Path | None = None, now_override: float | None = None,
) -> dict[str, Any]:
    """Opt-in Stop hook: block stop once if a verified shadow alert is ready on NO_TOOL_CALL."""
    if not is_shadow_critic_stop_enabled():
        return {}
    if bool(payload.get("continuationActive")):
        return {}
    reason = str(payload.get("terminationReason") or "")
    if reason and reason != "NO_TOOL_CALL":
        return {}
    conv_id = str(payload.get("conversationId") or payload.get("session_id") or "").strip()
    if not conv_id:
        return {}
    msg, _umd = pop_shadow_critic_alert(conv_id, cache_dir=cache_dir, now=now_override)
    if not msg:
        return {}
    return {"decision": "continue", "reason": msg}


def run_shadow_worker_cli(argv: list[str]) -> int:
    """Hidden CLI entrypoint: `python3 -B -m apprentice _shadow-critic --conv-id <id>`."""
    conv_id = ""
    api_url: str | None = None
    idx = 0
    while idx < len(argv):
        if argv[idx] == "--conv-id" and (idx + 1) < len(argv):
            conv_id = argv[idx + 1]
            idx += 2
        elif argv[idx] == "--api-url" and (idx + 1) < len(argv):
            api_url = argv[idx + 1]
            idx += 2
        else:
            idx += 1
    if not conv_id:
        return 0
    run_shadow_critic_worker(conv_id, api_url=api_url)
    return 0
