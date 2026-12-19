"""Headless CLI contract helpers for Apprentice (exit codes, GPU policy, safe output).

Pure Python 3.10+ stdlib; lazy-imported by `apprentice.__main__` so the
`apprentice hook` fast-path incurs zero extra import overhead.
"""
from __future__ import annotations

import json
import os
import re
import stat
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from ._fs_io import is_symlink_or_junction
from ._text_safety import redact_extended_secrets
from .safety import DEFAULT_FORBIDDEN_DIRS

EXIT_OK = 0
EXIT_FINDINGS = 1
EXIT_ERROR = 2

GPU_POLICIES = ("auto", "require", "off")
OUTPUT_FORMATS = ("json", "summary", "markdown")

_HARD_ERROR_STATUSES = frozenset({
    "error",
    "blocked",
    "timeout",
    "handoff_to_cloud",
    "async_required",
    "invalid",
    "unavailable",
    "offline",
    "rejected",
    "busy",
    "wave_disabled",
    "confirmation_required",
})
_FINDING_STATUSES = frozenset({"partial", "needs_review"})

_WIN_RESERVED_NAMES = frozenset({
    "con", "prn", "aux", "nul",
    *(f"com{i}" for i in range(1, 10)),
    *(f"lpt{i}" for i in range(1, 10)),
})
_CTRL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f]")
_SYSTEM_SYMLINK_DIRS = frozenset({"/tmp", "/var", "/var/tmp"})


def _is_gpu_profile_ready(profile: Any) -> bool:
    if not isinstance(profile, dict):
        return False
    state = str(profile.get("state") or "").strip().upper()
    vram = str(profile.get("vram_regime") or "full_vram").strip().lower()
    return state == "ONLINE_READY" and vram != "degraded_offload"


def should_use_strict_exit(args: Any) -> bool:
    """Return True when headless/strict 0/1/2 exit codes should be enforced.

    Enabled explicitly via `--strict-exit` or `APPRENTICE_CLI_STRICT_EXIT=1`, or
    implicitly whenever any headless CLI flag (`--check`, `--require-gpu`,
    `--output`, `--quiet`, non-default `--format`, or non-default `--gpu-policy`)
    is passed. Pure legacy `r1.2.0` invocations preserve `rc=0` JSON envelopes.
    """
    if str(getattr(args, "cmd", "") or "").lower() in {"batch", "digest", "compare-models"}:
        return True
    env_flag = (os.environ.get("APPRENTICE_CLI_STRICT_EXIT") or "").strip().lower()
    if env_flag in {"1", "true", "yes", "on"}:
        return True
    if bool(getattr(args, "strict_exit", False)):
        return True
    if bool(getattr(args, "check", False)) or bool(getattr(args, "require_gpu", False)):
        return True
    if getattr(args, "output", None) or bool(getattr(args, "quiet", False)):
        return True
    if str(getattr(args, "output_format", "json") or "json").lower() != "json":
        return True
    if str(getattr(args, "gpu_policy", "auto") or "auto").lower() != "auto":
        return True
    return False


def classify_exit_code(
    cmd: str,
    res: Any,
    *,
    check_mode: bool = False,
    require_gpu: bool = False,
) -> int:
    """Map an Apprentice command result dict to a deterministic fail-closed exit code.

    Returns:
      0 (EXIT_OK): clean success / ready
      1 (EXIT_FINDINGS): actionable findings, test/validator failure, or partial result
      2 (EXIT_ERROR): hard error, blocked, timeout, unavailable, or unknown/malformed payload
    """
    if not isinstance(res, dict):
        return EXIT_ERROR

    status = str(res.get("status") or "").strip().lower()
    if not status or status in _HARD_ERROR_STATUSES:
        return EXIT_ERROR

    if cmd in {"batch", "digest"}:
        raw_rc = res.get("exit_code")
        if isinstance(raw_rc, int) and not isinstance(raw_rc, bool) and raw_rc in {EXIT_OK, EXIT_FINDINGS, EXIT_ERROR}:
            return raw_rc
        if status in _FINDING_STATUSES:
            return EXIT_FINDINGS
        return EXIT_OK if status == "ok" else EXIT_ERROR

    if cmd == "status" and (check_mode or require_gpu):
        if status != "ok":
            return EXIT_ERROR
        if require_gpu and not _is_gpu_profile_ready(res.get("profile")):
            return EXIT_ERROR
        return EXIT_OK

    if cmd == "review":
        if status in _FINDING_STATUSES:
            return EXIT_FINDINGS
        if res.get("all_passed") is False:
            return EXIT_FINDINGS
        for subkey in ("cpu_checks", "tests", "validators"):
            sub = res.get(subkey)
            if isinstance(sub, dict) and sub.get("ok") is False:
                return EXIT_FINDINGS
        if status == "ok":
            return EXIT_OK
        return EXIT_ERROR

    if cmd == "draft":
        if status in _FINDING_STATUSES:
            return EXIT_FINDINGS
        if res.get("smoke_ok") is False or res.get("promoted") is False:
            return EXIT_FINDINGS
        if status == "ok":
            return EXIT_OK
        return EXIT_ERROR

    if cmd == "lifecycle":
        if res.get("ok") is False:
            return EXIT_ERROR
        if status == "ok":
            return EXIT_OK
        return EXIT_ERROR

    if status in _FINDING_STATUSES:
        return EXIT_FINDINGS
    if status == "ok":
        return EXIT_OK
    return EXIT_ERROR


def resolve_gpu_policy(
    policy: str,
    *,
    api_url: str | None = None,
) -> tuple[bool | None, dict[str, Any] | None]:
    """Resolve CLI `--gpu-policy` into `(gpu_allowed, error_response)`.

    - `auto`: `(None, None)` (delegate to standard Apprentice gate/fallback)
    - `off`: `(False, None)` (guaranteed 0-GPU; never probes backend)
    - `require`: probes backend; fails closed with error dict if offline or degraded_offload
    """
    pol = (policy or "auto").strip().lower()
    if pol not in GPU_POLICIES:
        return None, {
            "status": "error",
            "gpu_policy": pol,
            "reason": f"Invalid --gpu-policy '{policy}'. Expected one of: {', '.join(GPU_POLICIES)}.",
        }
    if pol == "auto":
        return None, None
    if pol == "off":
        return False, None

    from .backends import discover_backend

    try:
        prof = discover_backend(api_url=api_url)
    except Exception as exc:  # noqa: BLE001 — fail closed on invalid URL or probe exception
        return None, {
            "status": "error",
            "gpu_policy": "require",
            "reason": f"GPU readiness probe failed: {exc}",
        }

    vram = str(getattr(prof, "vram_regime", "full_vram") or "full_vram")
    if prof.state != "ONLINE_READY" or vram == "degraded_offload":
        return None, {
            "status": "unavailable",
            "gpu_policy": "require",
            "backend_state": prof.state,
            "vram_regime": vram,
            "model_id": prof.model_id,
            "reason": (
                f"--gpu-policy=require failed: backend state={prof.state}, "
                f"vram_regime={vram}."
            ),
        }
    return True, None


def redact_payload(obj: Any) -> Any:
    """Recursively redact secrets in strings across JSON-compatible structures."""
    if isinstance(obj, str):
        return redact_extended_secrets(obj)
    if isinstance(obj, list):
        return [redact_payload(v) for v in obj]
    if isinstance(obj, tuple):
        return [redact_payload(v) for v in obj]
    if isinstance(obj, dict):
        return {
            (redact_extended_secrets(k) if isinstance(k, str) else k): redact_payload(v)
            for k, v in obj.items()
        }
    return obj


def _extract_summary_fields(res: dict[str, Any]) -> dict[str, Any]:
    prof = res.get("profile") if isinstance(res.get("profile"), dict) else {}
    metrics = res.get("metrics") if isinstance(res.get("metrics"), dict) else {}
    return {
        "status": str(res.get("status") or "unknown"),
        "tier": str(res.get("tier") or prof.get("tier") or "0-GPU"),
        "wave": str(res.get("wave") or prof.get("wave") or ""),
        "backend_state": str(res.get("backend_state") or prof.get("state") or ""),
        "model_id": str(res.get("model_id") or prof.get("model_id") or ""),
        "elapsed_s": metrics.get("elapsed_s"),
        "reason": str(res.get("reason") or res.get("error") or res.get("message") or ""),
        "summary": str(res.get("summary") or ""),
    }


def _md_cell(val: Any) -> str:
    """Sanitize a value for safe single-line Markdown table rendering."""
    s = redact_extended_secrets(str(val if val is not None else ""))
    s = s.replace("\r", " ").replace("\n", " ").replace("|", "\\|").replace("`", "'")
    return " ".join(s.split())


def format_cli_output(
    cmd: str,
    res: Any,
    *,
    fmt: str = "json",
    exit_code: int = EXIT_OK,
) -> str:
    """Format a redacted CLI response in `json`, `summary`, or `markdown`."""
    safe_res = redact_payload(res) if isinstance(res, dict) else {"status": "error", "raw": redact_payload(res)}
    norm_fmt = (fmt or "json").strip().lower()
    if norm_fmt == "json":
        return json.dumps(safe_res, indent=2, default=lambda o: redact_extended_secrets(str(o)))

    if cmd == "compare-models" and norm_fmt in {"text", "markdown", "summary"}:
        from .setup_compare import format_setup_compare_text

        return redact_extended_secrets(format_setup_compare_text(safe_res))

    fields = _extract_summary_fields(safe_res)
    parts = [f"status={fields['status']}", f"rc={exit_code}", f"tier={fields['tier']}"]
    if fields["backend_state"]:
        parts.append(f"backend={fields['backend_state']}")
    if not isinstance(fields["elapsed_s"], bool) and isinstance(fields["elapsed_s"], (int, float)):
        parts.append(f"elapsed={fields['elapsed_s']:.2f}s")
    if "all_passed" in safe_res:
        parts.append(f"all_passed={safe_res['all_passed']}")
    if isinstance(safe_res.get("blocks"), list):
        parts.append(f"blocks={len(safe_res['blocks'])}")

    if norm_fmt == "summary":
        if cmd == "batch" and isinstance(safe_res.get("counts"), dict):
            c = safe_res["counts"]
            parts.append(
                f"jobs={safe_res.get('jobs_total', 0)} "
                f"ok={c.get('ok', 0)} findings={c.get('findings', 0)} "
                f"err={c.get('error', 0)} skipped={c.get('skipped', 0)}"
            )
        lines = [f"[apprentice {cmd}] " + " ".join(parts)]
        if fields["summary"]:
            lines.append(f"summary: {fields['summary']}")
        if fields["reason"]:
            lines.append(f"reason: {fields['reason']}")
        if cmd == "batch" and isinstance(safe_res.get("results"), list):
            for jr in safe_res["results"]:
                if isinstance(jr, dict):
                    lines.append(
                        f"- {jr.get('id', '?')} ({jr.get('cmd', '?')}): "
                        f"status={jr.get('status', '?')} rc={jr.get('exit_code', '?')} "
                        f"elapsed={jr.get('elapsed_s', 0)}s"
                    )
        tests_obj = safe_res.get("tests")
        if isinstance(tests_obj, dict) and tests_obj.get("receipt"):
            lines.append(f"tests: {tests_obj['receipt']}")
        return redact_extended_secrets("\n".join(lines))

    if norm_fmt == "markdown":
        lines = [
            f"## Apprentice `{_md_cell(cmd)}` Report",
            "",
            "| Field | Value |",
            "| :--- | :--- |",
            f"| Status | `{_md_cell(fields['status'])}` (exit `{exit_code}`) |",
            f"| Tier | `{_md_cell(fields['tier'])}` |",
        ]
        if fields["backend_state"]:
            lines.append(f"| Backend | `{_md_cell(fields['backend_state'])}` (`{_md_cell(fields['model_id'] or 'n/a')}`) |")
        if isinstance(fields["elapsed_s"], (int, float)) and not isinstance(fields["elapsed_s"], bool):
            lines.append(f"| Elapsed | `{fields['elapsed_s']:.2f}s` |")
        if "all_passed" in safe_res:
            lines.append(f"| All Passed | `{_md_cell(safe_res['all_passed'])}` |")
        if cmd == "batch" and isinstance(safe_res.get("counts"), dict):
            c = safe_res["counts"]
            lines.append(
                f"| Jobs | `{safe_res.get('jobs_total', 0)}` "
                f"(ok `{c.get('ok', 0)}` · findings `{c.get('findings', 0)}` · "
                f"err `{c.get('error', 0)}` · skipped `{c.get('skipped', 0)}`) |"
            )
        if fields["summary"]:
            lines.extend(["", f"**Summary:** {fields['summary']}"])
        if fields["reason"]:
            lines.extend(["", f"**Detail:** {fields['reason']}"])
        if cmd == "batch" and isinstance(safe_res.get("results"), list) and safe_res["results"]:
            lines.extend(["", "| Job | Cmd | Status | Exit | Elapsed |", "| :--- | :--- | :--- | :---: | :---: |"])
            for jr in safe_res["results"]:
                if isinstance(jr, dict):
                    lines.append(
                        f"| `{_md_cell(jr.get('id', '?'))}` | `{_md_cell(jr.get('cmd', '?'))}` | "
                        f"`{_md_cell(jr.get('status', '?'))}` | `{_md_cell(jr.get('exit_code', '?'))}` | "
                        f"`{_md_cell(jr.get('elapsed_s', 0))}s` |"
                    )
        tests_obj = safe_res.get("tests")
        if isinstance(tests_obj, dict) and tests_obj.get("receipt"):
            lines.extend(["", f"**Tests:** `{_md_cell(tests_obj['receipt'])}`"])
        return redact_extended_secrets("\n".join(lines))

    return json.dumps(safe_res, indent=2, default=lambda o: redact_extended_secrets(str(o)))


def validate_safe_cli_path(
    path_str: str,
    *,
    must_exist: bool = False,
    label: str = "Output",
) -> tuple[Path | None, str | None]:
    """Validate a CLI file path fail-closed against symlinks, forbidden dirs, and device names."""
    if not isinstance(path_str, str) or not path_str.strip():
        return None, f"{label} path must be a non-empty string."
    if _CTRL_CHAR_RE.search(path_str):
        return None, f"{label} path contains forbidden control characters."

    raw = Path(path_str)
    name_stem = raw.name.split(".", 1)[0].strip().lower()
    if not raw.name or raw.name in {".", ".."} or ":" in raw.name or name_stem in _WIN_RESERVED_NAMES:
        return None, f"Refusing unsafe {label.lower()} filename: '{raw.name}'."

    lower_parts = {part.lower() for part in raw.parts}
    bad_dirs = sorted(lower_parts & DEFAULT_FORBIDDEN_DIRS)
    if bad_dirs:
        return None, f"Refusing {label.lower()} path inside forbidden directory segment(s): {', '.join(bad_dirs)}."

    if must_exist and not os.path.lexists(raw):
        return None, f"{label} file does not exist: '{path_str}'."
    if os.path.lexists(raw):
        try:
            lst = os.lstat(raw)
        except OSError as exc:
            return None, f"Cannot stat {label.lower()} path '{path_str}': {exc}"
        if stat.S_ISLNK(lst.st_mode) or is_symlink_or_junction(raw):
            return None, f"Refusing symlink {label.lower()} target: '{path_str}'."
        if stat.S_ISDIR(lst.st_mode):
            return None, f"{label} target is a directory: '{path_str}'."
        if not stat.S_ISREG(lst.st_mode):
            return None, f"Refusing special/non-regular {label.lower()} target (FIFO/device/socket): '{path_str}'."

    parent = raw.parent if str(raw.parent) else Path(".")
    if not os.path.lexists(parent):
        return None, f"{label} parent directory does not exist: '{parent}'."
    if is_symlink_or_junction(parent) and str(parent) not in _SYSTEM_SYMLINK_DIRS:
        return None, f"Refusing symlink {label.lower()} parent directory: '{parent}'."
    if not parent.is_dir():
        return None, f"{label} parent is not a directory: '{parent}'."

    cur = parent
    while True:
        if is_symlink_or_junction(cur) and str(cur) not in _SYSTEM_SYMLINK_DIRS:
            return None, f"Refusing {label.lower()} path with symlink ancestor: '{cur}'."
        if cur.parent == cur:
            break
        cur = cur.parent

    resolved_target = parent.resolve(strict=True) / raw.name
    res_bad = sorted({part.lower() for part in resolved_target.parts} & DEFAULT_FORBIDDEN_DIRS)
    if res_bad:
        return None, f"Refusing resolved {label.lower()} path inside forbidden directory segment(s): {', '.join(res_bad)}."

    return resolved_target, None


def validate_output_path(output_path: str) -> tuple[Path | None, str | None]:
    """Validate `--output` path fail-closed against symlinks, forbidden dirs, and device names."""
    return validate_safe_cli_path(output_path, must_exist=False, label="Output")


def read_cli_text_input(
    path_str: str,
    *,
    max_bytes: int,
    label: str = "Input",
    stdin_text: str | None = None,
) -> tuple[str | None, str | None]:
    """Read bounded UTF-8 text from stdin (`-`) or a validated regular file path."""
    low = label.lower()
    if path_str == "-":
        if stdin_text is not None:
            if len(stdin_text.encode("utf-8")) > max_bytes:
                return None, f"Stdin {low} exceeds {max_bytes} byte cap."
            return stdin_text, None
        raw_bytes = sys.stdin.buffer.read(max_bytes + 1)
        if len(raw_bytes) > max_bytes:
            return None, f"Stdin {low} exceeds {max_bytes} byte cap."
        try:
            return raw_bytes.decode("utf-8-sig"), None
        except UnicodeDecodeError as exc:
            return None, f"Stdin {low} is not valid UTF-8: {exc}"

    resolved, err = validate_safe_cli_path(path_str, must_exist=True, label=label)
    if err or resolved is None:
        return None, err or f"Invalid {low} path."
    open_flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
    fd_in: int | None = None
    try:
        fd_in = os.open(str(resolved), open_flags)
        st_in = os.fstat(fd_in)
        if not stat.S_ISREG(st_in.st_mode):
            return None, f"Refusing special/non-regular {low} target (FIFO/device/socket): '{path_str}'."
        with os.fdopen(fd_in, "rb") as fh:
            fd_in = None
            raw_bytes = fh.read(max_bytes + 1)
        if len(raw_bytes) > max_bytes:
            return None, f"{label} exceeds {max_bytes} byte cap."
        return raw_bytes.decode("utf-8-sig"), None
    except (OSError, UnicodeDecodeError) as exc:
        return None, f"Failed reading {low} '{path_str}': {exc}"
    finally:
        if fd_in is not None:
            try:
                os.close(fd_in)
            except OSError:
                pass


def write_cli_output(output_path: str, content: str) -> tuple[bool, str | None]:
    """Atomically write secret-redacted CLI output to a validated path (0600 on POSIX)."""
    target, err = validate_output_path(output_path)
    if err or target is None:
        return False, err or "Invalid output path."

    safe_content = redact_extended_secrets(content)
    if safe_content and not safe_content.endswith("\n"):
        safe_content += "\n"

    fd: int | None = None
    tmp_path: Path | None = None
    try:
        fd, tmp_name = tempfile.mkstemp(prefix=".apprentice_out_", suffix=".tmp", dir=str(target.parent))
        tmp_path = Path(tmp_name)
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fd = None
            fh.write(safe_content)
            fh.flush()
            os.fsync(fh.fileno())
        # Re-check target immediately before replace (shrinks TOCTOU window).
        if os.path.lexists(target) and (is_symlink_or_junction(target) or target.is_dir()):
            raise OSError(f"Refusing to replace symlink/directory target: {target}")
        for attempt in range(5):
            try:
                os.replace(str(tmp_path), str(target))
                break
            except PermissionError as exc:
                if os.name == "nt" and getattr(exc, "winerror", None) in (5, 32) and attempt < 4:
                    time.sleep(0.02 * (attempt + 1))
                    continue
                raise
        tmp_path = None
        return True, None
    except OSError as exc:
        return False, f"Failed writing output file '{output_path}': {exc}"
    finally:
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
