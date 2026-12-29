"""Headless CLI adapter (`python3 -m apprentice <read|sieve|status|doctor>`)."""

from __future__ import annotations

import argparse
import ast
import json
import os
import sys
from pathlib import Path

from apprentice import __version__
from apprentice.adapters.eval_compat import EvalCompatBridge
from apprentice.core.router import RuntimeState, decide_and_execute
from apprentice.core.safety import ContainmentError, read_safe_text, resolve_contained_path


def _emit(payload: dict[str, object], text: str, as_json: bool) -> None:
    print(json.dumps(payload, indent=2, ensure_ascii=False) if as_json else text)


def _cmd_read(args: argparse.Namespace, runtime: RuntimeState) -> int:
    res = decide_and_execute(
        {
            "action": "read",
            "repo": os.path.abspath(args.repo),
            "paths": args.paths,
            "question": args.question or "",
            "diff": bool(args.diff),
        },
        runtime,
    )
    _emit(res, str(res.get("text") or res.get("error") or ""), args.json)
    return 0 if res.get("ok") else 1


def _cmd_sieve(args: argparse.Namespace, runtime: RuntimeState) -> int:
    raw = sys.stdin.read() if (not args.file or args.file == "-") else Path(args.file).read_text(encoding="utf-8", errors="replace")
    res = decide_and_execute({"action": "sieve", "text": raw}, runtime)
    _emit(res, str(res.get("text") or ""), args.json)
    return 0 if res.get("ok") else 1


def _cmd_status(args: argparse.Namespace, runtime: RuntimeState) -> int:
    res = decide_and_execute({"action": "status"}, runtime)
    sc = res.get("sidecar") or {}
    summary = (
        f"apprentice {__version__} | gpu_gate={res.get('gpu_gate')} | "
        f"sidecar={'ready:' + str(sc.get('model')) if sc.get('available') else sc.get('reason')}"
    )
    _emit(res, summary, args.json)
    return 0


def _cmd_doctor(args: argparse.Namespace, runtime: RuntimeState) -> int:
    cwd = Path(os.getcwd()).resolve()
    containment_ok = False
    try:
        resolve_contained_path(cwd, "../.env")
    except ContainmentError:
        containment_ok = True
    status = decide_and_execute({"action": "status"}, runtime)
    report = {
        "ok": sys.version_info >= (3, 10) and containment_ok,
        "version": __version__,
        "python": sys.version.split()[0],
        "stdlib_only": True,
        "containment_guard": containment_ok,
        "status": status,
    }
    summary = (
        f"doctor ok={report['ok']} py={report['python']} "
        f"containment={report['containment_guard']} gpu_gate={status.get('gpu_gate')}"
    )
    _emit(report, summary, args.json)
    return 0 if report["ok"] else 1


def _cmd_review(args: argparse.Namespace, runtime: RuntimeState) -> int:
    if (args.gpu_policy or "").lower() in ("off", "0gpu", "false"):
        runtime.gpu_gate = "off"
    repo = Path(os.path.abspath(args.repo))
    issues: list[str] = []
    for raw_f in (args.file or []):
        try:
            resolved, text, secrets_n = read_safe_text(repo, raw_f)
        except ContainmentError as exc:
            issues.append(f"{raw_f}: {exc}")
            continue
        except (FileNotFoundError, ValueError, OSError):
            continue
        if secrets_n > 0:
            issues.append(f"{raw_f}: detected {secrets_n} raw secret pattern(s)")
        if resolved.suffix == ".py":
            try:
                ast.parse(text, filename=str(resolved))
            except SyntaxError as exc:
                issues.append(f"{raw_f}:{exc.lineno}: SyntaxError: {exc.msg}")
        elif resolved.suffix == ".json":
            try:
                json.loads(text)
            except json.JSONDecodeError as exc:
                issues.append(f"{raw_f}:{exc.lineno}: JSONDecodeError: {exc.msg}")

    if args.focus:
        compat = EvalCompatBridge(runtime)
        try:
            rev = compat.handle_review(
                {"repo": str(repo), "focus": args.focus, "files": args.file or [], "include_git_diff": not args.no_git_diff}
            )
            if not rev.get("ok"):
                issues.append(str(rev.get("text") or "review failed"))
        finally:
            compat.shutdown()

    ok = len(issues) == 0
    payload = {"ok": ok, "files_checked": len(args.file or []), "issues": issues}
    as_json = bool(args.json or args.format == "json")
    if as_json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        print(f"review ok={ok} files={payload['files_checked']} issues={len(issues)}")
        for item in issues:
            print(f"  - {item}")
    return 0 if (ok or not args.strict_exit) else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="apprentice",
        description="Apprentice v2 clean-sheet CLI (also supports `mcp` and `worker` modes)",
    )
    parser.add_argument("--version", "-V", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command")

    p_read = sub.add_parser("read", help="Batch-read files or git diff through single router")
    p_read.add_argument("paths", nargs="*", help="Workspace paths or globs")
    p_read.add_argument("--repo", default=os.getcwd(), help="Workspace root directory")
    p_read.add_argument("--question", "-q", default="", help="Focused extraction question")
    p_read.add_argument("--diff", action="store_true", help="Include git diff")
    p_read.add_argument("--json", action="store_true", help="Emit structured JSON response")

    p_sieve = sub.add_parser("sieve", help="Deterministic log/stream sieve")
    p_sieve.add_argument("file", nargs="?", default="-", help="Input file or '-' for stdin")
    p_sieve.add_argument("--json", action="store_true", help="Emit structured JSON response")

    p_status = sub.add_parser("status", help="Show runtime and sidecar status")
    p_status.add_argument("--json", action="store_true")

    p_doc = sub.add_parser("doctor", help="Run self-diagnostics")
    p_doc.add_argument("--json", action="store_true")

    p_rev = sub.add_parser("review", help="Deterministic 0-GPU static/diff review")
    p_rev.add_argument("--repo", default=os.getcwd())
    p_rev.add_argument("--file", action="append", default=[])
    p_rev.add_argument("--focus", default="")
    p_rev.add_argument("--no-git-diff", action="store_true")
    p_rev.add_argument("--gpu-policy", default="auto")
    p_rev.add_argument("--format", choices=("summary", "json"), default="summary")
    p_rev.add_argument("--strict-exit", action="store_true")
    p_rev.add_argument("--json", action="store_true")

    args = parser.parse_args(argv)
    runtime = RuntimeState()
    if args.command == "read":
        return _cmd_read(args, runtime)
    if args.command == "sieve":
        return _cmd_sieve(args, runtime)
    if args.command == "doctor":
        return _cmd_doctor(args, runtime)
    if args.command == "review":
        return _cmd_review(args, runtime)
    return _cmd_status(args, runtime)
