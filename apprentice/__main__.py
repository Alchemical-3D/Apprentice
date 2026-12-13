"""CLI entrypoint for Apprentice (`python3 -m apprentice <command>`)."""
from __future__ import annotations

import sys


def run_hook_cli() -> int:
    """Fast-path hook CLI entrypoint (avoids importing core/mcp_stdio/argparse)."""
    from .hook_fastpath import run_hook_cli_fast

    return run_hook_cli_fast()


def serve_stdio() -> int:
    from .mcp_stdio import serve_stdio as _serve_stdio

    return _serve_stdio()


def run_runtime(*args: object, **kwargs: object) -> dict[str, object]:
    from .core import run_runtime as _run_runtime

    return _run_runtime(*args, **kwargs)  # type: ignore[arg-type]


def run_read(*args: object, **kwargs: object) -> dict[str, object]:
    from .core import run_read as _run_read

    return _run_read(*args, **kwargs)  # type: ignore[arg-type]


def run_draft(*args: object, **kwargs: object) -> dict[str, object]:
    from .core import run_draft as _run_draft

    return _run_draft(*args, **kwargs)  # type: ignore[arg-type]


def run_review(*args: object, **kwargs: object) -> dict[str, object]:
    from .core import run_review as _run_review

    return _run_review(*args, **kwargs)  # type: ignore[arg-type]


def build_parser() -> argparse.ArgumentParser:
    import argparse
    from . import __version__
    from .capabilities import get_active_wave

    p = argparse.ArgumentParser(
        prog="apprentice",
        description=f"Apprentice r{__version__} (Wave {get_active_wave()}) — Portable Local Engineering Sidecar",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("mcp", help="Run pure-stdlib JSON-RPC 2.0 MCP stdio server.")
    sub.add_parser("hook", help="Run portable Antigravity/Claude Code lifecycle hook handler (reads stdin JSON).")

    p_on = sub.add_parser("on", help="Engage Apprentice for a session ID and return active wave contract.")
    p_on.add_argument("--session-id", default=None)
    p_on.add_argument("--confirm", action="store_true", help="Mark explicit user override (e.g. fast model).")
    p_on.add_argument("--api-url", default=None)

    p_0g = sub.add_parser("0gpu", help="Pause local GPU for a session ID while keeping 0-GPU tools active.")
    p_0g.add_argument("--session-id", default=None)

    p_off = sub.add_parser("off", help="Disengage Apprentice for a session ID.")
    p_off.add_argument("--session-id", default=None)

    p_st = sub.add_parser("status", help="Show active wave, registered validators, and goal metrics.")
    p_st.add_argument("--api-url", default=None)

    p_cal = sub.add_parser("calibrate", help="Run 2-phase salted micro-probe to calibrate live decode, prefill, and bpt (Wave 1+).")
    p_cal.add_argument("--api-url", default=None)

    p_lc = sub.add_parser("lifecycle", help="Run user-confirmed backend lifecycle command (start|load|unload|stop; Wave 2+).")
    p_lc.add_argument("action", choices=["start", "load", "unload", "stop"])
    p_lc.add_argument("--profile", default="")
    p_lc.add_argument("--confirm", action="store_true", help="Required explicit user confirmation.")
    p_lc.add_argument("--api-url", default=None)

    p_rd = sub.add_parser("read", help="Read files via 0-GPU extract/outline/sieve/slice (Wave 0) or 1-file grounded auto/answer (Wave 1+).")
    p_rd.add_argument("--task", default="")
    p_rd.add_argument("--mode", default=None, choices=["outline", "extract", "sieve", "slice", "auto", "answer", "map"])
    p_rd.add_argument("--file", dest="files", action="append", default=[])
    p_rd.add_argument("--repo", default=None)
    p_rd.add_argument("--include-git-diff", action="store_true")
    p_rd.add_argument("--deep", action="store_true")
    p_rd.add_argument("--api-url", default=None)

    p_dr = sub.add_parser("draft", help="Draft isolated scratch code/artifact with syntax + smoke check (Wave 3B+).")
    p_dr.add_argument("--target-file", required=True)
    p_dr.add_argument("--prompt", required=True)
    p_dr.add_argument("--context-file", dest="context_files", action="append", default=[])
    p_dr.add_argument("--repo", default=None)
    p_dr.add_argument("--staging-dir", default=None)
    p_dr.add_argument("--smoke-cmd", default=None)
    p_dr.add_argument("--api-url", default=None)

    p_rv = sub.add_parser("review", help="Run CPU checks, distilled unittest/pytest (focus='tests'), or user validators.")
    p_rv.add_argument("--repo", required=True)
    p_rv.add_argument("--file", dest="files", action="append", default=[])
    p_rv.add_argument("--no-git-diff", action="store_true")
    p_rv.add_argument("--focus", default="")
    p_rv.add_argument("--deep", action="store_true")
    p_rv.add_argument("--api-url", default=None)

    return p


_DRAFT_KNOWN_FLAGS = frozenset(
    {"--target-file", "--prompt", "--context-file", "--repo", "--staging-dir", "--api-url", "-h", "--help"}
)


def _normalize_argv(argv: list[str]) -> list[str]:
    """Bind flag-like values after `--smoke-cmd` (e.g. `--smoke-cmd --self-test`) cleanly for argparse."""
    out: list[str] = []
    i = 0
    while i < len(argv):
        if (
            argv[i] == "--smoke-cmd"
            and (i + 1) < len(argv)
            and argv[i + 1].startswith("-")
            and argv[i + 1] not in _DRAFT_KNOWN_FLAGS
        ):
            out.append(f"--smoke-cmd={argv[i + 1]}")
            i += 2
            continue
        out.append(argv[i])
        i += 1
    return out


def main(argv: list[str] | None = None) -> int:
    raw_argv = sys.argv[1:] if argv is None else list(argv)
    if raw_argv == ["hook"]:
        return run_hook_cli()

    args = build_parser().parse_args(_normalize_argv(raw_argv))
    if args.cmd == "mcp":
        return serve_stdio()
    if args.cmd == "hook":
        return run_hook_cli()

    import json
    from .capabilities import is_wave_enabled

    if args.cmd == "on":
        res = run_runtime(action="on", user_confirmed=args.confirm, api_url=args.api_url, session_id=args.session_id)
    elif args.cmd == "0gpu":
        res = run_runtime(action="0gpu", session_id=args.session_id)
    elif args.cmd == "off":
        res = run_runtime(action="off", session_id=args.session_id)
    elif args.cmd == "status":
        res = run_runtime(action="status", api_url=args.api_url)
    elif args.cmd == "calibrate":
        res = run_runtime(action="calibrate", api_url=args.api_url)
    elif args.cmd == "lifecycle":
        res = run_runtime(action=args.action, profile_name=args.profile, user_confirmed=args.confirm, api_url=args.api_url)
    elif args.cmd == "read":
        default_m = args.mode if args.mode else ("auto" if is_wave_enabled("1") else "extract")
        res = run_read(
            task=args.task,
            mode=default_m,
            files=args.files,
            repo=args.repo,
            include_git_diff=args.include_git_diff,
            deep=args.deep,
            async_job=False,
            api_url=args.api_url,
        )
    elif args.cmd == "draft":
        res = run_draft(
            target_file=args.target_file,
            prompt=args.prompt,
            context_files=args.context_files,
            repo=args.repo,
            staging_dir=args.staging_dir,
            smoke_cmd=args.smoke_cmd,
            async_job=False,
            api_url=args.api_url,
        )
    elif args.cmd == "review":
        res = run_review(
            repo=args.repo,
            files=args.files,
            include_git_diff=not args.no_git_diff,
            focus=args.focus,
            deep=args.deep,
            async_job=False,
            api_url=args.api_url,
        )
    else:
        raise ValueError(f"Unsupported command: {args.cmd}")

    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
