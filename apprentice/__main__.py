"""CLI entrypoint for Apprentice (`python3 -m apprentice <command>`)."""
from __future__ import annotations

import sys


def run_hook_cli() -> int:
    """Fast-path hook CLI entrypoint (avoids importing core/mcp_stdio/argparse)."""
    from .hook import run_hook_cli as _run_hook_cli

    return _run_hook_cli()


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

    p = argparse.ArgumentParser(
        prog="apprentice",
        description=f"Apprentice r{__version__} — Portable Local Engineering Sidecar",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("mcp", help="Run pure-stdlib JSON-RPC 2.0 MCP stdio server.")
    sub.add_parser("hook", help="Run portable host-agnostic lifecycle hook handler (reads stdin JSON).")

    from .cli_headless import OUTPUT_FORMATS

    def _add_output_flags(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--format", dest="output_format", default="json", choices=list(OUTPUT_FORMATS))
        sp.add_argument("--output", default=None, help="Atomically write secret-redacted output to a file path.")
        sp.add_argument("--quiet", action="store_true", help="Suppress stdout output (useful with --output or exit-code checks).")
        sp.add_argument("--strict-exit", action="store_true", help="Enforce deterministic 0/1/2 headless exit codes.")

    p_on = sub.add_parser("on", help="Engage Apprentice for a session ID and return active tier contract.")
    p_on.add_argument("--session-id", default=None)
    p_on.add_argument("--confirm", action="store_true", help="Mark explicit user override (e.g. fast model).")
    p_on.add_argument("--api-url", default=None)
    _add_output_flags(p_on)

    p_0g = sub.add_parser("0gpu", help="Pause local GPU for a session ID while keeping 0-GPU tools active.")
    p_0g.add_argument("--session-id", default=None)
    _add_output_flags(p_0g)

    p_off = sub.add_parser("off", help="Disengage Apprentice for a session ID.")
    p_off.add_argument("--session-id", default=None)
    _add_output_flags(p_off)

    p_st = sub.add_parser("status", help="Show active profile, registered validators, and goal metrics.")
    p_st.add_argument("--api-url", default=None)
    p_st.add_argument("--check", action="store_true", help="Readiness check mode (exit 0 when ready, 2 when unavailable).")
    p_st.add_argument("--require-gpu", action="store_true", help="With status/--check, require ONLINE_READY non-degraded local GPU.")
    _add_output_flags(p_st)

    p_cal = sub.add_parser("calibrate", help="Run 2-phase salted micro-probe to calibrate live decode, prefill, and bpt.")
    p_cal.add_argument("--api-url", default=None)
    _add_output_flags(p_cal)

    p_lc = sub.add_parser("lifecycle", help="Run user-confirmed backend lifecycle command (start|load|unload|stop).")
    p_lc.add_argument("action", choices=["start", "load", "unload", "stop"])
    p_lc.add_argument("--profile", default="")
    p_lc.add_argument("--confirm", action="store_true", help="Required explicit user confirmation.")
    p_lc.add_argument("--api-url", default=None)
    _add_output_flags(p_lc)

    p_rd = sub.add_parser("read", help="Read files via 0-GPU extract/outline/sieve/slice or grounded local GPU auto/answer.")
    p_rd.add_argument("--task", default="")
    p_rd.add_argument("--mode", default=None, choices=["outline", "extract", "sieve", "slice", "auto", "answer", "map"])
    p_rd.add_argument("--file", dest="files", action="append", default=[])
    p_rd.add_argument("--repo", default=None)
    p_rd.add_argument("--include-git-diff", action="store_true")
    p_rd.add_argument("--deep", action="store_true")
    p_rd.add_argument("--gpu-policy", default="auto", choices=["auto", "require", "off"])
    p_rd.add_argument("--api-url", default=None)
    _add_output_flags(p_rd)

    p_dr = sub.add_parser("draft", help="Draft isolated scratch code/artifact with syntax + smoke check.")
    p_dr.add_argument("--target-file", required=True)
    p_dr.add_argument("--prompt", required=True)
    p_dr.add_argument("--context-file", dest="context_files", action="append", default=[])
    p_dr.add_argument("--repo", default=None)
    p_dr.add_argument("--staging-dir", default=None)
    p_dr.add_argument("--smoke-cmd", default=None)
    p_dr.add_argument("--gpu-policy", default="auto", choices=["auto", "require", "off"])
    p_dr.add_argument("--api-url", default=None)
    _add_output_flags(p_dr)

    p_rv = sub.add_parser("review", help="Run CPU checks, distilled unittest/pytest (focus='tests'), or user validators.")
    p_rv.add_argument("--repo", required=True)
    p_rv.add_argument("--file", dest="files", action="append", default=[])
    p_rv.add_argument("--no-git-diff", action="store_true")
    p_rv.add_argument("--focus", default="")
    p_rv.add_argument("--deep", action="store_true")
    p_rv.add_argument("--gpu-policy", default="auto", choices=["auto", "require", "off"])
    p_rv.add_argument("--api-url", default=None)
    _add_output_flags(p_rv)

    p_bt = sub.add_parser("batch", help="Run a declarative JSON/JSONL manifest of read-only jobs with bounded concurrency.")
    p_bt.add_argument("--manifest", required=True, help="Path to JSON/JSONL manifest file, or '-' for stdin.")
    p_bt.add_argument("--repo", default=None, help="Default repository path for jobs that omit 'repo'.")
    p_bt.add_argument("--gpu-policy", default="auto", choices=["auto", "require", "off"])
    p_bt.add_argument("--max-workers", default="auto", help="Bounded worker count ('auto' or 1..8).")
    p_bt.add_argument("--fail-fast", action="store_true", help="Run sequentially and stop on first non-zero job.")
    p_bt.add_argument("--api-url", default=None)
    _add_output_flags(p_bt)

    p_dg = sub.add_parser("digest", help="Safely digest an untrusted stdin/file payload via 0-GPU or local loopback LLM.")
    p_dg.add_argument("--task", required=True, help="Concise instruction describing how to classify or summarize the payload.")
    p_dg.add_argument("--input", dest="input_path", default="-", help="Input file path or '-' for stdin (<= 128 KiB).")
    p_dg.add_argument("--gpu-policy", default="auto", choices=["auto", "require", "off"])
    p_dg.add_argument("--max-tokens", type=int, default=600)
    p_dg.add_argument("--timeout", type=float, default=60.0)
    p_dg.add_argument("--api-url", default=None)
    _add_output_flags(p_dg)

    p_cmp = sub.add_parser("compare-models", help="Validate local setup and run or compare lightweight local-model micro-probes.")
    p_cmp.add_argument("--probe", action="store_true", help="Run deterministic 0-GPU + optional local-GPU setup/model micro-probe (default).")
    p_cmp.add_argument("--compare", nargs=2, metavar=("RUN_A", "RUN_B"), default=None, help="Compare two saved local-model probe JSON reports side-by-side.")
    p_cmp.add_argument("--out", default=None, help="Atomically save probe JSON (with --probe) or comparison output (with --compare) to a file.")
    p_cmp.add_argument("--label", default="", help="Optional custom label for the probe run.")
    p_cmp.add_argument("--label-a", default=None, help="Optional display label override for Model A in --compare.")
    p_cmp.add_argument("--label-b", default=None, help="Optional display label override for Model B in --compare.")
    p_cmp.add_argument("--no-calibrate", action="store_true", help="Skip 2-phase prefill/decode calibration during --probe.")
    p_cmp.add_argument("--allow-broken", action="store_true", help="Explicit user override: allow --probe to return status=ok even when known-broken blockers fail (records overridden_by_user=true).")
    p_cmp.add_argument("--embed-url", default=None, help="Optional loopback /v1/embeddings endpoint URL (e.g. Nomic) for optional embeddings & co-resident VRAM probe.")
    p_cmp.add_argument("--embed-model", default=None, help="Optional model ID override for --embed-url probe.")
    p_cmp.add_argument("--gpu-policy", default="auto", choices=["auto", "require", "off"])
    p_cmp.add_argument("--api-url", default=None)
    p_cmp.add_argument("--format", dest="output_format", default="json", choices=["json", "text", "summary", "markdown"])
    p_cmp.add_argument("--output", default=None, help="Atomically write rendered secret-redacted output to a file path.")
    p_cmp.add_argument("--quiet", action="store_true", help="Suppress stdout output (useful with --out/--output or exit-code checks).")
    p_cmp.add_argument("--strict-exit", action="store_true", help="Enforce deterministic 0/1/2 headless exit codes.")

    return p


_DRAFT_KNOWN_FLAGS = frozenset({
    "--target-file", "--prompt", "--context-file", "--repo", "--staging-dir",
    "--api-url", "--gpu-policy", "--format", "--output", "--quiet", "--strict-exit", "-h", "--help",
})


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

    from .cli_headless import (
        EXIT_ERROR,
        EXIT_OK,
        classify_exit_code,
        format_cli_output,
        resolve_gpu_policy,
        should_use_strict_exit,
        write_cli_output,
    )

    res: dict[str, object] = {"status": "error", "reason": "unhandled"}
    try:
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
            gpu_ok, pol_err = resolve_gpu_policy(args.gpu_policy, api_url=args.api_url)
            if pol_err is not None:
                res = pol_err
            else:
                default_m = args.mode if args.mode else "auto"
                res = run_read(
                    task=args.task,
                    mode=default_m,
                    files=args.files,
                    repo=args.repo,
                    include_git_diff=args.include_git_diff,
                    deep=args.deep,
                    async_job=False,
                    api_url=args.api_url,
                    gpu_allowed=gpu_ok,
                )
        elif args.cmd == "draft":
            gpu_ok, pol_err = resolve_gpu_policy(args.gpu_policy, api_url=args.api_url)
            if pol_err is not None:
                res = pol_err
            else:
                res = run_draft(
                    target_file=args.target_file,
                    prompt=args.prompt,
                    context_files=args.context_files,
                    repo=args.repo,
                    staging_dir=args.staging_dir,
                    smoke_cmd=args.smoke_cmd,
                    async_job=False,
                    api_url=args.api_url,
                    gpu_allowed=gpu_ok,
                )
        elif args.cmd == "review":
            gpu_ok, pol_err = resolve_gpu_policy(args.gpu_policy, api_url=args.api_url)
            if pol_err is not None:
                res = pol_err
            else:
                res = run_review(
                    repo=args.repo,
                    files=args.files,
                    include_git_diff=not args.no_git_diff,
                    focus=args.focus,
                    deep=args.deep,
                    async_job=False,
                    api_url=args.api_url,
                    gpu_allowed=gpu_ok,
                )
        elif args.cmd == "batch":
            from .cli_headless import run_batch

            res = run_batch(
                manifest_path=args.manifest,
                gpu_policy=args.gpu_policy,
                max_workers=args.max_workers,
                fail_fast=args.fail_fast,
                default_repo=args.repo,
                api_url=args.api_url,
            )
        elif args.cmd == "digest":
            from .cli_headless import run_digest

            res = run_digest(
                task=args.task,
                input_path=args.input_path,
                gpu_policy=args.gpu_policy,
                max_tokens=args.max_tokens,
                timeout_s=args.timeout,
                api_url=args.api_url,
            )
        elif args.cmd == "compare-models":
            from pathlib import Path
            from .setup_compare import compare_probe_files, run_setup_probe

            if args.probe and args.compare:
                res = {"status": "error", "reason": "Use either --probe or --compare, not both."}
            elif args.compare:
                src_paths = {Path(p).resolve(strict=False) for p in args.compare}
                dest_cand = args.output or args.out
                if dest_cand and Path(dest_cand).resolve(strict=False) in src_paths:
                    res = {"status": "error", "reason": "Refusing to overwrite input probe report with comparison output."}
                else:
                    res = compare_probe_files(
                        args.compare[0],
                        args.compare[1],
                        label_a=args.label_a,
                        label_b=args.label_b,
                    )
            else:
                res = run_setup_probe(
                    api_url=args.api_url,
                    gpu_policy=args.gpu_policy,
                    calibrate=not args.no_calibrate,
                    allow_broken=bool(args.allow_broken),
                    label=args.label,
                    out_path=args.out,
                    embed_url=args.embed_url,
                    embed_model=args.embed_model,
                )
        else:
            raise ValueError(f"Unsupported command: {args.cmd}")
    except (ValueError, OSError) as exc:
        res = {"status": "error", "reason": str(exc)}

    strict_rc = classify_exit_code(
        args.cmd,
        res,
        check_mode=bool(getattr(args, "check", False)),
        require_gpu=bool(getattr(args, "require_gpu", False)),
    )
    out_fmt = str(getattr(args, "output_format", "json") or "json").strip().lower()
    if args.cmd == "compare-models" and out_fmt in {"text", "markdown", "summary"}:
        from .safety import redact_extended_secrets
        from .setup_compare import format_setup_compare_text

        rendered = redact_extended_secrets(format_setup_compare_text(res))
    else:
        rendered = format_cli_output(args.cmd, res, fmt=out_fmt, exit_code=strict_rc)

    # For `--probe --out`, run_setup_probe() already saved canonical probe JSON;
    # for `--compare --out`, write the comparison output only when comparison succeeded.
    output_dest = getattr(args, "output", None)
    if (
        args.cmd == "compare-models"
        and getattr(args, "compare", None)
        and getattr(args, "out", None)
        and not output_dest
        and res.get("status") == "ok"
    ):
        output_dest = args.out
    if args.cmd == "compare-models" and getattr(args, "compare", None) and res.get("status") != "ok":
        output_dest = None
    if output_dest:
        wrote_ok, write_err = write_cli_output(output_dest, rendered)
        if not wrote_ok:
            sys.stderr.write(f"apprentice: {write_err}\n")
            return EXIT_ERROR

    if not getattr(args, "quiet", False):
        print(rendered)
    return strict_rc if should_use_strict_exit(args) else EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
