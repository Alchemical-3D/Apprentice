"""Module entrypoint: `python3 -m apprentice <mcp|worker|read|sieve|status|doctor>`."""

from __future__ import annotations

import sys


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    cmd = args[0] if args else "status"
    if cmd == "mcp":
        from apprentice.adapters.mcp import run_stdio_server

        return run_stdio_server()
    if cmd == "worker":
        from apprentice.core.worker import run_worker_loop

        return run_worker_loop()
    if cmd == "hook":
        return 0  # Graceful no-op for legacy v1 Antigravity/Claude hook configs
    from apprentice.adapters.cli import main as cli_main

    return cli_main(args)


if __name__ == "__main__":
    raise SystemExit(main())
