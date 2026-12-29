# Apprentice v2

**Priority Order:** `Portability > Efficiency > Speed`

Apprentice v2 is a clean-sheet efficiency and speed sidecar for coding agents. It runs on pure Python `>=3.10` with zero third-party dependencies (`pyproject.toml#L7-L11`), keeping installation predictable across Linux, macOS, and Windows. The primary target is Pi, backed by thin MCP stdio and headless CLI adapters that share the exact same routing core.

Most context-saving tools fail in one of two ways. Either they bloat Turn 1 with huge tool schemas that tax every short request, or they aggressively trim dense code and specifications until the primary model wastes extra turns re-reading files. Because output and reasoning tokens cost several times more than cached input reads, triggering even one extra verification turn erases input savings fast. Apprentice v2 takes a different approach by staying almost invisible on clean reads and stepping in only when payload signals justify intervention.

> [!NOTE]
>
> Apprentice owns efficiency and speed. It does not replace verification or data-governance tools, and it never weakens secret redaction, path containment, or verbatim line-anchored citations.

## Architecture ("Lens + Scalpel")

The entire production footprint stays under strict automated CI ratchets (`scripts/check_metrics_drift.py#L13-L16`): at most `2,200` production LOC, `900` AST branches, `1` custom Pi tool, and `120` estimated Turn-1 tokens. Benchmarked Golden Standard v2 measurements recorded `2,081` LOC and `614` AST branches (`REGRESSION_RADAR.md#L55-L55`), compared against `19,702` LOC and `8,514` AST branches in the archived v1 baseline (`REGRESSION_RADAR.md#L94-L94`).

- **Single Authoritative Router (`apprentice/core/router.py#L326-L390`):** Every Pi, MCP, and CLI call passes through `decide_and_execute`. Client wrappers do not run competing routing heuristics, so one auditable telemetry record explains every decision.
- **Pi-First Client (`clients/pi/index.ts#L257-L311`):** A lightweight `tool_call` containment guard blocks sensitive files before they hit disk reads, while a `tool_result` lens applies deterministic CPU log sieving on repetitive command output and leaves clean native `read` results untouched for safe edits. For multi-file bundles and diffs, Pi exposes one compact `apprentice_read` tool (`clients/pi/index.ts#L302-L311`).
- **Dynamic Host-Speed GPU Breakeven (`apprentice/core/signals.py#L176-L209`):** Local GPU synthesis only activates when a user question is present and estimated sidecar time beats the primary model's saved prefill and turn latency (`margin = 0.90` on local primaries and `0.70` on cloud primaries). Cloud primaries require at least `7,500` input tokens before invoking a local GPU, while local primaries require at least `3,200` input tokens so smaller bundles stay on instant lossless passthrough. Any GPU response that fails to shrink raw wire bytes falls back cleanly to deterministic 0-GPU handling.
- **Single-Flight Sidecar with Verbatim Grounding (`apprentice/core/gpu.py#L39-L70`, `apprentice/core/gpu.py#L232-L330`):** A `threading.Semaphore(1)` slot prevents VRAM thrashing, output budgets scale dynamically from `600` to `2400` tokens (`compute_gpu_max_tokens`), health probes time out at `0.15` seconds with a `30.0` second TTL, and `verify_and_hydrate_citations` checks every cited `path#Lstart-Lend` against disk before returning hydrated excerpts (`anchored_pct` = `100.0`). If verification fails or the sidecar is offline, the router falls back cleanly to deterministic 0-GPU extraction.
- **Immutable Safety Floor (`apprentice/core/safety.py#L9-L47`):** Path traversal escapes, embedded null bytes, sensitive credential files (`SENSITIVE_BASENAMES`, `SENSITIVE_SUFFIXES`, `SENSITIVE_GLOB_RE`, `SENSITIVE_DIR_PARTS`), and inline API keys or private keys (`_SECRET_PATTERNS`) are blocked or redacted across file reads, git diffs, log sieves, and sidecar responses.

## Quick Start

Install the package in editable mode or run directly from the repository root with any Python `>=3.10` interpreter (`pyproject.toml#L10-L15`).

```bash
# Run headless diagnostics without installing extra packages
python3 -m apprentice doctor
python3 -m apprentice status --json
```

### Pi Extension Installation

The installer writes an explicit `.apprentice-managed.json` ownership sentinel tagged `apprentice-v2` (`scripts/install.py#L15-L16`). If a target directory already exists without Apprentice ownership, the script fails closed instead of overwriting or deleting unmanaged user files (`scripts/install.py#L19-L20`).

```bash
# Preview ownership checks without writing to disk
python3 scripts/install.py --dry-run

# Install by copy (default) or symlink into your Pi extension directory
python3 scripts/install.py --mode copy
python3 scripts/install.py --mode symlink --target-dir /path/to/pi/extensions/apprentice

# Cleanly remove an Apprentice-owned installation
python3 scripts/install.py --uninstall
```

### Headless CLI and MCP Server

Use `python3 -m apprentice` to run the headless CLI, launch the persistent Pi worker, or start the MCP stdio server (`apprentice/__main__.py#L10-L18`, `apprentice/adapters/cli.py#L132-L157`).

| Command | Entrypoint / Surface | What It Does |
| :--- | :--- | :--- |
| `python3 -m apprentice read <paths...> -q "..."` | CLI (`apprentice/adapters/cli.py#L132-L137`) | Batch-read files or `--diff` through `decide_and_execute` with optional `--json` output. |
| `python3 -m apprentice sieve [file \| -]` | CLI (`apprentice/adapters/cli.py#L139-L141`) | Fold repetitive log and test output deterministically on CPU while preserving errors. |
| `python3 -m apprentice review --repo <dir>` | CLI (`apprentice/adapters/cli.py#L149-L157`) | Run deterministic 0-GPU static, syntax, and secret checks (`--format summary` or `json`). |
| `python3 -m apprentice status` / `doctor` | CLI (`apprentice/adapters/cli.py#L143-L147`) | Inspect GPU gate state, sidecar probe status, and containment guard health. |
| `python3 -m apprentice mcp` | MCP stdio (`apprentice/adapters/mcp.py#L14-L44`) | Expose `apprentice_read`, `apprentice_sieve`, and `apprentice_status` over JSON-RPC 2.0. |
| `python3 -m apprentice worker` | Pi worker (`apprentice/__main__.py#L14-L16`) | Run the persistent newline-delimited JSON worker consumed by `clients/pi/index.ts`. |

## Configuration

All runtime switches work through standard environment variables, so you don't need machine-specific config files checked into a repository.

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `APPRENTICE_GPU_GATE` | `auto` (`apprentice/core/router.py#L19-L24`) | Set to `off`, `0`, `0gpu`, `false`, or `disabled` to force strict 0-GPU execution. |
| `APPRENTICE_SIDECAR_URL` | Loopback probe (`apprentice/core/gpu.py#L21-L25`, `apprentice/core/gpu.py#L54-L59`) | Explicit `http` or `https` OpenAI-compatible sidecar URL. When unset, probes `http://127.0.0.1:8080/v1`, `http://127.0.0.1:1234/v1`, and `http://127.0.0.1:11434/v1`. |
| `APPRENTICE_SIDECAR_MODEL` | Auto-selected (`apprentice/core/gpu.py#L69-L69`) | Pin a specific model ID on your OpenAI-compatible sidecar server. |
| `APPRENTICE_PYTHON` | `python3` / `python` (`clients/pi/index.ts#L44-L44`) | Override the Python executable launched by the Pi extension worker. |
| `APPRENTICE_REPO_ROOT` | Auto-resolved (`clients/pi/index.ts#L118-L119`) | Override the repository root passed into `PYTHONPATH` by the Pi client. |

## Measured Benchmark Performance

All comparisons come from the sealed `GOLDEN STANDARD v2` evaluation harness (`REGRESSION_RADAR.md#L1-L1`, `REGRESSION_RADAR.md#L55-L58`, `REGRESSION_RADAR.md#L92-L95`, `REGRESSION_RADAR.md#L128-L131`), spanning six workload archetypes where a win on bulk logs never masks a slide on dense exhaustive prose or Do-No-Harm controls. Weighted quota tokens (`WTok5x`) charge output and reasoning tokens at `5x` uncached input weight so hidden reasoning bloat cannot masquerade as savings.

| Evaluation Suite | Arm | Pass / Grounding Drops | Total `WTok5x` (vs Vanilla) | Wall `p50` / `p95` | Turn-1 Overhead |
| :--- | :--- | :---: | :--- | :---: | :---: |
| Blind Holdout (`N=3`, local) | `vanilla` (`REGRESSION_RADAR.md#L131-L131`) | `100.0%` / `0` | `113,291` (`0.0%`) | `19.9s` / `37.1s` | `0` tok |
| Blind Holdout (`N=3`, local) | `challenger_v2_0gpu` (`REGRESSION_RADAR.md#L128-L128`) | `100.0%` / `0` | `73,335` (`-35.3%`) | `16.7s` / `32.6s` | `+114` tok |
| Blind Holdout (`N=3`, local) | `challenger_v2_gpu` (`REGRESSION_RADAR.md#L130-L130`) | `100.0%` / `0` | `81,853` (`-27.8%`) | `19.9s` / `33.6s` | `+112` tok |
| Blind Holdout (`N=3`, local) | `challenger_v2_full_stack` (`REGRESSION_RADAR.md#L129-L129`) | `100.0%` / `0` | `86,476` (`-23.7%`) | `21.3s` / `36.5s` | `+580` tok |
| Visible Dev (`N=3`, local) | `challenger_v2_0gpu` (`REGRESSION_RADAR.md#L55-L55`) | `100.0%` / `0` | `77,363` (`-30.8%`) | `21.5s` / `28.0s` | `+114` tok |
| Visible Dev (`N=3`, local) | `challenger_v2_gpu` (`REGRESSION_RADAR.md#L57-L57`) | `100.0%` / `0` | `79,303` (`-29.1%`) | `19.8s` / `32.0s` | `+112` tok |
| Cloud Cross-Model (`N=1`) | `vanilla` (`REGRESSION_RADAR.md#L95-L95`) | `100.0%` / `0` | `93,413` (`0.0%`) | `35.4s` / `41.8s` | `0` tok |
| Cloud Cross-Model (`N=1`) | `champion_v1_0gpu` (`REGRESSION_RADAR.md#L94-L94`) | `100.0%` / `0` | `70,166` (`-24.9%`) | `40.1s` / `49.0s` | `+436` tok |
| Cloud Cross-Model (`N=1`) | `challenger_v2_0gpu` (`REGRESSION_RADAR.md#L92-L92`) | `100.0%` / `0` | `54,637` (`-41.5%`) | `32.6s` / `57.6s` | `+56` tok |
| Cloud Cross-Model (`N=1`) | `challenger_v2_gpu` (`REGRESSION_RADAR.md#L93-L93`) | `100.0%` / `0` | `56,387` (`-39.6%`) | `31.2s` / `36.7s` | `+52` tok |

> [!IMPORTANT]
>
> Efficiency gains depend on workload shape. Repetitive logs and multi-file sweeps compress heavily, whereas small clean files and single-quote lookups stay near parity because Apprentice intentionally steps aside rather than spending extra round-trips on Do-No-Harm tasks. On fast cloud primaries, the `7,500`-token breakeven floor (`apprentice/core/signals.py#L188-L188`) keeps local GPU calls from stalling wall-clock latency unless a payload is genuinely large.

## Verification and CI

GitHub Actions executes the full offline test suite and ratchet checks on every push and pull request across Python `3.10`, `3.11`, and `3.12` (`.github/workflows/ci.yml#L13-L27`). You can run the exact same local verification gate before committing changes:

```bash
python3 -B -m unittest discover -s tests -p "test_*.py" -v
python3 -B scripts/check_metrics_drift.py
```

`scripts/check_metrics_drift.py` enforces the LOC and AST branch ceilings, verifies zero third-party imports outside Python's standard library, checks the Pi Turn-1 token footprint, rejects non-portable host paths, and confirms `pyproject.toml` matches `apprentice/__init__.py` (`scripts/check_metrics_drift.py#L171-L194`).
