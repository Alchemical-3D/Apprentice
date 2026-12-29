# Apprentice `r2.0.0` Architecture & Module Map

**Pure Python `3.10+` Stdlib · `"Lens + Scalpel"` Design · Single Authoritative Router · Zero External Telemetry**

<p align="center">
  <img src="docs/images/diagram_how_apprentice_works.svg" alt="How Apprentice r2.0.0 Works: Three-Layer Lens and Scalpel Architecture" width="100%" />
</p>

---

## 1. Governing Priority Law & Simplicity Ratchets

`Portability > Efficiency > Speed`

Apprentice runs on pure Python `>=3.10` with zero third-party packages (`pyproject.toml`) so deployment stays identical across Linux, macOS, and Windows. Accuracy governance and persistent engineering memory remain Homunculus's domain, while Apprentice owns context efficiency, wall-clock latency, disk-verified `#L` grounding, and fail-closed local containment.

To keep the runtime lean and prevent Turn-1 schema bloat from creeping in over time, `scripts/check_metrics_drift.py` enforces four hard ceilings in CI on every push and pull request:

| Ratchet Metric | Live `r2.0.0` (`2fcf392`) | Locked CI Ceiling | Why It Matters to Users |
| :--- | :---: | :---: | :--- |
| **Production LOC (`apprentice/` + `clients/pi/`)** | **`2,198`** (`1,888` Py + `310` TS) | `<= 2,200` | Small, auditable pure-stdlib codebase (`-88.8%` vs. `19,702` in `v1`) |
| **AST Decision Branches** | **`677`** | `<= 900` | Predictable routing without tangled heuristics (`-92.0%` vs. `8,514` in `v1`) |
| **Custom Pi Tools Registered** | **`1`** (`apprentice_read`) | `<= 1` | Keeps agent tool selection crisp with zero tool sprawl |
| **Estimated Pi Turn-1 Schema Footprint** | **`105`** tok | `<= 120` tok | Minimal prompt overhead on short requests so Do-No-Harm stays fast |

---

## 2. `"Lens + Scalpel"` Request Lifecycle

Every Pi extension call, MCP JSON-RPC request, and headless CLI command converges on a single decision function: `decide_and_execute` inside `apprentice/core/router.py`. Client wrappers never run competing heuristics, so one telemetry record explains every routing choice.

1. **Containment Pre-Check (`safety.py`):** Blocks null bytes, path traversal outside the repository root, sensitive credential basenames/suffixes/directories (`.env*`, `*.pem`, `*.key`, SSH keys, OAuth secrets), and binary payloads before disk content enters the pipeline.
2. **Payload Signal Analysis (`signals.py`):** Computes byte size, line count, estimated tokens, template redundancy, `zlib` compression ratio, and error/signal density to classify clean code, dense exhaustive documentation, and repetitive noise streams.
3. **Zero-Churn Routing (`router.py`, `sieve.py`, `extract.py`):**
   - **Clean single-file edits:** Native `read` stays completely untouched in Pi so exact patch edits never fail on omitted lines.
   - **Exhaustive doc audits (`<= 52,000` bytes):** Delivered via lossless line-numbered passthrough so the primary model reads everything once without follow-up turns.
   - **Noisy logs, verbose passing tests, and dependency floods:** Folded deterministically in `<10 ms` on CPU by `sieve_text` while keeping `100%` of errors, tracebacks, and failing lines intact.
   - **Targeted multi-file bundles and git diffs:** Extracted via AST and structural headings with verbatim `path#Lstart-Lend` anchors.
4. **Efficiency-First Optional GPU Gate (`signals.py`, `gpu.py`):** Local GPU synthesis is considered only when a targeted question is present and payload size clears the Do-No-Harm floor (`3,200` input tokens on local primaries, `4,500` on cloud primaries) with at least `35%` projected token savings inside a stalled-sidecar cap (`22.0s` local, `24.0s` remote). A `threading.Semaphore(1)` slot prevents VRAM thrashing, health probes time out at `0.15s` (`30.0s` TTL), `compute_gpu_max_tokens` scales output safety limits from `800` to `3,600` tokens, and `verify_and_hydrate_citations` checks every `path#L` citation verbatim against disk before returning (`100.0%` anchored). Any offline probe, verification miss, or non-shrinking response falls back cleanly to `0-GPU`.

---

## 3. Production Module Map (`15` Files)

All production logic lives inside `14` Python modules and `1` TypeScript Pi extension (`2,198` non-blank, non-comment LOC total):

### Core Engine (`apprentice/core/`)
- `apprentice/core/__init__.py` (`4` LOC): Package marker for the pure-stdlib core.
- `apprentice/core/router.py` (`377` LOC): `RuntimeState` and `decide_and_execute`, the single authoritative routing and telemetry engine.
- `apprentice/core/gpu.py` (`320` LOC): `SidecarClient`, `SidecarStatus`, `compute_gpu_max_tokens`, and `verify_and_hydrate_citations` over stdlib `urllib` (`127.0.0.1` loopback by default).
- `apprentice/core/extract.py` (`289` LOC): AST-aware and structural multi-file loader, glob expansion, `git diff` collection, and verbatim `#L` span extraction.
- `apprentice/core/signals.py` (`203` LOC): `PayloadSignals`, `HostProfile`, `analyze_payload`, and `evaluate_gpu_breakeven`.
- `apprentice/core/safety.py` (`132` LOC): `ContainmentError`, `resolve_contained_path`, `is_sensitive_path`, `is_binary_bytes`, `redact_secrets`, and safe Pi skill path resolution.
- `apprentice/core/sieve.py` (`105` LOC): Deterministic `<10 ms` log, test-runner, and dependency-path folder (`sieve_text`).
- `apprentice/core/worker.py` (`33` LOC): Persistent newline-delimited JSON worker loop (`run_worker_loop`) serving the Pi extension.

### Thin Protocol Adapters & Entrypoints (`apprentice/` & `apprentice/adapters/`)
- `apprentice/__init__.py` (`5` LOC): Canonical package version (`2.0.0`).
- `apprentice/__main__.py` (`18` LOC): Unified CLI entrypoint (`python3 -B -m apprentice <mcp|worker|read|sieve|review|status|doctor>`).
- `apprentice/adapters/__init__.py` (`2` LOC): Adapter package marker.
- `apprentice/adapters/cli.py` (`148` LOC): Headless CLI covering `read`, `sieve`, `review`, `status`, and `doctor`.
- `apprentice/adapters/mcp.py` (`134` LOC): Pure-stdlib JSON-RPC 2.0 `stdio` MCP server exposing `apprentice_read`, `apprentice_sieve`, and `apprentice_status`.
- `apprentice/adapters/eval_compat.py` (`118` LOC): Thin evaluation-edge compatibility bridge for legacy benchmark continuity packs (`pi_e2e`).

### Host Client & Tooling (`clients/pi/` & `scripts/`)
- `clients/pi/index.ts` (`310` LOC): Pi-first native extension providing the `tool_call` containment guard, passive `tool_result` sieve lens, persistent worker bridge, and `1` compact `apprentice_read` tool.
- `scripts/install.py`: Fail-closed Pi extension installer enforcing the `.apprentice-managed.json` (`owner: apprentice-v2`) ownership sentinel.
- `scripts/check_metrics_drift.py`: Automated CI ratchet checking LOC, AST branches, stdlib import purity, Pi Turn-1 token footprint, portability literals, version parity, and the `README.md` MCP Registry marker.

---

## 4. Security, Privacy & Companion Coexistence

- **Zero Outbound Telemetry:** Apprentice never phones home, never writes analytics, and restricts default sidecar probes strictly to `127.0.0.1` (`:8080`, `:1234`, `:11434`).
- **Fail-Closed Secret Firewall:** Sensitive file paths block before disk reads, and inline secret patterns redact tokens inside outputs, diffs, and logs.
- **Standalone Coexistence With Homunculus:** Apprentice runs cleanly alongside [Homunculus](https://github.com/Alchemical-3D/Homunculus) with zero hook collisions and zero OOM/timeout failures verified under `co_residency` (`N=3`) and `Full Stack` benchmark arms.
