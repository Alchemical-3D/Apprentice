# Apprentice Changelog

All notable releases of **Apprentice** are recorded here with a structured **Upgrade Impact** table so both users and coding agents (via [`APPRENTICE_UPDATE.md`](APPRENTICE_UPDATE.md)) can plan updates safely before touching disk.

---

## `r2.0.0` (`2026-12-29`): Clean-Sheet `0-GPU` Core, `"Lens + Scalpel"` Pi Client & Whole-Suite Proof

| Upgrade Impact | Value |
| :--- | :--- |
| **Pi Extension Re-Sync Required** | **Yes** (`python3 -B scripts/install.py --mode copy` updates `~/.pi/agent/extensions/apprentice` and writes `.apprentice-managed.json` with `owner: apprentice-v2`) |
| **Breaking Changes** | **Clean-Sheet `v2` Architecture:** Consolidated legacy `v1` tool suite into `1` custom Pi tool (`apprentice_read`), `3` MCP `stdio` tools (`apprentice_read`, `apprentice_sieve`, `apprentice_status`), and streamlined CLI (`read`, `sieve`, `review`, `status`, `doctor`, `mcp`, `worker`). Legacy `v1` hook scripts remain silent no-ops during migration. |
| **Archived `v1` Reference** | Preserved intact at git tag `r1.4.2` for users who need the legacy release. |
| **Migration Notes** | Re-run `scripts/install.py --mode copy` for Pi and point MCP clients to `python3 -B -m apprentice mcp`. Environment variables simplify to `APPRENTICE_GPU_GATE`, `APPRENTICE_SIDECAR_URL`, `APPRENTICE_SIDECAR_MODEL`, `APPRENTICE_PYTHON`, and `APPRENTICE_REPO_ROOT`. |

### Rebuilt & Shipped
- **Clean-Sheet Pure-Stdlib Core (`apprentice/core/`):** Shrank production code from `19,702` LOC and `8,514` AST branches in `v1` down to `2,198` LOC (`-88.8%`) and `677` AST branches (`-92.0%`). Zero third-party pip packages are required (`pyproject.toml`, `scripts/check_metrics_drift.py`).
- **Single Authoritative Router (`apprentice/core/router.py`):** Unified Pi, MCP `stdio`, and headless CLI execution behind `decide_and_execute`. One telemetry record now explains every route.
- **Deterministic `0-GPU` Fast-Path (`sieve.py`, `extract.py`, `signals.py`):** Added `<10 ms` structural folding for repetitive logs, verbose tests, and dependency-tree floods with `100%` error fidelity. Exhaustive doc audits up to `52,000` bytes pass through verbatim with line numbers, and clean native reads stay untouched.
- **Lean Pi-First Extension (`clients/pi/index.ts`):** Kept Turn-1 schema overhead to `105` estimated tokens (CI ratchet `<= 120`). Pi now pairs a zero-tax `tool_call` guard and passive `tool_result` sieve lens with one compact `apprentice_read` tool.
- **Fail-Closed Safety & Ownership Guard (`safety.py`, `scripts/install.py`):** Enforced workspace containment, sensitive-file blocking (`.env*`, SSH keys, `*.pem`, `*.key`, OAuth secrets), and inline token redaction across reads, diffs, and logs. The installer requires an explicit `.apprentice-managed.json` ownership sentinel before modifying any target directory.
- **Optional Single-Flight Local GPU Hook (`gpu.py`):** Added a stdlib OpenAI-compatible sidecar client with `0.15s` loopback probes (`30.0s` TTL), `800–3,600` dynamic output limits, and disk-verified `#L` hydration. Conservative breakeven floors (`3,200` tokens local, `4,500` tokens cloud) keep short requests fast while preparing for `r2.1.0` `GPU-S / M / L` expansion.
- **Verified Whole-Suite Performance (`Alchemical-Benchmarks`):** Delivered `100.0%` pass and `0` grounding drops across Paid Cloud and `$0` Local suites. `GPT-6 Astra` dropped `-41.5%` USD (`-7.9%` `p50`), `GPT-5.6 Luna` dropped `-26.4%` to `-36.1%` (`-11.2%` `p50`), `Gemini 4 Neon` dropped `-15.6%` quota (`-12.5%` to `-32.6%` `p50`), and `pi_e2e` cut cumulative local quota `-51.6%` with `-28.7%` faster total wall clock and `-71.3%` lower peak context.
- **GitHub Documentation & Visual Remodel:** Rebuilt `README.md`, added staged [`ROADMAP.md`](ROADMAP.md) starting with `r2.1.0` `GPU-S / M / L`, and shipped `ARCHITECTURE.md`, `APPRENTICE_UPDATE.md`, and modular `docs/` guides. Generated `4` whole-suite SVG graphics in `docs/images/` and restored the `<!-- mcp-name -->` marker guard in `scripts/check_metrics_drift.py`.

---

## `r1.4.2` (`2026-12-27`, Archived `v1` Lineage at Tag `r1.4.2`)

| Upgrade Impact | Value |
| :--- | :--- |
| **Status** | **Superseded by `r2.0.0`** (preserved at git tag `r1.4.2`) |
| **Historical Summary** | Final release of the `v1` multi-tier architecture (`19,702` LOC, `8,514` AST branches, Tier `S / M / L` scaling laws, cooperative cancellation, Pi turn-boundary coalescing). |
