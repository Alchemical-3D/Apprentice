# Apprentice Changelog

All notable releases of **Apprentice** are documented here with a structured **Upgrade Impact** summary so end-users and their AI assistants (via [`APPRENTICE_UPDATE.md`](APPRENTICE_UPDATE.md)) can assess every update deterministically before touching disk.

---

## `r1.1.1` — `2026-12-07`

| Upgrade Impact | Value |
| :--- | :--- |
| **Plugin Re-Sync Required** | **Yes** (`python3 -B scripts/install.py --sync-installed` updates `plugin/rules/AGENTS.md` and `.apprentice-manifest.json`) |
| **GPU Recalibration Required** | **No** |
| **Breaking Changes** | **None** |
| **Migration Notes** | None — existing `validators.json`, `.apprentice.json`, env configs, and `llama-server` setups remain untouched. |

### Improved & Hardened
- **Self-Owned Telemetry Footer & Coexistence Routing Salience (`plugin/rules/AGENTS.md`, `799/800 B`)**:
  - Added self-owned chat telemetry reporting (`**Ledger:** Append - **Apprentice:** <hook Conv+Net> (or 1L)`) so Apprentice reports live session savings cleanly both standalone and alongside any companion plugin without cross-plugin coupling.
  - Restored high-salience routing cues (`Targeted Q&A/logs/diffs/tests first`, ``no dup `rg`/`git diff`/`unittest`/`read_file` ``, and `auto-reads ctx` for `apprentice_draft`) verified via paired Day2Day re-testing (`-15.3%` billed / `-18.5%` uncached `WTok5x` across `H1`/`H3`/`N2`/`N3`, `-40.0%` billed on `N2`, restored `apprentice_review` adoption on fast models, `0` cross-plugin leakage in standalone isolation).
- **Packaging Parity & Regression Verification**:
  - Unified `plugin/plugin.json`, `apprentice/__init__.py`, `pyproject.toml`, and `server.json` on `1.1.1`.
  - Re-verified `280/280` offline unit tests, `verify-seal` (`BASELINE_SEAL.json` untouched), sealed `26`-vector Tier M `[GATE: PASS]` (`100.0%` VRF/rubric/bugs/drafts, `0` drift across `8` longitudinal runs), and `0/348` portability violations.

---

## `r1.1.0` — `2026-12-06`

| Upgrade Impact | Value |
| :--- | :--- |
| **Plugin Re-Sync Required** | **Yes** (`scripts/install.py --sync-installed` updates `.apprentice-manifest.json` provenance metadata & hooks) |
| **GPU Recalibration Required** | **No** |
| **Breaking Changes** | **None** |
| **Migration Notes** | None — existing `validators.json`, `.apprentice.json`, env configs, and `llama-server` setups remain untouched. |

### Added
- **Wave 1 & Wave 2 Quota Hardening (`apprentice/core.py`, `draft_engine.py`, `extractors.py`, `grounding.py`, `hook.py`, `safety.py`, `sprint.py`, `validators.py`)**:
  - **Telemetry & Draft Gate Integrity (`W1.0`, `W1.1` A1–A5)**: Accurate wire/raw-byte telemetry accounting and hardened bounded-draft gating to reduce `needs_review` cloud rewrites.
  - **Tier M Multi-File Read Coverage (`W1.2` B1–B3)**: Eliminated partial-coverage file drops on multi-file grounded `read(mode="answer")` queries.
  - **Scoped `0-GPU` Extractors (`W1.3`, `W2.3a`)**: Added `.cfg` section-aware extraction plus bounded `list`-of-`dict` (`<= 64` items) and scalar string-value JSON extraction for instant `0-GPU` failure-bundle pre-triage.
  - **GPU-Fair `read.tasks` Batching & Fault Isolation (`W2.1` L1–L5)**: Raised multi-GPU per-task wire floor (`L1-2400`: `max(2400, 7000 // len(gpu_jobs))`), scoped GPU read cache keys by hunk budget (`L2`), isolated per-task `[MISSING_FILE]` errors while keeping `[REPO_BOUNDARY]` / `[SAFETY_FIREWALL]` whole-batch fail-closed (`L3`), added `> 80,000` B async large-batch advisories (`L4a`), and added a cooldown-gated Tier M/L local `research`-subagent nudge (`L5`).
  - **Markdown Inner-Fence Preservation (`W2.2a`)**: Fixed `extract_fenced_code()` so raw Markdown documents with inner code fences retain headings and prose while outer-wrapped Markdown and chatty code responses still unwrap cleanly.
- **4-Wave Compaction-Safe Update Guide (`APPRENTICE_UPDATE.md`)**: AI-guided, resumable upgrade workflow with per-wave `SHALL DO` / `SHALL NOT` guardrails, read-only reconnaissance, rollback anchors, and standalone emergency rollback.
- **Installer Provenance & Multi-Client Sync (`scripts/install.py`, `install.ps1`)**:
  - Enriched `.apprentice-manifest.json` with deterministic `repo_root`, `python_bin`, and `git_sha` fields.
  - Added read-only `--inspect` JSON inventory (`-Inspect` in PowerShell) and multi-client `--sync-installed` (`-SyncInstalled` in PowerShell) with `--dry-run` support.
- **Release Ledger (`CHANGELOG.md`)**: Structured per-release `Upgrade Impact` metadata for AI-guided upgrades.
- **Official `8 GB` `Tier S` Graduation & Dedicated Benchmark Continuity (`apprentice/tiers/tier_s.py`, `benchmarks/tier_s_benchmark.py`, `benchmarks/tier_m_benchmark.py`)**:
  - Added dedicated 12-vector `Tier S` (`8 GB` / `1`-slot) benchmark suite (`tier_s_benchmark.py`) and `tier_m_benchmark.py` continuity wrapper over the immutable SHA-256 sealed `benchmark_suite.py` (`BASELINE_SEAL.json` untouched).
  - Tuned `tier_s.py` via 12-config RX 9070 XT sweep on `gemma-4-E4B-it-Q4_K_M` (`16,384` ctx, `-ub 1024`, `f16`/`q8_0` KV, `+3.29–3.37 GiB` VRAM delta, `<= 6.5 GiB` `8 GB` gate PASS): raised read recall `62.5% -> 81.2%`, VRF `76.0% -> 95.0%`, 1-file review bug recall `66.7% -> 100.0%`, clean specificity `100.0%`, and prompt-injection resilience `INJ_OK=True`.

### Hardened & Optimized *(Since `r1.0.1`)*
- Quota round-trip reductions across reads, reviews, drafts, and hook framing (verified across 280 unit tests, 26-vector sealed Tier M anchor, 39-check stress/red-team/pillar graduation suite, and 16-thread 800-op concurrency testing).
- Hardened `run_hook_cli` stdin/BOM/size/pipe handling and payload type guards.
- Blocked Windows NTFS junctions on staging fallback and sanitized user tags.

---

## `r1.0.1` — `2026-12-01`

| Upgrade Impact | Value |
| :--- | :--- |
| **Plugin Re-Sync Required** | **Yes** (initial `r1.0.1` plugin bundle) |
| **GPU Recalibration Required** | **Optional** (recommended if adopting Direct Pinned `llama-server`) |
| **Breaking Changes** | **None** |
| **Migration Notes** | Direct Pinned `llama-server` (`:8080`) is now the recommended default GPU backbone; existing `LM Studio`, `Ollama`, and `llama-swap` setups remain supported. |

### Highlights
- **Direct Pinned `llama-server` Backbone**: Cross-OS headless default with native `/props` `engine_build` tracking, VRAM weight-headroom and perf-regression EMA guards, and Canary-Before-Promote workflow.
- **Purpose-Driven GPU Optimization Guide (`APPRENTICE_GPU_OPTIMIZATION_GUIDE.md`)**: Quick (`~1–2 min`) and Deep (`~5–15 min`) tuning tracks.
- **Cross-Platform Pure-Stdlib Installer (`scripts/install.py`, `install.sh`, `install.ps1`)**: Target-path safety firewall, BOM-free UTF-8 JSON, inode-preserving atomic updates, and manifest-tracked `--uninstall`.
- **Mode 2 Auto GPU Gate & Wave `3B` 4-Tool Surface**: `0-GPU` always on from Turn 1 for all models; local GPU auto-engages on Mid-Deep/Frontier hosts and steps back on Fast hosts.
