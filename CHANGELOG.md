# Apprentice Changelog

All notable releases of **Apprentice** are documented here with a structured **Upgrade Impact** summary so end-users and their AI assistants (via [`APPRENTICE_UPDATE.md`](APPRENTICE_UPDATE.md)) can assess every update deterministically before touching disk.

---

## `Unreleased` *(Next Release — `r1.0.2` Candidate)*

| Upgrade Impact | Value |
| :--- | :--- |
| **Plugin Re-Sync Required** | **Yes** (`scripts/install.py --sync-installed` updates `.apprentice-manifest.json` provenance metadata) |
| **GPU Recalibration Required** | **No** |
| **Breaking Changes** | **None** |
| **Migration Notes** | None — existing `validators.json`, `.apprentice.json`, env configs, and `llama-server` setups remain untouched. |

### Added
- **4-Wave Compaction-Safe Update Guide (`APPRENTICE_UPDATE.md`)**: AI-guided, resumable upgrade workflow with per-wave `SHALL DO` / `SHALL NOT` guardrails, read-only reconnaissance, rollback anchors, and standalone emergency rollback.
- **Installer Provenance & Multi-Client Sync (`scripts/install.py`, `install.ps1`)**:
  - Enriched `.apprentice-manifest.json` with deterministic `repo_root`, `python_bin`, and `git_sha` fields.
  - Added read-only `--inspect` JSON inventory (`-Inspect` in PowerShell) and multi-client `--sync-installed` (`-SyncInstalled` in PowerShell) with `--dry-run` support.
- **Release Ledger (`CHANGELOG.md`)**: Structured per-release `Upgrade Impact` metadata for AI-guided upgrades.
- **Official `8 GB` `Tier S` Graduation & Dedicated Benchmark Continuity (`apprentice/tiers/tier_s.py`, `benchmarks/tier_s_benchmark.py`, `benchmarks/tier_m_benchmark.py`)**:
  - Added dedicated 12-vector `Tier S` (`8 GB` / `1`-slot) benchmark suite (`tier_s_benchmark.py`) and `tier_m_benchmark.py` continuity wrapper over the immutable SHA-256 sealed `benchmark_suite.py` (`BASELINE_SEAL.json` untouched).
  - Tuned `tier_s.py` via 12-config RX 9070 XT sweep on `gemma-4-E4B-it-Q4_K_M` (`16,384` ctx, `-ub 1024`, `f16`/`q8_0` KV, `+3.29–3.37 GiB` VRAM delta, `<= 6.5 GiB` `8 GB` gate PASS): raised read recall `62.5% -> 81.2%`, VRF `76.0% -> 95.0%`, 1-file review bug recall `66.7% -> 100.0%`, clean specificity `100.0%`, and prompt-injection resilience `INJ_OK=True`.

### Hardened & Optimized *(Since `r1.0.1`)*
- Quota round-trip reductions across reads, reviews, and hook framing.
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
