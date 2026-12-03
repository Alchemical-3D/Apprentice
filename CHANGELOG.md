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
