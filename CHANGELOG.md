# Apprentice Changelog

All notable releases of **Apprentice** are documented here with a structured **Upgrade Impact** summary so end-users and their AI assistants (via [`APPRENTICE_UPDATE.md`](APPRENTICE_UPDATE.md)) can assess every update deterministically before touching disk.

---

## `Unreleased` *(Post-`r1.2.0` Core-5 Proactive & Security Hardening on `main`)*

| Upgrade Impact | Value |
| :--- | :--- |
| **Plugin Re-Sync Required** | **Yes** (`python3 -B scripts/install.py --sync-installed` activates the `PostToolUse` auto-sieve hook registration, `C03` fast-path hooks, and `.apprentice-manifest.json`) |
| **GPU Recalibration Required** | **No** (optional if switching between single-GPU 2-slot and multi-GPU 3-slot backends) |
| **Breaking Changes** | **None** (`4/4` MCP tools, `26/26` params, `AGENTS.md <= 800 B`, `SKILL.md <= 2,300 B`, and `BASELINE_SEAL.json` preserved) |
| **Migration Notes** | None — existing `validators.json`, `.apprentice.json`, env configs, and local LLM backends remain untouched. |

### Added & Hardened (Core-5 Proactive Release, `b861192..68ba4c3`)
- **Phase 1 — Baseline Security & Fail-Closed Validators (`BL-01..06`, `C07`, `apprentice/_text_safety.py`, `safety.py`, `validators.py`, `grounding.py`)**: Centralized extended secret/PEM/ANSI/BiDi redaction, git `.gitattributes` clean/smudge filter RCE guard, `PATH` sanitization in smoke/validator env scrubbing, symlinked telemetry write guard, and fail-closed `validators:<unknown>` / bare `validators:` handling.
- **Phase 2 — Hook Fast-Path & Multi-GPU Probe Hardening (`C03`, `apprentice/_hook_io.py`, `_telemetry_core.py`, `backend_probes.py`, `backends.py`)**: Cut hook-cadence wall time (`-73.4%` Single-GPU B60 / `-74.6%` Dual-GPU, `0` heavy imports across all 4 hook routes) and hardened secondary-GPU VRAM headroom checks, multi-GPU split fingerprints, and 3-slot stepdown recovery.
- **Phase 3 — Wire-Envelope Cap & Per-File Floor (`C04`, `apprentice/mcp_stdio.py`, `core.py`)**: Enforced `<= 8,800 B` slim wire-envelope capping with per-file fairness, preventing tool-output spills across dense `0-GPU` extracts and `3`-slot `tasks=` batches without starving multi-file coverage.
- **Phase 4 — `PostToolUse` Auto-Sieve & Dual-Host Hook Templates (`C02`, `apprentice/hook.py`, `plugin/hooks.json.template`, `plugin/claude_hooks.json.template`)**: Automatically sieves noisy failing command/test outputs in-hook while preserving tracebacks and assertions, with chunk-straddling PEM scrubbing, ancestor-symlink guards, and binary ELF skips.
- **Phase 5 — Directory & Glob `0-GPU` `outline`/`extract` (`C08a`, `apprentice/extractors.py`, `core.py`)**: Added deterministic directory and glob target expansion for `outline` and `extract` with iterative stack-based traversal, polyglot Rust/TS/Go/Bash symbol parsing, and distinct glob cache keys.
- **Phase 6 — Compound `gpu+tests+validators` Review (`C05`, `apprentice/review_compound.py`, `core.py`)**: Combined GPU diff review, test execution, and user validators into a single compound `apprentice_review` call under a single-pass `<= 8,540 B` pre-MCP wire budget.
- **Headless CLI Mode, Batch Worker & Untrusted Payload Digest (`r1.3.0` prep — `apprentice/cli_headless.py`, `apprentice/cli_batch.py`, `apprentice/cli_digest.py`, `apprentice/__main__.py`, `docs/CLI_and_Headless_Automation_Guide.md`)**: Added deterministic `0/1/2` exit codes (`--strict-exit`, `APPRENTICE_CLI_STRICT_EXIT=1`, auto-enabled on headless flags while preserving legacy `r1.2.0` `rc=0` envelopes), `--gpu-policy {auto,require,off}`, secret-redacted `--format {json,summary,markdown}` + symlink-safe atomic `--output <path>` (`0600` on POSIX), `status --check [--require-gpu]`, read-only `apprentice batch` (`JSON`/`JSONL`/stdin, `<= 256 KiB` / `<= 64` jobs, monotonic GPU policy, bounded concurrency, deterministic ordering, `--fail-fast`), and `apprentice digest` (`<= 128 KiB` untrusted stdin/file payloads with ANSI/BiDi/tag neutralization, pre/post secret redaction, randomized data-only framing, and `0-GPU` fallback) with `0` MCP param/prompt impact and `0` extra imports on `apprentice hook`.
- **Verification**: `423` offline unit tests PASS, `[BASELINE SEAL OK]`, `0` boundary/portability violations, `N=3` sealed `26`-vector `[GATE: PASS]` and `10/10` Tier-L gates on both Single-GPU Tier L (`475.64s` / `115.94s`, `-88.0%` cold-start day-to-day wire, `-45.5%` turns) and Dual-GPU 3-slot Tier L (`382.44s` / `76.24s`, `-84.6%` cold-start day-to-day wire, `-50.0%` turns).

---

## `r1.2.0` — `2026-12-11` *(Public Beta — Wave 4 Tier L Graduation, Tier M Raw-JSON Hardening & Release-First Onboarding)*

| Upgrade Impact | Value |
| :--- | :--- |
| **Plugin Re-Sync Required** | **Yes** (`python3 -B scripts/install.py --sync-installed` activates Wave 4 `SKILL.md` (`2,295 B <= 2,300 B`), `r1.2.0` metadata, and `.apprentice-manifest.json`) |
| **GPU Recalibration Required** | **Optional** (recommended on `24–32+ GiB` Tier L rigs to record `max_slots` and `tier == "L"`) |
| **Breaking Changes** | **None** (`0-GPU`, `Tier S`, and `Tier M` remain protected with zero regressions; `APPRENTICE_WAVE_OVERRIDE=0|1|2|3A|3B` provides instant rollback) |
| **Migration Notes** | None — existing `validators.json`, `.apprentice.json`, env configs, and local LLM backends remain untouched. |

### Added
- **Wave 4 Tier L Capabilities (`ENABLED_WAVE = "4"`, `apprentice/tiers/tier_l.py`, `apprentice/capabilities.py`, `benchmarks/tier_l_benchmark.py`)**:
  - **Split-Mode `deep=True` (Async-Only)**: Exclusive high-reasoning `apprentice_read` (`<= 28,000` input tokens, `max_tokens=6144`) and `apprentice_review` (`<= 4` files, `max_tokens=4096`) with `180 s` async timeout, strict JSON schema + HTTP 400 fallback, and hard sync fail-closed (`status="async_required"`, `0` probes) while staying within the permanent `4`-tool / `26`-param `INV:8` ceiling.
  - **Wide Tier L Diff Critic & Larger Brand-New Drafts**: Expanded `Tier L` to `<= 12`-file / `<= 320 KB` GPU diff reviews (`review_max_gpu_files=12`), `<= 130`-line brand-new file drafting (`draft_max_out=4096`, async `> 100L`), `<= 160 KB` sync `tasks=` batches (`9,600 B` wire budget), and dedicated `10`-gate `benchmarks/tier_l_benchmark.py` (`10/10` PASS). `read.map` stays cleanly deferred (`status="wave_disabled"`, `0` probes).
- **Release-First Onboarding & Web-Link Guard (`APPRENTICE_START_HERE.md`, `README.md`, `docs/Quick_Start_and_Setup_Guide.md`)**:
  - Added **Phase 0 — Official Release Acquisition & Web-Link Guard** to `APPRENTICE_START_HERE.md` so AI agents pointed at GitHub URLs never install directly off web pages or bleeding-edge `main` by default—instead resolving the latest published `rX.Y.Z` tag, acquiring it locally (tagged `git clone --branch r<ver>` or SHA-256 verified release archive), and performing a Two-Stage Handoff into the release checkout's own `APPRENTICE_START_HERE.md`.
  - Pinned fresh-install commands in `README.md` and `docs/Quick_Start_and_Setup_Guide.md` to `--branch r1.2.0` alongside GitHub Releases archive instructions and an explicit opt-in note for bleeding-edge `main`; reworked `Quick_Start_and_Setup_Guide.md` with a TL;DR top half and full AI-setup explainers underneath.
- **Installer Tag Provenance, Drift Gate & Reproducible Release Assets (`scripts/install.py`, `scripts/check_metrics_drift.py`, `.github/workflows/publish-pypi.yml`)**:
  - Added `git_tag` (`git describe --tags --exact-match HEAD`) to `_probe_repo_git()` and `scripts/install.py --inspect` so tagged detached-HEAD checkouts explicitly report their exact release tag.
  - Extended `scripts/check_metrics_drift.py` to enforce pinned `--branch r<ver>` tag parity in `README.md` & `Quick_Start_and_Setup_Guide.md` and the `Phase 0` guard in `APPRENTICE_START_HERE.md`.
  - Added a `release-assets` CI job in `.github/workflows/publish-pypi.yml` that builds deterministic `git archive` `.tar.gz`/`.zip` bundles plus `SHA256SUMS.txt` and attaches them to every published GitHub Release.

### Improved & Hardened
- **Track A Foundation & Cross-Tier Backport (`apprentice/tiers/tier_m.py`, `apprentice/backends.py`, `apprentice/planner.py`)**:
  - Added `qwen[34]` thinking-hint detection, CPU-PLE & active multi-GPU VRAM headroom guard, and declarative `bpt_low_max`/`bpt_mid_max` and `tasks` caps.
  - Backported Tier L's raw-JSON Arch-C prompt directive (`Output raw JSON starting directly with {`) to `Tier M` (`LL-040`), fixing markdown-fenced output on `no_response_format` backends with zero overhead under strict JSON schema (verified via live `N=3` sealed `26`-vector Tier M `[GATE: PASS]` on Gemma-4-26B).
  - Verified `299/299` offline unit tests, `[BASELINE SEAL OK]`, `10/10` `tier_l_benchmark.py`, sealed `26`-vector `N=3` `[GATE: PASS]` on both Tier L (`Qwen4-35B-A3B`) and Tier M (`Gemma-4-26B`), live `D1–D6` cold-agent quota benchmarks (`6/6` PASS), and `0` portability/boundary violations.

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
