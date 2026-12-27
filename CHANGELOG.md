# Apprentice Changelog

All notable releases of **Apprentice** are documented here with a structured **Upgrade Impact** summary so end-users and their AI assistants (via [`APPRENTICE_UPDATE.md`](APPRENTICE_UPDATE.md)) can assess every update deterministically before touching disk.

---

## `r1.4.2` — `2026-12-27` *(Turn-Boundary Async Coalescing, High-Context Local Fast Paths, Request Cancellation & Tier-L Scaling)*

| Upgrade Impact | Value |
| :--- | :--- |
| **Plugin Re-Sync Required** | **Yes** (`python3 -B scripts/install.py --sync-installed` updates all already-installed clients to `r1.4.2`, then restart `pi` cleanly) |
| **GPU Recalibration Required** | **No** |
| **Breaking Changes** | **None** (cloud `4 KB` floors, `4`-tool / `26`-param MCP surface, `S`/`M`/`L` tier cutoffs, and `8`-layer acyclic core DAG remain intact) |
| **Migration Notes** | None (existing `~/.config/apprentice/validators.json`, `.apprentice.json`, and local LLM server settings remain untouched). |

### What's New
- **Hero SVG KPI Elevation (`docs/images/apprentice_hero_card.svg`, `55d5719`)**: Promoted whole-suite cumulative USD, cloud quota, and `$0` local split-compute savings into top-row KPI cards while keeping paid-cloud and `$0` local metrics strictly separated.
- **Tier-L Deep/Async Scaling, Cooperative Cancellation & 1-Slot Batching (`apprentice/cancel.py`, `apprentice/tiers.py`, `apprentice/planner.py`, `apprentice/core.py`, `apprentice/mcp_stdio.py`, `clients/pi/worker.ts`, `656dcfd`, `d1c4196`)**: Added cooperative and socket-abortable request cancellation (`apprentice/cancel.py`), Tier-L deep/async scaling laws (`deep_max_input_tokens_large_ctx=48,000`, `deep_async_budget_s=360.0`, `tasks_sync_eta_fraction=0.80`), and parameterized `tasks_sync_min_batch=2` so fast 1-slot Tier-L engines handle small sync task batches without unnecessary serialization.
- **Pi Turn-Boundary Async Coalescing & Mixed Burst Gate (`clients/pi/async.ts`, `clients/pi/read-core.ts`, `clients/pi/tools.ts`, `clients/pi/index.ts`, `dc3fa47`)**:
  - Coalesced explicit async results and live Track-2 verified defects through Pi `turn_end` boundary entries (`C1+C2`, `0` `steer`) with stale-edit pruning, `O(N log N)` water-fill `24 KB` (`24,576 B`) payload budgeting, and `0600` (`O_CREAT|O_EXCL`) spill fallback.
  - Shared `withSyncGpuSlot()` across `read`, `apprentice_read`, and bare-Node-testable `executeApprenticeReview()` so mixed read/review bursts do not stall 1-slot local GPUs.
- **High-Context Local Pi Fast Paths & Arch-C Core Fixes (`clients/pi/policy.ts`, `clients/pi/read-core.ts`, `clients/pi/bash-hook.ts`, `apprentice/core.py`, `apprentice/extractors.py`, `apprentice/tiers.py`, `apprentice/wire_budget.py`, `dc3fa47`)**:
  - Added `isHighContextLocal()` (`>= 128K` loopback local models only) fast paths: `48 KB` bounded `fast_slice`, `24 KB` local bash passthrough, and `<= 16 KB` explicit-file `fast_batch` verbatim reads, leaving unsliced `read()` and cloud `4 KB` floors untouched.
  - Fixed `slice_files()` to compute `raw_b` strictly over the requested range, routed tasked `.log` reads to GPU `answer` with `0-GPU` sieve fallback, preserved sanitized multi-file summaries on Tier `M`/`L` (`>= 32K` ctx), and rendered `blk.labels` anchors cleanly.
- **Verified**: `496/496` offline unit tests PASS (`python3 -B -m unittest discover -s tests`), `0` portability/boundary findings, and `r1.4.2` pre-release local `N=1` (`$0` local) verification receipts PASS (`BASE-V1` `15/15`, `100.0%` VRF, `0` leaks, `43.21%` wire shrink, `STRESS-V1` `89.6`, and `$0` local `pi_e2e` `15/15` and `10/10` with `0` `PRIN-09` drift).

---

## `r1.4.1` — `2026-12-23` *(Pi-First Front-Page & Documentation Rebuild, Cumulative Benchmark Alignment & Version Sync)*

| Upgrade Impact | Value |
| :--- | :--- |
| **Plugin Re-Sync Required** | **Yes** (`python3 -B scripts/install.py --client pi` updates the native Pi extension metadata to `r1.4.1`; restart `pi` cleanly) |
| **GPU Recalibration Required** | **No** |
| **Breaking Changes** | **None** (zero runtime logic changes in `apprentice/`, `clients/pi/`, or `tests/`) |
| **Migration Notes** | `APPRENTICE_START_HERE.md` is retired into `docs/Quick_Start_and_Setup_Guide.md`; `APPRENTICE_GPU_OPTIMIZATION_GUIDE.md` moved to `docs/Local_GPU_Tuning_Guide.md`. |

### What's New
- **Pi-First Landing Page & Hero Card (`README.md`, `docs/images/apprentice_hero_card.svg`)**: Rebuilt the front page as a linear, scannable Pi-first guide backed strictly by matched whole-suite cumulative totals from `Alchemical-Benchmarks` (`packs/pi_e2e`, `packs/apprentice_local`, `packs/co_residency`), keeping paid cloud USD/quota strictly separated from `$0` local split-compute.
- **Consolidated Documentation & SVG Cleanup**: Folded AI-guided setup into `docs/Quick_Start_and_Setup_Guide.md`, moved and trimmed GPU tuning into `docs/Local_GPU_Tuning_Guide.md`, pruned 4 duplicated legacy chart SVGs in favor of live `Alchemical-Benchmarks` cumulative summaries, and stripped retired micro-slice, v4 headline, and Wave rollout framing across all retained guides.
- **Anti-Drift Enforcement (`docs/PUBLISHED_METRICS.json`, `scripts/check_metrics_drift.py`)**: Added retired micro-slice and v4 tokens to `superseded_stale_tokens`, synced `r1.4.1` version parity across all manifests, and verified `479/479` offline unit tests PASS.

---

## `r1.4.0` — `2026-12-22` *(Public Beta — Native Pi ExtensionAPI Client, Opt-In Async Push & Split-Compute Speculative Review)*

| Upgrade Impact | Value |
| :--- | :--- |
| **Plugin Re-Sync Required** | **Yes** (`python3 -B scripts/install.py --sync-installed` updates wired Antigravity/Pi clients to `r1.4.0`; restart `pi` cleanly after upgrade) |
| **GPU Recalibration Required** | **No** |
| **Breaking Changes** | **None** (generic MCP hosts receive byte-for-byte identical stdio framing; `scripts/install.py --client all` unchanged) |
| **Migration Notes** | None — Pi installs separately via `bash install.sh --client pi` (or `.\install.ps1 -Client pi`) with an isolated `~/.cache/apprentice-pi` cache. |

### What's New
- **Native Pi (`pi-coding-agent`) ExtensionAPI Client (`clients/pi/*.ts`, `--client pi`)**: Direct single-process warm Python NDJSON worker (zero MCP adapter overhead), single-fd `<4 KB` fast-path reads & `offset`-only small slices, line-aware bash output sieving, silent-when-clean `.py`/`.json` post-edit syntax guard (with JSONC exemption), collapsed UI badges, zero-token status bar, and full secret/symlink firewall.
- **Opt-In Async Push Notifications (`apprentice/sprint.py`, `apprentice/mcp_stdio.py`)**: Emits `notifications/apprentice/job_done` (`~5.3 ms` median RTT) strictly when opted in via `APPRENTICE_PUSH_NOTIFICATIONS=1` or `initialize` `capabilities.experimental.apprenticePush`, keeping generic MCP hosts (`antigravity`, `claude`, `cursor`) byte-for-byte silent.
- **Pi-First Async Coordinator & Split-Compute Speculative Review (`clients/pi/async.ts`, `clients/pi/policy.ts`)**:
  - **Track 1 (Explicit `async_job=true`)**: Coalesced zero-poll push-delivery (`<= 3,072 B` cap, bounded fallback poll, manual-collect deduplication, crash-safe cleanup, never interrupts mid-turn).
  - **Track 2 (Split-Compute Speculative Review)**: Fail-closed `isSplitCompute(modelBaseUrl, apprenticeApiUrl)` gate activates debounced (`750 ms`) background GPU reviews on tracked code edits only when primary model and Apprentice run on distinct `host:port` endpoints (Dual-GPU or Cloud+Local). **100% silent when clean (`0` tokens, `0` turns)**; surfaces a compact (`<= 1,200 B`) non-interruptive alert only on verified grounded defects.
- **Core Hardening & GPU Pinning**: Added `APPRENTICE_GPU` VRAM guard & HW-fingerprint scoping, unprobed discrete DRM GPU sandbox guard (`apprentice/gpu_probe.py`, `apprentice/backends.py`), passing test verdict retention in log sieving, and JSONC exemption in `apprentice_review`.
- **Verified**: `476/476` offline unit tests PASS (including `14/14` Pi integration, edge-case torture, and adversarial async tests), `0` portability/boundary findings, `Alchemical-Benchmarks` `r1.4.0` `SHA-256` sealed Dual-Scorecard PASS (`0-GPU` `8/8` `BASE-V1` in `0.50 ms` geomean; `Tier L` `15/15` `BASE-V1`, `84.30` `STRESS-V1`, `+2.93%` efficiency index, `3.57×` Warm-KV), Pi `N=3` refresh (`0.074 ms` `<4 KB` read, `7.96 ms` prewarmed first call, `99.6%` `250 KB` log sieve, `5.72 ms` push RTT, `0` orphans), and live dual-GPU `low`/`medium`/`high` verification (`99.8%` async overlap, `6/6` silent Track 2 reviews, `0` breakage).

---

## `r1.3.0` — `2026-12-16` *(Public Beta — Automatic Output Filtering, Headless CLI & Batch Mode, All-in-One Reviews & Core Speed Overhaul)*

| Upgrade Impact | Value |
| :--- | :--- |
| **Plugin Re-Sync Required** | **Yes** (`python3 -B scripts/install.py --sync-installed` activates automatic noisy-output filtering, faster hooks, and `r1.3.0` metadata) |
| **GPU Recalibration Required** | **No** (optional if switching between single-GPU 2-slot and multi-GPU 3-slot backends) |
| **Breaking Changes** | **None** (`4/4` MCP tools, `26/26` parameters, `AGENTS.md <= 800 B`, `SKILL.md <= 2,300 B`, legacy CLI exit envelopes, and `BASELINE_SEAL.json` preserved) |
| **Migration Notes** | None — existing `validators.json`, `.apprentice.json`, env configs, and local LLM backends remain untouched. |

### What's New
- **Automatic Filtering of Noisy Command & Test Output**: When a terminal command or test suite dumps a wall of logs, Apprentice now trims the clutter automatically in the background—keeping only the real failures, tracebacks, and key summary lines while blocking accidental secret leaks.
- **Folder & Wildcard Browsing on CPU (`0-GPU`)**: You can now point Apprentice at whole folders or glob patterns (like `src/**/*.py`) to map outlines or search symbols across Python, Rust, TypeScript, Go, and Bash in milliseconds—no GPU required.
- **All-in-One Code Reviews**: Run a local GPU bug review, your unit tests, and your custom validators in a single call instead of back-to-back turns, keeping total output tightly capped (`<= 8,800 B`) so replies stay lean even on large multi-file batches.
- **Headless CLI, Batch Runner & Safe Log/Payload Digest ([CLI Guide](docs/CLI_and_Headless_Automation_Guide.md))**: Use Apprentice directly from scripts, CI jobs, or cron tasks with standard `0/1/2` exit codes (`--strict-exit`), explicit GPU policies (`--gpu-policy auto|require|off`), clean JSON/summary/Markdown output, atomic `--output` files, `apprentice batch` (up to `64` read-only jobs from JSON/JSONL/stdin), and `apprentice digest` (safely summarize untrusted logs or text up to `128 KiB` with prompt-injection framing and secret redaction).

### Faster, Smarter & More Reliable
- **Major Under-the-Hood Cleanup & Speed Boost**: Rebuilt Apprentice's internals into a clean, modular 4-layer layout with single-pass file reading, lazy background pools, and ultra-fast hooks (`~73%–75%` faster hook turnaround with zero heavy startup imports).
- **More Reliable Local File Drafting**: Local drafting now follows re-exported functions across modular codebases automatically, prevents accidental imports of private helper modules, and uses a smarter second-pass smoke-test recovery when a generated test fails on the first try.
- **Stronger Security & Hardware Safeguards**: Hardened against sneaky `.gitattributes` command execution, secret/PEM/Unicode-spoof leaks, symlink escapes, and misconfigured validators (now fail-closed). Fixed false low-VRAM warnings in Linux sandboxes where `/dev/dri` is hidden, and improved multi-GPU headroom detection and 3-slot recovery.
- **Verified**: `488/488` offline unit tests PASS, `[BASELINE SEAL OK]`, `0` portability/boundary findings, and `10/10` Wave-4 Tier-L gates + sealed `26`-vector `N=3` `[GATE: PASS]` on both Single-GPU 2-slot B60 (`434.52 s` / `100.0%` grounding, bug recall & first-pass drafts) and Dual-GPU 3-slot (`375.78 s` / `100.0%` grounding, bug recall & first-pass drafts).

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
