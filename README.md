<div align="center">

<img src="https://raw.githubusercontent.com/Alchemical-3D/Brand/main/assets/svg/Alchemical-3D-Badge-Gradient-PRIMARY-Alchemical-3D-Logo-Gradient-PRIMARY-Transparent-Background.svg" alt="Alchemical-3D Banner" width="55%" />

# ⚙️ Apprentice (`v3.0.0`)

*"Transmuting ideas into reality, layer by layer."*

**Portable, Self-Calibrating Local LLM Sidecar Plugin — Quota Reduction, Deterministic Line Grounding & Parallel Agile Sprints**

[![Release](https://img.shields.io/badge/Release-v3.0.0-FF3985.svg?labelColor=1E1E24)](#quick-start)
[![Ecosystem](https://img.shields.io/badge/Ecosystem-Alchemical--3D-C90448.svg?labelColor=1E1E24)](https://github.com/Alchemical-3D)
[![OS Support](https://img.shields.io/badge/OS-Windows%20%7C%20macOS%20%7C%20Linux-595959.svg?labelColor=1E1E24)](#quick-start)
[![Dependencies](https://img.shields.io/badge/Dependencies-Pure%20Python%203.10%2B%20Stdlib-FF3985.svg?labelColor=1E1E24)](#quick-start)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-808080.svg?labelColor=1E1E24)](LICENSE.md)

[**🏗️ Architecture & Ceilings**](ARCHITECTURE.md) &nbsp;•&nbsp; [**📊 Proven Quota & Speed Savings**](#proven-quota--speed-savings) &nbsp;•&nbsp; [**🎛️ Auto-Governing Tiers**](#self-calibrating-tiers) &nbsp;•&nbsp; [**🔧 4 Orthogonal Tools**](#the-4-orthogonal-tools) &nbsp;•&nbsp; [**🚀 Quick Start**](#quick-start)

</div>

---

## 🎯 Why Apprentice Exists & Core Goals

Frontier cloud models excel at architecture, multi-step debugging, and nuanced edits, though burning frontier context on large (`>= 4 KB`) log dumps or unfamiliar boilerplate files wastes both quota and conversation headroom. Apprentice (`v3.0.0`) sits beside your cloud model on loopback (`127.0.0.1`) so deterministic CPU fast-paths and your local GPU absorb heavy reading, boilerplate drafting, and first-pass checks before your frontier model touches a single line.

It isn't meant to replace your cloud model, and it adds zero third-party packages or bloated orchestration chains. Instead, it governs every local call under four priority-ordered goals aligned with Alchemical-3D's engineering priority law (`1. Accuracy & Truth > 2. Efficiency > 3. Data Safety > 4. Speed`):

1. **Reduce Quota Usage**: Preserve the `>= 4 KB` offload entry gate via Hybrid H2 (`apprentice_read(mode="auto")`) — routing structural maps and logs to `< 5 ms` `0`-GPU CPU `outline`/`sieve`, direct questions to compact `answer` + zero-zoom `<= 24`-line surgical `snippet`, and multi-file maps to compact single-line wire JSON.
2. **Provide Accuracy Support**: Pair sub-second deterministic CPU checks (`< 250 ms` `ast.parse`, secret scans, and optional Homunculus boundary/doc oracles) plus `< 1 ms` line-anchor and verbatim quote verification against high-precision `warn`/`error`-only Second-Eyes reviews.
3. **Help Models With Simple Tasks**: Default every work tool to fast `STANDARD` (`deep=False`, `reasoning_effort="none"`) for `>= 60`-line unit tests, fixtures, templates, scratch scripts, and log sieving without ceremonial round-trip flags.
4. **Operate in Parallel (Agile-Sprint Architecture)**: Fan out `apprentice_read(tasks=[...])` or launch `async_job=True` reads, drafts, and reviews in the background while your cloud model keeps designing, then collect finished results in one barrier call.

---

## 🏗️ How the Offload Loop Works

Apprentice splits every workflow into a **Route Locally (`0`-GPU CPU or Local LLM) -> Verify Deterministically -> Zero-Zoom / Targeted Edit** loop backed by a Cross-OS advisory GPU lock (`gpu_gate.lock`), content-hash LRU cache, and FIFO batch scheduler:

```mermaid
%%{init: {"theme": "base", "themeVariables": {"darkMode": true, "background": "#1E1E24", "primaryColor": "#282830", "primaryTextColor": "#F5F5F7", "textColor": "#F5F5F7", "tertiaryTextColor": "#F5F5F7", "primaryBorderColor": "#FF3985", "lineColor": "#808080", "secondaryColor": "#363642", "tertiaryColor": "#141417", "edgeLabelBackground": "#141417"}, "flowchart": {"nodeSpacing": 24, "rankSpacing": 30, "curve": "basis", "padding": 12}}}%%
flowchart TD
    Cloud["Frontier Cloud Model"] -->|"Unfamiliar >= 4 KB file or diff"| Gate{{"Apprentice MCP / Hook Router"}}
    Gate -->|"outline / sieve (0-GPU, <5 ms)"| CpuFast["CPU AST Outline & Log Sieve"]
    Gate -->|"answer / map (<= max_slots or async)"| Sprint["Slot-Counting GPU Gate + Ref-Counted gpu_gate.lock"]
    Sprint -->|"Auto-discovered HTTP loopback"| Local["Local LLM (LM Studio / Ollama / llama.cpp)"]
    Local -->|"Compact minified JSON + quotes"| Verifier["<1 ms Grounding + Surgical Snippet"]
    CpuFast -->|"Compact anchored map"| Cloud
    Verifier -->|"Verified map / <=24L snippet"| Cloud
    Cloud -->|"Direct edit or 30-80L zoom"| Edit["Targeted Code / Doc Edit"]
    Edit -->|"Wrap-up Second-Eyes"| Review["apprentice_review (AST + Secrets + warn/error Critic)"]

    classDef brandPink fill:#282830,stroke:#FF3985,stroke-width:2.5px,color:#FFFFFF;
    classDef brandCrimson fill:#282830,stroke:#C90448,stroke-width:2.5px,color:#F5F5F7;
    classDef brandGate fill:#363642,stroke:#FF3985,stroke-width:2px,color:#FFFFFF;
    classDef brandGunmetal fill:#24242B,stroke:#595959,stroke-width:2px,color:#F5F5F7;
    classDef brandSlate fill:#24242B,stroke:#808080,stroke-width:2px,color:#B4B4C0;

    class Cloud,Edit brandPink;
    class Review brandCrimson;
    class Gate brandGate;
    class Sprint,Local brandGunmetal;
    class CpuFast,Verifier brandSlate;
```

> [!NOTE]
> **Why `v3.0.0` Replaced Pre-3.0 Sidecar Designs**
> Earlier `v2.x` monolithic sidecars carried `67` overlapping tool parameters, forced `HIGH`-reasoning reviews, and restrictive `< 25 KB` host-tier byte walls. `Apprentice v3.0` compacts that surface down to `4` orthogonal tools (`[CALC: 8 + 6 + 6 + 5 = 25]` parameters total, `<= 26` hard cap) and `[CALC: 6 + 134 + 308 + 1014 + 643 + 502 + 675 + 1315 + 302 + 435 = 5334]` lines of pure Python `3.10+` stdlib across `10` modules (`<= 5,400` permanent anti-bloat tripwire), letting lightweight CPU and local-GPU calls run concurrently while keeping accuracy locked behind deterministic verification.

---

## 📊 Proven Quota & Speed Savings

Every quota and runtime figure below comes directly from verified repository ceilings, unit test invariants, and recorded live benchmarks on **`100%`-VRAM contained** (`gemma-4-26b-a4b-it`, `49,152` context, `--parallel 2`) and **partial-CPU MoE** (`qwen3.6-35b-a3b`, `49,152` context) loopback setups.

### 1. Structural & Overhead Compression (`v2.6` vs. `v3.0.0`)

| Surface / Metric | Pre-3.0 (`v2.6`) | Apprentice `v3.0.0` | Verified Delta / Ceiling |
| :--- | :--- | :--- | :--- |
| **MCP Tool Surface** | Overlapping monolithic tools (`67` params) | `4` orthogonal tools (`[CALC: 8 + 6 + 6 + 5 = 25]` params) | `[CALC: (67 - 25) / 67 * 100 = 62.7%]` schema parameter reduction |
| **Production Code Footprint** | External multi-script sprawl | `[CALC: 6 + 134 + 308 + 1014 + 643 + 502 + 675 + 1315 + 302 + 435 = 5334]` lines (`10` stdlib modules) | Permanent `<= 5,400`-line hard tripwire (`0` `pip` deps) |
| **Cloud Always-On Rule Tax** | Multi-tier posture banners | `plugin/rules/AGENTS.md` | Hard-capped at `<= 1,800` bytes |
| **On-Demand Skill Runbook** | Extended posture guide | `plugin/skills/apprentice/SKILL.md` | Hard-capped at `<= 3,500` bytes |
| **Deterministic Grounding** | Regex/LLM prose repair loops | Pure-Python quote & `#L` verifier (`verify_grounded_items`) | `< 1 ms` verification target (`"verified"` = location only) |
| **CPU Fast-Paths (`outline`/`sieve`)** | Full GPU inference on every file/log | Pure-Python AST symbol map & streaming log deduplicator (sync & async, single/multi-file/`tasks=[...]`) | `< 5 ms`, `0` GPU, bypasses GPU gate, works offline |
| **Pre-Commit CPU Checks** | Slow external script shells | `ast.parse` + secret scan + optional Homunculus oracles | `< 250 ms` (runs even when local LLM is offline) |
| **Turn-1 Hook Discovery** | Heavy session-start probes | Loopback metadata probe + incremental JSONL delta scan + dynamic KB routing hint | `< 150 ms` (compaction-resilient & spoof-proof) |

### 2. Sprint 5 Empirical A/B Benchmark (`100%`-VRAM `gemma-4-26b-a4b-it`, `49,152` ctx, `--parallel 2`)

| Benchmark Suite / Workload | Pre-Sprint 5 (`HEAD 77b74f9`) | Sprint 5 Final (`5,334` lines) | Measured Improvement |
| :--- | :--- | :--- | :--- |
| **Pure-Stdlib Test & Sandbox Suite** | `48` unit tests (`5` files) | `[CALC: 20 + 7 + 9 + 7 + 20 = 63]` unit tests (`5` files) | `+15` suites, `100.0%` `>= 2x` modified-line runtime coverage, `19/19` `+faults` caught |
| **Foreground Read During Async Draft (`B2.1`)** | `fg_read_unblock_s` `14.97` (`total_wall_s` `15.322`) | **`fg_read_unblock_s` `3.378`** (`total_wall_s` `11.263`) | **`[CALC: 14.97 / 3.378 = 4.43]`x faster** FG unblock via slot-counting gate |
| **2 Independent Async Reads (`B2.2`)** | `1.00x` overlap (`wall_s` `16.894`) | **`1.99x` overlap** (`wall_s` `15.805`, `100.0%` / `100.0%` VRF) | True cross-submit dual-slot parallelism |
| **Async Read + Async Review (`B2.3`)** | `0.99x` overlap (`wall_s` `15.555`) | **`1.69x` overlap** (`wall_s` `13.765`) | Concurrent read + review without serialization |
| **Cold `backends.py` Map (`B1.4`)** | `wall_s` `14.37` (`2` chunks, `37,091 B`) | **`wall_s` `16.258`** (`1` chunk, `50,784 B`, `100.0%` VRF) | Zero split even at `[CALC: (50784 - 37091) / 37091 * 100 = 36.9%]` larger file (`13,556` net tok saved) |
| **Structural `auto` Code Query (`B1.3`)** | `wall_s` `14.779` GPU (`2` chunks) | **`wall_s` `0.01` 0-GPU `outline`** (`100.0%` VRF) | **`[CALC: 14.779 / 0.01 = 1477.9]`x faster** (`13,017` net tok saved) |
| **Targeted `30,880 B` Zero-Zoom Snippet (`B1.6`)** | `wall_s` `6.162`, `has_snippet: false` (`26,516 B`) | **`wall_s` `6.884`, `has_snippet: true`** (`30,880 B`, `100.0%` VRF) | Lifts `15,360 B` snippet wall on targeted `<= 2`-item reads (`8,318` net tok saved) |
| **Async -> Sync Cache Reuse (`B1.8`)** | `wall_s` `2.272` (`cached: false`) | **`wall_s` `0.003` (`cached: true`, `100.0%` VRF)** | Shared cache key across sync/async callers |
| **2-Phase Salted `calibrate` (`B3`)** | `600.0 tok/s` (unmeasured seed), `bpt=2.80` | **`4,053.9 tok/s`** (`calibrate_s` `4.566`), `bpt=2.66` | Measures true prefill + tokenizer density; `1 -> 2` slot recovery after `5` fast calls |
| **Review + `25,175 B` Untracked Module (`B4.2`)** | `unreviewed_files: ["new_parser.py"]` (`1` finding) | **`wall_s` `2.552`**, `unreviewed_files: []` (`2` findings, `100.0%` VRF) | Caught `eval()` arbitrary code execution in `25,175 B` untracked module |
| **6–32 GB Tier & KV Matrix (`B5`)** | `11/14` tier match | **`14/14` tier match (`kv_safe_all=True`)** | Accurate `e2b`/`e4b` -> `S`, `>=30B@49K` & `>=24B@65K` -> `L` |
| **Offloaded-MoE Backoff Guard (`B6`)** | `slots_after_1_oversized_to: 1`, `safe_chunk: 0` | **`slots_after_1_oversized_to: 2`, `safe_chunk: 2,048`** | Multi-slot 2-Law timeout classification shrinks chunk first, steps slots `-1` on 2nd timeout |

### 3. Historical Offloaded-MoE Offload Telemetry (`Tier M` / `qwen3.6-35b-a3b`, `49,152` ctx)

| Workload / Benchmark | Scope / Chunks | Cloud Baseline vs. Saved Tokens | Proven Token Savings | Wall-Clock & Grounding |
| :--- | :--- | :--- | :--- | :--- |
| **Log / Telemetry Extraction** | `telemetry.jsonl` (`1` chunk) | `3,513` baseline -> `2,620` saved | **`[CALC: 2620 / 3513 * 100 = 74.6%]` saved** | `elapsed_s` `25.624` (`10` verified / `0` flagged); `mode="sieve"` runs `< 5 ms` CPU |
| **Docs Pair Mapping** | `README.md` + `ARCHITECTURE.md` (`1` chunk) | `4,240` baseline -> `3,232` saved | **`[CALC: 3232 / 4240 * 100 = 76.2%]` saved** | `elapsed_s` `50.954` (`7` verified / `3` flagged) |
| **Multi-Module Code Map** | `3` core modules (`3` chunks) | `24,100` baseline -> `21,398` saved | **`[CALC: 21398 / 24100 * 100 = 88.8%]` saved** | `elapsed_s` `179.131` (`14` verified / `4` flagged) |
| **Full Subsystem Audit Map** | `6` core modules (`9` chunks) | `50,693` baseline -> `44,083` saved | **`[CALC: 44083 / 50693 * 100 = 87.0%]` saved** | `elapsed_s` `280.659` (`45` verified / `5` flagged) |
| **4-Call Aggregate Offload** | `14` chunks across `4` `apprentice_read` runs | `[CALC: 3513 + 4240 + 24100 + 50693 = 82546]` -> `[CALC: 2620 + 3232 + 21398 + 44083 = 71333]` saved | **`[CALC: (2620 + 3232 + 21398 + 44083) / (3513 + 4240 + 24100 + 50693) * 100 = 86.4%]` cloud tokens saved** | Cloud zoomed natively only on mapped `#L` slices |

> [!IMPORTANT]
> **How Honest Net & Quota-Weighted Accounting Works (`apprentice/core.py`, `apprentice/sprint.py`)**
> Apprentice reports honest net savings (`net_tokens_saved`) and quota-weighted savings (`weighted_tokens_saved`) without fabricating round percentages. Each read/review uses a calibrated `3.5 B/tok` native baseline minus compact MCP wire response bytes, tool-call overhead (`75` sync / `160` async), and expected follow-up zoom (`0` for `sieve`, `review`, or `answer` with verbatim `snippet`; `min(native, 450)` for `map`/`outline`). Verified `apprentice_draft` (`ok`) weights avoided cloud output tokens at `5x` (`0` on `needs_review`). `PreInvocation` hooks surface a 2-line **`Conv:`** (full conversation across compactions) + **`Since Last Report:`** (incremental calls, net tokens, and GPU seconds) ledger.

---

## 🎛️ Self-Calibrating Tiers (`Any Model, Any GPU`)

Apprentice doesn't hardcode model names or GPU drivers. On startup, `discover_backend()` probes loopback endpoints (**LM Studio** `:1234` via `/api/v1/models` -> `/api/v0/models`, **Ollama** `:11434`, **llama.cpp** `:8080`, or `APPRENTICE_API_URL`), reads authoritative metadata (`params_string` / `parameter_size`, `size_bytes`, `num_experts`, `offload_kv_cache_to_gpu`, `kv_is_unified`, `capabilities.reasoning`, and server `parallel` / `total_slots`), classifies the active capability tier, and self-calibrates `pp_tok_s` (`50–12,000 tok/s`), `tg_tok_s`, and `bytes_per_token` via a 2×2 linear solver, monotonicity KV-cache guard, and 2-phase salted `calibrate`:

| Auto Tier | Classification Rule (`apprentice/backends.py`) | Scale-Invariant 2-Law Context Math (`apprentice/planner.py`) | Concurrency | Allowed Workload |
| :--- | :--- | :--- | :---: | :--- |
| **Tier S (`Compact`)** | `ctx <= 12,288` OR `params <= 9B` (dense/edge incl. `e2b`/`e4b`) OR unknown params with `ctx <= 16,384` | Bounded `0.06` safety margin (`384–2,048` tok), `0.18` output (`512` floor `< 8192`, else `1,024–2,048`), draft cap `2,048` (`3,072` at `>= 16384`), untracked `16,384 B` / diff `65,536 B` | `1` slot (`1,000 pp / 55 tg` seed) | Fast `STANDARD` extraction, CPU `outline`/`sieve`, logs, diffs, stubs. `deep=True` -> `handoff_to_cloud`; Second-Eyes nudges OFF. |
| **Tier M (`Standard`)** | `12B–35B` dense/MoE with `ctx > 12,288` (default when not `S` or `L`) | Law 1 Memory (`kv_is_unified`-aware per-slot share) + Law 2 Time (`(pp / slot_div) * 20.0`, `30.0` single-shot); `deep` `0.22` output (`2,048–8,192`) & `0.85` chunk factor; untracked `32,768 B` / diff `163,840 B` | `2` default (honors server `parallel <= 4`; `1` `deep`; `1,600 pp / 55 tg` seed) | Concurrent slot-counting sprints, Mini-Contract drafting (`3,584` cap), `STANDARD` or opt-in `deep` reviews. |
| **Tier L (`Heavy`)** | `(ctx >= 49,152 and >= 30B non-MoE)` OR `(ctx >= 65,536 and >= 24B)` | Same 2-Law scaling across `65,536` to `1,048,576` ctx without artificial ceilings (`<= 32` chunks); untracked `65,536 B` / diff `327,680 B` | `3` default (up to `4`; `1` `deep`; `1,400 pp / 45 tg` seed) | High-concurrency sprints and single-shot `deep=True` cross-file audits locally. |

If a local model hits a chunk timeout or multi-slot contention, Apprentice applies a **60% decode-noise-gated prefill servo** (with `6s–22s` dynamic sync margin and `25s`/`90s` timeout floors) and records a `900s`-expiring `safe_chunk_tokens` / `timeout_ceiling` and gradual `-1` slot step-down, automatically stepping slots back up `+1` every `5` consecutive fast calls (or immediately via `apprentice_runtime(action="calibrate")`).

### Recommended Full-VRAM Starting Points (GPU Memory Pools)

Apprentice's primary deployment target is **full-VRAM contained local models** (no CPU layer offloading) across `6 GB` through `32 GB` GPU memory pools so starting configurations behave predictably without manual offload tuning. Voluntary partial-CPU MoE offloading remains supported as a secondary mode via rapid downward prefill snap-down (`alpha=0.70`) and Law-2 time clamping (`13,500` single-shot at `450 tok/s`), though tuning offload splits is left to the operator.

| GPU VRAM Pool | Auto Apprentice Tier | Starting Preset (Model / Quant / Context / KV / Slots) | Validation Status |
| :--- | :---: | :--- | :--- |
| **`6 GB` VRAM** | **Tier S** (`1` slot, `deep=False`, Second-Eyes OFF) | `[TBD: verified_6gb_vram_model_preset]` | Planned developmental check (deterministic `B5` verified: `8,192` / `16,384` ctx, `2,048` / `3,072` draft out) |
| **`8 GB` VRAM** | **Tier S** (`1` slot, `deep=False`, Second-Eyes OFF) | `[TBD: verified_8gb_vram_model_preset]` | Planned developmental check (deterministic `B5` verified: `16,384` / `24,576` ctx, `e4b -> S`, `3,072` draft out) |
| **`12 GB` VRAM** | **Tier M** (`2` slots via `config.parallel` + unified-KV guard) | `[TBD: verified_12gb_vram_model_preset]` | Planned developmental check (deterministic `B5` verified: `16,384` / `32,768` ctx, `3,584` draft out, Ollama non-unified KV) |
| **`16 GB` VRAM** | **Tier M** (`2` slots, `deep=True`) | `gemma-4-26b-a4b-it` (`UD-IQ4_NL`, `49,152` ctx, Flash Attention `on`, `q8_0` K/V cache, `--parallel 2`, `numCpuExpertLayersRatio: 0`) | **Verified** (`4,053.9 tok/s` calibrated prefill, `4.43x` faster FG unblock, `1.99x` dual-slot overlap, `14.850 GiB` peak VRAM) |
| **`24 GB` VRAM** | **Tier M / L** (`2`–`3` slots via `config.parallel` + unified-KV guard) | `[TBD: verified_24gb_vram_model_preset]` | Planned developmental check (deterministic `B5` verified: `>=30B@49K` & `>=24B@65K -> L`) |
| **`32 GB` VRAM** | **Tier L** (`3`–`4` slots, `deep=True`) | `[TBD: verified_32gb_vram_model_preset]` | Planned developmental check (deterministic `B5` verified: `98,304` / `131,072` ctx, `3,584` draft out) |

---

## 🔧 The 4 Orthogonal Tools (`Zero Overlap`)

| Tool | Single Responsibility & Key Parameters | Default Execution |
| :--- | :--- | :--- |
| **`apprentice_read`** | Hybrid H2 reader (`mode="auto|answer|map|outline|sieve"`) preserving `>= 4 KB` offload with `< 5 ms` 0-GPU CPU `outline`/`sieve`, size-adaptive item caps (`2`/`3`/`5`/`7`), zero-zoom `<= 24`-line surgical `snippet`, E-4 content-hash LRU cache, and `tasks=[...]` parallel fan-out. | Fast `STANDARD` (`mode="auto"`, `deep=False`, `async_job=False`) |
| **`apprentice_draft`** | Stage new `>= 60`-line standalone tests, fixtures, templates, or scratch scripts outside live repos (`target_file`, `prompt`, `context_files`, `repo`, `smoke_cmd`). Runs syntax check + `smoke_cmd` + 1 context-aware self-heal pass and returns an AST `outline` on `ok`. | Fast `STANDARD` (`async_job=True` default) |
| **`apprentice_review`** | Second-Eyes verification (`repo`, `files`, `include_git_diff=True`, `focus`, `deep`). Runs `< 250 ms` CPU checks (`ast.parse`, secret scan, optional Homunculus boundary/doc oracles) first, then a high-precision `warn`/`error`-only local critic (`<= 6` findings, `info` suppressed). | Fast `STANDARD` (`deep=False`, `async_job=True` default) |
| **`apprentice_runtime`** | Inspect live `status` + honest 2-line `conversation_ledger`, barrier-wait `collect` (`wait_seconds <= 50`), list `jobs`, micro-probe `calibrate`, or execute `user_confirmed=True` lifecycle (`start`, `load`, `unload`, `stop`). | Instant / Barrier (`action="status"`) |

> [!TIP]
> **Mini-Contract for `apprentice_draft`**
> When offloading new `>= 60`-line tests, fixtures, templates, or scratch scripts, pass a compact Mini-Contract: **(1)** `#Lstart-Lend` interface slices + a short repo style header in `context_files`, **(2)** hard constraints (stdlib/framework, temp isolation, no network or sleeps), **(3)** `3–6` numbered acceptance cases in `prompt`, and **(4)** a deterministic `smoke_cmd` such as `["-m", "unittest"]` or `["--self-test"]`.

---

## 🛡️ Safety Firewalls & Lifecycle Hooks

Apprentice enforces fail-closed local guardrails in pure Python (`apprentice/safety.py` and `apprentice/hook.py`):

- **Loopback-Only Endpoints**: Refuses any non-HTTP or non-loopback inference URL (only `127.0.0.1`, `localhost`, and `::1` are permitted), disables HTTP proxies and redirects on loopback calls.
- **`ZERO_ADHOC_CAD_PARSING`**: Blocks raw `.step`, `.stp`, `.stl`, `.3mf`, `.iges`, `.igs`, and `.fcstd` mesh/CAD files from ad-hoc LLM reading.
- **Credential, CWD & Repo Escape Firewall**: Blocks `.env*`, `.pem`, `.key`, `.p12`, `.pfx`, `.kdbx`, `.netrc`, `.git-credentials`, `id_rsa`/`id_ed25519` private keys, `.json`/`.yaml`/`.toml`/`.ini`/`.cfg` files flagged with `secret`, `oauth`, `token`, or `credential` markers (exempting only exact `tokenizer.json` / `tokenizer_config.json`), symlink escapes outside the target repo or cwd, and configurable `forbidden_segments`.
- **Isolated Draft Staging**: Staging directories stay outside live Git repositories, refuse symlinked parents/outputs, and refuse bare `/`, `$HOME`, or system temp roots (`TMPDIR`).
- **Compaction-Resilient Portable Hooks (`SessionStart`, `PreInvocation`, `PreToolUse`)**: Re-syncs the 2-line `Conv:` + `Since Last Report:` ledger across compactions (`CHECKPOINT` / `compact_boundary`), suppresses no-op idle timer spam, supports `APPRENTICE_LEDGER=off|homunculus|auto` for non-Homunculus hosts, nudges on unmapped `>= 4 KB` code reads / `>= 60`-line drafts / unreviewed edits, and blocks raw `curl`/`wget` inference calls to `:1234`, `:11434`, or `:8080`.

---

## 🚀 Quick Start

Zero `pip install`, zero virtual environments, and zero hardcoded paths — runs on **pure Python `3.10+` stdlib**:

### 1. Install the Plugin & Verify Backend Discovery

```bash
# Linux / macOS — installs plugin to ~/.gemini/config/plugins/apprentice (zero-churn parity)
bash install.sh

# Windows PowerShell
.\install.ps1

# Run all 63 pure-stdlib unit tests & verify live backend auto-discovery
python3 -B -m unittest discover -s tests -v
python3 -B -m apprentice status
```

### 2. CLI Commands (`python3 -B -m apprentice <command>`)

```bash
# Micro-calibrate live prefill/decode speed (tok/s)
python3 -B -m apprentice calibrate

# Map, answer, outline (0-GPU), or sieve logs (0-GPU) into compact anchored JSON
python3 -B -m apprentice read --mode auto --task "Summarize tool schemas" --file apprentice/mcp_stdio.py

# Draft an isolated script with deterministic smoke verification
python3 -B -m apprentice draft --target-file test_example.py --prompt "Verify parser edge cases" --smoke-cmd "--self-test"

# Run Second-Eyes CPU + local warn/error critic review on working-tree changes
python3 -B -m apprentice review --repo .
```

### 3. Generic MCP Client Configuration (Cursor / Claude Code / Stdio Hosts)

`install.sh` and `install.ps1` render `plugin/mcp_config.json.template` and `plugin/hooks.json.template` automatically. For any standalone MCP stdio host, point it to `python3 -B -m apprentice mcp` with `PYTHONPATH` set to your cloned repo path:

```json
{
  "mcpServers": {
    "sidecar": {
      "command": "python3",
      "args": ["-B", "-m", "apprentice", "mcp"],
      "env": {
        "PYTHONPATH": "/path/to/Apprentice"
      }
    }
  }
}
```

### 4. Environment Overrides & `.apprentice.json`

| Variable / Config Key | Purpose |
| :--- | :--- |
| `APPRENTICE_API_URL` | Pin a specific loopback URL (e.g., `http://127.0.0.1:11434/v1`). |
| `APPRENTICE_BACKEND` | Pin backend (`auto`, `lmstudio`, `ollama`, `llamacpp`, `openai_compat`). |
| `APPRENTICE_MODEL` | Pin a specific loaded model ID (default: auto-adopt active loaded model). |
| `APPRENTICE_TIER` | Override auto-detected tier (`S`, `M`, or `L`). |
| `APPRENTICE_CTX` | Fallback context length when an endpoint omits `context_length`. |
| `APPRENTICE_SLOTS` | Override concurrent worker slots (`1–4`). |
| `APPRENTICE_CACHE_DIR` | Override cache directory (default: `~/.cache/apprentice`). |
| `APPRENTICE_LEDGER` | Control hook Ledger instruction formatting (`auto`, `homunculus`, or `off`). |
| `APPRENTICE_ALLOW_PATHS` | Comma-separated extra directories permitted outside cwd when `repo` is omitted. |
| `APPRENTICE_FORBIDDEN_SEGMENTS` | Comma-separated extra directory names blocked by the safety firewall (also supported via `forbidden_segments` / `forbidden_dirs` in repo `.apprentice.json` or `.homunculus.json`). |
| `APPRENTICE_PYTHON` | Override `python3` binary path used by `install.sh`. |
| `APPRENTICE_CMD_START` / `_LOAD` / `_UNLOAD` / `_STOP` | Optional shell commands invoked by `apprentice_runtime` lifecycle actions when `user_confirmed=True` (allowlisted executables, `shell=False`). |
| `HOMUNCULUS_ROOT` | Optional path to a Homunculus install to enable `audit_data_boundary.py` and `audit_repo_docs.py` inside `apprentice_review`. |

---

## 📁 Repository Index

| Path | Purpose |
| :--- | :--- |
| [`ARCHITECTURE.md`](ARCHITECTURE.md) | Pillar treaties, 10-module layout, and anti-bloat ceilings (`<= 5,400` permanent hard tripwire) |
| [`apprentice/`](apprentice/) | Pure-stdlib engine (`core.py`, `backends.py`, `planner.py`, `grounding.py`, `sprint.py`, `safety.py`, `mcp_stdio.py`, `hook.py`, `__main__.py`) |
| [`plugin/`](plugin/) | Portable `plugin.json`, `rules/AGENTS.md` (`<= 1,800` B), `skills/apprentice/SKILL.md` (`<= 3,500` B), and MCP/hook templates |
| [`tests/`](tests/) | `5` test suites (`[CALC: 20 + 7 + 9 + 7 + 20 = 63]` deterministic unit tests covering backends, 16-scenario calibration stress, grounding, 2-Law KV scaling, Hybrid H2 modes, MCP/hooks, safety, and slot-counting concurrency) |
| [`install.sh`](install.sh) / [`install.ps1`](install.ps1) | Zero-churn POSIX and Windows installers |

---

## 🤝 Community, Support & License

- **License**: Licensed under the **Apache License 2.0** — see [LICENSE.md](LICENSE.md) for details.
- **Community & Feedback**: Join the [Alchemical-3D Discord](https://discord.gg/aE49DW2xXe) to discuss local model setups, tier tuning, or open an issue on [GitHub](https://github.com/Alchemical-3D/Apprentice).

***

> ☕ **Did you find this project helpful?**
>
> My projects are open-source and free for the community. If you've enjoyed my designs and want to support my work, consider [leaving me a tip on Ko-fi](https://ko-fi.com/alchemical3d)!
>
> [![Ko-Fi](https://ko-fi.com/img/githubbutton_sm.svg)](https://ko-fi.com/alchemical3d)

***
*Documentation prepared with AI editorial assistance • Engineered & maintained by Alchemical-3D.*
