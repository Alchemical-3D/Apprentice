<div align="center">

# ⚙️ Apprentice

**Stretch Your Cloud AI Quota — Local File Filtering, Verified Code Reviews & Boilerplate Drafting (Instant on CPU, Scales With a Local GPU)**

Cut billed cloud quota by **up to `43.0%`** (historical paired cloud E2E v4; up to `57.2%` uncached input) and shrink verbose logs, docs, and code outlines by **`87.0%`–`99.6%`** with **`99.8%` live dual-GPU async overlap** — pure Python `3.10+` stdlib, zero `pip` dependencies, zero telemetry.

[![Release](https://img.shields.io/badge/Release-r1.4.0%20Public%20Beta-FF3985.svg?labelColor=1E1E24)](https://github.com/Alchemical-3D/Apprentice/releases/latest)
[![PyPI](https://img.shields.io/pypi/v/apprentice-mcp?color=FF3985&labelColor=1E1E24)](https://pypi.org/project/apprentice-mcp/)
[![Listed on mcpservers.org](https://mcpservers.org/badge.svg)](https://mcpservers.org/servers/alchemical-3d/apprentice)
[![Dependencies](https://img.shields.io/badge/Pure%20Python%203.10%2B-0%20Deps-595959.svg?labelColor=1E1E24)](docs/Quick_Start_and_Setup_Guide.md)
[![OS Support](https://img.shields.io/badge/OS-Windows%20%7C%20macOS%20%7C%20Linux-595959.svg?labelColor=1E1E24)](docs/Quick_Start_and_Setup_Guide.md)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-808080.svg?labelColor=1E1E24)](LICENSE)
[![Ecosystem](https://img.shields.io/badge/By-Alchemical--3D-C90448.svg?labelColor=1E1E24)](https://github.com/Alchemical-3D)

[**🚀 Quick-Start & Setup**](docs/Quick_Start_and_Setup_Guide.md) &nbsp;•&nbsp; [**📊 Quota & Speed Charts**](docs/Benchmarks_and_Savings_Explained.md) &nbsp;•&nbsp; [**🧩 Modularity & Setup**](docs/Modularity_and_Customization_Guide.md) &nbsp;•&nbsp; [**❓ FAQ**](docs/FAQ.md) &nbsp;•&nbsp; [**🏗️ Technical Specs**](ARCHITECTURE.md)

</div>

---

### ⚡ 30-Second Quick Install (`0-GPU` Ready Out of the Box)

**Recommended — Let Your AI Install the Latest Official Release For You:** Clone the latest tagged release (or download the archive from **[GitHub Releases](https://github.com/Alchemical-3D/Apprentice/releases/latest)**), open the folder in your AI editor, and say *"Read [`APPRENTICE_START_HERE.md`](APPRENTICE_START_HERE.md) and set up Apprentice for my machine."* Your assistant verifies you are on a cut release (`Phase 0`), inspects your OS, hardware, and editor setup, handles machine-specific quirks, previews every change with `--dry-run`, and wires everything up safely.

```bash
# Or install the latest official release directly from your terminal (full plugin + rules + hooks):
git clone --branch r1.4.0 https://github.com/Alchemical-3D/Apprentice.git && cd Apprentice
bash install.sh --client antigravity   # or: claude | cursor | pi | generic | all
# Windows PowerShell: .\install.ps1 -Client antigravity   # or: -Client pi
# Standalone MCP stdio server via PyPI: uvx apprentice-mcp
```

*Prefer a no-`git` download? Grab the verified `.tar.gz`/`.zip` archive + `SHA256SUMS.txt` from **[GitHub Releases](https://github.com/Alchemical-3D/Apprentice/releases/latest)**. Preview safely first with `--dry-run` (`-DryRun` on Windows) or remove cleanly anytime with `--uninstall`. Contributors/testers wanting bleeding-edge `main` can omit `--branch r1.4.0`. For **Pi (`pi-coding-agent`)**, run `bash install.sh --client pi` (installs the native ExtensionAPI client with isolated `~/.cache/apprentice-pi` and automatic split-compute background review; restart `pi` cleanly after install/upgrade).*

> [!TIP]
> **Not sure which install method, GPU tier (`0-GPU` / `S` / `M` / `L`), or local server fits your machine?**
>
> Jump to the **[🚀 Quick-Start & Setup Guide](docs/Quick_Start_and_Setup_Guide.md)**—it keeps the short TL;DR install steps at the top and walks through every AI-guided setup question, GPU/VRAM tier, and option underneath.

<p align="center">
  <img src="docs/images/apprentice_hero_card.svg" alt="Apprentice — Stretch Your Cloud AI Quota: Local File Filtering, Verified Code Reviews &amp; Boilerplate Drafting (Instant on CPU, Scales With a Local GPU)" width="100%" />
</p>

---

## 💡 Why Cloud AI Quotas Disappear So Fast

If you use a cloud coding or engineering assistant every day, you have probably watched your usage bar drop halfway through a session. Most of that burn doesn't come from the smart decisions your cloud AI makes, though.

It comes from **grunt work**. Asking a cloud model to locate one function, inspect a messy pull request, or check a broken test normally forces it to swallow whole raw payloads (`50,079 B` code modules or `720 KB` noisy diffs) over and over. Asking it to write routine helper files multiplies that burn, since generated cloud output weighs roughly five times heavier than reading.

**Apprentice** sits right beside your cloud assistant on your own machine and handles that heavy lifting locally first:

1. **Shrinks What Crosses to the Cloud (`86.3%`–`99.4%` Smaller)**: Sends only the exact lines, outlines, or verified answers your assistant needs—and proves every single quote exists verbatim on disk in under `1 ms`.
2. **Instant `0-GPU` Savings on Any Machine**: Pure Python `3.10+` CPU tools trim exact lookups, crash logs, syntax checks, and unit-test receipts in milliseconds—ideal for CPU-only workstations or laptops running on battery. In paired `r1.1.0` live cloud testing on fast models, `0-GPU` cut messy-diff prompt volume by **`-31.0%`** (**`-12.6%`** billed `WTok5x`) while finishing **`12.5%` faster** at `0` GPU calls.
3. **Optional Local GPU Offloading**: Run **`llama.cpp`** (`llama-server`, recommended pinned default), **LM Studio**, **Ollama**, or any local OpenAI-compatible server on a desktop workstation (or a laptop plugged into wall power) to shift fuzzy searches, second-opinion bug reviews (**`100.0%`** bug recall, **`0.0%`** false alarms), routine `30`–`80` line (`Tier M`) or up to `130`-line (`Tier L`) file drafting, and async `deep=True` reasoning (`Tier L`) onto your GPU.
4. **Private & Local-Only**: Runs strictly on local loopback (`127.0.0.1`), makes zero external network calls, and blocks `.env*` secrets, private keys, and raw 3D CAD meshes automatically.

*Wondering how Apprentice trims files without burning your cloud context first? See **[How It Works (FAQ Q1.5)](docs/FAQ.md#q15-how-does-apprentice-trim-context-without-consuming-cloud-context-first)**.*

> [!TIP]
> **Works Automatically Behind the Scenes — Zero GPU Needed to Start**
>
> You do not need a heavy workstation or local LLM server to try Apprentice. Deploy in minutes via the [Quick-Start & Setup Guide](docs/Quick_Start_and_Setup_Guide.md) on **Windows, macOS, or Linux** and keep chatting normally—Apprentice's **`0-GPU` Mode** trims file clutter, crash logs, and bloated test runs starting on Turn 1, and automatically scales up whenever you run **`llama.cpp`**, **LM Studio**, or **Ollama**.

<p align="center">
  <img src="docs/images/chart_quota_shrinkage.svg" alt="Where Your Cloud Quota Actually Goes — Before vs With Apprentice" width="100%" />
</p>

---

## ⚡ Stock Cloud AI vs. With Apprentice

| Everyday Situation | Stock Cloud AI | With Apprentice (`Release r1.4.0` Public Beta) |
| :--- | :--- | :--- |
| **Opening Large Files** | Uploads the whole raw payload (`50,079 B`–`157,753 B`), crowding context and burning quota. | Shrinks reads by **`86.3%`–`99.4%`**, returning only disk-verified answer blocks. |
| **Reviewing a Messy PR** | Ingests lockfiles, docs, and noisy diffs where real bugs easily hide in clutter. | Filters noise first, reviews real code locally, and returns **`1,184 B`–`1,218 B`** of proven bugs (**`100.0%`** recall, **`0.0%`** false alarms). |
| **Running Tests & Crash Logs** | Dumps hundreds of passing lines or repetitive stack traces straight into chat. | Distills logs and tests locally into a `<= 250 B` pass receipt or only the failing tracebacks. |
| **Writing Routine Starter Files** | Burns expensive cloud output (`~5x` input cost) writing boilerplate helpers and test fixtures. | Drafts brand-new `30`–`80` line (`Tier M`) or up to `130`-line (`Tier L`) files locally with syntax + smoke checks (**`9/9`** first-pass, never overwrites existing files). |
| **CPU-Only Rigs & Laptops on Battery** | Forces full cloud prices or drains battery with sluggish local CPU inference. | **`0-GPU` Mode** runs in `7.92`–`23.42 ms` with negligible power draw, shrinking exact reads by **`96.0%`–`99.2%`**—then flips to local GPU when plugged in. |
| **Mixing Fast & Deep Cloud Models** | Treats every model alike, adding local GPU wait time even on fast, cheap cloud tiers. | Keeps instant **`0-GPU`** on Fast Everyday tiers and engages your local GPU on **Deep / Frontier** tiers automatically. |
| **Protecting Secrets & Private Files** | One broad read can dump `.env` tokens, private keys, or raw binary CAD files into chat. | Blocks `.env*`, private keys, symlink escapes, and raw `.step`/`.stl`/`.3mf` meshes at the safety boundary. |

---

## 👥 Built for Both Newcomers & Power Users

### 🌱 Getting Started Without Overhead
Skip quantization tuning, CLI memorization, and Python virtual environments. Apprentice runs on Python's built-in standard library (**zero `pip` installs, zero Docker**) and operates quietly behind your normal chat—start in **`0-GPU` Mode** on whatever workstation or laptop you already have and immediately get cleaner test output and slower quota burn.

### 🛠️ Power Users & Local-AI Builders
Apprentice bends around *your* hardware instead of locking you into one vendor or host-coupled glue. It runs as a **26-module, Wave-free, pure-Python stdlib core** with concise proactive offload contracts (`plugin/rules/AGENTS.md <= 3,500 B`), connects cleanly to **`llama.cpp`**, **LM Studio**, **Ollama**, or any local OpenAI-compatible server, and includes a built-in setup validator & local-model comparator (`apprentice compare-models`) that auto-detects and calibrates your real GPU speed, VRAM headroom, and parallel slots across **NVIDIA**, **Apple Silicon**, **AMD**, and **Intel** on **Windows, macOS, and Linux**. Unplug a laptop onto battery power—or close your local server to game or compile—and it drops smoothly back to `0-GPU` without interrupting your session.

<p align="center">
  <img src="docs/images/chart_zero_gpu_vs_local_gpu.svg" alt="No GPU? No Problem — And What Adding a Local GPU Unlocks" width="100%" />
</p>

---

## 💼 What Apprentice Means for Business & API Pricing

For individuals on fixed monthly plans, Apprentice stretches your usage cap further before you hit rate limits. For **businesses and engineering teams paying per-token API pricing**, those same mechanics turn directly into lower monthly cloud bills across every seat:

- **Slash Recurring Input Spend**: Under pay-per-token APIs, every raw file or diff pasted into a chat gets billed again on subsequent turns. Shrinking code reads by **`86.3%`–`99.4%`** and pull-request reviews by **`95.7%`** removes the bulk of repetitive input token volume before it ever leaves your workstation.
- **Avoid Expensive Cloud Output Rates**: Frontier APIs typically charge roughly five times more for generated output tokens than input reads. Offloading routine `30`–`80` line unit tests, helpers, and fixtures locally saves **`+2,221` to `+2,732` weighted cloud tokens** per file (`100.0%` pass) at zero marginal API cost—cutting live single-task billed `WTok5x` by **`-43.0%`** (`-57.2%` uncached input, `N3`).
- **Measured End-to-End Relief & Live Telemetry**: Across **`486` live daily workstation calls**, Apprentice kept **`+10,034,729` net tokens (`93.7%` net savings)** out of cloud context at **`0.01 s`** median latency (**`99.2%`** line-anchored VRF, `0` error calls). In `r1.4.0` `Alchemical-Benchmarks`, `12`-step `D2D` workflow replay cut cumulative wire by **`-53.3%` to `-53.9%`** and turns by **`-35.3%`**, building on our historical paired live cloud E2E v4 baseline (**`-31.6%` to `-43.0%`** billed `WTok5x`, **`-47.6%` to `-57.2%`** uncached input).
- **Zero Per-Seat Fees & Existing Hardware**: Licensed under **Apache 2.0** with zero middleware subscriptions, Apprentice deploys across existing team workstations (and company laptops on battery or wall power) using pure Python `3.10+` stdlib with zero Admin rights.

---

## 🧩 Modularity: Built to Bend to Your Setup

<p align="center">
  <img src="docs/images/diagram_how_apprentice_works.svg" alt="How Apprentice Works — Modular Local AI Sidecar Architecture" width="100%" />
</p>

- **Scales Across Hardware**: Start with **No GPU (`0-GPU`)**, grow into **Compact (`Tier S`, `~8 GB`, `1` slot)**, unlock multi-file reads, PR reviews, and local drafting on **Workhorse (`Tier M`, `12`–`24 GB`, `2` parallel slots on `1` GPU)**, or scale up to **Powerhouse (`Tier L`, `24+ GB`, `2`–`3` slots)**: asynchronous exclusive deep thinking (`deep=True` on reads & reviews), wide `<= 12`-file diff reviews, and `<= 130`-line brand-new drafts—same install.
- **Portable Across Editors & OS**: Native targets for **Antigravity**, **Pi (`pi-coding-agent` ExtensionAPI)**, **Claude Code**, **Cursor**, and **generic MCP** on **Windows, macOS, and Linux**, with multiple safe setup options in the [Quick-Start & Setup Guide](docs/Quick_Start_and_Setup_Guide.md).
- **Switch GPU Behavior on the Fly**: Default **`auto`** mode adapts by cloud tier, **`ask`** waits for explicit approval, **`0gpu`** pauses the GPU mid-chat, and **`off`** disables hooks and GPU anytime.
- **Bring Your Own Models & Checks**: Pin or block local models in `.apprentice.json`, compare local candidates directly with `apprentice compare-models`, or register private check scripts in `~/.config/apprentice/validators.json` (owner-only chmod permission `0600`).

> [!NOTE]
> **100% Standalone — Pairs Cleanly With [Homunculus](https://github.com/Alchemical-3D/Homunculus)**
>
> Apprentice requires no other tools. If you also use **[Homunculus](https://github.com/Alchemical-3D/Homunculus)** (our open-source drop-in upgrade for project memory, fact-checking, and session handoffs), the two run cleanly side-by-side—Homunculus keeps your project memory sharp while Apprentice protects your cloud quota locally.

---

## ⏱️ Where the Time Savings Show Up

A fair worry with local AI helpers is whether waiting on a local GPU will actually slow your chat down. Apprentice keeps your session snappy by stripping irrelevant lines on CPU first (`20,331` down to `8,643` local tokens) before your GPU even starts, running **two parallel inference slots on a single GPU**, and launching heavy drafts asynchronously in **`~3 ms`** (`2.51`–`3.08 ms`) so your cloud AI keeps moving while the GPU finishes. In our sealed `3`-arm ablation, that cut a **`24.65 s`** raw local read down to **`10.28 s`** after CPU pre-filtering and **`3.46 s` (`7.13×` faster)** with `2` parallel slots on an Intel Arc Pro B60 (and `11.68 s` → **`2.54 s`**, `4.60×` faster, on an AMD RX 9070 XT—working across NVIDIA, Apple Silicon, AMD, and Intel alike; treat published figures as a relative comparison in the current system state as suites evolve alongside the engine).

<p align="center">
  <img src="docs/images/chart_time_and_parallel_savings.svg" alt="Where the Time Savings Come From — Smart Filtering and Parallelism" width="100%" />
</p>

Explore all five visual dashboards, paired live cloud sessions, `33.29`-minute soak numbers, and full provenance in **[📊 Benchmarks & Savings Explained](docs/Benchmarks_and_Savings_Explained.md)**.

---

## 📚 Documentation Index

| Guide | What's Inside |
| :--- | :--- |
| **[1. Quick-Start & Setup Guide](docs/Quick_Start_and_Setup_Guide.md)** | TL;DR install steps across Windows/macOS/Linux (AI-guided via [`APPRENTICE_START_HERE.md`](APPRENTICE_START_HERE.md), terminal scripts, or `uvx`) plus a full walkthrough of every setup question, GPU/VRAM tier (`0-GPU`/`S`/`M`/`L`), local server, and first-session examples. |
| **[2. Benchmarks & Savings Explained](docs/Benchmarks_and_Savings_Explained.md)** | Visual benchmark charts, real session & soak proofs, local model pitfalls, and verified data provenance. |
| **[3. Modularity & Customization Guide](docs/Modularity_and_Customization_Guide.md)** | GPU gate policies (`auto`/`ask`/`off`), `.apprentice.json` rules, model allowlists, private custom validators, and safe rollback. |
| **[4. FAQ](docs/FAQ.md)** | Direct answers on workstations & laptops, API cost savings, verification checks, privacy, and status messages. |
| **[5. Architecture & Module DAG *(Tech Spec)*](ARCHITECTURE.md)** | `26`-module, `8`-layer acyclic portable core, security boundaries, `<= 3,500 B` rules / `26`-param MCP surface, and [Option-A Deferral Ledger](docs/DEFERRED_HOST_OPTIMIZATIONS.md). |
| **[6. Tier Capability Matrix *(Tech Spec)*](TIER_CAPABILITY_MATRIX.md)** | Code-tested tier cutoffs (`0-GPU`/`S`/`M`/`L`/`degraded_offload`) and the `23`-capability gate matrix. |
| **[7. Setup Advisor & Standalone Benchmarks](docs/Benchmarks_and_Savings_Explained.md)** | Run the built-in `~30–60 s` Platform 1 setup & tuning advisor (`python3 -B -m apprentice compare-models --probe` / `--compare A.json B.json`), or clone the optional standalone **`Alchemical-3D/Alchemical-Benchmarks`** ecosystem for Dual-Scorecard (`BASE-V1` + `STRESS-V1`), automated `0`-cloud `D2D` replay, and SVG scorecards. |
| **[8. AI-Guided Update Guide (`APPRENTICE_UPDATE.md`)](APPRENTICE_UPDATE.md)** | 4-wave, compaction-safe AI-guided upgrade workflow (`--inspect`, `--sync-installed`, rollback anchors, and [`CHANGELOG.md`](CHANGELOG.md)). |
| **[9. CLI & Headless Automation Guide](docs/CLI_and_Headless_Automation_Guide.md)** | Full CLI command reference, deterministic `0/1/2` exit codes (`--strict-exit`), `--gpu-policy`, secret-redacted atomic `--output`, `status --check`, `apprentice batch` JSON/JSONL worker, and untrusted-payload `apprentice digest`. |

---

## 📦 How to Get Apprentice & Join the Community

Free and open-source under **Apache License 2.0** ([`LICENSE`](LICENSE))—zero subscriptions, zero telemetry, and full personal and commercial rights.

> [!NOTE]
> **Public Beta (`Release r1.4.0`)**
>
> Core `0-GPU` tools (including directory/glob `outline`/`extract`, dynamic `12–24 KB` scope-scaled wire-envelope capping with `APPRENTICE_WIRE_CAP_BYTES` override, portable host-agnostic hooks, `apprentice compare-models`, and headless CLI `batch`/`digest`), graduated `8 GB` `Tier S` (`4B–8B`, verified at `16K` ctx via the `12`-vector `tier_s_benchmark.py` suite for 1-file GPU reads, 1-file diff critic, and 1-slot async overlap), `Tier M` workhorse features, and `Tier L` capabilities (async-only `deep=True` reads & reviews, compound `gpu+tests+validators` and wide `<= 12`-file GPU diff reviews, and `<= 130`-line brand-new drafts, verified via `476` offline unit tests + built-in Platform 1 `compare-models` advisor + optional standalone `Alchemical-3D/Alchemical-Benchmarks` Dual-Scorecard suite) are live in a single Wave-free `26`-module portable core. `Tier S` bounded drafting remains gated to `Tier M`/`L`, and `read.map` is deferred in favor of deterministic `outline` + `extract`.

- **🚀 Install & Setup**: Apprentice supports **AI-guided interactive setup** (recommended—your AI inspects your machine, explains hardware-specific options, and previews changes safely) as well as **direct terminal installers** across **Windows, macOS, and Linux** with `--dry-run` previews and manifest-tracked uninstall. See the **[🚀 Quick-Start & Setup Guide](docs/Quick_Start_and_Setup_Guide.md)** for complete installation steps.
- **💬 Community & Setup Help**: Join the [**Alchemical-3D Discord**](https://discord.gg/aE49DW2xXe) to ask setup questions, share local GPU benchmark runs, or suggest workflows.
- **🐛 Feedback & Issues**: Open a ticket anytime on the [**GitHub Issue Tracker**](https://github.com/Alchemical-3D/Apprentice/issues).
- **🔗 Ecosystem**: Pairs cleanly with **[🧬 Homunculus](https://github.com/Alchemical-3D/Homunculus)** — explore all of our open-source hardware, 3D printing, and AI projects at **[🧪 Alchemical-3D](https://github.com/Alchemical-3D)**.

---

## 🤝 Workspace Deployment Consulting & Team Workshops

Need hands-on help tuning local-GPU sidecars, privacy boundaries, or hybrid AI workflows across your team? We offer **1-on-1 setup consulting, custom workflow engineering, and interactive workshops** covering both **Apprentice** and **[Homunculus](https://github.com/Alchemical-3D/Homunculus)**:

- **Local-GPU & Hardware Tuning**: Sizing VRAM tiers, picking accurate local models, and configuring safe custom validators across Windows, macOS, and Linux.
- **Quota & Workflow Optimization**: Combining `0-GPU`/GPU offloading with structured project memory to cut cloud spend without losing accuracy.
- **Live Team Workshops**: Practical sessions showing engineers and developers how to get faster, verified results from hybrid local + cloud AI setups.

> 🤝 **Book Consulting or a Workshop**
>
> Reach out at **[we@alchemical3d.net](mailto:we@alchemical3d.net)** or message us in the **[Alchemical-3D Discord](https://discord.gg/aE49DW2xXe)**.

***

> ☕ **Support Open-Source Development on Ko-fi**
>
> Apprentice is free and open-source with zero cost to entry. If it has stretched your AI quota, sped up your workflow, or caught a painful bug, consider [leaving a tip on Ko-fi](https://ko-fi.com/alchemical3d)!
>
> [![Ko-Fi](https://ko-fi.com/img/githubbutton_sm.svg)](https://ko-fi.com/alchemical3d)

***

<div align="center">

<img src="https://raw.githubusercontent.com/Alchemical-3D/Brand/main/assets/svg/Alchemical-3D-Badge-Gradient-PRIMARY-Alchemical-3D-Logo-Gradient-PRIMARY-Transparent-Background.svg" alt="Alchemical-3D Banner" width="38%" />

*"Transmuting ideas into reality, layer by layer."*

*Documentation prepared with AI editorial assistance • Engineered & maintained by [Alchemical-3D](https://github.com/Alchemical-3D).*

</div>

<!-- mcp-name: io.github.Alchemical-3D/apprentice -->
