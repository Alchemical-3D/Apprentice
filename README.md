<div align="center">

<img src="https://raw.githubusercontent.com/Alchemical-3D/Brand/main/assets/svg/Alchemical-3D-Badge-Gradient-PRIMARY-Alchemical-3D-Logo-Gradient-PRIMARY-Transparent-Background.svg" alt="Alchemical-3D Banner" width="55%" />

# ⚙️ Apprentice (`v5.0.0`)

*"Transmuting ideas into reality, layer by layer."*

**Stop Burning Your Cloud AI Quota on File Reading & Repetitive Grunt Work — A Modular Local Helper That Runs on Any Laptop Today and Scales Automatically When You Add a GPU**

[![Status](https://img.shields.io/badge/Status-Public%20Beta-C90448.svg?labelColor=1E1E24)](#how-to-get-apprentice--join-the-community)
[![Release](https://img.shields.io/badge/Release-v5.0.0-FF3985.svg?labelColor=1E1E24)](docs/Quick_Start_and_Setup_Guide.md)
[![Ecosystem](https://img.shields.io/badge/Ecosystem-Alchemical--3D-C90448.svg?labelColor=1E1E24)](https://github.com/Alchemical-3D)
[![OS Support](https://img.shields.io/badge/OS-Windows%20%7C%20macOS%20%7C%20Linux-595959.svg?labelColor=1E1E24)](docs/Quick_Start_and_Setup_Guide.md)
[![Dependencies](https://img.shields.io/badge/Dependencies-Pure%20Python%203.10%2B-595959.svg?labelColor=1E1E24)](docs/Quick_Start_and_Setup_Guide.md)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-808080.svg?labelColor=1E1E24)](LICENSE.md)

[**🚀 Quick-Start Guide**](docs/Quick_Start_and_Setup_Guide.md) &nbsp;•&nbsp; [**📊 Quota & Speed Charts**](docs/Benchmarks_and_Savings_Explained.md) &nbsp;•&nbsp; [**🧩 Modularity & Setup**](docs/Modularity_and_Customization_Guide.md) &nbsp;•&nbsp; [**❓ Layman's FAQ**](docs/FAQ.md) &nbsp;•&nbsp; [**🏗️ Technical Specs**](ARCHITECTURE.md)

</div>

---

> [!TIP]
> **Works Automatically Behind the Scenes — Zero GPU Required to Start**
> You do not need a heavy workstation or a local LLM server to try Apprentice. Run one short install script on **Windows, macOS, or Linux** and keep chatting with your AI assistant normally. Apprentice's built-in **0-GPU Mode** starts trimming file clutter, log spam, and bloated test logs immediately on Turn 1—and if you later open **LM Studio**, **Ollama**, or **llama.cpp**, Apprentice detects your local GPU and scales up on its own.

---

## 💡 Why Cloud AI Quotas Disappear So Fast

If you use a cloud coding or engineering assistant every day, you have probably hit that frustrating wall where your usage bar drops like a rock halfway through a session. Most of that burn doesn't come from the smart decisions your cloud AI makes, though.

It comes from **grunt work**. Asking a cloud AI to find one function, inspect a messy pull request, or check why a test failed normally forces it to swallow whole payloads (`50,079 B` code modules or `720 KB` noisy diffs) and huge log dumps over and over. Worse yet, when you ask a cloud model to write routine helper scripts or unit tests, every generated line counts as expensive cloud output (weighted roughly five times heavier than reading).

**Apprentice** sits quietly right beside your cloud assistant on your own computer and handles that heavy lifting locally first:

1. **Shrinks What Crosses to the Cloud (`86.3%`–`99.4%` Smaller Reads)**: Instead of shipping whole files to a cloud API, Apprentice pulls out the exact lines, outlines, log errors, or verified answers your assistant actually needs—and proves every single quote exists verbatim on disk before handing it back.
2. **Starts Instantly With Zero GPU (`0-GPU` Mode)**: Pure Python `3.10+` CPU tools handle exact lookups, code maps, log cleanup, syntax checks, and short unit-test receipts in milliseconds on any laptop. In paired live cloud testing on fast cloud models, `0-GPU` alone cut weighted cloud token usage by **`-30.6%`** while finishing **`8.9 s` faster** than stock cloud AI.
3. **Unlocks Deep Local GPU Offloading When You Want It**: Connect **LM Studio**, **Ollama**, or **llama.cpp** on your own machine and Apprentice shifts fuzzy conceptual searches, second-opinion bug reviews (**`100.0%`** bug recall with **`0.0%`** false alarms), and routine `30`–`80` line file drafting onto your local GPU.
4. **Protects Your Privacy & Prevents Hallucinations**: Everything runs strictly on local loopback (`127.0.0.1`), never calls external servers, blocks `.env` secrets, SSH keys, and raw 3D CAD files, and checks every local model claim against disk in under `1 ms`.

<p align="center">
  <img src="docs/images/chart_quota_shrinkage.svg" alt="Where Your Cloud Quota Actually Goes — Before vs With Apprentice" width="100%" />
</p>

---

## ⚡ Stock Cloud AI vs. With Apprentice (`At a Glance`)

| Everyday Situation | Stock Cloud AI Setup | With Apprentice (`v5.0.0` Public Beta) |
| :--- | :--- | :--- |
| **Opening Large Code or Doc Files** | Sends the entire raw payload (`50,079 B`–`157,753 B`) into your cloud chat context, burning quota and crowding memory. | Trims the payload by **`86.3%`–`99.4%`**, sending back only the line-verified answer blocks that actually matter. |
| **Reviewing a Messy Pull Request** | Uploads massive diffs, lockfiles, and noisy docs—making your cloud model wade through clutter and risk missing bugs. | Filters out noise first, reviews real code changes locally, and returns a compact **`1,207 B`–`1,235 B`** list of proven bugs (**`100.0%`** recall, **`0.0%`** false alarms). |
| **Running Tests & Reading Crash Logs** | Dumps hundreds of passing lines or repetitive stack traces straight into your chat window. | Distills logs and unit tests locally into a tiny pass receipt (`<= 250 B`) or only the exact failing tracebacks. |
| **Writing Routine Tests & Starter Files** | Burns expensive cloud output quota (`~5x` input cost) writing boilerplate helpers and test fixtures. | Drafts brand-new `30`–`80` line files locally, runs syntax and smoke tests, and never overwrites existing files (**`9/9`** first-pass). |
| **Working on an Everyday Laptop (No GPU)** | Forces you to pick between paying full cloud prices or running a sluggish local model on CPU. | **`0-GPU` Mode** runs in milliseconds on pure CPU (`2.79`–`28.51 ms`), shrinking exact reads by **`96.0%`–`99.2%`** with zero setup. |
| **Using Both Fast & Deep Cloud Models** | Treats every model the same, wasting slow local GPU waits when you're already on a fast, cheap cloud tier. | Automatically adapts: keeps instant **`0-GPU`** active on Fast Everyday models, and engages your local GPU on **Deep / Frontier** cloud models where quota savings matter most. |
| **Protecting Secrets & Private Files** | One careless command can dump `.env` tokens, private keys, or huge binary CAD files into a chat log. | Blocks `.env*`, private keys, symlink escapes, and raw `.step`/`.stl`/`.3mf` CAD meshes at the safety boundary. |

---

## 👥 Built for Both First-Time AI Users & Power Users

### 🌱 If You're Newer to AI Coding Tools
You don't need to learn local model quantization, memorize tool flags, or fight with Python virtual environments. Apprentice installs with **zero `pip` packages and zero Docker containers** using Python's built-in standard library.

Once installed, it stays out of your way and helps automatically while you chat normally. Start on **`0-GPU` Mode** today on whatever laptop you already have—you will immediately see shorter reads, cleaner test output, and slower quota burn without configuring a single GPU setting.

### 🛠️ If You're an Experienced Builder or Local-AI Tinkerer
Apprentice was engineered so it bends around *your* hardware instead of locking you into one vendor or giant prompt file. It keeps its always-on cloud prompt tax tiny (**`<= 800 B`**), connects cleanly to **LM Studio**, **Ollama**, or **llama.cpp**, and automatically benchmarks your GPU's real speed, VRAM headroom, and parallel slot count.

Whether you run a compact `8 GB` card, a `16 GiB` AMD Radeon, a `24 GiB` Intel Arc, an NVIDIA GPU, or Apple Silicon, Apprentice adjusts its chunk sizing, parallel workers, and safety fallbacks dynamically. If you unload your local model to play a game or run a heavy compile, it doesn't crash your chat—it drops smoothly back to `0-GPU` and picks right back up when your GPU is free again.

<p align="center">
  <img src="docs/images/chart_zero_gpu_vs_local_gpu.svg" alt="No GPU? No Problem — And What Adding a Local GPU Unlocks" width="100%" />
</p>

---

## 🧩 Modularity: How Apprentice Bends to Your Needs

Apprentice is designed as a modular toolkit rather than a rigid all-or-nothing service. You decide how much or how little of it runs at any point in time:

<p align="center">
  <img src="docs/images/diagram_how_apprentice_works.svg" alt="How Apprentice Works — Modular Local AI Sidecar Architecture" width="100%" />
</p>

- **Choose Your Hardware Level (Zero Lock-In)**: Start with **No GPU (`0-GPU`)**, grow into a **Compact GPU (`Tier S`, `~8 GB` VRAM)**, unlock multi-file reads, bug reviews, and local drafting on a **Workhorse GPU (`Tier M`, `12`–`24 GB` VRAM)**, or scale up to **3-slot Powerhouse hardware (`Tier L`, `24`–`32+ GB` VRAM)**—all with the exact same installation.
- **Choose Your AI Editor & Operating System**: Native installer targets for **Antigravity**, **Claude Code**, **Cursor**, and **generic MCP** clients across **Windows**, **macOS**, and **Linux** (`install.sh` / `install.ps1`).
- **Switch GPU Behavior on the Fly**: Default **`auto`** mode keeps `0-GPU` on everywhere and engages your local GPU automatically on Deep / Frontier cloud tiers. Prefer manual approval? Set `APPRENTICE_GPU_GATE=ask`. Want pure CPU mode while gaming or on battery? Pause the GPU mid-chat (`0gpu`) or shut everything down (`off`) anytime.
- **Bring Your Own Checks & Model Preferences**: Pin favorite local models or block slow ones via `.apprentice.json`, register your own private lint/check scripts inside user-owned `~/.config/apprentice/validators.json` (never trusting untrusted repo configs), or roll back feature waves cleanly with one setting.

> [!NOTE]
> **Standalone Today — Pairs Cleanly With [Homunculus](https://github.com/Alchemical-3D/Homunculus)**
> Apprentice runs **100% standalone** and never requires any other Alchemical-3D tool. If you also use **[Homunculus](https://github.com/Alchemical-3D/Homunculus)** (our open-source drop-in upgrade for project memory, fact-checking, and session handoffs), the two complement each other cleanly—Homunculus keeps your engineering memory and truth gates sharp while Apprentice protects your cloud quota and speeds up heavy file work locally.

---

## ⏱️ Where the Speed & Time Savings Show Up

A common worry with local AI helpers is: *"Won't waiting on a local GPU actually slow my chat down?"* That's a fair question, and it's exactly why Apprentice pairs an instant CPU pre-filter with parallel 2-slot GPU execution and non-blocking background jobs.

Instead of feeding an entire raw file into one slow queue, Apprentice strips irrelevant sections on CPU first (cutting local prompt tokens from `20,296` down to `8,643` in our multi-file benchmark), then runs two GPU slots side-by-side—turning a **`26.851 s`** naive local read into **`3.703 s` (`7.25x` faster)** on an Intel Arc Pro B60, and **`11.678 s`** into **`2.538 s` (`4.60x` faster)** on an AMD RX 9070 XT. Heavy drafts can launch in **`2.51`–`3.08 ms`** in the background so your cloud assistant keeps moving while your local GPU finishes the file.

<p align="center">
  <img src="docs/images/chart_time_and_parallel_savings.svg" alt="Where the Time Savings Come From — Smart Filtering and Parallelism" width="100%" />
</p>

See all five visual dashboards, paired live cloud session tests, 33-minute endurance soak numbers, and full data provenance in the **[📊 Benchmarks & Savings Explained Guide](docs/Benchmarks_and_Savings_Explained.md)**.

---

## 📚 Complete User Manual & Documentation Index

Browse the plain-English manual pages below—or jump straight to the technical specs if you want to inspect the engine under the hood:

| Guide | What You Will Find |
| :--- | :--- |
| **[1. Quick-Start & Setup Guide](docs/Quick_Start_and_Setup_Guide.md)** | **Start Here**: Step-by-step setup across **Windows, macOS, and Linux** for `0-GPU` instant use and optional **LM Studio / Ollama / llama.cpp** GPU upgrades, plus your first session walkthrough. |
| **[2. Benchmarks & Quota Savings Explained](docs/Benchmarks_and_Savings_Explained.md)** | All visual charts explained in plain English—real quota shrinkage, `0-GPU` vs. local GPU gains, time/parallelism speedups, paired live cloud tests, endurance soak proof, and cross-vendor GPU comparisons. |
| **[3. Modularity & Customization Guide](docs/Modularity_and_Customization_Guide.md)** | How to bend Apprentice to your exact workflow: GPU gate modes (`auto` / `ask` / `off`), `.apprentice.json` rules, model allowlists, private custom validators, and safe feature rollback. |
| **[4. Layman's User FAQ](docs/FAQ.md)** | Straight, jargon-free answers to the most common questions about hardware requirements, laptops without GPUs, accuracy & hallucinations, privacy, supported editors, and status badges. |
| **[5. Architecture & Ceilings *(Technical Spec)*](ARCHITECTURE.md)** | For developers and contributors: module layout, pure-stdlib engine structure, security boundaries, and strict prompt-size caps. |
| **[6. Tier Capability Matrix *(Technical Spec)*](TIER_CAPABILITY_MATRIX.md)** | Exact code-tested classification cutoffs (`0-GPU`, `S`, `M`, `L`, `degraded_offload`) and the full `23`-capability gate matrix. |
| **[7. Immutable Benchmark Suite *(Technical Spec)*](benchmarks/README.md)** | How to run the SHA-256 sealed `26`-vector live GPU regression suite on your own machine or compete two local models head-to-head. |

---

## 📦 How to Get Apprentice & Join the Community

Apprentice is **free and open-source** under the **Apache License 2.0** (see [`LICENSE.md`](LICENSE.md))—zero subscriptions, zero telemetry, and full personal and commercial usage rights.

> [!NOTE]
> **Public Beta Status (`v5.0.0`)**
> Apprentice's core `0-GPU` foundation and `Tier M` local GPU features (multi-file reads, bug-catching PR reviews, 2-slot parallelism, and bounded local drafting) are thoroughly verified (`189` offline unit tests + sealed `26`-vector GPU benchmarks + endurance soaks). Dedicated `Tier S` (`8 GB`) drafting validation and `Tier L` (`30B+`) Wave-4 deep features remain clearly marked on our active roadmap and stay safely gated off until proven.

1. **Clone from GitHub (`Free & Open Source`)**:
   ```bash
   git clone https://github.com/Alchemical-3D/Apprentice.git
   cd Apprentice
   bash install.sh          # Linux / macOS (or .\install.ps1 on Windows)
   ```
2. **Join the Open Alchemical-3D Discord Community**:
   - Hop into the official [**Alchemical-3D Discord**](https://discord.gg/aE49DW2xXe) to ask setup questions, share your GPU benchmark results, or chat directly with us about new features and workflows.
3. **Public Issue Tracker & Feedback**:
   - Found a quirk with your local model, editor, or OS? Open a ticket anytime in the [**GitHub Issue Tracker**](https://github.com/Alchemical-3D/Apprentice/issues).

---

## 🔗 Related Alchemical-3D Projects

- **[🧬 Homunculus](https://github.com/Alchemical-3D/Homunculus)** — Drop-in co-engineering upgrade for AI assistants adding automatic project memory, deterministic fact-checking, session handoffs, and visual diagram generation. Pairs cleanly alongside Apprentice.
- **[🧪 Alchemical-3D Organization](https://github.com/Alchemical-3D)** — Explore all of our open-source hardware, 3D printing, and AI engineering projects on GitHub.

---

## 🤝 Workspace Deployment Consulting & Team Workshops

Want hands-on help tuning local-GPU sidecars, privacy boundaries, or AI engineering workflows for your team or organization? We offer **1-on-1 setup consulting, custom workflow engineering, and interactive team workshops**—covering both **Apprentice** and **[Homunculus](https://github.com/Alchemical-3D/Homunculus)**:

- **Local-GPU & Sidecar Tuning**: Sizing local hardware, selecting clean models for your VRAM budget, and setting up safe custom validators across Windows, macOS, and Linux workstations.
- **Quota & Workflow Optimization**: Pairing `0-GPU` and local GPU offloading with structured project memory so engineering teams cut cloud costs without sacrificing verification accuracy.
- **Interactive Team Workshops**: Practical sessions showing engineers, developers, and technical writers how to get faster, verified results from hybrid local + cloud AI setups.

> 🤝 **Book Consulting or a Team Workshop**
>
> Reach out directly at **[we@alchemical3d.net](mailto:we@alchemical3d.net)** or start a conversation in the **[Alchemical-3D Discord](https://discord.gg/aE49DW2xXe)**.

***

> ☕ **Support Open-Source Development on Ko-fi**
>
> Apprentice is open-source and free for the community with zero cost to entry. If Apprentice has stretched your AI quota, sped up your workflow, or saved you from a painful bug and you want to support ongoing development, consider [leaving a tip on Ko-fi](https://ko-fi.com/alchemical3d)!
>
> [![Ko-Fi](https://ko-fi.com/img/githubbutton_sm.svg)](https://ko-fi.com/alchemical3d)

***
*Documentation prepared with AI editorial assistance • Engineered & maintained by [Alchemical-3D](https://github.com/Alchemical-3D).*
