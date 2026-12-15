<div align="center">

# ❓ Apprentice FAQ

**Direct Answers on What Apprentice Does, Workstations & Laptops, Quota & API Savings, Accuracy, Modularity, Privacy & Troubleshooting**

[**🏠 Main Landing Page**](../README.md) &nbsp;•&nbsp; [**🚀 Quick-Start Guide**](Quick_Start_and_Setup_Guide.md) &nbsp;•&nbsp; [**📊 Quota & Speed Charts**](Benchmarks_and_Savings_Explained.md) &nbsp;•&nbsp; [**🧩 Modularity Guide**](Modularity_and_Customization_Guide.md) &nbsp;•&nbsp; [**💻 CLI & Headless**](CLI_and_Headless_Automation_Guide.md) &nbsp;•&nbsp; [**🏗️ Technical Specs**](../ARCHITECTURE.md)

</div>

---

## 📑 Quick-Jump Index

1. [What Apprentice Actually Is](#1-what-apprentice-actually-is)
2. [Do I Need a Powerful GPU? (Workstations & Laptops)](#2-do-i-need-a-powerful-gpu-workstations--laptops)
3. [Quota Savings, API Costs, Speed & Preventing Local Mistakes](#3-quota-savings-api-costs-speed--preventing-local-mistakes)
4. [Modularity & Customizing Your Workflow](#4-modularity--customizing-your-workflow)
5. [Privacy, Security & Company Workstations](#5-privacy-security--company-workstations)
6. [Supported Editors, OS & Pairing With Homunculus](#6-supported-editors-os--pairing-with-homunculus)
7. [Status Messages & Troubleshooting](#7-status-messages--troubleshooting)

---

## 1. What Apprentice Actually Is

### Q1.1: What does Apprentice do in one sentence?
Apprentice runs locally beside your cloud AI assistant to handle heavy file reading, log filtering, bug-checking, and routine starter code on your own computer, so your cloud quota stays reserved for hard decisions.

### Q1.2: Does Apprentice replace my cloud AI?
**No.** Think of your cloud AI (Claude Opus, Gemini, GPT, etc.) as the lead architect and Apprentice as a fast workshop helper sitting right next to your files.

Your cloud assistant still plans architecture, weighs trade-offs, and applies final edits. Apprentice simply keeps it from wasting quota reading raw `50,079 B` code modules, `720 KB` noisy diffs, crash logs, or writing routine `30`–`80` line starter scripts from scratch.

### Q1.3: Do I need to know Python or memorize CLI commands?
**No.** Complete the one-time setup in the [Quick-Start & Setup Guide](Quick_Start_and_Setup_Guide.md), then work with your AI naturally while Apprentice runs automatically in the background. Optional terminal commands live in the [Quick-Start & Setup Guide](Quick_Start_and_Setup_Guide.md) if you prefer direct CLI control.

### Q1.4: Why is it called a "sidecar"?
Because it rides alongside your existing AI editor without taking over the handlebars. It adds a tiny always-on instruction footprint (`<= 800 B`) and four clean tools, and if you ever pause or remove it, your projects keep working normally with zero lock-in.

### Q1.5: How does Apprentice trim context without consuming cloud context first?
Because **two completely separate context windows** are involved: your **cloud model's** (which uses your quota) and your **local machine's** (which uses `0` cloud quota). Your cloud assistant never ingests the raw files to figure out what to trim—your local machine does:

1. **Cloud model sends a tiny request (`~50` tokens):** Instead of reading a `50 KB` source file or giant crash log directly, your cloud assistant sends a short local tool call (for example, asking Apprentice to find why a specific function is failing).
2. **Your local machine reads the raw files from disk:** Apprentice loads those files locally in its own isolated workspace:
   - In **`0-GPU` Mode** *(meaning **Zero GPU**—pure CPU Python, not `GPU-0`)*, deterministic scripts parse outlines, filter logs, or extract exact lines with no AI model at all.
   - In **Local GPU Mode**, your local model ingests the raw files into **its own separate local context window**, finds the answer, and discards the rest.
3. **Only the distilled answer crosses to the cloud (`~200`–`500` tokens):** Apprentice returns just the compact, disk-verified excerpt. The raw files never enter your cloud model's context window—and because cloud chats re-send prior context on every follow-up turn, avoiding that bloat saves quota on that turn *and* every turn after it.

> [!NOTE]
> **What about overhead and tiny files?**
>
> You only pay a tiny fixed footprint (`<= 800 B` instruction rule + small tool calls), and local GPU processing costs **`0` cloud quota** (just local compute/power). For small files (`< 4 KB`) or files your assistant needs to edit in full, Apprentice is bypassed automatically so it never adds an extra step where it cannot save tokens.

---

## 2. Do I Need a Powerful GPU? (Workstations & Laptops)

### Q2.1: Can I use Apprentice on a CPU-only workstation—or a laptop on battery?
**Yes—right out of the box.** Apprentice is built for any workstation (from CPU-only desktops and servers to GPU rigs and laptops). **`0-GPU` Mode** (*Zero GPU*—not `GPU-0`) uses pure Python `3.10+` on your CPU with zero AI model downloads, zero VRAM, and negligible battery draw:
- Exact lookups run in `7.92`–`23.42 ms`, shrinking raw code and diff payloads (`50,079 B`–`83,331 B`) by **`96.0%`–`99.2%`** before they hit the cloud.
- Automatic code outlines, crash-log cleanup, syntax/secret checks (`< 250 ms`), and short unit-test pass receipts (`<= 250 B`).
- In paired `r1.1.0` live cloud tests on Fast Everyday cloud models, `0-GPU` alone cut messy-diff prompt volume by **`-31.0%`** (**`-12.6%`** billed `WTok5x`) and finished **`12.5%` faster** than stock cloud AI with `0` GPU calls.

If you're working on a laptop with a local GPU or unified memory, you can stay in **`0-GPU` Mode while on battery power**, then switch local GPU offloading back on whenever you plug into wall power.

### Q2.2: What does adding a local GPU unlock?
Running **`llama.cpp`** (`llama-server`), **LM Studio**, or **Ollama** on a desktop workstation (or a plugged-in laptop) lets Apprentice handle tasks plain keyword search cannot do:
- **Fuzzy / Meaning-Based Reads**: Finds answers across `70,022 B`–`157,753 B` codebases even when your prompt uses different words (**`100.0%`** recall vs. `50.0%`–`66.7%` on CPU).
- **Second-Opinion Bug Reviews**: Reviews real git diffs locally (**`100.0%`** bug recall, **`0.0%`** false alarms) while returning only `1,184 B`–`2,181 B` to the cloud.
- **Routine Local Drafting**: Writes, syntax-checks, and smoke-tests brand-new `30`–`80` line (`Tier M`) or up to `130`-line (`Tier L`) unit tests and utilities locally (`100.0%` pass), saving `+2,221`–`+2,732` weighted cloud tokens per file (`-43.0%` live billed `WTok5x` in `r1.1.0` `N3`).
- **Async Deep Reasoning (`Tier L`, Wave `4`)**: Exclusive high-reasoning `deep=True` reads (`<= 28,000` input tokens) and deep reviews (`<= 4` files), plus wide `<= 12`-file (`<= 320 KB`) PR diff reviews.

### Q2.3: How much GPU memory (VRAM) do I need?
Apprentice auto-detects your hardware across four clean tiers with zero manual lookup tables:

| Your Machine | Tier | Typical Local Model | What Runs Locally |
| :--- | :--- | :--- | :--- |
| **CPU Workstation / Laptop on Battery** | **`0-GPU`** | None needed | Instant CPU extracts, outlines, log cleanup, syntax/secret checks & test receipts. |
| **Compact GPU (`~8 GB`)** | **`Tier S`** | `4B`–`8B` (`1` slot) | `0-GPU` + single-file GPU reads & single-file bug checks (auto-falls back to `0-GPU` if oversized). |
| **Workhorse GPU (`12`–`24 GB`)** | **`Tier M`** | `12B`–`26B` (`2` slots on `1` GPU) | Multi-file GPU reads, parallel 2-slot tasks (on a single GPU), full PR bug reviews & `30`–`80` line local drafting. |
| **Powerhouse GPU (`24`–`32+ GB`)** | **`Tier L`** | `30B+` (`2`–`3` slots) | Wave `4` live: async-only exclusive `deep=True` reads & reviews, wide `<= 12`-file (`<= 320 KB`) PR reviews, `<= 130`-line brand-new drafts, and `<= 160 KB` sync `tasks=`. |

### Q2.4: What happens if I close my local server (`llama.cpp` / LM Studio / Ollama) to play a game, or run low on VRAM?
**Nothing breaks.** Apprentice immediately notices if your local server stops—or if a loaded model spills out of VRAM onto slower system RAM (`degraded_offload`)—and drops cleanly back to instant **`0-GPU` Mode** without crashing your chat or wasting a turn. Load your model again later and Apprentice picks right back up automatically.

---

## 3. Quota Savings, API Costs, Speed & Preventing Local Mistakes

### Q3.1: Why does shrinking file reads save so much AI quota?
Cloud plans count every token inside your conversation *again on every follow-up turn*. Sending a raw `83,331 B` diff or `720 KB` noisy PR floods your context immediately, whereas filtering it to `592 B`–`1,184 B` of verified lines keeps your chat lean and stretches your usage limit noticeably further. See the full charts in **[📊 Benchmarks & Savings Explained](Benchmarks_and_Savings_Explained.md)**.

### Q3.2: What stops a smaller local model from hallucinating or making things up?
**Apprentice never takes the local model's word for it.** That is the core safety rule of the system:
1. **Line-by-Line Disk Verification (`< 1 ms`)**: A pure-Python verifier checks every local quote and line number verbatim against the actual file on disk—any fabricated line gets caught and rejected before reaching your cloud assistant.
2. **Real Syntax & Smoke Tests**: Local drafts must pass Python syntax checks, secret scans, and optional live smoke tests, and Apprentice is strictly locked to **brand-new files only** so it can never overwrite existing code.
3. **Prompt-Injection Defense**: Local outputs are always treated as untrusted data, automatically stripping hidden directive attacks embedded inside dirty code diffs or external files.

### Q3.3: Won't waiting on a local GPU slow my chat down?
Not with Apprentice's three speed layers working together:
1. **CPU Pre-Filter First**: Trims irrelevant sections (`20,331` -> `8,643` tokens) on CPU before your GPU starts (`24.65 s` → `10.28 s`).
2. **2 Parallel Slots on 1 GPU**: Fans chunks out concurrently on a single GPU to cut that read all the way down to **`3.46 s` (`7.13×` faster)** on an Intel Arc Pro B60, and `11.68 s` into **`2.54 s` (`4.60×` faster)** on an AMD RX 9070 XT.
3. **Background Async Jobs**: Heavy drafts launch in **`2.51`–`3.08 ms`** in the background so your cloud assistant keeps planning while the local GPU finishes.

### Q3.4: Why does Apprentice pause the GPU on fast everyday cloud models?
Fast everyday cloud tiers (Claude Haiku/Sonnet, Gemini Flash, GPT Mini) are already cheap and snappy, so waiting several seconds on a local GPU often adds latency for minimal quota gain. Under default **`auto`** mode, Apprentice keeps instant **`0-GPU`** tools active on fast tiers and engages your local GPU automatically when you switch to **Deep / Frontier** cloud models where every saved token counts heavily.

### Q3.5: How does Apprentice lower business costs under pay-per-token API pricing?
Under API billing, every developer pays directly per input and output token—and output tokens typically cost roughly five times more than input reads. Apprentice cuts both sides of that bill at once: shrinking file and PR reads by **`86.3%`–`99.4%`** before they hit the API, offloading routine `30`–`80` line (`Tier M`) or up to `130`-line (`Tier L`) starter code locally (`+2,221`–`+2,732` weighted tokens saved per file), and delivering **`-31.6%` to `-43.0%`** end-to-end billed weighted token reduction (`-47.6%` to `-57.2%` uncached input) across paired `r1.1.0` multi-turn and drafting cloud sessions (plus **`-14.9%` to `-15.5%`** `WTok5x` / **`-36.4%`** uncached input across `r1.2.0` `D1–D6` cold-agent Tier L tests)—all under **Apache 2.0** with zero per-seat licensing fees.

---

## 4. Modularity & Customizing Your Workflow

### Q4.1: Can I choose when the local GPU runs?
**Yes.** Set `APPRENTICE_GPU_GATE` (or `"gpu_gate"` in `.apprentice.json`):
- **`auto` *(Default)***: `0-GPU` always on; local GPU auto-engages on Deep / Frontier cloud tiers and pauses on Fast Everyday tiers.
- **`ask`**: `0-GPU` always on; waits for your explicit OK before touching the local GPU.
- **`off`**: Strict CPU-only `0-GPU` lock (great for laptops on battery power or when reserving your GPU for rendering/gaming).

You can also tell your assistant mid-chat to pause GPU (`0gpu`)—for example when unplugging a laptop—re-enable it (`on`) when plugged back into wall power, or disable hooks and GPU (`off`) for that session.

### Q4.2: Which local LLM servers and GPU vendors work?
Apprentice auto-discovers **`llama.cpp`** (`127.0.0.1:8080`, recommended pinned default), **`llama-swap`** (`127.0.0.1:8080`), **LM Studio** (`127.0.0.1:1234`), **Ollama** (`127.0.0.1:11434`), or any local OpenAI-compatible loopback URL via `APPRENTICE_API_URL` (such as vLLM or MLX-LM), across **NVIDIA (CUDA)**, **Apple Silicon (Metal)**, **AMD (Vulkan/ROCm)**, **Intel Arc**, and pure-CPU **`0-GPU`** machines.

### Q4.3: Can I plug in my own custom project linters or checks?
**Yes—safely.** Register custom check commands inside your personal `~/.config/apprentice/validators.json` (locked to owner-only chmod permission `0600`). Apprentice intentionally ignores validator commands inside repository folders so cloning a stranger's repo can never trick your AI into running untrusted shell code. See **[🧩 Modularity Guide](Modularity_and_Customization_Guide.md)**.

---

## 5. Privacy, Security & Company Workstations

### Q5.1: Does Apprentice send my code, prompts, or telemetry online?
**Never.** Apprentice enforces a strict **loopback-only** network boundary (`127.0.0.1`, `localhost`, `::1`), rejects wildcard `0.0.0.0` URLs, disables HTTP proxies and redirects, and makes **zero** external network calls.

### Q5.2: Can Apprentice accidentally read `.env` passwords, SSH keys, or raw 3D CAD files?
**No.** Built-in safety firewalls refuse `.env*` secret files, private keys, symlink escapes pointing outside your project, and raw CAD meshes (`.step`, `.stp`, `.stl`, `.3mf`, `.iges`, `.igs`, `.fcstd`). You can also block custom folders (like client directories) via `forbidden_segments` in `.apprentice.json`.

### Q5.3: Will it work on a locked-down company workstation without Admin rights?
**Yes.** Apprentice runs on **pure Python `3.10+` standard library only**—zero `pip install`, zero virtual environments, zero Docker, and zero Admin/`sudo` rights needed.

---

## 6. Supported Editors, OS & Pairing With Homunculus

### Q6.1: Which operating systems and AI editors are supported?
**Windows, macOS, and Linux** with built-in targets for **Antigravity**, **Claude Code**, **Cursor**, and **generic MCP** clients. See the [Quick-Start & Setup Guide](Quick_Start_and_Setup_Guide.md) for AI-guided and direct terminal installation options.

### Q6.2: Do I need Homunculus to use Apprentice?
**No—Apprentice is 100% standalone.** If you *do* use **[Homunculus](https://github.com/Alchemical-3D/Homunculus)**, though, they pair cleanly: Homunculus owns long-term project memory, session handoffs, and doc verification while Apprentice shrinks reads, reviews diffs locally, and protects your cloud quota.

### Q6.3: Can I use Apprentice for employer or commercial work?
**Yes.** Licensed under **Apache License 2.0** ([`LICENSE`](../LICENSE))—free to use, customize, and deploy across personal, academic, employer, and commercial projects with zero recurring fees.

---

## 7. Status Messages & Troubleshooting

| Status / Message | Meaning | Recommended Action |
| :--- | :--- | :--- |
| **`ONLINE_READY`** | Your local GPU server is reachable, calibrated, and ready. | Nothing—continue working normally. |
| **`0-GPU` / `OFFLINE`** | No local GPU model loaded (or on a Fast cloud tier / `0gpu` pause). | Nothing needed—CPU tools keep saving quota. Load a local model anytime to re-enable GPU. |
| **`degraded_offload`** | Your local model spilled onto slower system RAM (`< 85%` in VRAM, `< 25.0 tok/s` decode, or `< 400.0 tok/s` prefill). | GPU calls paused so chat won't stall. Pick a smaller quantization/context so it fits `100%` in VRAM and run `calibrate` (or adjust optional `APPRENTICE_DEGRADED_TG_FLOOR` / `_PP_FLOOR` overrides if an older 100%-VRAM card sits below default floors). |
| **`handoff_to_cloud`** | A task was larger than your local GPU tier can handle accurately (e.g., giant diff on an `8 GB` `Tier S` card). | Normal—Apprentice stepped aside on purpose so your cloud AI handles it cleanly instead of returning a truncated guess. |
| **`[APPRENTICE READY]`** | A background `async_job` just finished on your local GPU. | Your assistant picks up the finished result automatically on the next turn. |
| **`async_required`** | Wave-4 `Tier L` `deep=True` was invoked synchronously without `async_job=True`. | Re-run with `async_job=True` and retrieve the finished result via `apprentice_runtime(action="collect")` (`0` probes wasted). |
| **`wave_disabled`** | The deferred `mode="map"` was requested, or a capability above your pinned `APPRENTICE_WAVE_OVERRIDE` rollback level was called. | Use deterministic `outline` + `extract` / `auto` instead of `map`, or unset `APPRENTICE_WAVE_OVERRIDE` to use active Wave `4` tools. |
| **`python3: command not found` (Windows)** | Windows often names Python `python` or `py -3` instead of `python3`. | Use `python` or `py -3` on Windows—see the [Quick-Start & Setup Guide](Quick_Start_and_Setup_Guide.md) for Windows setup details. |

---

<div align="center">

**Still stuck or have a question we missed?** Open a ticket on the [**GitHub Issue Tracker**](https://github.com/Alchemical-3D/Apprentice/issues) or hop into the [**Alchemical-3D Discord**](https://discord.gg/aE49DW2xXe)!

</div>

***

> ☕ **Support Open-Source Development on Ko-fi**
>
> Apprentice is free and open-source with zero cost to entry. If this guide helped you get up and running, consider [leaving a tip on Ko-fi](https://ko-fi.com/alchemical3d)!
>
> [![Ko-Fi](https://ko-fi.com/img/githubbutton_sm.svg)](https://ko-fi.com/alchemical3d)

***
*Documentation prepared with AI editorial assistance • Engineered & maintained by [Alchemical-3D](https://github.com/Alchemical-3D).*
