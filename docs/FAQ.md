<div align="center">

# ❓ Apprentice User FAQ (In Plain English)

**Straight Answers on What Apprentice Does, Hardware & Laptops Without GPUs, Quota Savings, Accuracy, Modularity, Privacy & Troubleshooting**

[**🏠 Main Landing Page**](../README.md) &nbsp;•&nbsp; [**🚀 Quick-Start Guide**](Quick_Start_and_Setup_Guide.md) &nbsp;•&nbsp; [**📊 Quota & Speed Charts**](Benchmarks_and_Savings_Explained.md) &nbsp;•&nbsp; [**🧩 Modularity Guide**](Modularity_and_Customization_Guide.md) &nbsp;•&nbsp; [**🏗️ Technical Specs**](../ARCHITECTURE.md)

</div>

---

## 📑 Quick-Jump FAQ Index

1. [What Apprentice Actually Is (No Jargon)](#1-what-apprentice-actually-is-no-jargon)
2. [Do I Need a Powerful GPU? (Laptops, Gaming PCs & Workstations)](#2-do-i-need-a-powerful-gpu-laptops-gaming-pcs--workstations)
3. [Quota Savings, Wait Time & Preventing Local AI Mistakes](#3-quota-savings-wait-time--preventing-local-ai-mistakes)
4. [Modularity & Bending Apprentice to Fit Your Workflow](#4-modularity--bending-apprentice-to-fit-your-workflow)
5. [Privacy, Security & Work-Laptop Compatibility](#5-privacy-security--work-laptop-compatibility)
6. [Supported Editors, Operating Systems & Pairing With Homunculus](#6-supported-editors-operating-systems--pairing-with-homunculus)
7. [Plain-English Status Decoder & Troubleshooting](#7-plain-english-status-decoder--troubleshooting)

---

## 1. What Apprentice Actually Is (No Jargon)

### Q1.1: What does Apprentice do in one plain sentence?
Apprentice sits locally on your computer beside your cloud AI assistant and does the boring, heavy file reading, log filtering, bug-checking, and routine boilerplate work locally so your expensive cloud AI quota gets saved for the hard thinking.

### Q1.2: Does Apprentice replace my cloud AI assistant?
**No.** Think of your cloud AI (like Claude Opus, Gemini, or GPT) as the lead architect, and Apprentice as a fast, organized workshop helper sitting right next to your files.

Your cloud assistant still makes the plans, discusses trade-offs with you, and applies final edits to your project. Apprentice simply stops your cloud assistant from wasting huge chunks of quota reading entire raw payloads (`50,079 B` code modules or `720 KB` noisy diffs), scrolling through noisy crash logs, or writing routine `30`–`80` line starter scripts from scratch.

### Q1.3: Do I need to understand Python code or memorize special commands to use it?
**No.** Once you run the one-line installer for your editor, Apprentice works automatically behind the scenes while you talk to your AI assistant in normal plain English.

Optional terminal commands exist for people who enjoy benchmarking or scripting (covered in the [Quick-Start Guide](Quick_Start_and_Setup_Guide.md)), you never have to touch them for everyday work though.

### Q1.4: Why is it called a "sidecar"?
Because it rides alongside your existing AI editor without taking over the handlebars. It adds a tiny always-on instruction footprint (`<= 800 B`) and four clean tools, and if you ever pause or remove it, your projects and editor keep working normally with zero lock-in.

---

## 2. Do I Need a Powerful GPU? (Laptops, Gaming PCs & Workstations)

### Q2.1: Can I use Apprentice on a normal laptop with NO dedicated GPU?
**Yes—right out of the box.** Apprentice's built-in **`0-GPU` Mode** runs using pure Python `3.10+` on your normal CPU with zero AI model downloads and zero VRAM required.

Even without a GPU, `0-GPU` Mode gives you:
- Millisecond exact file lookups (`7.92`–`28.51 ms`) that trim raw code and diff payloads (`50,079 B`–`83,331 B`) by **`96.0%`–`99.2%`** before sending them to the cloud.
- Automatic code outlines, noisy crash-log cleanup, syntax/secret checks (`< 250 ms`), and short unit-test pass receipts (`<= 250 B`).
- Real measured cloud savings—in paired live cloud tests on Fast Everyday cloud models, `0-GPU` Mode alone cut weighted cloud token usage by **`-30.6%`** and finished **`8.9 s` faster** than stock cloud AI.

### Q2.2: What changes if I DO have a local GPU?
If you have a GPU and run **LM Studio**, **Ollama**, or **llama.cpp** locally, Apprentice detects it automatically and unlocks capabilities that plain keyword search cannot do:
- **Fuzzy / Meaning-Based Reading**: Finds answers across `70,022 B`–`157,753 B` codebases even when your question doesn't share exact variable names (`100.0%` recall where pure CPU search caught `50.0%`–`66.7%`).
- **Second-Opinion Bug Reviews**: Reads your real git diffs locally and catches logic bugs (**`100.0%`** bug recall, **`0.0%`** false alarms) while sending only `1,207 B`–`2,224 B` back to the cloud.
- **Routine Local Drafting**: Writes, syntax-checks, and smoke-tests brand-new `30`–`80` line unit tests, CLI helpers, and fixtures locally (**`100.0%`** first-pass rate across `9/9` benchmark trials), saving `2,194`–`2,621` weighted cloud tokens per file.

### Q2.3: How much GPU memory (VRAM) do I need?
Apprentice scales automatically across four clean hardware tiers—you never have to edit lookup tables by hand:

| Your Machine | Apprentice Tier | Typical Local Model | What Runs Locally |
| :--- | :--- | :--- | :--- |
| **Any Laptop / No GPU** | **`0-GPU`** | None needed | Instant CPU extracts, outlines, log cleanup, syntax/secret checks & short test receipts. |
| **Compact GPU (`~8 GB` VRAM)** | **`Tier S`** | `4B`–`8B` model (`1` slot) | All `0-GPU` tools + single-file GPU reading & single-file bug checks (falls back cleanly to `0-GPU` on huge tasks). |
| **Workhorse GPU (`12`–`24 GB` VRAM)** | **`Tier M`** | `12B`–`26B` model (`2` slots) | Multi-file GPU reads, parallel 2-slot tasks, full multi-file PR bug reviews & bounded `30`–`80` line local drafting. |
| **Powerhouse GPU (`24`–`32+ GB` VRAM)** | **`Tier L`** | `30B+` model (up to `3` slots) | Higher parallel throughput today, plus planned Wave-4 deep features on our roadmap. |

### Q2.4: What happens if I close LM Studio / Ollama to play a game, or if my GPU runs low on VRAM?
**Nothing breaks.** Apprentice detects right away if your local model server is offline—or if a model is spilling out of VRAM onto slow system RAM (`degraded_offload`)—and drops cleanly back to instant **`0-GPU` Mode** without crashing your chat or wasting a turn. When you load your local model again later, Apprentice picks right back up.

---

## 3. Quota Savings, Wait Time & Preventing Local AI Mistakes

### Q3.1: Why does shrinking file reads save so much AI quota?
Cloud AI usage limits count every single token sent into your chat *on every turn* (and keep re-counting chat history as conversations grow). Sending a raw `83,331 B` diff or `720 KB` noisy pull request straight to the cloud floods your context window immediately.

When Apprentice filters that down to `592 B`–`1,207 B` of verified lines before your cloud assistant sees it, your context stays lean, your chat stays sharp longer, and your quota lasts noticeably further. See the visual breakdown in **[📊 Benchmarks & Quota Savings Explained](Benchmarks_and_Savings_Explained.md)**.

### Q3.2: Wait—if a smaller local model reads my files, what stops it from hallucinating or making things up?
**Apprentice never takes the local model's word for it.** This is the single most important safety principle in the whole system:

1. **Line-by-Line Disk Verification (`< 1 ms`)**: Whenever your local GPU quotes code or cites line numbers, Apprentice runs a pure-Python fact checker against the actual file on disk. Any quote that doesn't exist verbatim gets caught and rejected before reaching your cloud assistant.
2. **Real Syntax & Smoke Tests for Drafts**: When Apprentice drafts a new `30`–`80` line file, it runs Python syntax checks, secret scans, and optional live smoke tests first—and it is strictly locked to **brand-new files only** so it can never overwrite your existing code.
3. **Prompt-Injection Defense**: Local model output is always treated as untrusted data, and embedded instructions hidden inside dirty code diffs or external files are stripped automatically.

### Q3.3: Won't running a local GPU slow my chat down?
**Not when tuned properly—that's why Apprentice uses three speed tricks together:**
1. **Smart CPU Pre-Filtering First**: Before your GPU touches a large multi-file question, Apprentice trims irrelevant lines on CPU (`20,296` tokens down to `8,643` in our benchmark), cutting work in half before inference starts.
2. **2-Slot Parallelism**: On `Tier M` GPUs, Apprentice processes two chunks or tasks at the same time—turning a `26.851 s` naive local read into **`3.703 s` (`7.25x` faster)** on an Intel Arc Pro B60, and `11.678 s` into **`2.538 s` (`4.60x` faster)** on an AMD RX 9070 XT.
3. **Background Async Jobs**: Heavy drafts or audits launch in **`2.51`–`3.08 ms`** in the background so your cloud assistant keeps planning and working while the local GPU finishes.

### Q3.4: Why does Apprentice automatically pause the GPU when I switch to a fast, lightweight cloud model?
Fast everyday cloud models (like Claude Haiku/Sonnet, Gemini Flash, or GPT Mini) are already very cheap and respond quickly. Waiting several seconds on a local GPU for a fast cloud tier often hurts latency without saving meaningful quota.

Under default **`auto`** mode, Apprentice keeps instant **`0-GPU`** tools active on Fast Everyday models (saving quota *and* finishing faster) and turns your local GPU on automatically whenever you switch to a **Deep / Frontier** cloud model where every saved token counts heavily. You can override this anytime if you prefer manual control.

---

## 4. Modularity & Bending Apprentice to Fit Your Workflow

### Q4.1: Can I choose whether the GPU runs automatically, asks me first, or stays off?
**Yes.** Apprentice gives you three clear policies via `APPRENTICE_GPU_GATE` (or `"gpu_gate"` inside `.apprentice.json`):
- **`auto` *(Default)***: Instant `0-GPU` is always on, and your local GPU engages automatically for Deep / Frontier cloud models while stepping back to `0-GPU` on Fast Everyday models.
- **`ask`**: Keeps `0-GPU` always on, and waits for your explicit OK before touching your local GPU.
- **`off`**: Strict CPU-only `0-GPU` lock (great for battery life on a laptop or while rendering/gaming).

You can also tell your assistant mid-chat to switch to `0gpu` (pause the GPU only) or `off` (turn hooks and GPU off for the session).

### Q4.2: Which local model servers work with Apprentice?
Apprentice auto-discovers standard local loopback servers out of the box:
- **LM Studio** (`127.0.0.1:1234`)
- **Ollama** (`127.0.0.1:11434`)
- **llama.cpp** (`127.0.0.1:8080`)
- Any OpenAI-compatible local loopback endpoint via `APPRENTICE_API_URL`

### Q4.3: Can I plug in my own custom project checks or linters?
**Yes—safely.** You can register your own allowlisted check commands inside a private, user-owned file at `~/.config/apprentice/validators.json` (locked to owner-only `0600` permissions). Apprentice intentionally ignores validator commands inside repository folders so cloning a stranger's GitHub repo can never trick your AI into running untrusted code.

See **[🧩 Modularity & Customization Guide](Modularity_and_Customization_Guide.md)** for copy-pasteable recipes.

---

## 5. Privacy, Security & Work-Laptop Compatibility

### Q5.1: Does Apprentice send my code, prompts, or telemetry anywhere online?
**Never.** Apprentice enforces a strict **loopback-only** network policy (`127.0.0.1`, `localhost`, `::1`), rejects wildcard `0.0.0.0` URLs, disables HTTP proxies and redirects, and makes **zero** external network calls or telemetry pings.

### Q5.2: Can Apprentice accidentally read my `.env` passwords, SSH keys, or huge binary CAD files?
**No.** Apprentice has built-in safety firewalls that refuse to read `.env*` secret files, private keys, symlink escapes pointing outside your project, and raw 3D CAD meshes (`.step`, `.stp`, `.stl`, `.3mf`, `.iges`, `.igs`, `.fcstd`). You can also add custom blocked folders (like client directories or private scratch folders) via `forbidden_segments` in `.apprentice.json`.

### Q5.3: Can I install Apprentice on a locked-down work laptop without Admin rights or `pip`?
**Yes.** Apprentice runs on **pure Python `3.10+` standard library only**—zero `pip install`, zero virtual environments, zero Docker, and zero Administrator/`sudo` permissions required.

---

## 6. Supported Editors, Operating Systems & Pairing With Homunculus

### Q6.1: Which operating systems and AI editors are supported?
- **Operating Systems**: **Windows**, **macOS**, and **Linux** (`install.sh` on Linux/macOS and `install.ps1` on Windows PowerShell).
- **AI Editors & Clients**: Built-in installer targets for **Antigravity**, **Claude Code**, **Cursor**, and **generic MCP** clients (`--client antigravity|claude|cursor|generic|all`).

### Q6.2: Do I need Homunculus to use Apprentice?
**No—Apprentice is 100% standalone.** It has zero dependency on Homunculus or any other Alchemical-3D repository.

If you *do* use **[Homunculus](https://github.com/Alchemical-3D/Homunculus)**, though, they pair together cleanly: Homunculus manages your long-term project memory, session handoffs, and strict documentation claim checks, while Apprentice shrinks your daily file reads, reviews diffs locally, and protects your cloud quota.

### Q6.3: Is Apprentice free for personal, employer, and commercial work?
**Yes.** Apprentice is open-source under the **Apache License 2.0** (see [`LICENSE.md`](../LICENSE.md))—free to use, customize, and deploy across personal, academic, employer, and commercial projects with zero recurring fees.

---

## 7. Plain-English Status Decoder & Troubleshooting

If you spot a short status tag in your chat or terminal, here is what it actually means:

| Status / Message | What It Means in Plain English | What to Do |
| :--- | :--- | :--- |
| **`ONLINE_READY`** | Your local GPU server is reachable, calibrated, and ready to help. | Nothing—just keep working normally. |
| **`0-GPU` / `OFFLINE`** | No local GPU model is loaded (or you are on a Fast Everyday cloud tier / `0gpu` mode). | Nothing needed—Apprentice's instant CPU tools are still saving quota automatically. Load a model in LM Studio / Ollama anytime to re-enable GPU offloading. |
| **`degraded_offload`** | Your local model spilled out of GPU VRAM onto slower system RAM (`< 85%` in VRAM, `< 25.0 tok/s` decode, or `< 400.0 tok/s` prefill). | Apprentice paused GPU calls so your chat doesn't stall. Pick a slightly smaller quantization or context size so the model fits `100%` in VRAM, then run `calibrate`. |
| **`handoff_to_cloud`** | A specific request was bigger than your current local GPU tier can handle accurately (for example, a huge multi-file diff on an `8 GB` `Tier S` card). | Nothing broke—Apprentice stepped aside on purpose so your cloud AI handles that piece accurately instead of returning a truncated local guess. |
| **`[APPRENTICE READY]`** | A background `async_job` you started earlier just finished on your local GPU. | Your assistant will automatically pick up the finished result on the next turn. |
| **`wave_disabled`** | A future roadmap feature (like Wave-4 `Tier L` `deep` mode or `mode="map"`) was requested while still gated off in Public Beta. | Normal behavior—stay on standard Wave `3B` tools (`auto`, `extract`, `outline`, `sieve`, `slice`, `review`, `draft`). |
| **`python3: command not found` on Windows** | Windows often installs Python as `python` or `py -3` instead of `python3`. | Run `install.ps1` (which defaults to `python`) or run `python -B -m apprentice status`. |

---

<div align="center">

**Still stuck or have a question we missed?** Open a ticket in the [**GitHub Issue Tracker**](https://github.com/Alchemical-3D/Apprentice/issues) or drop by the [**Alchemical-3D Discord**](https://discord.gg/aE49DW2xXe)!

</div>

***

> ☕ **Support Open-Source Development on Ko-fi**
>
> Apprentice is open-source and free for the community with zero cost to entry. If this guide helped you get up and running and you want to support ongoing development, consider [leaving a tip on Ko-fi](https://ko-fi.com/alchemical3d)!
>
> [![Ko-Fi](https://ko-fi.com/img/githubbutton_sm.svg)](https://ko-fi.com/alchemical3d)

***
*Documentation prepared with AI editorial assistance • Engineered & maintained by [Alchemical-3D](https://github.com/Alchemical-3D).*
