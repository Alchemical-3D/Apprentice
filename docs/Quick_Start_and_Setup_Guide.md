<div align="center">

# 🚀 Apprentice Quick-Start & Setup Guide

**Start Saving Cloud Quota With Instant `0-GPU` Tools First — Plug In a Local GPU Whenever You're Ready**

[**🏠 Main Landing Page**](../README.md) &nbsp;•&nbsp; [**📊 Quota & Speed Charts**](Benchmarks_and_Savings_Explained.md) &nbsp;•&nbsp; [**🧩 Modularity Guide**](Modularity_and_Customization_Guide.md) &nbsp;•&nbsp; [**💻 CLI & Headless**](CLI_and_Headless_Automation_Guide.md) &nbsp;•&nbsp; [**❓ FAQ**](FAQ.md) &nbsp;•&nbsp; [**🏗️ Technical Specs**](../ARCHITECTURE.md)

</div>

---

> [!TIP]
> **How This Page Is Organized**
>
> - **Top Half ([Part 1 — TL;DR Quick Start](#part-1--tldr-quick-start))**: Copy-paste installation steps to get running in minutes with zero GPU required.
> - **Bottom Half ([Part 2 — Every Setup Question Explained](#part-2--every-ai-guided-setup-question-explained))**: A step-by-step breakdown of every question the AI-guided setup asks, including which GPUs fit **`0-GPU` / `Tier S` / `Tier M` / `Tier L`**, which local server to pick, and what each setting actually changes on your machine.

---

## Part 1 — TL;DR Quick Start

### Before You Start

- **Python `3.10+`** (uses Python's built-in standard library only—**zero `pip install`**, **zero virtual environments**, and **zero Admin rights**).
- **One supported client**: **Antigravity**, **Claude Code**, **Cursor**, or any **MCP** editor on **Windows, macOS, or Linux**.
- **Optional (Local GPU only)**: A local LLM server such as pinned **`llama-server`** (`llama.cpp`, recommended `r1.4.0` default), **`llama-swap`**, **LM Studio**, **Ollama**, or **vLLM**. You do **not** need a GPU or local server to start.

### Pick One Way to Install

Apprentice offers a few ways to install because everyone works a little differently, though **almost everyone should start with Option 1**:

| Install Path | Best For | What You Get |
| :--- | :--- | :--- |
| **Option 1: AI-Guided Setup *(Recommended)*** | Most users on Windows, macOS, or Linux. | Full plugin (rules, hooks, MCP server) + hardware inspection, `--dry-run` preview, and optional GPU calibration. |
| **Option 2: Direct Terminal Script** | Users who prefer running commands themselves. | Exact same full plugin via `install.sh`, `install.ps1`, or `scripts/install.py` (`--dry-run` and `--uninstall` built in). |
| **Option 3: Standalone PyPI (`uvx`)** | Quick no-clone trial in any MCP client. | Standalone MCP stdio server only (no IDE plugin rules or lifecycle hooks). |

#### Option 1 — AI-Guided Setup *(Recommended — Official Release)*

1. Clone the latest official release tag *(or download the verified archive from **[GitHub Releases](https://github.com/Alchemical-3D/Apprentice/releases/latest)**)*:
   ```bash
   git clone --branch r1.4.0 https://github.com/Alchemical-3D/Apprentice.git
   cd Apprentice
   ```
2. Open your AI editor inside the `Apprentice` folder and say:
   ```text
   Read APPRENTICE_START_HERE.md and set up Apprentice for my machine.
   ```
3. Your AI confirms you are on an official tagged release (`Phase 0`), inspects your OS, CPU, GPU/VRAM, and editor, walks you through four quick choices (all explained in [Part 2](#part-2--every-ai-guided-setup-question-explained) below), previews changes with `--dry-run`, and installs cleanly once you confirm.

> [!NOTE]
> **No `git` Installed — Or Pointing Your AI at GitHub Directly?**
>
> - **Release Archive (No `git`)**: Download `apprentice-r1.4.0.tar.gz` (or `.zip`) and `SHA256SUMS.txt` from **[GitHub Releases](https://github.com/Alchemical-3D/Apprentice/releases/latest)**, verify the checksum, extract the folder, and run Option 1 or Option 2 from inside it.
> - **Bleeding-Edge `main` *(Contributors & Testers Only)***: Omit `--branch r1.4.0` only if you intentionally want unreleased development commits from `main`. Even if you hand an AI agent the GitHub URL of `APPRENTICE_START_HERE.md`, Phase 0 directs it to acquire the latest official release locally first rather than installing off web pages or `main`.

#### Option 2 — Direct Terminal Install *(Manual — Official Release)*

Every command below runs the same pure-Python `scripts/install.py` engine, previews safely with `--dry-run` (`-DryRun` on Windows), and tracks installed files in `.apprentice-manifest.json` so `--uninstall` removes only Apprentice-owned files.

```bash
# Clone the latest official release tag (or extract the GitHub Release archive)
git clone --branch r1.4.0 https://github.com/Alchemical-3D/Apprentice.git
cd Apprentice

# Linux / macOS (replace antigravity with: claude | cursor | generic | all)
bash install.sh --client antigravity --dry-run
bash install.sh --client antigravity

# Direct Python on any OS (also works on Windows under restricted PowerShell policies)
python3 -B scripts/install.py --client antigravity --dry-run
python3 -B scripts/install.py --client antigravity
```

```powershell
# Windows PowerShell (replace antigravity with: claude | cursor | generic | all)
.\install.ps1 -Client antigravity -DryRun
.\install.ps1 -Client antigravity
```

*(On Windows, swap `python3` for `py -3` or `python` when invoking `scripts/install.py` directly.)*

#### Option 3 — Standalone MCP Server via PyPI *(No Clone)*

```bash
uvx apprentice-mcp
```

*(Runs the pure-stdlib MCP stdio server directly from PyPI `apprentice-mcp`. Use Options 1 or 2 whenever you want the full editor rules and automatic hooks.)*

### Verify It Works (and Start Chatting)

```bash
# Confirm discovery and active status
python3 -B -m apprentice status

# Optional: run the offline unit, safety & rollback test suite
python3 -B -m unittest discover -s tests -v
```

Open a **fresh chat** in your AI editor and work normally. Instant **`0-GPU` Mode** (`extract`, `outline`, `sieve`, `slice`, `< 250 ms` syntax/secret checks, and `<= 250 B` unit-test pass receipts) is now active behind the scenes.

---

<a id="3-path-b--add-a-local-gpu-workstations--plugged-in-laptops"></a>

### Optional: Add a Local GPU Later (Workstations & Plugged-In Laptops)

You do **not** need to touch this section on Day 1. Come back here whenever you have a desktop GPU (or a plugged-in laptop GPU) and want Apprentice to handle fuzzy conceptual reads, second-opinion PR bug reviews, local `30`–`80` line (`Tier M`) or up to `130`-line (`Tier L`) starter file drafting, and async `deep=True` reasoning (`Tier L`).

> [!TIP]
> **Need Help Picking Your Hardware Tier or Server First?**
>
> Jump to **[Part 2](#part-2--every-ai-guided-setup-question-explained)** for the GPU/VRAM breakdown (`0-GPU` / `Tier S` / `Tier M` / `Tier L`) and local server comparison before downloading anything. Once your server is running, use **[`APPRENTICE_GPU_OPTIMIZATION_GUIDE.md`](../APPRENTICE_GPU_OPTIMIZATION_GUIDE.md)** for **Track 1: Quick Optimization (`~1–2 min`)** or **Track 2: Deep Optimization (`~5–15 min`)**.

Apprentice auto-discovers GPUs across **NVIDIA**, **Apple Silicon (Metal)**, **AMD**, and **Intel** and auto-detects standard loopback ports (`127.0.0.1`) with zero config editing:

| Local Server | Default Loopback URL | Role & Best Fit |
| :--- | :--- | :--- |
| **Pinned `llama-server` (`llama.cpp`)** | `http://127.0.0.1:8080` | **Recommended Default (`r1.4.0`)** — Zero auto-updaters, identical cross-OS flags, native `--kv-unified --parallel 2`, native `/props` build-ID tracking, optional Router Mode (`--models-preset`), 1-command rollback. |
| **`llama-swap`** | `http://127.0.0.1:8080` | Optional multi-model proxy over pinned `llama-server` binaries (Apprentice probes `/running` for zero-JIT discovery). |
| **LM Studio** | `http://127.0.0.1:1234` | Optional visual UI *(disable extension auto-updates to prevent silent runtime regressions)*. |
| **Ollama** | `http://127.0.0.1:11434` | Optional background service *(uses per-slot KV cache, so typically `1` effective slot)*. |
| **OpenAI-Compatible (`vLLM` / `SGLang`)** | `APPRENTICE_API_URL` | Optional loopback OpenAI-compatible endpoint. |

<details>
<summary><strong>Expand: Hardened Base Installation — Direct Pinned <code>llama-server</code> (Linux / Windows / macOS) + Background Service Templates</strong></summary>

To eliminate silent background runtime updates and GUI/display dependencies, Apprentice `r1.4.0` standardizes on official version-pinned **`ggml-org/llama.cpp`** releases installed in **versioned directories** with a `current` symlink/junction for instant rollback:

1. **Download an Official Pinned Release** from [`ggml-org/llama.cpp/releases`](https://github.com/ggml-org/llama.cpp/releases) *(pick a specific `b<NNNN>` tag—never overwrite in place)*:
   - **Linux**: `llama-<tag>-bin-ubuntu-vulkan-x64.tar.gz` *(AMD / Intel / cross-vendor default)* or `llama-<tag>-bin-ubuntu-cuda-12.8-x64.tar.gz` *(NVIDIA)* or `llama-<tag>-bin-ubuntu-rocm-<ver>-x64.tar.gz` *(AMD ROCm opt-in)*
   - **Windows**: `llama-<tag>-bin-win-vulkan-x64.zip` or `llama-<tag>-bin-win-cuda-12.4-x64.zip` *(+ matching `cudart-llama-bin-win-cuda-*.zip`)*
   - **macOS (Apple Silicon Metal)**: `llama-<tag>-bin-macos-arm64.tar.gz`

2. **Extract Into a Versioned Folder & Point `current` to It**:
   - **Linux / macOS**:
     ```bash
     mkdir -p ~/.local/opt/llama.cpp/<tag>
     tar -xzf llama-<tag>-bin-*.tar.gz -C ~/.local/opt/llama.cpp/<tag> --strip-components=1
     ln -sfn ~/.local/opt/llama.cpp/<tag> ~/.local/opt/llama.cpp/current
     ```
   - **Windows PowerShell**:
     ```powershell
     Expand-Archive .\llama-<tag>-bin-*.zip -DestinationPath "$env:LOCALAPPDATA\llama.cpp\<tag>"
     cmd /c mklink /J "$env:LOCALAPPDATA\llama.cpp\current" "$env:LOCALAPPDATA\llama.cpp\<tag>"
     ```

3. **Launch Headless on Loopback (`127.0.0.1:8080`)**:
   ```bash
   # Optional on multi-GPU rigs: list devices first
   ~/.local/opt/llama.cpp/current/llama-server --list-devices

   # Conservative universal starter launch (tune ctx, ubatch, cache-ram & GPU pinning via APPRENTICE_GPU_OPTIMIZATION_GUIDE.md)
   ~/.local/opt/llama.cpp/current/llama-server \
     --model /path/to/your-model.gguf \
     --alias your-model-alias \
     --host 127.0.0.1 --port 8080 \
     --n-gpu-layers 99 --ctx-size 32768 --parallel 2 \
     --kv-unified --cache-ram 2048 --flash-attn on \
     --batch-size 2048 --ubatch-size 512 \
     --cache-type-k f16 --cache-type-v f16 --jinja
   ```
   *(Never use `--cache-ram 0` with `--kv-unified`—use `512`–`1024` on `16 GB` host RAM, `2048` on `32 GB`, or `4096` on `64+ GB`. For multi-model serving without a proxy, pass `--models-preset /path/to/models.ini`.)*

4. **Optional Persistent Background Service & Readiness Gate (`wait_ready.py`)**:
   Pairing background startup with a tiny pure-stdlib HTTP 200 readiness waiter prevents `OFFLINE` / `HTTP 503` races during the `4–10 s` model load window. Save `~/.local/opt/llama.cpp/wait_ready.py` *(or `%LOCALAPPDATA%\llama.cpp\wait_ready.py` on Windows)*:
   ```python
   import sys, time, urllib.request
   port, timeout = int(sys.argv[1]), float(sys.argv[2])
   deadline = time.monotonic() + timeout
   while time.monotonic() < deadline:
       try:
           with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2.0) as r:
               if r.status == 200:
                   sys.exit(0)
       except Exception:
           pass
       time.sleep(0.25)
   sys.exit(1)
   ```
   - **Linux `systemd --user`** (`~/.config/systemd/user/llama-server.service`):
     ```ini
     [Unit]
     Description=Apprentice Pinned llama-server
     After=network.target

     [Service]
     Type=simple
     # Multi-GPU Linux: pin vendor ICD (e.g. radeon_icd.json / intel_icd.json) or CUDA UUID (see APPRENTICE_GPU_OPTIMIZATION_GUIDE.md)
     # Environment=VK_DRIVER_FILES=/usr/share/vulkan/icd.d/<vendor>_icd.json
     ExecStart=%h/.local/opt/llama.cpp/current/llama-server \
       --model /path/to/your-model.gguf \
       --alias your-model-alias \
       --host 127.0.0.1 --port 8080 \
       --n-gpu-layers 99 --ctx-size 32768 --parallel 2 \
       --kv-unified --cache-ram 2048 --flash-attn on \
       --batch-size 2048 --ubatch-size 512 \
       --cache-type-k f16 --cache-type-v f16 --jinja
     ExecStartPost=/usr/bin/python3 -B %h/.local/opt/llama.cpp/wait_ready.py 8080 45
     Restart=on-failure
     RestartSec=3
     TimeoutStartSec=60
     TimeoutStopSec=15
     KillSignal=SIGTERM

     [Install]
     WantedBy=default.target
     ```
     Enable via `systemctl --user daemon-reload && systemctl --user enable --now llama-server.service`, and optionally wire `~/.config/environment.d/apprentice.conf` (`APPRENTICE_CMD_START` / `LOAD` = `"systemctl --user start llama-server.service"`, `UNLOAD` / `STOP` = `"systemctl --user stop llama-server.service"`).
   - **macOS `launchd`**: Create `~/Library/LaunchAgents/com.apprentice.llama-server.plist` (`RunAtLoad=true`, `KeepAlive=true`) invoking `~/.local/opt/llama.cpp/current/llama-server` with your tuned flags, and load via `launchctl load -w ~/Library/LaunchAgents/com.apprentice.llama-server.plist`.
   - **Windows Scheduled Task / PowerShell**: Launch `%LOCALAPPDATA%\llama.cpp\current\llama-server.exe` at user logon (hidden window, loopback `--host 127.0.0.1 --port 8080`) followed by `py -3 -B "$env:LOCALAPPDATA\llama.cpp\wait_ready.py" 8080 45`.

5. **Canary-Before-Promote Upgrades & 1-Command Rollback**:
   Extract any new `<new-tag>` into its own sibling folder, test it on `:8081` (`APPRENTICE_API_URL=http://127.0.0.1:8081/v1 python3 -B -m apprentice calibrate`), and repoint `current` **only** after verifying `vram_regime == "full_vram"` and expected `pp_tok_s` / `tg_tok_s`. To roll back at any time, repoint `current` to the previous `<tag>` folder and restart.

6. **Optimize & Calibrate Your GPU**:
   Run [`APPRENTICE_GPU_OPTIMIZATION_GUIDE.md`](../APPRENTICE_GPU_OPTIMIZATION_GUIDE.md) (**Track 1: Quick Optimization**, `~1–2 min`), then verify with:
   ```bash
   python3 -B -m apprentice calibrate
   ```

</details>

---

## Part 2 — Every AI-Guided Setup Question Explained

When you run AI-Guided Setup (`APPRENTICE_START_HERE.md`), your assistant first checks your computer in read-only mode, then walks you through **four plain decisions** before writing a single file. If any of those options felt technical or intimidating at first glance, this section explains what each question actually means and how to pick the right answer for your machine.

### Question 1: Operating Mode & GPU Tier (`0-GPU` vs. `Tier S` vs. `Tier M` vs. `Tier L`)

Apprentice doesn't lock you to any graphics-card brand—it works on **NVIDIA**, **AMD**, **Intel**, **Apple Silicon**, or **no GPU at all**. Instead of asking for your GPU brand, it sizes capabilities around **how much video memory (VRAM) your machine has**, so any local model stays `100%` inside fast GPU memory instead of spilling into slow system RAM.

*(Not sure how much VRAM your computer has? You do not need to look it up—during AI-Guided Setup, your assistant inspects your hardware automatically via `probe_local_gpus()` and tells you which tier fits your exact machine.)*

#### GPU & VRAM Breakdown

| Tier | VRAM Class & Example Hardware | Typical Local Model & Context | What Runs Locally on Your Machine |
| :--- | :--- | :--- | :--- |
| **`0-GPU`** *(Always On Turn 1)* | **Any CPU (`0` VRAM)** — CPU-only desktops, servers, integrated graphics, or laptops running on battery | None needed (pure Python `3.10+`) | Exact symbol/table lookups (`extract`), AST file maps (`outline`), crash-log deduplication (`sieve`), `< 250 ms` syntax & secret checks, and `<= 250 B` unit-test pass receipts. |
| **`Tier S`** *(Compact, `1` slot)* | **`8 GiB` VRAM** *(official floor—`< 8 GiB` cards are user-discretion)*<br>• **NVIDIA:** RTX 3060 Ti, RTX 3070, RTX 4060 (`8 GiB`)<br>• **AMD:** RX 6600, RX 7600 (`8 GiB`)<br>• **Intel:** Arc A750 (`8 GiB`)<br>• **Apple Silicon:** `16 GB` unified-memory Mac *(stays under `70%–75%` ceiling)* | `4B–8B` Q4 (`gemma-4-E4B-it-Q4_K_M`, `Qwen3-4B`, `Qwen3-8B`, `Llama-3.1-8B`) at **`16,384` ctx** sweet spot (`1` slot) | Everything in `0-GPU`, plus single-file fuzzy/meaning-based GPU reads, tight single-file bug reviews (`<= 80` lines / `<= 8 KB`), and 1-slot background overlap. Oversized jobs fall back to `0-GPU` automatically. |
| **`Tier M`** *(Workhorse, `<= 2` slots)* | **`12–24 GiB` VRAM** *(Recommended GPU Sweet Spot)*<br>• **NVIDIA:** RTX 3060 `12 GiB`, RTX 4070 / 5070 (`12 GiB`), RTX 4060 Ti `16 GiB` / 4080 / 5070 Ti / 5080 (`16 GiB`), RTX 3090 / 4090 (`24 GiB`)<br>• **AMD:** RX 6700 XT (`12 GiB`), RX 7800 XT / RX 9070 XT (`16 GiB`, lab-tested), RX 7900 XTX (`24 GiB`)<br>• **Intel:** Arc B580 (`12 GiB`), Arc Pro B60 (`24 GiB`, lab-tested)<br>• **Apple Silicon:** `24–32 GB` unified-memory Mac | `12B–26B` (`gemma-4-12B`, `gpt-oss-20B`, `gemma-4-26B-A4B`) at **`24,576`–`49,152` ctx** (`2` parallel slots on `1` GPU) | Everything in `Tier S`, plus **2-slot parallel** multi-file reads, multi-file PR diff bug reviews (`<= 160 KB`, `0.0%` false alarms), and bounded `30`–`80` line local starter file drafting with syntax + smoke tests. |
| **`Tier L`** *(Powerhouse, `<= 3` slots)* | **`24–32+ GiB` VRAM**<br>• **NVIDIA:** RTX 5090 (`32 GiB`), high-VRAM workstation GPUs, or `24 GiB` cards (RTX 3090 / 4090) running `30B–35B` MoE models<br>• **AMD / Intel:** `24 GiB` cards (RX 7900 XTX, Arc Pro B60) running `30B–35B` MoE models, or `32+ GiB` workstation cards<br>• **Apple Silicon:** `64+ GB` unified-memory Mac Studio / MacBook Pro | `>= 30B` at `>= 49,152` ctx (`Qwen4-35B-A3B`, `Qwen3-Coder-30B-A3B`, `Nemotron-3-Nano-30B-A3B`, `GLM-4.7-Flash`) or `>= 27B` dense at `>= 65,536` ctx (`Qwen3-32B`) | Everything in `Tier M`, plus **Wave `4` live** capabilities: async-only exclusive `deep=True` reasoning (`read` `<= 28K` in / `review` `<= 4` files), wide `<= 12`-file / `<= 320 KB` PR diff reviews, `<= 130`-line brand-new drafts (`> 100L` async), `<= 160 KB` sync `tasks=`, and `2`–`3` parallel slots (`2` canonical on `24 GiB`, `3` on `32–48 GiB` / dual-GPU). *(Note: `read.map` is deferred in favor of instant `0-GPU outline` + `extract`.)* |

*(Example cards above are representative VRAM classes—any NVIDIA, AMD, Intel, or Apple Silicon GPU with matching VRAM works identically because Apprentice classifies tiers from live model size, context window, and calibrated speed rather than a hardcoded card list.)*

#### How to Pick Your Tier (No Guesswork Needed)

- **Have no dedicated GPU, or work mostly on laptop battery?** Pick **`0-GPU`**. You still get `96.0%`–`99.2%` shrinkage on exact file lookups and cleaner test/diff output (`-31.0%` messy-diff prompt volume in `r1.1.0` testing) with zero downloads and negligible power draw.
- **Have an `8 GiB` graphics card?** Pick **`Tier S`**. Use a compact `4B–8B` model (`gemma-4-E4B-it-Q4_K_M` at `16,384` context is verified) so everything fits comfortably in VRAM without bogging down your system.
- **Have a `12 GiB`, `16 GiB`, or `24 GiB` graphics card?** Pick **`Tier M`**—this is the recommended local-GPU sweet spot because it unlocks **two parallel slots on one GPU**, multi-file PR reviews, and `30`–`80` line local starter drafts. Keep at least `1.5–3.5 GiB` of free VRAM headroom (`2.5–3.5 GiB` if that same card drives your desktop monitors).
- **Have a `24–32+ GiB` workstation GPU (or `64+ GB` Apple Silicon Mac)?** Pick **`Tier L`** to run `30B–35B+` models (`2` slots on `24 GiB` single GPU, `3` slots on `32–48 GiB` / dual-GPU) and unlock Wave `4` async `deep=True` reasoning, wide `<= 12`-file diff reviews, and `<= 130`-line drafts—or run a fast `Tier M` model if you prioritize snappy latency. On **Apple Silicon**, keep model weights plus KV cache within **`70%–75%` of total unified memory** so macOS stays responsive.

> [!NOTE]
> **What Is `degraded_offload` (and Why Does Apprentice Care)?**
>
> If you load a model that is slightly too big for your graphics card, the server quietly spills leftover layers onto slower host RAM. That tanks local speed (`< 25.0 tok/s` decode or `< 400.0 tok/s` prefill, or `< 85%` in VRAM), which would make your chat feel sluggish. Whenever Apprentice detects `degraded_offload`, it protects your session by dropping back to instant **`0-GPU`** automatically and warning you to pick a smaller quant or context window.

---

### Question 2: Which Local GPU Server Backend Should I Use? *(Only If Opting Above `0-GPU`)*

If you stay in `0-GPU` Mode, your AI skips this question completely. If you want local GPU offloading, your assistant asks which local program will host the model on `127.0.0.1` (your own machine only—never exposed to the internet):

- **Direct Pinned `llama-server` (`llama.cpp` on `:8080`) — *(Recommended Default)***: Pick this if you want the fastest, most predictable setup. It is a single pure-C++ executable with **no background auto-updates**, supports Apprentice's unified 2-slot memory (`--kv-unified --parallel 2`) natively, and lets you roll back a version in one command by repointing a symlink/junction.
- **LM Studio (`:1234`)**: Pick this if you already use LM Studio and want a visual desktop app for browsing and downloading models. Just turn off automatic extension-pack updates (`autoUpdateExtensionPacks: false`), enable **Flash Attention** and **Offload KV Cache to GPU**, set **Parallel Requests = `2`** (on `Tier M`), and turn **thinking/reasoning Off**.
- **Ollama (`:11434`)**: Pick this if you already run Ollama as a background service and want zero new binaries. Keep in mind though, Ollama uses per-slot KV memory, so Apprentice typically runs **`1` effective slot** on Ollama rather than `2`.
- **`llama-swap` (`:8080`) or `vLLM` / `SGLang`**: Pick these only if you already run a multi-model proxy or custom OpenAI-compatible server on loopback.

**What about the "Quick vs. Deep Optimization" question?**

Right after your GPU server starts, your assistant offers **Track 1 — Quick Optimization (`~1–2 min`)** by default. Say **yes** to Quick Optimization—it checks your VRAM/RAM headroom, applies safe flags, and runs one `~6 s` calibration check (`python3 -B -m apprentice calibrate`) to confirm `ONLINE_READY` and `full_vram`. You can skip **Track 2 — Deep Optimization (`~5–15 min`)** during initial setup and run it anytime later if you want to benchmark micro-batch (`-ub`) or KV-cache tweaks for extra throughput.

---

### Question 3: GPU Gate Policy (`auto` vs. `ask` vs. `off`)

This setting controls **when** Apprentice is allowed to wake up your local GPU (`APPRENTICE_GPU_GATE` or `"gpu_gate"` in `.apprentice.json`). **`0-GPU` CPU tools stay on from Turn 1 under all three settings:**

| Policy | What It Does | Pick This If... |
| :--- | :--- | :--- |
| **`auto`** *(Recommended)* | **Smart cruise control.** Uses your local GPU automatically when you chat with heavy **Deep / Frontier** cloud models, and steps back to instant `0-GPU` when you switch to **Fast Everyday** cloud models (where waiting on a GPU isn't worth the extra seconds). | You want "set it and forget it" quota savings on a desktop or plugged-in laptop. |
| **`ask`** | **Ask me first.** Keeps `0-GPU` active all the time, while waiting for your explicit OK before running local GPU calls in a session. | You use a laptop on battery often, share a workstation, or like approving GPU spin-ups manually. |
| **`off`** | **Strict CPU-only lock.** Never probes or touches a local GPU server. | You have a CPU-only machine or want to reserve 100% of your GPU for rendering, CAD, or gaming. |

**Can I change my mind mid-chat?** Yes, without restarting anything. Just tell your assistant to pause GPU (`0gpu`) when unplugging onto battery power or launching a game, turn it back on (`on`) once plugged back in, or pause everything (`off`) for the rest of that chat.

---

### Question 4: Target AI Client & Safe Install Location

Your assistant asks which AI editor(s) you use so it can wire up the right plugin layout, rules (`<= 800 B`), and hooks without touching unrelated files:

| Client Option | Default Install Location (Linux / macOS) | Default Install Location (Windows) |
| :--- | :--- | :--- |
| **`antigravity`** | `~/.gemini/config/plugins/apprentice` | `%USERPROFILE%\.gemini\config\plugins\apprentice` |
| **`claude`** | `~/.claude/apprentice` | `%USERPROFILE%\.claude\apprentice` |
| **`cursor`** | `~/.cursor/apprentice` | `%USERPROFILE%\.cursor\apprentice` |
| **`generic`** | `<workspace>/.apprentice-plugin` | `<workspace>\.apprentice-plugin` |
| **`all`** | Installs `antigravity`, `claude`, and `cursor` into their dedicated folders above. | Same per-client folders above. |

**Why does setup always show a `--dry-run` preview first?** Because Apprentice's installer enforces strict path safety: it prints every planned file before writing a byte, refuses dangerous paths (`/`, drive roots, `$HOME`, `$PWD`, symlinks/NTFS junctions, or non-empty foreign directories), and records every owned file in `.apprentice-manifest.json` so `--uninstall` stays surgical.

---

### Quick Clarification: Full Plugin Install vs. `uvx apprentice-mcp`

Users sometimes wonder why both a Git clone installer and a PyPI `uvx` command exist. They serve two different jobs:

| Aspect | Full Plugin Install (`APPRENTICE_START_HERE.md` / `install.sh` / `install.ps1`) | Standalone PyPI (`uvx apprentice-mcp`) |
| :--- | :--- | :--- |
| **Setup Effort** | One clone + one command (or AI-guided walkthrough). | Zero clone—run straight from PyPI in any MCP client config. |
| **What It Includes** | All `4` MCP tools **plus** always-on compact editor rules (`<= 800 B`), automatic PreInvocation hooks, GPU calibration, and local benchmarks. | The `4` pure-stdlib MCP tools over stdio only (no automatic editor rules or session hooks). |
| **Best Choice For** | Daily use in Antigravity, Claude Code, or Cursor so Apprentice runs quietly on Turn 1 without manual prompting. | Quick evaluation or custom MCP hosts where you wire your own instructions. |

---

## Part 3 — Your First Session, Everyday Examples & Maintenance

### What Your First Session Looks Like

No special commands required—chat with your AI assistant normally while Apprentice works in the background:

| What You Ask Your AI | What Apprentice Does Behind the Scenes |
| :--- | :--- |
| *"Where do we validate loopback URLs and block secret files?"* | Shrinks `50,079 B`–`70,022 B` code down to `1,730 B`–`3,805 B` of exact, disk-verified line slices. |
| *"Review my uncommitted git changes for real bugs."* | Skips noisy docs/lockfiles, runs `< 250 ms` CPU checks + local GPU diff review (`0.0%` false-alarm clutter). |
| *"Run unit tests and tell me what broke."* | Runs `unittest`/`pytest` locally and returns a `<= 250 B` PASS receipt or only failing tracebacks. |
| *"Write a fresh unit test file (30–80 lines on Tier M; up to 130 lines on Tier L) for the parser helpers."* | *(Tier M/L)* Drafts, syntax-checks, and smoke-tests locally—saving `+2,221` to `+2,732` weighted cloud tokens with zero overwrites. |
| *"Pause Apprentice GPU—I'm switching to battery power (or launching a game)."* | Switches cleanly to `0-GPU` Mode so GPU draw drops to zero while CPU tools keep protecting your cloud quota. |

### Optional CLI Commands & Quick Benchmarks

```bash
python3 -B -m apprentice status
python3 -B -m apprentice calibrate
python3 -B -m apprentice read --mode auto --task "Summarize tool schemas" --file apprentice/mcp_stdio.py
python3 -B -m apprentice read --mode extract --task "check_allowed MIN_READ_FLOOR_BYTES" --file apprentice/capabilities.py
python3 -B -m apprentice review --repo .

# Built-in Platform 1 setup & tuning advisor (~30-60 s, 0-GPU or local GPU + optional --embed-url)
python3 -B -m apprentice compare-models --probe --format text --out /tmp/model_a.json
python3 -B -m apprentice compare-models --compare /tmp/model_a.json /tmp/model_b.json --format text
# Optional standalone deep Dual-Scorecard ecosystem (BASE-V1 + STRESS-V1 + D2D + SVG charts):
# git clone https://github.com/Alchemical-3D/Alchemical-Benchmarks && python3 -B bench.py run
```

### Updating & Clean Uninstall

- **Updating Apprentice Later**: Open a fresh chat and ask your AI to follow **[🔄 APPRENTICE_UPDATE.md](../APPRENTICE_UPDATE.md)** (4-wave, compaction-safe upgrade with `--inspect`, `--sync-installed`, rollback anchors, and [`CHANGELOG.md`](../CHANGELOG.md)).
- **Clean Uninstall**: Removes **only** Apprentice-owned files recorded in `.apprentice-manifest.json` without touching foreign files:
  ```bash
  # Linux / macOS
  bash install.sh --client antigravity --uninstall

  # Windows PowerShell
  .\install.ps1 -Client antigravity -Uninstall

  # Direct Python (any OS)
  python3 -B scripts/install.py --client antigravity --uninstall
  ```

### Next Steps

- See all quota and speed charts in **[📊 Benchmarks & Savings Explained](Benchmarks_and_Savings_Explained.md)**.
- Customize GPU gates, model allowlists, and private custom validators in **[🧩 Modularity Guide](Modularity_and_Customization_Guide.md)**.
- Browse common questions and status messages in **[❓ FAQ](FAQ.md)**.

***
*Documentation prepared with AI editorial assistance • Engineered & maintained by [Alchemical-3D](https://github.com/Alchemical-3D).*
