<div align="center">

# 🚀 Apprentice Quick-Start & Setup Guide

**Get Running With Instant `0-GPU` Savings in a Couple of Commands — Then Optionally Plug In Your Local GPU Whenever You're Ready**

[**🏠 Main Landing Page**](../README.md) &nbsp;•&nbsp; [**📊 Quota & Speed Charts**](Benchmarks_and_Savings_Explained.md) &nbsp;•&nbsp; [**🧩 Modularity Guide**](Modularity_and_Customization_Guide.md) &nbsp;•&nbsp; [**❓ Layman's FAQ**](FAQ.md) &nbsp;•&nbsp; [**🏗️ Technical Specs**](../ARCHITECTURE.md)

</div>

---

## 1. What You Need Before You Start

- **Python `3.10+`** (that's it—Apprentice uses Python's built-in standard library with **zero `pip install`**, **zero virtual environments**, and **zero admin rights**).
- **One supported AI editor or CLI**: **Antigravity**, **Claude Code**, **Cursor**, or any **MCP-compatible** client on **Windows, macOS, or Linux**.
- **Optional (Only for Local GPU Offloading)**: **LM Studio**, **Ollama**, or **llama.cpp** running locally on your computer. You do **not** need this to get started.

---

## 2. Path A — Instant Start (Zero GPU Required)

Start here whether you're on a thin laptop or a heavy desktop. This installs Apprentice's plugin rules, MCP server config, and hooks for your editor so **`0-GPU` Mode** starts trimming file clutter and saving cloud quota on Turn 1.

### Step 1: Clone the Repository

```bash
git clone https://github.com/Alchemical-3D/Apprentice.git
cd Apprentice
```

### Step 2: Run the Installer for Your Editor

**Linux / macOS (`install.sh`):**
```bash
# Antigravity (default target: ~/.gemini/config/plugins/apprentice)
bash install.sh

# Or pick a specific client (claude, cursor, generic, or all)
bash install.sh --client claude
bash install.sh --client cursor
bash install.sh --client generic
bash install.sh --client all
```

**Windows PowerShell (`install.ps1`):**
```powershell
# Antigravity (default)
.\install.ps1 -Client antigravity

# Or pick claude, cursor, generic, or all
.\install.ps1 -Client claude
.\install.ps1 -Client all
```

### Step 3: Verify Everything Works Offline

Run the quick built-in status check (and optional pure-stdlib test suite):

```bash
# Check Apprentice discovery & active status
python3 -B -m apprentice status

# Optional: run all 189 offline unit, safety & rollback tests
python3 -B -m unittest discover -s tests -v
```

*(On Windows, swap `python3` for `python` or `py -3` if needed.)*

That's it for Path A! Restart or open a fresh chat in your AI editor and talk to your assistant normally—Apprentice's **`0-GPU` tools** (`extract`, `outline`, `sieve`, `slice`, syntax/secret checks, and short unit-test receipts) are already active.

---

## 3. Path B — Plugging In a Local GPU (Optional Upgrade)

Whenever you want Apprentice to handle fuzzy conceptual reads, second-opinion bug reviews, and routine `30`–`80` line local file drafting, turn on a local LLM server on your own machine. Apprentice auto-discovers standard local loopback ports with zero manual config editing:

| Local Server | Default Loopback Port | Notes |
| :--- | :--- | :--- |
| **LM Studio** | `http://127.0.0.1:1234` | Great visual UI for picking models, context length, and parallel slots. |
| **Ollama** | `http://127.0.0.1:11434` | Lightweight background service across Windows, macOS, and Linux. |
| **llama.cpp** (`llama-server`) | `http://127.0.0.1:8080` | Direct high-performance server for power users. |

### Recommended Local Model Setup Tips (Plain English)

You don't need to chase massive models to get great results. What matters most is keeping the model **`100%` inside GPU VRAM** so it stays snappy:

1. **Avoid CPU Layer Offloading**: Load a model that fits completely inside your GPU's VRAM (`>= 85%` VRAM resident). If a model spills onto slow system RAM, Apprentice automatically flags `degraded_offload` and falls back to `0-GPU` so your chat never hangs.
2. **Match Your GPU Size**:
   - **`~8 GB` VRAM (`Tier S`)**: Load a compact `4B`–`8B` model (`1` slot).
   - **`12`–`24 GB` VRAM (`Tier M` Sweet Spot)**: Load a `12B`–`26B` model (for example, our verified reference setup uses **`gemma-4-26B-A4B-it`**—`UD-IQ3_S` on `16 GiB` cards or `UD-Q4_K_XL` on `24 GiB` cards) with:
     - **Context length**: `49,152` tokens
     - **Parallel slots**: `2` (`--parallel 2`) so Apprentice can run two tasks side-by-side
     - **Flash Attention**: `on`
     - **KV Cache**: `f16` (or `q8_0` if VRAM is tight)
     - **Thinking / Reasoning mode**: `off` (prevents the local model from burning minutes talking to itself before returning line quotes)
3. **Run One Quick Calibration**:
   ```bash
   python3 -B -m apprentice calibrate
   ```
   This takes just a few seconds (`4.19 s`–`7.31 s` on our reference GPUs), measures your actual prefill and decode speeds, caches your hardware profile locally, and verifies your GPU is running at full VRAM speed.

---

## 4. Your First Session With Apprentice (Plain-English Walkthrough)

You don't need to type special syntax to benefit from Apprentice—just talk to your AI assistant the way you normally would:

| What You Say to Your AI Assistant | What Apprentice Quietly Does Behind the Scenes |
| :--- | :--- |
| *"Where do we validate loopback URLs and block secret files?"* | Shrinks a `50,079 B`–`70,022 B` codebase down to a tiny `1,730 B`–`3,805 B` packet of exact, disk-verified line slices. |
| *"Review my uncommitted git changes for real bugs before I commit."* | Skips noisy docs and lockfiles, checks syntax/secrets in `< 250 ms`, runs a local GPU second-opinion review on real code diffs, and reports proven bugs with `0%` false-alarm clutter. |
| *"Run the unit tests and tell me what broke."* | Runs `unittest`/`pytest` locally and returns either a tiny `<= 250 B` PASS receipt or only the exact failing tracebacks instead of pages of terminal spam. |
| *"Write a fresh 50-line unit test file for the parser helpers."* | *(Tier M/L GPU)* Drafts the new file locally, verifies Python syntax and smoke tests, saves it cleanly (never overwriting existing files), and saves `2,194`–`2,621` weighted cloud output tokens. |
| *"Pause local GPU for a bit—I'm about to play a game."* | Switches your session cleanly to `0-GPU` Mode so your GPU memory stays free while CPU tools keep protecting your cloud quota. |

### Optional CLI Commands (For Terminal Fans)

If you ever want to test Apprentice directly from a terminal window:

```bash
# Check detected backend, tier, slots, and gate mode
python3 -B -m apprentice status

# Calibrate local GPU speed & verify full-VRAM performance
python3 -B -m apprentice calibrate

# Smart auto-read on a file
python3 -B -m apprentice read --mode auto --task "Summarize tool schemas" --file apprentice/mcp_stdio.py

# Fast 0-GPU keyword extraction
python3 -B -m apprentice read --mode extract --task "check_allowed MIN_READ_FLOOR_BYTES" --file apprentice/capabilities.py

# Run instant CPU review on current git changes
python3 -B -m apprentice review --repo .
```

---

## 5. Next Steps

- Want to see what all those percentage savings look like visually? Head to **[📊 Benchmarks & Quota Savings Explained](Benchmarks_and_Savings_Explained.md)**.
- Want to customize GPU gating (`auto`/`ask`/`off`), pin favorite models, or add private custom check scripts? Check out **[🧩 Modularity & Customization Guide](Modularity_and_Customization_Guide.md)**.
- Have questions about laptops, privacy, or status messages? Browse the **[❓ Layman's FAQ](FAQ.md)**.

***

> ☕ **Support Open-Source Development on Ko-fi**
>
> Apprentice is open-source and free for the community with zero cost to entry. If Apprentice has saved you quota or time and you want to support ongoing development, consider [leaving a tip on Ko-fi](https://ko-fi.com/alchemical3d)!
>
> [![Ko-Fi](https://ko-fi.com/img/githubbutton_sm.svg)](https://ko-fi.com/alchemical3d)

***
*Documentation prepared with AI editorial assistance • Engineered & maintained by [Alchemical-3D](https://github.com/Alchemical-3D).*
