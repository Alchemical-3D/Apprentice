<div align="center">

# 🚀 Apprentice Quick-Start & Setup Guide

**Start Saving Cloud Quota With Instant `0-GPU` Tools First — Plug In a Local GPU Whenever You're Ready**

[**🏠 Main Landing Page**](../README.md) &nbsp;•&nbsp; [**📊 Quota & Speed Charts**](Benchmarks_and_Savings_Explained.md) &nbsp;•&nbsp; [**🧩 Modularity Guide**](Modularity_and_Customization_Guide.md) &nbsp;•&nbsp; [**❓ FAQ**](FAQ.md) &nbsp;•&nbsp; [**🏗️ Technical Specs**](../ARCHITECTURE.md)

</div>

---

## 1. What You Need Before Starting

- **Python `3.10+`** (uses Python's built-in standard library only—**zero `pip install`**, **zero virtual environments**, and **zero Admin rights**).
- **One supported client**: **Antigravity**, **Claude Code**, **Cursor**, or any **MCP** editor on **Windows, macOS, or Linux**.
- **Optional (Local GPU only)**: **LM Studio**, **Ollama**, or **llama.cpp** running locally. You do **not** need this to start.

---

## 2. Path A — Instant Start (Zero GPU Required)

Start here on any workstation—desktop, server, or laptop. One short install wires up Apprentice's plugin rules, MCP server, and hooks so **`0-GPU` Mode** begins trimming file clutter and saving cloud quota on Turn 1.

### Step 1: Clone the Repository

```bash
git clone https://github.com/Alchemical-3D/Apprentice.git
cd Apprentice
```

### Step 2: Deploy Apprentice (Choose AI-Guided or Direct Terminal)

**Method 1 — AI-Guided Setup *(Recommended & Default)*:**
Open your AI editor inside the cloned `Apprentice` folder and say:
```text
Read APPRENTICE_START_HERE.md and set up Apprentice for my machine.
```
Your AI follows [`APPRENTICE_START_HERE.md`](../APPRENTICE_START_HERE.md) to detect your OS, CPU, GPU/VRAM, and editor, explain what each tier (`0-GPU` / `Tier S` / `Tier M` / `Tier L`) uses on your specific machine, preview changes with `--dry-run`, install via `scripts/install.py`, and optionally calibrate your local GPU.

---

**Method 2 — Direct Terminal Install *(Linux / macOS `install.sh`)*:**
```bash
# Preview first, then install for Antigravity (default target: ~/.gemini/config/plugins/apprentice)
bash install.sh --dry-run
bash install.sh

# Or pick claude, cursor, generic, or all (add --uninstall anytime to remove cleanly)
bash install.sh --client claude
bash install.sh --client cursor
bash install.sh --client generic
bash install.sh --client all
```

**Method 2 — Direct Terminal Install *(Windows PowerShell `install.ps1`)*:**
```powershell
.\install.ps1 -Client antigravity -DryRun
.\install.ps1 -Client antigravity
# Or: -Client claude | cursor | generic | all (add -Uninstall anytime to remove cleanly)
```
---

**Method 3 — Direct Python *(Any OS)*:**
```bash
python3 -B scripts/install.py --client antigravity --dry-run
python3 -B scripts/install.py --client antigravity
# Add --uninstall anytime to remove only Apprentice-owned files tracked in .apprentice-manifest.json
```

*(All install methods run the same pure-Python `scripts/install.py` engine: blocks dangerous targets such as `/`, drive roots, `$HOME`, `$PWD`, symlinks, and non-empty foreign directories; writes BOM-free UTF-8 JSON with safely quoted paths; preserves directory inodes on upgrades; and tracks installed files in `.apprentice-manifest.json`.)*

### Step 3: Verify Offline (and Optional Quick Benchmark)

```bash
# Check discovery & active status
python3 -B -m apprentice status

# Optional: run all 224 offline unit, cross-hardware, safety & rollback tests
python3 -B -m unittest discover -s tests -v

# Optional: fast cross-hardware sanity benchmark (works on 0-GPU, Tier S, M, L, or 1-slot servers)
python3 -B benchmarks/benchmark_suite.py run --quick
```

*(On Windows, swap `python3` for `python` or `py -3` if needed.)*

Open a fresh chat in your editor and work normally—`0-GPU` tools (`extract`, `outline`, `sieve`, `slice`, syntax/secret checks, and short test receipts) are now active behind the scenes.

---

## 3. Path B — Add a Local GPU (Workstations & Plugged-In Laptops)

Whenever you want fuzzy conceptual reads, second-opinion PR bug reviews, and local `30`–`80` line file drafting, turn on a local server on your desktop workstation (or on a laptop plugged into wall power—you can switch back to `0-GPU` anytime when running on battery). Apprentice auto-detects GPUs across **NVIDIA**, **Apple Silicon (Metal)**, **AMD**, and **Intel** and auto-discovers standard loopback ports with zero config editing:

| Local Server | Default Loopback URL | Best For |
| :--- | :--- | :--- |
| **LM Studio** | `http://127.0.0.1:1234` | Visual UI for models, context size, and parallel slots. |
| **Ollama** | `http://127.0.0.1:11434` | Lightweight background service across Windows, macOS, and Linux. |
| **llama.cpp** | `http://127.0.0.1:8080` | Direct high-performance server for power users. |
| **OpenAI-Compatible** | `APPRENTICE_API_URL` | vLLM, MLX-LM, or any local loopback OpenAI-compatible endpoint. |

### Local Model Sizing Tips
Keeping your model **`100%` inside GPU VRAM** matters far more than raw parameter count:

1. **Avoid CPU Layer Offloading**: Keep the model `>= 85%` VRAM resident. If a model spills onto slow system RAM, Apprentice flags `degraded_offload` and falls back cleanly to `0-GPU` so your chat never hangs.
2. **Match Your VRAM Tier**:
   - **`~8 GB` (`Tier S`)**: Compact `4B`–`8B` model (`1` slot).
   - **`12`–`24 GB` (`Tier M` Sweet Spot)**: `12B`–`26B` model—our verified reference uses **`gemma-4-26B-A4B-it`** (`UD-IQ3_S` on `16 GiB` cards or `UD-Q4_K_XL` on `24 GiB` cards) at `49,152` context, **`2` parallel slots** (`--parallel 2`), **Flash Attention `on`**, **`f16` KV cache** (`q8_0` if VRAM is tight), and **thinking `off`**.
3. **Run One Quick Calibration**:
   ```bash
   python3 -B -m apprentice calibrate
   ```
   Runs a fast 2-phase prefill and decode probe, caches real speeds locally, and confirms full-VRAM residency.

---

## 4. Your First Session

No special syntax required—work with your AI assistant normally:

| What You Ask Your AI | What Apprentice Does Behind the Scenes |
| :--- | :--- |
| *"Where do we validate loopback URLs and block secret files?"* | Shrinks `50,079 B`–`70,022 B` code down to `1,730 B`–`3,805 B` of exact, disk-verified line slices. |
| *"Review my uncommitted git changes for real bugs."* | Skips noisy docs/lockfiles, runs `< 250 ms` CPU checks + local GPU diff review (`0%` false-alarm clutter). |
| *"Run unit tests and tell me what broke."* | Runs `unittest`/`pytest` locally and returns a `<= 250 B` PASS receipt or only failing tracebacks. |
| *"Write a fresh unit test file (30–80 lines) for the parser helpers."* | *(Tier M/L)* Drafts, syntax-checks, and smoke-tests locally—saving `2,194`–`2,621` weighted cloud tokens with zero overwrites. |
| *"Pause Apprentice GPU—I'm switching to battery power (or launching a game)."* | Switches cleanly to `0-GPU` Mode so GPU draw drops to zero while CPU tools keep protecting your cloud quota. |

### Optional CLI Commands

```bash
python3 -B -m apprentice status
python3 -B -m apprentice calibrate
python3 -B -m apprentice read --mode auto --task "Summarize tool schemas" --file apprentice/mcp_stdio.py
python3 -B -m apprentice read --mode extract --task "check_allowed MIN_READ_FLOOR_BYTES" --file apprentice/capabilities.py
python3 -B -m apprentice review --repo .
```

---

## 5. Next Steps

- See all quota and speed charts in **[📊 Benchmarks & Savings Explained](Benchmarks_and_Savings_Explained.md)**.
- Customize GPU gates, model lists, and private custom checks in **[🧩 Modularity Guide](Modularity_and_Customization_Guide.md)**.
- Browse common questions and status messages in **[❓ FAQ](FAQ.md)**.

***

> ☕ **Support Open-Source Development on Ko-fi**
>
> Apprentice is free and open-source with zero cost to entry. If it saved you quota or time, consider [leaving a tip on Ko-fi](https://ko-fi.com/alchemical3d)!
>
> [![Ko-Fi](https://ko-fi.com/img/githubbutton_sm.svg)](https://ko-fi.com/alchemical3d)

***
*Documentation prepared with AI editorial assistance • Engineered & maintained by [Alchemical-3D](https://github.com/Alchemical-3D).*
