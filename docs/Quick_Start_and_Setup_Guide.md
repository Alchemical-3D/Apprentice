<div align="center">

# 🚀 Apprentice Quick-Start & Setup Guide

**Start Saving Cloud Quota With Instant `0-GPU` Tools First — Plug In a Local GPU Whenever You're Ready**

[**🏠 Main Landing Page**](../README.md) &nbsp;•&nbsp; [**📊 Quota & Speed Charts**](Benchmarks_and_Savings_Explained.md) &nbsp;•&nbsp; [**🧩 Modularity Guide**](Modularity_and_Customization_Guide.md) &nbsp;•&nbsp; [**❓ FAQ**](FAQ.md) &nbsp;•&nbsp; [**🏗️ Technical Specs**](../ARCHITECTURE.md)

</div>

---

## 1. What You Need Before Starting

- **Python `3.10+`** (uses Python's built-in standard library only—**zero `pip install`**, **zero virtual environments**, and **zero Admin rights**).
- **One supported client**: **Antigravity**, **Claude Code**, **Cursor**, or any **MCP** editor on **Windows, macOS, or Linux**.
- **Optional (Local GPU only)**: A pinned **`llama-server`** (`llama.cpp`, recommended `r1.1.1` default) or your preferred local backend (`llama-swap`, `LM Studio`, `Ollama`, `vLLM`). You do **not** need this to start.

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

**Method 2A — Direct Terminal Install *(Linux / macOS `install.sh`)*:**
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

**Method 2B — Direct Terminal Install *(Windows PowerShell `install.ps1`)*:**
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

**Method 4 — Standalone MCP Stdio Server via PyPI *(Any MCP Client, No Clone Required)*:**
```bash
uvx apprentice-mcp
```
*(Runs the pure-stdlib MCP server directly from PyPI `apprentice-mcp`; for full IDE plugin rules and lifecycle hooks, use Methods 1–3 above.)*

*(All install methods run the same pure-Python `scripts/install.py` engine: blocks dangerous targets such as `/`, drive roots, `$HOME`, `$PWD`, symlinks/Windows NTFS junctions, and non-empty foreign directories; writes BOM-free UTF-8 JSON with safely quoted paths; preserves directory inodes on upgrades; and tracks installed files in `.apprentice-manifest.json`.)*

### Step 3: Verify Offline (and Optional Quick Benchmark)

```bash
# Check discovery & active status
python3 -B -m apprentice status

# Optional: run the full offline unit, cross-hardware, safety & rollback test suite
python3 -B -m unittest discover -s tests -v

# Optional: fast cross-hardware sanity benchmark (0-GPU / Tier M / L; delegates to sealed benchmark_suite.py)
python3 -B benchmarks/tier_m_benchmark.py run --quick

# Optional: dedicated 12-vector Tier S (8 GB / 1-slot) quick benchmark
python3 -B benchmarks/tier_s_benchmark.py --quick
```

*(On Windows, swap `python3` for `python` or `py -3` if needed.)*

Open a fresh chat in your editor and work normally—`0-GPU` tools (`extract`, `outline`, `sieve`, `slice`, syntax/secret checks, and short test receipts) are now active behind the scenes.

---

## 3. Path B — Add a Local GPU (Workstations & Plugged-In Laptops)

> [!TIP]
> **Looking to Optimize Your GPU & Model Settings?**
>
> This section covers **top-level installation, persistent background services, and upgrades** only. Once your local server is installed and running, use **[`APPRENTICE_GPU_OPTIMIZATION_GUIDE.md`](../APPRENTICE_GPU_OPTIMIZATION_GUIDE.md)** for **Quick Optimization (`~1–2 min` safe hardware tuning)** or **Deep Optimization (`~5–15 min` opt-in efficiency sweeps)**.

Whenever you want fuzzy conceptual reads, second-opinion PR bug reviews, and local `30`–`80` line file drafting, turn on a local server on your desktop workstation (or on a laptop plugged into wall power—you can switch back to `0-GPU` anytime when running on battery). Apprentice auto-detects GPUs across **NVIDIA**, **Apple Silicon (Metal)**, **AMD**, and **Intel** and auto-discovers standard loopback ports with zero config editing:

| Local Server | Default Loopback URL | Status & Best For |
| :--- | :--- | :--- |
| **Pinned `llama-server` (`llama.cpp`)** | `http://127.0.0.1:8080` | **Recommended Default (`r1.1.1`)** — Zero auto-updaters, identical cross-OS flags, native `--kv-unified --parallel 2`, native `/props` build-ID tracking, optional Router Mode (`--models-preset`), 1-command rollback. |
| **`llama-swap`** | `http://127.0.0.1:8080` | Optional user-chosen multi-model proxy over pinned `llama-server` binaries (Apprentice probes `/running` for zero-JIT discovery). |
| **LM Studio** | `http://127.0.0.1:1234` | Optional user-chosen visual UI *(disable extension auto-updates to prevent silent runtime regressions)*. |
| **Ollama** | `http://127.0.0.1:11434` | Optional user-chosen background service *(uses per-slot KV cache; typically `1` effective slot)*. |
| **OpenAI-Compatible (`vLLM` / `SGLang`)** | `APPRENTICE_API_URL` | Optional user-chosen loopback OpenAI-compatible endpoint. |

### Hardened Base Installation — Direct Pinned `llama-server` (`Linux / Windows / macOS`)

To eliminate silent background runtime updates and GUI/display dependencies, Apprentice `r1.1.1` standardizes on official version-pinned **`ggml-org/llama.cpp`** releases installed in **versioned directories** with a `current` symlink/junction for instant rollback:

1. **Download an Official Pinned Release** from [`ggml-org/llama.cpp/releases`](https://github.com/ggml-org/llama.cpp/releases) *(pick a specific `b<NNNN>` tag—never overwrite in place)*:
   - **Linux**: `llama-<tag>-bin-ubuntu-vulkan-x64.tar.gz` *(AMD / Intel / cross-vendor)* or `llama-<tag>-bin-ubuntu-cuda-12.8-x64.tar.gz` *(NVIDIA)* or `llama-<tag>-bin-ubuntu-rocm-10.0-x64.tar.gz`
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
   *(Never use `--cache-ram 0` with `--kv-unified`; use `512`–`1024` on `16 GB` host RAM, `2048` on `32 GB`, or `4096` on `64+ GB`. For multi-model serving without a proxy, pass `--models-preset /path/to/models.ini`. See [`APPRENTICE_GPU_OPTIMIZATION_GUIDE.md`](../APPRENTICE_GPU_OPTIMIZATION_GUIDE.md) to tailor flags and multi-GPU isolation to your exact hardware.)*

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
     # Multi-GPU Linux: pin vendor ICD or CUDA UUID (see APPRENTICE_GPU_OPTIMIZATION_GUIDE.md)
     # Environment=VK_DRIVER_FILES=/usr/share/vulkan/icd.d/intel_icd.json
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
   Run [`APPRENTICE_GPU_OPTIMIZATION_GUIDE.md`](../APPRENTICE_GPU_OPTIMIZATION_GUIDE.md) (**Track 1: Quick Optimization**, `~1–2 min`) to match `--ctx-size`, `--ubatch-size`, `--cache-ram`, and KV settings to your exact GPU and RAM, then verify with:
   ```bash
   python3 -B -m apprentice calibrate
   ```

---

## 4. Your First Session

No special syntax required—work with your AI assistant normally:

| What You Ask Your AI | What Apprentice Does Behind the Scenes |
| :--- | :--- |
| *"Where do we validate loopback URLs and block secret files?"* | Shrinks `50,079 B`–`70,022 B` code down to `1,730 B`–`3,805 B` of exact, disk-verified line slices. |
| *"Review my uncommitted git changes for real bugs."* | Skips noisy docs/lockfiles, runs `< 250 ms` CPU checks + local GPU diff review (`0%` false-alarm clutter). |
| *"Run unit tests and tell me what broke."* | Runs `unittest`/`pytest` locally and returns a `<= 250 B` PASS receipt or only failing tracebacks. |
| *"Write a fresh unit test file (30–80 lines) for the parser helpers."* | *(Tier M/L)* Drafts, syntax-checks, and smoke-tests locally—saving `2,221`–`2,732` weighted cloud tokens with zero overwrites. |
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

- **Updating Apprentice Later**: Open a fresh chat and ask your AI to follow **[🔄 APPRENTICE_UPDATE.md](../APPRENTICE_UPDATE.md)** (4-wave, compaction-safe upgrade + [`CHANGELOG.md`](../CHANGELOG.md)).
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
