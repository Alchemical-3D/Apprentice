# ⚙️ APPRENTICE — START HERE (`AI-Guided Setup, Hardware Tuning & Deployment Launchpad`)

> [!IMPORTANT]
> **AI Agent Bootstrap & Safety Directive (Default Preferred Install Method)**
> When a user points you to `APPRENTICE_START_HERE.md`, act as their **interactive safety mediator and hardware-tuning guide** across the 6 phases below.
> - **Inspect first, mutate second**: Complete Phase 1 (read-only) and Phase 2 (explicit user confirmation) before writing any files.
> - **Always preview with `--dry-run`**: Never run raw `rm -rf`, `Remove-Item -Recurse`, or overwrite a non-empty foreign directory—always deploy through `scripts/install.py` (or `install.sh` / `install.ps1`), which enforces target-path firewalls, BOM-free UTF-8 JSON, safe path quoting, and manifest-tracked cleanup.
> - **Personalize every decision slice to this machine**: Explicitly name the user's detected OS, CPU, GPU(s), VRAM, and client harness when presenting each option, with plain-English examples of *how* and *why* each mode works on their specific hardware.
> - **Hard boundaries**: Never read or echo secrets/credentials (`.env*`, `~/.ssh/id_*`), never `curl`/`iwr` local inference ports (`:1234`/`:11434`/`:8080`) directly (use Apprentice's own Python modules), and never modify `benchmarks/BASELINE_SEAL.json` or `benchmarks/fixtures/`.

---

## Phase 1 — Read-Only Environment & Hardware Reconnaissance

Run these read-only checks from the `Apprentice` repository root (swap `python3` for `py -3` or `python` on Windows, skipping Microsoft Store `WindowsApps` stubs):

```bash
# 1. Verify Python >= 3.10, OS, CPU count, and discrete GPUs/VRAM (pure stdlib)
python3 -B -c "import os, platform, sys; from apprentice.backends import probe_local_gpus; print({'python': sys.version.split()[0], 'exe': sys.executable, 'os': platform.system(), 'arch': platform.machine(), 'cpu_cores': os.cpu_count(), 'gpus': probe_local_gpus()})"

# 2. Check active Apprentice status & auto-discover any live loopback backend (:1234 / :11434 / :8080)
python3 -B -m apprentice status
```

*(On Linux, macOS Apple Silicon Metal, Windows NVIDIA `nvidia-smi`, and Windows AMD/Intel `winreg`, `probe_local_gpus()` reports detected GPUs automatically; if a headless container, VM, or unsupported driver returns empty, note the host's RAM / GPU from OS system info so your recommendations stay machine-specific.)*

---

## Phase 2 — Machine-Specific Decision Slices (Confirm With User Once)

Summarize what you detected on **this exact machine**, then walk the user through these three decision slices—explicitly naming **which hardware on their machine** powers each option and giving concrete examples of how it works:

### Slice A — Operating Mode & Hardware Tier (`0-GPU` vs. `Tier S` vs. `Tier M` vs. `Tier L`)
Map the user's detected CPU and GPU/VRAM directly onto the options below (call out which tiers fit `>= 85%` in their VRAM vs. which would spill onto CPU RAM and trigger `degraded_offload`):

| Mode / Tier | Hardware Used on This Machine | What It Does (Plain-English Examples) | Best Fit |
| :--- | :--- | :--- | :--- |
| **`0-GPU` (Always Active Turn 1)** | **Your CPU (`<detected cores>`)** — `0` VRAM, negligible battery draw. | Exact symbol/table/BOM lookups (`extract`), AST module maps (`outline`), crash-log deduplication (`sieve`), `<250 ms` syntax/secret checks & `<= 250 B` unit-test pass receipts (`review`). | Every machine; ideal for CPU-only rigs and laptops on battery. |
| **`Tier S` (`~8 GiB` VRAM, `1` slot)** | **Your `<detected GPU>`** running a `4B–8B` model (`<= 12K` ctx, or unknown models `<= 16K` ctx). | Adds 1-file fuzzy conceptual reads (`auto`/`answer`), tight 1-file code-diff bug reviews (`<= 80L / 8 KB`), and 1-slot background overlap. | `8 GiB` GPUs or compact laptops plugged into wall power. |
| **`Tier M` (`12–24 GiB` VRAM, `2` slots)** | **Your `<detected GPU>`** running a `12B–26B` model (`> 12K` ctx, e.g., `49K` ctx + `2` parallel slots). | Adds **2-slot parallel** multi-file reads (`tasks=`), multi-file PR diff critic (`<= 160 KB`, `0%` false-alarm clutter), and bounded `30–80` line brand-new file drafting (`apprentice_draft`) with syntax + smoke checks. | `12–24 GiB` discrete GPUs or unified-memory Apple Silicon. *(Recommended GPU sweet spot.)* |
| **`Tier L` (`24–32+ GiB` VRAM, up to `3` slots)** | **Your `<detected GPU>`** running `>= 30B` @ `>= 49K` ctx (or `>= 27B` dense @ `>= 65K`). | Same Wave `3B` capabilities with wider `3`-slot headroom and `<= 320 KB` diff ceiling (`Wave 4` deep features remain safely gated until validated). | High-VRAM workstations (`24–32+ GiB`). |

### Slice B — Local GPU Gate Policy (`APPRENTICE_GPU_GATE`)
Explain how each policy behaves on their machine and ask which they prefer:
- **`auto` *(Recommended default)***: `0-GPU` stays ON from Turn 1 for every cloud model; local GPU engages automatically for **Mid-Deep / Frontier** cloud models and automatically pauses to `0-GPU` on **Fast** cloud models. You can pause GPU anytime mid-chat (`action="0gpu"`) when unplugging or gaming.
- **`ask`**: `0-GPU` stays ON from Turn 1; local GPU stays OFF until you explicitly approve it per session (great for laptops frequently on battery).
- **`off`**: Permanently locks **`0-GPU` Mode** (zero local GPU probes or spin-ups).

### Slice C — AI Client & Safe Destination Directory
Confirm which editor harness(es) to wire up and display the exact safe destination path:
- `antigravity` $\rightarrow$ `~/.gemini/config/plugins/apprentice` *(Windows: `%USERPROFILE%\.gemini\config\plugins\apprentice`)*
- `claude` $\rightarrow$ `~/.claude/apprentice` *(Windows: `%USERPROFILE%\.claude\apprentice`)*
- `cursor` $\rightarrow$ `~/.cursor/apprentice` *(Windows: `%USERPROFILE%\.cursor\apprentice`)*
- `generic` $\rightarrow$ `<workspace>/.apprentice-plugin`
- `all` $\rightarrow$ Installs `antigravity`, `claude`, and `cursor` to their default dedicated folders.

---

## Phase 3 — Safe Dry-Run Preview & Manifest-Tracked Install

1. **Always preview first** (makes `0` disk changes and validates all target-directory safety guards):
   - **Linux / macOS**: `bash install.sh --client <client> --dry-run`
   - **Windows PowerShell**: `.\install.ps1 -Client <client> -DryRun`
   - **Direct Python (any OS)**: `python3 -B scripts/install.py --client <client> --dry-run`
2. Show the user the exact destination path and file list from `--dry-run`.
3. **Execute the live install** once confirmed:
   - **Linux / macOS**: `bash install.sh --client <client>`
   - **Windows PowerShell**: `.\install.ps1 -Client <client>`
   - **Direct Python (any OS)**: `python3 -B scripts/install.py --client <client>`

*(All three paths run the same pure-Python `scripts/install.py` engine: blocks `/`, drive roots, `$HOME`, `$PWD`, repo roots, symlinks, and non-empty foreign directories; writes BOM-free UTF-8 JSON with safely quoted paths; preserves directory inodes on upgrades; and records `.apprentice-manifest.json`.)*

---

## Phase 4 — Offline Verification Gate

Confirm the installation and safety firewalls pass offline before touching any GPU:

```bash
# Fast safety + installer smoke
python3 -B -m unittest tests/test_installer_safety.py tests/test_safety.py -v

# Optional: full offline suite (all unit, safety, wave-gate & rollback tests)
python3 -B -m unittest discover -s tests -v
```

---

## Phase 5 — Optional Local GPU Calibration, Tuning & Benchmark

If Phase 1 found a live local backend (`LM Studio :1234`, `Ollama :11434`, or `llama.cpp :8080`) and the user opted into Hybrid GPU mode:

1. **Run 2-Phase Micro-Calibration**:
   ```bash
   python3 -B -m apprentice calibrate
   ```
2. **Interpret the live readout for the user's specific GPU**:
   - Confirm `state == "ONLINE_READY"`, `tier` (`S`/`M`/`L`), `vram_regime == "full_vram"`, `pp_tok_s`, `tg_tok_s`, `max_slots`, and `context_length`.
   - **If `vram_regime == "degraded_offload"`** (`tg < 25 tok/s`, `pp < 400 tok/s`, or `< 85%` VRAM): Explain clearly that the loaded model spilled onto system RAM and recommend a smaller quant/model that fits `100%` in their detected VRAM (Apprentice safely falls back to `0-GPU` in the meantime).
   - **Tier M (`16–24 GiB`) Tuning Checklist**: Recommend **`2` parallel slots** (`--parallel 2`), **Flash Attention `on`**, **`f16` KV cache** (`q8_0` if VRAM is tight), and **thinking `off`** (`enableThinking: false`) so parallel reads and drafts hit peak speed.
3. **Optional Empirical Proof (Ask Before Running)**:
   - Offer a fast cross-hardware 1-trial sanity check (auto-adapts to `0-GPU`, `Tier S`, `Tier M`, `Tier L`, and `1`-slot backends like Ollama):
     ```bash
     python3 -B benchmarks/benchmark_suite.py run --quick
     ```
   - Or, on a `Tier M` / `Tier L` `2`-slot workstation, offer the full SHA-256 sealed `26`-vector (`N=3`) baseline suite:
     ```bash
     python3 -B benchmarks/benchmark_suite.py run --tier M --min-slots 2
     ```

---

## Phase 6 — Optional Customization & Clean Uninstall

- **Workspace Config (`.apprentice.json`)**: Optionally configure `gpu_gate` (`"auto"` / `"ask"` / `"off"`), `model_allowlist` / `model_denylist`, or `forbidden_segments`. *(See [`docs/Modularity_and_Customization_Guide.md`](docs/Modularity_and_Customization_Guide.md).)*
- **Private Custom Validators (`~/.config/apprentice/validators.json`, chmod `0600`)**: User-owned only—Apprentice intentionally ignores `validators` inside repository `.apprentice.json` files.
- **Safe Manifest-Tracked Uninstall**: Removes **only** Apprentice-installed files without touching foreign files:
  - **Linux / macOS**: `bash install.sh --client <client> --uninstall`
  - **Windows PowerShell**: `.\install.ps1 -Client <client> -Uninstall`
  - **Direct Python (any OS)**: `python3 -B scripts/install.py --client <client> --uninstall`

Once setup is verified, tell the user to **open a fresh chat** in their AI editor so the newly installed MCP server, hooks, and rules load cleanly—and summarize their exact active mode, hardware tier, and next steps.
