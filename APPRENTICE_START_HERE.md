# ⚙️ APPRENTICE — START HERE (`AI-Guided Setup, Hardware Tuning & Deployment Launchpad`)

> [!NOTE]
> **Built for Your AI Agent to Execute — Not a Manual Setup Checklist**
>
> You do not need to work through these phases by hand. This document is a structured setup runbook written specifically for your **AI coding assistant or agent harness** (Antigravity, Claude Code, Cursor, Pi, etc.) to execute safely on your behalf—download or clone the **[Latest Release](https://github.com/Alchemical-3D/Apprentice/releases/latest)**, open a chat inside your `Apprentice` folder, and tell your assistant: *"Please read `APPRENTICE_START_HERE.md` and walk me through setting up Apprentice on this machine."* *(Even if you point your assistant at this page's GitHub URL directly, Phase 0 below instructs it to acquire the latest official tagged release locally first rather than installing off web pages or bleeding-edge `main`.)*
>
> Your assistant will inspect your hardware first, tailor each option to your exact CPU/GPU, preview changes with `--dry-run`, and ask your confirmation before writing anything. Everything stays plain and human-readable though, so feel free to use this page as reference material—or jump to the **[Quick-Start & Setup Guide](docs/Quick_Start_and_Setup_Guide.md)** if you prefer running the terminal installer manually.

---

> [!IMPORTANT]
> **AI Agent Bootstrap & Safety Directive (Default Preferred Install Method)**
>
> When a user points you to `APPRENTICE_START_HERE.md` (locally or via a GitHub URL), act as their **interactive safety mediator and hardware-tuning guide** across Phases 0–6 below.
> - **Release-first acquisition (no web-page installs, no `main` by default)**: Always complete Phase 0 first. NEVER install by curling/copying individual scripts from GitHub web pages (`github.com/.../blob/...` or `raw.githubusercontent.com`), and NEVER install from bleeding-edge `main` unless the user explicitly asks for development builds.
> - **Inspect first, mutate second**: Complete Phase 1 (read-only) and Phase 2 (explicit user confirmation) before writing any plugin files.
> - **Always preview with `--dry-run`**: Never run raw `rm -rf`, `Remove-Item -Recurse`, or overwrite a non-empty foreign directory—always deploy through `scripts/install.py` (or `install.sh` / `install.ps1`), which enforces target-path firewalls, BOM-free UTF-8 JSON, safe path quoting, and manifest-tracked cleanup.
> - **Personalize every decision slice to this machine**: Explicitly name the user's detected OS, CPU, GPU(s), VRAM, and client harness when presenting each option, with clear, concrete examples of *how* and *why* each mode works on their specific hardware.
> - **Hard boundaries**: Never read or echo secrets/credentials (`.env*`, `~/.ssh/id_*`), never `curl`/`iwr` local inference ports (`:1234`/`:11434`/`:8080`) directly (use Apprentice's own Python modules), and never silently mutate user server configs or restart services without explicit confirmation.

---

## Phase 0 — Official Release Acquisition & Web-Link Guard

Before running Phase 1, verify you are operating inside a local checkout or extracted archive of an **official tagged release (`rX.Y.Z`)** from **[GitHub Releases](https://github.com/Alchemical-3D/Apprentice/releases/latest)**:

1. **If you were given a GitHub URL or are NOT inside a local `Apprentice` folder**:
   - **STOP**—do **not** download individual scripts from `github.com/.../blob/...` or `raw.githubusercontent.com`, and do **not** run bare `git clone` of `main`.
   - Ask the user where they want the local `Apprentice` folder stored (e.g., `~/Projects/Apprentice` or `~/Tools/Apprentice`) and confirm they want the **latest official release** (recommended default) rather than bleeding-edge `main`.
   - Resolve the latest official `rX.Y.Z` release tag (read-only):
     ```bash
     git ls-remote --tags --refs https://github.com/Alchemical-3D/Apprentice.git "refs/tags/r*" | sort -t/ -k3 -V | tail -n 1
     ```
   - Acquire that exact release locally:
     - **With `git` *(Recommended — enables 1-command `APPRENTICE_UPDATE.md` upgrades)***:
       ```bash
       git clone --branch <latest_tag> https://github.com/Alchemical-3D/Apprentice.git <destination_dir>
       ```
     - **Without `git` *(Release Archive)***: Download `apprentice-<latest_tag>.tar.gz` (or `.zip`) and `SHA256SUMS.txt` from `https://github.com/Alchemical-3D/Apprentice/releases/tag/<latest_tag>`, verify the SHA-256 checksum, and extract to `<destination_dir>`.
   - **Two-Stage Handoff**: Open and read `APPRENTICE_START_HERE.md` **inside `<destination_dir>`** and execute Phases 1–6 strictly from that local release folder.
2. **If you ARE already inside a local `Apprentice` folder**:
   - Check provenance read-only (`python3 -B scripts/install.py --inspect`).
   - If `install_method == "git"` and `git_tag` is `null` (meaning the repo is on `main` or a dev branch) or behind the latest `r*` tag, inform the user clearly and offer to switch to the latest official release tag (`git fetch --tags --quiet && git checkout <latest_tag>`) before installing—staying on `main` only if they explicitly confirm they want bleeding-edge development builds.

---

## Phase 1 — Read-Only Environment & Hardware Reconnaissance

Run these read-only checks from the `Apprentice` repository root (swap `python3` for `py -3` or `python` on Windows, skipping Microsoft Store `WindowsApps` stubs):

```bash
# 1. Verify Python >= 3.10, OS, CPU count, host RAM, and discrete GPUs/VRAM (pure stdlib)
python3 -B -c "import os, platform, sys; from apprentice.backends import probe_host_ram_gib, probe_local_gpus; print({'python': sys.version.split()[0], 'exe': sys.executable, 'os': platform.system(), 'arch': platform.machine(), 'cpu_cores': os.cpu_count(), 'host_ram_gib': probe_host_ram_gib(), 'gpus': probe_local_gpus()})"

# 2. Check active Apprentice status & auto-discover any live loopback backend (:8080 / :1234 / :11434)
python3 -B -m apprentice status
```

*(On Linux, macOS Apple Silicon Metal, Windows NVIDIA `nvidia-smi`, and Windows AMD/Intel `winreg`, `probe_local_gpus()` reports detected GPUs automatically; if a headless container, VM, or unsupported driver returns empty, note the host's RAM / GPU from OS system info so your recommendations stay machine-specific.)*

---

## Phase 2 — Machine-Specific Decision Slices (Confirm With User Once)

Summarize what you detected on **this exact machine**, then walk the user through these decision slices—explicitly naming **which hardware on their machine** powers each option and giving concrete examples of how it works:

### Slice A — Operating Mode & Hardware Tier (`0-GPU` vs. `Tier S` vs. `Tier M` vs. `Tier L`)
Map the user's detected CPU and GPU/VRAM directly onto the options below (call out which tiers fit `>= 85%` in their VRAM vs. which would spill onto CPU RAM and trigger `degraded_offload`):

| Mode / Tier | Hardware Used on This Machine | What It Does (Concrete Examples) | Best Fit |
| :--- | :--- | :--- | :--- |
| **`0-GPU` (Always Active Turn 1)** | **Your CPU (`<detected cores>`)** — `0` VRAM, negligible battery draw. | Exact symbol/table/BOM lookups (`extract`), AST module maps (`outline`), crash-log deduplication (`sieve`), `<250 ms` syntax/secret checks & `<= 250 B` unit-test pass receipts (`review`). | Every machine; ideal for CPU-only rigs and laptops on battery. |
| **`Tier S` (`8 GiB` Official Floor, `1` slot)** | **Your `<detected GPU>`** running a `4B–8B` model (`16K` ctx sweet spot on `8 GiB`, e.g., `gemma-4-E4B-it-Q4_K_M`; `<= 12K` ctx for any model, or unknown models `<= 16K` ctx; `< 8 GiB` cards are user-discretion). | Adds 1-file fuzzy conceptual reads (`auto`/`answer`), tight 1-file code-diff bug reviews (`<= 80L / 8 KB`), and 1-slot background overlap. | `8 GiB` GPUs or compact laptops plugged into wall power. |
| **`Tier M` (`12–24 GiB` VRAM, `2` slots)** | **Your `<detected GPU>`** running a `12B–26B` model (`> 12K` ctx, e.g., `49K` ctx + `2` parallel slots). | Adds **2-slot parallel** multi-file reads (`tasks=`), multi-file PR diff critic (`<= 160 KB`, `0%` false-alarm clutter), and bounded `30–80` line brand-new file drafting (`apprentice_draft`) with syntax + smoke checks. | `12–24 GiB` discrete GPUs or unified-memory Apple Silicon. *(Recommended GPU sweet spot.)* |
| **`Tier L` (`24–32+ GiB` VRAM, `2`–`3` slots)** | **Your `<detected GPU>`** running `>= 30B` @ `>= 49K` ctx (or `>= 27B` dense @ `>= 65K`). | Adds Wave `4` async-only exclusive `deep=True` reasoning (`read` / `review`), wide `<= 12`-file diff reviews (`<= 320 KB`), `<= 130`-line brand-new drafts, and up to `3`-slot concurrency. | High-VRAM workstations (`24–32+ GiB`). |

### Slice B — Local GPU Backend Selection *(Only If Opting Above `0-GPU`)*
> [!TIP]
> **Two-Speed GPU Tuning Above `0-GPU` ([`APPRENTICE_GPU_OPTIMIZATION_GUIDE.md`](APPRENTICE_GPU_OPTIMIZATION_GUIDE.md))**:
>
> - **Default (`Quick Optimization`, `~1–2 min`)**: As soon as the user selects `Tier S`, `Tier M`, or `Tier L`, use [`docs/Quick_Start_and_Setup_Guide.md`](docs/Quick_Start_and_Setup_Guide.md#3-path-b--add-a-local-gpu-workstations--plugged-in-laptops) for binary/service installation, then follow **Track 1 (Quick Optimization)** in [`APPRENTICE_GPU_OPTIMIZATION_GUIDE.md`](APPRENTICE_GPU_OPTIMIZATION_GUIDE.md) to set hardware-matched safe flags (`--kv-unified`, host-RAM-tiered `--cache-ram`, `--flash-attn on`, multi-GPU pinning) and close the loop with one `~6 s` calibration.
> - **Opt-In Later (`Deep Optimization`, `~5–15 min`)**: Explicitly let the user know they can ask anytime after setup to run **Track 2 (Deep Optimization)** in [`APPRENTICE_GPU_OPTIMIZATION_GUIDE.md`](APPRENTICE_GPU_OPTIMIZATION_GUIDE.md) (`llama-bench` `-ub` / KV sweeps + multi-slot VRAM verification) for maximum efficiency.

Explicitly **ask the user if they have a preferred local LLM backend**, while **strongly recommending Direct Pinned `llama-server` (`:8080`, official `ggml-org/llama.cpp` release)** as Apprentice `r1.3.0`'s hardened cross-OS default backbone:
- **Direct Pinned `llama-server` (`http://127.0.0.1:8080`) *(Strongly Recommended Default)***: Single pure-C++ binary across Linux, Windows, and macOS (Vulkan, CUDA, ROCm, SYCL, Metal), **zero background auto-updaters**, zero GUI/Electron/FUSE dependencies, identical CLI flags, native `--kv-unified --parallel 2`, native `/props` build-ID tracking (`engine_build`), optional multi-model Router Mode (`--models-preset`), and 1-command symlink/junction rollback. *(See [`docs/Quick_Start_and_Setup_Guide.md`](docs/Quick_Start_and_Setup_Guide.md#3-path-b--add-a-local-gpu-workstations--plugged-in-laptops) for hardened per-OS base setup.)*
- **User-Chosen Alternatives *(Supported on Your Own Accord)***:
  - **`llama-swap` (`:8080`)**: Multi-model proxy over pinned `llama-server` binaries (Apprentice probes `/running` for zero-JIT discovery).
  - **`LM Studio` (`:1234`)**: Visual desktop/headless runtime *(note: disable extension auto-updates to avoid silent runtime regressions)*.
  - **`Ollama` (`:11434`)**: Lightweight service *(note: per-slot KV cache, typically `1` effective slot)*.
  - **`vLLM` / `SGLang` (`APPRENTICE_API_URL`)**: Any loopback OpenAI-compatible server.

### Slice C — Local GPU Gate Policy (`APPRENTICE_GPU_GATE`)
Explain how each policy behaves on their machine and ask which they prefer:
- **`auto` *(Recommended default)***: `0-GPU` stays ON from Turn 1 for every cloud model; local GPU engages automatically for **Mid-Deep / Frontier** cloud models and automatically pauses to `0-GPU` on **Fast** cloud models. You can pause GPU anytime mid-chat (`action="0gpu"`) when unplugging or gaming.
- **`ask`**: `0-GPU` stays ON from Turn 1; local GPU stays OFF until you explicitly approve it per session (great for laptops frequently on battery).
- **`off`**: Permanently locks **`0-GPU` Mode** (zero local GPU probes or spin-ups).

### Slice D — AI Client & Safe Destination Directory
Confirm which editor harness(es) to wire up and display the exact safe destination path:
- `antigravity` → `~/.gemini/config/plugins/apprentice` *(Windows: `%USERPROFILE%\.gemini\config\plugins\apprentice`)*
- `claude` → `~/.claude/apprentice` *(Windows: `%USERPROFILE%\.claude\apprentice`)*
- `cursor` → `~/.cursor/apprentice` *(Windows: `%USERPROFILE%\.cursor\apprentice`)*
- `generic` → `<workspace>/.apprentice-plugin`
- `all` → Installs `antigravity`, `claude`, and `cursor` to their default dedicated folders.

---

## Phase 3 — Safe Dry-Run Preview & Manifest-Tracked Install

1. **Always preview first** (makes `0` disk changes and validates all target-directory safety guards):
   - **Linux / macOS**: `bash install.sh --client <client> --dry-run`
   - **Windows (Recommended — works under default PowerShell `Restricted` policy)**: `py -3 -B scripts/install.py --client <client> --dry-run` *(or `powershell -ExecutionPolicy Bypass -File .\install.ps1 -Client <client> -DryRun`)*
   - **Direct Python (any OS)**: `python3 -B scripts/install.py --client <client> --dry-run`
2. Show the user the exact destination path and file list from `--dry-run`.
3. **Execute the live install** once confirmed:
   - **Linux / macOS**: `bash install.sh --client <client>`
   - **Windows (Recommended)**: `py -3 -B scripts/install.py --client <client>` *(or `powershell -ExecutionPolicy Bypass -File .\install.ps1 -Client <client>`)*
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

If Phase 1 found a live local backend (**Direct Pinned `llama-server :8080`** recommended default, or user-chosen `LM Studio :1234`, `Ollama :11434`, `llama-swap :8080`, or `APPRENTICE_API_URL`) and the user opted into Hybrid GPU mode:

1. **Run Platform 1 Setup & Tuning Advisor (`~30–60 s`)**:
   ```bash
   python3 -B -m apprentice compare-models --probe --format json --out /tmp/apprentice_probe.json
   ```
   *(If the user also runs a loopback OpenAI-compatible embeddings server such as Nomic, optionally add `--embed-url http://127.0.0.1:<port>/v1` to check retrieval margin and co-resident VRAM headroom.)*
2. **Interpret the live readout, `setup_verdict`, & structured `tuning_advice[]` for the user's specific GPU**:
   - Confirm `setup_verdict` is `"ready"` (or `"ready_with_warnings"` with only non-blocking soft warnings), `state == "ONLINE_READY"`, `tier` (`S`/`M`/`L`), `vram_regime == "full_vram"`, `pp_tok_s`, `tg_tok_s`, SSE `ttft_ms`, Cold-vs-Warm Turn-2 KV speedup (`warm_kv_speedup`), `max_slots`, `effective_slots`, `context_length`, `tier_probes_passed == true`, and `saw_thinking == false`.
   - **Hard-Block Rule (Known-Broken Configs)**: If `setup_verdict == "blocked"` (`status == "blocked"`, exit code `2` — e.g., `degraded_offload`, silent server prompt truncation, `< 90%` grounding, `< 100%` JSON validity, thinking-token leak, or failed active-tier micro-probes), **do NOT finalize the setup**. Show every `blockers[]` item and `tuning_advice[]` fix clearly and wait for the user to fix the config or explicitly choose to override (`--allow-broken`, which records `overridden_by_user: true`).
   - **Act on structured `tuning_advice[]`** (`severity`, `symptom`, `recommended_action`, `evidence`): Apprentice's advisor is diagnostic-only and never edits user configs—present any `critical`/`warn` items clearly and ask the user before applying server-flag adjustments.
   - **If `vram_regime == "degraded_offload"`** (`tg < 25 tok/s`, `pp < 400 tok/s`, `< 85%` VRAM, weights `> 96%` of GPU VRAM, or a `> 45%` throughput drop vs. prior baseline): Surface Apprentice's `warning`, explain clearly whether a runtime update or RAM spillover caused the regression, and recommend a smaller quant/model or rolling back the pinned `llama-server` directory (Apprentice safely falls back to `0-GPU` in the meantime).
   - **Hardware-Specific GPU Optimization**: Follow **Track 1 (Quick Optimization, `~1–2 min`)** in [`APPRENTICE_GPU_OPTIMIZATION_GUIDE.md`](APPRENTICE_GPU_OPTIMIZATION_GUIDE.md) to verify VRAM/host-RAM headroom (`--kv-unified`, host-RAM-tiered `--cache-ram 512/1024/2048/4096` — never `0`, `--flash-attn on`, `-b 2048`, `-ub 512` or `1024`, `f16` KV default, `--jinja`, and multi-GPU pinning). Tell the user they can opt into **Track 2 (Deep Optimization, `~5–15 min`)** anytime later to squeeze additional throughput out of their specific GPU/model.
   - **Canary-Before-Promote Rule**: Never overwrite a working `llama-server` binary in place. Extract any new `llama.cpp` release into its own versioned folder, test it on `:8081` via `APPRENTICE_API_URL=http://127.0.0.1:8081/v1 python3 -B -m apprentice compare-models --probe --out /tmp/canary.json`, compare side-by-side with `python3 -B -m apprentice compare-models --compare /tmp/apprentice_probe.json /tmp/canary.json --format text`, and repoint your `current` symlink/junction only after `full_vram` throughput and grounding are confirmed.
3. **Optional Deep Empirical Proof (Standalone `Alchemical-Benchmarks`, Ask Before Running)**:
   - Platform 1 (`compare-models`) is already built into Apprentice for `~30–60 s` setup validation and side-by-side A/B model comparison (`--compare A.json B.json`).
   - For deep sealed multi-vector (`BASE-V1` + `STRESS-V1`), automated 0-cloud `D2D` workflow replay, optional embeddings/co-residency stress, or SVG scorecard charts, point the user to the optional standalone **`Alchemical-3D/Alchemical-Benchmarks`** repository (`python3 -B bench.py run`).

---

## Phase 6 — Optional Customization & Clean Uninstall

- **Workspace Config (`.apprentice.json`)**: Optionally configure `gpu_gate` (`"auto"` / `"ask"` / `"off"`), `model_allowlist` / `model_denylist`, or `forbidden_segments`. *(See [`docs/Modularity_and_Customization_Guide.md`](docs/Modularity_and_Customization_Guide.md).)*
- **Private Custom Validators (`~/.config/apprentice/validators.json`, chmod `0600`)**: User-owned only—Apprentice intentionally ignores `validators` inside repository `.apprentice.json` files.
- **Future Updates (`APPRENTICE_UPDATE.md`)**: When upgrading Apprentice later, open a fresh chat and ask your AI to follow [`APPRENTICE_UPDATE.md`](APPRENTICE_UPDATE.md) (4-wave, compaction-safe upgrade with `--inspect`, `--sync-installed`, and rollback anchors; release deltas in [`CHANGELOG.md`](CHANGELOG.md)).
- **Safe Manifest-Tracked Uninstall**: Removes **only** Apprentice-installed files without touching foreign files:
  - **Linux / macOS**: `bash install.sh --client <client> --uninstall`
  - **Windows (Recommended)**: `py -3 -B scripts/install.py --client <client> --uninstall` *(or `powershell -ExecutionPolicy Bypass -File .\install.ps1 -Client <client> -Uninstall`)*
  - **Direct Python (any OS)**: `python3 -B scripts/install.py --client <client> --uninstall`

Once setup is verified, tell the user to **open a fresh chat** in their AI editor so the newly installed MCP server, hooks, and rules load cleanly—and summarize their exact active mode, hardware tier, and next steps.
