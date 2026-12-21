# 🎛️ APPRENTICE — LOCAL GPU OPTIMIZATION GUIDE (`AI Tuning Coach for Tier S / M / L`)

> [!IMPORTANT]
> **Purpose-Driven Tuning Companion to [`APPRENTICE_START_HERE.md`](APPRENTICE_START_HERE.md)**
>
> Load this guide whenever a user opts **above `0-GPU` Mode** (`Tier S`, `Tier M`, or `Tier L`).
> - **This guide covers GPU & model optimization only** — VRAM/RAM budgeting, flag hardening, multi-GPU pinning, `Quick` vs. `Deep` tuning loops, and diagnostics.
> - **Need binary installation, `wait_ready.py`, or `systemd`/`launchd`/Windows service templates?** Follow [`docs/Quick_Start_and_Setup_Guide.md`](docs/Quick_Start_and_Setup_Guide.md#3-path-b--add-a-local-gpu-workstations--plugged-in-laptops) first, then return here to optimize the running server.

---

## Choose Your Optimization Speed

Never trap a new user in an hour-long benchmark loop during initial setup. Default to **Track 1 (Quick Optimization)** so they are productive in minutes, then explicitly let them know **Track 2 (Deep Optimization)** is available anytime they want to squeeze out maximum silicon efficiency:

| Track | Time | When to Run | What It Delivers |
| :--- | :--- | :--- | :--- |
| **Track 1 — Quick Optimization *(Default)*** | **`~1–2 min`** | Initial setup right after installing `llama-server` | Hardware-matched safe flags (`full_vram`, host-RAM-tiered `--cache-ram`, multi-GPU pinning), startup-log sanity audit, and one `~6 s` live calibration gate. |
| **Track 2 — Deep Optimization *(Opt-In)*** | **`~5–15 min`** | Later, when the user asks to maximize throughput on their specific GPU/model | One-variable-at-a-time `llama-bench` + live multi-slot VRAM/RAM red-team sweep (`-ub`, SWA `--cache-ram`, `f16` vs. `q8_0` KV verification, optional backend canary A/B). |

---

## 1. Non-Negotiable Ground Rules for the Setup AI

1. **Inspect Before Prescribing**: Use the hardware readout from `APPRENTICE_START_HERE.md` Phase 1 (`probe_local_gpus()`, OS, CPU cores, system RAM, and attached monitors). Never invent VRAM sizes, driver names, or throughput numbers.
2. **100%-VRAM Residency Is Law**: Apprentice's local GPU waves (`S`/`M`/`L`) require model weights, KV cache, and compute buffers to live **100% inside GPU VRAM** (or Apple Silicon unified memory within wired-memory limits). Partial CPU/RAM layer offloading triggers `vram_regime="degraded_offload"` (`tg < 25 tok/s`, `pp < 400 tok/s`, `< 85%` VRAM, or weights `> 96%` of active GPU VRAM), locking `effective_slots=1` and falling back to `0-GPU`.
3. **Respect the `~85%` Multi-Slot VRAM Ceiling**: On discrete GPUs running `--parallel >= 2 --kv-unified` with RAM prompt caching, keep **`>= 3.0–3.5 GiB` (or `>= 15%`) free VRAM headroom** for Vulkan/CUDA staging readbacks and mixed-shape compute graphs. Exceeding `~90%` VRAM causes driver `ENOMEM` / `DeviceLostError` crashes or PCIe TTM buffer thrashing.
4. **Never Pass `--cache-ram 0` With `--kv-unified`**: Upstream `llama-server` disables `--cache-idle-slots` when `--cache-ram 0` is set, leaving stale idle-slot KV cells in the shared unified buffer and cutting cold prefill throughput by **`-35%` to `-48%`**. Always use a **host-RAM-tiered cap** (`512`–`4096 MiB`).
5. **Loopback Only & Zero Raw Port Curls**: Always bind `--host 127.0.0.1` and drive verification through `python3 -B -m apprentice ...` or bundled `llama-bench` — never `curl` local inference ports directly.

---

## 2. Track 1 — Quick Optimization (`~1–2 min`, Default on First Setup)

Run Steps `1A -> 1D` once after `llama-server` is installed so the user gets a fast, hardened, verified baseline immediately.

### Step 1A — Compute VRAM & Host-RAM Budgets

$$\text{VRAM}_{\text{usable}} = \text{VRAM}_{\text{total}} - \text{Headroom}_{\text{OS/display}}$$

$$\text{Weights}_{\text{GGUF}} + \text{KV Cache}(\text{ctx}, \text{dtype}) + \text{Compute Buffers}(\approx 0.6\text{–}1.5\text{ GiB}) \le \text{VRAM}_{\text{usable}}$$

| Machine / GPU Role | Reserve Headroom | Why |
| :--- | :--- | :--- |
| **Dedicated Inference GPU (no monitors attached)** | `1.5–3.5 GiB` | Driver context, compute scratchpads, and Vulkan/CUDA staging readbacks during `--cache-idle-slots`. |
| **Primary Display GPU (driving desktop/browser)** | `2.5–3.5 GiB` | Desktop compositor + browser GPU memory; starving this freezes the UI or triggers VRAM swap stalls. |
| **Apple Silicon Unified Memory (`macOS`)** | Keep `Weights + KV <= 70%–75%` of total RAM | Stays safely beneath macOS Metal's wired-memory ceiling (`sysctl -n hw.memsize`). |

#### Slot-Window Invariant (`apprentice/backends.py`)
When `--kv-unified` is enabled, Apprentice enforces **at least `12,288` context tokens per active slot** (`context_length // max_slots >= 12288`). Launching a `Tier M` model at `16,384` ctx with `--parallel 2` forces Apprentice to step down to `1` slot (`16,384 // 2 < 12,288`). Always size `--ctx-size >= 24576` (`32768`–`49152` preferred) for `2` parallel slots.

### Step 1B — Match Hardware to Safe Baseline Flags

| Detected VRAM | Apprentice Tier | Target Model Size & Quant | `--ctx-size` | `--parallel` & KV | `--ubatch-size` (`-b 2048`) | KV Cache (`-ctk`/`-ctv`) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`8 GiB`** *(Official `Tier S` Floor; `< 8 GiB` / `6 GiB` cards are user-discretion)* | **`Tier S`** | `4B–8B` (`gemma-4-E4B-it-Q4_K_M` `4.7 GB` verified; `~3.3–3.4 GiB` VRAM delta) | **`16384`** *(sweet spot; `24K–32K` dilutes `4B` recall)* | `--parallel 1` | **`1024`** *(under `FA=on`)* | **`f16`** *(SWA models like Gemma 4; `q8_0` if tight/non-SWA)* |
| **`12 GiB`** | **`Tier M` (Compact)** | `8B–14B` (`Q4_K_M` / `IQ4_XS`, `~6.0–8.5 GiB`) | `24576`–`32768` | `--parallel 2 --kv-unified` | `512` | `f16` *(test `q8_0` only if VRAM-starved)* |
| **`16 GiB`** | **`Tier M` (Sweet Spot)** | `12B–14B` dense (`Q4_K_M`) or `20B–26B` MoE (`IQ3_S` / `IQ4_XS`, `~8.5–11.5 GiB`) | `32768`–`49152` | `--parallel 2 --kv-unified` | `512` *(or `1024` if `>= 4 GiB` free)* | `f16` *(test `q8_0` only if VRAM-starved)* |
| **`24 GiB`** | **`Tier M` / `Tier L`** | `24B–32B` (`UD-Q4_K_XL` / `Q4_K_M`, `~14.0–17.5 GiB`) | `49152` | `--parallel 2 --kv-unified` | **`1024`** *(under `FA=on`, `+0.25 GiB` VRAM)* | **`f16`** |
| **`32+ GiB`** | **`Tier L` (High-VRAM)** | `27B–35B+` (`Q4_K_XL`–`Q6_K`, `~18.0–24.0 GiB`) | `49152`–`65536` | `--parallel 2`–`3 --kv-unified` | **`1024`** | **`f16`** |

#### Host-RAM Tiered `--cache-ram` Table *(Never Set `0` With `--kv-unified`)*
Upstream `llama-server` defaults to `--cache-ram 8192` (`8 GiB`), while `--cache-ram 0` silently disables `--cache-idle-slots` and degrades cold prefill by `-35%` to `-48%`. Pick the cap matching host RAM (`Peak Pss_Anon ≈ --cache-ram + 0.7–1.0 GiB`):

| Host System RAM *(detected `host_ram_gib`)* | Recommended `--cache-ram` | Peak Host `Pss_Anon` | Behavior |
| :--- | :--- | :--- | :--- |
| **`16 GB` class** (`< 24 GiB`) | **`512`** or **`1024`** | `~1.0–1.7 GiB` | Keeps `--cache-idle-slots` active (full cold-prefill speed) while protecting laptop RAM. |
| **`32 GB` class** (`24–47 GiB`) | **`2048`** | `~2.5–3.0 GiB` | Caches `2–6` active prompt states across multi-file turns. |
| **`64+ GB` class** (`>= 48 GiB`) | **`4096`** | `~4.7–5.1 GiB` | Holds full `3+` chunk working sets (including hybrid SWA models like Gemma 4) at half of upstream's `8192 MiB` default. |

#### Mandatory Load-Bearing Flags & Multi-GPU Pinning
- **Always include**: `--host 127.0.0.1 --port 8080 --n-gpu-layers 99 --kv-unified --flash-attn on --batch-size 2048 --ubatch-size <512|1024> --cache-ram <512|1024|2048|4096> --cache-type-k f16 --cache-type-v f16 --jinja --alias <clean-model-id>`.
- **Multi-GPU Default vs. Opt-In**: Track 1 always pins the **single largest dedicated GPU** (`boot_vga=0` on Linux when present) by default for simplicity, zero PCIe split overhead, and display isolation. Splitting a larger model/context across two cards (`--tensor-split`) is an opt-in Track 2 upgrade once the single-card baseline is verified.
- **Multi-GPU Isolation (Critical on Dual-GPU Rigs)**:
  - **Linux NVIDIA (CUDA)**: Pin by immutable UUID: `CUDA_VISIBLE_DEVICES=GPU-<uuid>` (`nvidia-smi -L`) + `--device CUDA0`.
  - **Linux Intel / AMD (Vulkan & ROCm)**: Check `/usr/share/vulkan/icd.d/` and export `VK_DRIVER_FILES=/usr/share/vulkan/icd.d/<vendor>_icd.json` (e.g., `radeon_icd.json` or `intel_icd.json`) + `--device Vulkan0` so PCIe reorders across reboots can never spill weights onto a display GPU. If an AMD Ryzen iGPU and Radeon dGPU share `radeon_icd.json`, verify the discrete GPU index with `--list-devices` (or `MESA_VK_DEVICE_SELECT`; use `ROCR_VISIBLE_DEVICES` for opt-in ROCm builds).
  - **Windows (CUDA / Vulkan)**: Run native Windows (avoid WSL2/Docker Vulkan passthrough). Pin CUDA with `CUDA_VISIBLE_DEVICES`, or run `llama-server.exe --list-devices` and pass `--device Vulkan<N>`.
  - **macOS (Apple Silicon Metal)**: Native Metal acceleration automatically; remind laptop users they can pause GPU (`action="0gpu"`) when unplugged.
- **Optional Multi-Model Serving Without a Proxy (`Router Mode`)**: Pass `--models-preset /path/to/models.ini`; Apprentice `r1.3.0` probes `status.value == "loaded"` and `/props?model=<id>&autoload=false` without triggering accidental JIT model swaps.

### Step 1C — Startup-Log Audit & Live Setup Probe (`~15–45 s`)

Inspect the server's startup log for any of these **4 silent performance traps** before calibrating:
1. `--cache-idle-slots requires --cache-ram, disabling` -> Fix: raise `--cache-ram` to `>= 512`.
2. `padding V cache to ...` -> Expected only if `--flash-attn off` was forced on heterogeneous head-dim models; switch back to `--flash-attn on`.
3. Layers assigned to `CPU` instead of `Vulkan0`/`CUDA0`/`Metal` -> Fix: verify `--n-gpu-layers 99` and GPU device pinning.
4. `Flash Attention over K/V rows not supported, set to disabled` -> Informational on some Vulkan + large-`head_dim` combinations; keep `--flash-attn on` anyway (see the **Single-Prompt Benchmark Trap** in Track 2).

Then run Apprentice's built-in **Platform 1 Setup & Tuning Advisor** (`~30–60 s`, diagnostic-only — never edits server configs):
```bash
python3 -B -m apprentice compare-models --probe --format text --out /tmp/apprentice_probe.json
# Optional: include a loopback /v1/embeddings server (e.g. Nomic) for co-resident VRAM + retrieval check:
# python3 -B -m apprentice compare-models --probe --embed-url http://127.0.0.1:<port>/v1 --out /tmp/apprentice_probe.json
```
**Quick-Optimization Pass Criteria** (inspect `setup_verdict`, `blockers[]`, `summary_metrics`, and structured `tuning_advice[]` in `/tmp/apprentice_probe.json`):

- **Hard-Block Gate (`setup_verdict != "blocked"`)** — Known-broken configs return `status == "blocked"` (exit code `2`) and **must not be finalized** unless the user explicitly overrides via `--allow-broken` (`overridden_by_user == true`):
  - `state == "ONLINE_READY"`, `vram_regime == "full_vram"`, and `prefill_truncated == false`
  - `saw_thinking == false` (no `<think>` / `<|thought|>` leakage burning output tokens)
  - `grounding_accuracy_pct >= 90%`, `json_validity_pct == 100%`, and `tier_probes_passed == true`
- **Soft Floors & Ceilings (`setup_verdict == "ready_with_warnings"` -> non-blocking advisory)**:
  - `vram_warning == null` and healthy free VRAM headroom (`>= 2.5 GiB` free on Tier M/L, `<= 6.5 GiB` used on 8 GiB Tier S; on macOS / non-NVIDIA Windows where live `used_gib` is unavailable, `vram_telemetry == "static_total_only"` is reported honestly)
  - `effective_slots == max_slots` (`1` on Tier S, `2` on Tier M, `2`–`3` on Tier L) and `context_source != "fallback_8192"`
  - `warm_kv_prefix.cache_healthy == true` (Turn-2 KV prefix reuse is active — catches broken `--cache-ram 0`)
- Review any `critical`/`warn` items in `tuning_advice[]` (apply suggested flags only with user approval, then re-probe and compare side-by-side via `python3 -B -m apprentice compare-models --compare before.json after.json --format text`)

### Step 1D — Hand Off to the User (Offer Track 2 Later)
Once Quick Optimization passes, report the user's live `pp_tok_s`, `tg_tok_s`, `context_length`, and `effective_slots`, and explicitly tell them:
> *"Your local GPU is now running on a fast, verified baseline. Whenever you have `5–15 minutes` and want to squeeze extra throughput out of your specific GPU and model, ask me to run **Track 2 (Deep Optimization)** from `APPRENTICE_GPU_OPTIMIZATION_GUIDE.md`."*

---

## 3. Track 2 — Deep Optimization (`~5–15 min`, Opt-In Efficiency Loop)

Run this **only when the user asks for deeper tuning** (or wants to diagnose/maximize performance on a specific GPU/model pair). Follow strict **one-variable-at-a-time** scientific isolation using **`llama-bench`** (already bundled inside the official `ggml-org/llama.cpp` release archive — zero extra dependencies, zero loopback `curl`) plus live multi-slot verification.

> [!WARNING]
> **The "Single-Prompt Benchmark Trap" (Never Promote `--flash-attn off` From `llama-bench` Alone)**
>
> On heterogeneous-head-dim models (such as Gemma 4), `--flash-attn off` can appear `+25%` to `+57%` faster in single-slot `llama-bench` probes while silently padding the V-cache (`+2+ GiB` idle VRAM). Under sustained `--parallel >= 2` mixed-shape multi-slot workloads, non-FA Vulkan compute BOs can creep by `+4+ GiB` to `99.8%` VRAM — causing TTM PCIe swap stalls (`10–17 s` freezes per slot switch) or `vk::Queue::submit: ErrorDeviceLost`. **Keep `--flash-attn on` as the default** unless a candidate passes a full multi-slot mixed-shape VRAM stability check with flat VRAM (`< 0.5 GiB` growth) and `>= 3.5 GiB` free headroom.

### Deep Stage 1 — Micro-Batch Sweep (`-ub 512` vs. `1024` at `-b 2048`)
Logical `-b 4096` rarely improves over `-b 2048`; physical `-ub` drives prefill matrix-core utilization. Sweep with bundled `llama-bench`:
```bash
~/.local/opt/llama.cpp/current/llama-bench \
  -m /path/to/your-model.gguf -ngl 99 -fa 1 -ctk f16 -ctv f16 \
  -b 2048 -ub 512,1024 -p 2048,8192 -n 128 -d 0,16384 -r 2
```
- **Promote `-ub 1024`** when `pp8192 @ d=0/16384` improves by `>= 5%` AND live `llama-server` peak VRAM stays `<= 85%` (`>= 3.0–3.5 GiB` free). Under `FA=on`, `-ub 1024` typically costs only `~0.25–0.5 GiB` VRAM while adding `+7%` to `+15%` prefill.
- **Avoid `-ub 2048`** unless empirically faster at `d=16384` — on many discrete GPUs it regresses long-context prefill while burning `+1.5–2.2 GiB` extra VRAM.

### Deep Stage 2 — Prompt-Cache Sizing (`--cache-ram` vs. Model Entry Size)
Inspect `llama-server` logs for `srv alloc:` / `prompt state size ... MiB` lines during a multi-file read:
- **Standard GQA models**: entries scale linearly with token count (`~50–250 MiB` per `8K` tokens); `--cache-ram 1024`–`2048` holds `4–10+` chunks.
- **Hybrid SWA models (e.g., Gemma 4)**: fixed sliding-window ring buffers make each entry `~700–1,150 MiB` even for short prompts. On `64+ GB` hosts, `--cache-ram 4096` holds a full `3+` chunk working set (`60×` cache-hit restoration) while keeping `Peak Pss_Anon` bounded around `~5 GiB`; on `16–32 GB` hosts, stay at `512`–`2048 MiB` (`512 MiB` still keeps `--cache-idle-slots` alive for full cold-prefill speed!).

### Deep Stage 3 — KV Cache Precision Gate (`f16` vs. `q8_0`)
Only test `q8_0` KV if the user needs extra VRAM for longer context or a 2nd parallel slot — **never enable `q8_0` KV blindly**:
```bash
~/.local/opt/llama.cpp/current/llama-bench \
  -m /path/to/your-model.gguf -ngl 99 -fa 1 -b 2048 -ub 1024 \
  -ctk f16,q8_0 -ctv f16,q8_0 -p 2048,8192 -n 128 -d 0,16384 -r 2
```
- **Guardrail**: On Vulkan with large `head_dim` models (e.g., `D=512`), `q8_0` KV can fall back to scalar dequantization — collapsing prefill by **`4×–6×`** and halving decode while saving `< 0.7 GiB` VRAM. Reject `q8_0` immediately if `pp8192 @ d=16384` drops `> 20%` or `tg128` drops `> 15%`.
- **Hard compatibility rule**: `-ctv q8_0` requires `--flash-attn on` (`llama-server` exits with `quantized V cache requires flash_attn to be enabled` otherwise), and hybrid `-ctk q8_0 -ctv f16` with `FA=off` can trigger heavy GTT/CPU fallback.

### Deep Stage 4 — Optional Backend / Build Canary A/B & Final Seal
- If the GPU supports an alternate backend (e.g., AMD `vulkan` vs. `rocm`, or advanced Linux Intel `vulkan` vs. `sycl-fp16` with Intel oneAPI + Level Zero), test the alternate binary on a `:8081` canary (`APPRENTICE_API_URL=http://127.0.0.1:8081/v1 python3 -B -m apprentice calibrate`) before repointing `current`.
- After locking winning flags into the user's service, run final verification via Platform 1 (`compare-models`) and, optionally, the standalone **`Alchemical-3D/Alchemical-Benchmarks`** ecosystem:
  ```bash
  # Built-in Platform 1 quick gate + side-by-side before/after comparison:
  python3 -B -m apprentice compare-models --probe --out /tmp/after.json --format text
  python3 -B -m apprentice compare-models --compare /tmp/before.json /tmp/after.json --format text
  # Optional standalone deep suite (BASE-V1 + STRESS-V1 + D2D + SVG scorecards):
  # git clone https://github.com/Alchemical-3D/Alchemical-Benchmarks && python3 -B bench.py run
  ```

---

## 4. Live Diagnostic Decision Tree (Fix Before Handing Off)

| Symptom Observed | Likely Cause | Action to Take |
| :--- | :--- | :--- |
| **`vram_warning` on Day 1** (`Model weights exceed 96% of active GPU VRAM`) | Model GGUF too large for GPU VRAM, or `llama-server` landed on the smaller display GPU. | Verify GPU pinning (`--list-devices` / `VK_DRIVER_FILES` / `CUDA_VISIBLE_DEVICES`), or drop to a smaller quant (`Q4_K_XL -> IQ4_XS -> IQ3_S`). |
| **`vram_regime == "degraded_offload"`** (`tg < 25`, `pp < 400`, or `> 45%` drop vs. baseline) | Partial CPU/RAM offload, `q8_0` Vulkan scalar dequant collapse, VRAM spillover, or regressed runtime build. | Confirm `--n-gpu-layers 99`, check `f16` vs. `q8_0` in `llama-bench`, step down `--ctx-size` (`49152 -> 32768 -> 24576`), or roll back `current` to the prior pinned `<tag>`. |
| **Progressive cold-prefill slowdown** (`-35%` to `-48%` after a few prompts) | `--cache-ram 0` silently disabled `--cache-idle-slots` under `--kv-unified`, leaving stale KV cells in the shared buffer. | Set `--cache-ram` to host-RAM tier (`512`/`1024`/`2048`/`4096`) and confirm the `--cache-idle-slots ... disabling` warning is gone. |
| **Multi-second stalls (`5–17 s`) or `vk::DeviceLostError` / `ENOMEM` under 2-slot load** | VRAM crept past `~90%` (e.g., `--flash-attn off` V-cache padding + mixed-shape BOs, or `-ub 1024` on a tight card). | Enforce `--flash-attn on`, drop `-ub 1024 -> 512`, and keep `>= 3.0–3.5 GiB` free VRAM headroom. |
| **Host RAM balloons past `6–8 GiB`** | Missing `--cache-ram` flag (upstream default `8192 MiB`) or TTM VRAM-to-RAM swap. | Set explicit host-RAM-tiered `--cache-ram` (`512`–`4096`) and verify VRAM stays `<= 85%`. |
| **`observed_thinking == true`** or slow `reasoning_content` | Missing `--jinja` flag or template ignoring `reasoning_effort: "none"`. | Add `--jinja`, restart, and re-run `python3 -B -m apprentice calibrate`. |
| **`effective_slots == 1`** when you expected `2` | Total context `< 24,576` (`ctx // 2 < 12,288`) or server launched with `--parallel 1`. | Increase `--ctx-size >= 24576` (`32768`–`49152` preferred) and pass `--parallel 2 --kv-unified`. |

---

## 5. Tuning Notes for Optional User-Chosen Backends

Only apply these if the user explicitly declined Direct Pinned `llama-server` in `APPRENTICE_START_HERE.md` Phase 2 Slice B:

- **`llama-swap` (`:8080`)**: Point each model preset's `cmd` at your pinned `current/llama-server` binary with `--kv-unified --parallel 2 --cache-ram <tier> --flash-attn on --jinja`. Apprentice automatically probes `/running` so dormant presets never JIT-load.
- **`LM Studio` (`:1234`)**: Disable automatic extension-pack updates (`autoUpdateExtensionPacks: false`) to prevent silent runtime regressions, set **Parallel Requests = `2`** (Tier M / `24 GiB` Tier L, or `3` on `32–48 GiB` Tier L), enable **Flash Attention** and **Offload KV Cache to GPU**, and set reasoning/thinking to **Off**.
- **`Ollama` (`:11434`)**: Set `OLLAMA_FLASH_ATTENTION=1` and `OLLAMA_KV_CACHE_TYPE=f16` (or `q8_0` if tight and verified fast), and set explicit `num_ctx`. Note Ollama uses per-slot KV (`kv_is_unified: False`), so Apprentice typically runs `1` effective slot on Ollama.
- **`vLLM` / `SGLang` (`APPRENTICE_API_URL`)**: Set `--max-model-len` explicitly to match VRAM headroom and bind `--host 127.0.0.1`. Apprentice reads `max_model_len` automatically from `/v1/models`.
