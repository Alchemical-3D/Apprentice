# Local GPU Tuning Guide (`Tier S / M / L`)

[Main Landing Page](../README.md) · [Quick-Start & Setup](Quick_Start_and_Setup_Guide.md) · [Tier Capability Matrix](../TIER_CAPABILITY_MATRIX.md) · [Benchmarks & Savings](Benchmarks_and_Savings_Explained.md)

Load this guide whenever you run Apprentice **above `0-GPU` mode** with a local OpenAI-compatible server (`llama-server`, LM Studio, or Ollama) on `127.0.0.1`. Apprentice auto-calibrates speed, context, and parallel slots, so start with **Track 1 (Quick Setup)** before spending time on deep tuning.

---

## 1. Choose Your Tuning Track

| Track | Time | When to Run | What It Delivers |
| :--- | :--- | :--- | :--- |
| **Track 1 — Quick Baseline *(Default)*** | **`~1–2 min`** | Right after launching `llama-server` | Hardware-matched safe flags, startup-log sanity check, and live `apprentice calibrate`. |
| **Track 2 — Deep Tuning *(Optional)*** | **`~5–15 min`** | When maximizing throughput on a dedicated GPU | Side-by-side `compare-models` probes, multi-slot VRAM stability verification, and custom `--ubatch-size` / KV sweeps. |

---

## 2. Track 1: Hardware-Matched Baseline Flags (`llama-server`)

Always inspect local hardware first (`python3 -B -m apprentice status`) so flags match actual VRAM and host RAM.

| Detected VRAM | Apprentice Tier | Target Model & Quant | `--ctx-size` | `--parallel` & KV | `--ubatch-size` (`-b 2048`) | KV Cache (`-ctk`/`-ctv`) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`8 GiB`** | **`Tier S`** | `4B–8B` (`Q4_K_M`, `~3.5–5.0 GiB`) | **`16384`** | `--parallel 1` | **`1024`** | **`f16`** *(or `q8_0` if tight)* |
| **`12 GiB`** | **`Tier M` (Compact)** | `8B–14B` (`Q4_K_M` / `IQ4_XS`) | `24576`–`32768` | `--parallel 2 --kv-unified` | `512` | `f16` *(test `q8_0` if tight)* |
| **`16 GiB`** | **`Tier M` (Sweet Spot)** | `12B–14B` dense or `20B–26B` MoE | `32768`–`49152` | `--parallel 2 --kv-unified` | `512`–`1024` | `f16` |
| **`24 GiB`** | **`Tier M` / `Tier L`** | `24B–32B` (`Q4_K_M` / `UD-Q4_K_XL`) | `49152` | `--parallel 2 --kv-unified` | **`1024`** | **`f16`** |
| **`32+ GiB`** | **`Tier L` (High-VRAM)** | `27B–35B+` (`Q4_K_XL`–`Q6_K`) | `49152`–`65536` | `--parallel 2`–`3 --kv-unified` | **`1024`** | **`f16`** |

### Host-RAM-Tiered `--cache-ram`
Upstream `llama-server` defaults to `--cache-ram 8192` (`8 GiB` host RAM). Cap it cleanly based on available host RAM:
- `16 GiB` host RAM -> `--cache-ram 512`
- `32 GiB` host RAM -> `--cache-ram 1024`
- `64+ GiB` host RAM -> `--cache-ram 2048`–`4096`

### Multi-GPU Pinning
On multi-GPU hosts, pin `llama-server` to the intended compute card so it never lands on a smaller display GPU:
- **CUDA:** `CUDA_VISIBLE_DEVICES=<index_or_uuid>`
- **Vulkan (Linux):** `VK_DRIVER_FILES=/usr/share/vulkan/icd.d/<vendor>_icd.json` and `--device Vulkan<N>`
- **Apprentice VRAM Guard:** Set `APPRENTICE_GPU=<index_or_pci_id>` so Apprentice monitors the exact same card.

### Calibrate & Verify
```bash
python3 -B -m apprentice calibrate
python3 -B -m apprentice status --check
```

Fast single-slot Tier-L servers (`--parallel 1`) automatically run small 2-task sync batches (`tasks_sync_min_batch=2`), while Pi's shared burst gate serializes overlapping read and review calls cleanly so a single-slot GPU never stalls under mixed load. If you cancel a turn mid-generation, Apprentice aborts the in-flight loopback socket immediately so the GPU slot frees up without waiting for timeout.

---

## 3. Track 2: Deep Tuning & Stability Traps

> [!WARNING]
> **Avoid the Single-Prompt `--flash-attn off` Trap**
>
> On heterogeneous-head-dim models (such as Gemma 4), `--flash-attn off` can look faster in single-slot synthetic `llama-bench` probes while inflating KV/compute buffers under sustained `--parallel >= 2` mixed-shape workloads, triggering PCIe VRAM-to-RAM swap stalls or device resets. **Keep `--flash-attn on` as the default** unless a candidate passes a multi-slot mixed-shape stability check with flat VRAM (`< 0.5 GiB` growth) and `>= 3.5 GiB` free headroom.

To compare two server configurations or quantizations empirically using Apprentice's built-in probe:

```bash
python3 -B -m apprentice compare-models --probe --out before.json
# Restart llama-server with candidate flags or quant
python3 -B -m apprentice compare-models --probe --out after.json
python3 -B -m apprentice compare-models --compare before.json after.json --format text
```

For full sealed `BASE-V1` / `STRESS-V1` benchmarking across models, run the standalone **[Alchemical-Benchmarks](https://github.com/Alchemical-3D/Alchemical-Benchmarks)** suite (`packs/apprentice_local`).

---

## 4. Live Diagnostic Decision Tree

| Symptom Observed | Likely Cause | Action |
| :--- | :--- | :--- |
| **`vram_warning`** (`Model weights exceed 96% of active GPU VRAM`) | Quant too large or server landed on display GPU. | Check GPU pinning (`--list-devices` / `APPRENTICE_GPU`), or step down one quant (`Q4_K_XL -> IQ4_XS -> IQ3_S`). |
| **Host RAM grows past `6–8 GiB`** | Uncapped `--cache-ram` or VRAM spillover to system RAM. | Set explicit `--cache-ram` (`512`–`2048`) and confirm VRAM stays `<= 85%`. |
| **`observed_thinking == true`** or slow reasoning output | Missing `--jinja` flag or chat template ignoring `reasoning_effort: "none"`. | Add `--jinja`, restart `llama-server`, and re-run `python3 -B -m apprentice calibrate`. |
| **Startup calibration race on first call** | Backend still loading weights when first prompt fires. | Apprentice `r1.4.2` waits gracefully during startup calibration and falls back to `0-GPU` if the backend stays offline. |
| **LM Studio / Ollama instead of `llama-server`** | Alternate local backend on `:1234` or `:11434`. | Apprentice auto-discovers both; enable Flash Attention and `>= 16K–32K` context in the backend settings, then run `calibrate`. |
