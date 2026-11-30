<div align="center">

# 📊 Benchmarks, Quota Savings & Speed Explained

**Visualizing What Apprentice's Quota Reduction, Instant `0-GPU` Tools, and Parallel Local GPU Speedups Mean in Practice**

[**🏠 Main Landing Page**](../README.md) &nbsp;•&nbsp; [**🚀 Quick-Start Guide**](Quick_Start_and_Setup_Guide.md) &nbsp;•&nbsp; [**🧩 Modularity Guide**](Modularity_and_Customization_Guide.md) &nbsp;•&nbsp; [**❓ Layman's FAQ**](FAQ.md) &nbsp;•&nbsp; [**🧪 Benchmark Runner Spec**](../benchmarks/README.md)

</div>

---

> [!NOTE]
> **100% Real Measured Data — Zero Guesswork**
> Every figure below comes straight from Apprentice's SHA-256 sealed **`26`-vector benchmark suite** (`N=3` cold trials), paired live cloud sessions, a `33.29`-minute clean-room endurance soak, and real multi-turn logs. You can verify the seal and run the same suite on your own GPU via [benchmarks/README.md](../benchmarks/README.md).

---

## 1. Where Your Cloud Quota Actually Goes

Cloud usage limits drain quickly because raw files and diffs sit inside your chat history and get billed again on follow-up turns. The chart below compares full raw files against the tiny, disk-verified packets Apprentice sends back—plus the `~5x` output-token multiplier from drafting routine `30`–`80` line starter files locally:

<p align="center">
  <img src="images/chart_quota_shrinkage.svg" alt="Where Your Cloud Quota Actually Goes — Before vs With Apprentice" width="100%" />
</p>

- **Reading & PR Clutter**: That tiny pink sliver on the left of each bar is the entire verified answer crossing to the cloud. On a noisy **`720 KB`** pull request (`EXT02_mega`) packed with lockfiles, SVGs, binaries, and `2` real Python bugs, Apprentice filters everything locally and sends just **`1,207 B`** back—catching **`2/2` bugs** with **`0`** false alarms.
- **The 5× Drafting Multiplier**: Cloud output tokens cost roughly five times more quota than reading. Offloading bounded `30`–`80` line unit tests, CLI helpers, and JSON fixtures (`DR01`–`DR03`) saved **`+2,194` to `+2,621` weighted cloud tokens** per file at **`9/9` (`100.0%`)** first-pass accuracy, while strictly refusing to overwrite existing files.

---

## 2. Zero GPU vs. Optional Local GPU

You do not need a graphics card to benefit from Apprentice. Instant CPU tools trim exact lookups on any workstation (and keep laptops light on battery power), while engaging a local GPU on a desktop rig or plugged-in laptop unlocks meaning-based reading, second-opinion bug hunting, and routine drafting:

<p align="center">
  <img src="images/chart_zero_gpu_vs_local_gpu.svg" alt="No GPU? No Problem — And What Adding a Local GPU Unlocks" width="100%" />
</p>

- **Any Workstation or Laptop on Battery (`0-GPU`)**: Exact symbol lookups (`50,079 B`) and git diffs (`15,231 B`–`83,331 B`) finish in **`7.92`–`23.42 ms`**—faster than a blink—while trimming **`81.4%`–`99.2%`** of raw bytes before they ever reach your cloud AI.
- **Desktop GPUs & Plugged-In Laptops (`Tier M`)**: On zero-keyword fuzzy questions (`OV03b`, `70,022 B`) and distant cross-file traces (`EXT04`, `157,753 B`), local semantic reading lifts recall from `50.0%`–`66.7%` straight to **`100.0%`**, while unlocking **`100.0%`** bug-catching reviews (`0.0%` false alarms) and **`9/9`** first-pass local drafts.

---

## 3. Where the Time Savings Come From

Nobody wants an AI helper that saves quota by making you stare at a frozen spinner. Apprentice keeps turnaround snappy by combining **CPU pre-filtering before the GPU starts**, **2-slot GPU parallelism**, and **non-blocking background async jobs**:

<p align="center">
  <img src="images/chart_time_and_parallel_savings.svg" alt="Where the Time Savings Come From — Smart Filtering and Parallelism" width="100%" />
</p>

- **3-Arm Speed Waterfall (`ISO02`)**: Stripping irrelevant lines on CPU (`20,296` -> `8,643` tokens) + running `2` parallel GPU slots drops a `26.851 s` naive local read down to **`3.703 s` (`7.25x` faster)** on an Intel Arc Pro B60 and `11.678 s` down to **`2.538 s` (`4.60x` faster)** on an AMD RX 9070 XT—at **`100.0%`** verified grounding throughout.
- **Parallel Fan-Out & Zero-Freeze Async**: Running `4` simultaneous research tasks speeds up **`2.10x`** (`34.93 s -> 16.639 s`) on B60 and **`2.02x`** (`11.498 s -> 5.688 s`) on RX 9070 XT (`8`-file reviews speed up **`1.54x`** / **`1.42x`**). Heavy local drafts launch asynchronously in **`2.51`–`3.08 ms`** (`DR05`), leaving `0-GPU` reads (`4.41 ms`) and Slot-2 live reads (`3,524.1 ms`, `100.0%` VRF) wide open while Slot 1 drafts.

---

## 4. Real Sessions, Endurance Soaks & Model Pitfalls

Synthetic numbers only matter if savings hold up in real multi-turn chats and long workdays. Here is how Apprentice performed across paired live cloud sessions, a `141`-turn engineering log, a `33.29`-minute soak test, and two different GPU vendors:

<p align="center">
  <img src="images/chart_real_world_proof_dashboard.svg" alt="Proven in Real Sessions, Live Cloud Tests and Endurance Soaks" width="100%" />
</p>

### Why Raw Speed (`tok/s`) Alone Is a Trap
Benchmarking popular local models on the exact same `26`-vector suite showed why real workflow accuracy beats headline speed. The hardware figures below are **reference measurements from two independent GPU vendors** in our lab—Apprentice itself is completely vendor- and backend-agnostic across **NVIDIA (CUDA), Apple Silicon (Metal/MLX), AMD (Vulkan/ROCm), Intel Arc, and pure-CPU `0-GPU`** on **Windows, macOS, and Linux** via **LM Studio, Ollama, llama.cpp, or any OpenAI-compatible loopback server** (`python3 -B benchmarks/benchmark_suite.py run --quick` benchmarks your own machine directly):

- **Reference Winners (`Gemma 4 26B-A4B`, `49,152` ctx, `2` slots, `f16` KV, thinking off)**:
  - **AMD RX 9070 XT (`16 GiB`, `UD-IQ3_S`)**: Fits in `12.93`–`13.67 GiB` VRAM, finishes the full suite in **`362.69 s`** (`84.56 tok/s`), and hits **`100.0%`** grounding, **`100.0%`** bug recall (`0.0%` FP), **`100.0%`** first-pass drafts, and **`2.76x`** 2-slot speedup.
  - **Intel Arc Pro B60 (`24 GiB`, `UD-Q4_K_XL`)**: Fits in `15.68 GiB` VRAM (`5.78 GiB` free), finishes the full suite in **`628.01 s`** (`56.52 tok/s`), and hits **`100.0%`** bug recall (`0.0%` FP), **`100.0%`** (`9/9`) first-pass drafts, **`96.8%`** grounding (`98.0%` read recall), and **`3.04x`** mean 2-slot speedup.
- **Why Faster-Looking Models Lost**:
  - **`gpt-oss-20b` (`120.5 tok/s`)**: Forced internal thinking burned **`88.5%`** of completion tokens talking to itself, causing **`35`** truncations (`1,018.7 s` suite) and collapsing bug recall to **`28.4%`**.
  - **`Qwen3.6-35B-A3B` (`67.94 tok/s` on B60)**: Flooded clean files with false alarms (`71.7%` clean specificity, bloating review payloads to `4,523.2 B` vs. `1,643.1 B`).

### What These Numbers Mean Under Business API Pricing
When an engineering team pays per-token API rates instead of flat seat quotas, token reduction turns directly into lower monthly cloud spend:
- **Compounding Input Relief**: Multi-turn sessions re-send context on every follow-up turn. Cutting single-file reads by **`86.3%`–`99.4%`** and pull-request reviews by **`95.7%`** trims recurring input spend across every active developer.
- **Output Cost Avoidance**: Because cloud APIs weight output tokens roughly five times heavier than input reads, local `30`–`80` line drafting (`+2,194`–`+2,621` weighted tokens saved per file) eliminates high-margin boilerplate generation charges.
- **Zero-Hardware Day-1 ROI**: In our `141`-turn engineering log, **`94.8%`** of Apprentice's `+7,718,120` saved tokens came from pure CPU `0-GPU` calls—meaning teams can deploy across existing workstations immediately under **Apache 2.0** (zero per-seat fees) and layer GPU offloading onto engineering desktops or plugged-in laptops wherever workloads justify it.

---

## 5. Verified Benchmark Provenance

| Category | Verified Numbers | Source |
| :--- | :--- | :--- |
| **Read & Diff Shrinkage (`Section 1`)** | `OV01` `50,079 B -> 1,730 B` (`96.5%`), `OV03` `48,203 B -> 6,421 B` (`86.3%`), `OV03b` `70,022 B -> 3,805 B` (`94.4%`), `OV10a` `15,231 B -> 538 B` (`96.4%`), `OV10b` `83,331 B -> 592 B` (`99.3%`), `EXT04` `157,753 B -> 926 B` (`99.4%`) | Sealed `26`-vector suite (`N=3`) |
| **`0-GPU` CPU Anchors** | `OV01` `12.62 ms` (`96.5%`), `OV10a` `7.92 ms` (`96.0%`), `OV10b` `23.42 ms` (`99.2%`), `OV03` `9.03 ms` (`83.6%`), `OV07` `9.52 ms` (`81.4%`), CPU checks `< 250 ms` | Sealed suite `0-GPU` anchors |
| **Bug Reviews (`Section 2`)** | `REV_REAL` `29,310 B -> 1,235 B` (`95.7%`, `100.0%` bugs, `0.0%` FP), `OV11` `12`-file (`100.0%` bugs, `0.0%` FP), `EXT02_mega` `720 KB -> 1,207 B` (`2/2` bugs, `2,401.6 ms` B60 / `1,663.1 ms` 9070 XT), `ISO04` injection blocked | Sealed suite Section 2 |
| **Parallel & Async (`Section 3`)** | `ISO02` `26.851 s -> 11.546 s -> 3.703 s` (`7.25x` B60) & `11.678 s -> 5.71 s -> 2.538 s` (`4.60x` 9070 XT), `ISO01` `2.10x` / `2.02x`, `ISO04` `1.54x` / `1.42x`, `DR05` `2.51 ms` launch / `4.41 ms` `0-GPU` / `3,524.1 ms` Slot-2 | Sealed suite Section 3 & `DR05` |
| **Local Drafting (`Section 4`)** | `DR01` `+2,621` WTok (`11,334.3 ms` B60 / `6,417.1 ms` 9070 XT), `DR02` `+2,330` WTok (`9,040.0 ms` / `5,409.9 ms`), `DR03` `+2,194` WTok (`11,104.4 ms` / `7,488.3 ms`), `9/9` (`100.0%`) 1st-pass | Sealed suite Section 4 |
| **Live Cloud & Endurance** | Fast `0-GPU`: `-30.6%` WTok5x & `8.9 s` faster (`H1`–`H3`; `-22.1%` across `H1`–`H4`, `4/4` pass); Frontier GPU: `-31.4%` (`N1`); `33.29`-min B60 soak: `10` rounds, `270` events, `99.30%` VRF, `+2.92M` net tok, `0` leaks; `141`-turn session: `254` `0-GPU` (`94.8%`, `18.951 s` CPU) + `14` GPU (`5.2%`) = `+7,718,120` net tok | Live Cloud E2E v3 & Soak Telemetry |

Want to benchmark your own GPU and generate comparison charts? Follow **[🧪 Immutable Benchmark Suite](../benchmarks/README.md)**.

***

> ☕ **Support Open-Source Development on Ko-fi**
>
> Apprentice is free and open-source with zero cost to entry. If these tools helped your workflow, consider [leaving a tip on Ko-fi](https://ko-fi.com/alchemical3d)!
>
> [![Ko-Fi](https://ko-fi.com/img/githubbutton_sm.svg)](https://ko-fi.com/alchemical3d)

***
*Documentation prepared with AI editorial assistance • Engineered & maintained by [Alchemical-3D](https://github.com/Alchemical-3D).*
