<div align="center">

# 📊 Benchmarks, Quota Savings & Speed Explained

**Visualizing What Apprentice's Quota Reduction, Instant `0-GPU` Tools, and Parallel Local GPU Speedups Mean in Everyday Practice**

[**🏠 Main Landing Page**](../README.md) &nbsp;•&nbsp; [**🚀 Quick-Start Guide**](Quick_Start_and_Setup_Guide.md) &nbsp;•&nbsp; [**🧩 Modularity Guide**](Modularity_and_Customization_Guide.md) &nbsp;•&nbsp; [**❓ Layman's FAQ**](FAQ.md) &nbsp;•&nbsp; [**🧪 Benchmark Runner Spec**](../benchmarks/README.md)

</div>

---

> [!NOTE]
> **100% Real Measured Data — Zero Guesswork or Toy Cherry-Picking**
> Every number on this page comes straight from Apprentice's SHA-256 sealed **`26`-vector benchmark suite** (`N=3` cold trials per workload), paired live cloud end-to-end tests, a `33.29`-minute continuous clean-room soak test, and real multi-turn engineering sessions. You can verify the seal and run the exact same suite on your own GPU using [benchmarks/README.md](../benchmarks/README.md).

---

## 1. Where Your Cloud Quota Actually Goes (Payload Shrinkage & 5× Output Savings)

Most people think cloud AI quota disappears because of long answers. In reality, **file reading and pull-request clutter** quietly eat huge chunks of your limit every single turn—because every raw file you load stays inside your conversation context and gets billed again on follow-up turns.

The chart below compares how much data a stock cloud AI has to ingest (`100%` of the raw file or diff) against the compact, line-verified answer Apprentice actually sends across—plus the extra multiplier you get when routine `30`–`80` line starter files are drafted locally instead of burning `~5x`-weighted cloud output tokens:

<p align="center">
  <img src="images/chart_quota_shrinkage.svg" alt="Where Your Cloud Quota Actually Goes — Before vs With Apprentice" width="100%" />
</p>

### How to Read This Chart in Plain English
- **Left Panel (Reading & Reviews)**: Look at the tiny pink sliver on the left of each bar—that's the entire verified answer sent to your cloud AI. On a noisy **`720 KB`** pull request (`EXT02_mega`) packed with lockfiles, SVGs, and binary diffs alongside `2` real Python bugs, Apprentice strips the clutter locally and sends just **`1,207 B`** back while catching **`2/2` bugs** with **`0`** false alarms.
- **Right Panel (The 5× Drafting Multiplier)**: On most cloud AI plans, generating output tokens costs roughly five times more quota than reading input tokens. Offloading bounded `30`–`80` line unit tests, CLI utilities, and JSON fixtures (`DR01`–`DR03`) saved **`+2,194` to `+2,621` weighted cloud tokens per file**, passing **`9/9` (`100.0%`)** on the very first attempt while strictly refusing to overwrite existing files.

---

## 2. No GPU? No Problem — And What Adding a Local GPU Unlocks

One of the biggest misconceptions about local AI helpers is that you need a massive graphics card before they become useful. Apprentice splits work cleanly between **instant pure-CPU `0-GPU` tools** and **optional local GPU reasoning**, so you get major savings immediately on any laptop and unlock deeper intelligence whenever a GPU is available:

<p align="center">
  <img src="images/chart_zero_gpu_vs_local_gpu.svg" alt="No GPU? No Problem — And What Adding a Local GPU Unlocks" width="100%" />
</p>

### What This Means for You
- **On Any Everyday Laptop (`0-GPU` Mode)**: Exact symbol searches (`50,079 B`), git diffs (`15,231 B`–`83,331 B`), and structural lookups finish in **`7.92`–`23.42 ms`**—faster than a blink—while trimming **`81.4%`–`99.2%`** of the raw bytes before your cloud AI sees them.
- **When You Add a Local GPU (`Tier M`)**: When you ask a fuzzy question without exact variable names (`OV03b`, `70,022 B`) or trace a distant cross-file impact (`EXT04`, `157,753 B`), pure keyword search only finds `50.0%`–`66.7%` of the targets. Your local GPU understands the *meaning* and climbs straight to **`100.0%`** recall—and unlocks **`100.0%`** bug-catching code reviews (`0.0%` false alarms) plus **`9/9`** first-pass local file drafting.

---

## 3. Where the Time Savings Come From (Smart Filtering & Parallelism)

Nobody wants an AI helper that saves quota by making you stare at a frozen loading spinner. Apprentice stays snappy using three layers working together: **CPU pre-filtering before the GPU starts**, **parallel 2-slot execution**, and **non-blocking background async jobs**.

<p align="center">
  <img src="images/chart_time_and_parallel_savings.svg" alt="Where the Time Savings Come From — Smart Filtering and Parallelism" width="100%" />
</p>

### Breaking Down the Speed Gains
1. **3-Arm Multi-File Speed Waterfall (`ISO02`)**: Feeding a raw `20,296`-token multi-file question straight into a single local GPU slot took **`26.851 s`** on an Intel Arc Pro B60 (`11.678 s` on an AMD RX 9070 XT).
   - Adding Apprentice's instant CPU pre-filter trimmed noise down to `8,643` tokens—dropping runtime to **`11.546 s`** (`5.71 s` on RX 9070 XT).
   - Turning on 2 parallel GPU slots cut that again to **`3.703 s` (`7.25x` faster!)** on the Arc Pro B60 and **`2.538 s` (`4.60x` faster!)** on the RX 9070 XT—with **`100.0%`** verified grounding at every step.
2. **Parallel Fan-Out (`ISO01` & `ISO04`)**: Running `4` simultaneous research tasks drops from `34.93 s` to **`16.639 s` (`2.10x` faster)** on the Arc Pro B60 and `11.498 s` to **`5.688 s` (`2.02x` faster)** on the RX 9070 XT. An `8`-file code review speeds up **`1.54x`** (`12.098 s -> 7.831 s`) and **`1.42x`** (`8.253 s -> 5.822 s`).
3. **Zero Freezing While Drafting (`DR05`)**: Launching a heavy local file draft asynchronously returns control to your cloud AI in **`2.51`–`3.08 ms`**. While Slot 1 writes and smoke-tests the file, `0-GPU` CPU reads still finish in **`4.41 ms`** and Slot 2 answers a live GPU read in **`3,524.1 ms`** (`3.52 s`, `100.0%` VRF) without waiting.

---

## 4. Real Sessions, Live Cloud Tests, Endurance Soaks & GPU Comparisons

Synthetic micro-benchmarks don't mean much unless savings show up in real end-to-end cloud chats and hold steady over long workdays. Here is how Apprentice performed across live paired cloud sessions, real `141`-turn engineering logs, a `33.29`-minute clean-room endurance soak, and two completely different GPU vendors:

<p align="center">
  <img src="images/chart_real_world_proof_dashboard.svg" alt="Proven in Real Sessions, Live Cloud Tests and Endurance Soaks" width="100%" />
</p>

### Why Raw Tokens/Second Alone Is a Trap (Model Selection Lesson)
During hardware testing, we benchmarked several popular local models head-to-head on the exact same `26`-vector suite and saw why **workflow accuracy matters far more than raw speed numbers**:

- **Reference Winners (`Gemma 4 26B-A4B`, `49,152` ctx, `2` slots, `f16` KV, thinking off)**:
  - **AMD Radeon RX 9070 XT (`16 GiB`, `UD-IQ3_S`)**: Fits in `12.93`–`13.67 GiB` VRAM, finishes the full `26`-vector suite in **`362.69 s`** (`84.56 tok/s` decode), and hits **`100.0%`** grounding, **`100.0%`** bug recall (`0.0%` false alarms), **`100.0%`** first-pass drafts, and **`2.76x`** 2-slot speedup.
  - **Intel Arc Pro B60 (`24 GiB`, `UD-Q4_K_XL`)**: Fits in `15.68 GiB` VRAM (`5.78 GiB` free), finishes the full suite in **`628.01 s`** (`56.52 tok/s` decode), and hits **`100.0%`** bug recall (`0.0%` false alarms), **`100.0%`** (`9/9`) first-pass drafts, **`96.8%`** grounding (`98.0%` read recall), and **`3.04x`** mean 2-slot speedup.
- **Why Faster-Looking Models Lost**:
  - **`gpt-oss-20b` (`120.5 tok/s` raw decode)** looked fast on paper, its forced internal thinking burned **`88.5%`** of completion tokens talking to itself though—causing **`35`** cut-off truncations, stretching total runtime to **`1,018.7 s`**, and collapsing bug recall to **`28.4%`**.
  - **`Qwen3.6-35B-A3B` (`67.94 tok/s` on B60)** read well, it flooded clean files with false alarms though (dropping clean-file specificity to **`71.7%`** and bloating review responses to `4,523.2 B` vs. `1,643.1 B`).

---

## 5. Verified Benchmark Data Provenance Table

Every headline number across our charts and documentation traces to these verified receipts:

| Measurement Category | Exact Verified Numbers | Source / Reproducibility |
| :--- | :--- | :--- |
| **Read & Diff Shrinkage (`Section 1`)** | `OV01` `50,079 B -> 1,730 B` (`96.5%`), `OV03` `48,203 B -> 6,421 B` (`86.3%`), `OV03b` `70,022 B -> 3,805 B` (`94.4%`), `OV10a` `15,231 B -> 538 B` (`96.4%`), `OV10b` `83,331 B -> 592 B` (`99.3%`), `EXT04` `157,753 B -> 926 B` (`99.4%`) | Sealed `26`-vector suite (`benchmarks/benchmark_suite.py`, `N=3` trials) |
| **`0-GPU` CPU Speed & Shrinkage** | `OV01` `12.62 ms` (`96.5%`), `OV10a` `7.92 ms` (`96.0%`), `OV10b` `23.42 ms` (`99.2%`), `OV03` `9.03 ms` (`83.6%`), `OV07` `9.52 ms` (`81.4%`), CPU checks `< 250 ms` | Sealed `26`-vector suite `0-GPU` anchors |
| **Bug Reviews (`Section 2`)** | `REV_REAL` `29,310 B -> 1,235 B` (`95.7%`, `100.0%` bugs, `0.0%` FP), `OV11` `12`-file (`100.0%` bugs, `0.0%` FP), `EXT02_mega` `720 KB -> 1,207 B` (`2/2` bugs, `2,401.6 ms` B60 / `1,663.1 ms` 9070 XT), `ISO04` prompt-injection blocked | Sealed `26`-vector suite Section 2 |
| **Multi-Slot & Async Speedups (`Section 3`)** | `ISO02` `26.851 s -> 11.546 s -> 3.703 s` (`7.25x` B60) & `11.678 s -> 5.71 s -> 2.538 s` (`4.60x` 9070 XT), `ISO01` `2.10x` / `2.02x`, `ISO04` `1.54x` / `1.42x`, `DR05` `2.51 ms` launch / `4.41 ms` `0-GPU` / `3,524.1 ms` Slot-2 read | Sealed `26`-vector suite Section 3 & `DR05` |
| **Bounded Local Drafting (`Section 4`)** | `DR01` `+2,621` WTok (`11,334.3 ms` B60 / `6,417.1 ms` 9070 XT), `DR02` `+2,330` WTok (`9,040.0 ms` / `5,409.9 ms`), `DR03` `+2,194` WTok (`11,104.4 ms` / `7,488.3 ms`), `9/9` (`100.0%`) first-pass | Sealed `26`-vector suite Section 4 |
| **Paired Live Cloud E2E & Endurance** | Fast cloud `0-GPU`: `-30.6%` WTok5x & `8.9 s` faster (matched `H1`–`H3`; `-22.1%` across `H1`–`H4`, `4/4` pass); Frontier cloud GPU: `-31.4%` (`N1`); `33.29`-min B60 soak: `10` rounds, `270` events, `99.30%` VRF, `+2.92M` net tok, `0` leaks; `141`-turn session: `254` `0-GPU` (`94.8%`, `18.951 s` CPU) + `14` GPU (`5.2%`) = `+7,718,120` net tok | Paired Live Cloud E2E v3 & Clean-Room Soak Telemetry |

Want to benchmark your own GPU and generate side-by-side comparison charts? Follow the step-by-step operator guide in **[🧪 Immutable Benchmark Suite (`benchmarks/README.md`)](../benchmarks/README.md)**.

***

> ☕ **Support Open-Source Development on Ko-fi**
>
> Apprentice is open-source and free for the community with zero cost to entry. If these benchmarks or tools helped your workflow and you want to support ongoing development, consider [leaving a tip on Ko-fi](https://ko-fi.com/alchemical3d)!
>
> [![Ko-Fi](https://ko-fi.com/img/githubbutton_sm.svg)](https://ko-fi.com/alchemical3d)

***
*Documentation prepared with AI editorial assistance • Engineered & maintained by [Alchemical-3D](https://github.com/Alchemical-3D).*
