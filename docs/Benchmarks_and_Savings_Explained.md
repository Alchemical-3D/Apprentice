<div align="center">

# 📊 Benchmarks, Quota Savings & Speed Explained

**A Plain-English Guide to What Apprentice's Quota Savings, `0-GPU` Tools, and Local GPU Numbers Actually Mean**

[**🏠 Main Landing Page**](../README.md) &nbsp;•&nbsp; [**🚀 Quick-Start Guide**](Quick_Start_and_Setup_Guide.md) &nbsp;•&nbsp; [**⚡ GPU Optimization Guide**](../APPRENTICE_GPU_OPTIMIZATION_GUIDE.md) &nbsp;•&nbsp; [**🧩 Modularity Guide**](Modularity_and_Customization_Guide.md) &nbsp;•&nbsp; [**💻 CLI & Headless**](CLI_and_Headless_Automation_Guide.md) &nbsp;•&nbsp; [**❓ FAQ**](FAQ.md)

</div>

---

> [!NOTE]
> **100% Real Measured Data — Relative Comparison in the Current State of the System**
>
> Every number on this page comes straight from Apprentice's measured benchmark runs (historic `r1.1.0`–`r1.3.0` sealed `26`-vector, `Tier S`, `Tier L`, and live cloud E2E v4/`D1–D6` receipts, superseded going forward by the standalone **`Alchemical-3D/Alchemical-Benchmarks`** Dual-Scorecard ecosystem), a `33.29`-minute endurance soak, and real multi-turn work logs. Nothing here is estimated or hand-waved: validate your own rig in `~30–60 s` via `python3 -B -m apprentice compare-models --probe`, or run the deep sealed `BASE-V1` + `STRESS-V1` + `D2D` suite in `Alchemical-3D/Alchemical-Benchmarks`.
>
> **Evolving Benchmarks:** These benchmark suites and reference baselines will continue to evolve over time to better suit the engine as local and cloud AI capabilities advance. Please treat all posted numbers as a **relative comparison for discussion in the current state of the system (`r1.3.0`)** rather than permanent absolute scores.

---

## Quick Glossary (Before the Charts)

If you don't live inside AI tooling every day, a few terms below show up repeatedly. Here is what they mean in plain English:

- **Tokens (Input vs. Output)**: Cloud AI models don't bill by files, they bill by chunks of text called **tokens** (roughly 3–4 characters each). Reading a file costs **input tokens**, while generating new code or text costs **output tokens**, which typically burn around **`5x`** more quota than reading.
- **Weighted Tokens (`WTok`)**: Because output tokens cost roughly five times as much as input tokens, we track **weighted tokens** (`input + 5 × output`) so the savings reflect what your actual plan or API bill feels.
- **Grounding / Verification (`VRF`)**: Local models can still guess if you let them. Apprentice checks every line citation returned by the local model against the real file on disk in under `1 ms`, so **`100.0%` grounding** means every single quote and line number was proven to exist verbatim.
- **Recall vs. False Alarms (`FP`)**: **Recall** is the percentage of real bugs or real answers the tool actually caught. **False alarms (`FP`)** are fake warnings on clean code that waste your time.
- **Prefill (`pp`) vs. Decode (`tg`)**: **Prefill (`pp`, tokens/sec)** is how fast a local GPU reads your files into memory, while **decode (`tg`, tokens/sec)** is how fast it writes the answer back.

---

## 1. Where Your Cloud Quota Actually Goes

Most people assume their cloud AI quota disappears because they ask too many questions. In reality, it's mostly the raw files, crash logs, and giant git diffs sitting inside your chat history, since every follow-up turn re-sends that earlier context back to the cloud.

The chart below compares the raw data a normal cloud assistant has to swallow against the tiny, disk-verified packets Apprentice sends across instead, along with the **`~5x` output-token bonus** you get when drafting routine `30`–`80` line (`Tier M`) or up to `130`-line (`Tier L`) starter files locally:

<p align="center">
  <img src="images/chart_quota_shrinkage.svg" alt="Where Your Cloud Quota Actually Goes — Before vs With Apprentice" width="100%" />
</p>

- **Reading & PR Clutter (The Pink Sliver)**: As you can see on the left side of each bar, almost the entire payload disappears before it ever leaves your machine. On a messy **`720 KB`** pull request (`EXT02_mega`) stuffed with lockfiles, SVGs, binaries, and `2` real Python bugs, Apprentice strips the noise locally and sends only **`1,184 B`–`1,185 B`** (`~1.2 KB`) to the cloud, catching **`2/2` bugs** with **`0`** false alarms.
- **Standard File Reads & Diffs**: Across single-file lookups and cross-file traces (`OV01`, `OV03`, `OV03b`, `EXT04`), Apprentice shrinks what crosses to the cloud by **`86.3%`–`99.4%`** (for example, turning a `157,753 B` trace into `926 B`). On git diffs (`OV10a`, `OV10b`), it trims **`96.4%`–`99.3%`** of raw bytes while keeping the real code changes intact.
- **The `5x` Drafting Multiplier**: Writing boilerplate files is where cloud quotas bleed fastest, because output tokens carry that **`~5x`** weight. Letting a local GPU draft bounded `30`–`80` line unit tests, CLI helpers, and JSON fixtures (`DR01`–`DR03`) saved **`+2,221` to `+2,732` weighted cloud tokens** per file (`100.0%` pass) in `r1.1.0`, while strictly refusing to overwrite existing files.

---

## 2. Zero GPU vs. Optional Local GPU

You do not need a graphics card to get real value out of Apprentice. Pure-CPU **`0-GPU` Mode** handles exact lookups, diff cleanup, log sieving, and test receipts on any laptop or desktop (and keeps laptops cool on battery power).

Adding a local GPU on a desktop workstation or plugged-in laptop is purely an upgrade layer. It kicks in when plain keyword matching isn't enough, like fuzzy "where does this behavior happen?" questions, second-opinion bug hunting, and routine drafting:

<p align="center">
  <img src="images/chart_zero_gpu_vs_local_gpu.svg" alt="No GPU? No Problem — And What Adding a Local GPU Unlocks" width="100%" />
</p>

- **Any Workstation or Laptop on Battery (`0-GPU`)**: Exact symbol lookups (`50,079 B`) and git diffs (`15,231 B`–`83,331 B`) wrap up in **`7.92`–`23.42 ms`** (faster than a screen refresh), trimming **`81.4%`–`99.2%`** of raw bytes before they ever touch your cloud AI.
- **Desktop GPUs & Plugged-In Laptops (`Tier S` / `Tier M` / `Tier L`)**: When a question doesn't share exact keywords with the source file (`OV03b`, `70,022 B`) or spans distant files (`EXT04`, `157,753 B`), plain CPU matching tops out at `50.0%`–`66.7%` recall. Switching on local semantic reading lifts recall straight to **`100.0%`**, while unlocking **`100.0%`** bug-catching diff reviews (`0.0%` false alarms) and **`9/9`** first-pass local drafts (`Tier S` `8 GB` handles 1-file reads/reviews; `Tier M` adds 2-slot parallel reads, `<= 8`-file reviews & `30–80L` drafts; Wave `4` `Tier L` adds async `deep=True`, `<= 12`-file reviews & `<= 130L` drafts).

---

## 3. Where the Time Savings Come From

Saving quota doesn't help much if you end up staring at a spinner waiting on a local GPU. Apprentice avoids that bottleneck by stacking three speed layers together: **CPU pre-filtering before the GPU even starts**, **2 parallel inference slots on a single GPU**, and **non-blocking background async jobs**.

<p align="center">
  <img src="images/chart_time_and_parallel_savings.svg" alt="Where the Time Savings Come From — Smart Filtering and Parallelism" width="100%" />
</p>

- **Filter First, Then Parallelize (`ISO02`)**: Instead of dumping a whole raw file onto the GPU, Apprentice strips irrelevant lines on the CPU first (`20,331` -> `8,643` tokens, cutting `24.65 s` → `10.28 s`) and then fans work across `2` parallel slots on `1` GPU. That brings the read all the way down to **`3.46 s` (`7.13×` faster)** on an Intel Arc Pro B60 (pinned `llama-server`) and cuts `11.68 s` down to **`2.54 s` (`4.60×` faster)** on an AMD RX 9070 XT, holding **`100.0%`** verified grounding the whole time.
- **Parallel Fan-Out (`ISO01` & `ISO04`)**: Running `4` research tasks concurrently on `2` slots finishes up to **`2.47×` faster** (`26.96 s -> 10.90 s`) on the B60 (`wave2_combined_26v.json`) and **`2.02×` faster** (`11.50 s -> 5.69 s`) on the RX 9070 XT. Larger `8`-file reviews speed up by **`1.36×`–`1.54×`** and **`1.42×`** respectively.
- **Zero-Freeze Async Drafting (`DR05`)**: Heavy local file drafts launch in the background in **`2.51`–`3.08 ms`**. That leaves instant `0-GPU` reads (`4.41 ms`) and Slot-2 live GPU reads (`3,524.1 ms`, `100.0%` grounding) wide open so your chat keeps moving while Slot 1 writes the draft.

---

## 4. Real Sessions, Endurance Soaks & Model Pitfalls

Benchmarks are only useful if the gains survive a real workday. We tested Apprentice across paired live cloud sessions, a `141`-turn engineering session log, a `33.29`-minute clean-room soak test, and multiple GPU/model combinations:

<p align="center">
  <img src="images/chart_real_world_proof_dashboard.svg" alt="Proven in Real Sessions, Live Cloud Tests and Endurance Soaks" width="100%" />
</p>

### Why Raw Speed (`tok/s`) Alone Is a Trap

When you shop for local models, it's tempting to just sort by highest tokens-per-second and call it a day. Running popular models through the exact same `26`-vector suite showed why raw decode speed can actually lose badly in real coding work.

Keep in mind though, the hardware numbers below are **reference runs from two different GPU vendors** in our lab. Apprentice itself doesn't care what GPU or OS you run, as it works across **NVIDIA (CUDA), Apple Silicon (Metal/MLX), AMD (Vulkan/ROCm), Intel Arc, and pure-CPU `0-GPU`** on **Windows, macOS, and Linux** via **`llama.cpp`**, **LM Studio**, **Ollama**, or any OpenAI-compatible loopback server (`python3 -B -m apprentice compare-models --probe --format text` measures your own rig directly in `~30–60 s`):

- **Reference Winner — `Tier L` (`r1.3.0` Wave `4`, `Qwen4-35B-A3B`, pinned `llama-server`)**:
  - **Single-GPU `24 GiB` Intel Arc Pro B60 (`swift-qwen4-35b-a3b-gsq-rco-iq3-s`, `131,072` ctx, `2` unified slots)**: Passes **`10/10`** Wave-4 `Tier L` gates (`93.92 s` cold / `51.68 s` warm) and completes the identical SHA-256 sealed `26`-vector `N=3` regression suite in **`434.52 s`** (`[GATE: PASS]`, **`1,201.5 tok/s` pp / `96.14 tok/s` tg**, **`100.0%`** grounding/bugs/drafts, `0.0%` false alarms, **`3.46×`** `ISO01` / **`7.55×`** `ISO02`, `0` truncations).
  - **Dual-GPU `3`-Slot (`swift-qwen4-35b-a3b-dualgpu`, `262,144` ctx, `3` unified slots)**: Passes **`10/10`** Wave-4 gates (`140.67 s` cold / `73.56 s` warm) and completes the sealed `26`-vector `N=3` suite in **`375.78 s`** (`[GATE: PASS]`, **`1,869.2 tok/s` pp / `110.62 tok/s` tg**, **`100.0%`** grounding/bugs/drafts, `0.0%` false alarms).
  - Across `6/6` live `r1.2.0` `D1–D6` cold-agent cloud benchmarks, `Tier L` Wave `4` saved **`-14.9%` to `-15.5%`** billed `WTok5x` (**`-18.9%` to `-20.2%`** `WTok3x`, **`-36.4%`** uncached input vs. OFF).
- **Reference Winners — `Tier M` (`Gemma 4 26B-A4B`, `49,152` ctx, `2` slots, `f16` KV, thinking off)**:
  - **AMD RX 9070 XT (`16 GiB`, `UD-IQ3_S`)**: Fits in `12.93`–`13.67 GiB` VRAM, finishes the full `26`-vector suite in **`362.69 s`** (`84.56 tok/s`), and hits **`100.0%`** grounding, **`100.0%`** bug recall (`0.0%` false alarms), **`100.0%`** first-pass drafts, and **`2.76x`** 2-slot speedup.
  - **Intel Arc Pro B60 (`24 GiB`, `UD-Q4_K_XL`)**: In the charted sealed baseline (LM Studio `2.83.0`), it fit in `15.68 GiB` VRAM (`5.78 GiB` free), finished in **`628.01 s`** (`56.52 tok/s`), and hit **`100.0%`** bug recall (`0.0%` false alarms), **`100.0%`** (`9/9`) first-pass drafts, **`96.8%`** grounding (`98.0%` read recall), and **`3.04x`** mean 2-slot speedup.
  - **Same B60 on `r1.1.1` Pinned `llama-server` (`b12900`, `--flash-attn on`, `-b 2048 -ub 1024`, `--cache-ram 4096`)**: Moving to our recommended pinned `llama.cpp` setup shaved total suite time all the way down to **`588.2 s`** (`r1.1.1_pre_exposure_26v.json`, **`1,489.3 tok/s` prefill / `68.75 tok/s` decode** — `39.8 s` faster than the `628.01 s` LM Studio baseline), lifted grounding and rubric accuracy to **`100.0%`** with **`0`** false alarms and **`9/9` (`100.0%`)** first-pass drafts, and held VRAM flat with `0` stalls.
- **Why Faster-Looking Models Lost**:
  - **`gpt-oss-20b` (`120.5 tok/s`)**: Even though it printed text twice as fast on paper, forced internal thinking burned **`88.5%`** of its output talking to itself. That caused **`35`** truncated responses, stretched the suite out to **`1,018.7 s`**, and tanked bug recall down to **`28.4%`**.
  - **`Qwen3.6-35B-A3B` (`67.94 tok/s` on B60)**: Looked quick on decode, but flooded clean files with false alarms (`71.7%` clean specificity), bloating review packets to `4,523.2 B` instead of `1,643.1 B`.

### What These Numbers Mean Under Business API Pricing

If your team pays per-token API rates instead of flat seat subscriptions, shrinking what crosses the wire shows up directly on the monthly invoice:

- **Compounding Input Relief**: Multi-turn chats re-bill earlier context on every reply, so cutting file reads by **`86.3%`–`99.4%`** and PR reviews by **`95.7%`** stops old context from snowballing across every developer's day.
- **Output Cost Avoidance**: Since output tokens cost roughly five times more than input tokens, shifting routine `30`–`80` line (`Tier M`) or up to `130`-line (`Tier L`) scaffolding locally (`+2,221`–`+2,732` weighted tokens saved per file; **`-43.0%`** live billed `WTok5x` in `r1.1.0` `N3`) avoids paying top-tier cloud rates for boilerplate.
- **Zero-Hardware Day-1 ROI**: Across `498` live daily workstation calls, Apprentice kept **`+9,787,197` net tokens (`95.2%`)** out of cloud context at **`0.01 s`** median latency (`98.3%` anchored), building on our earlier `141`-turn log (`94.8%` pure CPU `0-GPU`). Teams can roll it out across existing laptops immediately under **Apache 2.0** (zero per-seat fees) and add local GPU offloading later wherever workloads justify it.

---

## 5. Verified Benchmark Provenance

Every figure referenced above maps directly to the measured runs below:

| Category | Verified Numbers | Source |
| :--- | :--- | :--- |
| **Read & Diff Shrinkage (`Section 1`)** | `OV01` `50,079 B -> 1,730 B` (`96.5%`), `OV03` `48,203 B -> 6,421 B` (`86.3%`), `OV03b` `70,022 B -> 3,805 B` (`94.4%`), `OV10a` `15,231 B -> 538 B` (`96.4%`), `OV10b` `83,331 B -> 592 B` (`99.3%`), `EXT04` `157,753 B -> 926 B` (`99.4%`) | Sealed `26`-vector suite (`N=3`) |
| **`0-GPU` CPU Anchors** | `OV01` `12.62 ms` (`96.5%`), `OV10a` `7.92 ms` (`96.0%`), `OV10b` `23.42 ms` (`99.2%`), `OV03` `9.03 ms` (`83.6%`), `OV07` `9.52 ms` (`81.4%`), CPU checks `< 250 ms` | Sealed suite `0-GPU` anchors |
| **Bug Reviews (`Section 2`)** | `REV_REAL` `29,310 B -> 1,218 B` (`95.8%`, `100.0%` bugs, `0.0%` FP), `OV11` `12`-file (`2,165–2,181 B`, `100.0%` bugs, `0.0%` FP), `EXT02_mega` `720 KB -> 1,184–1,185 B` (`2/2` bugs, `1,985.8–2,000.3 ms` B60 / `1,663.1 ms` 9070 XT), `ISO04` injection blocked | Sealed suite Section 2 (`r1.1.1`) |
| **Parallel & Async (`Section 3`)** | `ISO02` `24.65 s -> 10.28 s -> 3.46 s` (`7.13×` B60 pinned `llama-server`) & `11.68 s -> 5.71 s -> 2.54 s` (`4.60×` 9070 XT), `ISO01` `2.47×` (`wave2`) / `1.66×` (`r1.1.1`) / `2.02×` (9070 XT), `ISO04` `1.36×`–`1.54×` / `1.42×`, `DR05` `2.51`–`2.73 ms` launch / `4.41`–`4.68 ms` `0-GPU` / `3,524`–`4,120 ms` Slot-2 | Sealed suite Section 3 & `DR05` |
| **Local Drafting (`Section 4`, `r1.1.0`–`r1.1.1`)** | `DR01` `+2,608`–`+2,652` WTok, `DR02` `+2,647`–`+2,732` WTok, `DR03` `+2,221` WTok, `100.0%` pass (`9/9` first-pass in `r1.1.1_pre_exposure_26v.json`) | Sealed suite Section 4 |
| **`r1.1.1` Pinned `llama-server` (B60)** | `r1.1.1_pre_exposure_26v.json` (`HEAD=8f9c563`): **`588.2 s`** total (`+6.8%` faster than `628.01 s` baseline), **`1,489.3 tok/s` pp / `68.75 tok/s` tg**, `100.0%` VRF, `100.0%` rubric, `100.0%` bugs (`0` FP), `9/9` first-pass drafts (`wave2_combined_26v.json` `616.69 s`, `7.13×` `ISO02`, `2.47×` `ISO01`) | `r1.1.1` Sealed `26`-vector Gate Run (`N=3`) |
| **`r1.3.0` Tier L Wave `4` (`Qwen4-35B-A3B`, B60 & Dual-GPU)** | Single-GPU B60 (`2` slots): sealed `26`-vector `N=3` **`434.52 s`** (`[GATE: PASS]`, `100.0%` VRF/bugs/drafts, `3.46×` `ISO01`, `7.55×` `ISO02`) & `10/10` Wave-4 gates (`93.92 s` cold / `51.68 s` warm) · Dual-GPU (`3` slots): sealed `26`-vector `N=3` **`375.78 s`** (`[GATE: PASS]`, `100.0%` VRF/bugs/drafts) & `10/10` Wave-4 gates · `r1.2.0` `6/6` live `D1–D6` cold-agent runs (**`-14.9%` to `-15.5%`** `WTok5x`, **`-18.9%` to `-20.2%`** `WTok3x`, **`-36.4%`** uncached input vs. OFF) | `rework_23f4f56_b60_swift_iq3s_26v_n3.json`, `rework_1e92f12_dualgpu_swift_iq3s_26v_n3.json`, `tier_l_benchmark.py` & `D1–D6` Runs |
| **`Tier S` `8 GB` (`gemma-4-E4B-it-Q4_K_M`, `1` slot)** | `12`-vector suite @ `16,384` ctx: `+3.29–3.37 GiB` VRAM delta (`<= 6.5 GiB` `8 GB` gate PASS), `81.2%` read recall, `95.0%` VRF, `100.0%` 1-file bug recall, `100.0%` clean specificity, prompt-injection blocked | Historical `Tier S` `12`-vector suite (`N=3`) |
| **Live Cloud E2E v4 (`r1.1.0`) & Endurance** | Mid-Deep Multi-Turn (`N4`, `3` turns): **`-31.6%`** billed `WTok5x` (`-35.0%` uncached `WTok5x`, `-47.6%` uncached in) · Mid-Deep Bounded Draft (`N3`, `1` call, `77L` smoke pass): **`-43.0%`** billed `WTok5x` (`-42.1%` uncached `WTok5x`, `-57.2%` uncached in) · Fast `0-GPU` Messy Diff (`H3`): **`-12.6%`** billed `WTok5x` (`-31.0%` prompt, `12.5%` faster) · Workstation telemetry: `498` calls = **`+9,787,197`** net tok (`95.2%`, `0.01 s` med, `98.3%` VRF) · `33.29`-min B60 soak: `270` events, `99.30%` VRF, `0` leaks | `live_e2e_v4_r1.1.0.json`, `live_e2e_v4_n3_draft_experiment.json` & Soak Telemetry |

Want to validate your own GPU in `~30–60 s` or compare two local models head-to-head? Run `python3 -B -m apprentice compare-models --probe --format text` (Platform 1, built in). For deep sealed Dual-Scorecard (`BASE-V1` + `STRESS-V1`), automated `0`-cloud `D2D` replay, and SVG comparison charts, see the optional standalone **`Alchemical-3D/Alchemical-Benchmarks`** repository.

***
*Documentation prepared with AI editorial assistance • Engineered & maintained by [Alchemical-3D](https://github.com/Alchemical-3D).*
