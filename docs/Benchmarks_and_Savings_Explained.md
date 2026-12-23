<div align="center">

# 📊 Benchmarks, Quota Savings & Speed Explained

**A Plain-English Guide to What Apprentice `r1.4.0`'s Dual-Scorecard Receipts, `0-GPU` Fast Paths, and Dual-GPU Async Overlap Actually Mean**

[**🏠 Main Landing Page**](../README.md) &nbsp;•&nbsp; [**🚀 Quick-Start Guide**](Quick_Start_and_Setup_Guide.md) &nbsp;•&nbsp; [**⚡ GPU Optimization Guide**](../APPRENTICE_GPU_OPTIMIZATION_GUIDE.md) &nbsp;•&nbsp; [**🧩 Modularity Guide**](Modularity_and_Customization_Guide.md) &nbsp;•&nbsp; [**💻 CLI & Headless**](CLI_and_Headless_Automation_Guide.md) &nbsp;•&nbsp; [**❓ FAQ**](FAQ.md)

</div>

---

> [!NOTE]
> **100% Real Measured Data — `Alchemical-Benchmarks` Dual-Scorecard Standard (`r1.4.0`)**
>
> Every primary number on this page comes straight from **`r1.4.0`** (`HEAD=730f860`) measured runs in the standalone **`Alchemical-3D/Alchemical-Benchmarks`** Dual-Scorecard ecosystem (`SHA-256` sealed `BASE-V1` + `STRESS-V1` + `12`-step `D2D` workflow replay), the Pi Native ExtensionAPI & Async Tier A/B harnesses (`N=3`), and `486` live daily workstation calls. Nothing here is estimated or hand-waved: validate your own rig in `~30–60 s` via `python3 -B -m apprentice compare-models --probe`, or run the full Dual-Scorecard suite in `Alchemical-3D/Alchemical-Benchmarks`.
>
> **Evolving Benchmarks:** These benchmark suites and reference baselines will continue to evolve over time as local and cloud AI capabilities advance. Please treat all posted numbers as a **relative comparison for discussion in the current state of the system (`r1.4.0`)** rather than permanent absolute scores.

---

## Quick Glossary (Before the Charts)

If you don't live inside AI tooling every day, a few terms below show up repeatedly. Here is what they mean in plain English:

- **`BASE-V1` Verified Floor**: The hard pass/fail gate in `Alchemical-Benchmarks` (`SHA-256` sealed). It verifies `100.0%` line-anchored grounding (`VRF`), read recall, bug recall, `0.0%` false alarms on clean code, first-pass local drafting, and zero secret leaks, symlink escapes, or file overwrites.
- **`STRESS-V1` Capability Frontier (`0–100`)**: An unsaturated, continuous graded headroom index across 6 deterministic threat families (`ST-READ`, `ST-ABSTAIN`, `ST-REVIEW`, `ST-DRAFT`, `ST-INVARIANCE`, `ST-CONTEND`). The target headroom band is `45–75`; scores of `82.9–88.8` show strong real-world headroom above the target band.
- **`D2D` (`12`-Step Stateful Replay)**: An automated `0`-cloud developer-to-developer workflow benchmark measuring cumulative wire reduction, turn compression, directory-glob savings, compound review collapse, and `100.0%` wire-budget compliance.
- **Weighted Tokens (`WTok`)**: Because cloud output tokens typically cost around **`5×`** more than input tokens, we track weighted tokens (`input + 5 × output`) so local drafting savings reflect what your actual plan or API bill feels.
- **Grounding / Verification (`VRF`)**: Apprentice checks every line citation returned by a local model verbatim against disk in under `1 ms`, so **`100.0%` VRF** means zero fabricated line numbers or hallucinated quotes.

---

## 1. Where Your Cloud Quota Actually Goes

Most people assume their cloud AI quota disappears because they ask too many questions. In reality, it's mostly the raw files, verbose crash logs, and giant diffs sitting inside your chat history, since every follow-up turn re-sends that earlier context back to the cloud.

The chart below compares what a normal cloud assistant swallows (`100%`) against the tiny, disk-verified packets Apprentice `r1.4.0` sends across instead—along with local bounded drafting and `12`-step `D2D` workflow compression:

<p align="center">
  <img src="images/chart_quota_shrinkage.svg" alt="Where Your Cloud Quota Actually Goes — Before vs With Apprentice" width="100%" />
</p>

- **Verbose Logs & Crash Output (`94.7%`–`99.6%` Smaller)**: On a `248.3 KB` crash/test log with a buried failure (`bash_sieve_250k`, `N=3`), Apprentice's `0-GPU` sieve distills it down to **`0.93 KB` (`-99.6%`)** while retaining the buried failure verbatim. Smaller `16.9 KB` build logs shrink to **`0.89 KB` (`-94.7%`)**.
- **Code Outlines & Targeted Doc Extracts (`87.0%`–`96.6%` Smaller)**: Structural code outlines (`28.0 KB → 3.65 KB`, **`-87.0%`**) and targeted doc extracts (`25.0 KB → 0.85 KB`, **`-96.6%`**) strip boilerplate before anything crosses to the cloud.
- **`12`-Step Stateful `D2D` Workflow Replay (`-53.4%` Wire, `-35.3%` Turns)**: Across a full `12`-step engineering session (`D2D`), directory-glob batch mapping cuts `10.3 KB → 1.84 KB` (**`-82.1%`**), compound reviews (`gpu+tests+validators`) collapse **`3.0×`** fewer turns, and cumulative wire drops **`53.25%`–`53.89%`** across `0-GPU`, `Tier M`, and `Tier L` with **`100.0%`** wire-budget compliance.
- **The `5×` Drafting Multiplier**: Letting a local GPU draft bounded starter files (`BASE-V1 BG06`) passed **`100.0%` on the first pass** with **`0` overwrites**, saving **`+1,157` weighted tokens** (`Tier L` compact fixture) to **`+1,708` weighted tokens** (`Tier M` Gemma 4 26B).

---

## 2. Zero GPU vs. Optional Local GPU

You do not need a graphics card to get immediate value out of Apprentice. Pure-CPU **`0-GPU` Mode** runs in sub-millisecond time on any laptop or desktop (and keeps laptops cool on battery power).

Adding a local GPU on a desktop workstation or plugged-in laptop is purely an upgrade layer—unlocking multi-hop semantic tracing (`ST-READ`), noisy-diff bug hunting (`ST-REVIEW`), and local bounded drafting:

<p align="center">
  <img src="images/chart_zero_gpu_vs_local_gpu.svg" alt="No GPU? No Problem — And What Adding a Local GPU Unlocks" width="100%" />
</p>

- **Any Workstation or Laptop on Battery (`0-GPU`)**: In `Alchemical-Benchmarks` (`r140_0gpu_n3.json`), `0-GPU` clears **`8/8` `BASE-V1`** in **`0.50 ms` geomean** (`0.23 s` total for `N=3`) with **`100.0%` VRF**, **`100.0%` safety** (`0` leaks, `0` symlink escapes, `0` overwrites), and **`0.0` `N=3` sigma**. On the native Pi client (`HEAD=730f860`), `<4 KB` reads run in **`0.074 ms`** and bounded slices in **`0.080 ms`**.
- **Desktop GPUs & Plugged-In Workstations (`Tier M` & `Tier L`)**: When questions require multi-hop reasoning across files (`ST-READ`) or hunting subtle logic bugs in noisy diffs (`ST-REVIEW`), pure CPU tops out at `33.3%` multi-hop recall and syntax-only checks. Adding a local GPU lifts `ST-READ` to **`86.7%` (`Tier M`)–`93.3%` (`Tier L`)**, unlocks **`100.0%`** `BASE-V1` bug recall with **`0.0%`** false alarms, and pushes overall `STRESS-V1` headroom to **`82.92` (`Tier M`)–`88.81` (`Tier L` dual-GPU)**.

---

## 3. Where the Time Savings Come From

Saving quota doesn't help much if you end up staring at a spinner. Apprentice `r1.4.0` eliminates waiting by stacking **background worker prewarm**, **Warm-KV prefix caching**, and **opt-in zero-poll async push with `99.8%` live dual-GPU overlap**:

<p align="center">
  <img src="images/chart_time_and_parallel_savings.svg" alt="Where the Time Savings Come From — Prewarm, Warm-KV and Async Overlap" width="100%" />
</p>

- **Latency Collapse (`-93.1%` First-Call Cut)**: Background prewarm on session start drops the first `>=4 KB` tool call from `115.44 ms` cold down to **`7.96 ms` (`14.5×` faster)** with **`0` orphan PIDs**. Once warm, NDJSON worker ping RTT is **`0.066 ms`**, and `<4 KB` / bounded-slice fast paths finish in **`0.074`–`0.080 ms`**.
- **Warm-KV Prefix Caching & Efficiency (`+2.93%` Composite Index)**: On `r1.4.0` Single-GPU `Tier L` (`r140_qwen4_tier_l_n3.json`), Warm-KV caching hits **`3.57×` speedup** (`+6.89%` vs. baseline), decode reaches **`87.33 tok/s`** (`+3.71%`), and wall-clock geomean drops to **`0.032 s`** (`+14.36%` faster) across the full `205.73 s` `N=3` run. On Dual-GPU `3`-slot (`qwen4_dualgpu_tier_l_n3.json`), SSE TTFT drops to **`247.7 ms`** (`+22.2%` faster) and peak VRAM per card drops **`18.8%`** (`14.84 GiB`).
- **Live Dual-GPU Async Overlap & Split-Compute Review (`99.8%` Overlap)**: On the native Pi client, opt-in async push delivers completions in **`5.72 ms` p50** (`7.39 ms` p95, `0` polling calls). In live dual-GPU Tier B E2E testing (`53.3 s` session, `52.7 s` main LLM active), sidecar work achieved **`99.8%` concurrent overlap (`3,550 / 3,557 ms`)** with **`1/1`** push delivery, **`2/2`** clean silent Track 2 speculative reviews (`6/6` silent across `low`/`medium`/`high` thinking), and **`0`** solo-async misuse.

---

## 4. Dual-Scorecard Proof, Live Telemetry & Hardware Portability

Benchmarks only matter if they hold up in daily engineering work across real hardware. Apprentice is hardware-agnostic—working across **NVIDIA (CUDA), Apple Silicon (Metal/MLX), AMD (Vulkan/ROCm), Intel Arc, and pure-CPU `0-GPU`** on **Windows, macOS, and Linux** via **`llama.cpp`**, **LM Studio**, **Ollama**, or any OpenAI-compatible loopback server:

<p align="center">
  <img src="images/chart_real_world_proof_dashboard.svg" alt="Proven by Sealed Dual-Scorecard, Live Telemetry and Dual-GPU Async E2E" width="100%" />
</p>

### What These Numbers Mean Under Business API Pricing

If your team pays per-token API rates instead of flat seat subscriptions, shrinking what crosses the wire shows up directly on the monthly invoice:

- **Zero-Hardware Day-1 ROI**: Across **`486` live daily workstation calls**, Apprentice kept **`+10,034,729` net tokens (`93.7%` net savings)** out of cloud context at **`0.01 s`** median standard latency (`99.2%` line-anchored VRF, **`0` error calls**, `+10,044,489` weighted tokens saved). Teams can roll it out across existing laptops immediately under **Apache 2.0** (zero per-seat fees) and add local GPU offloading later wherever workloads justify it.
- **Pi E2E Cross-Model Live Cloud Billing (`packs/pi_e2e`, `W1–W5`, `100%` Pass, `0` Live Drift)**: On **`openai/gpt-6-astra`** (live USD billing, `25/25` PASS), `0-GPU` cut suite spend **`-35.9%`** (`$0.7192` vs. `$1.1218` vanilla; **`-77.0%`** on `170 KB` logs) and `Tier L GPU` cut **`-35.2%`** (`$0.7265`; **`-42.5%`** across `40/40` `W1–W4` `N=2`, and **`-73.2%`** on `W1` multi-file audits at `$0.0853` vs. `$0.3187`). On **`google-ai-ultra/gemini-4-neon`** (`50/50` `N=2` PASS), `0-GPU` saved **`-32.2%`** `WTok5x` (`153,352` vs. `226,116`) and `Tier L GPU` saved **`-27.8%`** (**`-54.3%`** on `W1`, **`-60.1%`** on `W2` `0-GPU`). Separately, on `$0` local split-compute (`local-8081/nemochonk-compact`, `75/75` `N=3` PASS), `0-GPU` cut `WTok5x` **`-36.2%`** (`149,804` vs. `234,671`, finishing faster at `373.3 s` vs. `436.0 s`) and `Tier L GPU` cut **`-29.8%`** (`-63.2%` uncached input).
- **Historical Paired Live Cloud E2E v4 Reference (`r1.1.0`)**: In our paired live cloud billing sessions against stock frontier models, Apprentice recorded **`-31.6%` to `-43.0%` billed `WTok5x`** (**`-47.6%` to `-57.2%`** uncached input) across multi-turn engineering (`N4`) and bounded local drafting (`N3`), while fast `0-GPU` messy-diff filtering (`H3`) cut prompt volume by **`-31.0%`** (**`-12.6%`** billed) and finished **`12.5%` faster**.

---

## 5. Verified `r1.4.0` Benchmark Provenance

Every figure referenced above maps directly to the measured receipts below:

| Category | Verified Numbers (`r1.4.0`, `HEAD=730f860`) | Receipt / Source |
| :--- | :--- | :--- |
| **`0-GPU` Dual-Scorecard (`N=3`)** | **`8/8` `BASE-V1` PASS** (`100.0%` VRF, recall & safety; `0` leaks/escapes/overwrites), `0.50 ms` geomean (`0.23 s` total), `53.62%` fixture wire shrinkage, `N=3 sigma = 0.0`, `D2D`: **`-53.25%`** wire, **`-82.07%`** dir-glob, **`-35.29%`** turns, `100.0%` cap compliance | `Alchemical-Benchmarks/results/r140_0gpu_n3.json` |
| **`Tier M` Dual-Scorecard (`N=3`)** | `Gemma 4 26B` (`2` slots): **`14/14` `BASE-V1` PASS** (`100.0%` VRF, read, bug recall, clean spec, 1st-pass draft `+1,708 WTok`, safety), **`82.92 / 100`** `STRESS-V1` (`100.0%` `ST-CONTEND` & `ST-INVARIANCE`), `D2D` **`-53.89%`** wire | `Alchemical-Benchmarks/results/gemma4_26b_tier_m_n3.json` |
| **`Tier L` 1×GPU Dual-Scorecard (`N=3`)** | `Qwen4 35B` (`2` slots, `131K` ctx): **`15/15` `BASE-V1` PASS** (`100.0%` VRF/read/bug/clean/draft/safety, `+1,157 WTok`, `deep_async` PASS, `0` truncations), **`84.30 / 100`** `STRESS-V1` (`+0.0 pp` drift), **`+2.93%`** efficiency (`102.93` index, `87.33 tok/s` tg, **`3.57×`** Warm-KV, `0.032 s` geomean, `sigma = 0.164`), `D2D` **`-53.38%`** wire | `Alchemical-Benchmarks/results/r140_qwen4_tier_l_n3.json` |
| **`Tier L` 2×GPU 3-Slot (`N=3`)** | `Qwen4 35B` (`3` slots, `262K` ctx): **`15/15` `BASE-V1` PASS**, **`88.81 / 100`** `STRESS-V1` (**`100.0%` `ST-DRAFT`**, `93.3%` `ST-READ`, `91.3%` `ST-ABSTAIN`, `90.0%` `ST-REVIEW`), `3.12×` Warm-KV, `247.7 ms` TTFT, `14.84 GiB`/card peak VRAM, `D2D` **`-53.83%`** wire | `Alchemical-Benchmarks/results/qwen4_dualgpu_tier_l_n3.json` |
| **Pi Native Core (`N=3`, `HEAD=730f860`)** | `<4 KB` read **`0.074 ms`**, bounded slice **`0.080 ms`**, warm ping **`0.066 ms`**, prewarmed first `>=4 KB` call **`7.96 ms`** (`-93.1%` vs `115.44 ms` cold), outline **`-87.0%`**, doc extract **`-96.6%`**, `16 KB` sieve **`-94.7%`**, `250 KB` sieve **`-99.6%`** (buried failure retained), `3/3` firewall blocks, `71` est. prompt tokens, `0` orphan PIDs | `Alchemical-Benchmarks/results/pi_r140/r140_final_n3_run{1..3}.json` |
| **Pi Async Push & Dual-GPU E2E** | Tier A (`N=3`, `730f860`): **`5.72 ms` p50** (`7.39 ms` p95) push RTT, generic MCP silent, split-compute matrix PASS, `0` orphans · Tier B live dual-GPU: **`99.8%` overlap (`3,550/3,557 ms`)**, `1/1` push-delivered, `2/2` clean silent reviews (`6/6` across low/med/high), `0` solo-async misuse | `Alchemical-Benchmarks/results/pi_r140/r140_async_tierA_n3_run{1..3}.json` & `ASYNC_BENCH.jsonl` |
| **Live Workstation Telemetry** | **`486` live calls** (`471` ok, `15` partial, `0` errors): **`+10,034,729` net tokens (`93.7%` net)**, `+10,044,489` WTok, `0.01 s` median standard latency, **`99.2%`** line-anchored VRF | `apprentice_runtime(action="status")` |
| **Pi E2E Paid Cloud (`packs/pi_e2e`, `W1–W5`)** | **`openai/gpt-6-astra`** (`25/25` PASS): `0-GPU` **`-35.9%`** USD (`$0.7192` vs. `$1.1218`; `-77.0%` `W2`), `Tier L GPU` **`-35.2%`** (`-42.5%` `W1–W4` `40/40` `N=2`, **`-73.2%`** `W1` at `$0.0853` vs. `$0.3187`) · **`google-ai-ultra/gemini-4-neon`** (`50/50` `N=2`): `0-GPU` **`-32.2%`** (`153,352` vs. `226,116`), `Tier L GPU` **`-27.8%`** (`-54.3%` `W1`) | `Alchemical-Benchmarks/results/pi_e2e/pilot/` (`paid_cloud_e2e`) |
| **Pi E2E Local Split-Compute (`N=3`, `$0`)** | **`local-8081/nemochonk-compact`** (`75/75` PASS, `75/75` zero-drift): `0-GPU` **`-36.2%`** `WTok5x` (`149,804` vs. `234,671`, `373.3 s` vs. `436.0 s`), `Tier L GPU` **`-29.8%`** (`164,624`, **`-63.2%`** uncached input) | `Alchemical-Benchmarks/results/pi_e2e/pilot/final_local_nemotron_5arm_w1_w5_n3.json` |
| **Historical Live Cloud E2E v4 (`r1.1.0`)** | Multi-Turn (`N4`): **`-31.6%`** billed `WTok5x` (`-47.6%` uncached in) · Bounded Draft (`N3`): **`-43.0%`** billed `WTok5x` (`-57.2%` uncached in) · Fast `0-GPU` Diff (`H3`): **`-12.6%`** billed (`-31.0%` prompt, `12.5%` faster) | Historical `r1.1.0` Live Cloud E2E v4 provenance |

Want to validate your own GPU in `~30–60 s` or compare two local models head-to-head? Run `python3 -B -m apprentice compare-models --probe --format text` (built in). For deep `SHA-256` sealed Dual-Scorecard (`BASE-V1` + `STRESS-V1`), automated `0`-cloud `D2D` replay, and Pi async harnesses, see the standalone **`Alchemical-3D/Alchemical-Benchmarks`** repository.

***
*Documentation prepared with AI editorial assistance • Engineered & maintained by [Alchemical-3D](https://github.com/Alchemical-3D).*
