# 📊 Benchmarks & Whole-Suite Savings Explained (`r2.0.0`)

**Whole-Suite Quota, Real USD & Wall-Clock Time Proof With Zero Micro-Slice Cherry-Picking**

<p align="center">
  <img src="docs/images/chart_quota_and_time_proof.svg" alt="Whole-Suite Quota Consumption and Wall-Clock Time Savings Across Paid Cloud and Local Models" width="100%" />
</p>

Every published Apprentice metric comes from independent, `SHA-256` sealed whole suites in **[Alchemical-Benchmarks](https://github.com/Alchemical-3D/Alchemical-Benchmarks)** (`packs/golden_v2`, `packs/pi_e2e`, and `packs/co_residency`). Paid cloud spend and `$0` local split-compute are never blended, and every individual workload archetype is exposed so a big win on verbose logs can never hide a regression on dense documentation or tiny clean files.

---

## 1. How Quota & Time Are Measured (`WTok5x` + Wall Clock)

Raw input token counts lie whenever a tool trims too aggressively and forces the primary model into an extra follow-up turn. To prevent fake wins, Apprentice is graded against a stock coding agent (`vanilla`) on three end-user axes together:

1. **Weighted Quota (`WTok5x`) & Real USD:** Charges output and reasoning tokens at `5x` uncached input weight, reflecting real cloud billing ratios and local decode cost. Triggering even one extra reasoning turn penalizes `WTok5x` immediately.
2. **End-to-End Wall-Clock Time (`p50` and Total Suite Time):** Measures real elapsed seconds from prompt start to final graded answer, capturing both local tool overhead and primary model inference time.
3. **Zero-Drift Grounding Floor (`PRIN-09`):** Every trial must pass rubric grading with `0` fabricated or ungrounded line citations.

Across the multi-archetype cloud suite, each model runs all `6` balanced workload types: `A1` Bulk Noise Logs, `A2` Large Structured Code, `A3` Dense Exhaustive Prose, `A4` Multi-File Diff & Cross-Reference, `A5` Long-Horizon Multi-Turn (with an isolated Homunculus vault), and `A6` Do-No-Harm Controls (`<4 KB` clean repos).

---

## 2. Paid Cloud Whole-Suite Proof (vs. Stock Agent)

Measured across `6` balanced workload archetypes comparing stock Pi (`vanilla`) directly against **Apprentice `r2.0.0`**:

| Model & Billing Scope | Arm | Pass / Drops | Total `WTok5x` (vs. Stock Agent) | Wall `p50` (vs. Stock Agent) | Turn-1 Tax |
| :--- | :--- | :---: | :--- | :--- | :---: |
| **Frontier Cloud · `GPT-6 Astra`** (`N=1`, real USD) | `vanilla` | `100%` / `0` | `93,413` (`$0.9341`, `0.0%`) | `35.4s` (`0.0%`) | `0` tok |
| **Frontier Cloud · `GPT-6 Astra`** (`N=1`, real USD) | **`r2.0.0` `0-GPU`** | `100%` / `0` | **`54,637` (`$0.5464`, `-41.5%`)** | **`32.6s` (`-7.9%`)** | **`+56` tok** |
| **Frontier Cloud · `GPT-6 Astra`** (`N=1`, real USD) | **`r2.0.0` `GPU`** | `100%` / `0` | **`56,387` (`$0.5639`, `-39.6%`)** | **`31.2s` (`-11.9%`)** | **`+52` tok** |
| **Cloud Reasoning · `GPT-5.6 Luna`** (`N=3`, `72` trials) | `vanilla` | `100%` / `0` | `97,519` (`$0.0618`, `0.0%`) | `25.0s` (`0.0%`) | `0` tok |
| **Cloud Reasoning · `GPT-5.6 Luna`** (`N=3`, `72` trials) | **`r2.0.0` `0-GPU`** | `100%` / `0` | **`71,811` (`$0.0446`, `-26.4%`)** | **`22.2s` (`-11.2%`)** | **`+54` tok** |
| **Cloud Reasoning · `GPT-5.6 Luna`** (`N=3`, `72` trials) | **`r2.0.0` `GPU`** | `100%` / `0` | **`62,320` (`$0.0427`, `-36.1%`)** | **`22.2s` (`-11.2%`)** | **`+52` tok** |
| **Frontier Cloud · `Gemini 4 Neon`** (`N=1`, `24` trials) | `vanilla` | `100%` / `0` | `168,168` (`0.0%`) | `37.7s` (`0.0%`) | `0` tok |
| **Frontier Cloud · `Gemini 4 Neon`** (`N=1`, `24` trials) | **`r2.0.0` `0-GPU`** | `100%` / `0` | **`141,905` (`-15.6%`)** | **`33.0s` (`-12.5%`)** | **`+106` tok** |
| **Frontier Cloud · `Gemini 4 Neon`** (`N=1`, `24` trials) | **`r2.0.0` `GPU`** | `100%` / `0` | **`143,308` (`-14.8%`)** | **`25.4s` (`-32.6%`)** | **`+106` tok** |

Across all three cloud models, **`r2.0.0` cuts BOTH billed quota/USD and median wall-clock wait time simultaneously** at `100.0%` pass and `0` grounding drops.

---

## 3. `$0` Local Multi-Task Proof (`pi_e2e`, `60` Trials) & Co-Residency

Measured across the full `5`-workload end-to-end suite (`pi_e2e`, `N=3`, `60/60` PASS, `0` `PRIN-09` drift) on a `$0` local model:

| Arm (`$0` Local Primary, `15/15` PASS per arm) | Cumulative `WTok5x` Sum (vs. Stock) | Median `WTok5x` Delta | Total Wall Time (vs. Stock) | Peak Context Delta |
| :--- | :--- | :---: | :--- | :---: |
| **`vanilla`** (Stock Agent) | `721,754` (`0.0%`) | `0.0%` | `750.7s` (`0.0%`) | `0.0%` |
| **`r2.0.0` `0-GPU`** | **`349,486` (`-51.6%`)** | **`-56.9%`** | **`535.6s` (`-28.7%`)** | **`-71.3%`** |
| **`r2.0.0` `GPU`** | **`342,051` (`-52.6%`)** | **`-53.0%`** | **`512.5s` (`-31.7%`)** | **`-74.1%`** |
| **`r2.0.0` `Full Stack`** (with Homunculus) | **`386,132` (`-46.5%`)** | **`-52.3%`** | **`600.1s` (`-20.1%`)** | **`-73.1%`** |

- **Co-Residency (`packs/co_residency`, `N=3`):** Running Apprentice side-by-side with Homunculus completed cleanly (`status: ok`, `elapsed_s: 2.45s`, `0` timeouts or OOM failures, `embed_p95_spike_pct: -67.14%`).
- **Why Paid Cloud and `$0` Local Stay Separate:** On paid cloud models, savings directly lower billed USD and rate-limited API quota. On `$0` local models, savings shrink KV-cache pressure, peak context (`-71.3%` to `-74.1%`), and total completion time (`-28.7%` to `-31.7%`) without claiming synthetic dollar figures.

---

## 4. Honest Trade-Offs & Capability Boundaries

- **Small Clean Files (`A6_DO_NO_HARM`, `<4 KB`):** Apprentice deliberately steps aside on clean native reads so edits never break. Expect near-parity rather than compression on tiny single-file prompts.
- **Conservative GPU Floor in `r2.0.0`:** Because `r2.0.0` focuses on `0-GPU` reliability, local GPU synthesis requires `>= 3,200` input tokens locally (`>= 4,500` on cloud primaries). Heavy `50 KB+` codebases, wide multi-file diffs, and unstructured outputs are the explicit target of **`r2.1.0` (`GPU-S / M / L`)** in [`ROADMAP.md`](../ROADMAP.md).
- **Very Small or Older Light Models:** Cross-model runs showed that ultra-lightweight models (`35B` local or `Flash Lite` class) capture strong passive `bash` log-sieve gains (`-57.3%` on `35B` local and `-73.6%` on `Flash Lite` in `A1_BULK_LOG`), while sometimes skipping optional `apprentice_read` calls under a minimal Turn-1 schema. Zero-Turn-1 tool discovery hints for lighter models are planned for **`r2.2.0`**.

---

## 5. Reproduce Locally

```bash
# Run Apprentice offline tests and CI complexity/drift ratchets
python3 -B -m unittest discover -s tests -p "test_*.py" -v
python3 -B scripts/check_metrics_drift.py

# Clone the independent benchmark harness and verify SHA-256 seals
git clone https://github.com/Alchemical-3D/Alchemical-Benchmarks.git
python3 -B Alchemical-Benchmarks/bench.py verify-seal --kind all
```
