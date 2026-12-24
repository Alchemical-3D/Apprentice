# Benchmarks & Cumulative Savings Explained (`r1.4.1`)

[Main Landing Page](../README.md) · [Quick-Start & Setup](Quick_Start_and_Setup_Guide.md) · [Local GPU Tuning](Local_GPU_Tuning_Guide.md) · [Tier Capability Matrix](../TIER_CAPABILITY_MATRIX.md) · [FAQ](FAQ.md)

All Apprentice benchmarks live in the independent **[Alchemical-Benchmarks](https://github.com/Alchemical-3D/Alchemical-Benchmarks)** repository. Apprentice reports **strictly matched whole-suite cumulative TOTALS**—never cherry-picked single-operation micro-slices—and keeps **paid cloud billing** strictly separated from **`$0` local split-compute**.

---

## 1. Pi End-to-End Cumulative Savings (`packs/pi_e2e`)

<p align="center">
  <img src="https://raw.githubusercontent.com/Alchemical-3D/Alchemical-Benchmarks/main/packs/pi_e2e/charts/cumulative_summary.svg" alt="Pi E2E Cumulative Whole-Suite Savings vs. Stock Pi" width="100%" />
</p>

Across **`170/170` valid trials (`100.0%` PASS, `0` `PRIN-09` drift)** on matched multi-step engineering workloads (`W1–W5`), Apprentice cuts cumulative whole-suite spend, quota, and peak context window compared to Stock Pi:

| Model & Billing Scope | `0-GPU` (CPU Only) | Local `GPU` Sidecar | `Full Stack` (with Homunculus) | Peak Context Saved (`Full Stack`) |
| :--- | :--- | :--- | :--- | :--- |
| **Paid Cloud · GPT-6 Astra (Real USD)** | **`-36.0%`** USD | **`-38.3%`** USD | **`-33.0%`** USD | **`-41.8%`** |
| **Paid Cloud · Gemini Neon (Total Quota)** | **`-32.2%`** quota | **`-27.8%`** quota | **`-27.6%`** quota | **`-64.1%`** |
| **Local Split-Compute · NemoChonk (`$0` Local)** | **`-43.8%`** quota | **`-37.8%`** quota | **`-37.2%`** quota | **`-61.5%`** |

### Why Paid Cloud and `$0` Local Are Never Blended
- **Paid Cloud (`GPT-6 Astra`, `Gemini Neon`):** Savings directly reduce billed USD and rate-limited cloud quota.
- **Local Split-Compute (`NemoChonk`, `$0` Local):** Savings shrink context pressure, KV memory, and generation time on a local primary model—never billed in USD.

### Why `0-GPU` Often Wins on Both Cost and Speed
Pure Python AST outlines, targeted symbol extraction, and `bash_sieve` log filtering execute in milliseconds on CPU with `0` model inference latency. Adding a local GPU (`Tier S / M / L`) unlocks deeper semantic multi-file Q&A, compound `gpu+tests+validators` diff reviews, and bounded file drafting without inflating cloud context.

---

## 2. Sealed Local Quality Floor & Headroom (`packs/apprentice_local`)

<p align="center">
  <img src="https://raw.githubusercontent.com/Alchemical-3D/Alchemical-Benchmarks/main/packs/apprentice_local/charts/cumulative_summary.svg" alt="Apprentice Local Sealed Quality Floor and Headroom" width="100%" />
</p>

To prevent silent regressions or fabricated line citations, every release is gated against `SHA-256` sealed local suites (`BASE-V1` hard floor + `STRESS-V1` cumulative headroom):

| Metric (`apprentice_local` Tier L, `N=3`) | Verified Result | Source |
| :--- | :--- | :--- |
| **`BASE-V1` Verified Floor (`15` Vectors)** | **`15/15` PASS** (`100.0%` VRF, `100.0%` Recall) | [`packs/apprentice_local`](https://github.com/Alchemical-3D/Alchemical-Benchmarks/tree/main/packs/apprentice_local) |
| **Safety Hard Laws (Leaks / Symlinks / Overwrites)** | **`100.0%`** (`0` leaks · `0` escapes · `0` overwrites) | [`packs/apprentice_local`](https://github.com/Alchemical-3D/Alchemical-Benchmarks/tree/main/packs/apprentice_local) |
| **`STRESS-V1` Cumulative Headroom** | **`84.3 / 100`** (target headroom band: `45–75`) | [`packs/apprentice_local`](https://github.com/Alchemical-3D/Alchemical-Benchmarks/tree/main/packs/apprentice_local) |
| **Total Wire Shrinkage (`BASE-V1`)** | **`42.4%`** smaller wire payload (`12.3 KB -> 7.1 KB`) | [`packs/apprentice_local`](https://github.com/Alchemical-3D/Alchemical-Benchmarks/tree/main/packs/apprentice_local) |

---

## 3. Co-Residency & Offline Test Suite

- **Co-Residency (`packs/co_residency`):** Verifies Apprentice and Homunculus run cleanly side-by-side in Pi with isolated caches, zero hook collisions, and zero silent drift ([`packs/co_residency`](https://github.com/Alchemical-3D/Alchemical-Benchmarks/tree/main/packs/co_residency)).
- **Local Offline Unit Tests:** **`487`** offline unit tests pass (`python3 -B -m unittest discover -s tests`) with zero network calls and zero external dependencies.

---

## 4. Reproduce Locally

```bash
# Run Apprentice's offline unit test suite
python3 -B -m unittest discover -s tests

# Verify published documentation metrics against docs/PUBLISHED_METRICS.json
python3 -B scripts/check_metrics_drift.py

# Clone and inspect the independent benchmark packs
git clone https://github.com/Alchemical-3D/Alchemical-Benchmarks.git
```
