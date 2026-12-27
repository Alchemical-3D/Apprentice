# Benchmarks & Cumulative Savings Explained (`r1.4.2`)

[Main Landing Page](../README.md) · [Quick-Start & Setup](Quick_Start_and_Setup_Guide.md) · [Local GPU Tuning](Local_GPU_Tuning_Guide.md) · [Tier Capability Matrix](../TIER_CAPABILITY_MATRIX.md) · [FAQ](FAQ.md)

All Apprentice benchmarks live in the independent **[Alchemical-Benchmarks](https://github.com/Alchemical-3D/Alchemical-Benchmarks)** repository. Apprentice reports **strictly matched whole-suite cumulative TOTALS** (never cherry-picked single-operation micro-slices), and keeps **paid cloud billing** strictly separated from **`$0` local split-compute**. No shortcuts.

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
| **Local Model · Split-Compute (`$0` Local)** | **`-43.8%`** quota | **`-37.8%`** quota | **`-37.2%`** quota | **`-61.5%`** |

### Why Paid Cloud and `$0` Local Are Never Blended
- **Paid Cloud (`GPT-6 Astra`, `Gemini Neon`):** Savings directly reduce billed USD and rate-limited cloud quota.
- **Local Model Split-Compute (`$0` Local):** Savings shrink context pressure, KV memory, and generation time on a local primary model, never billed in USD.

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

### `r1.4.2` Pre-Release Local Verification (`N=1`, `$0` Local)

Before cutting `r1.4.2`, the new turn-boundary coalescing, mixed burst gating, and high-context local fast paths were validated with three local `N=1` (`$0` local) verification runs recorded in [`docs/PUBLISHED_METRICS.json`](PUBLISHED_METRICS.json). These single-run receipts verify no regressions and are kept strictly separate from both paid-cloud totals and the published `N=3` sealed baseline above:

| Verification Run (`N=1`, `$0` Local) | Result | Key Metrics |
| :--- | :--- | :--- |
| **Sealed Local Suite (`Tier L`)** | **`15/15` `BASE-V1` PASS** | `100.0%` VRF, `100.0%` Recall, `0` leaks/escapes/overwrites, `43.21%` wire shrink (`12,315 B -> 6,994 B`), `STRESS-V1` `89.6 / 100` |
| **Local `pi_e2e` (3-Arm: `vanilla` / `apprentice_gpu` / `full_stack`)** | **`15/15` PASS** (`0` `PRIN-09` drift) | `apprentice_gpu`: `-38.07%` `WTok5x`, `-59.68%` peak context, `-14.99%` wall time · `full_stack`: `-27.6%` `WTok5x`, `-44.75%` peak context |
| **Local `pi_e2e` Fast-Batch Check (`vanilla` / `apprentice_gpu`)** | **`10/10` PASS** (`0` `PRIN-09` drift) | `apprentice_gpu`: `-52.85%` `WTok5x`, `-62.82%` peak context, `-29.34%` wall time |

---

## 3. Co-Residency & Offline Test Suite

- **Co-Residency (`packs/co_residency`):** Verifies Apprentice and Homunculus run cleanly side-by-side in Pi with isolated caches, zero hook collisions, and zero silent drift ([`packs/co_residency`](https://github.com/Alchemical-3D/Alchemical-Benchmarks/tree/main/packs/co_residency)).
- **Local Offline Unit Tests:** **`496/496`** offline unit tests pass (`python3 -B -m unittest discover -s tests`) with zero network calls and zero external dependencies.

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
