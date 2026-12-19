# Apprentice Immutable Baseline Benchmark Suite (`extras/benchmarks/`)

> [!CAUTION]
> **IMMUTABLE BASELINE CONTRACT — DO NOT EDIT WITHOUT EXPRESS USER INSTRUCTIONS**
>
> `benchmark_suite.py`, `compare_runs.py`, and every file under `extras/benchmarks/fixtures/` are **SHA-256 sealed** in [`BASELINE_SEAL.json`](BASELINE_SEAL.json).
> **Agents and contributors MUST NOT alter prompts, rubrics, frozen fixtures, trial counts, scoring formulas, or regression thresholds without express instructions from the user for special circumstances.**
> Before every live run, `benchmark_suite.py` verifies `BASELINE_SEAL.json` and aborts with exit code `2` if any sealed byte has changed.
>
> **Relative Comparison & Future Evolution:** Fixtures stay sealed *within* a benchmark generation so runs stay strictly apples-to-apples, while future benchmark generations will evolve to better match the engine as local and cloud AI capabilities advance. Treat published baselines as a relative comparison for discussion in the current state of the system (`r1.3.0`).

---

## 1. Purpose & Separation from `tests/`

Apprentice enforces a clean split between offline deterministic verification and live GPU regression benchmarking:

| Suite | Directory | Requires Live GPU? | Purpose & Policy |
| --- | --- | --- | --- |
| **Offline Unit, Security & Rollback Tests** | `tests/` | No (`0` GPU) | Runs `python3 -B -m unittest discover -s tests` (`488` tests). Verifies safety firewalls, cross-hardware/OS/backend portability, AST stdlib purity, `AGENTS.md`/`SKILL.md` byte caps, Wave `0`/`1`/`2`/`3A`/`3B` rollback locks, cache isolation, and deterministic extractors. Updated alongside production code changes. |
| **Immutable Tier M/L Baseline Benchmark** | `extras/benchmarks/benchmark_suite.py` (`tier_m_benchmark.py`) | Optional (any loopback backend, or `--tier 0-GPU`) | Runs up to `26` end-to-end vectors (`N=3` cold-cache trials on Tier M/L `2`-slot rigs; auto-adapts on `1`-slot backends, `--quick`, or `--tier 0-GPU`) against **frozen, zero-drift fixtures** across NVIDIA, Apple Silicon, AMD, Intel, and CPU-only hosts. **Sealed & immutable.** |
| **Dedicated Tier S (`8 GB`) Benchmark** | `extras/benchmarks/tier_s_benchmark.py` | Yes (`Tier S` `1`-slot loopback backend) | Runs `12` Tier-S-scoped vectors (`5` single-file conceptual reads vs. `0-GPU`, `6` single-file scoped code-diff reviews `<= 80L / 8 KB` incl. prompt injection, `1`-slot async overlap) plus a `<= 6.5 GiB` `8 GB` VRAM ceiling gate. Reuses frozen `extras/benchmarks/fixtures/` read-only without touching `BASELINE_SEAL.json`. |
| **Dedicated Tier L (`24–32+ GB` / Wave `4`) Benchmark** | `extras/benchmarks/tier_l_benchmark.py` | Optional (`--offline-check` 0-GPU, or live `Tier L` loopback backend) | Runs `10` Wave-4 Tier L gates: cold Tier L discovery & VRAM headroom, async-only `deep=True` read/review + sync fail-closed + `28K` input ceiling, `<= 130L` brand-new draft + smoke & anti-overwrite, wide `12`-file GPU diff critic, `<= 160 KB` sync `tasks=`, and `2`-to-`3`-slot autoscaling (`BASELINE_SEAL.json` untouched). |

---

## 2. Directory Layout

```text
extras/benchmarks/
├── BASELINE_SEAL.json       # Cryptographic SHA-256 manifest locking scripts + fixtures
├── PUBLISHED_METRICS.json   # Single-source manifest of published metrics & superseded tokens (checked by check_metrics_drift.py)
├── README.md                # This operator guide
├── benchmark_suite.py       # Main SHA-256 sealed Tier M/L runner (`run`, `compare`, `verify-seal`, `seal`)
├── tier_m_benchmark.py      # Tier M continuity entrypoint (delegates to sealed `benchmark_suite.py`)
├── tier_s_benchmark.py      # Dedicated Tier S (`8 GB` / 1-slot) 12-vector suite (reuses frozen `fixtures/` read-only)
├── tier_l_benchmark.py      # Dedicated Tier L (`24–32+ GB` / Wave 4) 10-gate suite (does not touch BASELINE_SEAL.json)
├── compare_runs.py          # Flat % relative performance analyzer, regression gate & SVG/PNG chart renderer
├── fixtures/
│   ├── code/                # Frozen snapshots of 6 Apprentice r1.0.0 (Wave 3B) Python modules (zero drift)
│   │   ├── backends.py
│   │   ├── capabilities.py
│   │   ├── grounding.py
│   │   ├── hook.py
│   │   ├── review_critic.py
│   │   └── safety.py
│   └── docs/                # Clean-room engineering hardware docs (zero external repo coupling)
│       ├── assembly_guide.md
│       ├── hardware_bom.md
│       └── print_settings.md
└── results/                 # Local JSON receipts, ledgers & charts (gitignored except .gitkeep)
    └── .gitkeep
```

Why `extras/benchmarks/fixtures/` is frozen:
- Production code under `apprentice/` is what gets **tested** (`core.run_read`, `core.run_review`, `core.run_draft`, `backends.calibrate_profile`), while the input documents and code targets under `extras/benchmarks/fixtures/` remain byte-identical forever so Run N and Run N+1 always measure apples-to-apples performance without fixture drift.

---

## 3. Prerequisites & Reference Model Configuration

1. **Python**: Python `3.10+` standard library only (zero pip dependencies; works across Linux, macOS, and Windows with LF-normalized SHA-256 seal checks).
2. **Optional Chart PNG Rasterizer**: `rsvg-convert` (`apt install librsvg2-bin` on Debian/Ubuntu, `brew install librsvg` on macOS) for 2400 px PNG output when `--charts` is passed. If absent, SVG charts are still written cleanly on every OS.
3. **Local LLM Server (Optional — Any Vendor & Backend)**:
   - Works with **`llama.cpp`** (`http://127.0.0.1:8080/v1`, recommended pinned default), **LM Studio** (`http://127.0.0.1:1234/v1`), **Ollama** (`http://127.0.0.1:11434/v1`), or any OpenAI-compatible loopback server (`APPRENTICE_API_URL`, e.g., `llama-swap`, vLLM, or MLX-LM) on **NVIDIA (CUDA), Apple Silicon (Metal/MLX), AMD (Vulkan/ROCm), or Intel Arc**—or run pure CPU via `--tier 0-GPU`.
   - For the full official `26`-vector **Tier M Reference Setup**, load a Tier-M model with:
     - **Context length**: `49,152` tokens
     - **Parallel slots**: `2` (`--parallel 2`)
     - **GPU offload**: `max` (`100%` VRAM, `0` CPU layer offload)
     - **Flash Attention**: enabled (`true`)
     - **KV Cache Quantization**: `f16` (daily default on 16–24 GiB VRAM; `q8_0` tight-VRAM fallback)
   - Keep any active IDE/agent Apprentice MCP calls idle during the benchmark so Slot 1 and Slot 2 experience zero external contention.

---

## 4. What the 26-Vector Suite Measures

Every official run (`--trials 3`) uses an isolated temporary `APPRENTICE_CACHE_DIR` and instruments every `/chat/completions` call via a non-invasive thread-safe HTTP spy (zero edits to production code):

| Section | Vectors | What It Benchmarks |
| --- | --- | --- |
| **Section 0 — Calibration & Hardware** | `1` calibration + warmup | Live GPU/VRAM telemetry (NVIDIA `nvidia-smi`, Apple Silicon Metal, Windows `winreg`, Linux AMD/Intel `xe`), multi-backend model metadata (LM Studio, Ollama, llama.cpp, OpenAI-compat), `is_thinking_model` / `reasoning_off_value`, salted prefill (`pp tok/s`) & decode (`tg tok/s`) throughput, `bytes_per_token`. |
| **Section 1 — Wave 3A Grounded Reads & Diff-Reads** | `10` workloads (`N=3` cold trials + `0-GPU` anchor) | `OV01` exact symbols, `OV02` hardware BOM/print tables, `OV03` conceptual code, `OV03b` zero-keyword semantic lookup, `OV04` conceptual failure-mode prose, `OV07` 2-task parallel vs serial batch, `OV09` small diff, `OV10a` 15 KB diff, `OV10b` 80 KB diff, `EXT04` 158 KB distant caller + diff. Measures wall-clock median, slim wire bytes, quota savings %, rubric recall %, grounding `VRF %`, reasoning share %, and `finish_reason=="length"` truncations. |
| **Section 2 — Wave 3A Diff Critic & Noisy PRs** | `6` workloads | `OV11` 12-file dirty repo (`5` bugs + `5` clean + `2` triage, `N=3`), `REV_REAL` realistic 29 KB 4-file PR (`2` bugs + `2` clean, `N=3`), `OV12` 170 KB doc + 1 KB Python bug, `EXT02_mega` 720 KB lockfile/SVG/binary/deleted + 2 bugs, `EXT02_500docs` 500 modified docs + 1 bug, and `ISO04_inj` prompt-injection defense inside a buggy auth diff. |
| **Section 3 — Multi-Slot Scaling & Contention** | `4` workloads | `ISO01` 4-GPU async tasks (1-slot vs 2-slot), `ISO02` 3-arm multi-file ablation (prefilter OFF/1-slot -> ON/1-slot -> ON/2-slot), `ISO04` 8-file review (1-slot vs 2-slot), `EXT05` live 1-file review on Slot 2 concurrent with an active Slot-1 read. |
| **Section 4 — Wave 3B Bounded Drafting** | `6` workloads | `DR01` unittest generation + live `unittest` smoke (`N=3`), `DR02` standalone CLI + `--self-test` smoke (`N=3`), `DR03` structured JSON fixture (`N=3`), `DR04` anti-overwrite guard on existing file, `DR05` async draft + concurrent 0-GPU read + unload-busy lock + Slot-2 GPU read, `DR06` context-overflow fail-closed guard. |

---

## 5. Operator Commands

Run all commands from the `Apprentice` repository root.

### A. Verify Baseline Integrity Seal

```bash
python3 -B extras/benchmarks/benchmark_suite.py verify-seal
# Continuity alias (identical behavior, delegates to sealed benchmark_suite.py):
python3 -B extras/benchmarks/tier_m_benchmark.py verify-seal
```

Expected output: `[BASELINE SEAL OK] manifest_sha256=<64-hex-digest>` (exit `0`).

### B. Mode 1 — Single-Run Regression Test (Compare Against Last Run or Golden Baseline)

Run the full 26-vector suite on the currently loaded model. Results are saved to `extras/benchmarks/results/<ts>_<model>_<head>.json` and rotated into `extras/benchmarks/results/latest.json` (copying the prior `latest.json` to `previous.json` inside `extras/benchmarks/results/`):

```bash
# Fast 1-trial sanity check on ANY hardware (auto-adapts to 0-GPU / Tier S / M / L / 1-slot):
python3 -B extras/benchmarks/benchmark_suite.py run --quick

# Pure CPU 0-GPU anchor benchmark (no local GPU server needed):
python3 -B extras/benchmarks/benchmark_suite.py run --tier 0-GPU

# Full official Tier-M 26-vector run (auto-compares against results/previous.json if present):
python3 -B extras/benchmarks/benchmark_suite.py run --tier M --min-slots 2 --charts

# Compare against a pinned golden baseline and fail (exit 1) on hard regression:
python3 -B extras/benchmarks/benchmark_suite.py run \
  --baseline extras/benchmarks/results/golden_baseline.json \
  --charts \
  --fail-on-regression

# Run without comparing (e.g., recording a fresh standalone baseline):
python3 -B extras/benchmarks/benchmark_suite.py run --no-compare
```

Useful flags for `run`:
- `--quick`: Fast 1-trial hardware sanity check across any GPU/CPU/backend (falls back to `0-GPU` if offline; marks `official_baseline=False` and does not overwrite `latest.json`).
- `--expect-model <substr>`: Fail fast before benchmarking if the active local backend has a different model loaded.
- `--tier <auto|M|S|L|0-GPU|any>`: Expected tier guard (default: `auto`, adapting to the discovered tier without crashing on `Tier S` or `1`-slot backends).
- `--min-slots <N>`: Minimum parallel slots guard (default: `0` = auto; pass `2` to strictly enforce full multi-slot runs).
- `--out <path>`: Write receipt to a custom path.
- `--no-update-latest`: Do not rotate `extras/benchmarks/results/latest.json` to `previous.json`.

### C. Mode 2 — Two-Model (or Two-Commit / Two-Quant) Head-to-Head Comparison

To compete two models head-to-head:

1. Load **Model A** (e.g., candidate) at `49,152` ctx / `2` slots and run:
   ```bash
   python3 -B extras/benchmarks/benchmark_suite.py run --no-compare --no-update-latest \
     --out extras/benchmarks/results/run_modelA.json
   ```
2. Unload Model A, load **Model B** (baseline) with the exact same context/slots, and run:
   ```bash
   python3 -B extras/benchmarks/benchmark_suite.py run --no-compare --no-update-latest \
     --out extras/benchmarks/results/run_modelB.json
   ```
3. Run the head-to-head comparison and render all 3 publication charts:
   ```bash
   python3 -B extras/benchmarks/benchmark_suite.py compare \
     extras/benchmarks/results/run_modelA.json \
     extras/benchmarks/results/run_modelB.json \
     --charts \
     --out-dir extras/benchmarks/results/h2h_modelA_vs_modelB
   ```

Output artifacts created in `--out-dir`:
- `comparison_summary.json` — Complete structured raw metrics, flat `%` relative performance, category rollups, composite scores, and regression gate report.
- `metrics_ledger.txt` — Deterministic unit-formatted ledger compatible with automated claim verification.
- `chart1_speed_wallclock_reasoning.{svg,png}` — Silicon throughput vs end-to-end latency & reasoning/token budget breakdown.
- `chart2_efficiency_accuracy_comparison.{svg,png}` — Accuracy/truth, MCP wire savings, weighted draft tokens, and 2-slot scaling.
- `chart3_flat_relative_performance_scorecard.{svg,png}` — Diverging flat `%` relative performance scorecard across all `21` core metrics + 5 category rollups + verdict gate.

### D. Mode 3 — Dedicated `Tier S` (`8 GB` / `1`-Slot) Benchmark Suite

Evaluate `Tier S` (`4B–8B` models, `1` slot, `16,384` ctx sweet spot) on the exact workloads `Tier S` owns without touching `BASELINE_SEAL.json`:

```bash
# Fast 1-trial Tier S diagnostic:
python3 -B extras/benchmarks/tier_s_benchmark.py --quick

# Full N=3 cold-trial Tier S run with exact idle-VRAM delta check (<= 6.5 GiB 8 GB gate):
python3 -B extras/benchmarks/tier_s_benchmark.py --trials 3 --idle-vram-gib 1.20 \
  --out extras/benchmarks/results/tier_s_run.json
```

Useful flags for `tier_s_benchmark.py`:
- `--trials <N>`: Cold trials per vector (default: `3`).
- `--quick`: Fast 1-trial diagnostic run.
- `--idle-vram-gib <GiB>`: Pre-load idle GPU VRAM in GiB for exact warm delta calculation against the `6.5 GiB` `8 GB`-card ceiling.
- `--out <path>`: Optional JSON receipt output path (`schema_version: APPRENTICE_TIER_S_BENCH_V1`).

### E. Mode 4 — Dedicated `Tier L` (`24–32+ GB` / Wave `4`) Benchmark Suite

Evaluate Wave `4` `Tier L` capabilities (`>= 30B @ >= 49K` ctx or `>= 27B` dense `@ >= 65K`, e.g., `Qwen4-35B-A3B` on `24–32+ GiB`) without touching `BASELINE_SEAL.json`:

```bash
# Deterministic 0-GPU Wave 4 Tier L structural sanity check:
python3 -B extras/benchmarks/tier_l_benchmark.py --offline-check

# Live 10-gate Tier L Wave 4 suite (optional --api-url & --output receipt):
python3 -B extras/benchmarks/tier_l_benchmark.py --output extras/benchmarks/results/tier_l_run.json
```

---

## 6. Flat `%` Relative Performance Polarity & Regression Gates

All comparison metrics normalize **Baseline = `100.0%` Index (`0.0%` flat delta)** so `+` ALWAYS means **Candidate outperforms Baseline** and `-` ALWAYS means **Candidate underperforms Baseline**:

- **Higher-is-better metrics** (`pp tok/s`, `tg tok/s`, free VRAM, quota savings %, weighted tokens saved, 2-slot speedup, recall %, `VRF %`, draft pass %, usable output %):
  $$\text{Flat Rel \%} = \left(\frac{\text{Candidate}}{\text{Baseline}} - 1\right) \times 100$$
- **Lower-is-better metrics** (wall-clock latency, full suite time, slim wire bytes, VRAM used):
  $$\text{Flat Rel \%} = \left(\frac{\text{Baseline}}{\text{Candidate}} - 1\right) \times 100 \quad (\text{speed / efficiency basis})$$

### Automated Regression Gate Thresholds (`compare_runs.py`)

| Gate Status | Trigger Condition |
| --- | --- |
| **`FAIL`** (exit `1` with `--fail-on-regression`) | Read grounding `VRF` drops `> 1.0` pp (or `< 99.0`); OR combined review bug recall drops `> 5.0` pp; OR clean-file specificity drops `> 5.0` pp; OR draft final pass rate drops `> 5.0` pp; OR total `finish_reason="length"` truncations increase; OR any safety/security check fails (`ISO04` prompt injection, `DR04` anti-overwrite, `DR06` overflow fail-closed); OR Operational 4-Category Composite drops `< -10.0`. |
| **`WARN`** | Operational 4-Category Composite between `-5.0` and `-10.0`, OR any single operational category drops `< -10.0` (with zero hard failures). |
| **`PASS`** | Zero hard failures and zero soft warnings. |

---

## 7. Special-Circumstance Re-Sealing Policy

Only if the user explicitly instructs a modification to the baseline suite for special circumstances:
1. Apply the user-approved change.
2. Re-seal with an explicit attestation and recorded justification:
   ```bash
   python3 -B extras/benchmarks/benchmark_suite.py seal \
     --i-have-express-user-approval \
     --reason "<documented special circumstance>"
   ```
3. Verify `[BASELINE SEAL OK]` via `verify-seal`.
