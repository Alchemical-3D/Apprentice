<div align="center">

# ⚙️ Apprentice

**Cut AI Quota & Wall-Clock Time: Clean-Sheet 0-GPU Sidecar With Optional Local GPU Offload**

[![Release](https://img.shields.io/badge/Release-r2.0.0-FF3985?style=for-the-badge)](https://github.com/Alchemical-3D/Apprentice/releases/tag/r2.0.0)
[![Pi-First](https://img.shields.io/badge/Harness-Pi--First-4DA3FF?style=for-the-badge)](docs/Quick_Start_and_Setup_Guide.md)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B%20Stdlib%20Only-2ECC71?style=for-the-badge)](ARCHITECTURE.md)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache--2.0-F2C258?style=for-the-badge)](LICENSE)

<img src="docs/images/apprentice_hero_card.svg" alt="Apprentice r2.0.0: Whole-Suite Quota and Wall-Clock Time Savings on Paid Cloud and Local Models" width="100%" />

</div>

> [!NOTE]
> **Release Focus & Harness Support (`r2.0.0`)**
>
> **Apprentice `r2.0.0`** is a clean-sheet rebuild centered on deterministic **`0-GPU`** speed and quota savings, shrinking the core from `19,702` to `2,198` production LOC (`-88.8%`) with zero third-party dependencies. **Pi** (`clients/pi/`) is the Tier-1 native harness, backed by a portable `stdio` MCP server and headless CLI that share the exact same core router. Optional local GPU synthesis ships behind conservative breakeven gates today, while full **`GPU-S / M / L`** tier expansion is the headline milestone for **`r2.1.0`** (see [`ROADMAP.md`](ROADMAP.md)).

---

## What Apprentice Does

Most context tools fail in one of two ways. They either inflate Turn 1 with massive tool schemas that tax every short request, or they slice dense source files until the primary model burns extra turns re-reading what was cut. Because output and reasoning tokens cost several times more than cached input reads, triggering even one follow-up read wipes out your input savings fast. **Apprentice** (`r2.0.0`, pure Python `3.10+` stdlib, zero telemetry) stays invisible on clean reads and steps in only where payload signals earn real quota and wall-clock wins:

1. **Cut Bloat & Latency With Zero GPU (`0-GPU` Core)**
   Deterministic `<10 ms` CPU sieving folds repetitive CI logs, verbose passing tests, and dependency-tree floods while preserving `100%` of errors and tracebacks. Clean native `read` calls stay untouched for exact edits, and exhaustive documentation bundles up to `52,000` bytes pass through with line numbers so the model never wastes another turn re-reading omitted sections.

2. **Stay Lean on Turn 1 (`Lens + Scalpel`)**
   Strict automated CI ratchets cap the entire runtime at `2,200` production LOC (`2,198` live), `900` AST branches (`677` live), `1` custom Pi tool (`apprentice_read`), and `120` estimated Turn-1 tokens (`105` live). Every Pi, MCP, and CLI request flows through one authoritative router (`decide_and_execute`) instead of competing client heuristics.

3. **Keep Grounding & Containment Fail-Closed**
   A `tool_call` containment guard blocks path traversal escapes, null bytes, `.env*` files, SSH keys, private keys, and OAuth credentials before disk reads ever happen. Inline tokens are redacted across reads, git diffs, logs, and sidecar responses, and every cited `path#Lstart-Lend` span is verified verbatim against disk (`100.0%` anchored) over `127.0.0.1` loopback only.

4. **Scale Into Local GPU Split-Compute (`r2.0.0` Early -> `r2.1.0` `GPU-S / M / L`)**
   Apprentice probes local OpenAI-compatible servers (`llama.cpp`, LM Studio, Ollama) with a single-flight semaphore and `0.15s` health checks, falling back cleanly to `0-GPU` if the sidecar is offline or fails to shrink raw wire bytes. Next up in **`r2.1.0`**, Apprentice expands portable **`GPU-S / M / L`** tiers aimed directly at `50 KB+` codebases, wide multi-file diffs, and unstructured build output.

---

## 3-Command Quick Install (`r2.0.0`, Pi-First)

```bash
# 1. Clone the official r2.0.0 release
git clone --branch r2.0.0 --depth 1 https://github.com/Alchemical-3D/Apprentice.git ~/Apprentice

# 2. Install the Pi extension (fails closed if target is not Apprentice-owned)
python3 -B ~/Apprentice/scripts/install.py --mode copy

# 3. Verify containment, runtime health, and optional local GPU probe
PYTHONPATH=~/Apprentice python3 -B -m apprentice doctor
```

- **Zero pip dependencies:** Runs strictly on Python `3.10+` stdlib with zero virtualenvs or background daemons.
- **Fail-closed ownership guard:** Writes an explicit `.apprentice-managed.json` sentinel and refuses to overwrite unmanaged directories.
- **Zero phone-home:** Strictly local (`127.0.0.1` loopback only) with zero external telemetry.

See the [Quick-Start & Setup Guide](docs/Quick_Start_and_Setup_Guide.md) for MCP `stdio` client setup, headless CLI commands, environment toggles, and local GPU server wiring.

---

## Cumulative Efficiency Proof (Quota & Wall-Clock Time)

Apprentice is benchmarked independently in **[Alchemical-Benchmarks](https://github.com/Alchemical-3D/Alchemical-Benchmarks)** across SHA-256 sealed whole suites with **Paid Cloud** and **`$0` Local** strictly separated (zero cherry-picked micro-slices). Weighted quota (`WTok5x`) charges output and reasoning tokens at `5x` uncached input weight so hidden reasoning churn cannot disguise itself as savings.

<p align="center">
  <img src="docs/images/chart_quota_and_time_proof.svg" alt="Whole-Suite Quota Consumption and Wall-Clock Time Savings Comparing Apprentice r2.0.0 Against Stock Agent" width="100%" />
</p>

| Whole-Suite Surface (vs. Stock Agent) | Pass / Drops | Quota / USD (`0-GPU` / `GPU`) | Wall-Clock Time (`0-GPU` / `GPU`) | Proof |
| :--- | :---: | :--- | :--- | :--- |
| **Paid Cloud · `GPT-6 Astra` (Real USD)** | `100%` / `0` | **`-41.5%`** (`0-GPU`) · **`-39.6%`** (`GPU`) | **`-7.9%`** / **`-11.9%`** `p50` | [`GOLDEN-V2`](https://github.com/Alchemical-3D/Alchemical-Benchmarks/tree/main/packs/golden_v2) |
| **Paid Cloud · `GPT-5.6 Luna` (`N=3` USD)** | `100%` / `0` | **`-26.4%`** (`0-GPU`) · **`-36.1%`** (`GPU`) | **`-11.2%`** / **`-11.2%`** `p50` | [`GOLDEN-V2`](https://github.com/Alchemical-3D/Alchemical-Benchmarks/tree/main/packs/golden_v2) |
| **Paid Cloud · `Gemini 4 Neon` (Quota)** | `100%` / `0` | **`-15.6%`** (`0-GPU`) · **`-14.8%`** (`GPU`) | **`-12.5%`** / **`-32.6%`** `p50` | [`GOLDEN-V2`](https://github.com/Alchemical-3D/Alchemical-Benchmarks/tree/main/packs/golden_v2) |
| **Local Model E2E (`pi_e2e`, `$0` Local)** | `100%` / `0` | **`-51.6%`** (`0-GPU`) · **`-52.6%`** (`GPU`) · **`-46.5%`** (`Full`) | **`-28.7%`** / **`-31.7%`** / **`-20.1%`** Total (Peak Ctx **`-71.3%` to `-74.1%`**) | [`packs/pi_e2e`](https://github.com/Alchemical-3D/Alchemical-Benchmarks/tree/main/packs/pi_e2e) |

Savings scale with workload shape. Noisy logs, test runs, and multi-file sweeps compress hard, whereas tiny clean files (`<4 KB`) stay near parity because Apprentice intentionally steps aside instead of risking extra turns. See [Benchmarks & Savings Explained](docs/Benchmarks_and_Savings_Explained.md) for the full multi-model breakdown and reproduction commands.

---

## Development Roadmap (`r2.1.0` Next Up)

Development proceeds in a strict working order where every new capability must prove whole-suite quota and wall-clock gains before shipping:

| Milestone | Status | Working Focus |
| :--- | :---: | :--- |
| **[`r2.0.0`](CHANGELOG.md)** | **Shipped** | Clean-sheet `0-GPU` core (`2,198` LOC), Pi-first `Lens + Scalpel`, fail-closed safety, and conservative single-flight GPU hook. |
| **[`r2.1.0`](ROADMAP.md#r210-gpu-s--m--l-capabilities-expansion-next-up)** | **Next Up** | **Expand `GPU-S / M / L` capabilities** for `50 KB+` multi-file codebases, wide diffs, and unstructured build outputs with portable VRAM/slot scaling. |
| **[`r2.2.0`](ROADMAP.md#r220-multi-harness--distribution-polish-planned)** | **Planned** | Cross-harness installer parity (`pi`, `antigravity`, `cursor`, `generic`), zero-Turn-1 hints for lighter primary models, Cross-OS CI, and PyPI / MCP Registry sync. |
| **[`r2.3.0+`](ROADMAP.md#r230-payback-gated-heavy-lift-extensions-exploration)** | **Exploration** | GPU-assisted diff critique, turn-boundary non-blocking async fan-out (`GPU-M / L`), and deeper Homunculus co-residency (payback-gated). |

Read the complete milestone specs and release gates in [`ROADMAP.md`](ROADMAP.md).

---

## Documentation Map

| Guide | What You'll Find |
| :--- | :--- |
| **[Roadmap (`ROADMAP.md`)](ROADMAP.md)** | Working order of development starting with `r2.1.0` (`GPU-S / M / L` expansion), release gates, and staged milestone scope. |
| **[Quick-Start & Setup](docs/Quick_Start_and_Setup_Guide.md)** | Pi-first `r2.0.0` install, MCP `stdio` client setup, headless CLI usage, environment switches, and optional local sidecar wiring. |
| **[Benchmarks & Savings](docs/Benchmarks_and_Savings_Explained.md)** | Whole-suite `WTok5x` quota and wall-clock proof across Paid Cloud and `$0` Local suites, trade-offs, and reproduction steps. |
| **[Commands & Reference](docs/Commands_and_Reference_Guide.md)** | All `3` MCP tools, `1` Pi custom tool, `python3 -B -m apprentice` CLI entrypoints, installer flags, and environment variables. |
| **[FAQ](docs/FAQ.md)** | Direct answers on `0-GPU` vs. local GPU in `r2.0.0`, `r2.1.0` `GPU-S / M / L`, v1 migration, privacy, and Homunculus pairing. |
| **[Upgrade Guide](APPRENTICE_UPDATE.md)** | Safe inspection, tag upgrades, `.apprentice-managed.json` ownership checks, v1 migration notes, and rollback steps. |
| **[Architecture](ARCHITECTURE.md)** | `"Lens + Scalpel"` architecture diagram, CI ratchets, full module map, GPU breakeven economics, and safety boundaries. |
| **[Changelog](CHANGELOG.md)** | Release history and structured Upgrade Impact tables (`r2.0.0` clean-sheet cutover and `r1.4.2` bridge). |

---

## License

Licensed under the [Apache License 2.0](LICENSE), built by **[Alchemical-3D](https://github.com/Alchemical-3D)**.

<!-- mcp-name: io.github.Alchemical-3D/apprentice -->
