<div align="center">

# ⚙️ Apprentice

**Stretch Cloud AI Quota & Cut Context Bloat: Instant Zero-GPU Filtering + Optional Local GPU Split-Compute**

[![Release](https://img.shields.io/badge/Release-r1.4.2-FF3985?style=for-the-badge)](https://github.com/Alchemical-3D/Apprentice/releases/tag/r1.4.2)
[![Pi-First](https://img.shields.io/badge/Harness-Pi--First-4DA3FF?style=for-the-badge)](docs/Quick_Start_and_Setup_Guide.md)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B%20Stdlib%20Only-2ECC71?style=for-the-badge)](ARCHITECTURE.md)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache--2.0-F2C258?style=for-the-badge)](LICENSE)

<img src="docs/images/apprentice_hero_card.svg" alt="Apprentice r1.4.2 — Stretch Cloud AI Quota &amp; Cut Context Bloat" width="100%" />

</div>

> [!NOTE]
> **Pi-First Harness Support (`r1.4.2`):** Official native harness support in `r1.4.2` is **Pi-First** (`clients/pi/`), with additional official harness packages planned for `r1.5.0`+. Until those land, the core Python engine (`apprentice/`), `stdio` MCP server, and installer remain harness-agnostic, so you can use this repo as a foundation and ask your own AI to wire or port it for your client.

---

## What Apprentice Does

Coding agents burn cloud quota by re-sending raw files, sprawling logs, and routine boilerplate on every turn. **Apprentice** (`r1.4.2`, pure Python `3.10+` stdlib, zero telemetry) filters and offloads that grunt work locally:

1. **Cut Context Bloat With Zero GPU (`0-GPU` Tier)**
   Deterministic AST outlines, targeted extraction, and noisy bash/test log sieving (`bash_sieve`) cut whole-suite cloud spend and quota immediately on CPU, often faster than stock Pi.

2. **Offload Heavy Reads, Reviews & Drafting to a Local GPU (`Tier S / M / L`)**
   Auto-connects to local OpenAI-compatible servers (`llama.cpp`, LM Studio, Ollama) for grounded multi-file Q&A (`apprentice_read`), compound `gpu+tests+validators` diff reviews (`apprentice_review`), and bounded drafting (`apprentice_draft`) with startup calibration waiting, VRAM guards, request cancellation, and tiny-file verbatim protection.

3. **Native Pi Extension & Background Split-Compute (`clients/pi/`)**
   Direct Pi ExtensionAPI integration with an isolated `~/.cache/apprentice-pi` runtime, zero-token status telemetry, non-blocking turn-end delivery for background results, and wider local fast paths when paired with high-context (`>= 128K`) local models while keeping cloud `4 KB` floors intact.

4. **Fail-Closed Grounding & Zero-Dependency Portability**
   Pure Python `3.10+` stdlib, zero `pip` deps, zero phone-home, loopback-only (`127.0.0.1`), and line-anchored outputs backed by the sealed `BASE-V1` floor (`100.0%` VRF, `0` leaks).

---

## 3-Command Quick Install (`r1.4.2` — Pi-First)

```bash
# 1. Clone the official r1.4.2 release
git clone --branch r1.4.2 --depth 1 https://github.com/Alchemical-3D/Apprentice.git ~/Apprentice

# 2. Install the native Pi extension
bash ~/Apprentice/install.sh --client pi

# 3. Verify installation health (0-GPU fast-path + optional local GPU probe)
python3 -B -m apprentice status --check
```

- **Zero pip dependencies:** Runs strictly on Python `3.10+` stdlib with zero virtualenvs.
- **Isolated Pi cache & runtime:** Keeps Pi state isolated under `~/.cache/apprentice-pi`.
- **Zero phone-home:** Strictly local (`127.0.0.1` loopback only) with no external network calls.

See the [Quick-Start & Setup Guide](docs/Quick_Start_and_Setup_Guide.md) for Windows PowerShell, local GPU setup, and other MCP clients.

---

## Cumulative Efficiency Proof

Benchmarked independently in **[Alchemical-Benchmarks](https://github.com/Alchemical-3D/Alchemical-Benchmarks)** using strictly matched whole-suite cumulative totals (paid cloud and `$0` local split-compute separated, with zero micro-slices):

| Benchmark Surface | Whole-Suite Cumulative TOTAL | Proof |
| :--- | :--- | :--- |
| **Paid Cloud · GPT-6 Astra (Real USD)** | **`-36.0%`** (`0-GPU`) · **`-38.3%`** (`GPU`) · **`-33.0%`** (`Full`) · Peak Context **`-41.8%`** | [`packs/pi_e2e`](https://github.com/Alchemical-3D/Alchemical-Benchmarks/tree/main/packs/pi_e2e) |
| **Paid Cloud · Gemini Neon (Total Quota)** | **`-32.2%`** (`0-GPU`) · **`-27.8%`** (`GPU`) · **`-27.6%`** (`Full`) · Peak Context **`-64.1%`** | [`packs/pi_e2e`](https://github.com/Alchemical-3D/Alchemical-Benchmarks/tree/main/packs/pi_e2e) |
| **Local Model · Split-Compute (`$0` Local)** | **`-43.8%`** (`0-GPU`) · **`-37.8%`** (`GPU`) · **`-37.2%`** (`Full`) · Peak Context **`-61.5%`** | [`packs/pi_e2e`](https://github.com/Alchemical-3D/Alchemical-Benchmarks/tree/main/packs/pi_e2e) |
| **Pi E2E Reliability & Co-Residency** | **`170/170`** valid trials PASS (**`100.0%`**, **`0`** `PRIN-09` drift) | [`packs/pi_e2e`](https://github.com/Alchemical-3D/Alchemical-Benchmarks/tree/main/packs/pi_e2e) · [`packs/co_residency`](https://github.com/Alchemical-3D/Alchemical-Benchmarks/tree/main/packs/co_residency) |
| **Local Sealed Floor (`BASE-V1` / `STRESS-V1`)** | **`15/15`** PASS (**`100.0%`** VRF, **`0`** leaks) · **`84.3 / 100`** headroom · **`42.4%`** wire shrinkage | [`packs/apprentice_local`](https://github.com/Alchemical-3D/Alchemical-Benchmarks/tree/main/packs/apprentice_local) |

Verified locally (`496/496` offline unit tests PASS via `python3 -B -m unittest discover -s tests`).

---

## Documentation Map

| Guide | What You'll Find |
| :--- | :--- |
| **[Quick-Start & Setup](docs/Quick_Start_and_Setup_Guide.md)** | Pi-first `r1.4.2` install, Windows PowerShell, local GPU setup, and other MCP clients. |
| **[Local GPU Tuning](docs/Local_GPU_Tuning_Guide.md)** | VRAM/RAM tier flags (`Tier S / M / L`), multi-GPU pinning, tuning tracks, and diagnostics. |
| **[Benchmarks & Savings](docs/Benchmarks_and_Savings_Explained.md)** | Whole-suite `pi_e2e` and `apprentice_local` totals, cloud vs. local methodology, and charts. |
| **[CLI & Headless Automation](docs/CLI_and_Headless_Automation_Guide.md)** | `python3 -B -m apprentice` subcommands, exit codes, `batch`, and `digest` for CI/scripts. |
| **[Modularity & Customization](docs/Modularity_and_Customization_Guide.md)** | Env toggles, custom validators (`validators.json`), wire budgets, and `.apprentice.json`. |
| **[Tier Capability Matrix](TIER_CAPABILITY_MATRIX.md)** | Exact capability boundaries across `0-GPU`, `Tier S`, `Tier M`, and `Tier L`. |
| **[FAQ](docs/FAQ.md)** | Direct answers on `0-GPU` vs. local GPU, Pi isolation, security, and troubleshooting. |
| **[Upgrade Guide](APPRENTICE_UPDATE.md)** | Safe inspection, release upgrade, and client re-sync (`scripts/install.py --sync-installed`). |
| **[Architecture](ARCHITECTURE.md)** | Acyclic 8-layer Python core, Pi ExtensionAPI bridge, MCP stdio transport, and safety bounds. |
| **[Changelog](CHANGELOG.md)** | Release history and structured upgrade impact tables (`r1.4.2` and earlier). |

---

## License

Licensed under the [Apache License 2.0](LICENSE), built by **[Alchemical-3D](https://github.com/Alchemical-3D)**.

<!-- mcp-name: io.github.Alchemical-3D/apprentice -->
