# 🗺️ Apprentice v2 Development Roadmap

**Staged Working Order Governed by `Portability > Efficiency > Speed` and Whole-Suite Quota & Wall-Clock Proof**

<p align="center">
  <img src="docs/images/diagram_roadmap_v2.svg" alt="Apprentice v2 Staged Development Roadmap from r2.0.0 through r2.3.0+" width="100%" />
</p>

Apprentice `r2.0.0` rebuilt the entire system from the ground up so the deterministic `0-GPU` foundation stays fast, lean, and predictable (`2,198` production LOC vs. `19,702` in `v1`). This roadmap defines the exact working order for expanding Apprentice from that clean foundation without letting complexity bloat or latency regressions creep back in.

> [!IMPORTANT]
> **Governing Release Law (Applies to Every Milestone)**
>
> Every feature in this roadmap must clear three hard gates before merging into `main`. First, it must stay pure Python `3.10+` stdlib with zero third-party pip packages, zero outbound telemetry, and loopback-only (`127.0.0.1`) local networking. Second, it must prove net whole-suite quota (`WTok5x`) and wall-clock improvements across SHA-256 sealed suites in [Alchemical-Benchmarks](https://github.com/Alchemical-3D/Alchemical-Benchmarks) without causing grounding drops or Do-No-Harm slides on small clean files. Third, any complexity ceiling change in `scripts/check_metrics_drift.py` requires measured whole-suite payback rather than speculative scaffolding.

---

## Working Order Overview

| Stage | Milestone | Status | Primary End-User Goal |
| :---: | :--- | :---: | :--- |
| **0** | **`r2.0.0`** | **Shipped** | Rock-solid deterministic `0-GPU` speed and quota compression on small and medium payloads (`-41.5%` cloud USD, `-51.6%` local quota, `-28.7%` faster local wall time). |
| **1** | **`r2.1.0`** | **Next Up** | Expand **`GPU-S / M / L`** capabilities to compress `50 KB+` multi-file codebases, wide diffs, and unstructured outputs where CPU sieving hits its ceiling. |
| **2** | **`r2.2.0`** | **Planned** | Bring non-Pi harnesses (`Antigravity`, `Cursor`, `Generic`), cross-OS installers, lighter primary models, and registry packaging up to full Tier-1 polish. |
| **3** | **`r2.3.0+`** | **Exploration** | Evaluate deeper `GPU-M / L` workflows (GPU-assisted diff critique, turn-boundary async fan-out, and expanded Homunculus co-residency) strictly on empirical ROI. |

---

## `r2.0.0`: Clean-Sheet `0-GPU` Foundation *(Shipped)*

`r2.0.0` established the `"Lens + Scalpel"` architecture and proved that a lean pure-stdlib core can cut both quota consumption and wall-clock wait time at `100.0%` accuracy with zero extra re-read churn.

- **Shipped Core:** Single authoritative router (`apprentice/core/router.py`), `<10 ms` deterministic log/test/dependency sieve (`sieve.py`), AST and structural extractor (`extract.py`), immutable containment and redaction floor (`safety.py`), `1` custom Pi tool (`105` est Turn-1 tokens), and `1:1` MCP `stdio` and CLI adapters.
- **Early Optional GPU Hook:** `apprentice/core/gpu.py` includes a single-flight local OpenAI-compatible sidecar client with `0.15s` health checks and CPU `#L` citation verification, held behind conservative breakeven floors (`3,200` tokens local, `4,500` tokens cloud) so short tasks never stall waiting on local inference.
- **Verified Baseline:** `-41.5%` real USD on `GPT-6 Astra` (`-7.9%` `p50`), `-26.4%` to `-36.1%` on `GPT-5.6 Luna` (`-11.2%` `p50`), `-15.6%` quota on `Gemini 4 Neon` (`-12.5%` to `-32.6%` `p50`), and `-51.6%` cumulative quota with `-28.7%` faster total wall time and `-71.3%` lower peak context on `$0` local `pi_e2e` (`100%` pass, `0` grounding drops).

---

## `r2.1.0`: `GPU-S / M / L` Capabilities Expansion *(Next Up)*

Deterministic CPU sieving works great on structured repetition, noisy tests, and dependency floods, but it cannot semantically compress `50 KB+` multi-file codebases, wide pull-request diffs, or long unstructured build logs. **`r2.1.0`** expands Apprentice's local GPU engine cleanly into three portable hardware tiers so owners of local GPUs unlock real quota and speed gains on heavy workloads without slowing down small or medium tasks.

### Target Tier Architecture (`GPU-S / M / L`)

| Tier | Hardware Class | Target Role & Concurrency | Guardrail Behavior |
| :--- | :--- | :--- | :--- |
| **`GPU-S`** | Compact local GPU (`8 GB` VRAM class, `4B–9B` Q4 or `<= 12K` context) | Single-slot (`1` slot), prefilter-first compression on large targeted multi-file bundles and unstructured log slices | Drops cleanly to `0-GPU` if payload exceeds safe chunk or ETA bounds (`0` wasted turns) |
| **`GPU-M`** | Workhorse local GPU (`12–24 GB` VRAM class, `12B–26B` models) | Heavy multi-file synthesis, wide multi-file git diffs, and multi-slot (`<= 2` slots) fan-out when KV headroom supports it | Enforces compression-ratio output ceilings so sidecar answers always beat raw passthrough |
| **`GPU-L`** | Powerhouse local GPU (`24–32+ GB` VRAM class, `27B–35B+` models at `49K–65K+` ctx) | Deep repository sweeps (`50 KB+` bundles), wide cross-module diffs, and higher parallel throughput (`<= 3` slots) | Serializes prefill-heavy bursts automatically when unified KV attention knees approach |
| **`degraded_offload`** | Any model spilling weights into host RAM | Automatic safety fallback to deterministic `0-GPU` fast-path | Detects low VRAM residency or slow decode/prefill throughput before stalling the user |

### Planned `r2.1.0` Deliverables
1. **Portable Live Tier Classification:** Detect `GPU-S`, `GPU-M`, `GPU-L`, and `degraded_offload` directly from live local OpenAI-compatible backend metadata (`llama.cpp`, LM Studio, Ollama) and observed throughput without hardcoded vendor or model lookup tables.
2. **Heavy-Lift Compression Engine (`50 KB+` Payloads):** Tune chunk repacking, AST prefiltering, and round-robin excerpt hydration specifically for large multi-file codebases, wide multi-file diffs, and unstructured build/diagnostic streams.
3. **Compression-Ratio Output Ceilings:** Tie sidecar output limits to input token size and observed model speed so medium editable files stay on instant `0-GPU` passthrough while deep repo audits retain full synthesis headroom and `100%` disk-verified `#L` spans.
4. **`GOLDEN-V2.1` Heavy-Lift Benchmark Gate:** Expand [Alchemical-Benchmarks](https://github.com/Alchemical-3D/Alchemical-Benchmarks) with dedicated `50 KB+` code, wide-diff, and unstructured-output fixtures and prove `GPU-S / M / L` beats both stock Pi and `0-GPU` on whole-suite quota and wall-clock time before cutting the `r2.1.0` tag.

---

## `r2.2.0`: Multi-Harness & Distribution Polish *(Planned)*

Once `GPU-S / M / L` is proven on the Pi-first harness, **`r2.2.0`** brings the rest of the agent ecosystem, installer ergonomics, and automated publishing pipelines to full parity with [Homunculus](https://github.com/Alchemical-3D/Homunculus).

- **Cross-Harness Installer Parity:** Expand `scripts/install.py` with `--client` (`pi`, `antigravity`, `cursor`, `generic`), `--inspect`, `--upgrade`, and `--sync-installed` alongside thin `install.sh` and `install.ps1` wrappers while keeping the fail-closed `.apprentice-managed.json` ownership guard intact.
- **Lighter Primary Model Discovery:** Overnight `r2.0.0` cross-model benchmarks showed that very small or older lightweight models capture strong passive log-sieve gains (`-57.3%` to `-73.6%` on bulk logs) while sometimes skipping optional `apprentice_read` calls under a minimal Turn-1 schema. `r2.2.0` tests zero-Turn-1 sequential-read hints so lighter models adopt multi-file batching cleanly without growing Turn-1 overhead past the `120`-token ratchet.
- **Cross-OS CI & Registry Automation:** Expand GitHub Actions from Linux-only Python `3.10–3.12` to a full Cross-OS matrix (`Linux`, `macOS`, `Windows`) and align automated PyPI (`apprentice-mcp`) and Official MCP Registry (`server.json` + OIDC Trusted Publishing) release workflows.

---

## `r2.3.0+`: Payback-Gated Heavy-Lift Extensions *(Exploration)*

Items in this stage are candidate tracks only. Each track enters development only after `r2.1.0` and `r2.2.0` land cleanly and only if sandboxed benchmarks demonstrate unmistakable whole-suite quota and wall-clock wins:

- **GPU-Assisted Diff Critique (`apprentice review`):** Layer optional `GPU-M / L` semantic diff review on top of the current deterministic `0-GPU` syntax and secret checks for multi-file pull requests.
- **Turn-Boundary Non-Blocking Async Fan-Out:** Re-introduce lightweight non-blocking background jobs for long `GPU-M / L` sweeps only if they preserve `0` extra primary turns and stay within tight code-simplicity bounds.
- **Deeper Homunculus Co-Residency Scheduling:** Coordinate KV and CPU/GPU slot scheduling even more tightly when running Apprentice alongside Homunculus's `0 VRAM` CPU Nomic embeddings and `bwrap+cow` sandboxes.

---

## Tracking Progress & Contributing Feedback

Feature priorities adjust based on real-world bench telemetry and issue reports. If you hit a heavy workload where `r2.0.0` leaves quota or wall-clock time on the table, open an issue on [Alchemical-3D/Apprentice Issues](https://github.com/Alchemical-3D/Apprentice/issues) with sanitized payload sizes and `python3 -B -m apprentice status --json` output.
