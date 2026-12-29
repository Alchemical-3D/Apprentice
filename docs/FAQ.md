# ❓ Apprentice FAQ (`r2.0.0`)

**Direct Answers on `0-GPU`, Optional Local GPU, `r2.1.0` `GPU-S / M / L`, v1 Migration, Privacy & Homunculus**

---

## 1. General & Architecture

### Q1.1: What does Apprentice do in one sentence?
Apprentice cuts coding-agent quota spend and wall-clock latency by sieving noisy logs, verbose tests, and multi-file sweeps locally on pure Python `3.10+` stdlib while leaving clean files untouched for exact edits.

### Q1.2: Do I need a local GPU, Docker, or `pip install`?
No. `r2.0.0` is built around deterministic **`0-GPU`** performance with zero third-party pip packages, zero virtualenvs, and zero VRAM requirements. On `GPT-6 Astra` (`GOLDEN-V2-DEV`), `0-GPU` alone cut real billed USD by **`-41.5%`** while speeding up median wall-clock time by **`-7.9%`**.

### Q1.3: Why did Apprentice rebuild around a lean `2,198` LOC core for `r2.0.0`?
Large multi-tool wrappers add heavy Turn-1 prompt tax and competing routing heuristics that slow down routine coding turns. Rebuilding around one authoritative router (`decide_and_execute`), `1` custom Pi tool (`105` est Turn-1 tokens), and strict CI complexity ratchets (`2,198` LOC vs. `19,702` in `v1`) cuts both quota spend and wall-clock time at the same time.

### Q1.4: Why does Apprentice leave small clean files alone?
Output and reasoning tokens cost roughly `5x` more than cached input reads. Trimming a small clean file saves almost nothing on input, yet triggers expensive follow-up reads whenever an agent needs exact surrounding lines for an edit. Stepping aside on `<4 KB` clean files and keeping exhaustive documentation audits (`<= 52 KB`) lossless prevents follow-up churn.

---

## 2. Local GPU & `r2.1.0` Roadmap

### Q2.1: Does `r2.0.0` support a local GPU sidecar today?
Yes, as an early optional heavy-lift capability. `apprentice/core/gpu.py` probes local OpenAI-compatible servers (`llama.cpp`, LM Studio, Ollama on `127.0.0.1`) with a `0.15s` timeout, single-flight semaphore, and CPU disk verification of every `#L` citation. Because `r2.0.0` prioritizes `0-GPU` speed, the breakeven gate stays deliberately conservative (`3,200` tokens local, `4,500` tokens cloud), and offline servers add zero latency penalty.

### Q2.2: What is coming in `r2.1.0` (`GPU-S / M / L`)?
**`r2.1.0`** is the next milestone in [`ROADMAP.md`](../ROADMAP.md). It expands portable **`GPU-S`**, **`GPU-M`**, and **`GPU-L`** tier classification, `degraded_offload` protection against VRAM spills, compression-ratio output caps, and heavy-lift synthesis tuned for `50 KB+` codebases, wide multi-file diffs, and unstructured build outputs (see [`ROADMAP.md`](../ROADMAP.md) for target VRAM classes).

---

## 3. Migration, Security & Homunculus

### Q3.1: How do I upgrade from Apprentice `r1.4.2` (`v1`) to `r2.0.0`?
Check out the `r2.0.0` tag, preview ownership with `python3 -B scripts/install.py --mode copy --dry-run`, and re-sync your Pi extension (`python3 -B scripts/install.py --mode copy`). Legacy `v1` hook scripts stay harmless no-ops during migration, and the complete step-by-step flow lives in [`APPRENTICE_UPDATE.md`](../APPRENTICE_UPDATE.md).

### Q3.2: Does Apprentice ever read secrets or phone home?
No. Apprentice makes zero external network calls and restricts default sidecar probes to `127.0.0.1`. Its fail-closed containment guard (`apprentice/core/safety.py`) blocks path traversal escapes, null bytes, `.env*` files, SSH keys, `*.pem`, `*.key`, and OAuth credentials before disk reads, while redacting inline tokens across reads, diffs, logs, and sidecar responses.

### Q3.3: How does Apprentice pair with Homunculus?
They own separate jobs and run cleanly side-by-side. **Apprentice** owns quota efficiency, log sieving, and wall-clock speed (`Portability > Efficiency > Speed`), whereas **[Homunculus](https://github.com/Alchemical-3D/Homunculus)** owns truth verification (`VRF-<12hex>`), Copy-on-Write sandboxing (`bwrap+cow`), secret/entity auditing, and Obsidian-native project memory. Combined `Full Stack` runs verified `100.0%` pass, `0` grounding drops, `-46.5%` cumulative quota, `-73.1%` lower peak context, and `-20.1%` faster total wall time on `pi_e2e` (`0` OOM/timeout failures in `co_residency`).
