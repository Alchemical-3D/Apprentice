<div align="center">

# 🧩 Modularity & Customization Guide

**Five Clean Dials to Bend Apprentice Around Your Machine, Your Models, Your Privacy Rules, and Your Custom Checks**

[**🏠 Main Landing Page**](../README.md) &nbsp;•&nbsp; [**🚀 Quick-Start Guide**](Quick_Start_and_Setup_Guide.md) &nbsp;•&nbsp; [**📊 Quota & Speed Charts**](Benchmarks_and_Savings_Explained.md) &nbsp;•&nbsp; [**💻 CLI & Headless**](CLI_and_Headless_Automation_Guide.md) &nbsp;•&nbsp; [**❓ FAQ**](FAQ.md) &nbsp;•&nbsp; [**🧭 Tier Matrix**](../TIER_CAPABILITY_MATRIX.md)

</div>

---

## 1. Zero Config Required — Tune Only What You Want

Out of the box, Apprentice requires **zero config files**. It detects your editor, activates instant **`0-GPU`** tools on Turn 1, and auto-calibrates any local GPU server it finds on loopback.

Whenever you *do* want tighter control over a specific laptop, workstation, or repo, tweak only the dials below—each one works independently without breaking anything else.

---

## 2. Dial 1 — Choose When Your Local GPU Runs (`auto` / `ask` / `off`)

Set `APPRENTICE_GPU_GATE` (or `"gpu_gate"` inside `.apprentice.json`) to match how you use your machine:

| Mode | Everyday Behavior | Best For |
| :--- | :--- | :--- |
| **`auto`** *(Default)* | `0-GPU` always on. Local GPU activates on **Deep / Frontier** cloud tiers and steps back to `0-GPU` on **Fast Everyday** tiers. | Desktop workstations (and plugged-in laptops) switching cloud models often. |
| **`ask`** | `0-GPU` always on. Waits for your explicit OK before running local GPU calls. | Shared workstations, mobile power budgets, or manual per-session approval. |
| **`off`** | Strict CPU-only `0-GPU` lock—never probes or touches a local GPU. | CPU-only workstations or laptops running on battery power. |

**Mid-Chat & Power-Aware Switches (No Restart Needed)**: Just tell your AI to pause GPU (`0gpu`)—ideal when unplugging a laptop onto battery power, compiling, or gaming—turn it back on (`on`) once back on wall power, or disable hooks and GPU for the rest of the chat (`off`).

---

## 3. Dial 2 — Automatic Hardware Scaling (`0-GPU` to `Tier L`)

Apprentice never hardcodes a graphics-card brand table. It reads your loaded model's size, context window, VRAM residency (`>= 85%`), and real calibrated speed, then assigns one of four isolated profiles:

- **`0-GPU` (Any CPU)**: Pure Python `3.10+` extracts, outlines, log cleanup, syntax/secret checks, and short test receipts.
- **`Tier S` (`~8 GB` VRAM, `1` slot)**: Compact `4B`–`8B` models for single-file reads and diff reviews (`<= 80` lines / `<= 8 KB`), falling back cleanly to `0-GPU` on oversized tasks.
- **`Tier M` (`12`–`24 GB` VRAM, `<= 2` parallel slots on `1` GPU)**: Daily `12B`–`26B` workhorse unlocking parallel 2-slot reads on a single GPU, full PR reviews, and `30`–`80` line local file drafting.
- **`Tier L` (`24+ GB` VRAM, `2`–`3` slots)**: Powerhouse `30B+` (`>= 49K` ctx) models unlocking asynchronous exclusive deep thinking (`deep=True` on reads & reviews), wide `<= 12`-file GPU diff reviews, `<= 130`-line brand-new drafts, and up to `3`-slot concurrency.

Need a manual override on a custom setup? Set `APPRENTICE_TIER` (`S`/`M`/`L`), `APPRENTICE_CTX`, or `APPRENTICE_SLOTS` (`1`–`4`). See exact cutoffs in [TIER_CAPABILITY_MATRIX.md](../TIER_CAPABILITY_MATRIX.md).

---

## 4. Dial 3 — Project Preferences (`.apprentice.json`)

Drop an optional `.apprentice.json` in any project root (or set matching environment variables) to customize how Apprentice behaves inside that repo:

```json
{
  "gpu_gate": "auto",
  "model_allowlist": ["gemma-4-26b", "gemma-4-e4b"],
  "model_denylist": ["gpt-oss-20b"],
  "forbidden_segments": ["client_secrets", "private_exports"]
}
```

| Key / Env Var | What It Controls |
| :--- | :--- |
| `gpu_gate` / `APPRENTICE_GPU_GATE` | Sets `auto`, `ask`, or `off` (unrecognized values fail closed safely to `ask`). |
| `model_allowlist` / `APPRENTICE_MODEL_ALLOWLIST` | Restricts Apprentice to local models you trust, ignoring experimental models loaded in your local server. |
| `model_denylist` / `APPRENTICE_MODEL_DENYLIST` | Blocks specific slow or forced-thinking models from being selected. |
| `forbidden_segments` / `APPRENTICE_FORBIDDEN_SEGMENTS` | Blocks extra private paths on top of `.env*`, private-key, and CAD firewalls. |
| `APPRENTICE_API_URL` / `_BACKEND` / `_MODEL` | Pins a specific local loopback server (`lmstudio`, `ollama`, `llamacpp`, `openai_compat`) or model ID. |
| `APPRENTICE_DEGRADED_TG_FLOOR` / `_PP_FLOOR` | Optional speed-floor overrides (defaults `25.0` / `400.0` tok/s) for older 100%-VRAM GPUs that sit below default floors. |
| `APPRENTICE_ALLOW_PATHS` | Explicitly permits reading an extra local folder outside the active repo. |
| `APPRENTICE_CACHE_DIR` | Changes where local calibration cache and session state live (default: `~/.cache/apprentice`). |

---

## 5. Dial 4 — Private Custom Validators (`validators.json`)

Plug in your own linters, link checkers, or project checks so Apprentice runs them locally and returns compact pass/fail summaries without flooding cloud chat.

> [!IMPORTANT]
> **Security First: User-Owned Config Only (chmod permission `0600`)**
>
> Custom validators load **strictly** from your personal `~/.config/apprentice/validators.json` (owner-only chmod permission (`0600`))—**never** from a repository's `.apprentice.json`—so cloning an untrusted GitHub repo can never inject arbitrary shell commands.

```json
{
  "validators": {
    "doc_links": {
      "cmd": ["python3", "scripts/check_docs.py"],
      "timeout_s": 30
    }
  }
}
```

Trigger anytime via `apprentice_review(focus="validators:doc_links")`.

---

## 6. Dial 5 — Wire Budgets & Server Lifecycle Hooks

- **Dynamic Wire Budget Override (`APPRENTICE_WIRE_CAP_BYTES`)**: Apprentice automatically scales wire caps between `12 KB` and `24 KB` (`4,096–65,536 B` override range) so single-file and multi-file replies stay compact without truncating grounded findings. In Pi, background results coalesce under a `24 KB` (`24,576 B`) water-fill budget with owner-only `0600` spill files when payloads overflow.
- **Automatic High-Context Local Fast Paths (Pi, Zero Config)**: When Pi runs against a local loopback primary model with `>= 128K` context, Apprentice automatically widens bounded slices (`48 KB`), bash passthrough (`24 KB`), and explicit small-file batches (`<= 16 KB`) while leaving unsliced reads and cloud `4 KB` floors strictly untouched.
- **Opt-In Lifecycle Commands (`APPRENTICE_CMD_START` / `_LOAD` / `_UNLOAD` / `_STOP`)**: Wire allowlisted commands so Apprentice can help load or unload your local model server on request, strictly guarded behind `user_confirmed=True` and running-job locks so active work is never killed mid-flight.

---

## 7. Pairing With Homunculus (100% Optional)

Apprentice runs **100% standalone**, and pairs cleanly with **[🧬 Homunculus](https://github.com/Alchemical-3D/Homunculus)** if you want both halves of the Alchemical-3D AI stack:

| Tool | What It Owns |
| :--- | :--- |
| **[⚙️ Apprentice](../README.md)** | **Quota & Local Muscle**: Shrinks huge files/diffs, distills tests, reviews PRs locally, and drafts routine starter files. |
| **[🧬 Homunculus](https://github.com/Alchemical-3D/Homunculus)** | **Memory & Engineering Rigor**: Manages project memory, session handoffs, brainstorm Quarantine, claim checks, and diagrams. |

***
*Documentation prepared with AI editorial assistance • Engineered & maintained by [Alchemical-3D](https://github.com/Alchemical-3D).*
