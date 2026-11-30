<div align="center">

# 🧩 Modularity & Customization Guide

**How to Bend Apprentice to Your Machine, Your Models, Your Privacy Boundaries, and Your Own Project Checks**

[**🏠 Main Landing Page**](../README.md) &nbsp;•&nbsp; [**🚀 Quick-Start Guide**](Quick_Start_and_Setup_Guide.md) &nbsp;•&nbsp; [**📊 Quota & Speed Charts**](Benchmarks_and_Savings_Explained.md) &nbsp;•&nbsp; [**❓ Layman's FAQ**](FAQ.md) &nbsp;•&nbsp; [**🧭 Tier Matrix**](../TIER_CAPABILITY_MATRIX.md)

</div>

---

## 1. The Core Idea: Tune Only What You Want

Out of the box, Apprentice requires **zero configuration files**. It detects your editor, turns instant **`0-GPU`** tools on from Turn 1, discovers any local GPU server running on loopback, and adjusts its workload limits to match your VRAM and speed.

When you *do* want to tailor Apprentice to a specific project, laptop, or workstation, everything breaks down into five clean, modular dials—so you can tweak one behavior without breaking anything else.

---

## 2. Dial 1 — Choose How & When Your Local GPU Runs (`auto` / `ask` / `off`)

Not everyone wants their GPU spinning up on every chat. You can pick the default policy that fits your daily routine via `APPRENTICE_GPU_GATE` (or `"gpu_gate"` inside `.apprentice.json`):

| Mode | How It Behaves in Everyday Use | Best For |
| :--- | :--- | :--- |
| **`auto`** *(Default)* | Instant `0-GPU` is always on. Local GPU activates automatically on **Deep / Frontier** cloud models and steps back to `0-GPU` on **Fast Everyday** cloud models. | Most users with a desktop or workstation GPU who switch cloud models often. |
| **`ask`** | Instant `0-GPU` is always on. Apprentice waits for your explicit OK before running local GPU calls. | Shared machines, laptops on battery, or users who want manual sign-off per session. |
| **`off`** | Strict CPU-only `0-GPU` lock—never probes or touches a local GPU. | Thin laptops without a dedicated GPU, or work machines with no local model server. |

### Mid-Chat Controls (No Restart Needed)
You can change course right in the middle of a conversation—just tell your AI assistant:
- *"Pause Apprentice GPU (`0gpu`)"* — Frees your GPU immediately (for gaming, compiling, or CAD rendering) while keeping all instant `0-GPU` CPU tools running.
- *"Turn Apprentice GPU back on (`on`)"* — Re-engages your local GPU and checks its live status.
- *"Disable Apprentice for this session (`off`)"* — Stops both hooks and GPU calls cleanly for the rest of the chat.

---

## 3. Dial 2 — Scale Effortlessly Across Any Hardware (`0-GPU` to `Tier L`)

Apprentice never hardcodes a list of graphics cards or forces you into one brand. When a local server is running, it checks your loaded model's size, context window, VRAM residency (`>= 85%` full-VRAM check), and live speed, then places it cleanly into one of four modular strategy profiles:

- **`0-GPU` (Any CPU)**: Pure Python `3.10+` extracts, outlines, log cleanup, syntax checks, secret scans, and compact test receipts.
- **`Tier S` (`~8 GB` VRAM, `1` slot)**: Compact `4B`–`8B` models handling single-file reading and single-file diff reviews (`<= 80` lines / `<= 8 KB` diffs), automatically falling back to `0-GPU` on huge tasks so your chat never stalls.
- **`Tier M` (`12`–`24 GB` VRAM, `<= 2` slots)**: The daily workhorse tier (`12B`–`26B` models) unlocking parallel 2-slot tasks, multi-file conceptual reads, full pull-request bug reviews, and bounded `30`–`80` line local file drafting.
- **`Tier L` (`24`–`32+ GB` VRAM, `<= 3` slots)**: Powerhouse `30B+` models with up to 3 parallel slots today (and Wave-4 deep features on the roadmap).

Want to override auto-detection on a custom setup? You can explicitly set `APPRENTICE_TIER` (`S`, `M`, or `L`), `APPRENTICE_CTX`, or `APPRENTICE_SLOTS` (`1`–`4`). For the exact code-tested cutoffs, see [TIER_CAPABILITY_MATRIX.md](../TIER_CAPABILITY_MATRIX.md).

---

## 4. Dial 3 — Project Preferences With `.apprentice.json`

Drop an optional `.apprentice.json` file in your project root (or set matching environment variables) to customize how Apprentice behaves inside that specific repository:

```json
{
  "gpu_gate": "auto",
  "model_allowlist": ["gemma-4-26b", "gemma-4-e4b"],
  "model_denylist": ["gpt-oss-20b"],
  "forbidden_segments": ["client_secrets", "private_exports"]
}
```

| Setting (`.apprentice.json` / Env Var) | What It Controls in Plain English |
| :--- | :--- |
| `gpu_gate` / `APPRENTICE_GPU_GATE` | Sets `auto`, `ask`, or `off` GPU behavior (any unrecognized value fails closed safely to `ask`). |
| `model_allowlist` / `APPRENTICE_MODEL_ALLOWLIST` | Limits Apprentice to local models you trust—so a random experimental model you loaded in LM Studio won't accidentally be used for code reviews. |
| `model_denylist` / `APPRENTICE_MODEL_DENYLIST` | Blocks specific local models (for example, forced-thinking models that waste tokens or stall). |
| `forbidden_segments` / `APPRENTICE_FORBIDDEN_SEGMENTS` | Adds extra private folder or filename segments that Apprentice will strictly refuse to read, on top of its built-in `.env*`, private-key, and CAD firewalls. |
| `APPRENTICE_API_URL` / `_BACKEND` / `_MODEL` | Pins a specific local loopback server (`lmstudio`, `ollama`, `llamacpp`, or `openai_compat`) or model ID. *(Loopback only—non-loopback URLs are rejected.)* |
| `APPRENTICE_ALLOW_PATHS` | Explicitly permits read access to an extra local directory outside the active repo (for example, a shared local docs folder). |
| `APPRENTICE_CACHE_DIR` | Changes where Apprentice stores its local calibration cache and session state (default: `~/.cache/apprentice`). |

---

## 5. Dial 4 — Plug In Your Own Private Validators (`validators.json`)

Every team and maker has favorite project-specific checks—a markdown link checker, a custom linter, a formatting script, or a domain validator. Apprentice lets your AI run those locally and return compact pass/fail summaries without uploading raw output to the cloud.

> [!IMPORTANT]
> **Security First: User-Owned Config Only (chmod permission `0600`)**
> Custom validators are loaded **strictly** from your personal config file at `~/.config/apprentice/validators.json` (with owner-only chmod permission (`0600`))—**never** from a repository's `.apprentice.json`. That way, cloning an untrusted GitHub repository can never inject arbitrary shell commands into your AI workflow.

Create `~/.config/apprentice/validators.json` (`chmod 600 ~/.config/apprentice/validators.json` on Linux/macOS):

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

Once registered, your assistant can trigger it via `apprentice_review(focus="validators:doc_links")` and receive a clean, compact result.

---

## 6. Dial 5 — Instant Feature Rollback & Optional Lifecycle Hooks

- **Instant Feature-Wave Rollback (`APPRENTICE_WAVE_OVERRIDE`)**: Apprentice rolls out capabilities in clean, sealed waves (`Wave 0` pure `0-GPU`, `Wave 1` 1-file GPU reads, `Wave 2` async jobs & 1-file critic, `Wave 3A` multi-slot reads & multi-file critic, `Wave 3B` active bounded drafting). If you ever want a simpler footprint for troubleshooting, set `APPRENTICE_WAVE_OVERRIDE=0`, `1`, `2`, or `3A` to step back cleanly without reinstalling.
- **Opt-In Local Server Lifecycle Commands (`APPRENTICE_CMD_START` / `_LOAD` / `_UNLOAD` / `_STOP`)**: Power users can wire up allowlisted local commands so Apprentice can help load or unload a local model server on request—strictly guarded behind `user_confirmed=True`, exclusive lock safety, and running-job protection so an active job is never killed mid-flight.

---

## 7. Pairing Apprentice With Homunculus (100% Optional)

Apprentice runs **100% standalone**, it was built by the same Alchemical-3D team behind **[🧬 Homunculus](https://github.com/Alchemical-3D/Homunculus)** though, and the two snap together cleanly if you want the full workshop stack:

| Tool | What It Owns |
| :--- | :--- |
| **[⚙️ Apprentice](../README.md)** | **Quota Protection & Local Muscle**: Shrinks huge files/diffs locally, runs instant `0-GPU` lookups and test distillation, performs second-opinion local bug reviews, and drafts bounded routine files locally. |
| **[🧬 Homunculus](https://github.com/Alchemical-3D/Homunculus)** | **Project Memory & Engineering Rigor**: Tracks long-term project state and session handoffs, separates rough brainstorm notes in Quarantine, verifies technical claims/math against disk, and renders publication diagrams. |

Use either one by itself, or run both together—neither tool locks you into the other.

***

> ☕ **Support Open-Source Development on Ko-fi**
>
> Apprentice is open-source and free for the community with zero cost to entry. If Apprentice's modularity helped fit your hardware and workflow and you want to support ongoing development, consider [leaving a tip on Ko-fi](https://ko-fi.com/alchemical3d)!
>
> [![Ko-Fi](https://ko-fi.com/img/githubbutton_sm.svg)](https://ko-fi.com/alchemical3d)

***
*Documentation prepared with AI editorial assistance • Engineered & maintained by [Alchemical-3D](https://github.com/Alchemical-3D).*
