<div align="center">

<img src="https://raw.githubusercontent.com/Alchemical-3D/Brand/main/assets/svg/Alchemical-3D-Badge-Gradient-PRIMARY-Alchemical-3D-Logo-Gradient-PRIMARY-Transparent-Background.svg" alt="Alchemical-3D Banner" width="55%" />

# ⚙️ Apprentice (`v5.0.0`)

*"Transmuting ideas into reality, layer by layer."*

**Wave-Gated, Standalone Local LLM Sidecar Plugin for Mid-Deep Cloud Models — Accuracy, Quota Savings & Portability**

[![Release](https://img.shields.io/badge/Release-v5.0.0-FF3985.svg?labelColor=1E1E24)](#quick-start)
[![Active Wave](https://img.shields.io/badge/Active%20Wave-Wave%203B-C90448.svg?labelColor=1E1E24)](TIER_CAPABILITY_MATRIX.md)
[![OS Support](https://img.shields.io/badge/OS-Windows%20%7C%20macOS%20%7C%20Linux-595959.svg?labelColor=1E1E24)](#quick-start)
[![Dependencies](https://img.shields.io/badge/Dependencies-Pure%20Python%203.10%2B%20Stdlib-FF3985.svg?labelColor=1E1E24)](#quick-start)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-808080.svg?labelColor=1E1E24)](LICENSE.md)

[**🏗️ Architecture & Ceilings**](ARCHITECTURE.md) &nbsp;•&nbsp; [**🧭 Tier Capability Matrix**](TIER_CAPABILITY_MATRIX.md) &nbsp;•&nbsp; [**🎛️ On/Off & Mid-Deep Bar**](#user-engaged-onoff--mid-deep-bar) &nbsp;•&nbsp; [**🔧 Wave-3B Tool Surface**](#wave-3b-active-tool-surface-4-tools-24-params) &nbsp;•&nbsp; [**🚀 Quick Start**](#quick-start)

</div>

---

## 🎯 Why Apprentice v5 Exists (`1. Accuracy & Truth > 2. Efficiency > 3. Data Safety > 4. Simplicity = Portability`)

Fast, inexpensive cloud tiers (`Hydrogen`, `Haiku`, `Sonnet`, `Flash`, `Mini`) already execute routine reads quickly natively—running local GPU offloads on those tiers adds latency for marginal quota benefit. **Apprentice (`v5.0.0`, Wave 3B Active)** targets **Mid-Deep cloud models** (`Neon`, `Carbon`, `Argon`, `Opus`, `Fable`) with a **wave-gated**, **pure Python `3.10+` stdlib** sidecar engineered around deterministic verification and zero framework lock-in:

1. **User-Engaged `OFF`-by-Default Control**: Starts **`OFF`** in every conversation (`0` hook GPU probes, `0` nudges, `<= 800 B` `plugin/rules/AGENTS.md`). On qualifying Mid-Deep work, the AI offers **once** to engage `apprentice_runtime(action="on")`, receiving a compact tier-specific contract inline.
2. **Uniform `4 KB` (`4096 B`) Entry Floor + 0-GPU Foundation**: Files `<= 4096 B` stay native (or `mode="auto"` returns verbatim via `slice`). Larger files, logs, and batches route to deterministic `0-GPU` Python `extract`/`outline`/`sieve`/`slice` or grounded local GPU `answer` reads (with automatic `0-GPU` fallback offline, degraded, or on Tier `S` chunk overflow).
3. **Modular Tier Strategy Pack (`apprentice/tiers/`)**: Isolates `0-GPU`, `Tier S`, `Tier M`, and `Tier L` limits, schemas, span-locator rules, critic/draft prompts, routing hints, and contracts in dedicated `tier_*.py` modules behind a runtime-enforced `__init_subclass__` sealed security/grounding template (`BaseTierStrategy`).
4. **Wave `3A` + `3B` Tier-M Parallelism, Multi-File Diff Critic & Bounded Drafting**: Adds `<= 2`-slot parallel `tasks=[]`, multi-file & `include_git_diff` GPU reads, multi-file code diff critique (`focus="gpu"`), and bounded `30–80L` file-grounded `apprentice_draft` (AST + secret scan + allowlisted `smoke_cmd` + brand-new-only promote) alongside Wave-2 async hiding and opt-in lifecycle. Wave `4` (`mode="map"`, `draft.large`, `deep=True`) remains fail-closed behind `ENABLED_WAVE = "3B"`, with instant rollback via `APPRENTICE_WAVE_OVERRIDE=0|1|2|3A`.

---

## 🎛️ User-Engaged On/Off & Mid-Deep Bar

| Host Model Bracket | Examples | Default Behavior (`OFF`) | When Engaged (`action="on"`) |
| :--- | :--- | :--- | :--- |
| **Mid-Deep** *(Target)* | `Neon`, `Carbon`, `Argon`, `Opus`, `Fable` | Silent on trivial Q&A; offers **once** when large work warrants offloading | Active Wave-3B automation: inline tier contract (0-GPU degraded-aware), uniform `>= 4 KB` read routing, `[APPRENTICE READY]` job wakeup, `Conv:` ledger |
| **Light / Fast** *(Excluded)* | `Hydrogen`, `Haiku`, `Sonnet`, `Flash`, `Mini`, `Nano` | **100% silent** (`0` GPU probes, `0` offers) | Auto-pauses if swapped mid-chat; stays active **only** with explicit `user_confirmed=True` override |
| **Orchestrator** *(Excluded)* | `gemini-pro-orchestrator*` | **100% silent** (`0` GPU probes, `0` offers) | Auto-pauses unless explicitly overridden (`user_confirmed=True`) |
| **`"auto"` / Unknown** | Antigravity `"auto"` or generic MCP hosts | Silent on Turn 1; resolves from Turn-2 transcript `model` | Full Wave-3B contract returned directly by `apprentice_runtime(action="on")` |

> [!NOTE]
> **Self-Calibrating Local Tiers (`0-GPU`, `S`, `M`, `L`)**
> When active, `discover_backend()` auto-discovers loopback endpoints (**LM Studio** `:1234`, **Ollama** `:11434`, **llama.cpp** `:8080`, or `APPRENTICE_API_URL`), classifies `Tier S` (`1` slot), `Tier M` (`<= 2` slots), or `Tier L` (`<= 3` slots), detects `degraded_offload` (`size_vram / size < 85%`, `tg < 25.0 tok/s`, or `pp < 400.0 tok/s`), and self-calibrates `pp_tok_s`/`tg_tok_s`/`bytes_per_token`. See [`TIER_CAPABILITY_MATRIX.md`](TIER_CAPABILITY_MATRIX.md) for exact cutoffs and gate rules.

---

## 🔧 Wave-3B Active Tool Surface (`4` Tools, `24` Params)

Apprentice dynamically filters MCP schemas to the active wave (`ENABLED_WAVE = "3B"`: `4` tools / `[CALC: 7 + 7 + 5 + 5 = 24]` parameters; hard ceiling `<= 4` tools / `<= 26` parameters through Wave `4`). Wave `4` capabilities (`mode="map"`, `draft.large`, `deep=True`) remain omitted and rejected with `status="wave_disabled"`:

| Tool | Wave-3B Responsibility & Parameters | Default Execution |
| :--- | :--- | :--- |
| **`apprentice_read`** | `task`, `mode="auto\|answer\|outline\|extract\|sieve\|slice"`, `files`, `repo`, `include_git_diff=False`, `tasks`, `async_job=False`. Routes `<= 4 KB`/`#L` to `slice`, `.log` to `sieve`, empty `task` to `outline`, `>= 4 KB`/diff tasks to grounded GPU `answer` (Tier S `1-file`; Tier M/L multi-file + `<= 2`/`3`-slot `tasks=[]`; `0-GPU` fallback offline/degraded). | `mode="auto"`, `async_job=False` |
| **`apprentice_draft`** | `target_file`, `prompt`, `context_files`, `repo`, `smoke_cmd`, `async_job=False`, `apply_on_ok=True`. Tier M/L bounded `30–80L` file-grounded tests, fixtures, and utilities with fail-closed single-shot context, AST + secret scan + allowlisted `smoke_cmd`, `<= 1` self-heal, and brand-new-only atomic promote. | `apply_on_ok=True`, `async_job=False` |
| **`apprentice_review`** | `repo`, `files`, `include_git_diff=True`, `focus=""`, `async_job=False`. Runs `< 250 ms` `0-GPU` AST/JSON/secret/diff checks, distilled `focus="tests[:a.py b.py]"` (0 GPU slots), user-owned `focus="validators[:a,b]"`, or code diff critic `focus="gpu"` (`S <= 80 L / 8 KB` 1-file; `M <= 160 KB` / `L <= 320 KB` multi-file; non-code auto-skips). | `focus=""`, `async_job=False` |
| **`apprentice_runtime`** | `action="status\|on\|off\|calibrate\|collect\|jobs\|start\|load\|unload\|stop"`, `user_confirmed=False`, `job_ids`, `wait_seconds=50.0`, `profile=""`. Controls session state, barrier-collects async jobs (`0..50 s`), calibrates throughput, and executes opt-in allowlisted lifecycle commands. | `action="status"` |

---

## 🛡️ Safety Firewalls & Trust Boundary

- **Loopback-Only Endpoints**: Refuses non-HTTP or non-loopback inference URLs (`127.0.0.1`, `localhost`, `::1`; rejects `0.0.0.0`), disabling HTTP proxies and redirects.
- **Unconditional `PreToolUse` HTTP Guard**: Blocks raw `curl`/`wget`/`http`/`xh` inference calls to `:1234`, `:11434`, or `:8080` across Antigravity (`run_command`) and Claude Code (`Bash`) regardless of `On/Off` state.
- **Deterministic Grounding & Prompt-Injection Defense**: Local model outputs are treated strictly as untrusted data; `verify_grounded_items()` validates verbatim line-anchored quotes and rejects near-full dumps (`SPAN_TOO_WIDE`), `core.py` synthesizes deterministic Python summaries, `sanitize_untrusted_label()` strips embedded directive injections, and `BaseTierStrategy.__init_subclass__` prevents tier modules from overriding sealed security rules.
- **Binary/CAD, Secret & Validator Isolation**: Blocks raw CAD meshes (`.step`, `.stp`, `.stl`, `.3mf`, `.iges`, `.igs`, `.fcstd`), `.env*`, private keys, symlink escapes, and configurable `forbidden_segments`. Custom validators load strictly from user-owned chmod permission (`0600`) `~/.config/apprentice/validators.json` (never from repository `.apprentice.json`).

---

## 🚀 Quick Start

Zero `pip install` and zero virtual environments — runs on **pure Python `3.10+` stdlib**:

### 1. Install the Plugin & Run Tests

```bash
# Antigravity (default: ~/.gemini/config/plugins/apprentice)
bash install.sh

# Portable client targets (claude, cursor, generic, or all)
bash install.sh --client claude
bash install.sh --client all

# Windows PowerShell
.\install.ps1 -Client antigravity

# Run the pure-stdlib unit test suite & inspect discovery status
python3 -B -m unittest discover -s tests -v
python3 -B -m apprentice status
```

### 2. CLI Commands (`python3 -B -m apprentice <command>`)

```bash
python3 -B -m apprentice calibrate
python3 -B -m apprentice read --mode auto --task "Summarize tool schemas" --file apprentice/mcp_stdio.py
python3 -B -m apprentice read --mode extract --task "check_allowed MIN_READ_FLOOR_BYTES" --file apprentice/capabilities.py
python3 -B -m apprentice review --repo .
```

### 3. `.apprentice.json` & Environment Overrides

| Variable / Config Key | Purpose |
| :--- | :--- |
| `APPRENTICE_WAVE_OVERRIDE` | Override active wave (`0`, `1`, `2`, or `3A` for instant rollback; invalid values fall back to `ENABLED_WAVE = "3B"`). |
| `APPRENTICE_HOST_MODEL` | Fallback cloud host model name when hook payload/`"auto"` omits it. |
| `APPRENTICE_MODEL_ALLOWLIST` / `_DENYLIST` | Comma-separated model tokens (also `model_allowlist` / `model_denylist` in `.apprentice.json`). |
| `APPRENTICE_API_URL` / `_BACKEND` / `_MODEL` | Pin local loopback endpoint, backend (`lmstudio`, `ollama`, `llamacpp`, `openai_compat`), or loaded model ID. |
| `APPRENTICE_TIER` / `_CTX` / `_SLOTS` | Override auto-detected local tier (`S`/`M`/`L`), context length, or worker slots (`1–4`). |
| `APPRENTICE_CACHE_DIR` | Override cache directory (default: `~/.cache/apprentice`). |
| `APPRENTICE_FORBIDDEN_SEGMENTS` / `_ALLOW_PATHS` | Extra blocked path segments (`.apprentice.json` `forbidden_segments`) or permitted external dirs. |
| `APPRENTICE_CMD_START` / `_LOAD` / `_UNLOAD` / `_STOP` | Optional allowlisted lifecycle commands executed only when `user_confirmed=True`. |

---

## 📊 Structural Ceilings & Verified Controls

- **Hard Cloud-Surface Ceilings**: `plugin/rules/AGENTS.md <= 800 B` (permanent), `plugin/skills/apprentice/SKILL.md <= 2,300 B` (Wave `3B`; hard cap `3,500 B` through Wave `4`), `<= 4` MCP tools and `<= 26` parameters (`4` tools / `24` parameters active in Wave `3B`).
- **Modular Codebase Guardrails**: Pure Python `3.10+` stdlib across `apprentice/` (`<= 10,500` recursive LOC soft advisory tripwire; `<= 200` lines per tier module in `apprentice/tiers/tier_0gpu.py`, `tier_s.py`, `tier_m.py`, `tier_l.py`).

---

## 🤝 Community & License

- **License**: Apache License 2.0 — see [`LICENSE.md`](LICENSE.md).
- **Community**: [Alchemical-3D Discord](https://discord.gg/aE49DW2xXe) & [GitHub](https://github.com/Alchemical-3D/Apprentice).
