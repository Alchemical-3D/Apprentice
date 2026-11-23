<div align="center">

<img src="https://raw.githubusercontent.com/Alchemical-3D/Brand/main/assets/svg/Alchemical-3D-Badge-Gradient-PRIMARY-Alchemical-3D-Logo-Gradient-PRIMARY-Transparent-Background.svg" alt="Alchemical-3D Banner" width="55%" />

# ⚙️ Apprentice (`v4.0.0`)

*"Transmuting ideas into reality, layer by layer."*

**Standalone, User-Engaged Local LLM Sidecar Plugin for Mid-Deep Cloud Models — Quota Savings, Speed & Portability**

[![Release](https://img.shields.io/badge/Release-v4.0.0-FF3985.svg?labelColor=1E1E24)](#quick-start)
[![Ecosystem](https://img.shields.io/badge/Ecosystem-Alchemical--3D-C90448.svg?labelColor=1E1E24)](https://github.com/Alchemical-3D)
[![OS Support](https://img.shields.io/badge/OS-Windows%20%7C%20macOS%20%7C%20Linux-595959.svg?labelColor=1E1E24)](#quick-start)
[![Dependencies](https://img.shields.io/badge/Dependencies-Pure%20Python%203.10%2B%20Stdlib-FF3985.svg?labelColor=1E1E24)](#quick-start)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-808080.svg?labelColor=1E1E24)](LICENSE.md)

[**🏗️ Architecture & Ceilings**](ARCHITECTURE.md) &nbsp;•&nbsp; [**🎛️ On/Off & Mid-Deep Bar**](#user-engaged-onoff--mid-deep-bar) &nbsp;•&nbsp; [**🔧 4 Orthogonal Tools**](#the-4-orthogonal-tools) &nbsp;•&nbsp; [**🚀 Quick Start**](#quick-start)

</div>

---

## 🎯 Why Apprentice v4 Exists (`Simplicity = Portability`)

Fast, inexpensive cloud tiers (`Hydrogen`, `Haiku`, `Sonnet`, `Flash`, `Mini`) already execute routine reads quickly natively—running local GPU offloads on those tiers adds latency for marginal quota benefit. **Apprentice (`v4.0.0`)** narrows focus onto **Mid-Deep cloud models** (`Neon`, `Carbon`, `Argon`, `Opus`, `Fable`) where context headroom and weighted quota savings matter most, while operating as a **standalone, user-engaged (`OFF` by default) plugin** with zero framework lock-in:

1. **User-Engaged `On/Off` Control**: Starts **`OFF`** in every conversation (`0` hook GPU probes, `0` nudges, `<= 800 B` always-on `AGENTS.md`). On qualifying Mid-Deep work, the AI offers **once** to turn Apprentice on (`apprentice_runtime(action="on")`).
2. **Quota Savings & Speed (`Split Floor`)**: Routes `>= 4 KB` logs and structural code/JSON queries to `< 5 ms` **`0`-GPU** CPU `sieve`/`outline`, while setting **`>= 10 KB`** (`10,240 B`) as the single-file GPU `answer`/`map` threshold so small prose/code stays fast natively.
3. **Accuracy Support**: Sub-second deterministic CPU checks (`ast.parse`, secret scans) + `< 1 ms` line-anchor and verbatim quote verification (`verify_grounded_items`) + `warn`/`error`-only Second-Eyes reviews.
4. **Agile-Sprint Parallelism**: `apprentice_read(tasks=[...])` fan-out and `async_job=True` sprints gated by a Cross-OS slot-counting GPU lock (`gpu_gate.lock`).

---

## 🎛️ User-Engaged On/Off & Mid-Deep Bar

| Host Model Bracket | Examples | Default Behavior (`OFF`) | When Engaged (`action="on"`) |
| :--- | :--- | :--- | :--- |
| **Mid-Deep** *(Target)* | `Neon`, `Carbon`, `Argon`, `Opus`, `Fable` | Silent on trivial Q&A; asks **once** when large work warrants offloading | Full automation: dynamic routing hints, `>=4KB` 0-GPU / `>=10KB` GPU read nudges, `>=60L` drafts, Second-Eyes, generic `Conv:` ledger |
| **Light / Fast** *(Excluded)* | `Hydrogen`, `Haiku`, `Sonnet`, `Flash`, `Mini`, `Nano` | **100% silent** (`0` GPU probes, `0` offers) | Auto-pauses if swapped mid-chat; stays active **only** with explicit `user_confirmed=True` override |
| **Orchestrator** *(Excluded)* | `gemini-pro-orchestrator*` | **100% silent** (`0` GPU probes, `0` offers) | Auto-pauses unless explicitly overridden (`user_confirmed=True`) |
| **`"auto"` / Unknown** | Antigravity `"auto"` or generic MCP hosts | Silent on Turn 1; resolves from Turn-2 transcript `model` | Full automation when engaged (`apprentice_runtime(action="on")` returns live routing contract directly) |

> [!NOTE]
> **Self-Calibrating Local Tiers (`S`, `M`, `L`)**
> When active, `discover_backend()` auto-discovers loopback endpoints (**LM Studio** `:1234`, **Ollama** `:11434`, **llama.cpp** `:8080`, or `APPRENTICE_API_URL`), adopts live model parameters + `context_length` + `kv_is_unified`, self-calibrates `pp_tok_s`/`tg_tok_s`/`bytes_per_token`, and scales budgets across **Tier S** (`1` slot, `deep=True` -> cloud, Second-Eyes OFF), **Tier M** (`2–4` slots), and **Tier L** (`3–4` slots, local `deep`).

---

## 🔧 The 4 Orthogonal Tools (`26/26` Parameters)

| Tool | Single Responsibility & Key Parameters | Default Execution |
| :--- | :--- | :--- |
| **`apprentice_read`** | Hybrid H2 reader (`mode="auto|answer|map|outline|sieve"`) with `< 5 ms` `0`-GPU CPU `outline`/`sieve` (`>= 4 KB`), GPU `answer`/`map` (`>= 10 KB` single file or multi-file batches), surgical `<= 24L` `snippet`, and `tasks=[...]` fan-out. | Fast `STANDARD` (`mode="auto"`, `deep=False`, `async_job=False`) |
| **`apprentice_draft`** | Stage & validate new `>= 60L` standalone tests, fixtures, templates, or tools (`syntax + smoke_cmd + 1 heal`); `apply_on_ok=True` writes brand-new repo targets directly. | Fast `STANDARD` (`async_job=True`) |
| **`apprentice_review`** | Second-Eyes verification (`repo`, `files`, `include_git_diff=True`): `< 250 ms` CPU checks first + deduplicated `warn`/`error`-only critic (`<= 6` findings). | Fast `STANDARD` (`deep=False`, `async_job=False`) |
| **`apprentice_runtime`** | Engage/disengage session (`on`/`off`), inspect `status`, barrier-wait `collect`, list `jobs`, `calibrate`, or run `user_confirmed=True` lifecycle (`start`/`load`/`unload`/`stop`). | Instant / Barrier (`action="status"`) |

---

## 🛡️ Safety Firewalls & Portable Hooks

- **Loopback-Only Endpoints**: Refuses non-HTTP or non-loopback inference URLs (`127.0.0.1`, `localhost`, `::1`), disabling HTTP proxies and redirects.
- **Unconditional `PreToolUse` HTTP Guard**: Blocks raw `curl`/`wget`/`http`/`xh` inference calls to `:1234`, `:11434`, or `:8080` across both Antigravity (`run_command`) and Claude Code (`Bash`) regardless of `On/Off` state.
- **Binary/CAD & Credential Firewall**: Blocks raw CAD meshes (`.step`, `.stp`, `.stl`, `.3mf`, `.iges`, `.igs`, `.fcstd`), `.env*`, private keys, credential configs, symlink escapes, and configurable `forbidden_segments` via `.apprentice.json` (zero implicit external framework probing).
- **Portable Dialect Hooks**: Supports Antigravity (`SessionStart`, `PreInvocation`, `PreToolUse`) and Claude Code (`SessionStart`, `UserPromptSubmit`, `PreToolUse` `Bash`) payloads & JSONL transcripts, while non-hook MCP clients (Cursor, Codex, generic stdio) engage directly via `apprentice_runtime(action="on"|"off")`.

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
python3 -B -m apprentice draft --target-file test_example.py --prompt "Verify parser edge cases" --smoke-cmd "--self-test"
python3 -B -m apprentice review --repo .
```

### 3. `.apprentice.json` & Environment Overrides

| Variable / Config Key | Purpose |
| :--- | :--- |
| `APPRENTICE_HOST_MODEL` | Fallback cloud host model name when hook payload/`"auto"` omits it. |
| `APPRENTICE_MODEL_ALLOWLIST` / `_DENYLIST` | Comma-separated model tokens (also `model_allowlist` / `model_denylist` in `.apprentice.json`). |
| `APPRENTICE_API_URL` / `_BACKEND` / `_MODEL` | Pin local loopback endpoint, backend (`lmstudio`, `ollama`, `llamacpp`, `openai_compat`), or loaded model ID. |
| `APPRENTICE_TIER` / `_CTX` / `_SLOTS` | Override auto-detected local tier (`S`/`M`/`L`), context length, or worker slots (`1–4`). |
| `APPRENTICE_CACHE_DIR` | Override cache directory (default: `~/.cache/apprentice`). |
| `APPRENTICE_FORBIDDEN_SEGMENTS` / `_ALLOW_PATHS` | Extra blocked path segments (`.apprentice.json` `forbidden_segments`) or permitted external dirs. |
| `APPRENTICE_CMD_START` / `_LOAD` / `_UNLOAD` / `_STOP` | Optional allowlisted lifecycle commands executed only when `user_confirmed=True`. |
| `HOMUNCULUS_ROOT` | Optional explicit path enabling external boundary/doc checks inside `apprentice_review`. |

---

## 📊 Structural Ceilings & Verified v4 Controls

- **Zero-Idle Overhead**: Conversations default to `OFF` (`0` hook GPU discovery calls on light/Orchestrator models or idle turns); `plugin/rules/AGENTS.md` fits inside `800B`, `plugin/skills/apprentice/SKILL.md` stays within `3500B`, and the 4 MCP tools remain capped at `26` parameters.
- **Split Floor & Portability**: Preserves `4096` bytes (`>= 4 KB`) for `< 5 ms` `0`-GPU `outline`/`sieve`, enforces `10240` bytes (`>= 10 KB`) for single-file GPU reads (`native_cheaper` hint below `10 KB`), supports Antigravity + Claude Code hook dialects alongside Cursor/generic MCP installs, and tracks live Mid-Deep benchmark receipts as `[TBD: v4_mid_deep_benchmark_receipts]`.

---

## 🤝 Community & License

- **License**: Apache License 2.0 — see [`LICENSE.md`](LICENSE.md).
- **Community**: [Alchemical-3D Discord](https://discord.gg/aE49DW2xXe) & [GitHub](https://github.com/Alchemical-3D/Apprentice).
