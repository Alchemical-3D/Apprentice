<div align="center">

<img src="https://raw.githubusercontent.com/Alchemical-3D/Brand/main/assets/svg/Alchemical-3D-Badge-Gradient-PRIMARY-Alchemical-3D-Logo-Gradient-PRIMARY-Transparent-Background.svg" alt="Alchemical-3D Banner" width="55%" />

# ⚙️ Apprentice (`v3.0.0`)

**Simple, Self-Calibrating Local LLM Sidecar Plugin — Quota Reduction, Deterministic Grounding & Parallel Agile Sprints**

[![Version](https://img.shields.io/badge/Release-v3.0.0-FF3985.svg?labelColor=1E1E24)](#quick-start)
[![Ecosystem](https://img.shields.io/badge/Ecosystem-Alchemical--3D-C90448.svg?labelColor=1E1E24)](https://github.com/Alchemical-3D)
[![OS Support](https://img.shields.io/badge/OS-Windows%20%7C%20macOS%20%7C%20Linux-595959.svg?labelColor=1E1E24)](#quick-start)
[![Dependencies](https://img.shields.io/badge/Dependencies-Pure%20Python%20Stdlib-38BDF8.svg?labelColor=1E1E24)](#quick-start)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-808080.svg?labelColor=1E1E24)](LICENSE.md)

[**🏗️ Architecture & Pillars**](ARCHITECTURE.md) • [**🚀 Quick Start**](#quick-start) • [**🔧 4 Orthogonal Tools**](#the-4-orthogonal-tools) • [**🎛️ Auto-Governing Tiers**](#self-calibrating-tiers)

</div>

---

## 🎯 Core Mission & Goals

Apprentice is **not** meant to replace your frontier cloud model — it is a fast, governed local helper built to maximize your cloud model's leverage in exact priority order:

1. **Reduce Quota Usage**: Offload verbose reads, logs, docs, and diffs (`>= 4 KB`) locally to build line-anchored maps, letting your cloud model zoom natively into only the exact `30–80` lines that matter.
2. **Provide Accuracy Support**: Pair sub-second deterministic CPU checks (`ast.parse`, secret scans, `<1 ms` line-anchor & quote verification, plus optional Homunculus oracles) with fast structured Second-Eyes reviews.
3. **Help Models With Simple Tasks**: Fast `STANDARD` (`5s–15s`) defaults across every tool for boilerplate drafting, unit tests, fixtures, and log sieving with zero ceremonial overhead.
4. **Operate in Parallel (Agile-Sprint Architecture)**: Fan out `2–4` small local tasks in one turn while your cloud model works on design and core edits, then collect results in a single barrier call.

---

## 🎛️ Self-Calibrating Tiers (`Any Model, Any GPU`)

Apprentice auto-discovers any active loopback inference server (**LM Studio** `:1234`, **Ollama** `:11434`, **llama.cpp** `:8080`, or `APPRENTICE_API_URL`), detects the loaded model and live `context_length`, calibrates speed continuously via rolling EMA, and governs workloads automatically:

| Auto Tier | Typical Local Setup | Dynamic Context Math | Concurrency | Allowed Workload |
| :--- | :--- | :--- | :---: | :--- |
| **Tier S (`Compact`)** | 4B–9B dense (`6–8 GB` VRAM) or `<= 12k` ctx | `18%` output / `10%` safety margin / dynamic chunks (`<= 4`) | `1` slot | Fast `STANDARD` extraction, logs, diff summaries, stubs. `deep=True` cleanly returns `handoff_to_cloud`. |
| **Tier M (`Standard`)** | 12B–35B dense/MoE (`12–16 GB` VRAM, `16k–49k` ctx) | Dynamic `%` of live `context_length` (`<= 8` chunks) | `2` slots (`1` deep) | Adds parallel Agile sprints, isolated script/test drafting, and `STANDARD`/opt-in `deep` reviews. |
| **Tier L (`Heavy`)** | 32B–70B+ dense (`>= 24 GB` VRAM / Unified, `>= 48k` ctx) | Dynamic `%` of live `context_length` (`<= 12` chunks) | `3` slots (`1` deep) | Full single-shot cross-file audits and deep semantic critics. |

---

## 🔧 The 4 Orthogonal Tools (`Zero Overlap`)

| Tool | Single Responsibility | Default Speed |
| :--- | :--- | :--- |
| **`apprentice_read`** | Map, extract, or sieve files, `#L` slices, logs, or diffs into deterministically line-anchored JSON. Pass `tasks=[...]` for 1-turn parallel fan-out. | Fast `STANDARD` (`deep=False`) |
| **`apprentice_draft`** | Draft isolated scratch scripts, tests, fixtures, or snippets outside live repos with automatic syntax + optional smoke check (+ 1 fast self-heal pass). | Fast `STANDARD` |
| **`apprentice_review`** | Second-Eyes critique: runs `<250 ms` CPU checks (`ast.parse`, secrets, optional Homunculus oracles) + fast `STANDARD` structured critic (`async_job=True`). | Fast `STANDARD` (`deep=False`) |
| **`apprentice_runtime`** | Auto-discovered `status` + goal metrics (`Calls`, `Saved tok`, `Med s`, `Verified %`), barrier `collect`, `calibrate`, and `user_confirmed=True` lifecycle actions. | Instant / Barrier |

---

## 🚀 Quick Start

Zero `pip install`, zero virtual environments, and zero hardcoded paths — runs on **pure Python 3.10+ stdlib**:

```bash
# Linux / macOS — installs plugin to ~/.gemini/config/plugins/apprentice
bash install.sh

# Windows PowerShell
.\install.ps1

# Verify local backend auto-discovery & unit test suite
python3 -B -m unittest discover -s tests -v
python3 -B -m apprentice status
```

### Optional Environment Overrides

| Variable | Purpose |
| :--- | :--- |
| `APPRENTICE_API_URL` | Pin a specific loopback URL (e.g. `http://127.0.0.1:11434/v1`). |
| `APPRENTICE_BACKEND` | Pin backend (`auto`, `lmstudio`, `ollama`, `llamacpp`, `openai_compat`). |
| `APPRENTICE_MODEL` | Pin a specific loaded model ID (default: auto-adopt active loaded model). |
| `APPRENTICE_TIER` | Override auto-detected tier (`S`, `M`, or `L`). |
| `APPRENTICE_FORBIDDEN_SEGMENTS` | Comma-separated extra directory names blocked by the safety firewall (or set `forbidden_segments` in `.apprentice.json`). |
| `HOMUNCULUS_ROOT` | Optional path to a Homunculus install to enable `audit_data_boundary.py` and `audit_repo_docs.py` inside `apprentice_review`. |

---

***
*Documentation prepared with AI editorial assistance • Engineered & maintained by Alchemical-3D.*
