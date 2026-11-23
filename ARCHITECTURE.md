# Apprentice v4.0 — Architecture, Portability Treaties & Prompt Ceilings

## 1. Unified Pillar Matrix (`Simplicity = Portability`)

Apprentice v4.0 optimizes for **Quota Savings & Speed** on **Mid-Deep cloud models** (`Neon`, `Carbon`, `Argon`, `Opus`, `Fable`) as a standalone, pure-Python `3.10+` stdlib plugin governed by `1. Accuracy & Truth > 2. Efficiency > 3. Data Safety > 4. Simplicity = Portability`:

| Governing Pillar | Architectural Treaty in Apprentice v4.0 |
| :--- | :--- |
| **User-Engaged `On/Off` Control** | Every conversation starts **`OFF`** (`0` hook GPU probes, `0` nudges, `~75%` slimmer `AGENTS.md`). On qualifying Mid-Deep work, the AI asks **once** to engage `apprentice_runtime(action="on")`; fast/excluded models (`Hydrogen`, `Haiku`, `Sonnet`, `Flash`, `Mini`, `Orchestrator`) stay quiet unless explicitly forced (`user_confirmed=True`). |
| **Zero Host/Framework Lock-In** | Universal MCP control plane (`apprentice_runtime` `on`/`off` + `SERVER_INSTRUCTIONS`) works across Antigravity, Claude Code, Cursor, and generic stdio clients (`install.sh --client`). Portable hook adapter normalizes both Antigravity (`SessionStart`, `PreInvocation`, `PreToolUse`) and Claude Code (`SessionStart`, `UserPromptSubmit`, `PreToolUse` `Bash`) payloads and transcripts without implicit `.homunculus.json` or sibling-repo snooping. |
| **Scalpel Tool Surface (`<= 26` Params)** | Exactly **4 orthogonal tools** (`apprentice_read`, `apprentice_draft`, `apprentice_review`, `apprentice_runtime`) totaling `[CALC: 8 + 7 + 6 + 5 = 26]` schema parameters (`<= 26` hard cap). |
| **Self-Tuning Loopback Backends** | Auto-discovers loopback endpoints (`LM Studio :1234`, `Ollama :11434`, `llama.cpp :8080`, `APPRENTICE_API_URL`), reads live model metadata (`kv_is_unified`, `capabilities.reasoning`, server `parallel`), self-calibrates `pp_tok_s`/`tg_tok_s`/`bytes_per_token`, and scales concurrency & chunks via 2-Law Memory/Time math across Tier `S`/`M`/`L`. |
| **Split `0-GPU >= 4 KB` vs. `GPU >= 10 KB` Floor** | Preserves **`>= 4 KB`** for `< 5 ms` `0-GPU` CPU `outline` / `sieve` and multi-file batches while setting **`>= 10 KB` (`10,240 B`)** for single-file GPU `answer`/`map` reads so small prose/code files stay fast natively. |
| **Deterministic Grounding & Firewalls** | Grammar-constrained structured JSON (`deep=False`) verified in `< 1 ms` pure Python (`verify_grounded_items`), AST/smoke validation (`apprentice_draft` with `apply_on_ok=True`), loopback URL lock, binary/CAD & credential path firewalls (`.apprentice.json`), and unconditional `PreToolUse` raw-HTTP block (`:1234/:11434/:8080`). |

---

## 2. Prompt Token Ceilings & Module Map

Cloud-facing prompt surfaces remain strictly byte-capped (`plugin/rules/AGENTS.md` `800B` cap, `plugin/skills/apprentice/SKILL.md` `3500B` cap, `26` MCP parameters). The `5400`-line Python mark is tracked as a **soft advisory guideline** so clarity and portability never yield to destructive code-golfing:

| Surface / Module | Responsibility | Policy / Ceiling |
| :--- | :--- | :---: |
| `plugin/rules/AGENTS.md` | Ultra-lean `OFF`-by-default & Mid-Deep gate (cloud prompt tax every turn) | **`<= 800B` (hard)** |
| `plugin/skills/apprentice/SKILL.md` | On-demand tool & Agile-Sprint runbook | **`<= 3500B` (hard)** |
| `apprentice/mcp_stdio.py` | Pure-stdlib JSON-RPC 2.0 MCP stdio server (`max_workers=8`, `26` params) | **`<= 26` params (hard)** |
| `apprentice/__init__.py`, `__main__.py` | Package version (`4.0.0`) & CLI (`mcp`, `hook`, `on`, `off`, `status`, `calibrate`, `read`, `draft`, `review`) | Standalone stdlib |
| `apprentice/safety.py` | Loopback lock, binary/CAD & secret firewalls, `.apprentice.json` config loader | Standalone stdlib |
| `apprentice/backends.py` | Loopback backend auto-discovery, unified-KV scaling, 2×2 solver, 2-phase `calibrate`, lifecycle | Standalone stdlib |
| `apprentice/planner.py` | 2-Law chunking, roofline ETA, tier-scaled review budgets, CPU `outline`/`sieve` | Standalone stdlib |
| `apprentice/grounding.py` | `raw_decode` JSON parser, `< 1 ms` line/quote verifier, AST/smoke, explicit `HOMUNCULUS_ROOT` opt-in | Standalone stdlib |
| `apprentice/sprint.py` | Slot-counting GPU gate, advisory `gpu_gate.lock`, per-session `sessions/` state, generic `Conv:` ledger | Standalone stdlib |
| `apprentice/core.py` | 4-tool orchestration, `on`/`off` session control, split `4 KB` CPU / `10 KB` GPU floor | Standalone stdlib |
| `apprentice/hook.py` | Portable Antigravity + Claude Code hook adapter, Mid-Deep bar, `"auto"` Turn-2 resolution, downgrade auto-pause | Standalone stdlib |
| `apprentice/` total Python | Full standalone engine + MCP + hooks | `~5,400` lines *(soft advisory)* |
