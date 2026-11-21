# Apprentice v3.0 — Architecture, Pillar Treaties & Anti-Bloat Ceilings

## 1. Unified Pillar Matrix

Apprentice v3.0 balances **Apprentice's 4 Core Goals** directly against **Alchemical-3D's Engineering Mission** and **Homunculus's Governing Priority Law** (`1. Accuracy & Truth > 2. Efficiency -> 3. Data Safety > 4. Speed`):

| Governing Pillar | Architectural Treaty in Apprentice v3.0 |
| :--- | :--- |
| **Alchemical-3D: Scalpel vs. Sledgehammer** | Exactly **4 strictly orthogonal tools** (`apprentice_read`, `apprentice_draft`, `apprentice_review`, `apprentice_runtime`) and `<= 26` total schema parameters (down from `67` parameters in `v2.6`). Zero overlapping monoliths (`repo_audit` retired, and Quarantine note writing stays in Homunculus `memory_gateway.py`). |
| **Alchemical-3D: Self-Tuning Accessibility** | Auto-discovers loopback backends (`LM Studio` `:1234`, `Ollama` `:11434`, `llama.cpp` `:8080`, `openai_compat`), loaded `model_id`, and live `context_length`. Self-calibrates speed via rolling EMA + decode-noise-gated prefill servo and scales chunk/output budgets dynamically as `%` of live `ctx` (`900s`-expiring timeout/slot backoff). |
| **Zero-Install Drop-In Portability** | `100%` pure Python `3.10+` stdlib including a concurrent JSON-RPC 2.0 MCP stdio server (`apprentice/mcp_stdio.py` with `ThreadPoolExecutor(max_workers=4)` `tools/call` dispatch and both newline-delimited and `Content-Length` framing). Zero third-party `pip` packages, zero external venvs, zero hardcoded developer paths. |
| **Homunculus #1 Accuracy & Truth** | Structured JSON extraction verified in `< 1 ms` pure Python (`verify_grounded_items`: longest POSIX relative path suffix match, line bounds check, PEP-8 multi-line bracket normalization, ordered elided-segment matching, and verbatim quote match with `±3` line auto-snap) + `ast.parse`/smoke validation + optional Homunculus CPU oracles. |
| **Goal #1 Reduce Quota Usage** | Universal **"Map Locally (`>= 4 KB`), Zoom Natively (`30–80` lines)"** routing rule across all host models, paired with Option E2 portable `offload_savings_pct` and active-session conversation-context telemetry. |
| **Goal #2 Accuracy Support** | Deterministic CPU checks always execute first (even if the local model is offline), followed by fast structured Second-Eyes review. |
| **Goal #3 Simple Tasks** | Fast `STANDARD` (`deep=False`, `reasoning_effort="none"`) is the universal default across all tools. Zero manual `prev_call_id` or `prev_verdict` ceremony. |
| **Goal #4 Agile-Sprint Parallelism** | Built-in `apprentice_read(tasks=[...])` 1-turn fan-out + `async_job=True` across all 3 work tools + single-barrier `apprentice_runtime(action="collect")`, protected by a Cross-OS advisory `gpu_gate.lock` (priority `0` sync vs. `1` async) + FIFO `submit_batch` sliding-window scheduler auto-throttled to `1` slot (Tier S), `2` slots (Tier M), or `3` slots (Tier L). |

---

## 2. Anti-Bloat Ceilings & Code-Clarity Guidelines

To prevent band-aid monolith accretion without sacrificing readability or portability, cloud-facing instruction budgets stay hard-capped while Python per-module targets act as soft clarity guidelines under a `<= 5,000`-line temporary pre-cleanup tripwire (`tests/` isolated separately across `5` files / `[CALC: 9 + 6 + 7 + 6 + 11 = 39]` unit tests):

| Module / Surface | Responsibility | Current Lines / Bytes | Guideline / Hard Cap |
| :--- | :--- | :---: | :---: |
| `apprentice/__init__.py` | Package version (`3.0.0`) and metadata export | `6` lines | `~20` lines (soft) |
| `apprentice/__main__.py` | CLI entrypoint (`mcp`, `hook`, `status`, `calibrate`, `read`, `draft`, `review`) | `132` lines | `~150` lines (soft) |
| `apprentice/safety.py` | Loopback lock, `ZERO_ADHOC_CAD_PARSING`, secret/repo/staging firewalls | `294` lines | `~320` lines (soft) |
| `apprentice/backends.py` | Multi-backend auto-discovery, EMA & prefill servo, `900s` backoff, Tier S/M/L classifier | `762` lines | `~780` lines (soft) |
| `apprentice/planner.py` | Dynamic `%`-of-ctx budgeting, line-preserving chunking (`<= 32` cap), real-line diffs | `501` lines | `~520` lines (soft) |
| `apprentice/grounding.py` | Structured JSON parser, `< 1 ms` line/quote verifier, AST/smoke, optional Homunculus adapter | `587` lines | `~600` lines (soft) |
| `apprentice/sprint.py` | Cross-OS `gpu_gate.lock`, FIFO `submit_batch`, `active_jobs`, Option E2 telemetry | `554` lines | `~580` lines (soft) |
| `apprentice/core.py` | 4-tool orchestration (`read`, `draft`, `review`, `runtime`), Mini-Contract self-heal, partial-safe fan-out | `850` lines | `~880` lines (soft) |
| `apprentice/mcp_stdio.py` | Concurrent pure-stdlib JSON-RPC 2.0 MCP stdio server (`max_workers=4`) | `287` lines | `~320` lines (soft) |
| `apprentice/hook.py` | Spoof-proof JSONL compaction re-sync, read-exemption nudges, raw loopback HTTP block | `444` lines | `~460` lines (soft) |
| **Total Production Python (`apprentice/` modules)** | Full standalone engine + MCP server + hook across `10` modules (Sprint 4 pre-cleanup tripwire; dedicated cleanup audit queued) | **`[CALC: 6 + 132 + 294 + 762 + 501 + 587 + 554 + 850 + 287 + 444 = 4417]` lines** | **`<= 5,000` lines (hard)** |
| `plugin/rules/AGENTS.md` | Universal always-on routing rule (cloud prompt tax every turn) | Hard ceiling | **`<= 1,800` bytes (hard)** |
| `plugin/skills/apprentice/SKILL.md` | On-demand tool & Agile-Sprint runbook (cloud prompt tax on load) | Hard ceiling | **`<= 3,500` bytes (hard)** |
