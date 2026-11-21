# Apprentice v3.0 — Architecture, Pillar Treaties & Anti-Bloat Ceilings

## 1. Unified Pillar Matrix

Apprentice v3.0 balances **Apprentice's 4 Core Goals** directly against **Alchemical-3D's Engineering Mission** and **Homunculus's Governing Priority Law** (`1. Accuracy & Truth > 2. Efficiency -> 3. Data Safety > 4. Speed`):

| Governing Pillar | Architectural Treaty in Apprentice v3.0 |
| :--- | :--- |
| **Alchemical-3D: Scalpel vs. Sledgehammer** | Exactly **4 strictly orthogonal tools** (`read`, `draft`, `review`, `runtime`) and `<= 26` total schema parameters. Zero overlapping monoliths (`repo_audit` retired; Quarantine note writing stays in Homunculus `memory_gateway.py`). |
| **Alchemical-3D: Self-Tuning Accessibility** | Auto-discovers loopback backends (`LM Studio`, `Ollama`, `llama.cpp`, `openai_compat`), loaded `model_id`, and `context_length`; self-calibrates speed via rolling EMA and scales chunk/output budgets dynamically as `%` of live `ctx`. |
| **Zero-Install Drop-In Portability** | `100%` pure Python 3.10+ stdlib including our own JSON-RPC 2.0 MCP stdio server (`apprentice/mcp_stdio.py`) supporting both newline-delimited and `Content-Length` framing. Zero third-party `pip` packages, zero external venvs, zero developer paths. |
| **Homunculus #1 Accuracy & Truth** | Structured JSON extraction verified in `<1 ms` pure Python (`verify_grounded_items`: longest POSIX relative path suffix match, bounds check, verbatim quote match with `±3` line auto-snap) + `ast.parse`/smoke validation + optional Homunculus CPU oracles. |
| **Goal #1 Reduce Quota Usage** | Universal **"Map Locally (`>= 4 KB`), Zoom Natively"** routing rule across all host models. |
| **Goal #2 Accuracy Support** | Deterministic CPU checks always execute first (even if the local model is offline), followed by fast structured Second-Eyes review. |
| **Goal #3 Simple Tasks** | Fast `STANDARD` (`deep=False`) is the universal default across all tools. Zero manual `prev_call_id`/`prev_verdict` ceremony. |
| **Goal #4 Agile-Sprint Parallelism** | Built-in `apprentice_read(tasks=[...])` 1-turn fan-out + `async_job=True` across all 3 work tools + single-barrier `apprentice_runtime(action="collect")`, auto-throttled to `1` slot (Tier S), `2` slots (Tier M), or `3` slots (Tier L). |

---

## 2. Anti-Bloat Ceilings & Code-Clarity Guidelines

To prevent band-aid monolith accretion without sacrificing readability or portability, cloud-facing budgets stay strictly hard-capped while Python per-module targets act as soft clarity guidelines under a `<= 4,200`-line total tripwire (`tests/` isolated separately):

| Module / Surface | Responsibility | Guideline / Hard Cap |
| :--- | :--- | :---: |
| `apprentice/safety.py` | Loopback lock, CAD/secret/repo/staging firewalls | `~300` lines (soft) |
| `apprentice/backends.py` | Multi-backend auto-discovery, EMA & prefill servo, Tier S/M/L classifier | `~650` lines (soft) |
| `apprentice/planner.py` | Dynamic `%`-of-ctx budgeting, line-preserving chunking, real-line diffs | `~400` lines (soft) |
| `apprentice/grounding.py` | Structured JSON parser, `<1 ms` line/quote verifier, AST/smoke, optional Homunculus adapter | `~450` lines (soft) |
| `apprentice/sprint.py` | Priority GPU gate, async sprint pool, `active_jobs`, session/lifetime telemetry | `~420` lines (soft) |
| `apprentice/core.py` | 4-tool orchestration (`read`, `draft`, `review`, `runtime`) & partial-safe fan-out | `~800` lines (soft) |
| `apprentice/mcp_stdio.py` | Pure-stdlib JSON-RPC 2.0 MCP stdio server | `~320` lines (soft) |
| `apprentice/hook.py` | Backend-agnostic lifecycle hook, compaction re-sync & zero-spawn nudges | `~360` lines (soft) |
| **Total Production Python (`apprentice/*.py`)** | Full standalone engine + MCP + hook (`v3.1` Sprint 3 Posture 1 tripwire) | **`<= 4,200` lines (hard)** |
| `plugin/rules/AGENTS.md` | Universal always-on routing rule (cloud prompt tax every turn) | **`<= 1,800` bytes (hard)** |
| `plugin/skills/apprentice/SKILL.md` | On-demand tool & Agile-Sprint runbook (cloud prompt tax on load) | **`<= 3,500` bytes (hard)** |
