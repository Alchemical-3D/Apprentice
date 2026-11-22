# Apprentice v3.0 — Architecture, Pillar Treaties & Anti-Bloat Ceilings

## 1. Unified Pillar Matrix

Apprentice v3.0 balances **Apprentice's 4 Core Goals** directly against **Alchemical-3D's Engineering Mission** and **Homunculus's Governing Priority Law** (`1. Accuracy & Truth > 2. Efficiency -> 3. Data Safety > 4. Speed`):

| Governing Pillar | Architectural Treaty in Apprentice v3.0 |
| :--- | :--- |
| **Alchemical-3D: Scalpel vs. Sledgehammer** | Exactly **4 strictly orthogonal tools** (`apprentice_read`, `apprentice_draft`, `apprentice_review`, `apprentice_runtime`) and `[CALC: 8 + 6 + 6 + 5 = 25]` total schema parameters (`<= 26` hard cap, down from `67` in `v2.6`). Zero overlapping monoliths (`repo_audit` retired, and Quarantine note writing stays in Homunculus `memory_gateway.py`). |
| **Alchemical-3D: Self-Tuning Accessibility** | Auto-discovers loopback backends (`LM Studio` `:1234`, `Ollama` `:11434`, `llama.cpp` `:8080`, `openai_compat`), loaded `model_id`, live `context_length`, and server slot caps (`total_slots`). Self-calibrates speed + `bytes_per_token` via rolling EMA and scales chunk/output budgets dynamically as `%` of live `ctx` (`900s`-expiring timeout/slot backoff). |
| **Zero-Install Drop-In Portability** | `100%` pure Python `3.10+` stdlib including a concurrent JSON-RPC 2.0 MCP stdio server (`apprentice/mcp_stdio.py` with `ThreadPoolExecutor(max_workers=4)` `tools/call` dispatch, compact wire JSON, and both newline-delimited and `Content-Length` framing). Zero third-party `pip` packages, zero external venvs, zero hardcoded developer paths. |
| **Homunculus #1 Accuracy & Truth** | Grammar-constrained `json_schema` structured JSON (`deep=False`, portable `HTTP 400` strip-and-retry fallback + `JSONDecoder.raw_decode` recovery) verified in `< 1 ms` pure Python (`verify_grounded_items`: longest POSIX relative path suffix match, line bounds check, PEP-8 multi-line bracket normalization, quote-style/escape normalization, and verbatim quote match with `±3` line auto-snap) + `ast.parse`/smoke validation + optional Homunculus CPU oracles. `"verified"` confirms line/quote location only. |
| **Goal #1 Reduce Quota Usage** | Preserves the **`>= 4 KB` offload entry gate** via Hybrid H2 (`apprentice_read(mode="auto|answer|map|outline|sieve")`): `< 5 ms` 0-GPU CPU `outline` (with `>= 4`-item indexed-family run collapsing & `>= 3`-file docstring omission) / `sieve` (unit-suffix normalized log deduplicator), size-adaptive item caps (`answer`: `2`, `<= 6 KB`: `3`, `<= 15 KB`: `5`, `> 15 KB`: `7`), zero-zoom surgical `snippet` (`<= 24` lines), context-first KV-prefix prompt ordering, E-4 content-hash LRU cache (`64` entries), and honest `net_tokens_saved` / `weighted_tokens_saved` (`5x` verified draft output) 2-line `Conv:` + `Since Last Report:` telemetry. |
| **Goal #2 Accuracy Support** | Deterministic CPU checks always execute first (even if the local model is offline), followed by a high-precision `warn`/`error`-only Second-Eyes critic (`<= 6` findings, `warn|error` enforced at schema level on `deep=False` and `info` commentary suppressed by default). |
| **Goal #3 Simple Tasks** | Fast `STANDARD` (`deep=False`, `reasoning_effort="none"`) is the universal default across all tools. Broadened `>= 60`-line `apprentice_draft` (tests, fixtures, templates, scratch scripts) runs direct staged scripts with `cwd=repo_root` + `APPRENTICE_REPO_ROOT` (keeping `-m unittest`/`pytest` in staging), performs truncation-aware concise self-heal, and returns an AST `outline` on `ok` (`5x` output savings). |
| **Goal #4 Agile-Sprint Parallelism** | Built-in `apprentice_read(tasks=[...])` 1-turn fan-out + `async_job=True` across all 3 work tools + single-barrier `apprentice_runtime(action="collect")`, protected by a Cross-OS advisory `gpu_gate.lock` (priority `0` sync vs. `1` async) + FIFO `submit_batch` sliding-window scheduler auto-throttled to `1` slot (Tier S), `2` slots (Tier M), or `3` slots (Tier L), while pure-CPU `outline`/`sieve` bypass the GPU gate completely. |

---

## 2. Anti-Bloat Ceilings & Code-Clarity Guidelines

To prevent band-aid monolith accretion without sacrificing readability or portability, cloud-facing instruction budgets stay hard-capped while Python per-module targets act as soft clarity guidelines under a `<= 4,800`-line hard tripwire (`tests/` isolated separately across `5` files / `[CALC: 11 + 7 + 8 + 6 + 12 = 44]` unit tests):

| Module / Surface | Responsibility | Current Lines / Bytes | Guideline / Hard Cap |
| :--- | :--- | :---: | :---: |
| `apprentice/__init__.py` | Package version (`3.0.0`) and metadata export | `6` lines | `~20` lines (soft) |
| `apprentice/__main__.py` | CLI entrypoint (`mcp`, `hook`, `status`, `calibrate`, `read --mode`, `draft`, `review`) | `134` lines | `~150` lines (soft) |
| `apprentice/safety.py` | Loopback lock, `ZERO_ADHOC_CAD_PARSING`, secret/repo/staging/CWD firewalls | `285` lines | `~310` lines (soft) |
| `apprentice/backends.py` | Multi-backend auto-discovery, `total_slots` cap, EMA + `bytes_per_token`, `json_schema` 400 fallback, `900s` backoff | `713` lines | `~750` lines (soft) |
| `apprentice/planner.py` | Dynamic `%`-of-ctx budgeting, CPU `outline`/`sieve`, surgical hunks, real-line diffs | `601` lines | `~630` lines (soft) |
| `apprentice/grounding.py` | Structured JSON `raw_decode` parser, `< 1 ms` line/quote verifier, AST/smoke, optional Homunculus adapter | `502` lines | `~540` lines (soft) |
| `apprentice/sprint.py` | Cross-OS `gpu_gate.lock`, FIFO `submit_batch`, `O(tail)` telemetry, honest 2-line ledger | `617` lines | `~650` lines (soft) |
| `apprentice/core.py` | 4-tool orchestration, Hybrid H2 modes, bounded pool, LRU cache, truncation-aware draft heal, `warn/error` review | `1064` lines | `~1120` lines (soft) |
| `apprentice/mcp_stdio.py` | Concurrent pure-stdlib JSON-RPC 2.0 MCP stdio server (`max_workers=4`, compact wire JSON) | `302` lines | `~320` lines (soft) |
| `apprentice/hook.py` | Atomic/RO-safe hook state, spoof-proof JSONL compaction re-sync, 2-line ledger watermark, `APPRENTICE_LEDGER` portability | `429` lines | `~460` lines (soft) |
| **Total Production Python (`apprentice/` modules)** | Full standalone engine + MCP server + hook across `10` modules | **`[CALC: 6 + 134 + 285 + 713 + 601 + 502 + 617 + 1064 + 302 + 429 = 4653]` lines** | **`<= 4,800` lines (hard)** |
| `plugin/rules/AGENTS.md` | Universal always-on routing rule (cloud prompt tax every turn) | Hard ceiling | **`<= 1,800` bytes (hard)** |
| `plugin/skills/apprentice/SKILL.md` | On-demand tool & Agile-Sprint runbook (cloud prompt tax on load) | Hard ceiling | **`<= 3,500` bytes (hard)** |
