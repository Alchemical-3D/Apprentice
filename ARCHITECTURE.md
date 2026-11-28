# Apprentice v5.0 — Architecture, Modular Tiers & Prompt Ceilings

## 1. Unified Pillar Matrix (`Wave 3B Active`, Wave `4` Sealed)

Apprentice `v5.0.0` is a wave-gated, standalone, pure-Python `3.10+` stdlib local sidecar for **Mid-Deep cloud models** (`Neon`, `Carbon`, `Argon`, `Opus`, `Fable`) governed by `1. Accuracy & Truth > 2. Efficiency > 3. Data Safety > 4. Simplicity = Portability`:

| Governing Pillar | Architectural Treaty in Apprentice v5.0 |
| :--- | :--- |
| **User-Engaged `OFF` Control** | Every conversation starts **`OFF`** (`0` hook GPU probes, `0` nudges, `plugin/rules/AGENTS.md <= 800 B`). On qualifying Mid-Deep work, the AI offers **once** to engage `apprentice_runtime(action="on")`; fast/excluded models (`Hydrogen`, `Haiku`, `Sonnet`, `Flash`, `Mini`, `Orchestrator`) remain silent unless explicitly forced (`user_confirmed=True`). |
| **Wave-Gated Capability Matrix** | `ENABLED_WAVE = "3B"` in `apprentice/capabilities.py` governs `23` registered capabilities across Waves `0`–`4`. Wave `0`–`3B` capabilities are live (`Tier S` stays scoped to Wave-2 1-file limits; `Tier M/L` unlock 2-slot `tasks=`, multi-file GPU reads, `include_git_diff`, multi-file diff critic, and bounded `30–80L` `apprentice_draft`); Wave `4` (`mode="map"`, `draft.large`, `deep=True`) fails closed with `status="wave_disabled"` and `0` backend probes. `APPRENTICE_WAVE_OVERRIDE=0|1|2|3A` provides instant rollback. |
| **Scalpel Tool Surface (`<= 26` Params)** | Wave `3B` exposes **4 orthogonal tools** (`apprentice_read`, `apprentice_draft`, `apprentice_review`, `apprentice_runtime`) totaling `[CALC: 7 + 7 + 5 + 5 = 24]` parameters. Permanent hard ceiling across all waves through Wave `4`: `<= 4` tools and `<= 26` schema parameters. |
| **Uniform `4 KB` (`4096 B`) Entry Floor** | `MIN_READ_FLOOR_BYTES = 4096` applies uniformly across `0-GPU` and GPU modes (`<= 4096 B` or `#L` slices return verbatim via `slice`; `.log` routes to `sieve`; empty `task` routes to `outline`; `>= 4096 B` tasks route to grounded GPU `answer` with zero-turn-loss `0-GPU` fallback). |
| **Modular Sealed-Template Tiers (`apprentice/tiers/`)** | `0-GPU`, `Tier S`, `Tier M`, and `Tier L` profiles, schemas, Arch-C span rules, critic prompts, draft prompts, hook routing hints, and inline contracts live in isolated `tier_*.py` modules. `BaseTierStrategy.__init_subclass__` raises `TypeError` if any subclass attempts to override `build_arch_c_system`, `build_review_1file_system`, or `build_draft_system`, ensuring mandatory untrusted-data, zero-secrets, and verbatim-grounding rules can never be stripped. |
| **Self-Tuning Loopback & Trust Boundary** | Auto-discovers loopback backends (`LM Studio :1234`, `Ollama :11434`, `llama.cpp :8080`, `APPRENTICE_API_URL`), detects `degraded_offload` (`size_vram / size < 85%`, `tg < 25.0 tok/s`, or `pp < 400.0 tok/s`), enforces `verify_grounded_items()` + `SPAN_TOO_WIDE` / `CLAMPED_LONG_SPAN` + deterministic Python summaries + `sanitize_untrusted_label()`, blocks raw HTTP curls in `PreToolUse`, and isolates custom validators to user-owned chmod permission (`0600`) `~/.config/apprentice/validators.json`. |

---

## 2. Prompt Token Ceilings & Module Map

Cloud-facing prompt surfaces remain strictly byte-capped (`plugin/rules/AGENTS.md <= 800 B`, `plugin/skills/apprentice/SKILL.md <= 2,300 B` in Wave `3B` / hard cap `3,500 B` through Wave `4`, `<= 26` MCP parameters). Recursive Python LOC (`10,500` lines) and per-tier module size (`<= 200` lines per `tier_*.py`) are tracked as **soft advisory review tripwires** so clarity and safety never yield to destructive code-golfing:

| Surface / Module | Responsibility | Policy / Ceiling |
| :--- | :--- | :---: |
| `plugin/rules/AGENTS.md` | Always-on `OFF`-default & Mid-Deep engagement gate (cloud prompt tax every turn) | **`<= 800 B` (hard)** |
| `plugin/skills/apprentice/SKILL.md` | On-demand Wave `0–3B` tool, draft & async hiding runbook | **`<= 2,300 B` W3B / `<= 3,500 B` (hard)** |
| `apprentice/mcp_stdio.py` | Pure-stdlib JSON-RPC 2.0 MCP stdio server (`24` Wave-3B params, `<= 26` max) | **`<= 26` params (hard)** |
| `apprentice/__init__.py`, `__main__.py` | Package version (`5.0.0`) & CLI (`mcp`, `hook`, `on`, `off`, `status`, `calibrate`, `read`, `draft`, `review`, `lifecycle`) | Standalone stdlib |
| `apprentice/capabilities.py` | `ENABLED_WAVE = "3B"`, `23`-capability Wave x Tier matrix, wave-filtered MCP schemas, inline contracts | Standalone stdlib |
| `apprentice/tiers/__init__.py`, `base.py` | `TIER_STRATEGIES` / `TIER_PROFILES` registry, frozen `TierProfileSpec`, `__init_subclass__` sealed security template | Sealed security base |
| `apprentice/tiers/tier_0gpu.py`, `tier_s.py`, `tier_m.py`, `tier_l.py` | Isolated `0-GPU`, `Tier S`, `Tier M`, and `Tier L` limits, schemas, task rules, hints & contracts | `<= 200` lines/tier *(soft advisory)* |
| `apprentice/extractors.py` | Wave-0 `0-GPU` deterministic AST/heading `outline` (`public_only`), OR-matched verbatim `extract`, log `sieve`, `#L` `slice` | Standalone stdlib |
| `apprentice/validators.py` | `< 250 ms` CPU checks, distilled `tests` runner, user-owned chmod permission (`0600`) `validators.json`, Stage-1 diff risk triage | Standalone stdlib |
| `apprentice/review_critic.py` | Wave `2–3A` opt-in 1-file & multi-file code diff GPU critic, `±3 L` hunk-proximity filter, diff-removed quote grounding | Standalone stdlib |
| `apprentice/draft_engine.py` | Wave-3B bounded `30–80L` file-grounded drafter, fail-closed single-shot context, secret scan, `smoke_cmd`, brand-new promote | Standalone stdlib |
| `apprentice/safety.py` | Loopback URL lock (`0.0.0.0` rejected), binary/CAD & secret firewalls, `.apprentice.json` loader | Standalone stdlib |
| `apprentice/backends.py` | Loopback auto-discovery, `classify_capability_tier()`, `degraded_offload` guard, 2-phase `calibrate`, lifecycle | Standalone stdlib |
| `apprentice/planner.py` | Structural chunker, scope breadcrumbs, 2-Law chunk/token budgets, roofline ETA guard | Standalone stdlib |
| `apprentice/grounding.py` | `raw_decode` JSON parser, `verify_grounded_items()`, `SPAN_TOO_WIDE`/`CLAMPED_LONG_SPAN`, fair hunk water-filling, single-source `slim_wire_dict()`, `sanitize_untrusted_label()` | Standalone stdlib |
| `apprentice/sprint.py` | Per-chunk slot-counting GPU gate (`gpu_gate.lock`), `submit_cpu` (`0` GPU slots), session-scoped `active_jobs/` | Standalone stdlib |
| `apprentice/read_pipeline.py` | Stateless Arch-C micro-prefilter, per-file `ALL_CAPS` constant hoisting, gap-aware chunk repack & bounded `outline_anchors` | Standalone stdlib |
| `apprentice/core.py` | Unified orchestration for `read`, `draft`, `review`, `runtime`, Arch-C chunk batching & diff critic dispatch | Standalone stdlib |
| `apprentice/hook.py` | Portable Antigravity + Claude Code hook adapter, Mid-Deep bar, `PreToolUse` HTTP guard, `vram_regime` flip detection, `[APPRENTICE READY]` wakeup | Standalone stdlib |
| `apprentice/` total Python (`rglob`) | Full standalone engine, modular tiers, MCP server & portable hooks | `<= 10,500` lines *(soft advisory)* |

See [`TIER_CAPABILITY_MATRIX.md`](TIER_CAPABILITY_MATRIX.md) for the full code-tested `23`-capability pass-through table and model-sizing cutoffs.
