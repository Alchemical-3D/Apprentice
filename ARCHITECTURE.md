# Apprentice Release `r1.2.0` — Architecture, Modular Tiers & Prompt Ceilings

## 1. Unified Pillar Matrix (`Wave 4 Active`)

Apprentice `r1.2.0` (`__version__ = "1.2.0"`) is a wave-gated, standalone, pure-Python `3.10+` stdlib local sidecar for **Mid-Deep cloud models** (`Neon`, `Carbon`, `Argon`, `Opus`, `Fable`) governed by `1. Accuracy & Truth > 2. Efficiency > 3. Data Safety > 4. Simplicity = Portability`:

| Governing Pillar | Architectural Treaty in Apprentice `r1.2.0` |
| :--- | :--- |
| **0-GPU Always-On + Mid-Deep Auto GPU** | `0-GPU` tools (`extract`, `outline`, `sieve`, `slice`, CPU `review`, `tests`, `validators`, and `mode="auto"`/`tasks=[auto]` `0-GPU` routing) are **ON from Turn 1** across all host models (`0` probes, `plugin/rules/AGENTS.md <= 800 B`). Local GPU defaults to **`auto`** (`APPRENTICE_GPU_GATE=auto\|ask\|off`): **ON Turn 1** for Mid-Deep hosts (`Neon`, `Carbon`, `Argon`, `Opus`, `Fable`) with automated Turn-1 (`_host_gate.json`) and mid-session `0-GPU` cut-off on fast/light hosts (`Hydrogen`, `Haiku`, `Sonnet`, `Flash`, `Mini`, `Orchestrator`) unless `user_confirmed=True`; auto-resumes on swap back to Mid-Deep unless explicitly paused via `action="0gpu"` (`action="off"` disables all hooks/GPU). |
| **Wave-Gated Capability Matrix** | `ENABLED_WAVE = "4"` in `apprentice/capabilities.py` governs `23` registered capabilities across Waves `0`–`4`. Wave `0`–`4` capabilities are live (`Tier S` stays scoped to Wave-2 1-file limits; `Tier M` runs 2-slot `tasks=`, multi-file GPU reads, `include_git_diff`, `<= 8`-file diff critic, and `30–80L` `apprentice_draft`; `Tier L` adds async-only exclusive `deep=True` reads/reviews, `<= 12`-file diff critic, and `<= 130L` brand-new drafts; `read.map` is deferred and fails closed with `0` backend probes). `APPRENTICE_WAVE_OVERRIDE=0|1|2|3A|3B` provides instant rollback. |
| **Scalpel Tool Surface (`<= 26` Params)** | Wave `4` exposes **4 orthogonal tools** (`apprentice_read`, `apprentice_draft`, `apprentice_review`, `apprentice_runtime`) totaling `26` (`8 + 7 + 6 + 5`) parameters—hitting the exact permanent hard ceiling across all waves (`<= 4` tools and `<= 26` schema parameters). |
| **Uniform `4 KB` (`4096 B`) Entry Floor** | `MIN_READ_FLOOR_BYTES = 4096` applies uniformly across `0-GPU` and GPU modes (`<= 4096 B` or `#L` slices return verbatim via `slice`; `.log` routes to `sieve`; empty `task` routes to `outline`; `>= 4096 B` tasks route to grounded GPU `answer` with zero-turn-loss `0-GPU` fallback). |
| **Modular Sealed-Template Tiers (`apprentice/tiers/`)** | `0-GPU`, `Tier S`, `Tier M`, and `Tier L` profiles, schemas, Arch-C span rules, critic prompts, draft prompts, hook routing hints, and inline contracts live in isolated `tier_*.py` modules. `BaseTierStrategy.__init_subclass__` raises `TypeError` if any subclass attempts to override `build_arch_c_system`, `build_review_1file_system`, or `build_draft_system`, ensuring mandatory untrusted-data, zero-secrets, and verbatim-grounding rules can never be stripped. |
| **Self-Tuning Loopback & Trust Boundary** | Auto-discovers loopback backends (`llama.cpp :8080`, `LM Studio :1234`, `Ollama :11434`, `APPRENTICE_API_URL`), detects `degraded_offload` (`size_vram / size < 85%`, `tg < 25.0 tok/s`, or `pp < 400.0 tok/s`), enforces `verify_grounded_items()` + `SPAN_TOO_WIDE` / `CLAMPED_LONG_SPAN` + deterministic Python summaries + `sanitize_untrusted_label()`, blocks raw HTTP curls in `PreToolUse`, and isolates custom validators to user-owned chmod permission (`0600`) `~/.config/apprentice/validators.json`. |

---

## 2. Prompt Token Ceilings & Module Map

Cloud-facing prompt surfaces remain strictly byte-capped (`plugin/rules/AGENTS.md <= 800 B`, `plugin/skills/apprentice/SKILL.md <= 2,300 B` / hard cap `3,500 B` through Wave `4`, `<= 26` MCP parameters). Recursive Python LOC (`<= 11,800` lines) and per-tier module size (`<= 200` lines per `tier_*.py`) are tracked as **soft advisory review tripwires** so clarity and safety never yield to destructive code-golfing:

| Surface / Module | Responsibility | Policy / Ceiling |
| :--- | :--- | :---: |
| `plugin/rules/AGENTS.md` | Always-on `0-GPU` Turn-1 signatures & Mid-Deep GPU opt-in gate (cloud prompt tax every turn) | **`<= 800 B` (hard)** |
| `plugin/skills/apprentice/SKILL.md` | On-demand Wave `0–4` tool, draft, `deep=True` & async hiding runbook | **`<= 2,300 B` target / `<= 3,500 B` (hard)** |
| `apprentice/mcp_stdio.py` | Pure-stdlib JSON-RPC 2.0 MCP stdio server (`26` Wave-4 params, `<= 26` max; `16 MiB` fail-closed frame cap; Turn-1 GPU gate) | **`<= 26` params (hard)** |
| `apprentice/__init__.py`, `__main__.py` | Package version (`1.2.0` / `r1.2.0`) & CLI (`mcp`, `hook`, `on`, `0gpu`, `off`, `status`, `calibrate`, `read`, `draft`, `review`, `lifecycle`) | Standalone stdlib |
| `apprentice/capabilities.py` | `ENABLED_WAVE = "4"`, `23`-capability Wave x Tier matrix, wave-filtered MCP schemas, inline contracts | Standalone stdlib |
| `apprentice/tiers/__init__.py`, `base.py` | `TIER_STRATEGIES` / `TIER_PROFILES` registry, frozen `TierProfileSpec`, `__init_subclass__` sealed security template | Sealed security base |
| `apprentice/tiers/tier_0gpu.py`, `tier_s.py`, `tier_m.py`, `tier_l.py` | Isolated `0-GPU`, `Tier S`, `Tier M`, and `Tier L` limits, schemas, task rules, hints & contracts | `<= 200` lines/tier *(soft advisory)* |
| `apprentice/extractors.py` | Wave-0 `0-GPU` deterministic AST/heading `outline` (`public_only`), OR-matched verbatim `extract`, log `sieve`, `#L` `slice` | Standalone stdlib |
| `apprentice/validators.py` | `< 250 ms` CPU checks, distilled `tests` runner (`-s`/`--start-directory` containment, Windows quote/path normalization), user-owned chmod (`0600`) `validators.json`, Stage-1 diff risk triage | Standalone stdlib |
| `apprentice/review_critic.py` | Wave `2–4` opt-in 1-file, multi-file (`M<=8f`, `L<=12f`) & Tier L async `deep=True` (`<=4f`) code diff GPU critic, `±3 L` hunk-proximity filter, diff-removed quote grounding | Standalone stdlib |
| `apprentice/draft_engine.py` | Wave `3B–4` bounded `30–80L` (`Tier M`) / `<= 130L` (`Tier L`) file-grounded drafter, fail-closed single-shot context, secret scan, `smoke_cmd`, brand-new promote | Standalone stdlib |
| `apprentice/safety.py` | Loopback URL lock (`0.0.0.0` rejected), binary/CAD & secret firewalls, `.apprentice.json` loader | Standalone stdlib |
| `apprentice/backends.py`, `backend_probes.py`, `gpu_probe.py` | Loopback auto-discovery, Router Mode / `llama-swap` probes, cross-OS GPU/VRAM telemetry (NVIDIA, Metal, Windows `winreg`, Linux DRM), `classify_capability_tier()`, `degraded_offload` guard, 2-phase `calibrate`, lifecycle | Standalone stdlib |
| `apprentice/planner.py` | Structural chunker, scope breadcrumbs, 2-Law chunk/token budgets, roofline ETA guard | Standalone stdlib |
| `apprentice/grounding.py` | `raw_decode` JSON parser, `verify_grounded_items()`, `SPAN_TOO_WIDE`/`CLAMPED_LONG_SPAN`, pre-slice secret redaction, `py`/`py.exe` `smoke_cmd` allowlist, fair hunk water-filling, `slim_wire_dict()`, `sanitize_untrusted_label()` | Standalone stdlib |
| `apprentice/sprint.py` | Per-chunk slot-counting GPU gate (`gpu_gate.lock`), `submit_cpu` (`0` GPU slots), session-scoped `active_jobs/` | Standalone stdlib |
| `apprentice/read_pipeline.py` | Stateless Arch-C micro-prefilter, per-file `ALL_CAPS` constant hoisting, gap-aware chunk repack & bounded `outline_anchors` | Standalone stdlib |
| `apprentice/core.py` | Unified orchestration for `read`, `draft`, `review`, `runtime`, Arch-C chunk batching & diff critic dispatch | Standalone stdlib |
| `apprentice/hook.py` | Portable Antigravity + Claude Code hook adapter, Mid-Deep bar, `PreToolUse` HTTP guard, `vram_regime` flip detection, `[APPRENTICE READY]` wakeup | Standalone stdlib |
| `apprentice/` total Python (`rglob`) | Full standalone engine, modular tiers, MCP server & portable hooks | `<= 11,800` lines *(soft advisory)* |

See [`TIER_CAPABILITY_MATRIX.md`](TIER_CAPABILITY_MATRIX.md) for the full code-tested `23`-capability pass-through table and model-sizing cutoffs.
