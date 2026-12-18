# Apprentice Release `r1.3.0` — Tier Capability & Gate Matrix (`0-GPU` / `S` / `M` / `L`)

> **Governing Priority Law**: `1. Accuracy & Truth > 2. Efficiency > 3. Data Safety > 4. Simplicity = Portability`
> **4 Core Goals**: `1. Reduce Quota Usage -> 2. Provide Accuracy Support -> 3. Help With Simple Tasks -> 4. Agile-Sprint Parallelism`
> **Authoritative Code Owners**: `apprentice/capabilities.py`, `apprentice/tiers/base.py`, `apprentice/tiers/tier_0gpu.py`, `apprentice/tiers/tier_s.py`, `apprentice/tiers/tier_m.py`, `apprentice/tiers/tier_l.py`, `apprentice/backends.py`, `apprentice/planner.py`, `apprentice/review_critic.py`, `apprentice/core.py`, `apprentice/hook.py`

This parallel architecture document defines **exact model-sizing cutoffs**, **hard resource bounds**, and **what does and does not pass through every tier gate** across Waves `0` through `4`. Unit tests in `tests/test_wave2_tier_cutoffs_and_matrix.py` enforce parity between this specification and runtime code so neither can silently drift.

---

## 1. Model Sizing Cutoffs & Tier Resource Ceilings

Apprentice classifies any 100%-VRAM-resident local model portably from live backend metadata (`params_string`, `context_length`, `kv_is_unified`, `size_vram/size`, and EMA speed) without hardcoded GPU or vendor tables (`classify_capability_tier()` in `apprentice/backends.py`):

| Dimension | `0-GPU` *(Offline / Unloaded)* | `Tier S` *(Compact `8 GB` VRAM)* | `Tier M` *(Workhorse)* | `Tier L` *(Powerhouse)* | `degraded_offload` *(CPU Layer Offload)* |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Classification Cutoff** | No reachable loopback backend, or no loaded model | `ctx <= 12,288` **OR** `total_b <= 9.0` **OR** (`total_b is None` and `ctx <= 16,384`) | Default when `total_b > 9.0` and `ctx > 12,288`, below `Tier L` bar (includes small-active MoEs `< 30B` such as `26B-A4B` even at `65K+` ctx) | `total_b >= 30.0` @ `ctx >= 49,152` **OR** (`total_b >= 27.0` and **not** small-active MoE `<= 6B` active) @ `ctx >= 65,536` | **Call 0**: explicit backend `size_vram / size < 85%` (overridable by live `calibrate`/EMA speed proof on unified-memory APUs)<br>**Live EMA (`>= 2` samples)**: `tg < 25.0 tok/s` **OR** `pp < 400.0 tok/s` (recovers only when `tg >= 28.0` and `pp >= 450.0`) |
| **Example 100%-VRAM Models** | Pure Python `3.10+` stdlib | `4B–8B` Q4 (`gemma-4-E4B`, `Qwen3-4B`, `Qwen3-8B`, `Llama-3.1-8B`), or any model capped `<= 12K` ctx | `12B–26B` (`gemma-4-12B`, `gpt-oss-20B`, `gemma-4-26B-A4B`, `Qwen3.8-27B @ <=49K`) | `>= 30B @ >= 49K` (`Qwen4-35B-A3B`, `Qwen3-Coder-30B-A3B`, `Nemotron-3-Nano-30B-A3B`, `GLM-4.7-Flash`) or `>= 27B` dense @ `>= 65K` (`Qwen3.8-27B @ 65K+`, `Qwen3-32B`) | Any model spilling layers into host RAM (e.g., `35B` Q4 exceeding GPU VRAM) |
| **Auto-Discovered `max_slots`** | `0` GPU *(CPU pool)* | **`1`** *(hard tier cap)* | **`<= 2`** *(hard tier cap; never auto-promoted past `2`)* | **`<= 3`** *(hard tier cap; explicit `APPRENTICE_SLOTS` still allowed up to `4`)* | **`1`** *(hard-locked)* |
| **Read Entry Floor** | **`>= 4,096 B`** *(uniform standard reads)* | **`>= 4,096 B`** *(uniform standard reads)* | **`>= 4,096 B`** *(standard reads; `include_git_diff=True` routes via `read.git_diff` — read known `<4 KB` natively)* | **`>= 4,096 B`** *(standard reads; `include_git_diff=True` routes via `read.git_diff` — read known `<4 KB` natively)* | **`>= 4,096 B`** *(`0-GPU` only)* |
| **Max Read Chunks (`Arch-C`)** | N/A (`0-GPU`) | **Prefilter-First (`>=2` ch)**: `<= 3` targeted (`<= 25s` sync / async ETA guard) · `<= 2` untargeted · `repack_chunk_tokens=18,000` (auto-clamped to live ctx) · `mode="auto"` overflow degrades to `0-GPU` (`0` wasted turns) | `<= 32` chunks *(Prefilter-First `>=2` ch)* | `<= 32` chunks *(Prefilter-First `>=2` ch)* | Blocked (`auto` → `0-GPU extract`) |
| **Review Diff / Untracked Caps** | Diff preview `4,000` chars (`0-GPU`) | Diff `65,536 B` · Untracked per-file `16,384 B` / total `49,152 B` | Diff `163,840 B` · Untracked per-file `32,768 B` / total `131,072 B` | Diff `327,680 B` · Untracked per-file `65,536 B` / total `262,144 B` | `0-GPU` CPU checks only |
| **Local `deep=True` (`allow_deep`)** | `False` | `False` (`handoff_to_cloud`) | `False` (`handoff_to_cloud`) | `True` *(Wave 4 ONLY)* | `False` (`handoff_to_cloud`) |
| **Hook Second-Eyes Nudges** | OFF | **OFF** | ON *(Wave `3A+`)* | ON *(Wave `3A+`)* | OFF |

---

## 2. Capability Pass-Through Matrix (`23` Capabilities Across Waves `0`–`4`)

Every capability is gated fail-closed in two steps: **Wave Gate (`cur_wave >= min_wave`, else `status="wave_disabled"` with `0` backend probes)** → **Tier & VRAM Gate (`status="handoff_to_cloud"`, except `read.auto` which degrades loudly to `0-GPU extract`)**.

| Capability | Wave | Tool / Mode | `0-GPU` | `Tier S` | `Tier M` | `Tier L` | `degraded` | Notes & Guardrails |
| :--- | :-: | :--- | :-: | :-: | :-: | :-: | :-: | :--- |
| `read.outline` | `0` | `apprentice_read(mode="outline")` | PASS | PASS | PASS | PASS | PASS | Deterministic AST/heading/JSON map & directory/glob outlines (`<= 40` files, `0` GPU); never pair with `extract` on same file |
| `read.extract` | `0` | `apprentice_read(mode="extract")` | PASS | PASS | PASS | PASS | PASS | Verbatim disk blocks, IDF stopword pruning, 1-call multi-file & directory/glob batching (`>= 4 KB`, `<= 7,500 B` dir wire cap) |
| `read.sieve` | `0` | `apprentice_read(mode="sieve")` | PASS | PASS | PASS | PASS | PASS | High-recall log/traceback distiller (`>= 4 KB`) + automatic `PostToolUse` noisy-output sieve (`<= 1,800 B` wire digest, `0` heavy imports) |
| `read.slice` | `0` | `apprentice_read(mode="slice")` | PASS | PASS | PASS | PASS | PASS | Exact `#Lstart-Lend` & `<= 4 KB` verbatim passthrough (`1 ms`) |
| `review.cpu` | `0` | `apprentice_review(focus="")` | PASS | PASS | PASS | PASS | PASS | `< 250 ms` AST/JSON syntax, secret scan, and real-line `@@ +new @@` diff preview |
| `review.tests` | `0` | `apprentice_review(focus="tests[:...]")` | PASS | PASS | PASS | PASS | PASS | Allowlisted `unittest`/`pytest` distilled to `<= 250 B` PASS receipt or surgical tracebacks |
| `review.validators` | `0` | `apprentice_review(focus="validators[:...]")` | PASS | PASS | PASS | PASS | PASS | Strictly user-owned chmod permission (`0600`) `~/.config/apprentice/validators.json` (`0` repo `.apprentice.json` RCE) |
| `runtime.control` | `0` | `apprentice_runtime(on\|0gpu\|off\|status)` | PASS | PASS | PASS | PASS | PASS | `0-GPU` Always-On + Mid-Deep Auto GPU (`APPRENTICE_GPU_GATE=auto\|ask\|off`, Light/Fast auto-cutoff); `action="on"` returns inline contract (`0gpu` pauses GPU only at Wave 1+; `off` disables all; degraded-offload emits `0-GPU` contract + `calibrate` hint & ledger tag) |
| `read.answer` | `1` | `apprentice_read(mode="answer")` *(1-file)* | BLOCK | PASS (`<=3` PF targeted / `<=2` untargeted) | PASS | PASS | BLOCK | Grounded Arch-C span-locator (deterministic verification oracle); `0-GPU` granular micro-prefilter (`~4.5K` tok) + cross-chunk `ALL_CAPS` constant preservation + tier repack (`S: 18K` auto-clamped to live ctx, `M: 18K`, `L: 24K`) runs BEFORE Tier S cap + ETA guard; untargeted partial/`>=24KB` code reads append `<2ms` AST `outline_anchors` |
| `read.auto` | `1` | `apprentice_read(mode="auto")` *(1-file)* | PASS (`0-GPU` FB) | PASS (`0-GPU` overflow FB) | PASS | PASS | PASS (`0-GPU` FB) | Structural Arch-B router (`<=4KB/#L->slice`, `.log->sieve`, empty task->`outline`, else `answer` w/ zero-turn-loss `0-GPU extract`/`outline` fallback) |
| `runtime.calibrate` | `1` | `apprentice_runtime(action="calibrate")` | BLOCK | PASS | PASS | PASS | PASS | Salted 2-phase decode+prefill probe; allowed on `degraded_offload` to verify recovery (fail-closed on timeout/slow decode) |
| `read.async` | `2` | `apprentice_read(..., async_job=True)` | PASS (`0-GPU` instant) | PASS (`<=3` PF targeted, 1-slot) | PASS (1-slot) | PASS (1-slot) | BLOCK* | Wave 2 per-chunk 1-slot FIFO (`priority=1`, foreground `priority=0` sync preempts cleanly between chunks; `has_running_gpu_jobs()` protects lifecycle); overlap other work before `collect` (`*auto` degrades to `0-GPU` instant) |
| `runtime.async_pool` | `2` | `apprentice_runtime(collect\|jobs)` | PASS | PASS | PASS | PASS | PASS | Session-scoped `active_jobs/` state + `submit_cpu` (`0` GPU slot contention for `tests`/`validators`) + `[APPRENTICE READY]` wakeup |
| `runtime.lifecycle` | `2` | `apprentice_runtime(start\|load\|unload\|stop)` | PASS | PASS | PASS | PASS | PASS | Opt-in `APPRENTICE_CMD_*` env-only (`user_confirmed=True`, redacted output, `stdin=DEVNULL`, exclusive `gpu_gate.lock` + running-job guard); `start`/`load` returns refreshed tier contract |
| `review.gpu_1file` | `2` | `apprentice_review(focus="gpu"\|"critic")` *(1-file diff)* | BLOCK* | PASS (`<=80L & <=8KB`) | PASS (`<=160KB`) | PASS (`<=320KB`) | BLOCK* | Declarative `TIER_PROFILES` critic + target-file diff scoping + Stage-1 `0-GPU` Risk-Triage + `±3L` Hunk-Proximity + diff-removed quote grounding (`*`exceeding scope/offline/degraded returns inline `<250ms` `cpu_checks` + diff, `0` wasted turns; physically validated on `E4B_8K`/`16K` at `0%` clean FP & `100%` VRF) |
| `read.tasks` | `3A` | `apprentice_read(tasks=[...])` | BLOCK | BLOCK | PASS (`<=2` slots) | PASS (`<=3` slots) | BLOCK | Multi-slot parallel fan-out; requires `>= 2` slots (`Tier M <= 80 KB`; `Tier L <= 160 KB` / `9,600 B` wire) |
| `read.multi_file_gpu` | `3A` | `apprentice_read(files=[2+], mode="auto"\|"answer")` | BLOCK | BLOCK (`auto->extract`) | PASS | PASS | BLOCK | Semantic multi-file GPU reads (`Tier S` `auto` degrades to `0-GPU extract` in `2.5 ms`) |
| `read.git_diff` | `3A` | `apprentice_read(include_git_diff=True)` | BLOCK | BLOCK | PASS | PASS | BLOCK | Combined file + git diff GPU reads (`Tier M`/`L` only) |
| `review.gpu` | `3A` | `apprentice_review(focus="gpu")` *(2+ file diff)* | BLOCK | BLOCK | PASS (`<=8f`) | PASS (`<=12f` W4) | BLOCK | Multi-file diff critique (`Tier M <= 8` files, `Tier L <= 12` files in Wave `4`); supports compound `focus="gpu+tests+validators"` in 1 parallel call (`12–16 KB` dynamic wire envelope) |
| `draft.bounded` | `3B` | `apprentice_draft` *(file-grounded `30–80L`)* | BLOCK | BLOCK *(future W3B R2 lane)* | PASS (`30–60L` sweet spot; `60–80L` async) | PASS (`<=80L`) | BLOCK | Strictly file-grounded tests/fixtures/templates/tools (`ast.parse + smoke_cmd` validation; active in Wave `3B+`) |
| `read.map` | `4` | `apprentice_read(mode="map")` | BLOCK | BLOCK | BLOCK | DEFERRED | BLOCK | Permanently deferred for Wave `4` (`0-GPU outline` + `extract` + `auto` cover structural lookups faster without full-file LLM latency); omitted from MCP enum and fails closed with `0` probes |
| `draft.large` | `4` | `apprentice_draft` *(`<=130L`)* | BLOCK | BLOCK | BLOCK | PASS (`<=130L`) | BLOCK | Large brand-new drafts (`Tier L` Wave `4` only; `draft_max_out=4096`, `async_job=True` for `>100L`; anti-overwrite & deterministic smoke oracle enforced) |
| `deep` | `4` | `deep=True` (`read` / `review`) | BLOCK | BLOCK | BLOCK | PASS (async-only) | BLOCK | Hard async-only exclusive reasoning (`Tier L` Wave `4` only; sync rejects w/ `status="async_required"` & `0` probes; `deep_max_input_tokens=28,000`, deep review `<= 4` files; cloud Mid-Deep host handles deep reasoning on `Tier S`/`M`) |

---

## 3. Architectural Invariants (Non-Negotiable Across All Waves)

1. **Uniform `4 KB` Entry Floor (`MIN_READ_FLOOR_BYTES = 4096`)**: Never introduce sweeping `> 4 KB` GPU walls. Per-function floor adjustments require item-by-item empirical justification.
2. **Strict `Add -> Verify -> Test -> Expand -> Repeat`**: Every wave stays sealed behind `ENABLED_WAVE` until unit (`R1`), local multi-tier (`R2`), adversarial, and live paired cloud (`R3`) validation pass.
3. **Zero Unvalidated Tier Promotion**: Auto-discovered concurrency never exceeds tier caps (`S <= 1`, `M <= 2`, `L <= 3`); small-active MoEs `< 30B` (`<= 6B` active) stay `Tier M` regardless of context window; partial CPU layer offload (`size_vram / size < 85%`) fails closed on Call 0 unless live `calibrate`/EMA proves full-VRAM speed.
4. **Hard Cloud-Surface Ceilings & Simplicity (`4` Tiers Only)**: `plugin/rules/AGENTS.md <= 3,500 B` (hard cap, parity with Homunculus), `<= 4` MCP tools / `<= 26` total parameters (permanent), `plugin/skills/apprentice/SKILL.md <= 1,800 B` (Wave `0–1`) / `<= 2,300 B` target (Wave `2–4`, hard cap `3,500 B` Waves `2–4`), pure Python `3.10+` stdlib only. Never split into brittle `S1`/`S2` sub-tiers or redundant `focus="auto"` modes.
5. **Mandatory Per-Stage Oracle-Class & Function Cross-Cutting Deep Dive**: At the end of every development stage where workload routing depends on model size (Waves `2`, `3A`, `3B`, `4`), separate every duty by **Oracle Class** (`0-GPU Deterministic` vs `Class-1 Hard-Oracled GPU` vs `Class-2 Un-Oracled Semantic Judgment`) and **individual function**, benchmark quota & latency across tiers individually, and never apply blanket tier patch-outs that leave verified performance or efficiency on the table.
