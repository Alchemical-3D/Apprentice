# Deferred Host-Specific & Workstation-Only Optimizations Ledger

> **Charter Rule (Option-A Pure Portable Core):**
> Apprentice's core runtime, hooks, and MCP/CLI surface remain **100% portable, pure Python 3.10+ stdlib, OS-agnostic, and host-agnostic**.
>
> Any optimization that depends on host-internal quirks (e.g., Antigravity/Claude JSONL transcript schemas, `dialect == "agy"` `overwriteResult`, `/brain/` workspace conventions, or single-workstation local GPU heuristics) is **investigated, measured, and logged here** rather than coupled into Core. Each item records its exact mechanism, baseline ROI/receipts, portability blocker, and clean post-rebuild re-entry criteria (e.g., as an opt-in host adapter or plugin extension after the portable core rebuild completes).

---

## Ledger Schema

Each deferred entry MUST document:
1. **ID & Legacy Source:** Exact legacy module/symbol(s) from `pre-rebuild-r1.4-baseline` (`be765b3`).
2. **Underlying Mechanism:** What it actually did at runtime.
3. **Portability Audit Verdict:** Why it cannot be expressed 100% portably in Core (or what portable subset was promoted to Core).
4. **Baseline ROI & Empirical Receipts:** Measured token/turn/latency impact at `be765b3` (including known caveats or regressions).
5. **Re-Entry Criteria (Post-Rebuild):** Conditions under which it may return as a cleanly separated, opt-in host adapter without polluting Core.

---

## Deferred Entries

### `DEF-01` — Antigravity `10,240 B` Inline MCP Spill-Cliff Budget (`INLINE_SOFT_TARGET_BYTES = 9,600`)
1. **ID & Legacy Source:** `DEF-01` — `apprentice/wire_budget.py` (`INLINE_SOFT_TARGET_BYTES = 9_600`, `inline_soft_wire_cap_bytes()`, two-regime `n <= 2` split in `soft_read_char_budget()`), `apprentice/read_pipeline.py` (`build_bounded_outline_anchors` ceiling), `apprentice/core.py` & `apprentice/mcp_stdio.py` (`inline_soft_wire_cap_bytes` dispatch) from `pre-rebuild-r1.4-baseline` (`be765b3`).
2. **Underlying Mechanism:** Capped 1–2 file `extract`/`slice`/`answer` responses at a hardcoded `9,600 B` wire ceiling (leaving `640 B` margin below Antigravity's empirically observed `10,240 B` / `10 KiB` inline MCP tool-output spill threshold) to avoid spilling 1–2 file MCP payloads to disk (`output.txt`) in Antigravity's UI, while jumping discontinuously to `12,000–24,000 B` for `>= 3` files/tasks/reviews.
3. **Portability Audit Verdict:** **Deferred from Core (portable env override promoted).**
   - The `10,240 B` spill cliff is an Antigravity host UI implementation detail not shared by Claude Code, Cursor, generic MCP clients, or headless CLI consumers.
   - Multi-vector empirical sweeps in Sub-Phase `3.4` proved that capping single-file reads at `8,800–9,600 B` artificially truncates realistic `50–88 KB` code reads (e.g., `apprentice/core.py` live Tier-L GPU `answer` natural wire `10,992 B` and `10`-file batch `extract` natural wire `11,006 B`), dropping blocks and forcing 2-turn follow-up retries (`-2,884` net tokens lost on `core.py` vs `12,000 B`).
   - **Portable Core replacement:** Unified linear dynamic wire budget (`12,000 B` single-file base, `+3,000 B` per additional file/task up to `24,000 B`; `12,000–16,000 B` for compound reviews) plus standard portable override **`APPRENTICE_WIRE_CAP_BYTES`** (clamped `4,096–65,536 B`). Antigravity users who want strict `< 10 KiB` inline rendering can simply export `APPRENTICE_WIRE_CAP_BYTES=9600` in their MCP config with zero host-specific code in Core.
4. **Baseline ROI & Empirical Receipts:** On Antigravity specifically, keeping 1–2 file reads `<= 9,600 B` prevented an extra `read_file(output.txt)` turn whenever a 1–2 file read fell in the `9.6–12.0 KB` window (`~1` turn saved on Antigravity), at the trade-off of `coverage="partial"` truncation on `10–12 KB` single-file reads (`backends.py` `single_code_lookup` `9,430 B` `partial` at `be765b3` vs `complete` at `12,000 B` portable cap).
5. **Re-Entry Criteria (Post-Rebuild):** May return post-rebuild solely as an opt-in Antigravity host adapter / MCP preset passing `APPRENTICE_WIRE_CAP_BYTES=9600` (or client-negotiated MCP capability metadata if the MCP spec standardizes inline payload budgets) without re-introducing host-specific constants into `apprentice/wire_budget.py`.

---

### `DEF-02` — Host-Specific JSONL Transcript Delta Scraper & Behavioral Nudge Engine (`_hook_transcript.py`)
1. **ID & Legacy Source:** `DEF-02` — `apprentice/_hook_transcript.py` (`748` LOC: `scan_transcript_delta`, `is_spilled_mcp_tool_output`, `is_exempt_read`, `is_substantial_draft`, `_extract_transcript_usage`, `_replay_code_edit_timeline`) and legacy `apprentice/hook.py` behavioral nudge / compaction-recap / pagination-breaker / second-eyes / parallel-hint subsystems from `pre-rebuild-r1.4-baseline` (`be765b3`).
2. **Underlying Mechanism:** Incrementally tailed host-private JSONL conversation transcripts (`transcriptPath`/`transcript_path`), parsing undocumented Antigravity (`PLANNER_RESPONSE`, `USER_INPUT`, `CHECKPOINT`, `/brain/`, `.gemini/`) and Claude Code (`assistant`, `compact_boundary`) records to track native reads/edits/test runs, inject mid-turn behavioral nudges (`[APPRENTICE NUDGE]`, `[APPRENTICE SECOND-EYES]`, `[APPRENTICE PAGINATION BREAKER]`, `[APPRENTICE PARALLEL HINT]`, `[APPRENTICE RESEARCH HINT]`), detect context compaction, scrape cloud token usage, and infer MCP `SES-*`/`SPR-*` IDs.
3. **Portability Audit Verdict:** **Deferred from Core (proactive rule/skill contracts + portable local telemetry promoted).**
   - Depends directly on undocumented, host-private transcript JSONL schemas and host path conventions (`/brain/`, `.gemini/antigravity`) unavailable in Cursor, generic MCP clients, or headless CLI runs, and brittle against host schema updates.
   - Importing `_hook_transcript.py` transitively pulled `review_engine.py` into every `PreInvocation` hook process (`112` `sys.modules` / `11` `apprentice.*` modules / `~53 ms` per step).
   - **Portable Core replacement:** Apprentice's own local `telemetry.jsonl` reader/summarizer and cloud weighted-token math are promoted into pure Layer-1 `apprentice/telemetry.py`, while proactive offload behavior moves cleanly to unambiguous `plugin/rules/AGENTS.md` and `plugin/skills/apprentice/SKILL.md` contracts (Sub-Phase `3.8`).
4. **Baseline ROI & Empirical Receipts:** At `be765b3` (`extras/benchmarks/PUBLISHED_METRICS.json`, `live_cloud_e2e_v4`), session telemetry binding and workflow nudging accompanied `-31.6%` to `-43.0%` billed WTok5x cloud reductions across multi-turn E2E runs, but required heavy transcript-spoof hardening and carried empirical misfires (draft nudges were already disabled in `hook.py` at `be765b3` after A/B showed `+47–72%` WTok5x regression on 30–80L draft delegation).
5. **Re-Entry Criteria (Post-Rebuild):** May return post-rebuild strictly as an opt-in, host-specific adapter outside Core only if a host exposes a versioned, documented conversation-metrics hook API without filesystem JSONL transcript scraping.

---

### `DEF-03` — `PostToolUse` Shell & Log-Read Output Interception / Antigravity `overwriteResult` (`post_tool_sieve.py`)
1. **ID & Legacy Source:** `DEF-03` — `apprentice/post_tool_sieve.py` (`950` LOC: `evaluate_post_tool_use`, `evaluate_post_tool_read_sieve`, `resolve_agy_step_output_path`, `format_post_tool_output`, `build_post_tool_digest`, `_record_cmd_failure_streak` loop breaker) from `pre-rebuild-r1.4-baseline` (`be765b3`).
2. **Underlying Mechanism:** Intercepted `PostToolUse` on `run_command`/`Bash` and large (`.log`/`.jsonl`/`.out`/`.txt` `>= 16 KiB`) `read_file`/`view_file` calls, reading Antigravity's private `.system_generated/steps/<N>/output.txt` inside `artifactDirectoryPath` and returning host-proprietary `{"overwriteResult": digest}` on Antigravity (or non-overwriting `hookSpecificOutput.additionalContext` on Claude Code), plus tracking 3-streak identical-error loop-breaker digests on disk.
3. **Portability Audit Verdict:** **Deferred from Core (100% portable 0-GPU log-sieve engine retained in `extractors.py` and `cli_headless.py`).**
   - `overwriteResult` and `.system_generated/steps/<N>/output.txt` are Antigravity-proprietary internals that cannot be expressed portably; Claude Code does not support overwriting tool output via `PostToolUse`, and Cursor/generic MCP hosts lack this hook contract entirely.
   - Added `39.0–44.5 ms` wall time and `7–8` `apprentice.*` module imports (`safety`, `post_tool_sieve`) on every shell/read `PostToolUse` event.
   - **Portable Core replacement:** The underlying 100% portable 0-GPU log-sieve algorithm (`sieve_log_bytes` / `sieve_log_text`) remains intact in `apprentice/extractors.py` (`apprentice_read(mode='sieve')`) and `apprentice digest` (`apprentice/cli_headless.py`), while portable `hook.py` returns instant `{}` on `PostToolUse` (`3` `apprentice.*` modules / `~27 ms`).
4. **Baseline ROI & Empirical Receipts:** At `be765b3` (`extras/benchmarks/PUBLISHED_METRICS.json`, `proactive_core5_overlay` commit `68ba4c3`), `C02` PostToolUse auto-sieve contributed to `-84.6%` to `-88.0%` day-to-day wire reductions on verbose shell failures on Antigravity specifically, at the cost of `950` LOC of host-dialect, step-file path-traversal, and FIFO-hardening code plus non-overwriting asymmetry on Claude Code.
5. **Re-Entry Criteria (Post-Rebuild):** May return post-rebuild strictly as a cleanly separated, opt-in Antigravity host adapter calling Core's portable `apprentice.extractors.sieve_log_bytes()` without re-introducing `overwriteResult` or step-file paths into `apprentice/`.

---

### `DEF-04` — Background Post-Edit Local-GPU Shadow Critic Daemon & Stop-Gate Alerts (`shadow_critic.py`)
1. **ID & Legacy Source:** `DEF-04` — `apprentice/shadow_critic.py` (`793` LOC: `enqueue_shadow_critic`, `run_shadow_critic_worker`, `pop_shadow_critic_alert`, `evaluate_shadow_critic_stop`, `run_shadow_worker_cli`, and hidden CLI entrypoint `python3 -m apprentice _shadow-critic`) from `pre-rebuild-r1.4-baseline` (`be765b3`).
2. **Underlying Mechanism:** On `PostToolUse(edit_file|write_file|Edit|Write)`, spawned a detached background Python worker that coalesced edited git-tracked code files (excluding `/brain/`, `.gemini/`, `.claude/`, `.cursor/`), ran local-GPU `run_review(focus='gpu')` after a debounce delay, and surfaced `[SHADOW CRITIC ALERT]` via subsequent `PreInvocation` or `Stop` hook injections.
3. **Portability Audit Verdict:** **Deferred from Core (explicit portable async `apprentice_review` retained).**
   - Coupled to workstation-dedicated local GPU assumptions, host-specific edit tool matchers (`edit_file`/`write_file`/`Edit`/`Write`), host `Stop` hook semantics, and hidden `_shadow-critic` daemon lifecycle management; added `44.5 ms` and `8` `apprentice.*` modules to every edit `PostToolUse` call and created a circular import cycle (`_hook_state <-> shadow_critic`).
   - **Portable Core replacement:** Explicit `apprentice_review(repo=..., focus='gpu', async_job=True)` (and compound `focus='gpu+tests:...'`) provides identical verified diff review across every host and OS without hidden background daemons or GPU contention surprises.
4. **Baseline ROI & Empirical Receipts:** Added in `r1.4` push-hooks (`be765b3`) to surface edit-time defects automatically; sealed benchmarks at `be765b3` (`rework_23f4f56_b60_swift_iq3s_26v_n3.json` and `rework_1e92f12_dualgpu_swift_iq3s_26v_n3.json`) already prove `100.0%` bug recall and `0.0%` clean false positives through explicit portable `apprentice_review(focus='gpu')`.
5. **Re-Entry Criteria (Post-Rebuild):** May return post-rebuild as an opt-in workstation daemon extension (`APPRENTICE_SHADOW_CRITIC=1`) outside Core invoking the public `apprentice review --focus gpu` CLI/API cleanly.

---

### `DEF-05` — Speculative Turn-0 Prompt Pre-Warm (`turn0_prewarm.py`)
1. **ID & Legacy Source:** `DEF-05` — `apprentice/turn0_prewarm.py` (`474` LOC: `build_turn0_prewarm`, `has_prewarm_signal`, `_inline_single_symbol_excerpt`, `_bounded_compact_diff_block`) from `pre-rebuild-r1.4-baseline` (`be765b3`).
2. **Underlying Mechanism:** On Turn 0 (`invocationNumber == 0` in Antigravity or `UserPromptSubmit` in Claude Code), regex-extracted filenames and code identifiers from raw user prompts (`lastUserInput`/`prompt`), walked `workspacePaths` to resolve unique basenames, and injected up to `3,800 B` of speculative symbol excerpts or `2,800 B` of `git diff` into the Turn-0 system prompt within a `45 ms` wall budget.
3. **Portability Audit Verdict:** **Deferred from Core.**
   - Relies on Antigravity-specific `invocationNumber == 0` / `workspacePaths` / `lastUserInput` payload keys and speculative filesystem/git I/O during hook startup.
   - Partial outline pre-warms had already been disabled in `turn0_prewarm.py` because speculative pre-warm snippets suppressed structured `apprentice_read` calls.
   - **Portable Core replacement:** Direct 0-GPU `apprentice_read(mode='extract'|'outline')` returns exact verified blocks in `1–10 ms` across all hosts with zero speculative hook overhead.
4. **Baseline ROI & Empirical Receipts:** Added in `r1.4` (`be765b3`) to save ~1 exploratory turn on single-file single-symbol prompts, at the cost of `474` LOC of regex/basename heuristics and up to `45 ms` Turn-0 hook latency on every matching prompt, with `0` benefit on multi-file or conceptual tasks.
5. **Re-Entry Criteria (Post-Rebuild):** May return post-rebuild only as an opt-in host extension driven by explicit host IDE open-buffer metadata rather than prompt-string regex scraping.

---

### `DEF-06` — Host-Dialect Hook Serializers (`injectSteps`/`user_markdown`), Split Fast-Path Shim & `/compact` Hints (`_hook_state.py`, `hook_fastpath.py`, legacy `hook.py`)
1. **ID & Legacy Source:** `DEF-06` — `apprentice/_hook_state.py` (`289` LOC: `format_hook_output` `dialect == "agy"` `injectSteps`/`metadata.user_markdown` & `decision`/`hookSpecificOutput` branching, `COMPACT_*` constants), `apprentice/hook_fastpath.py` (`316` LOC: `try_fast_session_start`, `try_fast_midturn_noop`, `run_hook_cli_fast`), and legacy `apprentice/hook.py` (`_compact_hint_msg`, `_build_compaction_recap`, `_check_ask_gpu_rebind`) from `pre-rebuild-r1.4-baseline` (`be765b3`).
2. **Underlying Mechanism:** Maintained dual host-dialect output serializers (`dialect == "agy"` emitting Antigravity `injectSteps` + `metadata.user_markdown` UI-only banners vs Claude Code `systemMessage`/`hookSpecificOutput`), a split `hook_fastpath.py` module to bypass legacy `hook.py`'s `940` LOC import graph (creating a `hook_fastpath <-> hook` import cycle), and `/compact` slash-command context-ceiling reminders.
3. **Portability Audit Verdict:** **Deferred from Core (portable hook handler & backend probe cache promoted).**
   - `dialect == "agy"` `injectSteps`/`user_markdown` protojson envelopes and `/compact` slash-command prompts are host-specific conventions not portable across Claude Code, Cursor, and generic MCP hosts.
   - **Portable Core replacement:** Consolidated into two strictly acyclic modules — pure Layer-1 `apprentice/telemetry.py` (`CachedBackendProfile` probe cache + local `telemetry.jsonl` summarizer) and lean zero-heavy-import `apprentice/hook.py` (`315` LOC) dispatching cleanly on documented public hook wire schemas (`protojson`, `claude_json`, and `generic` `{}` fail-open) with zero host-internal hacks (`0` `overwriteResult`, `0` `/brain/`, `0` `user_markdown`), eliminating the `hook_fastpath <-> hook` cycle completely.
4. **Baseline ROI & Empirical Receipts:** At `be765b3` (`extras/benchmarks/PUBLISHED_METRICS.json`, `proactive_core5_overlay` commit `68ba4c3`), `C03` fastpath + backend probe cache reduced 60-step hook overhead by `-73.4%` to `-74.6%`. Sub-Phase `3.7`'s unified portable `hook.py` + `telemetry.py` preserves the probe/telemetry caches while cutting per-event imports even further (`PreToolUse`/`PostToolUse`: `3` `apprentice.*` modules / `65` `sys.modules` / `26.7–29.1 ms`; `PreInvocation`: `6` vs `11` `apprentice.*` modules / `88` vs `112` `sys.modules`).
5. **Re-Entry Criteria (Post-Rebuild):** Zero-model-token UI status rendering (`metadata.user_markdown`) may return post-rebuild only as a thin opt-in Antigravity display adapter if Antigravity publishes a stable hook display contract.
