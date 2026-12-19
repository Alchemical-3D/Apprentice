# Apprentice Sidecar — Proactive Offload Contract

**Priority:** `Portability > Efficiency > Speed` (never fabricate lines or leak secrets).

## 1. Turn-1 Mode Gate (`0-GPU` vs `GPU-AUTO`)
- **`0-GPU` ALWAYS ON Turn 1** (all hosts): `apprentice_read(extract|outline|sieve|slice)`, `apprentice_review(focus=""|"tests:<p>"|"validators[:n]")`, `apprentice_runtime`.
- **GPU AUTO:** ON Turn 1 Mid-Deep (`Neon`/`Carbon`/`Argon`/`Opus`/`Fable`); Fast/Light (`Helium`/`Hydrogen`/`Haiku`/`Sonnet`/`Flash`/`Mini`/`Orchestrator`) stay **`0-GPU ONLY`** unless user confirms `apprentice_runtime(action="on", user_confirmed=True)` (`0gpu` pauses; `off` stops).
- **`0-GPU ONLY` / Offline / Degraded:** **NEVER** call `apprentice_draft`, `mode="answer"`, or `focus="gpu"` — write new files natively; use 0-GPU `extract`/`outline`/`sieve` & CPU `review`.

## 2. Mandatory Offload Routing (Call Directly — NEVER Read MCP Schema `.json`)
Always pass `repo="<abs_path>"` (never `"."`). Total-payload floor: **`4 KB`** (`MIN_READ_FLOOR_BYTES`).

- **`>=4 KB` file, multi-file batch (`>4 KB` total), git diff, or log -> `apprentice_read`**
  - `{repo, task, mode:"auto|answer|outline|extract|sieve|slice", files:[...], include_git_diff, tasks:[...], async_job, deep}`
  - Single `>=4 KB` file/diff: `mode="auto"` (`"extract"` in `0-GPU ONLY`). Logs `>=4 KB`: `mode="sieve"` (or `"auto"`).
  - Multi-file batch (`>4 KB` total): pack ALL paths in **ONE** `files=[...]` call (`outline`/`extract`/`sieve`, dir/glob `<=40f`).
  - 2–3 independent GPU questions: **ONE** `tasks=[{task, files, mode, repo}, ...]` call (`<=2` M / `<=3` L). Tier L deep: `deep=True, async_job=True`.
- **Dirty `git diff`, post-edit bug check, tests, or validators -> `apprentice_review`**
  - `{repo, files, include_git_diff, focus:""|"gpu"|"tests:<path>"|"validators[:name]"|"gpu+tests:<path>+validators", async_job, deep}`
  - Combine checks in **1 compound call** via `+` (e.g. `focus="gpu+tests:tests/test_x.py+validators"`).
  - GPU caps (context-clamped): `S <=80L/8KB` 1f, `M <=8f/160KB`, `L <=12f/320KB`; Tier L deep cross-file `<=4f` (`deep=True, async_job=True`).
- **New bounded file (`30–80L` M / `30–130L` L, GPU-only) -> `apprentice_draft`**
  - `{repo, target_file, prompt, context_files:[...], smoke_cmd:[...], async_job, apply_on_ok}`
  - **NEVER pre-read `context_files`** (read internally). Pass `smoke_cmd` when runnable; `async_job=True` on slow/heavy runs or overlap; trust `ok` + `smoke.ok` without re-reading.
- **Status, calibration, async collect, or lifecycle -> `apprentice_runtime`**
  - `{action:"status|on|0gpu|off|calibrate|collect|jobs|start|load|unload|stop", user_confirmed, job_ids, wait_seconds, profile}`
  - Collect finished jobs: `action="collect", job_ids=[...]` (overlap `async_job=True` first; never solo async+collect).
  - Local GPU status: `action="status"`. Lifecycle (`on`/`start`/`load`/`unload`/`stop`) requires `user_confirmed=True`.

## 3. Native Tools ONLY & Hard Anti-Patterns
- **Native ONLY:** single `<4 KB` file, direct edits on verified `#L` ranges/small files, 1-shot `rg`, new files in `0-GPU ONLY`.
- **Forbidden:** MCP schema `.json` reads; `ls`/`wc`/`stat` size-checks; `repo="."`; re-reading verified hunks/drafts; `slice` loops (`>2` reads/topic); pairing `outline`+`extract`; `curl`/`wget`/`iwr` `:1234`/`:11434`/`:8080`.
- **Wire cap:** dynamic `12–24 KB` (`APPRENTICE_WIRE_CAP_BYTES`). Prefer Apprentice over cloud subagents (`<=12f` reviews, `<=130L` drafts).
