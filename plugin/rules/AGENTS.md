# Apprentice Sidecar (`call_mcp_tool(ServerName="apprentice_sidecar")`)

**0-GPU ON Turn 1** (all). **GPU AUTO:** ON Turn 1 for Mid-Deep (`Neon`/`Carbon`/`Argon`/`Opus`/`Fable`); Fast/Light (`Helium`/`Hydrogen`/`Haiku`/`Sonnet`/`Flash`/`Mini`/`Orchestrator`) stay `0-GPU` unless `apprentice_runtime(action="on", user_confirmed=True)` (`0gpu` pauses GPU; `off` stops hooks+GPU).

## Offload First (Efficiency > Speed; call directly from signatures below — never read MCP schema `.json`; `repo` = abs path, never `.`)
- **Triage / lookup / `>=4 KB` / multi-log -> `apprentice_read`** `{repo, files, task, mode:"auto|answer|extract|outline|sieve|slice", tasks:[...], include_git_diff, async_job, deep}`: batch `files=[...]` (`outline`/`extract`/`sieve`), or pack 2–3 GPU tasks in `tasks=[...]` (`<=2` M / `<=3` L; Tier L `deep=True, async_job=True`). Skip if `[APPRENTICE PRE-WARM]` gave `#L`.
- **Dirty `git diff` / post-edit / `unittest` / validators -> `apprentice_review`** `{repo, files, include_git_diff, focus:""|"gpu"|"tests:<p>"|"validators"|"gpu+tests+validators", async_job, deep}`: 1-call review+tests (`focus:"gpu"` `<=8f` M / `<=12f` L; `0-GPU` for `""`/`tests:<p>`/`validators`).
- **New file (`30–80L` M / `<=130L` L, `GPU-only`) -> `apprentice_draft`** `{repo, target_file, prompt, context_files, smoke_cmd, async_job, apply_on_ok}`: `async_job=True` `>100L`; **never pre-read `context_files`**; trust `ok` + `smoke.ok`.
- **Runtime -> `apprentice_runtime`** `{action:"status|on|0gpu|off|calibrate|collect|jobs|start|load|unload|stop", user_confirmed, job_ids, wait_seconds}`.
- **Native ONLY:** `<4 KB` files, active edits (full-file or targeted `#L` ranges), single `>=16 KB` `.log`/`.jsonl` (auto-sieved; never `ls`/`wc` size-check), 1-shot `rg`, workspace `*.json`.

## Discipline & Safety
- Respect `0-GPU ONLY` (no `apprentice_draft`/`answer`/`focus:"gpu"`). Fix cited `[SHADOW CRITIC ALERT]` `file:L` defects before finishing.
- No `slice` pagination loops (`>2` reads on 1 topic), duplicate `rg`/`unittest`, or re-reads. If an MCP result spills to `output.txt`, `read_file` it directly (never abandon for `rg`/`slice`). Overlap `async_job=True` before `collect` (sync `focus:"gpu"` fine when finishing).
- Prefer Apprentice over cloud subagents (`<=12f` reviews, `<=130L` drafts). Append `- **Apprentice:** <hook Conv+Net>` if shown. Never `curl` `:1234`/`:11434`/`:8080`.
