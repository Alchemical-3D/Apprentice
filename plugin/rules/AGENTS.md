# Apprentice Sidecar (`MCP: apprentice_sidecar`)

**0-GPU is ON Turn 1 for all models.** Local GPU defaults to **`AUTO`**: ON Turn 1 for Mid-Deep (`Neon`, `Carbon`, `Argon`, `Opus`, `Fable`); Fast/Light (`Helium`, `Hydrogen`, `Haiku`, `Sonnet`, `Flash`, `Mini`, `Orchestrator`) default to `0-GPU` unless `apprentice_runtime(action="on", user_confirmed=True)` overrides (`action="0gpu"` pauses GPU; `action="off"` stops hooks+GPU).

## 1. Routing Matrix (Apprentice vs. Native)
| Workload | Route To | Key Call / Rule |
| :--- | :--- | :--- |
| Multi-file AST map, symbol/table lookup (`>= 4 KB`) | **`apprentice_read` (`0-GPU`)** | `mode="outline"` (empty `task`) or `mode="extract"` — batch all paths in `files=[...]` |
| Dirty `git diff` review, AST/secrets, `unittest`, validators | **`apprentice_review` (`0-GPU` / `GPU`)** | `focus=""` (`<250ms` CPU), `focus="tests:<path>"`, `focus="validators"`; GPU hosts add `focus="gpu"` (`<=8f` M / `<=12f` L) or compound `focus="gpu+tests+validators"` |
| Heavy conceptual read (`>= 4 KB`) or multi-file trace *(GPU hosts)* | **`apprentice_read` (`GPU`)** | `mode="auto"` or parallel `tasks=[...]` (`<=2` M / `<=3` L); Tier L `deep=True, async_job=True` |
| Brand-new isolated file (`30–80L` M / `<=130L` L) *(GPU hosts ONLY)* | **`apprentice_draft` (`GPU-only`)** | Pass `context_files` & `smoke_cmd` (`async_job=True` for `>100L`); **do NOT pre-read `context_files` natively**; on `status="ok"` + `smoke.ok`, trust receipt (do NOT re-read or re-run `smoke_cmd`) |
| Small file (`< 4 KB`), full-file edits, 1-shot `rg` (auto-sieved), `SKILL.md`/`*.json` | **Native tools** | Use `read_file` / `edit_file` / `run_command` directly — skip MCP overhead |

## 2. Tool Signatures (`repo` = absolute path, never `.`)
- `apprentice_read`: `{repo, files, task, mode:"auto|answer|extract|outline|sieve|slice", tasks:[...], include_git_diff, async_job, deep}`
- `apprentice_review`: `{repo, files, include_git_diff, focus:""|"gpu"|"tests:<p>"|"validators"|"gpu+tests+validators", async_job, deep}`
- `apprentice_draft` *(GPU-only M/L)*: `{repo, target_file, prompt, context_files, smoke_cmd, async_job, apply_on_ok}`
- `apprentice_runtime`: `{action:"status|on|0gpu|off|calibrate|collect|jobs|start|load|unload|stop", user_confirmed, job_ids, wait_seconds}`

## 3. Hard Anti-Waste & Parallel Discipline
- **Respect `0-GPU ONLY`:** Never call `apprentice_draft`, `mode="answer"`, or `focus="gpu"` when GPU is paused/off; write new files natively.
- **No Pagination or Duplicates:** Never run `slice` pagination loops (`>2` sequential `apprentice_read` calls on one topic in a turn — batch into `files=[...]`/`tasks=[...]` or use `read_file`). Never duplicate `rg`/`git diff`/`unittest` or re-read returned blocks.
- **Overlap Async GPU:** Pair `async_job=True` (heavy reads, `deep=True`, or post-edit `focus="gpu"` review) with other work before `apprentice_runtime(action="collect")` — never solo `async_job` + immediate `collect`. Sync post-edit `focus:"gpu"` `<=8f` M / `<=12f` L is fine when finishing.
- **Sidecar Before Cloud Subagents:** Use Apprentice first for known-file reads, `<=12`-file diff reviews, and `<=130L` new drafts; reserve cloud subagents for blind discovery, web access, or branch edits.
- **Ledger & Safety:** Append `- **Apprentice:** <hook Conv+Net>` (1 line) if shown by the hook. Never `curl` `:1234`, `:11434`, or `:8080`.
