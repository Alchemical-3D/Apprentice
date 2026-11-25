---
name: apprentice
description: >-
  Portable `OFF`-default local sidecar for Mid-Deep hosts (`Neon`, `Carbon`,
  `Argon`, `Opus`, `Fable`): 0-GPU extractors, Wave-3B GPU reads (`tasks=`,
  multi-file, `include_git_diff`), diff critic, bounded drafts & async pool.
---

# Apprentice v5 (Wave 0–3B)

Priority: `Truth > Simplicity = Portability > Efficiency > Speed` (Data Safety locked).

- **Gate (`OFF` Default)**: Zero probes/nudges while OFF. Offer **once** on Mid-Deep hosts; silent on fast/excluded models unless `user_confirmed=True`. `action="on"` returns the tier contract inline.
- **`apprentice_read(task, mode, files, repo, include_git_diff=False, tasks, async_job=False)`**:
  - `auto` *(default)*: `<=4KB/#L`->`slice`, `.log`->`sieve`, empty->`outline`, `>=4KB`/diff->GPU `answer` (0-GPU fallback offline/degraded/Tier S overflow).
  - `answer` *(GPU)*: verbatim line-anchored spans (`>=4KB`; Tier S 1-file `<=2` targeted/`<=1` untargeted ch; Tier M/L multi-file & `include_git_diff`).
  - `tasks=[...]` *(Tier M `<=2` / L `<=3` slots)*: parallel fan-out (`0-GPU` tasks run at `0` probes).
  - `extract` *(0-GPU)*: 1-call OR-matched symbols/tables/BOM/JSON/TOML/markers; `outline` (AST/heading map; never pair w/ `extract`); `sieve` (logs `>=4KB`); `slice` (`#L`).
  - Pass `repo=<abs_path>`; keep known `<4KB` native (never `ls`/`stat`—call `auto`); never re-read returned verbatim blocks/slices.
- **`apprentice_draft(target_file, prompt, context_files, repo, smoke_cmd, async_job=False, apply_on_ok=True)`** *(Tier M/L)*: bounded `30–80L` tests/fixtures/scripts; AST + secret scan + allowlisted `smoke_cmd` + `<=1` self-heal; brand-new files only.
- **`apprentice_review(repo, files, include_git_diff=True, focus="", async_job=False)`**: `<250ms` AST/secrets; `tests[:a.py b.py]` (0-GPU async); `validators[:a,b]` (`~/.config/apprentice/validators.json` only); `gpu` (code diff critic: `S<=80L/8KB` 1-file, `M<=160KB`/`L<=320KB` multi-file; non-code skips).
- **`apprentice_runtime(action, user_confirmed=False, job_ids, wait_seconds=50, profile="")`**: `on|off|status`, `calibrate`, `collect`, `jobs`, `start|load|unload|stop` (`user_confirmed=True`). Overlap `async_job=True` before `collect`; never solo async+collect.
