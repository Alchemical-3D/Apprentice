---
name: apprentice
description: >-
  Portable sidecar: 0-GPU extractors/checks always ON Turn 1 (all models) +
  auto Wave-4 GPU reads (`tasks=`, multi-file, `include_git_diff`), diff critic,
  bounded drafts, Tier L async `deep=True` & pool for Mid-Deep (`Neon`/`Carbon`/`Argon`/`Opus`/`Fable`).
---

# Apprentice r1.1.1 (Wave 0–4)

Priority: `Truth > Simplicity = Portability > Efficiency > Speed` (Data Safety locked).

- **Gate (`0-GPU` On + Mid-Deep Auto GPU)**: `0-GPU` active Turn 1 all models (0 probes). GPU defaults AUTO (`APPRENTICE_GPU_GATE=auto|ask|off`): ON Turn 1 Mid-Deep; auto-cutoff to 0-GPU on fast models (`user_confirmed=True` overrides; `0gpu` pauses; `off` stops).
- **`apprentice_read(task, mode, files, repo, include_git_diff=False, tasks, deep=False, async_job=False)`**:
  - `auto` *(default)*: `<=4KB/#L`->`slice`, `.log`->`sieve`, empty->`outline`, `>=4KB`/diff->GPU `answer` if ON (0-GPU fallback offline/degraded/Tier S overflow).
  - `answer` *(GPU)*: verbatim spans (`>=4KB`; Tier S 1-file `<=3` targeted/`<=2` untargeted ch; M/L multi-file & `include_git_diff`).
  - `tasks=[...]` *(M `<=2` / L `<=3` slots)*: parallel fan-out (`0-GPU` & GPU-OFF `auto` = 0 probes).
  - `extract` *(0-GPU)*: OR-matched symbols/tables/BOM/JSON/TOML; `outline` (AST/heading; never pair w/ `extract`); `sieve` (logs `>=4KB`); `slice` (`#L`).
  - Pass `repo=<abs>`; `<4KB` native (no `ls`/`stat`—call `auto`); never re-read blocks.
- **`apprentice_draft(target_file, prompt, context_files, repo, smoke_cmd, async_job=False, apply_on_ok=True)`** *(M/L)*: `M 30–80L` / `L <=130L` (`>100L` async); AST + secrets + `smoke_cmd` + `<=1` heal; new files only.
- **`apprentice_review(repo, files, include_git_diff=True, focus="", deep=False, async_job=False)`**: `<250ms` AST/secrets; `tests[:a.py]` (0-GPU async); `validators[:a]` (`~/.config/apprentice/validators.json`); `gpu` (`S<=80L/8KB` 1-file, `M<=8f/160KB`, `L<=12f/320KB`).
- **Tier L `deep=True`** *(async-only)*: exclusive reasoning on `read` (`<=28K` in) & `review` (`<=4f`).
- **`apprentice_runtime(action, user_confirmed=False, job_ids, wait_seconds=50, profile="")`**: `on|0gpu|off|status`, `calibrate`, `collect`, `jobs`, `start|load|unload|stop` (`user_confirmed=True`). Overlap `async_job=True` before `collect`.
