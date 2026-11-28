---
name: apprentice
description: >-
  Portable sidecar: 0-GPU extractors/checks always ON Turn 1 (all models) +
  opt-in Wave-3B GPU reads (`tasks=`, multi-file, `include_git_diff`), diff
  critic, bounded drafts & async pool for Mid-Deep (`Neon`/`Carbon`/`Argon`/`Opus`/`Fable`).
---

# Apprentice v5 (Wave 0–3B)

Priority: `Truth > Simplicity = Portability > Efficiency > Speed` (Data Safety locked).

- **Gate (`0-GPU` On + GPU Opt-In)**: `0-GPU` active Turn 1 on all models (0 probes). GPU starts OFF (`APPRENTICE_GPU_GATE=ask|auto|off`): offer once on Mid-Deep when GPU helps; silent on fast models unless `user_confirmed=True`. `action="on"` unlocks GPU + inline contract (`0gpu` pauses; `off` stops).
- **`apprentice_read(task, mode, files, repo, include_git_diff=False, tasks, async_job=False)`**:
  - `auto` *(default)*: `<=4KB/#L`->`slice`, `.log`->`sieve`, empty->`outline`, `>=4KB`/diff->GPU `answer` if ON (0-GPU fallback if OFF/offline/degraded/Tier S overflow).
  - `answer` *(GPU)*: verbatim spans (`>=4KB`; Tier S 1-file `<=2` targeted/`<=1` untargeted ch; M/L multi-file & `include_git_diff`).
  - `tasks=[...]` *(M `<=2` / L `<=3` slots)*: parallel fan-out (`0-GPU` & GPU-OFF `auto` = 0 probes).
  - `extract` *(0-GPU)*: 1-call OR-matched symbols/tables/BOM/JSON/TOML/markers; `outline` (AST/heading map; never pair w/ `extract`); `sieve` (logs `>=4KB`); `slice` (`#L`).
  - Pass `repo=<abs>`; known `<4KB` native (no `ls`/`stat`—call `auto`); never re-read blocks.
- **`apprentice_draft(target_file, prompt, context_files, repo, smoke_cmd, async_job=False, apply_on_ok=True)`** *(M/L)*: `30–80L` tests/fixtures/scripts; AST + secrets + allowlisted `smoke_cmd` + `<=1` self-heal; new files only.
- **`apprentice_review(repo, files, include_git_diff=True, focus="", async_job=False)`**: `<250ms` AST/secrets; `tests[:a.py b.py]` (0-GPU async); `validators[:a,b]` (`~/.config/apprentice/validators.json` only); `gpu` (diff critic: `S<=80L/8KB` 1-file, `M<=160KB`/`L<=320KB` multi-file; non-code skips).
- **`apprentice_runtime(action, user_confirmed=False, job_ids, wait_seconds=50, profile="")`**: `on|0gpu|off|status`, `calibrate`, `collect`, `jobs`, `start|load|unload|stop` (`user_confirmed=True`). Overlap `async_job=True` before `collect`; never solo async+collect.
