---
name: apprentice
description: >-
  Portable `OFF`-default local sidecar for Mid-Deep hosts (`Neon`, `Carbon`,
  `Argon`, `Opus`, `Fable`): 0-GPU extractors, Wave-2 1-file grounded GPU reader,
  async/CPU pool, 1-file diff critic & opt-in lifecycle.
---

# Apprentice v5 (Wave 0–2)

Priority: `Truth > Efficiency > Data Safety > Simplicity = Portability`.

- **Gate (`OFF` Default)**: Zero probes/nudges while OFF. Offer **once** on Mid-Deep hosts; silent on fast/excluded models unless `user_confirmed=True`. `action="on"` returns the tier contract inline.
- **`apprentice_read(task, mode, files, repo, async_job=False)`**:
  - `auto` *(default)*: `<=4KB/#L`->`slice`, `.log`->`sieve`, empty->`outline`, `>=4KB` **1-file**->GPU `answer` (0-GPU fallback offline/degraded/Tier S overflow).
  - `answer` *(1-file GPU)*: verbatim line-anchored spans (`>=4KB`; Tier S `<=2` targeted/`<=1` untargeted ch).
  - `extract` *(0-GPU)*: 1-call OR-matched symbols/tables/BOM/JSON/TOML/markers; batch multi-file `files=[...]`.
  - `outline` (AST/heading map; never pair w/ `extract`), `sieve` (logs `>=4KB`), `slice` (`#L`).
  - Pass `repo=<abs_path>`; keep known `<4KB` native (never `ls`/`stat`—call `auto`); never re-read returned verbatim blocks/slices.
- **`apprentice_review(repo, files, include_git_diff=True, focus="", async_job=False)`**: `<250ms` AST/secrets; `tests[:a.py b.py]` (0-GPU async); `validators[:a,b]` (`~/.config/apprentice/validators.json` only); `gpu` (1-file code diff: `S<=80L/8KB`, `M<=160KB`, `L<=320KB`).
- **`apprentice_runtime(action, user_confirmed=False, job_ids, wait_seconds=50, profile="")`**: `on|off|status`, `calibrate`, `collect`, `jobs`, `start|load|unload|stop` (`user_confirmed=True`). Overlap `async_job=True` before `collect`; never solo async+collect.
