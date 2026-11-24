---
name: apprentice
description: >-
  Portable `OFF`-default local sidecar for Mid-Deep hosts (`Neon`, `Carbon`,
  `Argon`, `Opus`, `Fable`): 0-GPU AST/table/BOM/sieve extractors, Wave-1 1-file
  grounded GPU reader, and test/validator receipts.
---

# Apprentice v5 (Wave 0–1)

Priority: `1. Truth > 2. Efficiency > 3. Data Safety > 4. Simplicity = Portability`.

- **Gate (`OFF` Default)**: Zero probes/nudges until engaged. Offer **once** on Mid-Deep hosts; quiet on fast/excluded models unless `user_confirmed=True`. `apprentice_runtime(action="on")` returns the active contract inline.
- **`apprentice_read(task, mode, files, repo)`**:
  - `auto` *(Wave 1 default)*: `<=4KB/#L`->`slice`, `.log`->`sieve`, empty `task`->`outline`, `>=4KB` **1-file**->GPU `answer` (0-GPU `extract` fallback offline/degraded; `Tier S` `<=1` chunk).
  - `answer` *(Wave 1, 1-file GPU)*: verbatim line-anchored span locator (`>=4KB`).
  - `extract` *(Wave 0 default; 0-GPU)*: 1-call OR-matched AST symbols/call-sites, MD tables/BOM/alerts, JSON/TOML/INI keys, markers; batch multi-file `files=[...]` here.
  - `outline` (AST/heading map; never pair w/ `extract`), `sieve` (logs `>=4KB`), `slice` (`#L` ranges).
  - Pass `repo=<abs_path>`; read known `<4KB` files natively (never `ls`/`stat` for size—call `auto`); never re-read returned blocks/slices/sieves.
- **`apprentice_review(repo, files, include_git_diff=True, focus="")`**: `<250ms` AST/JSON/secrets; `focus="tests[:a.py b.py]"` runs targets+checks in 1 call; `focus="validators[:a,b]"` uses `~/.config/apprentice/validators.json` ONLY (never repo `.apprentice.json`).
- **`apprentice_runtime(action="on"|"off"|"status"|"calibrate", user_confirmed=False)`**: Toggle, status, or read-only calibration (`calibrate` Wave 1+).
