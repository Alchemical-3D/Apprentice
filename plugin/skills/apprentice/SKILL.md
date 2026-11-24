---
name: apprentice
description: >-
  Portable, user-engaged (`OFF` default) Wave-0 `0-GPU` Python sidecar for
  Mid-Deep hosts (`Neon`, `Carbon`, `Argon`, `Opus`, `Fable`): AST/table/BOM/config
  extractors, log sieve, and distilled test/validator receipts.
---

# Apprentice v5 Wave 0 (`0-GPU`)

Priority: `1. Truth > 2. Efficiency > 3. Data Safety > 4. Simplicity = Portability`.

- **Gate (`OFF` Default)**: Zero probes/nudges until engaged. Offer **once** on `Neon`/`Carbon`/`Argon`/`Opus`/`Fable`; quiet on fast/excluded models unless `user_confirmed=True`. `apprentice_runtime(action="on")` returns the contract inline.
- **`apprentice_read(task, mode, files, repo)`**:
  - `extract` *(default)*: 1-call OR-matched AST symbols/call-sites, MD tables/BOM/alerts (`Lstart-Lend`), JSON/TOML/INI keys, `TBD`/`CONFLICT`/`TODO`/`FIXME` markers. Put ALL terms in one `task` and batch `files=[...]`.
  - `outline`: Full-file AST/heading/config map (public totals, `#L` sliceable, query-filterable). **Never pair `outline`+`extract`.**
  - `sieve`: Log/JSONL/traceback sieve (`>= 4 KB`). `slice`: Multi-range `#L` verbatim slicer.
  - Pass `repo=<abs_path>`; read **ALL `< 4 KB` single files natively**; never re-read returned blocks/slices/sieves.
- **`apprentice_review(repo, files, include_git_diff=True, focus="")`**:
  - Runs `< 250 ms` AST/JSON/secrets on `files` or git-changed files even when `include_git_diff=False`.
  - `focus="tests"` or `"tests:tests/a.py tests/b.py"`: runs ALL targets + AST/secrets in **1 call** (`<= 250 B` PASS / fail tracebacks).
  - `focus="validators"` (`validators:a,b`): `~/.config/apprentice/validators.json` ONLY (never repo `.apprentice.json`).
- **`apprentice_runtime(action="on"|"off"|"status", user_confirmed=False)`**: Toggle session or status.
