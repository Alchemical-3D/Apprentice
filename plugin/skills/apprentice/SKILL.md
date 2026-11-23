---
name: apprentice
description: >-
  Portable, self-calibrating local LLM sidecar (LM Studio, Ollama, llama.cpp,
  OpenAI-compatible loopback) providing 4 orthogonal tools (`apprentice_read`,
  `apprentice_draft`, `apprentice_review`, `apprentice_runtime`) for quota
  reduction, deterministic line grounding, simple tasks, and Agile sprints.
---

# Skill: Apprentice Local Sidecar (`apprentice`)

**Goals**: `Reduce Quota Usage -> Accuracy Support -> Simple Tasks -> Agile-Sprint Parallelism` under `1. Accuracy & Truth > 2. Efficiency -> 3. Data Safety > 4. Speed`.

## 1. Self-Calibrating Tiers & Precedence

Auto-discovers loopback backends (`LM Studio :1234`, `Ollama :11434`, `llama.cpp :8080`, `APPRENTICE_API_URL`), adopts live model + `context_length`, tracks EMA speed + `bytes_per_token`, and scales budgets dynamically:

- **Tier S (`6–8 GB`: `<=9B`/`e2b`/`e4b` or `<=12k` ctx)**: `1` slot, `STANDARD` reads, CPU `outline`/`sieve`, stubs (`deep=True` -> handoff, Second-Eyes OFF).
- **Tier M (`12–24 GB`: `12B–35B`, `16k–49k` ctx)**: `2` `STANDARD` slots (server `parallel<=4`; `1` `deep`), concurrent sprints, drafting, Second-Eyes review.
- **Tier L (`24–32 GB`: `>=30B` dense `@49k+` or `>=24B` `@65k+`)**: `3` `STANDARD` slots (`<=4`) + single-shot `deep` audits.
- **Precedence**: Route stateless single-pass read/draft/review to Apprentice first; use cloud subagents for multi-step loops, web, branched edits, `OFFLINE`/`handoff_to_cloud`, or explicit cloud tags. Hookless-safe via `mode="auto"`.

## 2. The 4 Orthogonal Tools (`25/26 Params`)

1. **`apprentice_read(task, mode="auto", tasks, files, repo, include_git_diff=False, deep=False, async_job=False)`**
   - Offloads `>= 4 KB` with size-adaptive item caps (`answer`: 2, `<=6KB`: 3, `<=15KB`: 5, `>15KB`: 7) and compact JSON:
     - `auto`: `sieve` for `.log`/`.jsonl`/`.out`/`.trace`/`.err`, `outline` for structural `>= 4 KB` code queries (single/multi-file), `answer` for direct questions, else `map`.
     - `outline` / `sieve`: `<5 ms`, `0 GPU` AST map or log deduplicator (bypasses GPU lock; works offline incl. `tasks=[...]`).
     - `answer`: Tier-scaled answer + verbatim `snippet`/`snippets` (zero-zoom; `0-GPU` prefilter on `>=3`-chunk reads).
     - `map`: grounded map (+ multi-hunk `snippets` on fast VRAM); pack `2–4` files in `files=[...]`.
   - `"verified"` proves line/quote location only; verify load-bearing facts natively.
2. **`apprentice_draft(target_file, prompt, context_files, repo, smoke_cmd, async_job=True)`**
   - Stages new `>= 60L` tests, fixtures, templates, reports/docs, or standalone tools/scripts outside live repos (`APPRENTICE_REPO_ROOT` + syntax + `smoke_cmd` + 1 self-heal); returns AST `outline` on `ok`.
   - **Mini-Contract**: `#L` slices + style header, hard constraints (stdlib/temp isolation/no sleep), `3–6` cases, deterministic `smoke_cmd`.
3. **`apprentice_review(repo, files, include_git_diff=True, focus="", deep=False, async_job=True)`**
   - `<250 ms` CPU checks + `warn/error`-only critic (`<=6` findings, `info` suppressed). Run at wrap-up; collect before `git commit`.
4. **`apprentice_runtime(action="status"|"collect"|"jobs"|"calibrate"|"start"|"load"|"unload"|"stop", job_ids, wait_seconds=50, profile="", user_confirmed=False)`**
   - Honest 2-line `Conv:` + `Since Last Report:` ledger, barrier `collect`, 2-phase salted `calibrate` (`tg`/`pp`/`bpt`), and `user_confirmed=True` lifecycle.
