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
- **Precedence**: Route stateless read/draft/review to Apprentice (`call_mcp_tool(ServerName="apprentice_sidecar", ...)`, `repo=<abs_path>`, never `"."`); reserve cloud subagents for multi-step loops, web, branched edits, or `OFFLINE`/`handoff_to_cloud`.

## 2. The 4 Orthogonal Tools (`26/26 Params`)

1. **`apprentice_read(task, mode="auto", tasks, files, repo, include_git_diff=False, deep=False, async_job=False)`**
   - Offloads `>= 4 KB` with file-count/exhaustive-aware budgets and compact wire JSON:
     - `auto`: `sieve` for `.log`/`.jsonl`/`.out`/`.trace`/`.err`, `outline` for structural `>= 4 KB` code/JSON queries, `answer` for direct questions, else `map`.
     - `outline` / `sieve`: `<5 ms`, `0 GPU` AST/JSON schema map or high-recall log/traceback sieve (offline-safe).
     - `answer` / `map`: Tier-scaled extraction + per-file verbatim `snippet`/`snippets` + `0-GPU` `markers` (`TBD`/`TODO`/`FIXME`/`CONFLICT`); `0-GPU` prefilter on `>=3`-chunk reads.
   - Verbatim `snippet`/`snippets`, `markers`, and 0-GPU `outline`/`sieve` are direct disk reads—do NOT re-read natively; verify unquoted prose via narrow `#L` zooms.
2. **`apprentice_draft(target_file, prompt, context_files, repo, smoke_cmd, async_job=True, apply_on_ok=True)`**
   - Stages & validates `>= 60L` file-grounded tests/fixtures/templates/tools (smoke mirrors repo depth + syntax/fence/min-lines + `smoke_cmd` + 1 self-heal); write cloud-synthesized reports natively.
   - **Mini-Contract (`<=250w`)**: `#L` slices, constraints, `3–6` cases, `smoke_cmd`. Pass `async_job=False` on fast VRAM when blocked. On `ok`, `apply_on_ok=True` writes brand-new target (no overwrite)—polish via `edit_file`, NEVER `write_file` rewrite.
3. **`apprentice_review(repo, files, include_git_diff=True, focus="", deep=False, async_job=False)`**
   - `<250 ms` CPU checks + deduplicated `warn/error`-only critic (`<=6` findings); sync default avoids solo collect turns.
4. **`apprentice_runtime(action="status"|"collect"|"jobs"|"calibrate"|"start"|"load"|"unload"|"stop", job_ids, wait_seconds=50, profile="", user_confirmed=False)`**
   - Completed calls emit inline `ledger` (`Conv:`)—never poll `status` just to refresh `Conv:`.
