---
name: apprentice
description: >-
  Portable, user-engaged (`OFF` by default) local LLM sidecar for Mid-Deep
  models (`Neon`, `Carbon`, `Argon`, `Opus`, `Fable`) providing 4 orthogonal
  tools (`apprentice_read`, `apprentice_draft`, `apprentice_review`,
  `apprentice_runtime`) for quota savings and speed.
---

# Skill: Apprentice v4 Local Sidecar (`apprentice`)

**Goals**: `Quota Savings & Speed` (`Simplicity = Portability`) under `1. Accuracy & Truth > 2. Efficiency > 3. Data Safety > 4. Speed`.

## 1. User-Engaged On/Off & Host Scope

- **Default `OFF` per conversation**: Zero probes or nudges until engaged via `apprentice_runtime(action="on")`.
- **Mid-Deep Bar**: Offer **once** on `Neon`, `Carbon`, `Argon`, `Opus`, or `Fable` when substantial work appears. Stay quiet on fast/excluded models (`Hydrogen`, `Haiku`, `Sonnet`, `Flash`, `Mini`, `Orchestrator`) unless the user explicitly asks (warn about speed/latency and pass `user_confirmed=True`).
- **Auto-Discovering Local Tiers**: Connects loopback (`LM Studio :1234`, `Ollama :11434`, `llama.cpp :8080`, `APPRENTICE_API_URL`) and scales dynamically across **Tier S** (`1` slot, `deep=True` -> cloud, Second-Eyes OFF), **Tier M** (`2–4` slots), and **Tier L** (`3–4` slots, local `deep`).

## 2. The 4 Orthogonal Tools (`26/26 Params`)

1. **`apprentice_read(task, mode="auto", tasks, files, repo, include_git_diff=False, deep=False, async_job=False)`**
   - **Split Floor**: Offload **`>= 4 KB`** logs/structural files (`0-GPU` `<5 ms` `sieve`/`outline`) and **`>= 10 KB`** single files or multi-file batches (`answer`/`map` + verbatim `snippet`/`snippets` + `0-GPU` `markers`); read `< 10 KB` single prose/code files natively unless using `0-GPU` `outline`/`sieve`.
   - `tasks=[<= max_slots]` runs sync on fast VRAM (`async_job=True` only to overlap parallel work). Do NOT re-read returned verbatim `snippet`/`snippets`, `markers`, or `outline`/`sieve` natively; zoom `#L` slices only for unquoted prose.
2. **`apprentice_draft(target_file, prompt, context_files, repo, smoke_cmd, async_job=True, apply_on_ok=True)`**
   - Stages & validates `>= 60L` file-grounded tests/fixtures/templates/tools (`syntax + smoke_cmd + 1 heal`); write cloud-synthesized reports natively.
   - **Mini-Contract (`<=250w`)**: `#L` slices, constraints, `3–6` cases, `smoke_cmd`. Pass `async_job=False` when blocked on fast VRAM. On `ok`, `apply_on_ok=True` writes brand-new target (never overwrites)—polish via `edit_file`.
3. **`apprentice_review(repo, files, include_git_diff=True, focus="", deep=False, async_job=False)`**
   - `<250 ms` CPU checks + deduplicated `warn/error`-only critic (`<=6` findings); sync default avoids solo collect turns.
4. **`apprentice_runtime(action="status"|"on"|"off"|"collect"|"jobs"|"calibrate"|"start"|"load"|"unload"|"stop", job_ids, wait_seconds=50, profile="", user_confirmed=False)`**
   - Use `on`/`off` to toggle session automation (`user_confirmed=True` to force on fast models or run lifecycle commands). Completed work returns inline `ledger` (`Conv:`)—never poll `status` just to refresh `Conv:`.
