---
name: apprentice
description: >-
  Portable, self-calibrating local LLM sidecar (LM Studio, Ollama, llama.cpp,
  OpenAI-compatible loopback) providing 4 orthogonal tools (`apprentice_read`,
  `apprentice_draft`, `apprentice_review`, `apprentice_runtime`) for quota
  reduction, deterministic line grounding, simple tasks, and Agile sprints.
---

# Skill: Apprentice v3.0 Local Sidecar (`apprentice`)

**Goals**: `Reduce Quota Usage -> Provide Accuracy Support -> Help With Simple Tasks -> Agile-Sprint Parallelism` under `1. Accuracy & Truth > 2. Efficiency -> 3. Data Safety > 4. Speed`.

---

## 1. Self-Calibrating Tiers (`Any Model, Any GPU`)

Auto-discovers any active loopback backend (`LM Studio :1234`, `Ollama :11434`, `llama.cpp :8080`, or `APPRENTICE_API_URL`), adopts the loaded model and live `context_length`, tracks real decode speed via EMA, and scales chunk/output caps dynamically as `%` of live `ctx`:

- **Tier S (`Compact`: 4B–9B or `<= 12k` ctx)**: `1` slot, fast `STANDARD` lightwork only (logs, single-file maps, diff summaries, stubs). `deep=True` returns `handoff_to_cloud`.
- **Tier M (`Standard`: 12B–35B dense/MoE, `16k–49k` ctx)**: `2` `STANDARD` slots, `1` exclusive `deep=True` slot, parallel sprints, drafting, and Second-Eyes reviews.
- **Tier L (`Heavy`: `>= 48k` ctx large dense)**: `3` `STANDARD` slots + single-shot `deep=True` cross-file audits.

---

## 2. The 4 Orthogonal Tools (`Zero Overlap`)

1. **`apprentice_read(task, tasks, files, repo, include_git_diff=False, deep=False, async_job=False)`**
   - Maps `>= 4 KB` files, `#Lstart-Lend` slices, logs, or diffs into compact JSON with `<1 ms` deterministic line-anchor & quote verification (`verified: true/false`).
   - Pass `tasks=[{"task": "...", "files": [...]}, ...]` for **1-turn Agile-Sprint parallel fan-out** (`<= max_slots` sync; set `async_job=True` for larger batches).
2. **`apprentice_draft(target_file, prompt, context_files, repo, smoke_cmd, async_job=False)`**
   - Stages isolated scratch code/tests/fixtures outside live repos with syntax + optional `smoke_cmd` check and 1 fast self-heal pass. Always fast `STANDARD`.
3. **`apprentice_review(repo, files, include_git_diff=True, focus="", deep=False, async_job=True)`**
   - Runs `<250 ms` CPU checks (`ast.parse`, secret scan, plus optional Homunculus `audit_data_boundary.py` / `audit_repo_docs.py` when `HOMUNCULUS_ROOT` is set) + fast `STANDARD` critic (`deep=True` opt-in on Tier M/L).
4. **`apprentice_runtime(action="status"|"collect"|"jobs"|"calibrate"|"start"|"load"|"unload"|"stop", job_ids, wait_seconds=60, profile="", user_confirmed=False)`**
   - Inspects live Tier/goal metrics (`Calls`, `Saved tok`, `Med s`, `Verified %`), barrier-collects sprint jobs (`collect`), probes live speed (`calibrate`), or runs user-confirmed lifecycle hooks.

---

## 3. Daily Agile-Sprint Loop

1. **Map Locally, Zoom Natively**: Call `apprentice_read` (or `tasks=[...]`) on unfamiliar `>= 4 KB` files/logs first; `read_file` only the exact `30–80` lines you will edit.
2. **Draft in Parallel**: Offload isolated scripts/tests to `apprentice_draft(async_job=True)` with `#L` interface slices while designing core code natively.
3. **Background Second-Eyes**: Launch `apprentice_review(repo=..., async_job=True)` before commits and collect all sprint jobs via `apprentice_runtime(action="collect", job_ids=[...])`.
