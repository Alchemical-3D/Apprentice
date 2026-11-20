---
name: apprentice
description: >-
  Portable, self-calibrating local LLM sidecar (LM Studio, Ollama, llama.cpp,
  OpenAI-compatible loopback) providing 4 orthogonal tools (`apprentice_read`,
  `apprentice_draft`, `apprentice_review`, `apprentice_runtime`) for quota
  reduction, deterministic line grounding, simple tasks, and Agile sprints.
---

# Skill: Apprentice v3.0 Local Sidecar (`apprentice`)

**Goals**: `Reduce Quota Usage -> Accuracy Support -> Simple Tasks -> Agile-Sprint Parallelism` under `1. Accuracy & Truth > 2. Efficiency -> 3. Data Safety > 4. Speed`.

---

## 1. Self-Calibrating Tiers & Precedence (`Any Model, Any Host`)

Auto-discovers loopback backends (`LM Studio :1234`, `Ollama :11434`, `llama.cpp :8080`, or `APPRENTICE_API_URL`), adopts live model + `context_length`, tracks EMA speed, and scales budgets dynamically:

- **Tier S (`Compact`: 4B–9B or `<= 12k` ctx)**: `1` slot, fast `STANDARD` single-file extraction, logs, diffs, stubs (`deep=True` -> `handoff_to_cloud`).
- **Tier M (`Standard`: 12B–35B dense/MoE, `16k–49k` ctx)**: `2` `STANDARD` slots (`1` `deep=True`), parallel sprints, paired Mini-Contract drafting, Second-Eyes review.
- **Tier L (`Heavy`: `>= 48k` ctx large dense)**: `3` `STANDARD` slots + single-shot `deep=True` cross-file audits locally.
- **Apprentice vs. Cloud Subagents**: Route stateless single-pass reading, drafting, and diff review to Apprentice first (within live Tier). Escalate to cloud subagents for multi-step tool loops, web access, branched edits, `OFFLINE`/`handoff_to_cloud`, or explicit cloud tags. Self-sufficient on hookless hosts (Cursor/generic MCP).

---

## 2. The 4 Orthogonal Tools (`Zero Overlap`)

1. **`apprentice_read(task, tasks, files, repo, include_git_diff=False, deep=False, async_job=False)`**
   - Maps unfamiliar `>= 4 KB` files, `#L` slices, logs, diffs, or archives into `<1 ms` line-grounded JSON (`verified: true/false`).
   - Sync only when strictly blocked + GPU idle + `<= max_slots` single-chunk (`< ~25 KB`); use `async_job=True` whenever native work can overlap or payload is larger.
2. **`apprentice_draft(target_file, prompt, context_files, repo, smoke_cmd, async_job=True)`**
   - Stages paired `>= ~80`-line new standalone tests, fixtures, templates, or scratch scripts outside live repos with syntax + `smoke_cmd` + 1 self-heal (`STANDARD`, `async_job=True` default; warns `context_truncated` on overflow).
   - **4-Point Mini-Contract**: (1) `#L` interface slices + `25–35`-line repo style header; (2) hard constraints (stdlib/framework, temp isolation, no network/sleep); (3) `3–6` numbered acceptance cases; (4) deterministic `smoke_cmd` (`["-m","unittest"]` / `["--self-test"]`).
3. **`apprentice_review(repo, files, include_git_diff=True, focus="", deep=False, async_job=True)`**
   - Runs `<250 ms` CPU checks (`ast.parse`, secrets, optional boundary/doc oracles) + fast `STANDARD` critic (`async_job=True`). Launch at test/pre-commit wrap-up; collect before `git commit`.
4. **`apprentice_runtime(action="status"|"collect"|"jobs"|"calibrate"|"start"|"load"|"unload"|"stop", job_ids, wait_seconds=60, profile="", user_confirmed=False)`**
   - Live Tier/goal metrics, barrier `collect` (on `[APPRENTICE READY]` or before needing outputs on hookless hosts), EMA `calibrate`, and `user_confirmed=True` lifecycle.
