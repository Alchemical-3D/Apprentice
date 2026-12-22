---
name: apprentice
description: >-
  Portable local sidecar: 0-GPU extractors, log sieving & checks ALWAYS ON Turn 1 +
  local GPU grounded reads (`tasks=`, multi-file, `include_git_diff`), compound
  diff critic (`gpu+tests+validators`), bounded drafts, Tier L async `deep=True` & CLI.
---

# Apprentice r1.4.0

**Priority:** `Portability > Efficiency > Speed` (pure Python 3.10+ stdlib; OS- and host-agnostic; never fabricate lines or leak secrets).

## Runtime Gate & Tier Capabilities
- **`0-GPU` (Always ON Turn 1, all hosts):** `extract`, `outline`, `sieve`, `slice`, `review(focus=""|"tests:<path>"|"validators[:name]")`, `runtime` (0 GPU probes).
- **`GPU-AUTO` (`APPRENTICE_GPU_GATE=auto|ask|off`):** ON Turn 1 Mid-Deep hosts; Fast/Light hosts stay `0-GPU ONLY` unless user confirms `apprentice_runtime(action="on", user_confirmed=True)` (`0gpu` pauses; `off` disables).
- **Tiers (context- & workload-aware concurrency):**
  - **S (1 slot):** 1-file GPU `answer`/`auto` (`<=3` targeted / `<=2` untargeted chunks), 1-file `review(focus="gpu")` `<=80L/8KB`; no `tasks`/`draft`/`deep`.
  - **M (`<=2` slots):** multi-file GPU `read` + `include_git_diff`, `tasks=[<=2]`, `review(focus="gpu")` `<=8f/160KB`, `draft` `30–80L` new files.
  - **L (`<=3` slots):** `tasks=[<=3]`, `review(focus="gpu")` `<=12f/320KB`, `draft` `30–130L` new files, async `deep=True` (`read <=28K` in; `review <=4f` cross-file).
- **Dynamic Wire Budget:** `12 KB` base + `3 KB`/extra file or task up to `24 KB` (`12–16 KB` compound reviews); override via `APPRENTICE_WIRE_CAP_BYTES` (`4096–65536`).

## MCP Tools (4 Tools, 26 Parameters — Always Pass `repo=<abs>`, Skip Schema `.json`)
- **`apprentice_read(task, mode="auto", files, repo, include_git_diff=False, tasks, deep=False, async_job=False)`**
  - `auto` *(default)*: `<=4KB`/`#L`->`slice`, `.log`/`.jsonl`->`sieve`, empty `task`->`outline`, `>=4KB`/diff->GPU `answer` (0-GPU fallback offline/degraded/overflow).
  - `extract` *(0-GPU)*: OR-matched symbols/tables/JSON/TOML/markers (dir/glob `<=40f`); `outline`: AST/heading map (never pair w/ `extract`); `sieve`: `>=4KB` logs; `slice`: `#Lstart-Lend`.
  - `answer` *(GPU)* & `tasks=[...]` *(M/L)*: verbatim grounded spans. Floor: `<4KB` 1f native; `>=4KB` or batch `>4KB` total -> 1-call offload; never re-read verified blocks.
- **`apprentice_review(repo, files, include_git_diff=True, focus="", deep=False, async_job=False)`**
  - `""` (`<250ms` AST/secrets/diff), `tests:<a.py b.py>`, `validators[:a,b]`, `gpu[:constraint]`, or 1-call compound `gpu+tests:<path>+validators`.
- **`apprentice_draft(target_file, prompt, context_files, repo, smoke_cmd, async_job=False, apply_on_ok=True)`** *(M/L, brand-new files)*
  - Reads `context_files` internally (**never pre-read**); AST + secrets + allowlisted `smoke_cmd` + `<=1` heal (+1 pre-smoke bonus heal). ETA-aware `async_job=True`; trust `ok` + `smoke.ok`.
- **`apprentice_runtime(action="status", user_confirmed=False, job_ids, wait_seconds=50, profile="")`**
  - `status|on|0gpu|off|calibrate|collect|jobs|start|load|unload|stop`. Lifecycle requires `user_confirmed=True`. Never `curl` `:1234`/`:11434`/`:8080`.

## Headless CLI (`python3 -B -m apprentice ...`)
- `apprentice status` | `calibrate` | `compare-models --probe` / `--compare A.json B.json` | `read` | `review` | `draft` | `digest` | `batch`
