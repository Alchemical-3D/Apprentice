# Apprentice — Local Sidecar Gate (0-GPU On + GPU Opt-In)

**0-GPU ON Turn 1** (all models, 0 ask). Known `<4KB` native (no `ls`/`stat`). For `>=4KB`/unknown files, logs, tests, use `apprentice_sidecar` (skip `SKILL.md`/`*.json`, no re-reads):
- `apprentice_read(files, repo=<abs>, task, mode="auto"|"extract"|"outline"|"sieve"|"slice")`
- `apprentice_review(repo=<abs>, focus=""|"tests:..."|"validators:...")`

**GPU starts OFF.** On **Mid-Deep** (`Neon`/`Carbon`/`Argon`/`Opus`/`Fable`), ask `"Engage local GPU?"` for conceptual reads, `focus="gpu"`, or `apprentice_draft` -> `apprentice_runtime(action="on")` (`0gpu` pause, `off` stop; `user_confirmed=True` forces `Hydrogen`/`Haiku`/`Sonnet`/`Flash`/`Mini`/`Orchestrator`).
**Safety**: No `:1234`/`:11434`/`:8080` curls; no repo validators.
