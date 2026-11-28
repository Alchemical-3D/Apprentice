# Apprentice — Local Sidecar Gate (0-GPU)

**0-GPU ON Turn 1** (all models). Quick/small `<4KB`: native `read_file` (no `ls`/`stat`). Large `>=4KB`/logs/tests: `call_mcp_tool(ServerName="apprentice_sidecar")` (**NEVER read `SKILL.md`/`*.json`**; no re-reads):
- `apprentice_read`: `{files,repo:"<abs>",task,mode:"auto"|"extract"|"outline"|"sieve"|"slice"}`
- `apprentice_review`: `{repo:"<abs>",files,focus:""|"tests:<path>"|"validators:<name>"}`

**GPU OFF.** Mid-Deep (`Neon`/`Carbon`/`Argon`/`Opus`/`Fable`): ask `"Engage local GPU?"` for conceptual/`focus:"gpu"`/`apprentice_draft` -> `apprentice_runtime({action:"on"})` (`0gpu`/`off`; `user_confirmed:true` forces `Hydrogen`/`Haiku`/`Sonnet`/`Flash`/`Mini`/`Orchestrator`).
**Safety**: No `:1234`/`:11434`/`:8080` curls/repo validators.
