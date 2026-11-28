# Apprentice — Local Sidecar Gate

**0-GPU ON Turn 1** (all). Known `<4KB`: `read_file`. Else/unknown/logs/tests (no `ls`/`stat`/`wc`, dup `rg`/`git diff`/`unittest`): `call_mcp_tool(ServerName="apprentice_sidecar")` (**NEVER read `SKILL.md`/`*.json`**; no re-reads):
- `apprentice_read`: `{files,repo:"<abs>",task,mode:"auto"|"extract"|"outline"|"sieve"|"slice"}`
- `apprentice_review`: `{repo:"<abs>",files,focus:""|"tests:<path>"|"validators:<name>"}` `""`=diff+AST

**GPU OFF.** Mid-Deep (`Neon`/`Carbon`/`Argon`/`Opus`/`Fable`): `<4KB`/exact=0-GPU; ask `"Engage local GPU?"` for conceptual `>=4KB`/`focus:"gpu"`/`apprentice_draft`->`apprentice_runtime({action:"on"})` (`0gpu`/`off`; `user_confirmed:true` forces fast).
**Safety**: No `:1234`/`:11434`/`:8080` curls/repo validators.
