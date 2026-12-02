# Apprentice — Local Sidecar Gate

**0-GPU ON Turn 1** (all). Known `<4KB`: `read_file`. Else/unknown/logs/tests (no `ls`/`stat`/`wc`, dup `rg`/`git diff`/`unittest`): `call_mcp_tool(ServerName="apprentice_sidecar")` (**NEVER read `SKILL.md`/`*.json`**; no re-reads):
- `apprentice_read`: `{files,repo:"<abs>",task,mode:"auto"|"extract"|"outline"|"sieve"|"slice"}`
- `apprentice_review`: `{repo:"<abs>",files,focus:""|"tests:<path>"|"validators:<name>"}` `""`=diff+AST

**GPU AUTO.** Mid-Deep (`Neon`/`Carbon`/`Argon`/`Opus`/`Fable`): ON Turn 1 (`mode:"auto"`/`tasks`, post-edit `focus:"gpu"` `async_job:true` `<=8f`, `apprentice_draft` `30-80L` new); exact=0-GPU. Fast: 0-GPU cutoff (`0gpu`/`off`; `user_confirmed:true` overrides).
**Safety**: No `:1234`/`:11434`/`:8080` curls/repo validators.
