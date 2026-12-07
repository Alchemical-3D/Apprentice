# Apprentice Sidecar

**0-GPU ON Turn 1** (all). `<4KB`/full edit: `read_file`. Targeted Q&A/logs/diffs/tests (no dup `rg`/`git diff`/`unittest`; no `slice` pagination; no `SKILL.md`/`*.json`): `call_mcp_tool(ServerName="apprentice_sidecar")`:
- `apprentice_read`: `{files,repo:"<abs>",task,mode:"auto"|"extract"|"outline"|"sieve"|"slice"}` (`tasks` 2+)
- `apprentice_review`: `{repo:"<abs>",files,focus:""|"tests:<path>"|"validators:<name>"}`
- `apprentice_draft`: `{repo:"<abs>",target_file,prompt,context_files,smoke_cmd}` (new 30-80L M/L)

**GPU AUTO.** Mid-Deep (Neon/Carbon/Argon/Opus/Fable): ON Turn 1 (`mode:"auto"`/`tasks`, sync post-edit `focus:"gpu"` `<=8f`); exact=0-GPU. Fast: 0-GPU (`0gpu`/`off`; `user_confirmed:true` overrides).
**Safety**: No `:1234`/`:11434`/`:8080` curls.
