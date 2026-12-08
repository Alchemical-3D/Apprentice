# Apprentice Sidecar

**0-GPU ON Turn 1**. `<4KB`/edit: `read_file`. Targeted Q&A/logs/diffs/tests first (no dup `rg`/`git diff`/`unittest`/`read_file`; no `slice` pagination; no `SKILL.md`/`*.json`): `call_mcp_tool(ServerName="apprentice_sidecar")`:
- `apprentice_read`: `{files,repo,task,auto|extract|outline|sieve|slice}` (`tasks` 2+)
- `apprentice_review`: `{repo,files,focus:""|tests:<p>|validators}`
- `apprentice_draft`: `{repo,target_file,prompt,context_files,smoke_cmd}` (30-80L M/L; auto-reads ctx)

**GPU AUTO.** Mid-Deep (Neon/Carbon/Argon/Opus/Fable): ON T1 (`auto`/`tasks`, sync post-edit `focus:"gpu"` `<=8f`); exact=0-GPU. Fast: 0-GPU (`0gpu`/`off`; `user_confirmed:true` overrides).
**Ledger:** Append `- **Apprentice:** <hook Conv+Net>` (or 1L). No `:1234`/`:11434`/`:8080` curls.
