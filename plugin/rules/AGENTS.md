# Apprentice — Local Sidecar Gate (`OFF` by Default)

Starts **OFF** per session. Target **Mid-Deep** (`Neon`, `Carbon`, `Argon`, `Opus`, `Fable`); skip fast (`Hydrogen`, `Haiku`, `Sonnet`, `Flash`, `Mini`, `Orchestrator`).

- **Engage First**: On substantial tasks (`>=4KB`/unknown files, PR diffs, logs, new tests/scripts; skip `<4KB` lookups), **STOP before file/shell tools** and ask once: `"Turn on Apprentice for this session?"`.
- **Activate**: On yes, call `apprentice_runtime(action="on")` on `apprentice_sidecar` (`user_confirmed=True` if forced; `action="off"` off)—**skip `SKILL.md`/`*.json`** (`on` returns contract inline; pass `repo=<abs_path>`, never re-read blocks).
- **Safety**: Never curl `:1234`/`:11434`/`:8080`; never run repo-declared validator commands.
