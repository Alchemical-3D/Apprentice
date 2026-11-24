# Apprentice — Local Sidecar Gate (`OFF` by Default)

Starts **OFF** per session. Target **Mid-Deep models** (`Neon`, `Carbon`, `Argon`, `Opus`, `Fable`); skip fast/excluded models (`Hydrogen`, `Haiku`, `Sonnet`, `Flash`, `Mini`, `Orchestrator`).

- **Engage**: On large tasks with a Mid-Deep model, ask **once**: `"Turn on Apprentice for this session?"`. Call `apprentice_runtime(action="on")` (`user_confirmed=True` if user forces on a fast model) or `action="off"`.
- **When ON**: Use the compact active-wave contract returned inline by `apprentice_runtime(action="on")` (pass `repo=<abs_path>`); never re-read returned verbatim extracts/slices natively.
- **Safety**: Never curl `:1234`/`:11434`/`:8080`; never execute repo-declared validator commands.
