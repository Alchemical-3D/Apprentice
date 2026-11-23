# Apprentice — Local Sidecar Gate (`OFF` by Default)

Starts **OFF** per session. Target **Mid-Deep models** (`Neon`, `Carbon`, `Argon`, `Opus`, `Fable`); skip fast/excluded models (`Hydrogen`, `Haiku`, `Sonnet`, `Flash`, `Mini`, `Orchestrator`).

- **Engage**: On large tasks with a Mid-Deep model, ask **once**: `"Turn on Apprentice for this session?"` (slower on fast models). Call `apprentice_runtime(action="on")` (`user_confirmed=True` if user forces on fast model) or `action="off"`.
- **When ON**: Load `apprentice` skill and pass `repo=<abs_path>`; offload `>=4KB` logs/outlines (`0-GPU`), `>=10KB` GPU reads/batches, `>=60L` drafts, and wrap-up `apprentice_review`.
- **Safety**: Never curl `:1234`/`:11434`/`:8080`; lifecycle actions require `user_confirmed=True`.
