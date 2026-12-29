# 🧭 Apprentice Commands, Tools & Reference Guide (`r2.0.0`)

**Complete Surface Reference for MCP Tools, Pi Extension, Headless CLI, Installer Flags & Environment Switches**

---

## 1. MCP `stdio` Tools (`3` Tools)

Run `python3 -B -m apprentice mcp` to start the pure-stdlib JSON-RPC 2.0 server (`apprentice/adapters/mcp.py`). Every tool routes straight into `decide_and_execute` inside `apprentice/core/router.py`, so MCP clients get the exact same containment, sieving, and telemetry behavior as Pi and the headless CLI. No extra daemon is needed.

| Tool | Required / Optional Arguments | Purpose |
| :--- | :--- | :--- |
| **`apprentice_read`** | `repo` (abs path), `paths` (`string[]` or globs), `question` (`string`, optional), `diff` (`boolean`, optional) | Batch-read multiple workspace files or `git diff` with deterministic AST extraction, lossless doc passthrough (`<= 52 KB`), or optional local GPU synthesis. |
| **`apprentice_sieve`** | `text` (`string`, required) | Fold repetitive build logs, verbose passing test output, and dependency-tree floods in `<10 ms` on CPU while keeping `100%` of errors and `#L` anchors intact. |
| **`apprentice_status`** | *(none)* | Report `gpu_gate` mode, live `HostProfile` speed metrics, and cached `0.15s` local sidecar probe availability (`30.0s` TTL). |

> [!NOTE]
> **Always Pass Absolute `repo` Paths**
>
> Pass an absolute workspace directory path in `repo` (never `.`) so `apprentice/core/safety.py` can enforce deterministic workspace containment across every call.

---

## 2. Pi-First Extension Surface (`clients/pi/index.ts`)

The native Pi extension keeps Turn-1 overhead strictly under the `120`-token CI ratchet (`105` estimated live):

- **Zero-Tax `tool_call` Containment Guard:** Intercepts native reads targeting `.env*`, SSH keys, `*.pem`, `*.key`, OAuth secrets, or workspace escapes before disk I/O executes.
- **Passive `tool_result` Log Sieve Lens:** Compacts repetitive command and test output automatically on CPU while leaving clean native `read` calls untouched for safe edits.
- **Single Custom Tool (`apprentice_read`):** Packs multi-file bundles, globs, and `git diff` queries into one compact call backed by the persistent `python3 -B -m apprentice worker` JSONL process.

---

## 3. Terminal CLI (`python3 -B -m apprentice`)

Run `python3 -B -m apprentice --version` (`-V`) to confirm the installed version (`2.0.0`), or invoke any subcommand below:

| Subcommand | Flags & Arguments | Purpose |
| :--- | :--- | :--- |
| **`read`** | `[paths...]` `--repo <dir>` `--question \| -q <text>` `--diff` `--json` | Batch-read files or `git diff` through `decide_and_execute`. |
| **`sieve`** | `[file \| -]` `--json` | Fold repetitive logs or test streams from a file or `stdin` on CPU. |
| **`review`** | `--repo <dir>` `--file <path>` (repeatable) `--focus <str>` `--no-git-diff` `--gpu-policy <auto\|off>` `--format <summary\|json>` `--strict-exit` `--json` | Run deterministic `0-GPU` Python/JSON syntax, containment, and inline secret checks (`--strict-exit` returns exit code `1` on findings). |
| **`status`** | `--json` | Print version, `gpu_gate` mode, and local sidecar availability. |
| **`doctor`** | `--json` | Verify Python `>=3.10`, stdlib purity, containment guard self-test, and runtime status. |
| **`mcp`** | *(stdio transport)* | Start the JSON-RPC 2.0 MCP server over `stdin`/`stdout`. |
| **`worker`** | *(stdio JSONL)* | Start the persistent newline-delimited JSON worker consumed by `clients/pi/index.ts`. |

---

## 4. Installer CLI (`scripts/install.py`)

`scripts/install.py` checks `.apprentice-managed.json` (`owner: apprentice-v2`) before touching disk. Unmanaged directories and foreign symlinks fail closed immediately, so installing or uninstalling Apprentice never clobbers your own files or another plugin's workspace.

| Flag | Default | Purpose |
| :--- | :--- | :--- |
| **`--target-dir <path>`** | `~/.pi/agent/extensions/apprentice` | Destination directory for the Pi extension install. |
| **`--mode <copy\|symlink>`** | `copy` | Copy `clients/pi/index.ts` plus `.apprentice-managed.json`, or symlink directly to `clients/pi/`. |
| **`--dry-run`** | `false` | Validate ownership checks and print the planned manifest with `0` disk writes. |
| **`--uninstall`** | `false` | Cleanly remove an Apprentice-owned installation (refuses unmanaged paths). |

---

## 5. Configuration & Environment Variables

All runtime switches live in standard environment variables. You never need machine-specific config files checked into a repository, and changing a switch takes effect immediately on the next invocation.

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| **`APPRENTICE_GPU_GATE`** | `auto` | Set to `off`, `0`, `0gpu`, `false`, or `disabled` to force strict `0-GPU` execution. |
| **`APPRENTICE_SIDECAR_URL`** | Loopback probe (`:8080`, `:1234`, `:11434`) | Explicit `http` or `https` OpenAI-compatible sidecar base URL (`/v1` appended automatically if omitted). |
| **`APPRENTICE_SIDECAR_MODEL`** | Auto-selected from live models endpoint | Pin a specific model ID on your local OpenAI-compatible server. |
| **`APPRENTICE_PYTHON`** | `python3` / `python` | Override the Python interpreter spawned by `clients/pi/index.ts`. |
| **`APPRENTICE_REPO_ROOT`** | Auto-resolved from `.apprentice-managed.json` | Override the `Apprentice` repository path injected into `PYTHONPATH` by the Pi extension. |

---

## 6. Local Verification & CI Commands

```bash
# Run offline unit, red-team, and outcome-invariant tests (40 tests)
python3 -B -m unittest discover -s tests -p "test_*.py" -v

# Enforce production LOC (<=2,200), AST branches (<=900), Turn-1 tokens (<=120), stdlib purity & drift
python3 -B scripts/check_metrics_drift.py
```
