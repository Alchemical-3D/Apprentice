<div align="center">

# 💻 CLI & Headless Automation Guide

**Run Apprentice Directly From Terminals, Git Hooks, CI Pipelines & Cron Jobs at Zero Cloud Quota**

[**🏠 Main Landing Page**](../README.md) &nbsp;•&nbsp; [**🚀 Quick-Start Guide**](Quick_Start_and_Setup_Guide.md) &nbsp;•&nbsp; [**📊 Quota & Speed Charts**](Benchmarks_and_Savings_Explained.md) &nbsp;•&nbsp; [**🧩 Modularity Guide**](Modularity_and_Customization_Guide.md) &nbsp;•&nbsp; [**❓ FAQ**](FAQ.md) &nbsp;•&nbsp; [**🏗️ Technical Specs**](../ARCHITECTURE.md)

</div>

---

Run **Apprentice** directly from terminals, Git hooks, CI pipelines, cron/`systemd` timers, or external coding agents at **zero cloud AI quota** using the built-in pure-stdlib CLI (`apprentice` / `python3 -B -m apprentice`).

> [!IMPORTANT]
> **MCP Surface Untouched**
>
> All headless CLI capabilities live strictly in the CLI layer (`apprentice/cli_headless.py`, `apprentice/cli_batch.py`, `apprentice/cli_digest.py`, `apprentice/__main__.py`). Apprentice's MCP tool ceiling (`<= 4` tools, `<= 26` parameters) and prompt-size caps (`AGENTS.md <= 800 B`, `SKILL.md <= 2,300 B`) remain unchanged, and the `apprentice hook` fast-path incurs zero extra imports.

---

## 1. Command Reference

| Command | Purpose | Key Flags |
| :--- | :--- | :--- |
| `apprentice status` | Show active wave, backend tier, validators, and metrics; or run a readiness probe. | `--check`, `--require-gpu`, `--api-url`, `--format`, `--output`, `--quiet`, `--strict-exit` |
| `apprentice read` | Run `0-GPU` deterministic reads (`outline`, `extract`, `sieve`, `slice`) or grounded local GPU reads (`auto`, `answer`). | `--file` *(repeatable)*, `--repo`, `--task`, `--mode`, `--include-git-diff`, `--deep`, `--gpu-policy`, `--api-url`, `--format`, `--output`, `--quiet`, `--strict-exit` |
| `apprentice review` | Run `<250 ms` CPU syntax/JSON/secret checks, distilled test runs (`--focus tests`), custom validators (`--focus validators`), or local GPU diff critic (`--focus gpu`). | `--repo` *(required)*, `--file`, `--no-git-diff`, `--focus`, `--deep`, `--gpu-policy`, `--api-url`, `--format`, `--output`, `--quiet`, `--strict-exit` |
| `apprentice draft` | Draft a bounded brand-new file with syntax, secret, and smoke checks. | `--target-file`, `--prompt`, `--context-file`, `--repo`, `--staging-dir`, `--smoke-cmd`, `--gpu-policy`, `--api-url`, `--format`, `--output`, `--quiet`, `--strict-exit` |
| `apprentice batch` | Execute a declarative JSON or JSONL manifest of read-only jobs (`read`, `review`, `status`) with bounded concurrency and deterministic ordering. | `--manifest <path\|->`, `--repo`, `--gpu-policy`, `--max-workers <auto\|1..8>`, `--fail-fast`, `--api-url`, `--format`, `--output`, `--quiet` |
| `apprentice digest` | Safely digest, classify, or summarize an untrusted stdin/file payload (`<= 128 KiB`) via `0-GPU` or local loopback LLM with pre/post secret redaction and randomized data-only framing. | `--task` *(required)*, `--input <path\|->`, `--gpu-policy`, `--max-tokens`, `--timeout`, `--api-url`, `--format`, `--output`, `--quiet` |
| `apprentice on \| 0gpu \| off` | Engage Apprentice, pause local GPU (`0-GPU` only), or disengage for a session ID. | `--session-id`, `--confirm` (`on`), `--api-url`, `--format`, `--output`, `--quiet`, `--strict-exit` |
| `apprentice calibrate` | Run the 2-phase salted micro-probe to calibrate live local decode/prefill throughput. | `--api-url`, `--format`, `--output`, `--quiet`, `--strict-exit` |
| `apprentice lifecycle` | Run a user-confirmed local backend lifecycle command (`start`, `load`, `unload`, `stop`). | `<action>`, `--profile`, `--confirm`, `--api-url`, `--format`, `--output`, `--quiet`, `--strict-exit` |
| `apprentice mcp` | Start the pure-stdlib JSON-RPC 2.0 MCP stdio server. | *(stdio only)* |
| `apprentice hook` | Fast-path lifecycle hook handler (reads hook JSON from stdin). | *(zero-import fast-path)* |

---

## 2. Deterministic Exit Codes (`0` / `1` / `2`)

Strict headless exit codes are enforced automatically whenever you run `apprentice batch` or `apprentice digest`, pass `--strict-exit`, set `APPRENTICE_CLI_STRICT_EXIT=1`, or pass any headless flag (`--check`, `--require-gpu`, `--output`, `--quiet`, `--format summary|markdown`, or `--gpu-policy off|require`). Plain legacy invocations preserve `rc=0` JSON envelopes for backward compatibility.

| Exit Code | Constant | Meaning |
| :---: | :--- | :--- |
| **`0`** | `EXIT_OK` | Clean success / readiness check passed / all batch jobs clean. |
| **`1`** | `EXIT_FINDINGS` | Actionable findings (`review` `all_passed=false`, failed tests/validators, `draft` `needs_review`, `partial` result, or batch with findings and no hard errors). |
| **`2`** | `EXIT_ERROR` | Hard error, blocked/invalid input, timeout, `unavailable`/`offline`/`degraded_offload` GPU under `--gpu-policy require` or `status --check --require-gpu`, `wave_disabled`, or unsafe output/manifest path. |

---

## 3. GPU Policy, Output Formats & Safety Guards

### `--gpu-policy {auto,require,off}`

- **`auto`** *(default)*: Uses standard Apprentice routing with clean fallback to `0-GPU` when a local GPU is offline or degraded.
- **`off`**: Forces `0-GPU` execution (`gpu_allowed=False`) with zero backend probes — ideal for `<250 ms` Git hooks and CPU-only cron jobs.
- **`require`**: Probes backend readiness up front and fails closed with exit `2` if the backend is `OFFLINE`, `UNLOADED`, `degraded_offload`, or points to a non-loopback `--api-url`.

### `--format {json,summary,markdown}` & `--output <path>`

- Every output format runs recursive extended secret redaction (`redact_extended_secrets`) before writing to stdout or disk.
- `--output <path>` writes atomically (`mkstemp` + `fsync` + `os.replace`, `0600` on POSIX) and fails closed (`rc=2`) on symlink targets (existing or dangling), symlink parent/ancestor directories, directory or special/non-regular targets (FIFO/device/socket), missing parent directories, Windows reserved filenames (`CON`, `NUL`, `COM1–COM9`, `LPT1–LPT9`), control characters, and forbidden directory segments (`.ssh`, `.gnupg`, `.aws`, `credentials`).

---

## 4. Declarative Batch Worker (`apprentice batch`)

`apprentice batch` runs up to `64` read-only jobs from a JSON (`{"jobs": [...]}` or `[...]`) or JSONL manifest (`<= 256 KiB`) from a file or stdin (`--manifest -`):

- **Allowed job commands:** `read`, `review`, `status` only (`draft`, `lifecycle`, `mcp`, and `hook` are rejected fail-closed).
- **Monotonic GPU policy:** Individual jobs may only restrict the batch `--gpu-policy` (e.g., `require` → `off`), never escalate (`off` → `auto`/`require` is rejected fail-closed).
- **Concurrency & ordering:** `--max-workers auto` caps at `4` workers for `0-GPU` and `2` workers for GPU (coordinating with `SprintManager`'s cross-process `gpu_gate.lock`). Results always emit in exact manifest order (`index 0..N-1`). Pass `--fail-fast` to run sequentially and mark remaining jobs `skipped` after the first non-zero job.

### Example JSONL Manifest (`daily_checks.jsonl`)

```jsonl
# Read-only repository and runtime health checks
{"id": "gpu_ready", "cmd": "status", "check": true, "require_gpu": false}
{"id": "pkg_outline", "cmd": "read", "mode": "outline", "files": ["apprentice/__init__.py"]}
{"id": "cpu_review", "cmd": "review", "files": ["apprentice/__init__.py"], "include_git_diff": false, "focus": ""}
```

### Example Invocations

```bash
# 1. Pre-flight GPU readiness gate (exit 0 only when ONLINE_READY & non-degraded)
apprentice status --check --require-gpu --quiet

# 2. Fast 0-GPU Git hook check (<250 ms, exit 1 on findings, exit 2 on error)
apprentice review --repo /path/to/repo --gpu-policy off --format summary --strict-exit

# 3. Multi-job batch piped via stdin to an atomic Markdown report
cat daily_checks.jsonl | apprentice batch \
  --manifest - \
  --repo /path/to/repo \
  --gpu-policy off \
  --max-workers 4 \
  --format markdown \
  --output /path/to/reports/daily_report.md \
  --quiet

# 4. Digest an untrusted log or message payload locally (0 cloud quota, data-only framing)
cat untrusted_alerts.log | apprentice digest \
  --task "Group alerts by severity and list distinct root causes." \
  --input - \
  --gpu-policy auto \
  --format markdown \
  --output /path/to/reports/alert_digest.md \
  --quiet
```

---

*Authored with AI co-engineering assistance and verified via automated unit, sandbox, and portability gates.*
