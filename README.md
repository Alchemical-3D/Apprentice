# Apprentice v2 (Clean-Sheet Rebuild)

**Priority Order:** `Portability > Efficiency > Speed`

Apprentice v2 is a pure Python 3.10+ standard-library efficiency and speed sidecar engineered from first principles for **Pi**, **MCP**, and **headless CLI** workflows.

## Architecture ("Lens + Scalpel")
- **Single Authoritative Core (`apprentice/core/`):** Zero third-party dependencies, single decision path (`decide_and_execute`), universal payload signal classification, live host-speed GPU breakeven routing, single-flight GPU semaphore, and deterministic CPU `#L` grounding verification.
- **Pi-First Client (`clients/pi/index.ts`):**
  - Zero-tax native `tool_call` containment guard + `tool_result` lens (automatic `<10 ms` log sieving on noisy `bash` output, strictly edit-safe raw passthrough on small/dense native `read` output).
  - One ultra-lean `apprentice_read(paths, question?, diff?)` tool for multi-file and `git diff` batching.
- **Thin Protocol Adapters (`apprentice/adapters/`):**
  - `python3 -m apprentice mcp` — MCP stdio JSON-RPC 2.0 server.
  - `python3 -m apprentice <read|sieve|status|doctor>` — headless CLI.
  - `python3 -m apprentice worker` — persistent JSONL worker serving Pi.
- **Fail-Closed Installer (`scripts/install.py`):** Explicit `.apprentice-managed.json` ownership guard prevents overwriting or deleting unmanaged extensions.

## Verification
```bash
python3 -B -m unittest discover -s tests -p "test_*.py"
python3 -B scripts/check_metrics_drift.py
```
