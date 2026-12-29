# 🚀 Apprentice Quick-Start & Setup Guide (`r2.0.0`)

**Pi-First `r2.0.0` Installation, Portable MCP `stdio` Wiring, Headless CLI & Optional Local GPU Setup**

> [!NOTE]
> **Harness Support & Release Focus (`r2.0.0`)**
>
> **Pi** (`clients/pi/index.ts`) is the Tier-1 native harness in `r2.0.0`, backed by a portable `stdio` MCP server (`python3 -B -m apprentice mcp`) and headless CLI (`python3 -B -m apprentice <cmd>`) that share the exact same core router. Cross-harness installer flags (`--client`, `--inspect`, `--upgrade`, `--sync-installed`) are scheduled for **`r2.2.0`** after **`r2.1.0`** expands `GPU-S / M / L` capabilities (see [`ROADMAP.md`](../ROADMAP.md)).

---

## 1. Prerequisites

- **Python `>=3.10`** using standard library modules only (`0` pip dependencies required).
- **Git** for cloning pinned release tags (`r2.0.0`) and collecting workspace diffs with `--diff`.
- **Optional Local GPU Server (Early in `r2.0.0`):** Any OpenAI-compatible loopback server (`llama.cpp` `llama-server`, LM Studio, or Ollama) serving standard OpenAI-compatible models and chat-completions endpoints on `127.0.0.1`. Not required for `0-GPU` mode.

---

## 2. Official Release Install (Pi-First `r2.0.0`)

Install from the pinned `r2.0.0` release tag rather than an unpinned development branch:

```bash
# 1. Clone the official r2.0.0 release tag
git clone --branch r2.0.0 --depth 1 https://github.com/Alchemical-3D/Apprentice.git ~/Apprentice

# 2. Preview ownership checks with zero disk mutations
python3 -B ~/Apprentice/scripts/install.py --mode copy --dry-run

# 3. Install into ~/.pi/agent/extensions/apprentice (default target)
python3 -B ~/Apprentice/scripts/install.py --mode copy

# 4. Verify runtime health, containment guard, and sidecar probe status
PYTHONPATH=~/Apprentice python3 -B -m apprentice doctor
```

Restart Pi after Step 3 so it loads the updated `clients/pi/index.ts` extension. The installer writes an explicit `.apprentice-managed.json` sentinel (`owner: apprentice-v2`) and refuses to touch foreign or unmanaged directories.

If you prefer live source tracking during local development, substitute `--mode symlink` and optionally specify `--target-dir /path/to/pi/extensions/apprentice`.

---

## 3. MCP `stdio` Client Setup (Antigravity, Cursor & Generic Clients)

Any MCP-compatible client can launch Apprentice directly over `stdio` JSON-RPC 2.0 using the exact same pure-stdlib core:

```json
{
  "mcpServers": {
    "apprentice_sidecar": {
      "command": "python3",
      "args": ["-B", "-m", "apprentice", "mcp"],
      "env": {
        "PYTHONPATH": "/path/to/Apprentice"
      }
    }
  }
}
```

Replace that placeholder path with the absolute path to your local clone, or install the package into your Python environment in editable mode (`pip install --no-deps --no-build-isolation -e ~/Apprentice`) so `PYTHONPATH` is no longer needed.

The MCP server exposes `3` tools over JSON-RPC 2.0: `apprentice_read`, `apprentice_sieve`, and `apprentice_status`. Always pass an absolute workspace path in `repo` rather than `.`.

---

## 4. Headless CLI Quick Check

You can run Apprentice directly from any terminal or CI script without launching an AI harness:

```bash
# Check runtime diagnostics and sidecar availability
PYTHONPATH=~/Apprentice python3 -B -m apprentice status --json

# Sieve a noisy test or build log from stdin while keeping errors intact
pytest -v | PYTHONPATH=~/Apprentice python3 -B -m apprentice sieve -

# Batch-read files with line anchors and a focused question
PYTHONPATH=~/Apprentice python3 -B -m apprentice read --repo /path/to/repo src/a.py src/b.py -q "where are retries configured?"

# Run deterministic 0-GPU syntax and secret checks
PYTHONPATH=~/Apprentice python3 -B -m apprentice review --repo /path/to/repo --file src/a.py --strict-exit
```

---

## 5. Optional Local GPU Sidecar Configuration

By default, Apprentice runs in `APPRENTICE_GPU_GATE=auto`. When a local server is offline, health probes time out in `0.15s` (cached for `30.0s`) and Apprentice stays on instant `0-GPU` handling with zero latency penalty.

- **Auto-Probed Loopback Endpoints:** `http://127.0.0.1:8080/v1`, `http://127.0.0.1:1234/v1`, and `http://127.0.0.1:11434/v1`.
- **Force Strict `0-GPU` Mode:** Set `APPRENTICE_GPU_GATE=off` (also accepts `0`, `0gpu`, `false`, or `disabled`).
- **Explicit Sidecar URL or Model:** Set `APPRENTICE_SIDECAR_URL=http://127.0.0.1:8080/v1` and optionally `APPRENTICE_SIDECAR_MODEL=<model_id>`.

<p align="center">
  <img src="images/diagram_how_apprentice_works.svg" alt="How Apprentice r2.0.0 Works: Host Surfaces, Core Router, and Scaling Path" width="100%" />
</p>

> [!TIP]
> **Looking Ahead to `r2.1.0` (`GPU-S / M / L`)**
>
> In `r2.0.0`, local GPU synthesis intentionally uses conservative Do-No-Harm floors (`3,200` input tokens local, `4,500` cloud) so small and medium payloads stay instant on CPU. Dedicated `GPU-S`, `GPU-M`, and `GPU-L` hardware tier scaling for `50 KB+` codebases, wide diffs, and unstructured outputs is next in [`ROADMAP.md`](../ROADMAP.md).
