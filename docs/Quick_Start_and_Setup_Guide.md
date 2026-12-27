# Quick-Start & Setup Guide (`r1.4.2` — Pi-First)

[Main Landing Page](../README.md) · [Local GPU Tuning](Local_GPU_Tuning_Guide.md) · [Benchmarks & Savings](Benchmarks_and_Savings_Explained.md) · [CLI & Headless](CLI_and_Headless_Automation_Guide.md) · [FAQ](FAQ.md)

Apprentice runs on **Python `3.10+` standard library only** (`0` pip dependencies, `0` virtualenvs, `0` external telemetry). Official `r1.4.2` native harness support is **Pi-First** (`clients/pi/`), while the core Python engine (`apprentice/`), `stdio` MCP server, and cross-platform installer remain harness-agnostic for other MCP clients.

---

## 1. Quick Install (`r1.4.2` — Pi-First)

### Linux / macOS

```bash
# 1. Clone the official r1.4.2 release
git clone --branch r1.4.2 --depth 1 https://github.com/Alchemical-3D/Apprentice.git ~/Apprentice

# 2. Preview (optional) and install the native Pi extension
bash ~/Apprentice/install.sh --client pi --dry-run
bash ~/Apprentice/install.sh --client pi

# 3. Verify health
python3 -B -m apprentice status --check
```

### Windows PowerShell

```powershell
# 1. Clone the official r1.4.2 release
git clone --branch r1.4.2 --depth 1 https://github.com/Alchemical-3D/Apprentice.git $HOME\Apprentice

# 2. Preview (optional) and install the native Pi extension
.\install.ps1 -Client pi -DryRun
.\install.ps1 -Client pi

# 3. Verify health
python -B -m apprentice status --check
```

Restart `pi` cleanly after installing. Pi state stays isolated under `~/.cache/apprentice-pi` (`%LOCALAPPDATA%\apprentice-pi` on Windows) so it never collides with other clients. Background results and split-compute review alerts are delivered at turn boundaries without interrupting active edits, and high-context (`>= 128K`) local primary models automatically unlock wider local slice, bash, and small-batch fast paths while keeping cloud `4 KB` floors unchanged.

---

## 2. AI-Guided Setup Checklist (Optional)

If you want your coding assistant to install and verify Apprentice for you, clone `r1.4.2` locally first and ask your agent to follow this sequence:

1. **Inspect First (Read-Only):** Confirm Python `>= 3.10`, check existing client installs via `python3 -B scripts/install.py --inspect`, and probe local GPUs via `python3 -B -m apprentice status`.
2. **Choose Hardware Mode:**
   - **`0-GPU` (Default, Instant):** Works on any laptop or CPU-only workstation immediately (`0 GB` VRAM).
   - **Local GPU (`Tier S / M / L`):** Optional upgrade if you have `>= 8 GiB` VRAM and a local OpenAI-compatible server.
3. **Install Safely:** Run `python3 -B scripts/install.py --client pi --dry-run` before applying `python3 -B scripts/install.py --client pi`.
4. **Verify:** Run `python3 -B -m apprentice status --check` (and `python3 -B -m apprentice calibrate` if a local GPU server is running).

---

## 3. Optional: Add a Local GPU (`Tier S / M / L`)

Apprentice delivers substantial whole-suite savings on CPU alone (`0-GPU`), and automatically scales up when it detects a local OpenAI-compatible server on `127.0.0.1` (`llama.cpp` `:8080`, LM Studio `:1234`, or Ollama `:11434`).

| Detected VRAM | Apprentice Tier | Typical Local Model | Unlocked Capabilities |
| :--- | :--- | :--- | :--- |
| **`0 GB` / Battery** | **`0-GPU`** | None (Pure Python CPU) | AST outlines, targeted extracts, `bash_sieve`, bounded slices, tests & validators. |
| **`8 GiB`** | **`Tier S`** | `4B–8B` (`1` slot) | Single-file semantic Q&A and small single-file GPU reviews. |
| **`12–24 GiB`** | **`Tier M`** | `12B–26B` (`2` slots) | Multi-file grounded Q&A, `tasks=[<=2]`, PR diff reviews, `30–80L` bounded drafts. |
| **`24–32+ GiB`** | **`Tier L`** | `27B–35B+` (`2–3` slots) | `tasks=[<=3]`, `<=12f` reviews, `30–130L` drafts, async `deep=True`, split-compute background review. |

### Minimal `llama-server` Launch Example

```bash
llama-server \
  -m /path/to/your-model.gguf \
  --host 127.0.0.1 --port 8080 \
  --jinja --flash-attn on --parallel 2 --kv-unified \
  --ctx-size 32768 --cache-ram 1024
```

Once your server is running, calibrate Apprentice and tune flags using the [Local GPU Tuning Guide](Local_GPU_Tuning_Guide.md):

```bash
python3 -B -m apprentice calibrate
python3 -B -m apprentice status --check
```

---

## 4. Other MCP Clients & Standalone CLI

Official `r1.4.2` harness support is **Pi-First** (`clients/pi/`), with additional official harness packages planned for `r1.5.0`+. Until then, the core Python engine and `stdio` MCP server work with any MCP client:

| Client Flag / Method | Target / Transport | Command |
| :--- | :--- | :--- |
| **`pi`** *(Official `r1.4.2`)* | `~/.pi/agent/extensions/apprentice` | `bash install.sh --client pi` |
| **`claude` / `cursor` / `generic`** | Standard `stdio` MCP config | `python3 -B scripts/install.py --client <claude\|cursor\|generic>` |
| **Standalone PyPI (`uvx`)** | Zero-clone MCP stdio server | `uvx apprentice-mcp` |
| **Headless CLI** | Direct shell / CI automation | `python3 -B -m apprentice status` |

> [!TIP]
> **Using Another Client?** Because `apprentice/` and `apprentice/mcp_stdio.py` are harness-agnostic, you can point your own AI assistant at this repository and ask it to wire `apprentice-mcp` (or port the thin `clients/pi/` adapter) for your editor.

---

## 5. Inspect, Upgrade & Uninstall

```bash
# Inspect all installed clients and sync status
python3 -B scripts/install.py --inspect

# Safely uninstall a manifest-tracked client install
bash ~/Apprentice/install.sh --client pi --uninstall
# Windows PowerShell:
# .\install.ps1 -Client pi -Uninstall
```

For full release upgrades and rollback steps, see [`APPRENTICE_UPDATE.md`](../APPRENTICE_UPDATE.md).
