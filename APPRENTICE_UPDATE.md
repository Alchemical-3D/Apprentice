# 🔄 Apprentice Update, Migration & Rollback Guide (`r2.0.0`)

**Safe, Dry-Run-First Upgrade Workflow for Installed Apprentice Runtimes**

> [!IMPORTANT]
> **Hard Boundaries**
>
> 1. **Always preview with `--dry-run` first** so the ownership check confirms your target directory before anything changes on disk.
> 2. **Never delete or overwrite unmanaged directories manually.** `scripts/install.py` checks `.apprentice-managed.json` (`owner: apprentice-v2`) and refuses foreign paths fail-closed.
> 3. **Never touch unrelated plugins, memory vaults, or secret files** (`.env*`, SSH keys, OAuth JSONs) during an Apprentice upgrade.

---

## Step 1: Inspect Current State (`0` Disk Mutations)

Record your current commit SHA so you can roll back cleanly if needed, then verify local runtime health:

```bash
cd ~/Apprentice
git rev-parse HEAD
PYTHONPATH=~/Apprentice python3 -B -m apprentice doctor
python3 -B scripts/install.py --dry-run
```

If you are upgrading from **`v1` (`r1.4.2` or earlier)**, notice that `r2.0.0` checks for the new `apprentice-v2` ownership marker in `.apprentice-managed.json`. If `--dry-run` reports an older `v1` directory without the `v2` sentinel, back up or remove the old `v1` extension directory cleanly before running Step 3.

---

## Step 2: Fetch Target Release Tag

Pull the official release tag (such as `r2.0.0`) and review [`CHANGELOG.md`](CHANGELOG.md) for any Upgrade Impact notes:

```bash
git fetch --tags origin
git checkout r2.0.0
```

---

## Step 3: Dry-Run Preview & Apply Upgrade

Preview the installation plan with zero disk writes, then apply with `--mode copy` (default) or `--mode symlink`:

```bash
# Preview ownership checks (0 disk mutations)
python3 -B scripts/install.py --mode copy --dry-run

# Apply upgrade into the default Pi extension path (~/.pi/agent/extensions/apprentice)
python3 -B scripts/install.py --mode copy
```

To target a custom extension directory, pass `--target-dir /path/to/pi/extensions/apprentice`.

### Upgrading From `v1` (`r1.4.2`) to `r2.0.0`
- **Pi Extension:** Re-sync `~/.pi/agent/extensions/apprentice` using `scripts/install.py --mode copy` and restart Pi so it loads the lean `1`-tool `clients/pi/index.ts` worker.
- **Legacy `v1` Hooks:** Existing `v1` hook templates remain harmless no-ops during transition, though you can safely remove old `v1` hook entries from client configs once `r2.0.0` is active.
- **MCP Clients:** Point your MCP `stdio` config to `python3 -B -m apprentice mcp` with `PYTHONPATH` set to your `Apprentice` checkout (or install editable via `pip install --no-deps --no-build-isolation -e ~/Apprentice`).
- **Environment Switches:** Replace retired `v1` flags with the streamlined `r2.0.0` variables documented in [Commands & Reference](docs/Commands_and_Reference_Guide.md).

---

## Step 4: Offline Verification Gate

Confirm the updated runtime, MCP diagnostics, and automated drift checks all report healthy:

```bash
PYTHONPATH=~/Apprentice python3 -B -m apprentice doctor
PYTHONPATH=~/Apprentice python3 -B -m apprentice status --json
python3 -B scripts/check_metrics_drift.py
```

Verify that `doctor` reports `ok=True`, `stdlib_only=True`, and `containment_guard=True`, and that `check_metrics_drift.py` exits with `ok: true`.

---

## Emergency Rollback & Clean Removal

To roll back to a previous commit or tag recorded in Step 1, check out that ref and re-install:

```bash
cd ~/Apprentice
git checkout <previous_sha_or_tag>
python3 -B scripts/install.py --mode copy
```

To remove an Apprentice-owned Pi extension cleanly without touching surrounding client files:

```bash
python3 -B scripts/install.py --uninstall --dry-run
python3 -B scripts/install.py --uninstall
```
