# Apprentice Upgrade Guide (`r1.4.2` — Pi-First)

[Main Landing Page](README.md) · [Quick-Start & Setup](docs/Quick_Start_and_Setup_Guide.md) · [Changelog](CHANGELOG.md) · [FAQ](docs/FAQ.md)

This guide gives you (or your AI coding assistant) a safe, 4-step procedure to inspect, upgrade, re-sync, and verify Apprentice without losing local configuration or breaking installed clients.

> [!IMPORTANT]
> **Global Upgrade Boundaries**
>
> - **Read-only first:** Always inspect installed state (`--inspect`) and run `--dry-run` before mutating client folders.
> - **Never delete user config:** Leave `~/.config/apprentice/validators.json`, `.apprentice.json`, and local LLM servers untouched.
> - **Pi restart rule:** After upgrading the Pi extension (`--client pi` or `--sync-installed`), restart `pi` cleanly rather than using `/reload` so sibling TypeScript modules reload cleanly.

---

## Step 1 — Read-Only Inspection *(0 Disk Mutations)*

```bash
cd ~/Apprentice
python3 -B scripts/install.py --inspect
git status --short
```

Confirm:
- `repo_version`, `git_sha`, `git_tag`, and `worktree_dirty`
- All `installed_clients` (`pi`, plus any optional `claude` / `cursor` / `generic` / `antigravity` installs)
- Stop and confirm with the user if `worktree_dirty` is `true` before pulling or switching tags.

---

## Step 2 — Acquire the Target Release & Record Rollback Anchor

Record the current commit SHA (`git rev-parse --short HEAD`) as your rollback anchor, then fetch and check out the target release tag (for example `r1.4.2`):

```bash
git rev-parse --short HEAD
git fetch --tags origin
git checkout r1.4.2
```

Read `CHANGELOG.md` in the checked-out release to check whether GPU recalibration or client re-sync is required.

---

## Step 3 — Dry-Run Preview & Client Re-Sync

Preview all file writes first, then sync your installed clients:

```bash
# Preview changes (no writes)
python3 -B scripts/install.py --sync-installed --dry-run

# Apply sync to all already-installed clients (or target --client pi specifically)
python3 -B scripts/install.py --sync-installed
```

To sync only the official Pi extension without touching any other client:

```bash
python3 -B scripts/install.py --client pi
```

---

## Step 4 — Verification Gate & Clean Restart

```bash
python3 -B scripts/install.py --inspect
python3 -B -m apprentice status --check
python3 -B -m unittest discover -s tests
```

Confirm:
- Every synced client shows `in_sync: true` and the target version (`1.4.2`)
- Offline unit tests pass (`496/496` tests)
- Restart `pi` cleanly to load the updated extension.

---

## Emergency Rollback

If a regression appears after upgrading, roll back to the SHA or previous release tag recorded in Step 2:

```bash
cd ~/Apprentice
git checkout <previous_tag_or_sha>
python3 -B scripts/install.py --sync-installed --dry-run
python3 -B scripts/install.py --sync-installed
python3 -B scripts/install.py --inspect
```

*(On Windows PowerShell, substitute `py -3` or `python` for `python3`.)*
