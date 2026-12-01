#!/usr/bin/env bash
set -euo pipefail

# Apprentice r1.0.0 Cross-Platform POSIX Installer Shim (Linux / macOS)
# Pure Python 3.10+ stdlib — 0 pip installs, 0 venvs, zero-churn parity.
# Usage: bash install.sh [--client antigravity|claude|cursor|generic|all] [--uninstall] [--dry-run] [TARGET_DIR]

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
PYTHON_BIN="${APPRENTICE_PYTHON:-$(command -v python3 || true)}"

if [[ -z "${PYTHON_BIN}" ]]; then
  echo "[ERROR] python3 (>=3.10) not found on PATH. Set APPRENTICE_PYTHON or install Python 3.10+." >&2
  exit 1
fi

exec "${PYTHON_BIN}" -B "${REPO_ROOT}/scripts/install.py" --python "${PYTHON_BIN}" "$@"
