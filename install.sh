#!/usr/bin/env bash
set -euo pipefail

# Apprentice v3.0 Cross-Platform POSIX Installer (Linux / macOS)
# Zero third-party Python dependencies — uses system python3 directly.
# Preserves zero-churn parity (only updates target dir when rendered contents differ).

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
PYTHON_BIN="${APPRENTICE_PYTHON:-$(command -v python3)}"
TARGET_DIR="${1:-${HOME}/.gemini/config/plugins/apprentice}"

if [[ -z "${PYTHON_BIN}" ]]; then
  echo "[ERROR] python3 (>=3.10) not found on PATH." >&2
  exit 1
fi

STAGE_DIR="$(mktemp -d)"
trap 'rm -rf "${STAGE_DIR}"' EXIT

mkdir -p "${STAGE_DIR}/rules" "${STAGE_DIR}/skills/apprentice"
cp "${REPO_ROOT}/plugin/plugin.json" "${STAGE_DIR}/plugin.json"
cp "${REPO_ROOT}/plugin/rules/AGENTS.md" "${STAGE_DIR}/rules/AGENTS.md"
cp "${REPO_ROOT}/plugin/skills/apprentice/SKILL.md" "${STAGE_DIR}/skills/apprentice/SKILL.md"

"${PYTHON_BIN}" -c "
import pathlib, sys
repo = pathlib.Path(sys.argv[1]).resolve().as_posix()
py = sys.argv[2]
dst = pathlib.Path(sys.argv[3])
for name in ('mcp_config.json', 'hooks.json'):
    tpl = (pathlib.Path(sys.argv[1]) / 'plugin' / f'{name}.template').read_text(encoding='utf-8')
    rendered = tpl.replace('{{APPRENTICE_REPO_ROOT}}', repo).replace('{{PYTHON_BIN}}', py)
    (dst / name).write_text(rendered, encoding='utf-8')
" "${REPO_ROOT}" "${PYTHON_BIN}" "${STAGE_DIR}"

if [[ -d "${TARGET_DIR}" ]] && diff -rq "${STAGE_DIR}" "${TARGET_DIR}" >/dev/null 2>&1; then
  echo "[OK] Apprentice v3.0 plugin already in sync: ${TARGET_DIR}"
  exit 0
fi

mkdir -p "$(dirname "${TARGET_DIR}")"
rm -rf "${TARGET_DIR}"
cp -R "${STAGE_DIR}" "${TARGET_DIR}"

echo "[OK] Installed Apprentice v3.0 plugin to: ${TARGET_DIR}"
echo "     Python: ${PYTHON_BIN} (pure stdlib, 0 venv required)"
echo "     Repo  : ${REPO_ROOT}"
