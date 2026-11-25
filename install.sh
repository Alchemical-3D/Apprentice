#!/usr/bin/env bash
set -euo pipefail

# Apprentice v5.0 Cross-Platform POSIX Installer (Linux / macOS)
# Pure Python 3.10+ stdlib — 0 pip installs, 0 venvs, zero-churn parity.
# Usage: bash install.sh [--client antigravity|claude|cursor|generic|all] [TARGET_DIR]

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
PYTHON_BIN="${APPRENTICE_PYTHON:-$(command -v python3)}"
CLIENT="antigravity"
CUSTOM_TARGET=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --client)
      CLIENT="${2:?Missing value for --client}"
      shift 2
      ;;
    -h|--help)
      echo "Usage: bash install.sh [--client antigravity|claude|cursor|generic|all] [TARGET_DIR]"
      exit 0
      ;;
    *)
      CUSTOM_TARGET="$1"
      shift
      ;;
  esac
done

if [[ -z "${PYTHON_BIN}" ]]; then
  echo "[ERROR] python3 (>=3.10) not found on PATH." >&2
  exit 1
fi

render_bundle() {
  local kind="$1"
  local target_dir="$2"
  local stage_dir
  stage_dir="$(mktemp -d)"

  mkdir -p "${stage_dir}/rules" "${stage_dir}/skills/apprentice"
  cp "${REPO_ROOT}/plugin/plugin.json" "${stage_dir}/plugin.json"
  cp "${REPO_ROOT}/plugin/rules/AGENTS.md" "${stage_dir}/rules/AGENTS.md"
  cp "${REPO_ROOT}/plugin/skills/apprentice/SKILL.md" "${stage_dir}/skills/apprentice/SKILL.md"

  "${PYTHON_BIN}" -c "
import pathlib, sys
repo = pathlib.Path(sys.argv[1]).resolve().as_posix()
py, dst, kind = sys.argv[2], pathlib.Path(sys.argv[3]), sys.argv[4]
mcp_tpl = (pathlib.Path(sys.argv[1]) / 'plugin' / 'mcp_config.json.template').read_text(encoding='utf-8')
(dst / 'mcp_config.json').write_text(mcp_tpl.replace('{{APPRENTICE_REPO_ROOT}}', repo).replace('{{PYTHON_BIN}}', py), encoding='utf-8')
if kind == 'antigravity':
    htpl = (pathlib.Path(sys.argv[1]) / 'plugin' / 'hooks.json.template').read_text(encoding='utf-8')
    (dst / 'hooks.json').write_text(htpl.replace('{{APPRENTICE_REPO_ROOT}}', repo).replace('{{PYTHON_BIN}}', py), encoding='utf-8')
elif kind == 'claude':
    htpl = (pathlib.Path(sys.argv[1]) / 'plugin' / 'claude_hooks.json.template').read_text(encoding='utf-8')
    (dst / 'hooks.json').write_text(htpl.replace('{{APPRENTICE_REPO_ROOT}}', repo).replace('{{PYTHON_BIN}}', py), encoding='utf-8')
elif kind == 'cursor':
    agents = (dst / 'rules' / 'AGENTS.md').read_text(encoding='utf-8')
    (dst / 'rules' / 'apprentice.mdc').write_text('---\ndescription: Apprentice v5 local sidecar gate\nalwaysApply: true\n---\n\n' + agents, encoding='utf-8')
" "${REPO_ROOT}" "${PYTHON_BIN}" "${stage_dir}" "${kind}"

  if [[ -d "${target_dir}" ]] && diff -rq "${stage_dir}" "${target_dir}" >/dev/null 2>&1; then
    echo "[OK] Apprentice v5.0 (${kind}) already in sync: ${target_dir}"
  else
    mkdir -p "${target_dir}"
    find "${target_dir}" -mindepth 1 -maxdepth 1 -exec rm -rf {} +
    cp -R "${stage_dir}/." "${target_dir}/"
    echo "[OK] Installed Apprentice v5.0 (${kind}) to: ${target_dir}"
  fi
  rm -rf "${stage_dir}"
}

install_one() {
  local kind="$1"
  local target_dir="${CUSTOM_TARGET}"
  if [[ -z "${target_dir}" ]]; then
    case "${kind}" in
      antigravity) target_dir="${HOME}/.gemini/config/plugins/apprentice" ;;
      claude)      target_dir="${HOME}/.claude/apprentice" ;;
      cursor)      target_dir="${HOME}/.cursor/apprentice" ;;
      generic)     target_dir="${PWD}/.apprentice-plugin" ;;
      *) echo "[ERROR] Unknown --client '${kind}'. Use: antigravity, claude, cursor, generic, all." >&2; exit 1 ;;
    esac
  fi
  render_bundle "${kind}" "${target_dir}"
}

if [[ "${CLIENT}" == "all" ]]; then
  for c in antigravity claude cursor; do
    CUSTOM_TARGET="" install_one "${c}"
  done
else
  install_one "${CLIENT}"
fi
echo "     Python: ${PYTHON_BIN} (pure stdlib, 0 venv required)"
echo "     Repo  : ${REPO_ROOT}"
