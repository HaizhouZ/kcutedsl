#!/usr/bin/env bash
set -euo pipefail

# KVerus-style skill & governance installer for downstream CuTe DSL repositories.
# Usage:
#   ./scripts/install-skills.sh <target_dir> [--mode copy|symlink] [--skills-dir skills] [--with-agents] [--with-ci] [--all] [--force]

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

MODE="copy"
SKILLS_SUBDIR="skills"
WITH_AGENTS=0
WITH_CI=0
WITH_CODEOWNERS=0
FORCE=0
TARGET_DIR=""

usage() {
  cat <<'EOF'
Usage: install-skills.sh <target_project_dir> [options]

Options:
  --mode copy|symlink   How to install skills (default: copy)
  --skills-dir <rel>    Destination skills subdir inside target project (default: skills)
  --with-agents         Copy templates/AGENTS.template.md -> <target>/AGENTS.md
  --with-ci             Copy templates/ci.template.yml -> <target>/.github/workflows/kcutedsl-ci.yml
  --with-codeowners     Copy templates/CODEOWNERS.template -> <target>/.github/CODEOWNERS
  --all                 Install skills + AGENTS.md + CI workflow + CODEOWNERS
  --force               Overwrite existing destination files/symlinks
  -h, --help            Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode)
      MODE="${2:?--mode requires copy or symlink}"
      shift 2
      ;;
    --skills-dir)
      SKILLS_SUBDIR="${2:?--skills-dir requires a relative path}"
      shift 2
      ;;
    --with-agents)
      WITH_AGENTS=1
      shift
      ;;
    --with-ci)
      WITH_CI=1
      shift
      ;;
    --with-codeowners)
      WITH_CODEOWNERS=1
      shift
      ;;
    --all)
      WITH_AGENTS=1
      WITH_CI=1
      WITH_CODEOWNERS=1
      shift
      ;;
    --force)
      FORCE=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    -*)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
    *)
      if [[ -z "${TARGET_DIR}" ]]; then
        TARGET_DIR="$1"
      else
        echo "Unexpected extra positional argument: $1" >&2
        exit 2
      fi
      shift
      ;;
  esac
done

if [[ -z "${TARGET_DIR}" ]]; then
  echo "Error: <target_project_dir> is required." >&2
  usage >&2
  exit 2
fi

if [[ "${MODE}" != "copy" && "${MODE}" != "symlink" ]]; then
  echo "Error: --mode must be 'copy' or 'symlink', got '${MODE}'." >&2
  exit 2
fi

mkdir -p "${TARGET_DIR}/${SKILLS_SUBDIR}"

installed_count=0
for skill_src in "${REPO_ROOT}"/skills/kcutedsl-*; do
  [[ -d "${skill_src}" ]] || continue
  skill_name="$(basename "${skill_src}")"
  skill_dst="${TARGET_DIR}/${SKILLS_SUBDIR}/${skill_name}"

  if [[ -e "${skill_dst}" || -L "${skill_dst}" ]]; then
    if [[ "${FORCE}" -eq 1 ]]; then
      rm -rf "${skill_dst}"
    else
      echo "[skip] ${skill_dst} already exists (pass --force to replace)"
      continue
    fi
  fi

  if [[ "${MODE}" == "symlink" ]]; then
    ln -s "${skill_src}" "${skill_dst}"
  else
    cp -R "${skill_src}" "${skill_dst}"
  fi
  echo "[ok] installed skill '${skill_name}' (${MODE}) -> ${skill_dst}"
  installed_count=$((installed_count + 1))
done

install_template() {
  local src="$1"
  local dst="$2"
  mkdir -p "$(dirname "${dst}")"
  if [[ -e "${dst}" && "${FORCE}" -ne 1 ]]; then
    echo "[skip] ${dst} already exists (pass --force to replace)"
    return
  fi
  cp "${src}" "${dst}"
  echo "[ok] installed template -> ${dst}"
}

if [[ "${WITH_AGENTS}" -eq 1 ]]; then
  install_template "${REPO_ROOT}/templates/AGENTS.template.md" "${TARGET_DIR}/AGENTS.md"
fi

if [[ "${WITH_CI}" -eq 1 ]]; then
  install_template \
    "${REPO_ROOT}/templates/ci.template.yml" \
    "${TARGET_DIR}/.github/workflows/kcutedsl-ci.yml"
  install_template "${REPO_ROOT}/src/kCuteDSL/linter/sgconfig.yml" "${TARGET_DIR}/sgconfig.yml"
  install_template \
    "${REPO_ROOT}/src/kCuteDSL/linter/rules/kcutedsl.yml" \
    "${TARGET_DIR}/rules/kcutedsl.yml"
fi

if [[ "${WITH_CODEOWNERS}" -eq 1 ]]; then
  install_template \
    "${REPO_ROOT}/templates/CODEOWNERS.template" \
    "${TARGET_DIR}/.github/CODEOWNERS"
fi

echo "Done: installed ${installed_count} kCuteDSL skill(s) into ${TARGET_DIR}."
