#!/usr/bin/env bash
# Point system/current at one of the site profiles in system/.
#
#   bash script/set_system.sh              # list profiles and show the active one
#   bash script/set_system.sh paraoffice   # activate the paraoffice profile
#   bash script/set_system.sh --force X    # replace a system/current that is a real directory
#
# system/current is a symlink (and gitignored), so it does not exist in a fresh
# clone. Code no longer needs it: PARADEX_SITE=<site> selects a profile for a
# single run without touching the working tree.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SYSTEM_DIR="${REPO_ROOT}/system"
CURRENT="${SYSTEM_DIR}/current"

list_profiles() {
    local entry
    for entry in "${SYSTEM_DIR}"/*/; do
        entry="$(basename "${entry}")"
        [ "${entry}" = "current" ] && continue
        [ "${entry}" = "*" ] && continue
        echo "${entry}"
    done
}

show_current() {
    if [ -L "${CURRENT}" ]; then
        echo "active: $(basename "$(readlink -f "${CURRENT}")")  (${CURRENT} -> $(readlink "${CURRENT}"))"
    elif [ -d "${CURRENT}" ]; then
        echo "active: ${CURRENT} is a real directory, not a symlink (legacy copy)"
    else
        echo "active: none (${CURRENT} does not exist)"
    fi
}

usage() {
    echo "Usage: $0 [--force] <system_name>"
    echo
    echo "Available profiles:"
    list_profiles | sed 's/^/  /'
    echo
    show_current
}

FORCE=0
SYSTEM_NAME=""
while [ "$#" -gt 0 ]; do
    case "$1" in
        -f|--force) FORCE=1 ;;
        -h|--help|-l|--list) usage; exit 0 ;;
        -*) echo "Unknown option: $1" >&2; usage >&2; exit 1 ;;
        *)
            if [ -n "${SYSTEM_NAME}" ]; then
                echo "Only one system name may be given (got '${SYSTEM_NAME}' and '$1')." >&2
                exit 1
            fi
            SYSTEM_NAME="$1"
            ;;
    esac
    shift
done

if [ -z "${SYSTEM_NAME}" ]; then
    usage
    exit 0
fi

if [ ! -d "${SYSTEM_DIR}/${SYSTEM_NAME}" ]; then
    echo "No such system profile: '${SYSTEM_NAME}' (looked for ${SYSTEM_DIR}/${SYSTEM_NAME})" >&2
    echo "Available profiles:" >&2
    list_profiles | sed 's/^/  /' >&2
    exit 1
fi

if [ -e "${CURRENT}" ] && [ ! -L "${CURRENT}" ]; then
    if [ "${FORCE}" -ne 1 ]; then
        echo "${CURRENT} exists and is not a symlink (an older set_system.sh copied files there)." >&2
        echo "It may hold local edits. Re-run with --force to replace it, or move it aside yourself." >&2
        exit 1
    fi
    echo "Removing existing non-symlink ${CURRENT} (--force)."
    rm -rf "${CURRENT}"
fi

# Create the link under a temporary name and rename it over the old one, so
# system/current is never missing even for an instant.
TMP_LINK="${SYSTEM_DIR}/.current.$$"
trap 'rm -f "${TMP_LINK}"' EXIT
ln -s "${SYSTEM_NAME}" "${TMP_LINK}"
mv -T "${TMP_LINK}" "${CURRENT}"

echo "system/current -> ${SYSTEM_NAME}"
show_current
