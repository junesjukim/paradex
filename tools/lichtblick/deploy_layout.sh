#!/usr/bin/env bash
#
# Deploy the paradex teleop layout as Lichtblick's baked-in default layout.
#
# WHY THIS SCRIPT EXISTS (read before you "just restart it"):
# The lichtblick container's /entrypoint.sh performs a ONE-SHOT string
# substitution at container start: it replaces the token
#   /*LICHTBLICK_SUITE_DEFAULT_LAYOUT_PLACEHOLDER*/
# inside index.html with the literal contents of /lichtblick/default-layout.json.
# Once substituted, the placeholder is GONE from index.html, so
#   docker restart lichtblick        <-- DOES NOT re-inject a changed layout
# The only way to pick up a new layout is to destroy the container and create a
# fresh one from the image.  That is exactly what this script does.
#
# Usage:
#   tools/lichtblick/deploy_layout.sh [options]
#
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# ---- defaults (all overridable) --------------------------------------------
HOST="10.10.0.1"                # OpenArm NUC, where the container runs
SSH_USER=""                     # empty -> use ssh's default user for that host
HTTP_PORT="8081"                # host port that serves the Lichtblick web app
CONTAINER_PORT="8080"           # port inside the container (caddy file-server)
BRIDGE_PORT="8765"              # foxglove_bridge websocket port on the NUC
CONTAINER="lichtblick"
IMAGE="ghcr.io/lichtblick-suite/lichtblick:1.22.1"
RESTART_POLICY="unless-stopped"
LOCAL_LAYOUT="${SCRIPT_DIR}/openarm_teleop_layout.json"
# Kept as a literal single-quoted string: $HOME is expanded by the REMOTE shell.
REMOTE_LAYOUT='$HOME/openarm_ros2/foxglove/paradex_teleop_layout.json'
ASSUME_YES=0
DRY_RUN=0
LOCAL_MODE=0

usage() {
    cat <<EOF
Deploy the paradex teleop layout to the Lichtblick container.

Options:
  --host HOST            host running the container (default: ${HOST})
  --user USER            ssh user (default: ssh config / current user)
  --port PORT            host HTTP port to publish (default: ${HTTP_PORT})
  --container-port PORT  port inside the container (default: ${CONTAINER_PORT})
  --bridge-port PORT     foxglove_bridge port, used for the connect URL (default: ${BRIDGE_PORT})
  --container NAME       container name (default: ${CONTAINER})
  --image IMAGE          image tag (default: ${IMAGE})
  --layout PATH          local layout JSON (default: ${LOCAL_LAYOUT})
  --remote-path PATH     where to store the layout on the host
                         (default: ${REMOTE_LAYOUT})
  --local                run docker here instead of over ssh (for testing)
  -y, --yes              do not ask before destroying a running container
  -n, --dry-run          print every command instead of running it
  -h, --help             this text

Examples:
  tools/lichtblick/deploy_layout.sh --dry-run
  tools/lichtblick/deploy_layout.sh --host 10.10.0.1 --yes
EOF
}

die() { printf '\nERROR: %s\n' "$*" >&2; exit 1; }
say() { printf '\n==> %s\n' "$*"; }

# ---- argument parsing -------------------------------------------------------
while [ $# -gt 0 ]; do
    case "$1" in
        --host)           HOST="${2:?--host needs a value}"; shift 2 ;;
        --user)           SSH_USER="${2:?--user needs a value}"; shift 2 ;;
        --port)           HTTP_PORT="${2:?--port needs a value}"; shift 2 ;;
        --container-port) CONTAINER_PORT="${2:?--container-port needs a value}"; shift 2 ;;
        --bridge-port)    BRIDGE_PORT="${2:?--bridge-port needs a value}"; shift 2 ;;
        --container)      CONTAINER="${2:?--container needs a value}"; shift 2 ;;
        --image)          IMAGE="${2:?--image needs a value}"; shift 2 ;;
        --layout)         LOCAL_LAYOUT="${2:?--layout needs a value}"; shift 2 ;;
        --remote-path)    REMOTE_LAYOUT="${2:?--remote-path needs a value}"; shift 2 ;;
        --local)          LOCAL_MODE=1; shift ;;
        -y|--yes)         ASSUME_YES=1; shift ;;
        -n|--dry-run)     DRY_RUN=1; shift ;;
        -h|--help)        usage; exit 0 ;;
        *)                usage >&2; die "unknown option: $1" ;;
    esac
done

if [ "$LOCAL_MODE" -eq 1 ]; then
    TARGET="localhost"
    WHERE="this machine"
else
    TARGET="${SSH_USER:+${SSH_USER}@}${HOST}"
    WHERE="${TARGET}"
fi

# ---- remote command helpers -------------------------------------------------
# run_remote CMD      -> run CMD; abort the script if CMD fails (no-op in --dry-run)
# capture_remote CMD  -> run CMD read-only, echo stdout, never abort the script
SSH_OPTS=(-o ConnectTimeout=10)

run_remote() {
    if [ "$DRY_RUN" -eq 1 ]; then
        printf '    [dry-run] %s\n' "$1"
        return 0
    fi
    if [ "$LOCAL_MODE" -eq 1 ]; then
        bash -c "$1"
    else
        ssh "${SSH_OPTS[@]}" "$TARGET" "$1"
    fi
}

capture_remote() {
    if [ "$LOCAL_MODE" -eq 1 ]; then
        bash -c "$1" 2>/dev/null || true
    else
        ssh "${SSH_OPTS[@]}" "$TARGET" "$1" 2>/dev/null || true
    fi
}

# ---- 1. validate the layout locally ----------------------------------------
say "Validating ${LOCAL_LAYOUT}"
[ -f "$LOCAL_LAYOUT" ] || die "layout file not found: ${LOCAL_LAYOUT}"

PYTHON_BIN="$(command -v python3 || command -v python || true)"
if [ -n "$PYTHON_BIN" ]; then
    "$PYTHON_BIN" - "$LOCAL_LAYOUT" <<'PY' || die "layout JSON is invalid -- fix it before deploying"
import json, sys
with open(sys.argv[1]) as handle:
    layout = json.load(handle)
for key in ("configById", "layout"):
    if key not in layout:
        raise SystemExit("layout is missing top-level key %r" % key)
print("    JSON ok: %d panels" % len(layout["configById"]))
PY
else
    printf '    WARNING: no python found, skipping JSON validation\n'
fi
printf '    Full validation lives in tests/test_lichtblick_bridge.py (pytest tests/test_lichtblick_bridge.py)\n'

# ---- 2. sanity-check the target ---------------------------------------------
# The two probes below are read-only ('command -v', 'docker inspect'); they are the
# only remote calls a --dry-run makes.  They must run before the confirmation step,
# otherwise we cannot tell "no container" from "cannot reach the host".
say "Target: ${WHERE} (container '${CONTAINER}', image ${IMAGE})"
if [ -z "$(capture_remote 'command -v docker')" ]; then
    if [ "$DRY_RUN" -eq 1 ]; then
        printf '    WARNING: could not reach docker on %s (continuing, dry-run)\n' "$WHERE"
    else
        die "docker not reachable on ${WHERE} (check ssh access and that docker is installed)"
    fi
fi

STATE="$(capture_remote "docker inspect -f '{{.State.Status}}' ${CONTAINER}")"
STATE="$(printf '%s' "$STATE" | tr -d '\r')"
if [ -n "$STATE" ]; then
    printf '    existing container '\''%s'\'' is %s\n' "$CONTAINER" "$STATE"
else
    printf '    no existing container named '\''%s'\''\n' "$CONTAINER"
fi

# ---- 3. confirm before destroying a running container ------------------------
if [ -n "$STATE" ] && [ "$ASSUME_YES" -eq 0 ] && [ "$DRY_RUN" -eq 0 ]; then
    cat <<EOF

    This will DESTROY and RECREATE container '${CONTAINER}' on ${WHERE}.
    (A plain 'docker restart' cannot pick up a new layout -- the entrypoint's
    placeholder substitution is one-shot and has already been consumed.)
    Anyone currently viewing http://${HOST}:${HTTP_PORT} will be disconnected.
EOF
    if [ ! -t 0 ]; then
        die "stdin is not a terminal; re-run with --yes to confirm non-interactively"
    fi
    printf '    Continue? [y/N] '
    read -r reply
    case "$reply" in
        y|Y|yes|YES) ;;
        *) die "aborted by user" ;;
    esac
fi

# ---- 4. upload the layout ----------------------------------------------------
say "Uploading layout to ${WHERE}:${REMOTE_LAYOUT}"
UPLOAD_CMD="mkdir -p \"\$(dirname \"${REMOTE_LAYOUT}\")\" && cat > \"${REMOTE_LAYOUT}\""
if [ "$DRY_RUN" -eq 1 ]; then
    printf '    [dry-run] %s  < %s\n' "$UPLOAD_CMD" "$LOCAL_LAYOUT"
elif [ "$LOCAL_MODE" -eq 1 ]; then
    bash -c "$UPLOAD_CMD" < "$LOCAL_LAYOUT"
else
    ssh -o BatchMode=no "$TARGET" "$UPLOAD_CMD" < "$LOCAL_LAYOUT"
fi
run_remote "wc -c \"${REMOTE_LAYOUT}\""

# ---- 5. recreate the container ----------------------------------------------
# 'docker rm -f' is a no-op-safe way to handle both "running" and "exited".
say "Recreating the container (rm + run, NOT restart)"
run_remote "docker rm -f ${CONTAINER} >/dev/null 2>&1 || true"
run_remote "docker run -d --name ${CONTAINER} --restart ${RESTART_POLICY} \
    -p ${HTTP_PORT}:${CONTAINER_PORT} \
    -v \"${REMOTE_LAYOUT}\":/lichtblick/default-layout.json:ro \
    ${IMAGE}"

# ---- 6. verify the substitution actually happened ---------------------------
say "Verifying"
if [ "$DRY_RUN" -eq 1 ]; then
    printf '    [dry-run] skipping verification\n'
else
    sleep 3
    PLACEHOLDERS="$(capture_remote "docker exec ${CONTAINER} sh -lc 'grep -c LICHTBLICK_SUITE_DEFAULT_LAYOUT_PLACEHOLDER index.html || true'")"
    SIZE="$(capture_remote "docker exec ${CONTAINER} sh -lc 'wc -c < index.html'")"
    PLACEHOLDERS="$(printf '%s' "$PLACEHOLDERS" | tr -d '[:space:]')"
    SIZE="$(printf '%s' "$SIZE" | tr -d '[:space:]')"
    printf '    index.html: %s bytes, %s placeholder(s) left\n' "${SIZE:-?}" "${PLACEHOLDERS:-?}"
    if [ "${PLACEHOLDERS:-1}" != "0" ]; then
        die "the layout placeholder was NOT substituted -- check that ${REMOTE_LAYOUT} is non-empty and readable by the container"
    fi

    CODE="$(capture_remote "curl -s -o /dev/null -w '%{http_code}' http://localhost:${HTTP_PORT}/")"
    CODE="$(printf '%s' "$CODE" | tr -d '[:space:]')"
    printf '    HTTP GET http://%s:%s/ -> %s\n' "$HOST" "$HTTP_PORT" "${CODE:-no answer}"
    [ "${CODE}" = "200" ] || die "the web app did not answer with 200"
fi

# ---- 7. operator reminders ---------------------------------------------------
cat <<EOF

==> Done.

    Open the GUI (this URL also auto-connects to foxglove_bridge):

        http://${HOST}:${HTTP_PORT}/?ds=foxglove-websocket&ds.url=ws://${HOST}:${BRIDGE_PORT}

    !! BROWSER CACHE !!
    Lichtblick remembers the selected layout in the browser's localStorage, so a
    normal refresh will still show the OLD layout. Every operator must either:
        - hard-reload with Ctrl+Shift+R, or
        - open the URL in a private/incognito window.

    !! ONE-SHOT SUBSTITUTION !!
    If you edit ${LOCAL_LAYOUT} again, re-run this script.
    'docker restart ${CONTAINER}' will NOT pick the change up.

    !! THE BUTTONS NEED THE BRIDGE !!
    Start it on whichever machine owns the episode recorder:
        ROS_DOMAIN_ID=200 RMW_IMPLEMENTATION=rmw_cyclonedds_cpp \\
            python -m paradex.io.teleop.lichtblick_bridge
    If /paradex/teleop/status is silent, the buttons do nothing and the state
    indicator shows "NO STATUS - BRIDGE OFFLINE?".

    See docs/lichtblick_teleop_ui.md for the full runbook.
EOF
