#!/usr/bin/env bash
# first_bench.sh - the single command that gets a real number out of the V100s when something else owns them.
#
# On this rig the two V100s normally serve another model out of a container, holding ~15.5 + 15.8 GiB. A
# measurement taken on top of that server measures nothing, so this stops that container, waits for the
# cards to actually empty, runs one measurement arm, and always puts the server back - on success, on
# failure, and on Ctrl-C.
#
#   WARNING: if the container you stop is the one serving the model this chat is talking through, the chat
#   drops mid-command. It is not broken; the bench script restarts the container and the chat reconnects.
#   Run it yourself in a terminal on the box if you would rather watch it directly.
#
#   ./first_bench.sh                                   # stop `strata`, run the docker-base bench arm
#   ./first_bench.sh --mode keepalive                   # free the cards and leave a warm container up
#   ./first_bench.sh --container <name> --pack /data/<dir>/<pack>.strata --label base   # any pack (Ultra is the default)
#   ./first_bench.sh --yes ...                          # no confirmation prompt
#
# Everything not named here goes straight to docker/run_container.sh.
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STOP_CONTAINER="strata"
PACK="/data/NemoChonk-Nano-95B/NemoChonk-Nano-95B-A7B-Ultra.strata"
LABEL="base"
PATCHES="none"
MODE="bench"
ASSUME_YES=0
FREE_MIB="${FREE_MIB:-1500}"        # MiB a card must be under before a load is allowed
PASS=()

log() { echo "[$(date +%H:%M:%S)] $*"; }
die() { echo "first_bench.sh: $*" >&2; exit 1; }   # must exit: the script runs without `set -e`, so a
                                                   # `|| die` that only echoed would walk straight into the bench

usage() {
  sed -n '2,18p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
  exit "${1:-0}"
}

while [ $# -gt 0 ]; do
  case "$1" in
    --container) STOP_CONTAINER="$2"; shift 2;;
    --pack)      PACK="$2"; shift 2;;
    --label)     LABEL="$2"; shift 2;;
    --patches)   PATCHES="$2"; shift 2;;
    --mode)      MODE="$2"; shift 2;;
    --yes|-y)    ASSUME_YES=1; shift;;
    -h|--help)   usage;;
    --)         shift; PASS+=("$@"); break;;
    *)          PASS+=("$1"); shift;;
  esac
done

[ -n "${STOP_CONTAINER:-}" ] || die "--container '' means nothing to stop; refusing"
if ! docker ps --format '{{.Names}}' | grep -qx "$STOP_CONTAINER"; then
  log "container $STOP_CONTAINER is not running - nothing to stop"
  STOP_CONTAINER=""
fi

if [ "$ASSUME_YES" != 1 ] && [ -n "$STOP_CONTAINER" ]; then
  printf 'about to stop container %s to free the cards, run the %s arm, then restart it.\nthis will drop any chat whose model lives in that container. continue? [y/N] ' "$STOP_CONTAINER" "$MODE"
  read -r ans
  case "$ans" in [yY]*) ;; *) echo "cancelled."; exit 130;; esac
fi

cards_free() {
  # only the sm_70 cards matter; the Pascal card is not in any measurement device list
  local used
  used="$(nvidia-smi --query-gpu=index,memory.used,compute_cap --format=csv,noheader,nounits 2>/dev/null \
          | awk -F', ' '$3 ~ /^7\.0$/ {if ($2 > m) m = $2} END {print m+0}')"
  [ -n "$used" ] && [ "$used" -lt "$FREE_MIB" ]
}

MARKER="${TMPDIR:-/tmp}/first-bench.$$.restarted"
rm -f "$MARKER"

restart_back() {
  [ -n "$STOP_CONTAINER" ] || return 0
  [ "${RESTART_DONE:-0}" = 1 ] && return 0
  RESTART_DONE=1
  : > "$MARKER" 2>/dev/null || true      # tells the watchdog the trap already did its job
  if docker ps -a --format '{{.Names}}' | grep -qx "$STOP_CONTAINER"; then
    log "restarting $STOP_CONTAINER"
    docker start "$STOP_CONTAINER" >/dev/null 2>&1 || echo "first_bench.sh: could not restart $STOP_CONTAINER - start it by hand" >&2
  fi
}
# Every exit path restarts the server: normal finish, bench failure, die(), Ctrl-C, SIGTERM, and SIGHUP
# (the ssh session carrying it dropping). Only SIGKILL, or the box dying, can skip the trap - and the
# watchdog below covers that. Note SIGINT cannot be trapped at all when a caller started us with it
# ignored (`nohup ... &`, some job-control setups), which is exactly why the watchdog exists.
trap 'rc=$?; restart_back; exit $rc' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
trap 'exit 129' HUP
RESTART_DONE=0

if [ -n "$STOP_CONTAINER" ]; then
  # Watchdog for the case no trap can catch: if this script is SIGKILLed, or the ssh session carrying it
  # dies, the EXIT trap never runs and the model server would stay down. This detached subshell only
  # reacts to the parent disappearing, and `docker start` on an already-running container is a no-op.
  (
    while kill -0 $$ 2>/dev/null; do sleep 10; done
    [ -f "$MARKER" ] || docker start "$STOP_CONTAINER" >/dev/null 2>&1
    rm -f "$MARKER"
  ) &
  WATCHDOG=$!
  disown "$WATCHDOG" 2>/dev/null || true
  log "stopping $STOP_CONTAINER (this is the moment a chat served by it goes quiet)"
  docker stop -t 20 "$STOP_CONTAINER" >/dev/null || die "docker stop $STOP_CONTAINER failed"
  log "waiting for the cards to empty (< ${FREE_MIB} MiB per sm_70 card)"
  waited=0
  until cards_free; do
    sleep 5; waited=$(( waited + 5 ))
    if [ "$waited" -ge 180 ]; then
      die "the cards still hold memory after 3 minutes; aborting. Restart was handled by the trap - check nvidia-smi for processes that are not in a container."
    fi
  done
  log "cards free"
fi

log "running docker/run_container.sh --label $LABEL --patches $PATCHES --mode $MODE --pack $PACK ${PASS[*]+"${PASS[*]}"}"
"$HERE/docker/run_container.sh" --label "$LABEL" --patches "$PATCHES" --mode "$MODE" --pack "$PACK" ${PASS[@]+"${PASS[@]}"}
rc=$?
[ "$rc" = 0 ] && log "arm finished; results under ~/strata-baseline/results/docker-${ARM:-$LABEL}/"
[ "$rc" != 0 ] && log "arm FAILED (run_container rc=$rc) - no results; strata is restarting now"
exit "$rc"
