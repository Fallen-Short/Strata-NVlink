#!/usr/bin/env bash
# docker_ab_run.sh - run bench.sh docker-mode arms on the V100s only, with the serving container's
# memory handed back afterwards.
#
# Why this exists: bench.sh's default DOCKER_EXTRA uses `--gpus all`, which on this rig also hands the
# container the Pascal Quadro (sm_61) that a sm_70-only build cannot use, and the V100s are normally
# held by the serving container. So this wrapper: stops that container, waits for the cards to empty,
# pins devices to the sm_70 indices, runs bench.sh, and ALWAYS restarts the container - on success, on
# failure, and on Ctrl-C. The endpoint this chat's model is served from goes down for the run's duration.
#
# Usage (on the box):
#   DOCKER_IMAGE=strata-exp: ~/v100/baseline/docker_ab_run.sh \
#       --label b3sum --arms ~/v100/baseline/arms.b3sum.tsv \
#       --pack /data/NemoChonk-Nano-95B/NemoChonk-Nano-95B-A7B-Ultra.strata \
#       --peer-device 1 --sizes 8192,16384,24576 --ctx 32768 --rounds 3
# Env: CONTAINER (serving container to stop/start, default strata), ROOT (results/model root),
#      BENCH (bench.sh path), FREE_MIB (card-usage threshold, default 1500), WAIT_SECS (default 180).
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BENCH="${BENCH:-$HERE/bench.sh}"
CONTAINER="${CONTAINER:-strata}"
ROOT="${ROOT:-/home/aibox/strata-baseline}"
FREE_MIB="${FREE_MIB:-1500}"
WAIT_SECS="${WAIT_SECS:-180}"
STARTED=0

restore() {
  local rc=$?
  if [ "$STARTED" = 1 ]; then
    docker start "$CONTAINER" >/dev/null 2>&1 \
      && echo "[$(date +%T)] serving container '$CONTAINER' restarted" \
      || echo "[$(date +%T)] WARNING: could not restart '$CONTAINER' - start it by hand"
    STARTED=0
  fi
  return $rc
}
trap restore EXIT INT TERM

if [ "$#" -lt 1 ]; then
  echo "usage: DOCKER_IMAGE=<prefix> $0 <bench.sh args...>" >&2
  exit 2
fi

echo "[$(date +%T)] stopping '$CONTAINER' (its chat/serving endpoint goes down for the run)"
docker stop "$CONTAINER" || { echo "cannot stop '$CONTAINER'; nothing was stopped, nothing to restore" >&2; exit 1; }
STARTED=1

left=0
while [ "$left" -lt "$WAIT_SECS" ]; do
  u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | sort -rn | head -1)
  [ -n "${u:-}" ] || break
  if [ "${u:-999999}" -lt "$FREE_MIB" ]; then
    echo "[$(date +%T)] cards free (max used ${u} MiB): $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr '\n' ' ')"
    break
  fi
  sleep 3; left=$((left + 3))
done
if [ "$left" -ge "$WAIT_SECS" ]; then
  echo "[$(date +%T)] WARNING: cards still busy after ${WAIT_SECS}s; bench may refuse or OOM: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr '\n' ' ')" >&2
fi

# Only sm_70 cards may enter the device list (see docker/run_container.sh for the same rule and for why
# this box needs NVIDIA_VISIBLE_DEVICES instead of --gpus device=...). The container renumbers them, so
# --peer-device 1 stays the second V100.
GD=$(nvidia-smi --query-gpu=index,compute_cap --format=csv,noheader,nounits 2>/dev/null \
      | awk -F', ' '$2 ~ /^7\.0$/ {if (s) s=s","; s=s $1} END {print s}')
if [ -z "$GD" ]; then
  echo "no compute_cap 7.0 cards found; refusing to run an sm_70-only build" >&2
  exit 1
fi
export DOCKER_EXTRA="${DOCKER_EXTRA:--v /models:/data -v $ROOT:$ROOT --ulimit memlock=-1:-1 --shm-size=2g --runtime=nvidia -e NVIDIA_VISIBLE_DEVICES=$GD}"
echo "[$(date +%T)] sm_70 indices: $GD"
[ -n "${DOCKER_IMAGE:-}" ] || echo "NOTE: DOCKER_IMAGE is unset - arm rows will be treated as binary paths" >&2

"$BENCH" "$@"
rc=$?
echo "[$(date +%T)] bench rc=$rc"
exit $rc
