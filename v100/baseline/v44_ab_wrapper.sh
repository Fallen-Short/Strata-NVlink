#!/usr/bin/env bash
# v44_ab_wrapper.sh - free the V100s, run the v0.2.44 pin-upgrade A/B (3 arms), then always restore the serving
# container. Same shape as the Batch 3 wrapper, plus the greedy-parity md5 step that the pin question needs.
#
#   docker stop strata  ->  wait for the cards to drain  ->  bench.sh (DOCKER_IMAGE=strata-exp:)  ->  md5 greedy
#   ->  docker start strata     (the container comes back even if the bench fails)
#
# WARNING: stopping `strata` also stops the model endpoint this session talks through, so the chat drops for the
# length of the run (~25 min at rounds=2, 3 sizes). Run detached: (setsid nohup ... > log 2>&1 < /dev/null &)
set -uo pipefail
R=/home/aibox/strata-baseline
LABEL=${LABEL:-v44}
ARMS=${ARMS:-$HOME/v100/baseline/arms.v44.tsv}
SIZES=${SIZES:-4096,16384,24576}
CTX=${CTX:-32768}
ROUNDS=${ROUNDS:-2}
PACK=${PACK:-/data/NemoChonk-Nano-95B/NemoChonk-Nano-95B-A7B-Ultra.strata}

echo "stopping serving container at $(date +%T)"; docker stop strata
for i in $(seq 1 40); do
  u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -rn | head -1)
  [ "${u:-99999}" -lt 1500 ] && break
  sleep 3
done
echo "cards free: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr '\n' ' ')"
GD=$(nvidia-smi --query-gpu=index,compute_cap --format=csv,noheader,nounits | awk -F', ' '$2 ~ /^7\.0$/ {if(s)s=s","; s=s $1} END{print s}')
echo "sm_70 indices: $GD"

DOCKER_IMAGE=strata-exp: DOCKER_EXTRA="-v /models:/data -v $R:$R --ulimit memlock=-1:-1 --shm-size=2g --runtime=nvidia -e NVIDIA_VISIBLE_DEVICES=$GD" \
  "$HOME/v100/baseline/bench.sh" --label "$LABEL" --pack "$PACK" --arms "$ARMS" --peer-device 1 \
  --sizes "$SIZES" --ctx "$CTX" --rounds "$ROUNDS" --skip-kbench
rc=$?
echo "bench rc=$rc"

echo "== greedy parity, round 1 (token-stream md5; identical == no behaviour change across the pin) =="
for a in ref_b1 v44 v44a; do
  f=$(ls -1 "$R/results/$LABEL/$a/r1/greedy.txt" 2>/dev/null)
  if [ -n "$f" ]; then md5sum "$f"; else echo "MISSING $a/r1/greedy.txt"; fi
done

docker start strata >/dev/null && echo "serving container restarted at $(date +%T)"
exit $rc
