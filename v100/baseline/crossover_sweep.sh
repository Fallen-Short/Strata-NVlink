#!/usr/bin/env bash
# crossover_sweep.sh - find the prompt-depth at which --peer-pool stops being a win on wall-clock.
#
# decode_curve.sh measures one placement per invocation, and each invocation pays the ~45 s pack load. Two
# separate invocations would also restart the chat container between them for no reason. This runs both modes
# back to back against ONE strata stop/start (strata stopped once here, restored on every exit path), then
# prints the thing that actually decides serving policy: wall time to first token + wall time to a finished
# answer, for the same answer length in both modes.
#
#   ./crossover_sweep.sh                                  # b1, 2048..12288, 300-token answer
#   ./crossover_sweep.sh --img strata-exp:b1 --answer 512 --lengths "2048 3072 4096 8192 12288"
#
# Reads/writes under $ROOT/logs (same stamps decode_curve.sh uses). Downtime ~= both runs + load times.
set -uo pipefail

ROOT="${STRATA_BASELINE_ROOT:-$HOME/strata-baseline}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NAME="${STRATA_CONTAINER:-strata}"
IMG="strata-exp:b1"
LENGTHS="2048 3072 4096 8192 12288"
ANSWER=300
EXTRA_A=""
EXTRA_B="--peer-pool"
STOPPED=0

log() { echo "[crossover] $*"; }
die() { echo "crossover_sweep.sh: $*" >&2; exit 1; }

while [ $# -gt 0 ]; do
  case "$1" in
    --img) IMG="$2"; shift 2;;
    --lengths) LENGTHS="$2"; shift 2;;
    --answer) ANSWER="$2"; shift 2;;
    --name) NAME="$2"; shift 2;;
    --extra-a) EXTRA_A="$2"; shift 2;;
    --extra-b) EXTRA_B="$2"; shift 2;;
    --*) die "unknown argument: $1";;
    *) die "unexpected argument: $1";;
  esac
done
docker image inspect "$IMG" >/dev/null 2>&1 || die "image $IMG missing"
[ -x "$HERE/decode_curve.sh" ] || die "decode_curve.sh not next to me"

# Restore the chat container on ANY exit, including a kill mid-sweep, then verify it actually came back.
cleanup() {
  [ "$STOPPED" = 1 ] && docker start "$NAME" >/dev/null 2>&1
  if [ "$(docker inspect -f '{{.State.Running}}' "$NAME" 2>/dev/null)" != "true" ]; then
    log "WARN: $NAME not running after cleanup - start it manually"
  else
    log "$NAME restored"
  fi
}
trap cleanup EXIT INT TERM

log "stopping $NAME for the whole sweep ($(hostname) $(date -u +%H:%M:%S))"
docker stop "$NAME" >/dev/null 2>&1
[ "$(docker inspect -f '{{.State.Running}}' "$NAME" 2>/dev/null)" != "true" ] && STOPPED=1

# --keep-strata: decode_curve.sh sees the container already stopped and leaves it alone until we restore here.
export NCX_PP_STAGE="${NCX_PP_STAGE:-64}"
"$HERE/decode_curve.sh" "$IMG" --keep-strata --lengths "$LENGTHS" ${EXTRA_A:+--extra "$EXTRA_A"} \
  || die "mode A ('$IMG' ${EXTRA_A:-baseline}) failed"
"$HERE/decode_curve.sh" "$IMG" --keep-strata --lengths "$LENGTHS" ${EXTRA_B:+--extra "$EXTRA_B"} \
  || die "mode B ('$IMG' $EXTRA_B) failed"

# Newest two decode-curve jsons = mode A then mode B (A finished first). Pair them by stamp.
LAST_A=$(ls -t "$ROOT"/logs/decode-curve-*.json | head -2 | tail -1)
LAST_B=$(ls -t "$ROOT"/logs/decode-curve-*.json | head -1)
export JSON_A="$LAST_A" JSON_B="$LAST_B" MODE_A="${EXTRA_A:-default placement}" MODE_B="$EXTRA_B" ANSWER
python3 - <<'PY' || log "wall-clock table failed - read the two json files directly"
import json, os
def load(p):
    return {(r["image"], r["context"]): r for r in json.load(open(p))}
a, b = load(os.environ["JSON_A"]), load(os.environ["JSON_B"])
ma, mb = os.environ["MODE_A"], os.environ["MODE_B"]
ans = int(os.environ["ANSWER"])
# image name is not unique across modes (same pack, different flags), so key on depth only.
ctxs = sorted({c for (_, c) in a} | {c for (_, c) in b})
def get(m, c):
    return next((r for (i, cc), r in m.items() if cc == c), None)
print("\nwall clock per turn: TTFT (prefill) + decode of %d tokens, seconds" % ans)
print("%10s %12s %12s %12s %12s %12s %10s" % ("depth", "TTFT " + ma[:9], "dec " + ma[:9],
      "TTFT " + mb[:9], "dec " + mb[:9], "turn " + ma[:9], "turn " + mb[:9]))
best = {}
for c in ctxs:
    ra, rb = get(a, c), get(b, c)
    if not ra or not rb:
        print("%10d %12s %12s %12s %12s %12s %10s" % (c, "-", "-", "-", "-", "-", "-"))
        continue
    ta = ra["prefill_s"] + ans / ra["decode_tok_s"]
    tb = rb["prefill_s"] + ans / rb["decode_tok_s"]
    best[c] = (mb if tb < ta else ma)
    print("%10d %12.2f %12.2f %12.2f %12.2f %12.2f %10.2f" %
          (c, ra["prefill_s"], ans / ra["decode_tok_s"], rb["prefill_s"], ans / rb["decode_tok_s"], ta, tb))
print("\nwall clock for a %d-token answer, per depth -> %s" % (ans, "A=%s B=%s" % (ma, mb)))
for c in ctxs:
    if c in best:
        win = best[c]
        print("  %6d tok: %s wins" % (c, win))
print("\njson: %s\n      %s" % (os.environ["JSON_A"], os.environ["JSON_B"]))
PY

log "done $(date -u +%H:%M:%S)"
