#!/usr/bin/env bash
# quality_gate.sh - decide whether two strata-exp images are numerically the same, by greedy token parity.
#
# Why this exists: `nc_unit_test` started without GPU flags is not a correctness signal (cudaSetDevice(0)
# fails and it still prints "[PASS/CHECK] ... cos=0.0000000"), and `ncx` has no diff/verify mode. But
# `ncx gen` continues the corpus prompts greedily - no sampling, no seed - and prints the token IDs, so two
# images that are supposed to be numerically equivalent must produce byte-identical token streams.
#
#   ./quality_gate.sh --a strata-exp:b0 --b strata-exp:b1
#   ./quality_gate.sh --a strata-exp:base --b strata-exp:b1 --ctx 20480 --max-prompts 4 --gen 96
#
# The corpus holds a ~16K-token prompt; ctx must be >= that prompt's length or `gen` aborts on it with
#   prefill_super: pos=0 + M=16384 exceeds max_ctx=8192        (and exits 4 after the shorter prompts)
# which silently shrinks the comparison - so keep --ctx big and check "prompts compared".
#
# This takes exclusive use of the GPU cards: it stops the `strata` container for the duration (~3-4 min)
# and starts it again on every exit path. Exit 0 = identical, 1 = divergence / non-finite output.
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${STRATA_BASELINE_ROOT:-$HOME/strata-baseline}"
MODELS_HOST="${MODELS_HOST:-/models}"
PACK="${PACK:-$MODELS_HOST/NemoChonk-Nano-95B/NemoChonk-Nano-95B-A7B-Ultra.strata}"
CORPUS="$ROOT/corpus/prompts.json"
# The pack lives on the host under $MODELS_HOST and is mounted read-only at /data inside the container, so the
# path ncx needs is not the host path. (Passing the host path costs a silent rc=1 with no GEN lines.)
PACK_IN="/data/${PACK#"$MODELS_HOST"/}"
NAME="${STRATA_CONTAINER:-strata}"
GPUS="${GPUS:-1,2}"
CTX=20480
MAXP=4
GEN=96
A=""; B=""
STARTED=0

log() { echo "[gate] $*"; }
die() { echo "quality_gate.sh: $*" >&2; exit 1; }

while [ $# -gt 0 ]; do
  case "$1" in
    --a) A="$2"; shift 2;;
    --b) B="$2"; shift 2;;
    --ctx) CTX="$2"; shift 2;;
    --max-prompts) MAXP="$2"; shift 2;;
    --gen) GEN="$2"; shift 2;;
    --pack) PACK="$2"; shift 2;;
    --name) NAME="$2"; shift 2;;
    --gpus) GPUS="$2"; shift 2;;
    *) die "unknown argument: $1";;
  esac
done

[ -n "$A" ] && [ -n "$B" ] || die "need --a <image> --b <image>"
[ -f "$CORPUS" ] || die "corpus missing: $CORPUS (run baseline/make_prompts.py)"
[ -f "$PACK" ] || die "pack missing on the host: $PACK (container path would be $PACK_IN)"
for i in "$A" "$B"; do docker image inspect "$i" >/dev/null 2>&1 || die "image $i missing (docker_build.sh --label ...)"; done

OUT="$ROOT/logs"; mkdir -p "$OUT"
RUN="$(basename "$A" | tr -d ':').vs.$(basename "$B" | tr -d ':')"

restore() {
  if [ "$STARTED" = 1 ]; then
    log "starting $NAME"; docker start "$NAME" >/dev/null 2>&1 || log "WARN: docker start $NAME failed"
  fi
}
trap restore EXIT INT TERM

runcase() {
  local img="$1" tag="$2"
  docker run --rm --runtime=nvidia -e "NVIDIA_VISIBLE_DEVICES=$GPUS" -e NCX_PP_STAGE="${NCX_PP_STAGE:-64}" \
    -v "$MODELS_HOST:/data" -v "$ROOT:$ROOT" --ulimit memlock=-1:-1 --shm-size=2g \
    "$img" gen --model "$PACK_IN" --ctx "$CTX" --peer-device 1 --prompts "$CORPUS" \
      --max-prompts "$MAXP" --gen "$GEN" > "$OUT/gen-$RUN-$tag.txt" 2>&1
  local rc=$?
  log "$img rc=$rc  -> $OUT/gen-$RUN-$tag.txt"
}

log "stopping $NAME (the chat it serves goes quiet; $(hostname) $(date -u +%H:%M:%S))"
docker stop "$NAME" >/dev/null 2>&1
[ "$(docker inspect -f '{{.State.Running}}' "$NAME" 2>/dev/null)" = "true" ] || STARTED=1

runcase "$A" a
runcase "$B" b

log "restoring $NAME before comparing"
docker start "$NAME" >/dev/null 2>&1
STARTED=0

python3 - "$OUT/gen-$RUN-a.txt" "$OUT/gen-$RUN-b.txt" <<'PY'
import re, hashlib, sys
def norm(p):
    out = []
    for line in open(p):
        if not line.startswith("GEN "):
            continue
        m = re.match(r"GEN (\S+).*: (.*)$", line.rstrip("\n"))
        if m:
            out.append(m.group(1) + " " + m.group(2))
    return out
a, b = norm(sys.argv[1]), norm(sys.argv[2])
bad = {}
for p, f in (("a", sys.argv[1]), ("b", sys.argv[2])):
    txt = open(f).read()
    bad[p] = len(re.findall(r"\bnan\b|\binf\b|non-finite", txt, re.I))
print(f"prompts compared: a={len(a)} b={len(b)}   (raise --ctx if fewer than the corpus holds)")
print(f"non-finite lines: a={bad['a']} b={bad['b']}")
if not a or not b:
    print("VERDICT: INCONCLUSIVE - one side produced no GEN lines; read the log files")
    sys.exit(1)
ha, hb = hashlib.md5("\n".join(a).encode()).hexdigest(), hashlib.md5("\n".join(b).encode()).hexdigest()
print(f"md5 token stream: a={ha}\n                    b={hb}")
if a == b and bad["a"] == bad["b"] == 0 and len(a) == len(b):
    print("VERDICT: IDENTICAL greedy token streams")
    sys.exit(0)
print("VERDICT: DIFFERENT (or truncated/non-finite) - do not adopt the new image")
for i, (x, y) in enumerate(zip(a, b)):
    if x != y:
        tx, ty = x.split(), y.split()
        k = next((j for j, (p, q) in enumerate(zip(tx, ty)) if p != q), None)
        print(f"  first divergence: prompt {tx[0]} token #{k}")
        break
sys.exit(1)
PY
rc=$?
log "done ($RUN, $(date -u +%H:%M:%S)); verdict rc=$rc"
exit "$rc"
