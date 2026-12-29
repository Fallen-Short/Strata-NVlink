#!/usr/bin/env bash
# decode_curve.sh - decode tok/s as a function of CONTEXT LENGTH, for one or more strata-exp images.
#
# Why: `ncx bench` decodes after a `[kv] reset` at position ~185, so its ~60 tok/s is SHORT-context decode.
# A real chat turn sits thousands of tokens deep, and the same image measured 40.4 tok/s at pos 16384. This
# script measures the curve: it feeds `ncx gen` prompts of increasing length, and gen does prefill_prompt()
# followed by greedy forwards, so its decode number is taken at that depth - the number you actually feel.
#
#   ./decode_curve.sh strata-exp:b1
#   ./decode_curve.sh strata-exp:b1 strata-exp:base --lengths "512 1024 4096 16384 32768"
#   NCX_PP_STAGE=64 ./decode_curve.sh strata-exp:b1            # env passed through to the container
#
# Depths longer than the longest corpus prompt are built by repeating that prompt, so expert routing is a bit
# optimistic at long context (content repeats) while attention cost is exact.
#
# One container run per image (the pack loads once, ~35 s). Takes the cards exclusively: stops the `strata`
# container unless --keep-strata, and restores it on every exit path. Prints a table; raw logs land in
# $ROOT/logs/decode-curve-<stamp>-<image>.txt.
set -uo pipefail

ROOT="${STRATA_BASELINE_ROOT:-$HOME/strata-baseline}"
MODELS_HOST="${MODELS_HOST:-/models}"
PACK="${PACK:-$MODELS_HOST/NemoChonk-Nano-95B/NemoChonk-Nano-95B-A7B-Ultra.strata}"
PACK_IN="/data/${PACK#"$MODELS_HOST"/}"          # the same file as ncx sees it through the /data mount
BASE_CORPUS="$ROOT/corpus/prompts.json"
NAME="${STRATA_CONTAINER:-strata}"
GPUS="${GPUS:-1,2}"
LENGTHS="1024 4096 16384 32768"
GEN=96
EXTRA=""                                      # extra ncx flags, e.g. --extra "--peer-pool" (word-split on purpose)
ENVS=()                                       # repeatable --env KEY=VALUE, added per arm (e.g. NCX_PEER_STRICT=1)
STARTED=0
KEEP=0
IMAGES=()

log() { echo "[curve] $*"; }
die() { echo "decode_curve.sh: $*" >&2; exit 1; }

while [ $# -gt 0 ]; do
  case "$1" in
    --lengths) LENGTHS="$2"; shift 2;;
    --gen) GEN="$2"; shift 2;;
    --extra) EXTRA="$2"; shift 2;;
    --env) ENVS+=("$2"); shift 2;;
    --pack) PACK="$2"; shift 2;;
    --name) NAME="$2"; shift 2;;
    --gpus) GPUS="$2"; shift 2;;
    --keep-strata) KEEP=1; shift;;
    --*) die "unknown argument: $1";;
    *) IMAGES+=("$1"); shift;;
  esac
done

[ "${#IMAGES[@]}" -gt 0 ] || die "give at least one image, e.g. ./decode_curve.sh strata-exp:b1"
[ -f "$BASE_CORPUS" ] || die "corpus missing: $BASE_CORPUS (run baseline/make_prompts.py)"
[ -f "$PACK" ] || die "pack missing on the host: $PACK (container path would be $PACK_IN)"
for i in "${IMAGES[@]}"; do docker image inspect "$i" >/dev/null 2>&1 || die "image $i missing (docker_build.sh --label ...)"; done

STAMP="$(date -u +%Y%m%d-%H%M%S)"
CUR="$ROOT/corpus/decodecurve"; mkdir -p "$CUR" "$ROOT/logs"
PFILE="$CUR/prompts-$STAMP.json"

# One prompts.json holding every requested depth, ascending; gen walks it in order. Echoes the ctx to use.
export BASE_CORPUS PFILE LENGTHS GEN
CTX=$(python3 - <<'PY' || die "prompt build failed"
import json, os, re, sys
src, dst = os.environ["BASE_CORPUS"], os.environ["PFILE"]
lens = sorted(int(x) for x in re.findall(r"\d+", os.environ["LENGTHS"]))
gen = int(os.environ["GEN"])
data = json.load(open(src))
prompts = data["prompts"] if isinstance(data, dict) and "prompts" in data else data
longest = max((p["ids"] for p in prompts), key=len)
out = []
for L in lens:
    ids = []
    while len(ids) < L:
        ids += longest
    out.append({"id": "ctx_%d" % L, "ids": ids[:L]})
    if L > len(longest):
        print("note: ctx_%d built by repeating the longest prompt (%d tokens)" % (L, len(longest)), file=sys.stderr)
json.dump(out, open(dst, "w"))   # ncx gen iterates the TOP-LEVEL array (ncx_main.cu:5940 j.arr); {"prompts": ...} silently runs 0 prompts and exits 0
print(lens[-1] + gen + 256)
PY
)
# --ctx is argv-parsed with atoi, so a polluted capture becomes ctx=0 and the run dies later with
# "elastic KV: address reservation failed" after the pack is already loaded. Keep the last line and validate.
CTX=$(printf '%s\n' "$CTX" | tail -n1)
case "$CTX" in
  ""|*[!0-9]*) die "ctx capture failed: got '$CTX'";;
esac
[ "$CTX" -ge 1024 ] || die "ctx looks wrong: $CTX"
python3 -c "import json;d=json.load(open('$PFILE'));assert isinstance(d,list) and d and all('ids' in p for p in d)" \
  || die "prompt file is not a non-empty top-level array with ids: $PFILE"
log "depths: $LENGTHS  gen=$GEN  ctx=$CTX  corpus: $PFILE"
[ -n "$EXTRA" ] && log "extra ncx flags: $EXTRA"

restore() {
  if [ "$STARTED" = 1 ]; then
    log "starting $NAME"; docker start "$NAME" >/dev/null 2>&1 || log "WARN: docker start $NAME failed"
  fi
}
trap restore EXIT INT TERM

if [ "$KEEP" != 1 ]; then
  log "stopping $NAME (chat goes quiet; $(hostname) $(date -u +%H:%M:%S))"
  docker stop "$NAME" >/dev/null 2>&1
  [ "$(docker inspect -f '{{.State.Running}}' "$NAME" 2>/dev/null)" = "true" ] || STARTED=1
fi

LIST="$ROOT/logs/decode-curve-$STAMP.list"; : > "$LIST"
for img in "${IMAGES[@]}"; do
  EXTRA_ARR=(); [ -n "$EXTRA" ] && read -r -a EXTRA_ARR <<< "$EXTRA"
  EARGS=(); for kv in "${ENVS[@]+"${ENVS[@]}"}"; do EARGS+=(-e "$kv"); done
  # PEER_STRICT=1 => -e NCX_PEER_STRICT=1: a peer split that cannot fit exits 6 instead of silently re-planning
  # onto one card. Arms that intentionally want the fallback (a solo control) must leave it unset.
  [ "${PEER_STRICT:-}" = 1 ] && EARGS+=(-e NCX_PEER_STRICT=1)
  # the tag must include the envs: two arms can share image+flags and differ only by env (Batch 5's
  # A/B/H arms do), and without this they would write over each other's log file.
  env_tag=""; for kv in "${ENVS[@]+"${ENVS[@]}"}"; do env_tag="$env_tag $kv"; done
  tag="$(echo "${img##*/}${EXTRA:+ $EXTRA}${env_tag}" | tr -c 'A-Za-z0-9._-' '_')"
  logf="$ROOT/logs/decode-curve-$STAMP-$tag.txt"
  log "running $img${env_tag:+ with $env_tag}"
  docker run --rm --runtime=nvidia -e "NVIDIA_VISIBLE_DEVICES=$GPUS" -e "NCX_PP_STAGE=${NCX_PP_STAGE:-64}" \
    "${EARGS[@]+"${EARGS[@]}"}" \
    -v "$MODELS_HOST:/data" -v "$ROOT:$ROOT" --ulimit memlock=-1:-1 --shm-size=2g \
    "$img" gen --model "$PACK_IN" --ctx "$CTX" --peer-device 1 "${EXTRA_ARR[@]}" --prompts "$PFILE" \
      --max-prompts 999 --gen "$GEN" > "$logf" 2>&1
  rc=$?
  [ "$rc" = 0 ] || log "WARN: $img rc=$rc (a depth may not fit the cards - see $logf)"
  if grep -q 'the two cards cannot hold all experts' "$logf" 2>/dev/null; then
    log "WARN: PEER-REFUSED - $img fell back to a single card; this curve is NOT a peer measurement (see $logf)"
  fi
  echo "$img|$logf" >> "$LIST"
done

[ "$KEEP" != 1 ] && { docker start "$NAME" >/dev/null 2>&1; STARTED=0; }

export LIST OUT="$ROOT/logs/decode-curve-$STAMP.json"
python3 - <<'PY' || log "parse failed - read the raw logs"
import json, os, re
rows = []
for line in open(os.environ["LIST"]):
    img, logf = line.strip().split("|", 1)
    txt = open(logf).read()
    for m in re.finditer(r"GEN (\S+) prefill (\d+) tok ([0-9.]+)s \| decode (\d+) tok ([0-9.]+)s \(([0-9.]+) tok/s\)", txt):
        cid, n, pt, dn, dt, dec = (m.group(1), int(m.group(2)), float(m.group(3)),
                                   int(m.group(4)), float(m.group(5)), float(m.group(6)))
        hot = re.findall(r"hot slots (\d+) -> (\d+)", txt[:m.end()])
        rows.append({"image": img, "case": cid, "context": n,
                     "prefill_tok_s": round(n / pt, 1), "prefill_s": pt,
                     "decode_tok_s": dec, "decode_s": dt,
                     "hot_slots": int(hot[-1][1]) if hot else None,
                     "nonfinite_before_this_case": len(re.findall(r"\bnan\b|\binf\b", txt[:m.start()], re.I))})
rows.sort(key=lambda r: (r["image"], r["context"]))
json.dump(rows, open(os.environ["OUT"], "w"), indent=1)
imgs = sorted({r["image"] for r in rows})
ctxs = sorted({r["context"] for r in rows})
w = max(len(i) for i in imgs) if imgs else 10
print("\n%-*s %s" % (w, "image", "".join("%14s" % ("ctx %d" % c) for c in ctxs)))
for i in imgs:
    cells = []
    for c in ctxs:
        r = next((x for x in rows if x["image"] == i and x["context"] == c), None)
        cells.append("%14s" % (("%.1f" % r["decode_tok_s"]) if r else "-"))
    print("%-*s %s" % (w, i, "".join(cells)))
print("\n%-*s %s" % (w, "image", "".join("%14s" % ("pfx ctx %d" % c) for c in ctxs)))
for i in imgs:
    cells = []
    for c in ctxs:
        r = next((x for x in rows if x["image"] == i and x["context"] == c), None)
        cells.append("%14s" % (("%.0f" % r["prefill_tok_s"]) if r else "-"))
    print("%-*s %s" % (w, i, "".join(cells)))
print("\n(rows are decode tok/s then prefill tok/s, by prompt depth; json at %s)" % os.environ["OUT"])
PY

log "done $(date -u +%H:%M:%S)"
