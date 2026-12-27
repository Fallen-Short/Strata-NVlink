#!/usr/bin/env bash
# dsa_probe.sh - is there any headroom in the DSA decode top-k (#11136) on THIS rig?
#
# decode at depth here is expert-fetch / PCIe bound (report section 9.8: 3.51 GiB/s at 16K, 3.44 GiB/s at 32K,
# both super 16384 S=4), so any top-k win is bounded by what the top-k stage costs per token. `ncx bench` with
# NCX_PROF=1 prints GPU time per phase per token, and NCX_BENCH_DEEP=1 makes it decode from the END of the last
# prefill instead of from token ~185 - so the phases come out at a realistic chat depth.
#
# NB the size list flag for bench is --ids (ncx_main.cu:5259), not --prefill as the in-code comment claims.
#
#   ./dsa_probe.sh                                  # 16384 32768, gen 64
#   ./dsa_probe.sh --depths "8192 16384" --img strata-exp:b1
#
# One container run per depth (bench deep-decodes only at --prefill sizes.back(), so depths cannot share a run).
# Stops and restores the chat container around the whole probe, same convention as decode_curve.sh.
set -uo pipefail

ROOT="${STRATA_BASELINE_ROOT:-$HOME/strata-baseline}"
MODELS_HOST="${MODELS_HOST:-/models}"
PACK="${PACK:-$MODELS_HOST/NemoChonk-Nano-95B/NemoChonk-Nano-95B-A7B-Ultra.strata}"
PACK_IN="/data/${PACK#"$MODELS_HOST"/}"          # the same file as ncx sees it through the /data mount
NAME="${STRATA_CONTAINER:-strata}"
GPUS="${STRATA_GPUS:-all}"
IMG="strata-exp:b1"
DEPTHS="16384 32768"
GEN=64
STOPPED=0

log() { echo "[probe] $*"; }
die() { echo "dsa_probe.sh: $*" >&2; exit 1; }

while [ $# -gt 0 ]; do
  case "$1" in
    --img) IMG="$2"; shift 2;;
    --depths) DEPTHS="$2"; shift 2;;
    --gen) GEN="$2"; shift 2;;
    --reparse) REPARSE="$2"; shift 2;;
    --name) NAME="$2"; shift 2;;
    --*) die "unknown argument: $1";;
    *) die "unexpected argument: $1";;
  esac
done
docker image inspect "$IMG" >/dev/null 2>&1 || die "image $IMG missing"
BASE="$ROOT/corpus/prompts.json"
[ -f "$BASE" ] || die "corpus missing: $BASE (run baseline/make_prompts.py)"
[ -f "$PACK" ] || die "pack missing on the host: $PACK (container path would be $PACK_IN)"

# `--reparse <dir>` only re-runs the summariser over an existing run directory, so a parser fix costs no GPU time.
if [ -n "${REPARSE:-}" ]; then
  [ -d "$REPARSE" ] || die "no such run dir: $REPARSE"
  CUR="$REPARSE"
  LIST="$CUR/runs.list"
  if [ ! -f "$LIST" ]; then
    : > "$LIST"
    for f in "$CUR"/bench-*.txt; do b="${f%.txt}"; echo "${b##*bench-}|$f" >> "$LIST"; done
  fi
  PARSE_ONLY=1
else

STAMP="$(date -u +%Y%m%d-%H%M%S)"
CUR="$ROOT/logs/dsa-probe-$STAMP"; mkdir -p "$CUR"

cleanup() {
  [ "$STOPPED" = 1 ] && docker start "$NAME" >/dev/null 2>&1
  if [ "$(docker inspect -f '{{.State.Running}}' "$NAME" 2>/dev/null)" != "true" ]; then
    log "WARN: $NAME not running after cleanup - start it manually"
  else
    log "$NAME restored"
  fi
}
trap cleanup EXIT INT TERM

log "stopping $NAME for the probe ($(hostname) $(date -u +%H:%M:%S))"
docker stop "$NAME" >/dev/null 2>&1
[ "$(docker inspect -f '{{.State.Running}}' "$NAME" 2>/dev/null)" != "true" ] && STOPPED=1

LIST="$CUR/runs.list"; : > "$LIST"
for D in $DEPTHS; do
  # ncx bench walks the TOP-LEVEL array of the prompts file; one item of exactly D tokens so the cache depth at
  # the deep decode is D (longer than the longest corpus prompt -> built by repeating it, so routing is a little
  # optimistic while attention cost is exact - same convention as decode_curve.sh).
  P="$CUR/prompts-$D.json"
  python3 - "$BASE" "$P" "$D" <<'PY' || die "prompt build for $D failed"
import json, sys
src, dst, L = sys.argv[1], sys.argv[2], int(sys.argv[3])
d = json.load(open(src))
ps = d["prompts"] if isinstance(d, dict) and "prompts" in d else d
longest = max((p["ids"] for p in ps), key=len)
ids = []
while len(ids) < L:
    ids += longest
json.dump([{"id": "deep_%d" % L, "ids": ids[:L]}], open(dst, "w"))
PY
  log "depth $D: bench (gen $GEN, NCX_PROF=1 NCX_BENCH_DEEP=1)"
  docker run --rm --runtime=nvidia -e "NVIDIA_VISIBLE_DEVICES=$GPUS" \
    -e "NCX_PP_STAGE=${NCX_PP_STAGE:-64}" -e NCX_PROF=1 -e NCX_BENCH_DEEP=1 \
    -v "$MODELS_HOST:/data" -v "$ROOT:$ROOT" --ulimit memlock=-1:-1 --shm-size=2g \
    "$IMG" bench --model "$PACK_IN" --ctx $((D + 1024)) --peer-device 1 \
      --prompts "$P" --ids "$D" --gen "$GEN" --out "$CUR/bench-$D.json" > "$CUR/bench-$D.txt" 2>&1
  rc=$?
  [ "$rc" = 0 ] || log "WARN: depth $D rc=$rc (may not fit the cards - see $CUR/bench-$D.txt)"
  echo "$D|$CUR/bench-$D.txt" >> "$LIST"
done
fi

export LIST
python3 - <<'PY' || log "prof parse failed - read the bench-*.txt files directly"
import os, re
rows = {}
for line in open(os.environ["LIST"]):
    d, path = line.strip().split("|")
    prof, decode, prefill = {}, None, None
    for ln in open(path):
        # the \s* after "(" matters: prefill prints "(50.8%)", decode prints "( 5.0%)" - without it every decode
        # stage under 10% is silently dropped and the table mixes prefill and decode numbers.
        m = re.match(r"\[prof\]\s+(\S+)\s+([\d.]+) ms/token\s+\(\s*([\d.]+)%\)", ln)
        if m: prof[m.group(1)] = float(m.group(2))     # ms/token only; % is recomputed against the decode TOTAL
        m = re.match(r"\[prof\] total GPU-timed ([\d.]+) ms/token", ln)
        if m: prof["TOTAL"] = float(m.group(1))
        m = re.match(r"\[bench\] decode \d+ tokens: [\d.]+s = ([\d.]+) tok/s", ln)
        if m: decode = float(m.group(1))
        m = re.match(r"\[bench\] prefill (\d+) tokens: [\d.]+s = ([\d.]+) tok/s", ln)
        if m: prefill = float(m.group(2))
    rows[int(d)] = (prof, decode, prefill)
ks = sorted(rows)
print("\nper-token GPU phases (ms/token, % of GPU-timed) at decode depth")
tags = []
for d in ks:
    for t in rows[d][0]:
        if t not in tags: tags.append(t)
tags = sorted(tags, key=lambda t: -rows[ks[-1]][0].get(t, 0.0))
print("%-14s%s" % ("phase", "".join("%18s" % ("@%d" % d) for d in ks)))
for t in tags:
    # % recomputed, never copied from the log: a tag that only exists in the prefill block (g_fast_pp) would
    # otherwise carry a prefill percentage next to a decode number.
    print("%-14s%s" % (t, "".join("%18s" % ("%7.3f %5.1f%%" % (rows[d][0][t], 100 * rows[d][0][t] / rows[d][0]["TOTAL"])
                                          if t in rows[d][0] else "-") for d in ks)))
print("\ndecode tok/s   %s" % "".join("%18s" % rows[d][1] for d in ks))
print("prefill tok/s  %s" % "".join("%18s" % rows[d][2] for d in ks))
print("\nwall vs GPU-timed per token, and the upper bound on any dsa_idx win")
for d in ks:
    prof, dec, _ = rows[d]
    if not dec: continue
    tot = prof["TOTAL"]
    wall = 1000.0 / dec                      # real ms/token including host-side pool work
    print("  depth %6d: wall %.2f ms/token (%.2f tok/s) vs %.2f ms/token GPU-timed -> GPU phases cover %.0f%% of"
          " the wall clock" % (d, wall, dec, tot, 100 * tot / wall))
    if "dsa_idx" not in prof: continue
    dsa = prof["dsa_idx"]
    # Upper bound, i.e. assuming the top-k GPU time sits fully on the critical path (no overlap with the host-side
    # expert-pool bookkeeping). If GPU and host overlap, the real win is smaller.
    for f, name in ((1.0, "100% removal"), (0.5, "50% removal")):
        saved = dsa * f
        print("     dsa_idx %.3f ms/token (%.1f%% of GPU-timed); %-12s saves %.3f ms -> <= %.2f tok/s (%+.1f%%)"
              % (dsa, 100 * dsa / tot, name, saved, 1000 / (wall - saved), 100 * (wall / (wall - saved) - 1)))
print("\nlogs: %s" % os.environ["LIST"])
PY
log "done $(date -u +%H:%M:%S)"
