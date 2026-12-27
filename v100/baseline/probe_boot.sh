#!/usr/bin/env bash
# probe_boot.sh - why does our 0.1.93 engine die with `strata generate: session state allocation failed` while the
# stock 0.1.84 engine boots with the identical live launch config?  Each case changes ONE thing about the config
# or environment and prints BOOT / FAIL plus the last engine lines, so the resource that fails gets named.
#
# Cases (default set):
#   live      live config + our binary                     (control - expected FAIL, reproduces the bug)
#   ctxsmall  --max-context 8192 --kv-resident 8192        (does the state scale with the window?)
#   nomtp     --lookup-max-t / --mtp removed               (is the draft tree sizing it?)
#   nohc      STRATA_HC_FAST=1                             (is it our hyper-connection path?)
#   nopeer    STRATA_PEER_HOT=0                            (the peer tier?)
#   trace     live + STRATA_TRACE=1                        (prints the VRAM census + "the session carve is N MiB"
#                                                            - the failing cudaMalloc is session_bytes() at
#                                                            engine/src/program/generate.cpp:9799, so this names the
#                                                            size it asked for)
#   dev       nvidia-smi -L inside the same container spec (is a GPU visible to the probe containers at all?)
#   v100      trace + CUDA_VISIBLE_DEVICES set to the V100 UUIDs (the STRATA_TRACE census showed
#             `3717 MiB free after the CUDA context and the weight arena` - a 4 GiB card - even though the probe
#             mirrored the live engine's CUDA_DEVICE_ORDER=PCI_BUS_ID + CUDA_VISIBLE_DEVICES=0,1, so this checks
#             whether pinning by UUID puts us on a 16 GiB V100 like the real engine is on)
#   nv100     trace + NVIDIA_VISIBLE_DEVICES limited to the V100 UUIDs.  The UUID pin above did not help (still
#             `3717 MiB free after the CUDA context and the weight arena` = a 4 GiB card), so this build's device
#             choice does not follow CUDA_VISIBLE_DEVICES; hiding the P1000 from the container leaves the engine
#             no choice and is the harness fix if this case boots.
#   stock     the shipped component engine                 (sanity check that the box is fine right now)
#
# RESULT OF THE FIRST RUN (2026-12-27 01:19): every case failed within ~10 s, stock included - because the probe
# pinned `CUDA_VISIBLE_DEVICES=0,1` and GPU0 on this box is a 4 GiB Quadro P1000 (GPUs: P1000, V100-16G, V100-16G).
# The stock container sets no CUDA_* variables at all, so strata chooses the two V100s itself. The env pin was
# removed; the first run therefore says nothing about the original question and needs re-running.
#
#   ./v100/baseline/probe_boot.sh
#   ./v100/baseline/probe_boot.sh --cases "live nohc stock"
set -Eeuo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$HERE")"
WORK="${WORK:-$ROOT/baseline/hcab}"
IMAGE="${IMAGE:-ghcr.io/niko1221/strata:latest-cuda12}"
CHAT="${CHAT:-strata}"
MODELS_HOST="${MODELS_HOST:-/models}"
NAME="${NAME:-strata-probe}"
PORT_HOST="${PORT_HOST:-18080}"
BIN_LABEL="${BIN_LABEL:-hc}"
WAIT="${WAIT:-45}"                    # readiness polls (2 s apart) before a case is called FAIL
CASES="${CASES:-live ctxsmall nomtp nohc nopeer stock}"
STOPPED=0
RESULTS=""

log() { printf '[probe] %s\n' "$*"; }
die() { log "ERROR: $*"; exit 1; }

while [ $# -gt 0 ]; do
  case "$1" in
    --cases) CASES="$2"; shift 2;;
    --wait)  WAIT="$2"; shift 2;;
    --*) die "unknown argument: $1";;
    *) die "unexpected argument: $1";;
  esac
done

SRC="$WORK/docker.json"
[ -f "$SRC" ] || die "no saved launch config at $SRC (hc_serve_ab.sh copies the live one on its first run)"
KEY="$(docker inspect "$CHAT" --format '{{range .Config.Env}}{{println .}}{{end}}' 2>/dev/null | sed -n 's/^API_KEY=//p' | head -1)"
[ -n "$KEY" ] || die "could not read API_KEY from $CHAT"

cleanup() {
  docker rm -f "$NAME" >/dev/null 2>&1
  if [ "$STOPPED" = 1 ]; then
    docker start "$CHAT" >/dev/null 2>&1
    for _ in $(seq 1 60); do
      if [ "$(docker inspect -f '{{.State.Health.Status}}' "$CHAT" 2>/dev/null)" = healthy ]; then
        log "$CHAT restored ($(date -u +%H:%M:%S))"; return 0
      fi
      sleep 5
    done
    log "$CHAT not confirmed healthy yet - check it"
  else
    log "$CHAT was never stopped"
  fi
}
trap cleanup EXIT INT TERM

# ---- how the real engine is pinned to GPUs ----
# The chat container exposes all three cards (host: 0=Quadro P1000 4 GiB, 1 and 2 = Tesla V100-SXM2-16GB) but its
# engine process runs with CUDA_DEVICE_ORDER=PCI_BUS_ID + CUDA_VISIBLE_DEVICES=0,1, which under PCI ordering
# selects the two V100s (its log says `GPU 0: Tesla V100-SXM2-16GB`). Without those two variables the engine
# enumerates by its own heuristic and lands on the 4 GiB P1000, where `session state allocation failed` is the
# first cudaMalloc it cannot serve. So read the live engine's own values instead of guessing.
GPU_ENV=()
engine_gpu_env() {
  local out
  out="$(docker exec "$CHAT" bash -lc '
    for p in $(ls /proc | grep -E "^[0-9]+$"); do
      e=$(readlink /proc/$p/exe 2>/dev/null)
      case "$e" in
        */components/engine/*/strata)
          tr "\0" "\n" < /proc/$p/environ 2>/dev/null | grep -E "^CUDA_(DEVICE_ORDER|VISIBLE_DEVICES)=" ;;
      esac
    done' 2>/dev/null)"
  GPU_ENV=()
  while IFS= read -r line; do GPU_ENV+=("-e" "$line"); done <<< "$out"
  if [ ${#GPU_ENV[@]} -eq 0 ]; then
    log "WARN: could not read CUDA_* from the live engine - falling back to CUDA_VISIBLE_DEVICES=0,1 + PCI_BUS_ID"
    GPU_ENV=(-e CUDA_DEVICE_ORDER=PCI_BUS_ID -e CUDA_VISIBLE_DEVICES=0,1)
  else
    log "live engine GPU pin: ${GPU_ENV[*]}"
  fi
}

# ---- config builder ----
# $1=case name  $2=exe ("stock" keeps the live component reference)  $3=transform script (python, optional)
# The transform sees argv json_path and may edit cfg["args"]; log + ready paths are rewritten here.
mkcfg() {
  local case="$1" exe="$2" transform="$3" out="$WORK/probe-$1.json"
  [ -n "$transform" ] || transform=""
  python3 - "$SRC" "$out" "$exe" "$WORK/probe-$1.log" <<'PY'
import json, sys
src, out, exe, log = sys.argv[1:5]
cfg = json.load(open(src))
cfg["log"] = log
if exe != "stock":
    cfg["exe"] = exe
json.dump(cfg, open(out, "w"), indent=1)
PY
  # second pass applies the per-case arg transform (separate so the quoting stays simple)
  python3 - "$out" <<PY
import json, sys
path = sys.argv[1]
cfg = json.load(open(path))
a = cfg.get("args", [])
def setv(f, v):
    if f in a:
        a[a.index(f) + 1] = v
    else:
        a.extend([f, v])   # (a += [..] would rebind and make a local to this function)
def drop(f):
    while f in a:
        i = a.index(f)
        j = i + 1
        if j < len(a) and not a[j].startswith("--"):
            del a[i:j + 1]
        else:
            del a[i]
${t:-}
cfg["args"] = a
json.dump(cfg, open(path, "w"), indent=1)
PY
  echo "$out"
}

run_case() {   # $1=case $2=exe $3=python transform $4+=extra docker -e flags
  local case="$1" exe="$2" transform="$3"; shift 3
  local cfg
  cfg="$(mkcfg "$case" "$exe" "$transform")"
  local elog="$WORK/probe-$case.log"; : > "$elog"
  log "case $case: exe=$exe${transform:+  transform=[$(echo "$transform" | tr '\n' ' ')]}"
  docker rm -f "$NAME" >/dev/null 2>&1
  docker run -d --name "$NAME" --shm-size=2g --runtime=nvidia -e NVIDIA_VISIBLE_DEVICES=all -e NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    -e "API_KEY=$KEY" -e PORT=8080 -e PARALLEL=1 -e PYTHONUNBUFFERED=1 -e PYTHONNOUSERSITE=1 \
    -e STRATA_IN_DOCKER=1 -e XDG_STATE_HOME=/data/state -e XDG_CONFIG_HOME=/data/config \
    "${GPU_ENV[@]}" \
    -e LD_LIBRARY_PATH=/opt/exp/lib \
    "$@" \
    -v "$MODELS_HOST:/data" -v "$ROOT/bin/$BIN_LABEL:/opt/exp:ro" -v "$WORK:$WORK" \
    -p "$PORT_HOST:8080" -w /opt/strata/terminal "$IMAGE" \
    /opt/strata/terminal/python/bin/python3 -m serve.server --engine strata --config "$cfg" \
      --host 0.0.0.0 --port 8080 --parallel 1 --ready-file "$WORK/ready-$case.json" --shutdown-timeout 30 \
    >/dev/null || { log "  docker run failed"; return 1; }
#   NOTE 2026-12-27 01:40: with the CUDA pin gone both cases still failed in ~10 s, and the chat container turns
#   out to run with --shm-size=2g while docker's default is 64 MiB - the next suspect for `session state
#   allocation failed` (and the reason stock fails here but not in the real container). --shm-size=2g is now
#   mirrored in every case.
  local i code
  for i in $(seq 1 "$WAIT"); do
    code=$(curl -s -o /dev/null -w '%{http_code}' -m 3 -H "Authorization: Bearer $KEY" \
           "http://127.0.0.1:$PORT_HOST/v1/models" 2>/dev/null || echo 000)
    if [ "$code" = 200 ]; then
      log "  BOOT after ~$((i * 2))s ($(grep -c . "$elog") engine log lines)"
      docker stop "$NAME" >/dev/null 2>&1
      return 0
    fi
    docker inspect -f '{{.State.Running}}' "$NAME" 2>/dev/null | grep -q true || break
    sleep 2
  done
  log "  FAIL after ~$((i * 2))s"
  tail -3 "$elog" 2>/dev/null | cut -c1-160 | sed 's/^/      | /'
  docker logs "$NAME" 2>&1 | tail -3 | cut -c1-160 | sed 's/^/      > /'
  docker rm -f "$NAME" >/dev/null 2>&1
  return 1
}

dev_case() {   # no GPU-exclusive question: does the probe container spec see the GPUs?
  log "case dev: nvidia-smi -L in the probe container spec"
  docker run --rm --runtime=nvidia -e NVIDIA_VISIBLE_DEVICES=all -v "$MODELS_HOST:/data" "$IMAGE" nvidia-smi -L 2>&1 \
    | head -6 | sed 's/^/      /'
  return 1   # never a boot
}

log "probing on $(hostname) $(date -u +%H:%M:%S)"
engine_gpu_env
log "chat downtime bounded by ~$(( $(printf '%s\n' $CASES | wc -l) * WAIT * 2 ))s worst case"
docker stop "$CHAT" >/dev/null 2>&1
[ "$(docker inspect -f '{{.State.Running}}' "$CHAT" 2>/dev/null)" != "true" ] && STOPPED=1

for c in $CASES; do
  rc=0
  case "$c" in
    live)     run_case live "/opt/exp/strata" "" || rc=1 ;;
    ctxsmall) run_case ctxsmall "/opt/exp/strata" 'setv("--max-context", "8192"); setv("--kv-resident", "8192")' || rc=1 ;;
    nomtp)    run_case nomtp "/opt/exp/strata" 'drop("--lookup-max-t"); drop("--mtp")' || rc=1 ;;
    nohc)     run_case nohc "/opt/exp/strata" "" -e STRATA_HC_FAST=1 || rc=1 ;;
    nopeer)   run_case nopeer "/opt/exp/strata" "" -e STRATA_PEER_HOT=0 || rc=1 ;;
    trace)    run_case trace "/opt/exp/strata" "" -e STRATA_TRACE=1 || rc=1 ;;
    v100)     UUIDS="$(nvidia-smi --query-gpu=uuid,name --format=csv,noheader 2>/dev/null | awk -F', ' '$2 ~ /V100/ {print $1}' | paste -sd,)"
              [ -n "$UUIDS" ] || die "no V100 UUIDs found"
              log "pinning CUDA_VISIBLE_DEVICES to the V100s: $UUIDS"
              run_case v100 "/opt/exp/strata" "" -e STRATA_TRACE=1 -e "CUDA_VISIBLE_DEVICES=$UUIDS" || rc=1 ;;
    nv100)    NVDEV="$(nvidia-smi --query-gpu=uuid,name --format=csv,noheader 2>/dev/null | awk -F', ' '$2 ~ /V100/ {print $1}' | paste -sd,)"
              [ -n "$NVDEV" ] || die "no V100 UUIDs found"
              log "hiding the P1000: NVIDIA_VISIBLE_DEVICES=$NVDEV"
              run_case nv100 "/opt/exp/strata" "" -e STRATA_TRACE=1 -e "NVIDIA_VISIBLE_DEVICES=$NVDEV" || rc=1 ;;
    dev)      dev_case; rc=1 ;;
    stock)    run_case stock "stock" "" -e LD_LIBRARY_PATH= || rc=1 ;;
    *) die "unknown case: $c" ;;
  esac
  RESULTS="$RESULTS $c=$([ $rc -eq 0 ] && echo BOOT || echo FAIL)"
done
log "RESULTS:$RESULTS"
log "done $(date -u +%H:%M:%S)"
