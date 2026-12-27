#!/usr/bin/env bash
# hc_serve_ab.sh - serve-side A/B of the Batch 2 hypothesis: does the HC re-read actually cost serve decode
# speed, and does STRATA_HC_FAST=1 buy it back? Batch 1 measured decode-only (100k steps, HC up +1.82% faster,
# HC down +0.16%), which said "serve users see no regression"; the counter-hypothesis - a read cost paid on every
# decode step only shows up when requests and the peer tier are in play - was never tested. This measures
# THROUGHPUT IN THE STACK: same image, same model, same live launch config, same request set, our engine binary
# mounted at /opt/exp, only STRATA_HC_FAST changing between arms.
#
#   ./v100/baseline/hc_serve_ab.sh                       # arm 0 then arm 1, one chat-stop window
#   ./v100/baseline/hc_serve_ab.sh --arms "0 1 0"        # A/B/A sandwich (drift check) in one window
#   ./v100/baseline/hc_serve_ab.sh --requests 5 --max-tokens 512
#   ./v100/baseline/hc_serve_ab.sh --max-context 65536   # force a context size for every arm
#
# HOW IT WORKS
#   The live launch config is read from the running chat container (/models/state/strata/launch/docker.json is
#   root-owned, so `docker exec strata cat` is the reliable route). A copy gets exe=/opt/exp/strata (our binary,
#   bind-mounted read-only) and a per-arm log path, and serve.server is started with it exactly as the image's
#   own entrypoint does. Because /opt/exp/lib carries our CUDA 12.8 runtime libraries, LD_LIBRARY_PATH is set to
#   that dir; the soname links (libcudart.so.12 -> ...) have to exist or the engine dies at load time.
#
#   Each arm: container on $PORT_HOST -> wait for /v1/models -> warm-up request -> REQUESTS measured requests
#   (one long one last) -> docker stop. The engine writes one `strata serve: prompt N tokens = R reused + X read
#   in ... , Y generated in ... (Z tok/s)` line per request to its own log, so the numbers are the engine's own,
#   not client-side timing.
#
#   The live config asks for a 256k context; an engine built from a newer tree sized its session state
#   differently and died with `session state allocation failed` at that size, so a context LADDER (same ->
#   131072 -> 65536 -> 32768) finds a size that boots and freezes it for every arm - identical config across
#   arms is what makes the A/B a measurement, and the HC read cost under test does not depend on the window.
#   Note the context size does not change the HC read itself: the per-token read is [1280x3840 + 3840x1280] x
#   ~360 MB/step regardless.
#
#   Chat downtime is bounded by design; `trap cleanup EXIT` restores the chat container on any exit path
#   (including the chat model itself dying and killing the ssh session mid-run - the trap runs on our side).
#   Batch 2 patches stay untouched: this runs the merged tree with the switch off as the control.
set -Eeuo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$HERE")"
[[ "$ROOT" == /home/aibox/v100 || "$ROOT" == /home/aibox/strata/v100 ]] || ROOT="$ROOT"

MODELS_HOST="${MODELS_HOST:-/models}"
IMAGE="${IMAGE:-ghcr.io/niko1221/strata:latest-cuda12}"
CHAT="${CHAT:-strata}"
WORK="${WORK:-$ROOT/baseline/hcab}"
BIN_LABEL="${BIN_LABEL:-hc}"
CTX="${CTX:-same}"                 # "same" = keep the live config's --max-context
LADDER="${LADDER:-same 131072 65536 32768}"
REQUESTS="${REQUESTS:-4}"
MAX_TOKENS="${MAX_TOKENS:-256}"
PORT_HOST="${PORT_HOST:-18080}"
NAME="${NAME:-strata-hcab}"
LONG_PROMPT="${LONG_PROMPT:-1}"
HOST_CFG="$MODELS_HOST/state/strata/launch/docker.json"   # /data inside the container
CFG_SRC="host"
EXP_BIN="$ROOT/bin/$BIN_LABEL/strata"
STOPPED=0

log() { printf '[hcab] %s\n' "$*"; }
die() { log "ERROR: $*"; exit 1; }

usage() {
  cat <<USAGE
usage: $(basename "$0") [--arms "0 1"] [--requests N] [--max-tokens N] [--max-context N]
                         [--ladder "same 131072 65536"] [--port P] [--no-long]
  --arms "LIST"   STRATA_HC_FAST value per arm, in order (default "0 1")
  --requests N    measured requests per arm (default 4; one warm-up is added)
  --max-tokens N  max_tokens for the measured requests (default 256)
  --max-context N context size for every arm (default: ladder until one boots)
  --ladder "..."  context sizes to try, "same" = the live config's own value
  --port P        host port for the engine under test (default 18080)
  --no-long       skip the final long-prompt (2000-repetition) request
USAGE
}

while [ $# -gt 0 ]; do
  case "$1" in
    --help|-h) usage; exit 0;;
    --requests) REQUESTS="$2"; shift 2;;
    --arms) ARMS="$2"; shift 2;;
    --max-context) CTX="$2"; shift 2;;
    --ladder) LADDER="$2"; shift 2;;
    --max-tokens) MAX_TOKENS="$2"; shift 2;;
    --port) PORT_HOST="$2"; shift 2;;
    --name) NAME="$2"; shift 2;;
    --no-long) LONG_PROMPT=0; shift;;
    --*) die "unknown argument: $1";;
    *) die "unexpected argument: $1";;
  esac
done
ARMS="${ARMS:-0 1}"
[ -x "$EXP_BIN" ] || die "engine binary missing: $EXP_BIN (build_core.sh --label $BIN_LABEL)"
if [ ! -r "$HOST_CFG" ]; then
  log "host user cannot read $HOST_CFG - reading it via the container instead"
  CFG_SRC="docker"
fi
KEY="$(docker inspect "$CHAT" --format '{{range .Config.Env}}{{println .}}{{end}}' 2>/dev/null | sed -n 's/^API_KEY=//p' | head -1)"
[ -n "$KEY" ] || die "could not read API_KEY from the $CHAT container"

mkdir -p "$WORK"
RUNS="$WORK/runs.list"; : > "$RUNS"
STARTS=0
CTX_OK=""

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

# ---- which GPUs the container should show the engine ----
# Our build takes GPU index 0; index 0 on this box is the 4 GiB Quadro P1000, and every session state allocation
# then fails (`strata generate: session state allocation failed`, with STRATA_TRACE showing only ~3.7 GiB of card
# at all). Pinning CUDA_VISIBLE_DEVICES to the V100 UUIDs did NOT change that - this build does not appear to
# honour it - but hiding the P1000 from the container (NVIDIA_VISIBLE_DEVICES=<V100 UUIDs>) made the same binary
# boot in 34 s. The stock 0.1.84 engine picks a 16 GiB card on its own, which is why the live chat runs fine on
# `NVIDIA_VISIBLE_DEVICES=all`.
GPU_SEL=(-e NVIDIA_VISIBLE_DEVICES=all)
gpu_select() {
  local uuids
  uuids="$(nvidia-smi --query-gpu=uuid,name,memory.total --format=csv,noheader,nounits 2>/dev/null \
          | awk -F', ' '$3 >= 12000 {print $1}' | paste -sd,)"
  if [ -n "$uuids" ]; then
    GPU_SEL=(-e "NVIDIA_VISIBLE_DEVICES=$uuids")
    log "engine container sees only the big cards: $uuids"
  else
    log "WARN: no GPU over 12 GiB found by nvidia-smi - exposing all cards"
  fi
}

# ---- launch config: a copy of the live one with exe + log redirected ----
if [ "$CFG_SRC" = docker ]; then
  docker exec "$CHAT" cat /data/state/strata/launch/docker.json > "$WORK/docker.json" || die "could not read the launch config from $CHAT"
else
  cp "$HOST_CFG" "$WORK/docker.json"
fi
python3 - "$WORK/docker.json" <<'PY'
import json, sys
cfg = json.load(open(sys.argv[1]))
print("live config: exe =", cfg.get("exe"), "| args =", " ".join(cfg.get("args", []))[:400])
PY

make_cfg() {   # $1=ctx label ("same" = keep the live value) $2=dst json $3=engine log path
  python3 - "$WORK/docker.json" "$2" "$3" "${1/same/}" <<'PY'
import json, sys
src, dst, log, ctx = sys.argv[1:5]
cfg = json.load(open(src))
cfg["exe"] = "/opt/exp/strata"
cfg["log"] = log
if ctx:
    args = cfg.get("args", [])
    for i, v in enumerate(args):
        if v == "--max-context" and i + 1 < len(args):
            args[i + 1] = ctx
    cfg["args"] = args
json.dump(cfg, open(dst, "w"), indent=1)
PY
}

start_arm() {   # $1=hc value $2=ctx label; returns 1 if the arm never became ready
  # NOTE: one `local a=1 b=$a` line would expand $a before the assignment (all words expand first), which trips
  # set -u the first time - assign on separate lines.
  local hc="$1"
  local ctx="$2"
  # every arm gets its own tag, log and config: an A/B/A sandwich repeats hc=0, and sharing one log file made the
  # second hc0 arm truncate the first one's measurements away (cost the whole drift check in run 4).
  STARTS=$((STARTS + 1))
  local tag="$1-$ctx-$STARTS"
  local elog="$WORK/engine-$tag.log"
  : > "$elog"
  make_cfg "$ctx" "$WORK/exp-$tag.json" "$elog"
  log "arm STRATA_HC_FAST=$hc ctx=$ctx (run $STARTS): starting $NAME (port $PORT_HOST)"
  docker rm -f "$NAME" >/dev/null 2>&1
  gpu_select
  docker run -d --name "$NAME" --shm-size=2g --runtime=nvidia "${GPU_SEL[@]}" -e NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    -e "STRATA_HC_FAST=$hc" -e "API_KEY=$KEY" -e PORT=8080 -e PARALLEL=1 -e PYTHONUNBUFFERED=1 -e PYTHONNOUSERSITE=1 \
    -e STRATA_IN_DOCKER=1 -e XDG_STATE_HOME=/data/state -e XDG_CONFIG_HOME=/data/config -e LD_LIBRARY_PATH=/opt/exp/lib \
    -v "$MODELS_HOST:/data" -v "$ROOT/bin/$BIN_LABEL:/opt/exp:ro" -v "$WORK:$WORK" \
    -p "$PORT_HOST:8080" -w /opt/strata/terminal "$IMAGE" \
    /opt/strata/terminal/python/bin/python3 -m serve.server --engine strata --config "$WORK/exp-$tag.json" \
      --host 0.0.0.0 --port 8080 --parallel 1 --ready-file "$WORK/ready-$tag.json" --shutdown-timeout 30 \
    >/dev/null || { log "docker run failed (arm $hc ctx=$ctx)"; return 1; }
  # readiness = the HTTP endpoint answers; pack load + KV/session allocation dominate this wait.
  for _ in $(seq 1 150); do
    code=$(curl -s -o /dev/null -w '%{http_code}' -m 3 -H "Authorization: Bearer $KEY" \
           "http://127.0.0.1:$PORT_HOST/v1/models" 2>/dev/null || echo 000)
    [ "$code" = 200 ] && { echo "$hc|$tag|$elog" >> "$RUNS"; return 0; }
    docker inspect -f '{{.State.Running}}' "$NAME" 2>/dev/null | grep -q true || break
    sleep 2
  done
  log "arm $hc ctx=$ctx did not become ready; engine log tail:"
  tail -4 "$elog" | cut -c1-160 | sed 's/^/    | /'
  log "serve.server log tail:"
  docker logs "$NAME" 2>&1 | tail -6 | cut -c1-160 | sed 's/^/    | /'
  docker rm -f "$NAME" >/dev/null 2>&1
  return 1
}

# ---- one chat-stop window for all arms ----
log "stopping $CHAT for the A/B ($(hostname) $(date -u +%H:%M:%S))"
docker stop "$CHAT" >/dev/null 2>&1
[ "$(docker inspect -f '{{.State.Running}}' "$CHAT" 2>/dev/null)" != "true" ] && STOPPED=1

for HC in $ARMS; do
  # ladder: try each context size until one boots; freeze the winner for the remaining arms
  if [ -n "$CTX_OK" ]; then
    start_arm "$HC" "$CTX_OK" || die "the frozen config (ctx=$CTX_OK) failed on arm $HC - aborting"
  else
    booted=0
    for cand in $LADDER $CTX; do
      start_arm "$HC" "$cand" && { CTX_OK="$cand"; booted=1; break; }
    done
    [ "$booted" = 1 ] || die "no context size in the ladder booted the engine (arm $HC) - nothing measured"
    log "frozen config for all arms: ctx=$CTX_OK"
  fi

  # warm-up request (first-touch of the expert profile / JIT / caches), then the measured ones.
  for i in $(seq 1 $((REQUESTS + 1))); do
    if [ "$LONG_PROMPT" = 1 ] && [ "$i" = "$((REQUESTS + 1))" ]; then
      body=$(python3 -c 'import json;print(json.dumps({"model":"strata","temperature":0,"max_tokens":128,"messages":[{"role":"user","content":("The quick brown fox jumps over the lazy dog. "*2000)}]}))')
    else
      body=$(python3 -c 'import json;print(json.dumps({"model":"strata","temperature":0,"max_tokens":'"$MAX_TOKENS"',"messages":[{"role":"user","content":"Explain in detail how a MoE expert cache with a peer GPU tier works, and what the bandwidth costs are."}]}))')
    fi
    curl -s -m 900 -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" \
         -d "$body" "http://127.0.0.1:$PORT_HOST/v1/chat/completions" >/dev/null \
      || log "WARN: request $i (arm $HC) failed or timed out"
  done
  docker stop "$NAME" >/dev/null 2>&1
  log "arm $HC done ($(date -u +%H:%M:%S))"
done

# ---- summarise from the engine's own per-request lines ----
export RUNS
python3 - <<'PY' || log "summary failed - read the engine-*.log files directly"
import os, re, statistics as st
pat = re.compile(r"prompt (\d+) tokens = (\d+) reused \+ (\d+) read in ([\d.]+) ms \(([\d.]+) tok/s\), "
                 r"(\d+) generated in ([\d.]+) ms \(([\d.]+) tok/s\)(.*)")
hcpat = re.compile(r"strata hc:.*")
out = {}
for line in open(os.environ["RUNS"]):
    hc, tag, path = line.strip().split("|")
    reqs, hc_lines = [], []
    for ln in open(path):
        m = pat.search(ln)
        if m:
            reqs.append(dict(prompt=int(m.group(1)), reused=int(m.group(2)), read=int(m.group(3)),
                             prefill_ms=float(m.group(4)), prefill_tps=float(m.group(5)),
                             gen=int(m.group(6)), gen_ms=float(m.group(7)), decode_tps=float(m.group(8))))
        elif hcpat.search(ln):
            hc_lines.append(ln.strip())
    out[(hc, tag)] = (reqs, hc_lines)

print("\nper-arm decode tok/s (engine's own numbers, greedy; the first request is the warm-up and is dropped,")
print("the last one is the long-prompt case and is kept in the prefill column)")
base = None
for (hc, tag), (reqs, _) in out.items():
    # the FIRST request warms the engine (profile/expert tier touch); the long one is a measurement too
    core = reqs[1:] if len(reqs) > 1 else reqs
    first = reqs[0] if reqs else None
    if not core:
        print("  hc%s ctx=%s  no requests captured" % (hc, tag)); continue
    med = st.median(r["decode_tps"] for r in core)
    reads = [r for r in core if r["read"] > 1000]
    warm = ("  (warm-up decode %.1f)" % first["decode_tps"]) if first else ""
    print("  hc%s ctx=%s  decode median %6.2f tok/s (%s)%s   read-only prefill median %8.1f tok/s over %d reqs"
          % (hc, tag, med, " ".join("%.1f" % r["decode_tps"] for r in core), warm,
             st.median([r["prefill_tps"] for r in reads] or [0]), len(reads)))
    if hc == "0" and base is None:
        base = ((hc, tag), med)
for (hc, tag), (reqs, hc_lines) in out.items():
    if reqs:
        print("  hc%s ctx=%s hc-attach lines:" % (hc, tag))
        for ln in hc_lines[:4]:
            print("      %s" % ln[:170])
if base:
    print("\ndelta vs %s (ctx=%s):" % ("hc" + base[0][0], base[0][1]))
    for (hc, tag), (reqs, _) in out.items():
        if (hc, tag) == base[0] or not reqs: continue
        core = reqs[1:] or reqs
        v = st.median(r["decode_tps"] for r in core)
        print("  hc%s ctx=%s  %+.1f%% decode" % (hc, tag, 100 * (v / base[1] - 1)))
PY
log "done $(date -u +%H:%M:%S)  (raw logs in $WORK)"
