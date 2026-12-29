#!/usr/bin/env bash
# run_container.sh - one command on the V100 box: preflight, optional clone, optional image build,
# then the `strata-exp` container running.
#
#   ./run_container.sh                                  # preflight + build strata-exp:base + keepalive container
#   ./run_container.sh --label b0 --patches batch0      # same for a patched image
#   ./run_container.sh --mode serve --pack /data/models/Nano-95B/Nano-95B.strata
#   ./run_container.sh --preflight-only                 # just check the host
#
# Storage: models live on the NVMe (host /models -> container /data); the image build tree, the prompt
# corpus and all results stay on the SSD under $HOME/strata-baseline, mounted at the same path in the
# container, so a path works identically in and out. Override with --models-host / --root.
#
# What it does, in order:
#   1. preflight   docker + buildx, driver >= 570.26, compute_cap 7.0, nvidia runtime, GPU visible in a
#                  CUDA 12.8 container, NVLink between the two cards
#   2. source      clone Strata and check out the pinned commit if the checkout is missing
#   3. base images pull nvidia/cuda devel + runtime (fails early, with the tag in the error; --skip-pull
#                  to reuse what is already cached)
#   4. image       docker_build.sh for each requested label
#   5. corpus      make_prompts.py if <pack>/tokenizer exists and corpus/prompts.json is missing
#   6. container   docker run ... strata-exp:<label>   (mode below)
#   7. verify      ncx --version + BUILD.json + one kbench call from inside the container
#
# Modes:
#   keepalive (default) container stays up (sleep loop) so you `docker exec` measurements into it
#   serve             attached `ncx serve` on stdin/stdout (Strata terminal / manual protocol)
#   http              strata-nemochonk --port 8080 OpenAI server (GGUF/safetensors, not .strata packs)
#   bench             one foreground `ncx bench`, writes JSON under $ROOT/results/docker-<label>/
#
# GPU CONTENTION on the target box: the coding agent you are using is
# served from this same machine (its model server answers on :8080), so a Mistral 5 Nano start competes
# with that agent for the same two cards - it will not fit beside it. Preflight reports who holds GPU
# memory and refuses serve/http/bench unless you pass --allow-busy; keepalive loads nothing, so it is
# always safe. Stop the agent's server (or run the model when the agent is idle) before measuring.
#
# Flags: --label --patches --arch --mode --name --pack --models-host --ctx --peer-device --port --repo
#        --root --env K=V (repeat) --volume HOST:CONT (repeat) --skip-build --skip-pull --preflight-only
# Env knobs for --mode bench: NCX_EXTRA="--peer-pool" (extra ncx flags, word-split on purpose), ARM=<name>
# (results dir/file without needing a new image tag), BENCH_IDS, BENCH_GEN.
#   BENCH_GEN is the number of tokens DECODED per bench call, and decode_tok_s is measured over it: at the
#   default 128 the figure is dominated by warm-up (the same image: 57.26 tok/s at gen=128 vs 67.3 at gen=512,
#   report §9.18). Use BENCH_GEN=512 whenever decode is the column you care about; prefill is insensitive.
#        --allow-non-volta --allow-busy --gpu-devices 1,2   (default: auto = every sm_70 card only,
#        which keeps the Pascal Quadro off this rig out of the device list)
#
# Nothing here installs packages: if the nvidia container runtime is missing it prints what to install.
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
V100_DIR="$(cd "$HERE/../.." && pwd)"
ROOT="${STRATA_BASELINE_ROOT:-$HOME/strata-baseline}"
REPO="${REPO:-$(cd "$V100_DIR/.." && pwd)/Strata}"
REF="b931c30634583e5db46bb8ef95433b13d588c249"

IMAGE_NAME="${IMAGE_NAME:-strata-exp}"
LABEL="base"
PATCHES="none"
ARCH="70"
MODE="keepalive"
NAME="strata-exp"
PACK="${PACK:-}"
MODELS_HOST="${MODELS_HOST:-/models}"
CTX="32768"
PEER_DEVICE="1"
PORT="8080"
PREFLIGHT_ONLY=0
SKIP_BUILD=0
SKIP_PULL=0
ALLOW_NON_VOLTA=0
ALLOW_BUSY=0
GPUS_BUSY=0
GPU_DEVICES="${GPU_DEVICES:-}"
EXTRA_ENV=()
EXTRA_VOL=()

log() { echo "[$(date +%H:%M:%S)] $*"; }
die() { echo "run_container.sh: $*" >&2; exit 1; }

# The registry path from this box drops large TLS transfers now and then
# ("docker: failed to copy: local error: tls: bad record MAC") - a retry always gets through, so retry
# rather than letting a half-pull look like a GPU or build failure.
pull_or_die() {
  local img="$1" i
  for i in 1 2 3; do
    docker pull "$img" && return 0
    [ "$i" = 3 ] && break
    echo "  pull attempt $i/3 failed for $img (transient registry/TLS hiccup) - retrying in 10s" >&2
    sleep 10
  done
  die "cannot pull $img after 3 attempts (registry / network / arch)"
}

wait_up() {  # wait_up <container>: a detached run that dies instantly otherwise looks like success
  local n="$1" i; sleep 1
  for i in 1 2 3 4 5 6 7 8 9 10; do
    if [ "$(docker inspect -f '{{.State.Running}}' "$n" 2>/dev/null)" = "true" ]; then return 0; fi
    sleep 1
  done
  echo "--- container $n exited immediately; its logs: ---" >&2
  docker logs --tail 40 "$n" 2>&1 | sed 's/^/  /' >&2
  die "container $n did not stay up"
}

while [ $# -gt 0 ]; do
  case "$1" in
    --label) LABEL="$2"; shift 2;;
    --patches) PATCHES="$2"; shift 2;;
    --arch) ARCH="$2"; shift 2;;
    --mode) MODE="$2"; shift 2;;
    --name) NAME="$2"; shift 2;;
    --pack) PACK="$2"; shift 2;;
    --models-host) MODELS_HOST="$2"; shift 2;;
    --ctx) CTX="$2"; shift 2;;
    --peer-device) PEER_DEVICE="$2"; shift 2;;
    --port) PORT="$2"; shift 2;;
    --repo) REPO="$2"; shift 2;;
    --root) ROOT="$2"; shift 2;;
    --env) EXTRA_ENV+=(-e "$2"); shift 2;;
    --volume) EXTRA_VOL+=(-v "$2"); shift 2;;
    --skip-build) SKIP_BUILD=1; shift;;
    --skip-pull) SKIP_PULL=1; shift;;
    --preflight-only) PREFLIGHT_ONLY=1; shift;;
    --allow-non-volta) ALLOW_NON_VOLTA=1; shift;;
    --allow-busy) ALLOW_BUSY=1; shift;;
    --gpu-devices) GPU_DEVICES="$2"; shift 2;;
    -h|--help) awk 'NR==1{next} /^#/{print;next} !/^$/{exit}' "$0"; exit 0;;
    *) die "unknown argument: $1";;
  esac
done

case "$MODE" in keepalive|serve|http|bench) ;; *) die "--mode must be keepalive|serve|http|bench";; esac

# ---------------- 1. preflight ----------------
log "preflight"
command -v docker >/dev/null || die "docker not on PATH. On Ubuntu: sudo apt-get install -y docker.io docker-buildx (or download.docker.com)"
docker info >/dev/null 2>&1 || die "cannot talk to the docker daemon. sudo usermod -aG docker \$USER && logout/login, or run with sudo."
docker buildx version >/dev/null 2>&1 || die "docker buildx missing (needed for named build contexts). sudo apt-get install -y docker-buildx"
BUILDX_OK=1

command -v nvidia-smi >/dev/null || die "nvidia-smi missing: no NVIDIA driver on this host."
DRV="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)"
DRVMAJOR="${DRV%%.*}"
[ -n "$DRVMAJOR" ] && [ "$DRVMAJOR" -ge 570 ] 2>/dev/null || die "driver $DRV < 570.26: CUDA 12.8 needs 570+. Note 580.* is the last branch supporting Volta - do not let an upgrade move you past it."
log "driver $DRV"

CAPS="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | tr '\n' ' ')"
if ! printf '%s' "$CAPS" | grep -q '^7\.0\| 7\.0'; then
  if [ "$ALLOW_NON_VOLTA" = 1 ]; then echo "WARNING: no sm_70 card (found: $CAPS) - continuing because --allow-non-volta" >&2
  else die "no compute_cap 7.0 GPU (found: $CAPS). An sm_70-only build will not run. Use --allow-non-volta if you are only checking the script."; fi
fi
N_GPU=$(nvidia-smi -L | wc -l)
log "GPUs: $N_GPU  compute_cap: $CAPS"

# Only sm_70 cards may enter the device list: this rig also carries a Pascal Quadro (sm_61), which
# --gpus all would hand to ncx along with the V100s. Derive the list from compute_cap, or override
# with --gpu-devices 1,2 / GPU_DEVICES=1,2.
if [ -z "$GPU_DEVICES" ]; then
  GPU_DEVICES="$(nvidia-smi --query-gpu=index,compute_cap --format=csv,noheader,nounits 2>/dev/null \
    | awk -F', ' '$2 ~ /^7\.0$/ { if (s) s=s","; s=s $1 } END { print s }')"
  [ -n "$GPU_DEVICES" ] || GPU_DEVICES="all"
fi
if [ "$GPU_DEVICES" = all ]; then
  GPU_ARGS=(--gpus all)
else
  # docker 29.10 on this box rejects `--gpus device=1,2` ("cannot set both Count and DeviceIDs on device
  # request"), so pin devices through the nvidia runtime env instead; the container then renumbers them
  # 0,1,... so --peer-device 1 stays correct for the second V100.
  GPU_ARGS=(--runtime=nvidia -e "NVIDIA_VISIBLE_DEVICES=$GPU_DEVICES")
fi
log "device selection: ${GPU_ARGS[*]}"

if ! docker info 2>/dev/null | grep -qi 'nvidia'; then
  die "the nvidia container runtime is not registered with docker. Install nvidia-container-toolkit:
    curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
    curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | \\
      sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \\
      sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list
    sudo apt-get update && sudo apt-get install -y nvidia-container-toolkit && sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker
  On an interim Ubuntu release the repo may not carry that codename: switch the entry to the matching LTS codename."
fi

# Pull the runtime base on its own first: a registry/network hiccup must not be reported as a driver fault.
if ! docker image inspect nvidia/cuda:12.8.1-runtime-ubuntu22.04 >/dev/null 2>&1; then
  log "pulling nvidia/cuda:12.8.1-runtime-ubuntu22.04 (for the container GPU test)"
  pull_or_die nvidia/cuda:12.8.1-runtime-ubuntu22.04
fi
if ! docker run --rm "${GPU_ARGS[@]}" nvidia/cuda:12.8.1-runtime-ubuntu22.04 nvidia-smi -L >/tmp/rc_gputest 2>&1; then
  echo "--- docker GPU test output ---"; tail -12 /tmp/rc_gputest
  die "GPU is not visible inside a CUDA 12.8 container (see above) - the image pulled fine, so this is the driver, nvidia-container-toolkit, or the device-selection flags."
fi
log "GPU visible in container: $(grep -c 'GPU ' /tmp/rc_gputest) card(s)"

# who already owns GPU memory? This box normally hosts the coding agent's own model server on :8080.
USED_MIB="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | tr '\n' ' ')"
USED_MIB="${NC_FAKE_USED_MIB:-$USED_MIB}"   # test hook: inject a reading to exercise the refusal path
case "$USED_MIB" in
  *N/A*|*n/a*|'')
    log "GPU memory usage not reported by this driver (integrated/Tegra?): skipping the busy check"
    ;;
  *)
    for m in $USED_MIB; do
      if [ "${m:-0}" -gt 4096 ] 2>/dev/null; then GPUS_BUSY=1; fi
    done
    if [ "$GPUS_BUSY" = 1 ]; then
      echo "WARNING: the cards already hold memory (MiB used per card: $USED_MIB). GPU processes:" >&2
      nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>/dev/null \
        | sed 's/^/    /' >&2 || echo "    (driver does not expose compute apps)" >&2
      if command -v curl >/dev/null && curl -sf --max-time 2 "http://127.0.0.1:${PORT:-8080}/health" >/dev/null 2>&1; then
        echo "    a server answers on :${PORT:-8080} - on this box that is normally the coding agent's own model" >&2
      fi
      echo "    Mistral 5 Nano will not fit beside it: stop that server (or wait for the agent to be idle)," >&2
      echo "    then re-run - or pass --allow-busy if you know the cards are free." >&2
    else
      log "GPU memory free (MiB used per card: $USED_MIB)"
    fi
    ;;
esac
if [ "$N_GPU" -gt 1 ]; then
  if docker run --rm "${GPU_ARGS[@]}" nvidia/cuda:12.8.1-runtime-ubuntu22.04 nvidia-smi topo -m 2>/dev/null | grep -q NVLink; then
    log "NVLink present between the cards"
  else
    echo "WARNING: nvidia-smi topo -m shows no NVLink - peer-expert runs will be PCIe-bound." >&2
  fi
fi
[ "$PREFLIGHT_ONLY" = 1 ] && { log "preflight only: stopping here"; exit 0; }

# ---------------- 2. source ----------------
if [ ! -d "$REPO/.git" ]; then
  log "cloning Strata into $REPO"
  git clone https://github.com/Niko1221/Strata.git "$REPO" || die "clone failed"
  if ! git -C "$REPO" cat-file -e "$REF^{commit}" 2>/dev/null; then
    die "commit $REF not found in the fresh clone - the repo moved. Pass --ref <commit> and update the harness."
  fi
fi
log "repo: $REPO @ $(git -C "$REPO" rev-parse --short HEAD)"

# ---------------- 3. base images ----------------
log "pulling base images"
if [ "$SKIP_PULL" = 1 ]; then
  log "--skip-pull: using whatever is in the local image cache"
  docker image inspect nvidia/cuda:12.8.1-runtime-ubuntu22.04 >/dev/null 2>&1 || die "--skip-pull but the runtime image is not cached"
else
  pull_or_die nvidia/cuda:12.8.1-devel-ubuntu22.04
  pull_or_die nvidia/cuda:12.8.1-runtime-ubuntu22.04
fi

# ---------------- 4. image ----------------
if [ "$SKIP_BUILD" != 1 ]; then
  log "building $IMAGE_NAME:$LABEL (arch $ARCH, patches $PATCHES) - this is the long step"
  "$HERE/docker_build.sh" --label "$LABEL" --patches "$PATCHES" --arch "$ARCH" --repo "$REPO" --root "$ROOT" \
    || die "docker_build.sh failed (log: $ROOT/logs/docker-$LABEL.log)"
fi
docker image inspect "$IMAGE_NAME:$LABEL" >/dev/null 2>&1 || die "image $IMAGE_NAME:$LABEL missing (build it, or --skip-build needs an existing tag)"

# ---------------- 5. prompt corpus ----------------
mkdir -p "$ROOT/corpus" "$ROOT/results"
if ! mkdir -p "$MODELS_HOST" 2>/dev/null; then
  echo "WARNING: cannot create/write $MODELS_HOST. It should be your NVMe mount; if it exists but is not writable:" >&2
  echo "    sudo mkdir -p $MODELS_HOST && sudo chown $USER: $MODELS_HOST" >&2
  echo "  or pass --models-host <a writable dir on the NVMe> (mounted as /data inside the container)." >&2
fi
log "storage: models $MODELS_HOST (NVMe) -> /data ; build + corpus + results $ROOT (home SSD)"
# --pack is read two ways: the path the *container* sees (/data/... because $MODELS_HOST is mounted there)
# and, for the tokenizer lookup that builds the corpus, the same file on the host. Translate once so
# `--pack /data/Nano/Nano.strata` still finds <pack dir>/tokenizer on the host.
PACK_HOST="$PACK"
case "$PACK" in /data/*) PACK_HOST="$MODELS_HOST/${PACK#/data/}";; esac
CORPUS="$ROOT/corpus/prompts.json"
if [ ! -f "$CORPUS" ]; then
  if [ -n "$PACK_HOST" ] && { [ -d "${PACK_HOST%/}/tokenizer" ] || [ -d "$(dirname "$PACK_HOST")/tokenizer" ]; }; then
    tok="${PACK_HOST%/}/tokenizer"; [ -d "$tok" ] || tok="$(dirname "$PACK_HOST")/tokenizer"
    log "building prompt corpus with $tok"
    # The corpus builder imports the model's own tokenizer code out of the checkout (terminal/tools plus
    # terminal/strata_control). A box that only received v100/ has no checkout above this script, but the
    # pinned source is still on disk as the docker build's worktree - the exact commit the image came from.
    WT="$ROOT/worktrees/docker-$LABEL"
    [ -f "$WT/terminal/tools/nemochonk_tokenizer.py" ] && export STRATA_SRC="$WT"
    # `strata_tokenizer.py` needs the third-party `regex` module; on a headless box it is often absent and the
    # failure looks like a broken checkout, so name the fix instead.
    python3 -c "import regex" 2>/dev/null || die "corpus build needs python3 'regex': sudo apt-get install -y python3-regex (or pip3 install --user regex)"
    python3 "$HERE/../make_prompts.py" --pack "$PACK_HOST" --tokenizer-dir "$tok" --out "$CORPUS" \
      || echo "WARNING: corpus build failed; measurement arms will be skipped until it succeeds" >&2
  else
    echo "not building the corpus yet: pass --pack /data/.../Nano-95B.strata (its tokenizer/ folder is used) then re-run." >&2
  fi
fi

# ---------------- 6. container ----------------
docker rm -f "$NAME" >/dev/null 2>&1 || true
RUN=(-d --name "$NAME" "${GPU_ARGS[@]}" --ulimit memlock=-1:-1 --shm-size=2g --ipc host
      -v "$MODELS_HOST:/data" -v "$ROOT:$ROOT" "${EXTRA_VOL[@]+"${EXTRA_VOL[@]}"}")
ENVD=(-e "CTX=$CTX" -e "PEER_DEVICE=$PEER_DEVICE" "${EXTRA_ENV[@]+"${EXTRA_ENV[@]}"}")
[ -n "$PACK" ] && ENVD+=(-e "PACK=$PACK")
# PEER_STRICT=1 makes the serve container refuse to start when the peer split cannot fit (ncx exits 6 right after
# "peer plan: the two cards cannot hold all experts") instead of silently serving from one card - the failure
# mode that mis-labelled two Batch 5 arms. Unset by default: a solo run is a legitimate mode, so this is opt-in.
[ "${PEER_STRICT:-}" = 1 ] && ENVD+=(-e "NCX_PEER_STRICT=1")
IMG="$IMAGE_NAME:$LABEL"

# never start a model load on top of whatever already owns the cards
if [ "$GPUS_BUSY" = 1 ] && [ "$ALLOW_BUSY" != 1 ] && [ "$MODE" != keepalive ]; then
  die "$MODE mode would load a model onto cards that are already busy (see the WARNING above). Stop the server that owns them, or pass --allow-busy."
fi

case "$MODE" in
  keepalive)
    docker rm -f "$NAME" >/dev/null 2>&1 || true
    docker run "${RUN[@]}" --entrypoint /bin/sh "${ENVD[@]}" "$IMG" -c 'trap exit TERM; while :; do sleep 3600; done' \
      || die "docker run failed"
    wait_up "$NAME"
    ;;
  serve)
    [ -n "$PACK" ] || die "--mode serve needs --pack <path under $MODELS_HOST, seen as /data/...>"
    docker rm -f "$NAME" >/dev/null 2>&1 || true
    echo "ncx serve is attached to this terminal (Strata serve line protocol on stdin/stdout). Ctrl-C to stop."
    docker run -i --name "$NAME" "${GPU_ARGS[@]}" --ulimit memlock=-1:-1 --shm-size=2g --ipc host \
      -v "$MODELS_HOST:/data" -v "$ROOT:$ROOT" "${EXTRA_VOL[@]+"${EXTRA_VOL[@]}"}" "${ENVD[@]}" "$IMG"
    rc=$?
    echo "ncx serve exited (rc=$rc)"
    exit "$rc"
    ;;
  http)
    [ -n "$PACK" ] || die "--mode http needs --pack pointing at a GGUF folder/file for strata-nemochonk"
    docker run "${RUN[@]}" -p "127.0.0.1:$PORT:$PORT" \
      "${ENVD[@]}" -e ENGINE=strata-nemochonk -e PORT="$PORT" "$IMG" \
      || die "docker run failed"
    wait_up "$NAME"
    log "OpenAI server on http://127.0.0.1:$PORT/v1  (engine: strata-nemochonk, not the pack runtime)"
    ;;
  bench)
    [ -f "$CORPUS" ] || die "--mode bench needs $CORPUS (re-run with --pack so it can be built)"
    [ -n "$PACK" ] || die "--mode bench needs --pack"
    # ARM names the results folder/file so several arms can share one image tag (a new --label means a new
    # build; an arm is usually the same binary with different ncx flags).
    ARM="${ARM:-$LABEL}"
    OUT="$ROOT/results/docker-$ARM"
    mkdir -p "$OUT"
    IDS="${BENCH_IDS:-4096,16384}"
    GEN="${BENCH_GEN:-128}"
    EXTRA_ARR=(); [ -n "${NCX_EXTRA:-}" ] && read -r -a EXTRA_ARR <<< "$NCX_EXTRA"
    log "bench arm=$ARM ids=$IDS gen=$GEN extra ncx flags: ${EXTRA_ARR[*]:-none}"
    docker run --rm "${GPU_ARGS[@]}" --ulimit memlock=-1:-1 --shm-size=2g --ipc host \
      -v "$MODELS_HOST:/data" -v "$ROOT:$ROOT" "${EXTRA_VOL[@]+"${EXTRA_VOL[@]}"}" "${ENVD[@]}" "$IMG" \
      bench --model "$PACK" --ctx "$CTX" --peer-device "$PEER_DEVICE" \
        --prompts "$CORPUS" --ids "$IDS" --gen "$GEN" --out "$OUT/bench-$ARM.json" \
        ${EXTRA_ARR[@]+"${EXTRA_ARR[@]}"}
    rc=$?
    # `set -e` is not on, so an engine that exits early (a refused peer plan under NCX_PEER_STRICT=1, an
    # allocation failure, a bad flag) would otherwise be reported as a finished arm with no JSON behind it.
    if [ ! -s "$OUT/bench-$ARM.json" ]; then
      echo "bench FAILED (docker rc=$rc): $OUT/bench-$ARM.json was not written." >&2
      echo "  Read the [ncx] lines above. A peer-plan refusal under NCX_PEER_STRICT=1 exits here by design:" >&2
      echo "  --peer-device and --peer-staged need ALL experts resident across the two cards, --peer-pool tiers them." >&2
      exit "$rc"
    fi
    echo "wrote $OUT/bench-$ARM.json"
    exit 0
    ;;
esac

# ---------------- 7. verify ----------------
log "verifying $NAME"
docker exec "$NAME" /opt/strata-exp/ncx --version || { docker logs --tail 40 "$NAME"; die "ncx --version failed inside the container"; }
docker exec "$NAME" cat /opt/strata-exp/BUILD.json || true
if [ -n "$PACK" ]; then
  log "one kbench call inside the container (first run loads the pack, may take minutes)"
  docker exec "$NAME" /opt/strata-exp/ncx kbench --model "$PACK" --ctx "$CTX" --peer-device "$PEER_DEVICE" --ids 4096 \
    | tail -4 || { echo "kbench failed - run it yourself:"; echo "  docker exec -it $NAME /opt/strata-exp/ncx kbench --model $PACK --ctx $CTX"; }
else
  log "no --pack given: skipped the kbench probe"
fi

cat <<EOF

container $NAME is up from $IMG
  docker exec -it $NAME sh                       # shell inside (has sh, curl, procps, iproute2)
  docker logs -f $NAME                           # keepalive prints nothing
  docker rm -f $NAME                             # stop it

next measurements (host paths are identical inside the container):
  docker exec $NAME /opt/strata-exp/ncx bench --model <PACK> --ctx $CTX --peer-device $PEER_DEVICE \\
      --prompts $CORPUS --ids 4096,16384,65536 --gen 128 --out $ROOT/results/docker-$LABEL/bench.json
  docker exec $NAME /opt/strata-exp/ncx golden --model <PACK> --ctx $CTX --peer-device $PEER_DEVICE \\
      --prompts $CORPUS --out $ROOT/results/docker-$LABEL/golden

or drive everything (both images, interleaved rounds, parity + summary) from the host:
  $HERE/../bench.sh --label docker-$LABEL --pack <PACK> --docker $IMAGE_NAME: \\
      --arms <file with image tags in the binary column>
EOF
