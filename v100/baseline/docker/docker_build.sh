#!/usr/bin/env bash
# docker_build.sh - build the custom image `strata-exp` for the 2x V100 rig.
#
#   ./docker_build.sh --label base   --patches none
#   ./docker_build.sh --label b0     --patches batch0
#   ./docker_build.sh --label b1     --patches batch1
#   ./docker_build.sh --label multi  --arch 70;75;80;86;89;90;120a
#   ./docker_build.sh --list
#
# Produces:  strata-exp:<label>  and  strata-exp:<label>-<commit9>
# Layout:    source is pinned in $ROOT/worktrees/docker-<label>, staged into $ROOT/docker-ctx/<label>/engine,
#            build log in $ROOT/logs/docker-<label>.log  (that log carries the -v ptxas output: spill lines).
#
# Requirements: docker with BuildKit (named --build-context), docker >= 20.10 / any docker 2x.
# Cross-building for x86 from an aarch64 host (this Orin): add --platform linux/amd64, expect 3-5x slower
# nvcc under emulation. On the V100 box itself, leave --platform alone.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
V100_DIR="$(cd "$HERE/../.." && pwd)"
DEFAULT_REPO="$(cd "$V100_DIR/.." && pwd)/Strata"

ROOT="${STRATA_BASELINE_ROOT:-$HOME/strata-baseline}"
REPO="${REPO:-$DEFAULT_REPO}"
IMAGE_NAME="${IMAGE_NAME:-strata-exp}"
LABEL="base"
REF="b931c30634583e5db46bb8ef95433b13d588c249"
PATCHES="none"
EXTRA_PATCHES=()   # repeatable --extra-patch <file>: one-off PR probes (e.g. Batch 3) on top of --patches
ARCH="70"
PLATFORM=""
BASE_IMAGE="nvidia/cuda:12.8.1-devel-ubuntu22.04"
RUNTIME_IMAGE="nvidia/cuda:12.8.1-runtime-ubuntu22.04"
NO_CACHE=""
SMOKE=0
KEEP_CTX=0
JOBS="${JOBS:-$(nproc)}"
# sm_70-only device selection for the in-container unit test: this rig also carries a Pascal Quadro
# (sm_61), and docker 29.10 rejects `--gpus device=1,2`, so use the nvidia runtime env for the list.
GPU_DEVICES="${GPU_DEVICES:-}"
if [ -z "$GPU_DEVICES" ]; then
  _d="$(nvidia-smi --query-gpu=index,compute_cap --format=csv,noheader,nounits 2>/dev/null | awk -F', ' '$2 ~ /^7\.0$/ {if(s)s=s","; s=s $1} END{print s}')"
  GPU_DEVICES="${_d:-all}"
fi
if [ "$GPU_DEVICES" = all ]; then GPU_ARGS=(--gpus all); else GPU_ARGS=(--runtime=nvidia -e "NVIDIA_VISIBLE_DEVICES=$GPU_DEVICES"); fi

die() { echo "docker_build.sh: $*" >&2; exit 1; }

while [ $# -gt 0 ]; do
  case "$1" in
    --label) LABEL="$2"; shift 2;;
    --ref) REF="$2"; shift 2;;
    --patches) PATCHES="$2"; shift 2;;
    --arch) ARCH="$2"; shift 2;;
    --repo) REPO="$2"; shift 2;;
    --root) ROOT="$2"; shift 2;;
    --image-name) IMAGE_NAME="$2"; shift 2;;
    --platform) PLATFORM="$2"; shift 2;;
    --base-image) BASE_IMAGE="$2"; shift 2;;
    --runtime-image) RUNTIME_IMAGE="$2"; shift 2;;
    --no-cache) NO_CACHE="--no-cache"; shift;;
    --extra-patch) EXTRA_PATCHES+=("$2"); shift 2;;
    --smoke) SMOKE=1; shift;;
    --keep-context) KEEP_CTX=1; shift;;
    --list) docker images "$IMAGE_NAME" 2>/dev/null || echo "no $IMAGE_NAME images yet"; exit 0;;
    -h|--help) awk 'NR==1 {next} /^#/ {print; next} !/^$/ {exit}' "$0"; exit 0;;
    *) die "unknown argument: $1";;
  esac
done

command -v docker >/dev/null || die "docker not on PATH"
[ -d "$REPO/.git" ] || die "no git checkout at $REPO (set REPO=...)"
case "$PATCHES" in none|batch0|batch1|all) ;; *) die "--patches must be none|batch0|batch1|all";; esac
if echo "$ARCH" | grep -q '70' && printf '%s' "$BASE_IMAGE" | grep -q 'cuda:13'; then
  echo "docker_build.sh: WARNING: $BASE_IMAGE looks like CUDA 13, which cannot emit sm_70." >&2
fi

WT="$ROOT/worktrees/docker-$LABEL"
CTX="$ROOT/docker-ctx/$LABEL"
mkdir -p "$ROOT/worktrees" "$ROOT/logs" "$ROOT/docker-ctx"

# ---------------- 1. source at REF + patches ----------------
if [ -e "$WT" ]; then
  echo "reusing worktree $WT"
  git -C "$WT" reset --hard HEAD >/dev/null
  git -C "$WT" clean -ffd >/dev/null
else
  git -C "$REPO" fetch --all --prune 2>/dev/null || true
  git -C "$REPO" worktree add --detach "$WT" "$REF" >/dev/null
fi
git -C "$WT" checkout --detach "$REF" >/dev/null 2>&1 || true

apply_patch() {
  local f="$1"
  [ -f "$f" ] || die "patch not found: $f"
  if git -C "$WT" apply --check -p1 "$f" 2>/tmp/dbac; then
    git -C "$WT" apply -p1 "$f"
  else
    echo "  (fast check failed: $(head -1 /tmp/dbac); applying -3)"
    git -C "$WT" apply -3 -p1 "$f" || die "git apply -3 failed for $f"
  fi
}
APPLIED="none"
if [ "$PATCHES" = batch0 ] || [ "$PATCHES" = all ]; then
  echo "applying Batch 0"; apply_patch "$V100_DIR/batch0_cumulative.patch"; APPLIED="batch0"
fi
if [ "$PATCHES" = batch1 ] || [ "$PATCHES" = all ]; then
  echo "applying Batch 1 (#11306 #11307 #11308)"
  for n in 11306 11307 11308; do apply_patch "$V100_DIR/patches/pr$n.patch"; done
  case "$APPLIED" in batch0) APPLIED="batch0+batch1";; *) APPLIED="batch1";; esac
fi
if [ ${#EXTRA_PATCHES[@]} -gt 0 ]; then
  echo "applying ${#EXTRA_PATCHES[@]} extra patch(es)"
  for f in "${EXTRA_PATCHES[@]}"; do
    apply_patch "$f"
    APPLIED="$APPLIED+$(basename "$f" .patch)"
  done
fi
COMMIT="$(git -C "$WT" rev-parse HEAD)"
PATCH_STAT="$(git -C "$WT" diff --shortstat)"
echo "source: ${COMMIT:0:9}  patches: $APPLIED  $PATCH_STAT"

# ---------------- 2. stage a small build context ----------------
# Only engine/ is needed: the standalone nemochonk project reads engine/CMakeLists.txt for the version.
mkdir -p "$CTX"
rsync -a --delete --exclude '.build*' --exclude 'build*' --exclude '.git' "$WT/engine/" "$CTX/engine/"
echo "build context: $(du -sh "$CTX" | cut -f1) at $CTX"

# ---------------- 3. build ----------------
LOG="$ROOT/logs/docker-$LABEL.log"
PLATFORM_ARGS=(); [ -n "$PLATFORM" ] && PLATFORM_ARGS=(--platform "$PLATFORM")

set -x
docker buildx build $NO_CACHE \
  "${PLATFORM_ARGS[@]+"${PLATFORM_ARGS[@]}"}" \
  --build-context "src=$CTX" \
  --build-context "v100=$V100_DIR" \
  -f "$HERE/Dockerfile" \
  --target runtime \
  --progress=plain \
  --build-arg BASE_IMAGE="$BASE_IMAGE" \
  --build-arg RUNTIME_IMAGE="$RUNTIME_IMAGE" \
  --build-arg ARCH="$ARCH" \
  --build-arg JOBS="$JOBS" \
  --build-arg REF="$REF" \
  --build-arg PATCHES="$APPLIED" \
  --build-arg COMMIT="$COMMIT" \
  -t "$IMAGE_NAME:$LABEL" \
  -t "$IMAGE_NAME:$LABEL-${COMMIT:0:9}" \
  --load \
  "$HERE" 2>&1 | tee "$LOG"
set +x
grep -q "error:" "$LOG" && { echo "docker_build.sh: 'error:' in the build log ($LOG), inspect it." >&2; exit 1; } || true
SPILLS="$(grep -c -iE 'bytes spill|bytes stack frame' "$LOG" || true)"
echo "ptxas spill/stack lines in log: ${SPILLS:-0}   (log: $LOG)"

# ---------------- 4. smoke ----------------
docker images "$IMAGE_NAME" | head -4
if [ "$SMOKE" = 1 ]; then
  echo "=== smoke: --version (no GPU needed) ==="
  docker run --rm "$IMAGE_NAME:$LABEL" --version
  echo "=== smoke: BUILD.json ==="
  docker run --rm --entrypoint cat "$IMAGE_NAME:$LABEL" /opt/strata-exp/BUILD.json
  echo "=== smoke: GPU visibility + nc_unit_test (needs the GPUs) ==="
  docker run --rm "${GPU_ARGS[@]}" "$IMAGE_NAME:$LABEL" nc_unit_test | tail -20
fi

[ "$KEEP_CTX" = 1 ] || true   # the staged context is kept either way; delete $CTX by hand when a label is retired
echo
echo "next: NCX=\"docker run --rm ${GPU_ARGS[*]} -v /models:/data --ulimit memlock=-1:-1 --shm-size=2g $IMAGE_NAME:$LABEL\" ..."
echo "or:   docker compose -f $HERE/docker-compose.strata-exp.yml up"
