#!/usr/bin/env bash
# build_core.sh - build the CORE engine binary (`strata`), not just NemoChonk.
#
# build.sh configures engine/src/nemochonk, which produces ncx / strata-nemochonk. The hyper-connection read
# that #11085 (STRATA_HC_FAST) rewrites lives in engine/src/kernels/cuda/fused_gr.cu, which only the core
# `strata` binary links - that is the serve path, i.e. the container that serves this agent's own model. Same
# reason hc_fast_parity exists as its own target. Documented Volta recipe: docs/NVIDIA_V100.md:22-24.
#
#   ./build_core.sh --label hc --patches batch2              # base + #11085, clean attribution
#   ./build_core.sh --label hc0 --patches none               # control build (version-skew reference)
#   ./build_core.sh --label hc --parity                      # then run hc_fast_parity --check (touches GPUs)
#
# The build runs in the `strata-exp-builder:cu128` image (docker/Dockerfile.builder, built on demand) because
# this box has no cmake on the host at all; --host builds against the host CUDA 12 toolkit if one is ever
# installed. CUDA 12 only: CUDA 13 dropped sm_70 (Volta), so a CUDA 13 build has no code for these cards.
# Everything happens in $ROOT/worktrees/<label>; $ROOT/bin/<label>/strata is the deliverable.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
V100_DIR="$(cd "$HERE/.." && pwd)"
DEFAULT_REPO="$(cd "$V100_DIR/.." && pwd)/Strata"

ROOT="${STRATA_BASELINE_ROOT:-$HOME/strata-baseline}"
REPO="${REPO:-$DEFAULT_REPO}"
BUILDER_IMAGE="${BUILDER_IMAGE:-strata-exp-builder:cu128}"
LABEL=""
REF="b931c30634583e5db46bb8ef95433b13d588c249"
PATCHES="none"
ARCH="70"
TARGETS="strata hc_fast_parity"
PARITY=0
MODE="docker"
JOBS="${JOBS:-$(nproc)}"
DRY=0

die() { echo "build_core.sh: $*" >&2; exit 1; }

while [ $# -gt 0 ]; do
  case "$1" in
    --label)   LABEL="$2"; shift 2;;
    --ref)     REF="$2"; shift 2;;
    --patches) PATCHES="$2"; shift 2;;
    --arch)    ARCH="$2"; shift 2;;
    --repo)    REPO="$2"; shift 2;;
    --root)    ROOT="$2"; shift 2;;
    --targets) TARGETS="$2"; shift 2;;
    --parity)  PARITY=1; shift;;
    --host)    MODE=host; shift;;
    --builder-image) BUILDER_IMAGE="$2"; shift 2;;
    --dry-run) DRY=1; shift;;
    --list) echo "binaries in $ROOT/bin:"; ls -1 "$ROOT/bin" 2>/dev/null || echo "  (none yet)"; exit 0;;
    -h|--help) sed -n '2,16p' "$0"; exit 0;;
    *) die "unknown argument: $1";;
  esac
done

[ -n "$LABEL" ] || die "--label is required"
[ -d "$REPO/.git" ] || die "no git checkout at $REPO (set REPO=...)"

WT="$ROOT/worktrees/$LABEL"
OUT="$ROOT/bin/$LABEL"
BUILD="$WT/.build-core-$ARCH"
mkdir -p "$ROOT/bin" "$ROOT/worktrees" "$ROOT/logs"

# ---------------- toolchain ----------------
find_cuda12() {
  local c
  for c in "${CUDA_HOME:-}" "${CUDAPATH:-}" /usr/local/cuda /usr/local/cuda-12.9 /usr/local/cuda-12.8 /usr/local/cuda-12.6 /opt/cuda; do
    [ -n "$c" ] && [ -x "$c/bin/nvcc" ] || continue
    if "$c/bin/nvcc" --version 2>/dev/null | grep -qE 'Release 12\.'; then echo "$c"; return 0; fi
  done
  return 1
}
NVCC_VER="unknown"
CUDA_HOME_RESOLVED=""
if [ "$DRY" != 1 ] && [ "$MODE" = host ]; then
  CUDA_HOME_RESOLVED="$(find_cuda12 || true)"
  [ -n "$CUDA_HOME_RESOLVED" ] || die "--host needs a CUDA 12.x toolkit (Volta is gone in CUDA 13); drop --host to build in $BUILDER_IMAGE"
  NVCC_VER="$("$CUDA_HOME_RESOLVED/bin/nvcc" --version | awk '/Release/{print $NF}')"
  echo "nvcc: $NVCC_VER at $CUDA_HOME_RESOLVED"
elif [ "$DRY" != 1 ] && [ "$MODE" = docker ]; then
  docker image inspect "$BUILDER_IMAGE" >/dev/null 2>&1 || {
    echo "building the toolchain image $BUILDER_IMAGE (one time)"
    docker build -t "$BUILDER_IMAGE" -f "$HERE/docker/Dockerfile.builder" "$HERE/docker" \
      >"$ROOT/logs/builder-image.log" 2>&1 || { tail -20 "$ROOT/logs/builder-image.log"; die "builder image failed"; }
  }
  # nvcc prints "release 12.8" in lower case; a /Release/ pattern silently yields an empty version string.
  NVCC_VER="$(docker run --rm "$BUILDER_IMAGE" nvcc --version | awk '/[Rr]elease/{print $NF}' | tail -1)"
  echo "toolchain: $BUILDER_IMAGE (nvcc $NVCC_VER)"
fi

# ---------------- worktree ----------------
if [ "$DRY" != 1 ]; then
  if [ -e "$WT" ]; then
    echo "reusing worktree $WT"
    # reset --hard first: `git clean -ffd` only removes untracked files, so a patch left applied by an earlier
    # (aborted) run would survive it and the new `git apply` would then fail with "does not match index".
    git -C "$WT" reset --hard "$REF" >/dev/null
    git -C "$WT" clean -ffd
  else
    git -C "$REPO" worktree add --detach "$WT" "$REF" >/dev/null
  fi
  git -C "$WT" checkout --detach "$REF" >/dev/null 2>&1 || true
fi
COMMIT="$(git -C "$WT" rev-parse HEAD 2>/dev/null || echo "$REF")"

# ---------------- patches ----------------
APPLIED=""
apply_patch() {
  local f="$1"
  if [ "$DRY" = 1 ]; then APPLIED="$APPLIED $(basename "$f")"; return 0; fi
  [ -f "$f" ] || die "patch not found: $f"
  if ! git -C "$WT" apply --check -p1 "$f" 2>/tmp/ac-core; then
    echo "  (fast check failed: $(head -1 /tmp/ac-core); applying -3)"
    git -C "$WT" apply -3 -p1 "$f" || die "git apply -3 failed for $f"
  else
    git -C "$WT" apply -p1 "$f"
  fi
  APPLIED="$APPLIED $(basename "$f")"
}
case "$PATCHES" in
  none) ;;
  batch0) apply_patch "$V100_DIR/batch0_cumulative.patch";;
  batch2) apply_patch "$V100_DIR/patches/pr11085.patch";;   # the only Batch 2 PR relevant here; #11136 is ncx-only and measured out (report 9.11)
  batch0+batch2|batch2+batch0) apply_patch "$V100_DIR/batch0_cumulative.patch"; apply_patch "$V100_DIR/patches/pr11085.patch";;
  *) die "--patches must be none|batch0|batch2|batch0+batch2";;
esac
DIRTY="$(git -C "$WT" diff --shortstat 2>/dev/null || echo '')"
echo "patches:${APPLIED:- none}  dirty:$DIRTY"

# ---------------- configure / build ----------------
if [ "$DRY" = 1 ]; then
  echo "dry run: would build [$TARGETS] arch $ARCH in $WT -> $OUT (patches:${APPLIED:- none})"
  exit 0
fi
mkdir -p "$OUT" "$BUILD"
LOG="$ROOT/logs/$LABEL-core-build.log"

# One shell script does configure + build + stage + optional parity run, so a partial build leaves the host dir
# (.build-core-70, bind-mounted) warm for the next run and the log holds the whole attempt. Inside the builder
# container the tree is mounted at /src, so the source path differs by mode - getting this wrong is how you end
# up configuring a host path that does not exist in the container.
INNER="$ROOT/logs/$LABEL-core-inner.sh"
SRC_DIR="/src"; BUILD_DIR="/build"; OUT_DIR="/out"
if [ "$MODE" = host ]; then SRC_DIR="$WT"; BUILD_DIR="$BUILD"; OUT_DIR="$OUT"; fi
cat > "$INNER" <<EOS
set -ex
cmake -S "$SRC_DIR/engine" -B "$BUILD_DIR" -G Ninja \\\
      -DCMAKE_BUILD_TYPE=Release \\
      -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_TESTS=OFF \\
      -DCMAKE_CUDA_ARCHITECTURES="$ARCH" -DSTRATA_EXPERIMENTAL_SM60=ON \\
      ${CUDA_HOME_RESOLVED:+-DCMAKE_CUDA_COMPILER="$CUDA_HOME_RESOLVED/bin/nvcc"} \\
      -DCMAKE_CUDA_FLAGS="-Wno-deprecated-gpu-targets"
cmake --build "$BUILD_DIR" --target $TARGETS -j $JOBS
mkdir -p "$OUT_DIR/lib"
for t in $TARGETS; do
  bin="\$(find "$BUILD_DIR" -maxdepth 3 -type f -name "\$t" -perm -u+x | head -1)"
  test -n "\$bin" || { echo "build_core.sh: target \$t not found under $BUILD_DIR" >&2; exit 1; }
  cp -f "\$bin" "$OUT_DIR/"
done
CUDA_DIR="\$(dirname "\$(dirname "\$(command -v nvcc)")")"
for pat in 'libcudart.so*' 'libcublas.so*' 'libcublasLt.so*' 'libnvrtc.so*'; do
  for f in "\$CUDA_DIR"/lib64/\$pat "\$CUDA_DIR"/targets/*/lib/\$pat; do
    [ -e "\$f" ] || continue
    cp -fn "\$(readlink -f "\$f")" "$OUT_DIR/lib/" 2>/dev/null || true
  done
done
# the loader asks for the SONAME (libcudart.so.12), not the fully versioned file the toolkit ships; the stock
# engine component dir carries the same kind of links. Without them the engine dies with
# "error while loading shared libraries: libcudart.so.12" (hit exactly that on first serve attempt).
for base in libcudart libcublas libcublasLt libnvrtc; do
  real="\$(ls "$OUT_DIR"/lib/\${base}.so.*.* 2>/dev/null | head -1)"
  [ -n "\$real" ] || continue
  ln -sf "\$(basename "\$real")" "$OUT_DIR/lib/\${base}.so.\$(echo "\$real" | sed -E 's/.*\.so\.([0-9]+)\..*/\1/')"
done
"$OUT_DIR/strata" --version || "$OUT_DIR/strata" --help 2>&1 | head -3 || true
EOS

if [ "$PARITY" = 1 ]; then
  # hc_fast_parity --check compares the STRATA_HC_FAST down/up reads against the default read bit for bit at
  # T = 1..8, pending write / inject / q8_1 image on and off, random and edge inputs. It needs a GPU, so this
  # is the part of the job that has to wait for the chat container to be stopped.
  cat >> "$INNER" <<EOS
"$OUT_DIR/hc_fast_parity" --check 2>&1 | tail -20
EOS
fi

GPUARGS=()
[ "$PARITY" = 1 ] && GPUARGS=(--runtime=nvidia -e NVIDIA_VISIBLE_DEVICES=all)
if [ "$MODE" = docker ]; then
  docker run --rm "${GPUARGS[@]}" -i \
    -v "$WT:/src" -v "$BUILD:/build" -v "$OUT:/out" -w /build \
    "$BUILDER_IMAGE" bash /dev/stdin < "$INNER" 2>&1 | tee "$LOG" >/dev/null
  rc=${PIPESTATUS[0]}
else
  command -v ninja >/dev/null || echo "note: ninja missing, falling back to Unix Makefiles"
  bash "$INNER" 2>&1 | tee "$LOG" >/dev/null; rc=$?
fi
if [ "$rc" != 0 ]; then
  grep -n -iE "error|not found" "$LOG" | head -20
  die "build failed rc=$rc (log: $LOG)"
fi

found=""
for t in $TARGETS; do
  [ -x "$OUT/$t" ] && found="$found $t"
done
echo "built:$found -> $OUT"
SPILLS="$(grep -c -iE "bytes stack frame|bytes spill" "$LOG" 2>/dev/null || true)"; SPILLS="${SPILLS:-0}"

export COMMIT REF APPLIED DIRTY ARCH NVCC_VER CUDA_HOME_RESOLVED TARGETS SPILLS MODE
python3 - "$OUT/build-core.json" <<'PY'
import hashlib, json, os, datetime, sys
out = sys.argv[1]
d = os.path.dirname(out)
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()
meta = {"built_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "commit": os.environ.get("COMMIT", ""), "ref": os.environ.get("REF", ""),
        "patches": os.environ.get("APPLIED", "").strip() or "none",
        "dirty_after_patches": os.environ.get("DIRTY", ""),
        "cuda_architectures": os.environ.get("ARCH", ""), "nvcc": os.environ.get("NVCC_VER", ""),
        "cuda_home": os.environ.get("CUDA_HOME_RESOLVED", ""), "build_mode": os.environ.get("MODE", ""),
        "targets": os.environ.get("TARGETS", ""), "ptxas_spill_lines": int(os.environ.get("SPILLS", "0") or 0),
        "sha256": {t: sha(os.path.join(d, t)) for t in sorted(os.listdir(d))
                   if os.path.isfile(os.path.join(d, t)) and not t.endswith(".json")}}
json.dump(meta, open(out, "w"), indent=1)
print("wrote", out)
PY
