#!/usr/bin/env bash
# build.sh - one labelled Strata NemoChonk build for the 2x V100-SXM2-32GB rig.
#
#   ./build.sh --label base --ref b931c3063 --patches none
#   ./build.sh --label b0   --ref b931c3063 --patches batch0
#   ./build.sh --label b1   --ref b931c3063 --patches batch1
#   ./build.sh --label multi --arch 70;75;80;86;89;90;120a
#
# Produces:  $ROOT/bin/<label>/{ncx,strata-nemochonk,nc_unit_test,build.json}
# Keeps your working checkout clean: everything happens in $ROOT/worktrees/<label>.
#
# CUDA 12 only. CUDA 13 dropped Volta (sm_70), so a CUDA 13 toolkit builds a binary with no code for the card.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
V100_DIR="$(cd "$HERE/.." && pwd)"
DEFAULT_REPO="$(cd "$V100_DIR/.." && pwd)/Strata"

ROOT="${STRATA_BASELINE_ROOT:-$HOME/strata-baseline}"
REPO="${REPO:-$DEFAULT_REPO}"
LABEL=""
REF="b931c30634583e5db46bb8ef95433b13d588c249"
PATCHES="none"
ARCH="70"
BUILD_CORE=0
RUN_TEST=0
DRY=0
JOBS="${JOBS:-$(nproc)}"

die() { echo "build.sh: $*" >&2; exit 1; }

while [ $# -gt 0 ]; do
  case "$1" in
    --label)    LABEL="$2"; shift 2;;
    --ref)      REF="$2"; shift 2;;
    --patches)  PATCHES="$2"; shift 2;;
    --arch)     ARCH="$2"; shift 2;;
    --repo)     REPO="$2"; shift 2;;
    --root)     ROOT="$2"; shift 2;;
    --core)     BUILD_CORE=1; shift;;
    --test)     RUN_TEST=1; shift;;
    --dry-run)  DRY=1; shift;;
    --list)
      echo "binaries in $ROOT/bin:"; ls -1 "$ROOT/bin" 2>/dev/null || echo "  (none yet)"
      echo "worktrees:";           ls -1 "$ROOT/worktrees" 2>/dev/null || echo "  (none yet)"
      exit 0;;
    -h|--help)  sed -n '2,12p' "$0"; exit 0;;
    *) die "unknown argument: $1";;
  esac
done

[ -n "$LABEL" ] || die "--label is required"
[ -d "$REPO/.git" ] || die "no git checkout at $REPO (set REPO=...)"
case "$PATCHES" in none|batch0|batch1|all) ;; *) die "--patches must be none|batch0|batch1|all";; esac

WT="$ROOT/worktrees/$LABEL"
OUT="$ROOT/bin/$LABEL"
BUILD="$WT/.build-$ARCH"
mkdir -p "$ROOT/bin" "$ROOT/worktrees" "$ROOT/logs"

# ---------------- CUDA 12 ----------------
find_cuda12() {
  local c
  for c in "${CUDA_HOME:-}" "${CUDAPATH:-}" /usr/local/cuda /usr/local/cuda-12.9 /usr/local/cuda-12.8 /usr/local/cuda-12.6 /opt/cuda; do
    [ -n "$c" ] && [ -x "$c/bin/nvcc" ] || continue
    if "$c/bin/nvcc" --version 2>/dev/null | grep -qE 'Release 12\.'; then echo "$c"; return 0; fi
  done
  return 1
}
CUDA_HOME_RESOLVED="$(find_cuda12 || true)"
[ -n "$CUDA_HOME_RESOLVED" ] || die "no CUDA 12.x toolkit found. Volta (sm_70) is gone in CUDA 13 - install 12.8 or 12.9 and set CUDA_HOME.
   (searched: CUDA_HOME, CUDAPATH, /usr/local/cuda, /usr/local/cuda-12.*, /opt/cuda)"
NVCC="$CUDA_HOME_RESOLVED/bin/nvcc"
NVCC_VER="$("$NVCC" --version | awk '/Release/{print $NF}')"
echo "nvcc: $NVCC_VER at $CUDA_HOME_RESOLVED"
if echo "$ARCH" | grep -q '70' && [ "${NC_ALLOW_CUDA13:-0}" != "1" ]; then
  echo "$NVCC_VER" | grep -q '^12\.' || die "nvcc $NVCC_VER cannot emit sm_70; refusing. Set NC_ALLOW_CUDA13=1 only if you know better."
fi

# ---------------- worktree at REF ----------------
if [ "$DRY" != "1" ]; then
  if [ -e "$WT" ]; then
    echo "reusing worktree $WT"
    # reset --hard before clean: clean only removes untracked files, so a patch applied by an earlier aborted run
    # would survive it and the new `git apply` would die with "does not match index" (docker_build.sh already does
    # this; build.sh did not).
    git -C "$WT" reset --hard HEAD >/dev/null
    git -C "$WT" clean -ffd
  else
    git -C "$REPO" fetch --all --prune 2>/dev/null || true
    git -C "$REPO" worktree add --detach "$WT" "$REF" >/dev/null
  fi
  git -C "$WT" checkout --detach "$REF" >/dev/null 2>&1 || true
fi
COMMIT="$(git -C "$WT" rev-parse HEAD 2>/dev/null || echo "$REF")"

# ---------------- patches ----------------
APPLIED=""
apply_patch() {
  local f="$1"
  [ -f "$f" ] || die "patch not found: $f"
  if ! git -C "$WT" apply --check -p1 "$f" 2>/tmp/ac; then
    echo "  (fast check failed: $(head -1 /tmp/ac); applying -3)"
    git -C "$WT" apply -3 -p1 "$f" || die "git apply -3 failed for $f"
  else
    git -C "$WT" apply -p1 "$f"
  fi
  APPLIED="$APPLIED $(basename "$f")"
}
if [ "$PATCHES" = "batch0" ] || [ "$PATCHES" = "all" ]; then
  echo "applying Batch 0"; [ "$DRY" != 1 ] && apply_patch "$V100_DIR/batch0_cumulative.patch"
fi
if [ "$PATCHES" = "batch1" ] || [ "$PATCHES" = "all" ]; then
  echo "applying Batch 1 (#11306 #11307 #11308, disjoint single files)"
  for n in 11306 11307 11308; do [ "$DRY" != 1 ] && apply_patch "$V100_DIR/patches/pr$n.patch"; done
fi
DIRTY_STAT="$(git -C "$WT" diff --shortstat 2>/dev/null || echo '')"

# ---------------- configure / build ----------------
CMAKE_ARCHS="$ARCH"
if [ "$DRY" != "1" ]; then
  command -v ninja >/dev/null || echo "note: ninja missing, falling back to Unix Makefiles"
  GEN="Ninja"; command -v ninja >/dev/null || GEN="Unix Makefiles"
  cmake -S "$WT/engine/src/nemochonk" -B "$BUILD" -G "$GEN" -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_CUDA_ARCHITECTURES="$CMAKE_ARCHS" \
        -DCMAKE_CUDA_COMPILER="$NVCC" \
        -DNEMOCHONK_PTXAS_VERBOSE=ON \
        -DCMAKE_CUDA_FLAGS="-Wno-deprecated-gpu-targets" \
        >"$ROOT/logs/$LABEL-configure.log" 2>&1 || { tail -30 "$ROOT/logs/$LABEL-configure.log"; die "configure failed (log: $ROOT/logs/$LABEL-configure.log)"; }
  grep -E "using CMAKE_CUDA_ARCHITECTURES|auto multi-SM" "$ROOT/logs/$LABEL-configure.log" || true

  LOG="$ROOT/logs/$LABEL-build.log"
  cmake --build "$BUILD" --target ncx strata-nemochonk nc_unit_test -j "$JOBS" 2>&1 | tee "$LOG" >/dev/null \
    || { grep -n "error" "$LOG" | head -20; die "build failed (log: $LOG)"; }

  mkdir -p "$OUT" "$OUT/lib"
  for t in ncx strata-nemochonk nc_unit_test; do
    bin="$(find "$BUILD" -maxdepth 2 -type f -name "$t" -perm -u+x | head -1)"
    [ -n "$bin" ] || die "target $t not found under $BUILD"
    cp -f "$bin" "$OUT/"
  done
  # ncx is linked with DT_RPATH $ORIGIN:$ORIGIN/lib (NCX_FLEET_RPATH=ON), so shipping the CUDA libs beside it
  # makes the binary run anywhere without LD_LIBRARY_PATH games.
  for pat in 'libcudart.so*' 'libcublas.so*' 'libcublasLt.so*' 'libnvrtc.so*'; do
    for f in "$CUDA_HOME_RESOLVED"/lib64/$pat "$CUDA_HOME_RESOLVED"/targets/*/lib/$pat; do
      [ -e "$f" ] || continue
      cp -fn "$(readlink -f "$f")" "$OUT/lib/" 2>/dev/null || true
    done
  done 2>/dev/null || true
fi

SPILLS="$(grep -c -iE "bytes stack frame|bytes spill" "$ROOT/logs/$LABEL-build.log" 2>/dev/null || true)"
SPILLS="${SPILLS:-0}"
DRIVER="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1 || echo unknown)"

# ---------------- build.json ----------------
if [ "$DRY" != "1" ]; then
  export COMMIT REF APPLIED DIRTY_STAT CMAKE_ARCHS NVCC_VER CUDA_HOME_RESOLVED DRIVER SPILLS LOG
  python3 - "$OUT/build.json" <<'PY'
import hashlib, json, os, subprocess, sys, datetime
out = sys.argv[1]
d = os.path.dirname(out)
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()
meta = {
    "built_at": datetime.datetime.now().isoformat(timespec="seconds"),
    "commit": os.environ.get("COMMIT", ""),
    "ref": os.environ.get("REF", ""),
    "patches": os.environ.get("APPLIED", "none").strip() or "none",
    "dirty_after_patches": os.environ.get("DIRTY_STAT", ""),
    "cuda_architectures": os.environ.get("CMAKE_ARCHS", ""),
    "nvcc": os.environ.get("NVCC_VER", ""),
    "cuda_home": os.environ.get("CUDA_HOME_RESOLVED", ""),
    "driver": os.environ.get("DRIVER", ""),
    "ptxas_spill_lines": int(os.environ.get("SPILLS", "0") or 0),
    "build_log": os.environ.get("LOG", ""),
    "binaries": {},
}
for name in ("ncx", "strata-nemochonk", "nc_unit_test"):
    p = os.path.join(d, name)
    if os.path.exists(p):
        meta["binaries"][name] = {"sha256": sha(p), "bytes": os.path.getsize(p)}
with open(out, "w") as f:
    json.dump(meta, f, indent=2)
print(json.dumps(meta, indent=2))
PY
  echo
  echo "=== smoke: ncx --version / --info ==="
  "$OUT/ncx" --version || true
  if [ "$RUN_TEST" = "1" ]; then
    echo "=== nc_unit_test ==="
    ( cd "$OUT" && ./nc_unit_test ) | tail -25
  fi
fi

echo
echo "label $LABEL -> $OUT"
echo "commit ${COMMIT:0:9}  patches: ${APPLIED:-none}  arch: $CMAKE_ARCHS  nvcc: $NVCC_VER  ptxas spill lines: $SPILLS"
echo "next: NCX=$OUT/ncx $HERE/bench.sh --label $LABEL --pack /data/<NemoChonk pack>"
