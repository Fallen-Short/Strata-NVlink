#!/usr/bin/env bash
# check_base.sh - "can a new upstream Strata commit host our patch stack, and what would it cost us?"
#
#   ../v100/check_base.sh                          # test BASE (from repo BASE file) with batch0-batch1
#   ../v100/check_base.sh --ref origin/main        # test the current upstream tip
#   ../v100/check_base.sh --ref v0.2.42 --series batch0-batch1 --units
#   ../v100/check_base.sh --sha 1a2b3c4d --keep
#
# Steps run in cost order and stop at the first failure. `apply` is cheap and deterministic; build/unit/parity/bench
# need the GPU box, so this script prints those commands ready-to-paste instead of guessing at your rig. Only a ref
# that passes ALL of them may replace the sha in BASE.
#
#   apply   seconds   no GPU   context drift (a patch no longer lands)  -> fails fast, never half-applies
#   build   ~6 min    GPU box  toolchain / API drift
#   unit    ~5 min    GPU box  numeric regressions upstream shipped
#   parity  ~5 min    GPU box  SEMANTIC drift that compiles - the only dangerous kind
#   bench   ~8 min    GPU box  perf regressions; resolution +/-1.8% on the 16K number
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"            # .../v100
KIT="$(cd "$HERE/.." && pwd)"                                    # repo root (holds BASE)
SERIES_DIR="batch0-batch1"
REF=""
SHA=""
UNITS=0
KEEP=0
STRATA="${STRATA:-$(cd "$KIT/.." && pwd)/Strata}"

die() { printf '[check_base] ERROR: %s\n' "$*"; exit 1; }
log() { printf '[check_base] %s\n' "$*"; }

while [ $# -gt 0 ]; do
  case "$1" in
    --ref)     REF="$2"; shift 2;;
    --sha)     SHA="$2"; shift 2;;
    --series)  SERIES_DIR="$2"; shift 2;;
    --strata)  STRATA="$2"; shift 2;;
    --units)   UNITS=1; shift;;
    --keep)    KEEP=1; shift;;
    --help|-h) sed -n '2,18p' "$0"; exit 0;;
    *) die "unknown argument: $1";;
  esac
done

# ---- resolve the base we are testing -------------------------------------------------------------------
if [ -z "$REF" ] && [ -z "$SHA" ]; then
  [ -f "$KIT/BASE" ] || die "no --ref/--sha given and $KIT/BASE is missing"
  SHA="$(tr -d '[:space:]' < "$KIT/BASE")"
  log "no --ref given, testing the pinned BASE: $SHA"
fi
[ -d "$STRATA/.git" ] || die "no Strata checkout at $STRATA (set STRATA=/path/to/Strata)"
if [ -n "$REF" ]; then
  log "fetching $REF (this is the only step that talks to the network)"
  git -C "$STRATA" fetch --quiet --tags origin "$REF" 2>/dev/null || git -C "$STRATA" fetch --quiet --tags origin
  SHA="$(git -C "$STRATA" rev-parse "FETCH_HEAD" 2>/dev/null || git -C "$STRATA" rev-parse "$REF")"
fi
git -C "$STRATA" cat-file -e "${SHA}^{commit}" 2>/dev/null \
  || die "$SHA not present locally - fetch it first: git -C $STRATA fetch origin <ref-or-tag> (GitHub rejects fetches of arbitrary unadvertised SHAs)"
SHORT="$(git -C "$STRATA" rev-parse --short "$SHA")"
BASE_PINNED="$(tr -d '[:space:]' < "$KIT/BASE" 2>/dev/null || echo none)"

mapfile -t PATCHES < <(ls "$HERE/series/$SERIES_DIR"/*.patch 2>/dev/null | sort)
[ ${#PATCHES[@]} -gt 0 ] || die "no patches in $HERE/series/$SERIES_DIR"

log "testing base $SHORT ($(git -C "$STRATA" log -1 --format='%s' "$SHA" | cut -c1-60))"
log "pinned BASE = ${BASE_PINNED:0:9}; testing ${#PATCHES[@]} patches from series/$SERIES_DIR"
[ "$SHORT" != "${BASE_PINNED:0:${#SHORT}}" ] && log "NOTE: this is NOT the pinned base - treat any result as a rehearsal, not as a decision"

WT="$HERE/.check_base_wt"
git -C "$STRATA" worktree remove --force "$WT" >/dev/null 2>&1 || true
rm -rf "$WT"
git -C "$STRATA" worktree add --detach "$WT" "$SHA" >/dev/null 2>&1 \
  || die "could not create worktree at $SHA (dirty worktrees? run: git -C $STRATA worktree prune)"

cleanup() {
  if [ "$KEEP" = 1 ]; then log "worktree kept at $WT for inspection (remove with: git -C $STRATA worktree remove --force $WT)"; else
    git -C "$STRATA" worktree remove --force "$WT" >/dev/null 2>&1 || rm -rf "$WT"; git -C "$STRATA" worktree prune >/dev/null 2>&1 || true
  fi
}

# ---- step 1: apply --------------------------------------------------------------------------------------
printf '\n== 1/5 apply  '; printf '('; printf '%s ' "${PATCHES[@]##*/}"; printf ')\n'
if git -C "$WT" am "${PATCHES[@]}" >/tmp/check_base_am.log 2>&1; then
  log "PASS - all ${#PATCHES[@]} patches land cleanly"
else
  # `git am` logs one "Applying" line per patch it *starts*, so the last one names the patch that died.
  FAILED="$(grep -c '^Applying' /tmp/check_base_am.log 2>/dev/null || true)"; FAILED="${FAILED:-1}"
  IDX=$((FAILED - 1)); [ "$IDX" -lt 0 ] && IDX=0; [ "$IDX" -ge "${#PATCHES[@]}" ] && IDX=$(( ${#PATCHES[@]} - 1 ))
  FAILPATCH="${PATCHES[$IDX]}"
  log "FAIL - patch #${FAILED} of ${#PATCHES[@]} does not land: $(basename "$FAILPATCH")"
  log "subject: $(sed -n 's/^Subject: //p' "$FAILPATCH" | head -1)"
  log "first conflict context:"
  sed -n '/^error:/,+4p' /tmp/check_base_am.log | head -12 | sed 's/^/    /'
  [ -d "$WT/.git/rebase-apply" ] || [ -d "$WT/.git/apply" ] || true
  git -C "$WT" am --abort >/dev/null 2>&1 || true
  if grep -qi 'corrupt patch\|does not look like a diff\|invalid ident' /tmp/check_base_am.log; then
    log "CLASS: our patch file is malformed, NOT upstream drift - rebuild the series (see series/PROVENANCE.md)"
  else
    log "meaning: upstream changed the code around a hunk. Fix = re-export that one PR's diff against $SHORT, keep the rest."
  fi
  cleanup; exit 1
fi

# ---- step 2: units (optional, only works where nvcc + cmake exist) --------------------------------------
printf '\n== 2/5 units\n'
if [ "$UNITS" = 1 ]; then
  if ! command -v nvcc >/dev/null || ! command -v cmake >/dev/null; then
    log "SKIP locally - this host needs nvcc + cmake (found: nvcc=$(command -v nvcc || echo no) cmake=$(command -v cmake || echo no))"
  else
    if cmake -S "$WT" -B "$WT/.build-check" -DCMAKE_CUDA_ARCHITECTURES=70 >/tmp/check_base_cmake.log 2>&1 \
       && cmake --build "$WT/.build-check" --target nc_unit_test -j"$(nproc)" >>/tmp/check_base_cmake.log 2>&1; then
      log "PASS - nc_unit_test configured and built for sm_70 (still needs a GPU run: $WT/.build-check/.../nc_unit_test)"
    else
      log "FAIL - configure/build error, see /tmp/check_base_cmake.log"; tail -25 /tmp/check_base_cmake.log | sed 's/^/    /'
      cleanup; exit 1
    fi
  fi
else
  log "SKIP - not asked for (--units). Run the GPU-box ladder with $SHORT substituted:"
fi

# ---- steps 3-5: the GPU-box ladder, printed not guessed ---------------------------------------------------
cat <<EOF

== 3/5 build + unit, 4/5 parity, 5/5 bench  (on the box; ~20 min, needs the GPU and the model packs)
    # 3+4 build a throwaway image for this base, then --version, BUILD.json and nc_unit_test on the GPUs
    ~/v100/baseline/docker/docker_build.sh --label chk-$SHORT --ref $SHA --patches all --smoke
    #   nc_unit_test must be run WITH GPU flags - without them it passes vacuously (report 9.x lesson)
    #   image contents: /opt/strata-exp/{ncx,strata-nemochonk,nc_unit_test,BUILD.json}
    # 5 the decisive one: semantic drift that compiles. Compare against the CURRENT accepted image.
    ~/v100/baseline/quality_gate.sh --a strata-exp:b1 --b strata-exp:chk-$SHORT --ctx 17000
    #   must print: VERDICT: IDENTICAL greedy token streams   (current accepted md5 f3fd7874c1d239839198ae9e3d1867be)
    #   then perf, with the mandatory pin (run_container.sh takes --env; first_bench.sh forwards unknown flags)
    BENCH_IDS=4096,16384 ARM=chk-$SHORT ~/v100/baseline/first_bench.sh --yes --label chk-$SHORT --patches all \\
        --skip-build --env NCX_PP_STAGE=64

Only now may BASE move:
    echo $SHA > $KIT/BASE
    # then re-export the series if any PR dropped out (upstream/STATUS.md), and update docs/REPORT.md §9
EOF

cleanup
printf '\n[check_base] apply step: PASS on %s\n' "$SHORT"
