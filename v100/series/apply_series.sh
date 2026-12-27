#!/usr/bin/env bash
# apply_series.sh - reproduce a measured arm's source tree with `git am`, one commit per patch.
#
#   ./apply_series.sh                          # batch0-batch1 onto a clean Strata checkout at the base commit
#   ./apply_series.sh --dir batch2             # the Batch 2 (STRATA_HC_FAST) commit alone
#   ./apply_series.sh --dir batch0-batch1 --dry-run
#   ./apply_series.sh --repo /path/to/Strata --branch my-arm
#
# Unlike `git apply` of a cumulative diff, a series gives you per-PR commits: to find which PR broke something,
# `git revert` one commit and rebuild. Verified round-trip 2026-12-27: `git am batch0-batch1/*.patch` on a fresh
# b931c3063 worktree produced a tree IDENTICAL to the series branch.
#
# Refuses to run on a dirty checkout or a checkout that is not at the recorded base commit (use --force to ignore),
# because a half-applied series looks exactly like a fully-applied one in a benchmark.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE_COMMIT="b931c30634583e5db46bb8ef95433b13d588c249"
REPO=""
DIR="batch0-batch1"
BRANCH=""
DRY=0
FORCE=0

die() { printf '[series] ERROR: %s\n' "$*"; exit 1; }
log() { printf '[series] %s\n' "$*"; }

while [ $# -gt 0 ]; do
  case "$1" in
    --dir)     DIR="$2"; shift 2;;
    --repo)    REPO="$2"; shift 2;;
    --branch)  BRANCH="$2"; shift 2;;
    --base)    BASE_COMMIT="$2"; shift 2;;
    --dry-run) DRY=1; shift;;
    --force)   FORCE=1; shift;;
    --help|-h) sed -n '2,14p' "$0"; exit 0;;
    *) die "unknown argument: $1";;
  esac
done

[ -d "$HERE/$DIR" ] || die "no such series dir: $HERE/$DIR (have: $(ls -d "$HERE"/*/ | xargs -n1 basename | paste -sd' '))"
mapfile -t PATCHES < <(ls "$HERE/$DIR"/*.patch | sort)
[ ${#PATCHES[@]} -gt 0 ] || die "no .patch files in $HERE/$DIR"

# default repo: the Strata checkout that sits next to this kit
if [ -z "$REPO" ]; then
  cand="$(cd "$HERE/../.." && pwd)/Strata"
  [ -d "$cand/.git" ] || cand="$(cd "$HERE/../.." && pwd)/v100/Strata"
  REPO="$cand"
fi
[ -d "$REPO/.git" ] || die "not a git repo: $REPO (pass --repo)"

git -C "$REPO" rev-parse HEAD | grep -q "^$BASE_COMMIT" \
  || { [ "$FORCE" = 1 ] && log "WARN: HEAD is not $BASE_COMMIT (--force)" \
        || die "HEAD is $(git -C "$REPO" rev-parse --short HEAD), this series is cut against $BASE_COMMIT. Refetch/checkout the base, or pass --base <sha> --force."; }
[ -z "$(git -C "$REPO" status --porcelain)" ] || [ "$FORCE" = 1 ] \
  || die "checkout is dirty - refusing to half-apply. Clean it first or pass --force."
if [ -n "$BRANCH" ] && git -C "$REPO" show-ref --verify -q "refs/heads/$BRANCH"; then
  die "branch $BRANCH already exists in $REPO"
fi

log "repo=$REPO  series=$DIR  patches=${#PATCHES[@]}  base=${BASE_COMMIT:0:9}"
for p in "${PATCHES[@]}"; do log "  will apply $(basename "$p")"; done
[ "$DRY" = 1 ] && { log "dry run, nothing applied"; exit 0; }

[ -n "$BRANCH" ] && git -C "$REPO" checkout -q -b "$BRANCH"
if ! git -C "$REPO" am "${PATCHES[@]}"; then
  log "git am FAILED - the series is half-applied. Fix or abandon:"
  log "  git -C $REPO am --abort     # back to $BASE_COMMIT"
  log "  git -C $REPO am --show-current-patch=diff | head -40"
  die "resolve the upstream change that collides with the patch, re-export, and re-run"
fi
log "applied ${#PATCHES[@]} commits: $(git -C "$REPO" log --oneline ${BASE_COMMIT:0:9}..HEAD | wc -l) ahead of the base"
git -C "$REPO" log --oneline "${BASE_COMMIT:0:9}..HEAD" | sed 's/^/  /'
log "next: rebuild the image (baseline/docker/docker_build.sh) and re-run baseline/quality_gate.sh before trusting it"
