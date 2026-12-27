#!/usr/bin/env bash
# Install the Batch 0 files into a Strata checkout.
#   ./install.sh [path-to-repo]          default: ../Strata
# Refuses to run if the checkout is not at the commit these files were made against
# (unless FORCE=1), because 4 of the 11 PRs were rebased by hand.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="${1:-$HERE/../Strata}"
BASE="b931c30634583e5db46bb8ef95433b13d588c249"

cd "$REPO"
head_now="$(git rev-parse HEAD)"
if [ "$head_now" != "$BASE" ] && [ "${FORCE:-0}" != "1" ]; then
  echo "repo HEAD is ${head_now:0:9}, these files were made against ${BASE:0:9}." >&2
  echo "either rebase first, or apply v100/batch0_cumulative.patch with 'git apply -3'," >&2
  echo "or set FORCE=1 to copy anyway." >&2
  exit 1
fi

# refuse to overwrite local edits that are not ours
dirty="$(git status --porcelain -- $(cd "$HERE/files" && find . -type f | sed 's|^\./||') | wc -l)"
if [ "$dirty" != "0" ]; then
  echo "refusing: some target files are already modified in the working tree ($dirty)." >&2
  echo "clean them first (git checkout -- <file>) or install elsewhere." >&2
  exit 1
fi

count=0
while read -r f; do
  mkdir -p "$(dirname "$f")"
  cp "$HERE/files/$f" "$f"
  count=$((count + 1))
done < <(cd "$HERE/files" && find . -type f | sed 's|^\./||')

echo "installed $count files into $REPO (HEAD ${head_now:0:9})"
echo "review with:  git -C $REPO diff --stat"
