#!/usr/bin/env bash
# fetch_model.sh - get the Mistral 5 Nano (NemoChonk-Nano-95B-A7B) `.strata` pack set onto this box.
#
# ncx only loads `.strata` v3.1 packs, so this is the model artifact the baseline runs on - not the GGUF
# (that is the `strata-nemochonk` path). Sizes and SHA-256 below are the pins from this checkout's
# `terminal/strata_control/nemochonk_family.py` (repo strata-engine/NemoChonk-Nano-95B-A7B-Preview-Strata,
# revision d3b310494081437ae27c6617e733d733ce43a098), so a corrupted or partial file cannot slip through.
#
# Which build? Ultra = 47.22 GiB with 42.21 GiB of routed experts; Compact = 35.53 GiB with 30.72 GiB of
# experts. **This rig runs Ultra** (the build we want the numbers for): its expert tier is bigger than the
# 32 GB the two V100s pool, so the rest of it lives in host RAM by `nemochonk_fit.py`'s tiering - that is
# the configuration being measured, not a compromise. Use `--build Compact` if you need the smaller pack
# (less RAM pressure, faster loads) for a smoke test.
#
#   ./fetch_model.sh                          # Ultra + DMTP5 + tokenizer/ into /models/NemoChonk-Nano-95B
#   ./fetch_model.sh --build Compact --vision   # the smaller pack plus the Vision shard
#   ./fetch_model.sh --dest /data/nano          # elsewhere (must be the NVMe mount you want, or change the mount)
#
# Resumable: uses `hf download` when the HF CLI exists, otherwise curl with `--continue`. Ctrl-C and re-run.
set -uo pipefail

REPO_ID="strata-engine/NemoChonk-Nano-95B-A7B-Preview-Strata"
DEST="/models/NemoChonk-Nano-95B"
BUILD="Ultra"
WITH_DMTP=1
WITH_VISION=0

# name bytes sha256
ULTRA=("NemoChonk-Nano-95B-A7B-Ultra.strata 50699124736 ee07f145f15acf958082bae3028c328d13b88d1acc2140597dc1cffc2c84eb1c")
COMPACT=("NemoChonk-Nano-95B-A7B-Compact.strata 38153666560 27d479070590101277acbeed0efdc0c525b0ee06bbc5b14d464e208560a60812")
DMTP5=("NemoChonk-Nano-95B-A7B-DMTP5.strata 1075544064 af6e03223b72cf7533fee38bd378751f35c94bb081b6051ea75d68ab227aa86a")
VISION=("NemoChonk-Nano-95B-A7B-Vision.strata 1742110720 61441ddcea8bba6e78495407f3e85ce6b2d04b9c15a16012b664d32c4b7259bf")

log() { echo "[$(date +%H:%M:%S)] $*"; }
die() { echo "fetch_model.sh: $*" >&2; exit 1; }

while [ $# -gt 0 ]; do
  case "$1" in
    --build) BUILD="$2"; shift 2;;
    --dest) DEST="$2"; shift 2;;
    --vision) WITH_VISION=1; shift;;
    --no-dmtp) WITH_DMTP=0; shift;;
    *) die "unknown argument: $1";;
  esac
done

case "$BUILD" in
  Ultra)   FILES=("${ULTRA[@]}");;
  Compact) FILES=("${COMPACT[@]}");;
  *) die "--build must be Compact or Ultra";;
esac
[ "$WITH_DMTP" = 1 ] && FILES+=("${DMTP5[@]}")
[ "$WITH_VISION" = 1 ] && FILES+=("${VISION[@]}")

mkdir -p "$DEST/tokenizer" || die "cannot create $DEST - if this is $MODELS-style NVMe: sudo mkdir -p $DEST && sudo chown \$USER: $DEST"
touch "$DEST/.write-test" 2>/dev/null || die "$DEST is not writable by $USER (sudo chown $USER: $DEST)"
rm -f "$DEST/.write-test"

TOTAL_GB=0
for entry in "${FILES[@]}"; do
  set -- $entry
  SIZE_GB=$(( $2 / 1073741824 ))
  TOTAL_GB=$(( TOTAL_GB + SIZE_GB ))
  [ -f "$DEST/$1" ] && log "queued $1 ($(du -h "$DEST/$1" | cut -f1) present so far)" || log "queued $1 (${SIZE_GB} GiB)"
  unset SIZE_GB
done
log "repo $REPO_ID  dest $DEST  total ~${TOTAL_GB} GiB"

# tokenizer/ first - make_prompts.py needs it before any measurement runs
for f in tekken.json tokenizer.json chat_template.jinja tokenizer_config.json generation_config.json config.json; do
  if command -v hf >/dev/null 2>&1; then
    hf download "$REPO_ID" "tokenizer/$f" --local-dir "$DEST" >/dev/null || die "hf download tokenizer/$f failed"
  else
    curl -fL --continue-at - --retry 5 --retry-delay 5 -o "$DEST/tokenizer/$f" \
      "https://huggingface.co/$REPO_ID/resolve/main/tokenizer/$f" || die "download tokenizer/$f failed"
  fi
done
log "tokenizer/ files in place"

fetch_one() {
  # one variable per `local`: with set -u, `local dest="$DEST/$name"` on the same line as `local name=...`
  # expands $name before it exists and dies with "name: unbound variable".
  local name="$1"
  local bytes="$2"
  local sha="$3"
  local dest="$DEST/$name"
  if [ -f "$dest" ] && [ "$(stat -c%s "$dest" 2>/dev/null)" = "$bytes" ] && \
     [ "$(sha256sum "$dest" | cut -d' ' -f1)" = "$sha" ]; then
    log "$name already present and hash-verified - skipping"
    return 0
  fi
  log "downloading $name ($(( bytes / 1073741824 )) GiB) - this is the long wait; re-run to resume"
  if command -v hf >/dev/null 2>&1; then
    hf download "$REPO_ID" "$name" --local-dir "$DEST" || die "hf download $name failed (re-run to resume)"
  else
    local i
    for i in 1 2 3 4 5; do
      [ -f "$dest" ] && [ "$(stat -c%s "$dest")" = "$bytes" ] && break
      log "curl attempt $i/5 (partial file kept, resumable)"
      curl -fL --continue-at - --retry 3 --retry-delay 5 -o "$dest" \
        "https://huggingface.co/$REPO_ID/resolve/main/$name" || sleep 10
    done
  fi
  [ -f "$dest" ] || die "$name missing after retries"
  local have; have="$(stat -c%s "$dest")"
  [ "$have" = "$bytes" ] || die "$name is $have bytes, expected $bytes (incomplete download - re-run)"
  log "verifying sha256 of $name (a few minutes)"
  local got; got="$(sha256sum "$dest" | cut -d' ' -f1)"
  [ "$got" = "$sha" ] || die "$name hash mismatch: got $got expected $sha - delete the file and re-run"
  log "$name ok"
}

for entry in "${FILES[@]}"; do
  set -- $entry
  fetch_one "$1" "$2" "$3"
done

log "model ready under $DEST"
echo "next: ~/v100/baseline/docker/run_container.sh --label base --pack /data/$(basename "$DEST")/$(printf '%s' "${FILES[0]}" | cut -d' ' -f1)"
