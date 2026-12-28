#!/usr/bin/env bash
# fb_decode.sh - decode A/B through the ACCEPTED harness (report §9.18).
#
# Why this exists: `ncx bench` measures decode over BENCH_GEN tokens, and at the default 128 the number is
# dominated by warm-up - the same image read 57.26 tok/s at gen=128 and 67.3 at gen=512 (§9.16 vs §9.18).
# So every arm here pins BENCH_GEN=512 and decode may be compared across images; prefill is unaffected.
#
# Arms: our patched image, an unpatched BASE image, and a repeat of the patched one as a noise floor.
# Add a stock-release arm by pointing --label at an existing strata-exp:<tag>.
#
# Runs on the box next to the model: it stops the serving container (this chat's model may be served from
# there; the container comes back on every exit path inside first_bench.sh).
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

LABELS=("b1:ours" "b0:base" "b1:ours-repeat")
# "image:arm-name" pairs; NCX_PP_STAGE=64 is the accepted pin for patched AND unpatched arms.
ENV_PIN="--env NCX_PP_STAGE=64"

for pair in "${LABELS[@]}"; do
  img="${pair%%:*}"; arm="${pair##*:}"
  safe="fb2_$(echo "$arm" | tr -cd '[:alnum:]')"
  echo "### $arm ($img) $(date +%T)"
  BENCH_IDS=4096,16384 BENCH_GEN=512 ARM="$safe" \
    ./first_bench.sh --yes --mode bench --label "$img" --skip-build $ENV_PIN
  echo "rc=$? $(date +%T)"
done

echo
echo "decode is the comparable column here (BENCH_GEN fixed at 512); expect +-1.8 % between identical arms."
echo "raw: \$ROOT/results/docker-<arm>/bench-<arm>.json   (decode_tok_s, expert_hit_rate, expert_bytes_fetched_decode_gib)"
