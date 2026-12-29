#!/usr/bin/env bash
# bench.sh - the measurement harness for the Mistral 5 NemoChonk Nano V100 baseline.
#
#   NCX=~/strata-baseline/bin/base/ncx NCX_B=~/strata-baseline/bin/b0/ncx \
#     ./bench.sh --label cmp1 --pack /data/models/NemoChonk-Nano-95B
#
#   ./bench.sh --label cmp1 --pack /data/models/NemoChonk-Nano-95B --arms arms.tsv
#
# Container arms: set DOCKER_IMAGE to an image-name prefix (e.g. DOCKER_IMAGE=strata-exp:) and put the tag
# in the binary column. Each run then becomes
#   docker run --rm <DOCKER_EXTRA> <prefix><tag> <cmd...>
# with DOCKER_EXTRA defaulting to "-v /models:/data -v $ROOT:$ROOT --ulimit memlock=-1:-1 --shm-size=2g --ipc host --gpus all"
# (the second mount makes --out paths under $ROOT land on the host, so summary.py still finds them).
#
# Arms file (TSV, '#' comments, first arm is the reference):
#   name    binary                                    extra pack flags        extra env
#   base    /home/x/strata-baseline/bin/base/ncx        --peer-device 1        NCX_PP_LM=0
#   b0      /home/x/strata-baseline/bin/b0/ncx          --peer-device 1
#   b0_off  /home/x/strata-baseline/bin/b0/ncx          --peer-device 1        NCX_F16_TRUNK=0 NCX_PP_STAGE=64
#
# Per arm x round it runs: bench (prefill/decode) -> kbench (kernel class) -> gen (greedy parity) ->
# golden (round 1 only, bit-compare artifacts). Rounds interleave the arm order, like the repo's own
# dual-V100 protocol. Summary + % deltas + parity verdicts are printed at the end by summary.py.
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${STRATA_BASELINE_ROOT:-$HOME/strata-baseline}"

LABEL=""
PACK=""
ARMS=""
CORPUS="$ROOT/corpus/prompts.json"
SIZES="4096,16384,65536"
KBENCH_T="4096"
GEN=128
GREEDY=32
CTX=32768
ROUNDS=2
PEER=""
VRAM_GIB=""
RAM_GIB=""
CPU_EXPERTS=""
SKIP_GOLDEN=0
SKIP_KBENCH=0

die() { echo "bench.sh: $*" >&2; exit 1; }

while [ $# -gt 0 ]; do
  case "$1" in
    --label) LABEL="$2"; shift 2;;
    --pack)  PACK="$2"; shift 2;;
    --arms)  ARMS="$2"; shift 2;;
    --corpus) CORPUS="$2"; shift 2;;
    --sizes) SIZES="$2"; shift 2;;
    --gen)   GEN="$2"; shift 2;;
    --ctx)   CTX="$2"; shift 2;;
    --rounds) ROUNDS="$2"; shift 2;;
    --peer-device) PEER="$2"; shift 2;;
    --vram-gib) VRAM_GIB="$2"; shift 2;;
    --ram-gib) RAM_GIB="$2"; shift 2;;
    --cpu-experts) CPU_EXPERTS="$2"; shift 2;;
    --skip-golden) SKIP_GOLDEN=1; shift;;
    --skip-kbench) SKIP_KBENCH=1; shift;;
    --docker) DOCKER_IMAGE="$2"; shift 2;;
    --skip-kbench) SKIP_KBENCH=1; shift;;
    --clocks)
      echo "# published dual-V100 qualification ran locked clocks (docs/NVIDIA_V100.md)."
      echo "# run these yourself as root before benching, then re-run nvidia-smi -q -d PERFORMANCE to confirm no throttle:"
      echo "  sudo nvidia-smi -pm 1"
      echo "  sudo nvidia-smi -lgc 1020,1020      # SM clock"
      echo "  sudo nvidia-smi -lmc 877,877        # HBM2 clock"
      echo "  sudo nvidia-smi -pl 200             # power limit (W)"
      echo "# and undo afterwards: sudo nvidia-smi -rgc; sudo nvidia-smi -rmc; sudo nvidia-smi -pl <default>"
      exit 0;;
    -h|--help) sed -n '2,20p' "$0"; exit 0;;
    *) die "unknown argument: $1";;
  esac
done

[ -n "$LABEL" ] || die "--label required"
[ -n "$PACK" ] || die "--pack required (the .strata pack, or the model folder ncx loads)"

# ---------------- defaults / guards ----------------
if [ -z "$ARMS" ]; then
  [ -n "${NCX:-}" ] || die "no --arms file and NCX not set. Set NCX=<baseline ncx> (and NCX_B=<patched ncx>), or pass --arms FILE."
  ARMS="$(mktemp)"
  {
    printf 'base\t%s\t%s\t\n' "${NCX}" "${PEER:+--peer-device $PEER}"
    [ -n "${NCX_B:-}" ] && printf 'patched\t%s\t%s\t\n' "${NCX_B}" "${PEER:+--peer-device $PEER}"
  } > "$ARMS"
  echo "using generated arm table:"; sed 's/^/  /' "$ARMS"
fi
[ -f "$ARMS" ] || die "arms file not found: $ARMS"
[ -f "$CORPUS" ] || die "no prompt corpus at $CORPUS
  create it once with:
    python3 $HERE/make_prompts.py --pack $PACK --out $CORPUS${CORPUS:+ --long 16384}"

BASE_FLAGS="--model $PACK --ctx $CTX"
[ -n "$PEER" ]       && BASE_FLAGS="$BASE_FLAGS --peer-device $PEER"
[ -n "$VRAM_GIB" ]   && BASE_FLAGS="$BASE_FLAGS --vram-gib $VRAM_GIB"
[ -n "$RAM_GIB" ]    && BASE_FLAGS="$BASE_FLAGS --ram-gib $RAM_GIB"
[ -n "$CPU_EXPERTS" ] && BASE_FLAGS="$BASE_FLAGS --cpu-experts $CPU_EXPERTS"

RES="$ROOT/results/$LABEL"
rm -rf "$RES"; mkdir -p "$RES"

# `--ipc host` is not decoration: docker/run_container.sh (which produced every accepted number in the report)
# passes it, and `ncx` sets up its NVLink/P2P peer handles through shared memory. Without it a `--peer-device`
# arm silently degrades (`[ncx] peer: ... running the experts on GPU0 alone (as without --peer-device)`) and the
# patched arms then plan a different pp-pool budget, so bench.sh numbers do not line up with run_container's.
# Keep the two harnesses' container flags identical or cross-harness comparisons are meaningless.
DOCKER_EXTRA_DEFAULT="-v /models:/data -v $ROOT:$ROOT --ulimit memlock=-1:-1 --shm-size=2g --ipc host --gpus all"
DOCKER_EXTRA="${DOCKER_EXTRA:-$DOCKER_EXTRA_DEFAULT}"
read -r -a DOCKER_EXTRA_ARR <<<"$DOCKER_EXTRA"
if [ -n "${DOCKER_IMAGE:-}" ]; then
  echo "arm binaries are image tags behind prefix: $DOCKER_IMAGE"
  echo "docker run prefix: docker run --rm ${DOCKER_EXTRA[*]}"
fi

if command -v nvidia-smi >/dev/null; then
  echo "=== GPUs ==="
  nvidia-smi --query-gpu=index,name,compute_cap,memory.total,driver_version --format=csv,noheader
  if nvidia-smi --query-gpu=compute_cap --format=csv,noheader | grep -v '^7\.0$' >/dev/null; then
    echo "bench.sh: WARNING: a card here is not compute_cap 7.0 - a sm_70-only build will not run on it." >&2
  fi
  nvidia-smi -q -d PERFORMANCE | grep -E "Perf|Throttle|Clocks Event|power" | head -12 || true
else
  echo "bench.sh: no nvidia-smi on PATH; perf numbers will be recorded without clock context." >&2
fi

# ---------------- arm table ----------------
mapfile -t ARM_ROWS < <(grep -vE '^\s*(#|$)' "$ARMS")
NAMES=(); BINS=(); AFLAGS=(); AENVS=()
for row in "${ARM_ROWS[@]}"; do
  # Do NOT `IFS=$'\t' read -r n b f e <<<"$row"` bare: bash's read COLLAPSES an empty column, so a row written
  # name<TAB>image<TAB><TAB>K=V lands the env string in the FLAGS column, where ncx ignores it as an unknown
  # argument. Every "env sweep" arm then silently runs the default config - caught 2026-12-29 in results/pheat,
  # where five arms meant to differ by NCX_PP_STAGE / NCX_POOL_HEAT all logged the same 256-slot auto-grow
  # (`+ 256 staging slots (0.80 GiB), scratch region now 384 slots (192/half)`) and identical uploads.
  # Padding empties to '-' before splitting keeps columns aligned; '-' is also accepted as a literal "no value".
  IFS=$'\t' read -r n b f e <<<"$(awk -F'\t' -v OFS='\t' '{for(i=1;i<=4;i++) if($i=="") $i="-"; print $1,$2,$3,$4}' <<<"$row")"
  [ "$f" = "-" ] && f=""
  [ "$e" = "-" ] && e=""
  # A space-separated table silently collapses into the name column, leaving the binary/image tag empty
  # and handing docker a prefix with no tag ("invalid reference format") that would otherwise only show
  # up as empty artifacts plus a "clean" gate.
  [ -n "$b" ] || die "arm row '$row' has no binary/image-tag column. The arm table is TAB-separated: name<TAB>binary-or-tag<TAB>extra flags<TAB>extra env (see arms.example.tsv)"
  # KEY=VALUE sitting in the flags column IS the collapse symptom - refuse instead of measuring one config twice.
  case " $f " in *'='*) die "arm row '$row': the FLAGS column holds KEY=VALUE ('$f'). env belongs in column 4 (name<TAB>image<TAB>flags<TAB>env); write '-' for a column you leave empty.";; esac
  NAMES+=("$n"); BINS+=("$b"); AFLAGS+=("$f"); AENVS+=("$e")
done
[ "${#NAMES[@]}" -ge 1 ] || die "arm table $ARMS has no rows"

i=0
while [ "$i" -lt "${#BINS[@]}" ]; do
  img="${BINS[$i]}"
  if [ -n "${DOCKER_IMAGE:-}" ]; then
    case "$img" in */*|*:* ) ;; *) img="${DOCKER_IMAGE}${img}";; esac
    BINS[$i]="$img"
    echo "arm ${NAMES[$i]}: docker run --rm $img"
    probe_out="$(docker run --rm $DOCKER_EXTRA "$img" --version 2>&1)"; probe_rc=$?
    probe="${probe_out%%$'\n'*}"
  else
    [ -x "$img" ] || die "arm ${NAMES[$i]}: binary not executable: $img"
    echo "arm ${NAMES[$i]}: $img"
    probe_out="$("$img" --version 2>&1)"; probe_rc=$?
    probe="${probe_out%%$'\n'*}"
  fi
  echo "     -> $probe"
  [ "$probe_rc" = 0 ] || die "arm ${NAMES[$i]}: cannot run '$img' (rc=$probe_rc): $probe_out"
  i=$((i + 1))
done

snap() {  # snap <dir> <label>
  local d="$1" tag="$2"
  {
    echo "# $tag $(date -Is)"
    echo "## ncx: ${BINCMD[*]:-${NCX_BIN:-?}}"
    echo "## flags: $BASE_FLAGS ${ARM_EXTRA:-}"
    echo "## env"
    env | grep -E '^(NCX_|STRATA_|CUDA_|NVIDIA_|OMP_)' | sort || true
    echo "## nvidia-smi"
    nvidia-smi --query-gpu=index,temperature.gpu,clocks.current.sm,clocks.current.memory,power.draw,utilization.gpu --format=csv,noheader 2>/dev/null || true
    echo "## throttle"
    nvidia-smi -q -d PERFORMANCE 2>/dev/null | grep -E "Performance State|Slowdown|HW Slowdown|SW Power" | head -8 || true
  } >"$d/env-$tag.txt" 2>&1
}

run() {  # run <dir> <logname> <cmd...>
  local d="$1" log="$2"; shift 2
  ( cd "$d" && "$@" ) >"$d/$log.out" 2>"$d/$log.err"
  local rc=$?
  echo "  rc=$rc  ($log)"
  [ "$rc" = 0 ] || tail -5 "$d/$log.err" | sed 's/^/    /'
  # A refused peer split is SILENT unless NCX_PEER_STRICT=1: the engine resets the peer and re-plans on one
  # card (one_card()), which is how two of our own "peer" arms turned out to be single-card runs. Surface it.
  if grep -q 'the two cards cannot hold all experts' "$d/$log.err" 2>/dev/null; then
    echo "  !! PEER-REFUSED: fell back to a single card - this arm is NOT a peer measurement ($d/$log.err)"
    : > "$d/peer-refused"
  fi
  return $rc
}

for ((r = 1; r <= ROUNDS; r++)); do
  echo "=== round $r / $ROUNDS ==="
  # interleave: reverse the arm order on even rounds, like the repo's A->B->C->D / D->C->B->A protocol
  n="${#NAMES[@]}"
  for ((k = 0; k < n; k++)); do
    idx=$k
    [ $((r % 2)) = 0 ] && idx=$((n - 1 - k))
    name="${NAMES[$idx]}"; NCX_BIN="${BINS[$idx]}"; ARM_EXTRA="${AFLAGS[$idx]}"; ARM_ENV="${AENVS[$idx]}"
    d="$RES/$name/r$r"
    mkdir -p "$d"
    echo "--- $name (r$r) ---"
    snap "$d" pre
    env_set=(); for kv in $ARM_ENV; do env_set+=("$kv"); done

    # per-arm env: `env K=V ...` on the host, `-e K=V` for docker arms
    ENVSET=(); EARGS=()
    for kv in "${env_set[@]+"${env_set[@]}"}"; do
      ENVSET+=("$kv"); EARGS+=(-e "$kv")
    done
    # PEER_STRICT=1 turns the silent single-card fallback into a hard failure (ncx exits 6 after printing
    # "peer plan: the two cards cannot hold all experts"). Set it on arms where a real peer split is REQUIRED.
    # Arms that intentionally measure the fallback (e.g. a solo control) must leave it unset.
    [ "${PEER_STRICT:-}" = 1 ] && { ENVSET+=(NCX_PEER_STRICT=1); EARGS+=(-e NCX_PEER_STRICT=1); }
    if [ -n "${DOCKER_IMAGE:-}" ]; then
      BINCMD=(docker run --rm "${DOCKER_EXTRA_ARR[@]}" "${EARGS[@]+"${EARGS[@]}"}" "$NCX_BIN")
      ENVSET=()
    else
      BINCMD=("$NCX_BIN")
    fi

    # Confirm the per-arm env really reached the process: a dropped NCX_* variable is otherwise
    # indistinguishable from "the knob does nothing", and the arms table has already lost its whole env column
    # once (see the parser note above). Costs ~1 s per arm - the image is asked to print its own environment.
    if [ "${#env_set[@]}" -gt 0 ]; then
      if [ -n "${DOCKER_IMAGE:-}" ]; then
        docker run --rm "${DOCKER_EXTRA_ARR[@]}" "${EARGS[@]+"${EARGS[@]}"}" --entrypoint /usr/bin/env "$NCX_BIN" 2>/dev/null | grep -E '^(NCX_|STRATA_)' | sort > "$d/env-arm.txt" || true
      else
        env "${env_set[@]}" env 2>/dev/null | grep -E '^(NCX_|STRATA_)' | sort > "$d/env-arm.txt" || true
      fi
      for kv in "${env_set[@]}"; do
        grep -q "^${kv%%=*}=" "$d/env-arm.txt" || echo "  !! ARM-ENV MISSING: $kv never reached the container/binary (see $d/env-arm.txt)"
      done
    fi

    run "$d" bench env ${ENVSET[@]+"${ENVSET[@]}"} "${BINCMD[@]}" bench $BASE_FLAGS $ARM_EXTRA \
        --prompts "$CORPUS" --ids "$SIZES" --gen "$GEN" --out "$d/bench.json"
    # ncx bench also prints the JSON on stdout; keep whichever form exists
    if [ ! -s "$d/bench.json" ] && [ -s "$d/bench.out" ]; then
      grep -o '{.*}' "$d/bench.out" | tail -1 >"$d/bench.json" 2>/dev/null || true
    fi

    if [ "$SKIP_KBENCH" != 1 ]; then
      run "$d" kbench env ${ENVSET[@]+"${ENVSET[@]}"} "${BINCMD[@]}" kbench $BASE_FLAGS $ARM_EXTRA --ids "$KBENCH_T"
    fi

    run "$d" gen env ${ENVSET[@]+"${ENVSET[@]}"} "${BINCMD[@]}" gen $BASE_FLAGS $ARM_EXTRA \
        --prompts "$CORPUS" --gen "$GREEDY" || true
    cp "$d/gen.out" "$d/greedy.txt" 2>/dev/null || true

    if [ "$SKIP_GOLDEN" != 1 ] && [ "$r" = 1 ]; then
      mkdir -p "$d/golden"
      run "$d" golden env ${ENVSET[@]+"${ENVSET[@]}"} "${BINCMD[@]}" golden $BASE_FLAGS $ARM_EXTRA \
          --prompts "$CORPUS" --out "$d/golden"
      ( cd "$d/golden" && find . -type f | sort | xargs -r md5sum ) >"$d/golden.md5" 2>/dev/null || true
    fi
    snap "$d" post
  done
done

echo
python3 "$HERE/summary.py" --results "$RES" --label "$LABEL" --reference "${NAMES[0]}" || true
echo
echo "raw logs: $RES/<arm>/r<N>/{bench.json,bench.err,kbench.out,greedy.txt,golden.md5,env-*.txt}"
