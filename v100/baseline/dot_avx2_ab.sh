#!/usr/bin/env bash
# dot_avx2_ab.sh - CPU-side A/B of PR #11236's AVX2 dot slice (IQ2_XS / IQ2_XXS / IQ1_S / IQ1_M x Q8_K).
#
# Why this is cheap: the kernels live in one translation unit (engine/src/quant/x86/dot_avx2.cpp), the engine
# reaches them through the CPU expert-pool path (engine/include/strata/kernels/cpu/pool_quant.hpp:55 ->
# sq::checked_dot_kernel), and Batch 0-3 never touch that file - so this measures on the host CPU with no GPU,
# no docker build, and no serving-container outage. Control = the unpatched tree (plain kernels only), subject =
# the tree with v100/patches/pr11236-dotavx2-only.patch, where plain and _opt live side by side in one binary.
#
# Protocol mirrors engine/tests/clean_p2/run_dot_bench.sh: one core via taskset, old/new interleaved and
# order-alternated per pair, median over pairs, -ffp-contract=off.
#
# usage: ~/v100/baseline/dot_avx2_ab.sh          # ~2 min
# env:   STRATA (upstream clone, default ~/Strata)  BASE_REF (default b931c3063)  SLICE  WORK  CPU
#        PAIRS=7  NB=8  NT=8  CHECK_ROWS=200000  REPS=7  ITERS=2000
# Read:  the last table. `opt/plain` is the speedup the engine gets for that quant once the table entry is
# upgraded; `ulp_bad` must be 0 or the PR's 0-ULP claim is false here.
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STRATA="${STRATA:-$HOME/Strata}"
BASE_REF="${BASE_REF:-b931c3063}"
SLICE="${SLICE:-$HERE/../patches/pr11236-dotavx2-only.patch}"
WORK="${WORK:-$HOME/dotab}"
CPU="${CPU:-$(( $(nproc) > 3 ? $(nproc) - 3 : 0 ))}"
PAIRS="${PAIRS:-7}"
NB="${NB:-8}"; NT="${NT:-8}"; CHECK_ROWS="${CHECK_ROWS:-200000}"; REPS="${REPS:-7}"; ITERS="${ITERS:-2000}"
FLAGS="-std=c++20 -O2 -ffp-contract=off"   # arch flags are per-file below; the source tiers #error if mixed

die() { echo "dot_avx2_ab: $*" >&2; exit 1; }

[ -d "$STRATA/.git" ] || die "no git clone at $STRATA (set STRATA=)"
[ -f "$SLICE" ] || die "slice patch not found: $SLICE"
command -v taskset >/dev/null || die "taskset missing (util-linux)"
mkdir -p "$WORK"

prep() {  # prep <variant>  -> prints source tree path
  local v="$1" src="$WORK/src-$1"
  rm -rf "$src"
  git -C "$STRATA" worktree prune
  git -C "$STRATA" worktree add -q --detach "$src" "$BASE_REF" \
    || die "could not make a worktree of $STRATA at $BASE_REF (does that commit exist there?)"
  if [ "$v" = new ]; then
    git -C "$src" apply "$SLICE" || die "slice does not apply at $BASE_REF"
    [ "$(git -C "$src" diff --name-only)" = "engine/src/quant/x86/dot_avx2.cpp" ] \
      || die "slice touched more than dot_avx2.cpp: $(git -C "$src" diff --name-only | tr '\n' ' ')"
  fi
  echo "$src"
}

echo "building (old = plain-only control at $BASE_REF, new = + #11236 dot slice) ..."
SRC_OLD="$(prep old)" || exit 1
SRC_NEW="$(prep new)" || exit 1

# dot_avx2.cpp is not self-sufficient (it calls strata::quant::caps(), and quant/*.cpp pulls in sk_dispatch
# which needs the x86 SK kernels), so compile the CPU quant layer. Per-file ISA flags mirror the project's
# own build: the *avx512* translation units get -mavx512* (they must still COMPILE here, an i9-7980XE just
# never executes them), everything else the base AVX2 flags. Objects, then one link.
build() {  # build <variant> <extra flags>
  local v="$1"
  local extra="${2:-}"
  local src="$WORK/src-$v"
  local obj="$WORK/obj-$v"
  rm -rf "$obj"; mkdir -p "$obj"
  local f o x jobs=0 rc=0
  while IFS= read -r f; do
    x=""
    case "$f" in
      *avx512*) x="-mavx512f -mavx512bw -mavx512vl -mavx512dq -mavx512vnni -mbmi2 -mfma -mf16c";;
      *avx2*)   x="-mavx2 -mfma -mbmi2 -mf16c";;
      *avx.cpp) x="-mavx";;          # the AVX-only tier #errors if it sees AVX2/FMA/F16C
      *) ;;
    esac
    o="$obj/$(echo "${f#$src/}" | tr '/.' '__').o"
    ( g++ $FLAGS $extra $x -I"$src/engine/include" -I"$src/engine/src/quant" -c "$f" -o "$o" >"$o.log" 2>&1 ) &
    jobs=$((jobs + 1))
    if [ "$jobs" -ge 12 ]; then wait -n 2>/dev/null || wait; jobs=$((jobs - 1)); fi
  done < <(ls "$src"/engine/src/quant/*.cpp "$src"/engine/src/quant/x86/*.cpp | grep -v '/sk_dispatch\.cpp$')
  # sk_codecs.cpp and sk_dispatch.cpp define the same strata::quant::sk:: symbols (the project's CMake picks
  # one or the other); keeping sk_codecs.cpp is what satisfies the refs from the other tiers.
  wait || rc=1
  g++ $FLAGS $extra -mavx2 -mfma -mbmi2 -mf16c -I"$src/engine/include" -I"$src/engine/src/quant" "$HERE/dot_avx2_ab.cpp" \
      "$obj"/*.o -o "$WORK/dotab_$v" 2>"$WORK/link-$v.log" || rc=1
  if [ "$rc" != 0 ]; then
    echo "dot_avx2_ab: $v build failed" >&2
    grep -hE 'error|undefined reference' "$obj"/*.log "$WORK/link-$v.log" 2>/dev/null | head -6 >&2
    git -C "$STRATA" worktree remove -f "$src" 2>/dev/null
    return 1
  fi
}
build old -DDOTAB_PLAIN_ONLY || exit 1
build new || { git -C "$STRATA" worktree remove -f "$SRC_OLD" 2>/dev/null; exit 1; }

rm -f "$WORK/old.txt" "$WORK/new.txt"
echo "running $PAIRS interleaved pairs on core $CPU ..."
for i in $(seq 1 "$PAIRS"); do
  if [ $((i % 2)) = 1 ]; then
    taskset -c "$CPU" "$WORK/dotab_old" "$NB" "$NT" 1 "$REPS" "$ITERS" >>"$WORK/old.txt"
    taskset -c "$CPU" "$WORK/dotab_new" "$NB" "$NT" 1 "$REPS" "$ITERS" >>"$WORK/new.txt"
  else
    taskset -c "$CPU" "$WORK/dotab_new" "$NB" "$NT" 1 "$REPS" "$ITERS" >>"$WORK/new.txt"
    taskset -c "$CPU" "$WORK/dotab_old" "$NB" "$NT" 1 "$REPS" "$ITERS" >>"$WORK/old.txt"
  fi
done

# one full pass with the 0-ULP checks (slower, so single run)
echo "0-ULP pass (check_rows=$CHECK_ROWS) ..."
taskset -c "$CPU" "$WORK/dotab_new" "$NB" "$NT" "$CHECK_ROWS" 1 1 >"$WORK/ulp.txt"

python3 - "$WORK" <<'PY'
import re, statistics, sys, os
work = sys.argv[1]
pat = re.compile(r"^(\S+)\s+nb=\d+\s+n=\d+\s+(.*)$")
def load(path, keys):
    out = {}
    for line in open(path):
        m = pat.match(line.strip())
        if not m:
            continue
        vals = {}
        for tok in m.group(2).split():
            if "=" in tok:
                k, v = tok.split("=", 1)
                try: vals[k] = float(v)
                except ValueError: pass
        for k in keys:
            if k in vals:
                out.setdefault(m.group(1), {}).setdefault(k, []).append(vals[k])
    return {t: {k: statistics.median(v) for k, v in d.items()} for t, d in out.items()}

old = load(os.path.join(work, "old.txt"), ["plain"])
new = load(os.path.join(work, "new.txt"), ["plain", "opt", "x4perrow", "mtperrow"])
ulp = load(os.path.join(work, "ulp.txt"), ["ulp_bad_opt", "ulp_bad_x4", "ulp_bad_mt", "nan_only_opt", "nan_only_x4", "nan_only_mt"])

print(f"\n{'type':8} {'plain old':>10} {'plain new':>10} {'drift':>7} {'opt new':>9} {'opt speedup':>12} {'x4 speedup':>11} {'mt speedup':>11}   ulp_bad / nan_only (opt,x4,mt)")
for t in new:
    p_old = old.get(t, {}).get("plain"); p_new = new[t]["plain"]; opt = new[t]["opt"]
    x4 = new[t]["x4perrow"]; mt = new[t]["mtperrow"]
    u = ulp.get(t, {})
    drift = "-" if not p_old else f"{p_new/p_old:6.2f}x"
    print(f"{t:8} {p_old if p_old else 0:>10.1f} {p_new:10.1f} {drift:>7} {opt:9.1f} {p_new/opt:11.2f}x {p_new/x4:10.2f}x {p_new/mt:10.2f}x   "
          f"({int(u.get('ulp_bad_opt',-1))},{int(u.get('ulp_bad_x4',-1))},{int(u.get('ulp_bad_mt',-1))}) / "
          f"({int(u.get('nan_only_opt',-1))},{int(u.get('nan_only_x4',-1))},{int(u.get('nan_only_mt',-1))})")
print("\nns per call (per row for x4/mt); speedup > 1 means the upgraded table entry is faster for the CPU expert path.")
print("'drift' is plain-new / plain-old: near 1.00 means the patch left the control kernels alone. ulp_bad counts")
print("finite-result mismatches against the plain oracle; nan_only counts inputs where exactly one side blew up.")
PY

git -C "$STRATA" worktree remove -f "$WORK/src-old" 2>/dev/null
git -C "$STRATA" worktree remove -f "$WORK/src-new" 2>/dev/null
echo "raw: $WORK/{old.txt,new.txt,ulp.txt}"
