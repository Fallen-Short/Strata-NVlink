#!/bin/sh
# strata-exp entrypoint - thin dispatcher over the ncx / strata-nemochonk binaries.
#
#   docker run --rm strata-exp:base --version
#   docker run --rm strata-exp:base nc_unit_test
#   docker run --rm strata-exp:base bench --model /data/packs/Nano-95B.strata --ctx 32768 --peer-device 1 \
#                --prompts /data/corpus/prompts.json --ids 4096,16384 --gen 128 --out /data/corpus/b.json
#   docker run -e PACK=/data/packs/Nano-95B.strata -e CTX=32768 -e PEER_DEVICE=1 strata-exp:base   # = serve
#
# Any known ncx command (serve|bench|golden|gen|kbench|info|...) or any argument starting with "--" is
# exec'd verbatim, so the image doubles as a measurement runner with no env at all.
# With no command and PACK set, it starts a serve process from the environment. ncx has NO HTTP server (it
# speaks the Strata serve line protocol on stdin/stdout); for an HTTP endpoint use
# ENGINE=strata-nemochonk + PORT=8081, which serves OpenAI /v1/chat/completions.
set -eu

EXP="${STRATA_EXP_HOME:-/opt/strata-exp}"
ENGINE="${ENGINE:-ncx}"
BIN="$EXP/$ENGINE"
[ -x "$BIN" ] || { echo "strata-exp: ENGINE=$ENGINE is not executable ($BIN)" >&2; exit 2; }

usage() {
  awk 'NR==1 {next} /^#/ {sub(/^# ?/, ""); print; next} !/^$/ {exit}' "$0"
  echo
  echo "installed: $(ls -1 "$EXP" | tr '\n' ' ')"
  cat "$EXP/BUILD.json" 2>/dev/null || true
}

if [ $# -gt 0 ]; then
  if [ "$1" = "nc_unit_test" ]; then
    shift
    exec "$EXP/nc_unit_test" "$@"
  fi
  case "$1" in
    --version|-v|--help|-h|serve|bench|golden|gen|kbench|tkbench|info|ident|plan|longctx|spec|run|image|tprof|dumptaps|gbench|pptest|vmmtest)
      exec "$BIN" "$@" ;;
    --*)  exec "$BIN" "$@" ;;
    *)    echo "strata-exp: unknown command '$1'." >&2; usage >&2; exit 2 ;;
  esac
fi

# no arguments: env-driven start
if [ -z "${PACK:-}" ]; then
  echo "strata-exp: no command given and PACK is unset." >&2
  usage >&2
  exit 2
fi

if [ "$ENGINE" = "strata-nemochonk" ]; then
  set -- --model "$PACK" --ctx "${CTX:-32768}"
  if   [ -n "${GPUS:-}" ];        then set -- "$@" --gpus "$GPUS"; fi
  if   [ -n "${PEER_DEVICE:-}" ]; then set -- "$@" --peer-device "$PEER_DEVICE"; fi
  if   [ -n "${PEER_DIRECT:-}" ]; then set -- "$@" --peer-direct "$PEER_DIRECT"; fi
  if   [ -n "${MTP_DIR:-}" ];     then set -- "$@" --mtp-dir "$MTP_DIR"; fi
  if   [ -n "${MTP_DEPTH:-}" ];   then set -- "$@" --mtp-depth "$MTP_DEPTH"; fi
  if   [ -n "${PORT:-}" ];        then set -- "$@" --port "$PORT" --host "${HOST:-0.0.0.0}"; fi
  if   [ -n "${EXTRA_ARGS:-}" ];  then set -- "$@" $EXTRA_ARGS; fi
else
  set -- serve --model "$PACK" --ctx "${CTX:-32768}"
  if   [ -n "${TMAX:-}" ];        then set -- "$@" --tmax "$TMAX"; fi
  if   [ -n "${KV:-}" ];          then set -- "$@" --kv "$KV"; fi
  if   [ -n "${PEER_DEVICE:-}" ]; then set -- "$@" --peer-device "$PEER_DEVICE"; fi
  if   [ -n "${PEER_AUTO:-}" ];   then set -- "$@" --peer-auto "$PEER_AUTO"; fi
  if   [ -n "${VRAM_GIB:-}" ];    then set -- "$@" --vram-gib "$VRAM_GIB"; fi
  if   [ -n "${VRAM_GIB1:-}" ];   then set -- "$@" --vram-gib1 "$VRAM_GIB1"; fi
  if   [ -n "${RAM_GIB:-}" ];     then set -- "$@" --ram-gib "$RAM_GIB"; fi
  if   [ -n "${CPU_EXPERTS:-}" ]; then set -- "$@" --cpu-experts "$CPU_EXPERTS"; fi
  if   [ -n "${PREFIX_CACHE:-}" ]; then set -- "$@" --prefix-cache "$PREFIX_CACHE"; fi
  if   [ -n "${VISION:-}" ];      then set -- "$@" --vision "$VISION"; fi
  if   [ -n "${VISION_MODE:-}" ]; then set -- "$@" --vision-mode "$VISION_MODE"; fi
  if   [ -n "${DMTP5:-}" ];       then set -- "$@" --dmtp5 "$DMTP5"; fi
  if   [ -n "${EXTRA_ARGS:-}" ];  then set -- "$@" $EXTRA_ARGS; fi
fi

echo "strata-exp: exec $BIN $*" >&2
exec "$BIN" "$@"
