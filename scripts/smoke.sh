#!/usr/bin/env bash
# End-to-end smoke run: one AllGather through the staged runtime using the
# built-in standard rccl-tests binary (build/tests/all_gather_perf).
#
#   ./scripts/smoke.sh [1n4r|2n8r] [size-bytes] [iters]
#   HOSTFILE=hosts ./scripts/smoke.sh 2n8r
#
# Environment:
#   COCCL_BUILD  staged build directory (default: <repo>/build)
#   SMOKE_CFG    override the configuration file
#   SMOKE_BIN    override the test binary (default: build/tests/all_gather_perf)
#   SMOKE_ARGS   override the arguments passed to SMOKE_BIN
#   MPIRUN       MPI launcher (default: mpirun)
#   HOSTFILE     host file for 2n8r (default: <repo>/hostfile)
set -u

HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(dirname "$HERE")
BUILD=${COCCL_BUILD:-${BUILD_DIR:-$ROOT/build}}
BUILD=$(cd -- "$BUILD" 2>/dev/null && pwd) || {
  echo "error: build directory $BUILD not found; run 'make new' first" >&2; exit 2; }
if [ -n "${MPI_HOME:-}" ] && [ -x "$MPI_HOME/bin/mpirun" ]; then
  MPIRUN=${MPIRUN:-$MPI_HOME/bin/mpirun}
fi
MPIRUN=${MPIRUN:-mpirun}
TOPO=${1:-${TOPO:-1n4r}}
SIZE=${2:-${SIZE:-67108864}}
ITERS=${3:-${ITERS:-5}}

BIN=${SMOKE_BIN:-$BUILD/tests/all_gather_perf}
if [ ! -x "$BIN" ]; then
  echo "error: $BIN is not executable; run 'make tests' (or make smoke) first" >&2
  exit 2
fi

case "$TOPO" in
  1n4r) NP=4; HOST_ARGS=(); DEFAULT_CFG=$BUILD/cfg/1n4r-smoke.toml ;;
  2n8r) NP=8; HOSTFILE=${HOSTFILE:-$ROOT/hostfile}
        [ -f "$HOSTFILE" ] || { echo "error: no hostfile at $HOSTFILE (set HOSTFILE)" >&2; exit 2; }
        HOST_ARGS=(--hostfile "$HOSTFILE"); DEFAULT_CFG=$BUILD/cfg/2n8r-lossless-forced.toml ;;
  *) echo "bad topology: $TOPO (use 1n4r or 2n8r)" >&2; exit 2 ;;
esac

export LD_LIBRARY_PATH="$BUILD/lib:$BUILD/plugins:${LD_LIBRARY_PATH:-}"
export COCCL_ENABLE=${COCCL_ENABLE:-1}
export COCCL_BUFFER_BACKEND=${COCCL_BUFFER_BACKEND:-legacy}
export COCCL_CONFIG_FILE=${SMOKE_CFG:-$DEFAULT_CFG}

[ -f "$COCCL_CONFIG_FILE" ] || { echo "error: config not found: $COCCL_CONFIG_FILE" >&2; exit 2; }

# Preflight: a config that lists compressors needs the matching libs in its
# library_path. Fail fast with an actionable message instead of letting plugin
# load errors abort ncclCommInitRank.
if ! grep -qE '^[[:space:]]*compressors[[:space:]]*=[[:space:]]*\[[[:space:]]*\]' "$COCCL_CONFIG_FILE" 2>/dev/null; then
  cfgdir=$(cd -- "$(dirname -- "$COCCL_CONFIG_FILE")" && pwd)
  librel=$(sed -n 's/^[[:space:]]*library_path[[:space:]]*=[[:space:]]*"\(.*\)".*/\1/p' "$COCCL_CONFIG_FILE" | head -1)
  libdir=${librel:-.}
  case $libdir in /*) ;; *) libdir="$cfgdir/$libdir" ;; esac
  missing=
  for name in $(sed -n 's/.*compressors[[:space:]]*=[[:space:]]*\[\(.*\)\].*/\1/p' "$COCCL_CONFIG_FILE" | tr ',' ' ' | tr -d '"'); do
    [ -e "$libdir/lib$name.so" ] || missing="$missing lib$name.so"
  done
  if [ -n "$missing" ]; then
    echo "error: $COCCL_CONFIG_FILE needs plugins:$missing" >&2
    echo "       install them into $libdir (CODECS_DIR: coccl-codecs-dcu), or use" >&2
    echo "       SMOKE_CFG=$BUILD/cfg/1n4r-native.toml for a native-only smoke" >&2
    exit 2
  fi
fi
export COCCL_STAGE_GPU_TIME=${COCCL_STAGE_GPU_TIME:-1}
export NCCL_DEBUG=${NCCL_DEBUG:-WARN}
# Must be identical on every node.
export NCCL_NCHANNELS_PER_PEER=${NCCL_NCHANNELS_PER_PEER:-8}
export HSA_FORCE_FINE_GRAIN_PCIE=${HSA_FORCE_FINE_GRAIN_PCIE:-1}

OUT=${SMOKE_OUT:-$ROOT/results}
mkdir -p "$OUT"
LOG=$OUT/smoke_allgather_${TOPO}.log

if [ -n "${SMOKE_ARGS:-}" ]; then
  # Preserve the historical word-splitting behaviour for custom flags.
  # shellcheck disable=SC2206
  ARGS=($SMOKE_ARGS)
else
  # Standard rccl-tests flags: single size, correctness check on.
  ARGS=(-b "$SIZE" -e "$SIZE" -i 1 -n "$ITERS" -w 1 -c 1 -d float -g 1 -t 1)
fi

echo "==> $MPIRUN -np $NP $TOPO  ($SIZE bytes, $ITERS iters)"
echo "    binary: $BIN"
echo "    config: $COCCL_CONFIG_FILE"
timeout -s KILL ${SMOKE_TIMEOUT:-300} "$MPIRUN" --allow-run-as-root -np "$NP" \
  --bind-to none "${HOST_ARGS[@]}" \
  ${MPI_RSH_AGENT:+--mca plm_rsh_agent "$MPI_RSH_AGENT"} \
  -x LD_LIBRARY_PATH -x COCCL_ENABLE -x COCCL_BUFFER_BACKEND \
  -x COCCL_CONFIG_FILE -x COCCL_STAGE_GPU_TIME -x NCCL_DEBUG \
  -x NCCL_NCHANNELS_PER_PEER -x HSA_FORCE_FINE_GRAIN_PCIE \
  "$BIN" "${ARGS[@]}" >"$LOG" 2>&1
rc=$?

echo "rc=$rc log=$LOG"
grep -E "Out of bounds values|Avg bus bandwidth|Correct:|RESULT|relative_err:|mae:|Size:" "$LOG" | tail -8
echo "native fallback WARNs: $(grep -c "COCCL native fallback" "$LOG")"
if [ "$rc" = 0 ] && grep -qE "Out of bounds values *: *0 +OK|Correct: *YES|correct=yes" "$LOG"; then
  echo "COCCL_SMOKE: PASS"
else
  echo "COCCL_SMOKE: FAIL"
  exit 1
fi
