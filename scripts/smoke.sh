#!/usr/bin/env bash
# End-to-end smoke run of one AllGather using the compression path.
#
#   SMOKE_BIN=/path/to/allgather ./scripts/smoke.sh 1n4r [size] [iters]
#   SMOKE_BIN=/path/to/allgather HOSTFILE=hosts ./scripts/smoke.sh 2n8r [size] [iters]
#
# SMOKE_BIN must accept the CC-Bench AllGather flags (override with SMOKE_ARGS):
#   -d float -L <size> -i <iters> -w 1 -v -t 1e-3 -e relative_err,mae -c -o <csv>
#
# Environment:
#   RCCL_DIR   prepared RCCL tree (default: ../rccl next to this repository)
#   MPIRUN     MPI launcher (default: mpirun)
#   HOSTFILE   host file for multi-node runs (default: ./hostfile)
#   SMOKE_CFG  override the configuration file
set -u

HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(dirname "$HERE")
RCCL=${RCCL_DIR:-$ROOT/../rccl}
MPIRUN=${MPIRUN:-mpirun}
TOPO=${1:-1n4r}
SIZE=${2:-67108864}
ITERS=${3:-5}

: "${SMOKE_BIN:?set SMOKE_BIN to an AllGather benchmark binary}"
if [ ! -x "$SMOKE_BIN" ]; then echo "error: $SMOKE_BIN is not executable" >&2; exit 2; fi

case "$TOPO" in
  1n4r) NP=4; HOST_ARGS=(); DEFAULT_CFG=$ROOT/configs/1n4r-smoke.toml ;;
  2n8r) NP=8; HOSTFILE=${HOSTFILE:-$ROOT/hostfile}
        [ -f "$HOSTFILE" ] || { echo "error: no hostfile at $HOSTFILE (set HOSTFILE)" >&2; exit 2; }
        HOST_ARGS=(--hostfile "$HOSTFILE"); DEFAULT_CFG=$ROOT/configs/2n8r-lossless-forced.toml ;;
  *) echo "bad topology: $TOPO (use 1n4r or 2n8r)" >&2; exit 2 ;;
esac

export LD_LIBRARY_PATH="$RCCL/build-extend:$RCCL/build-extend/coccl_plugins:${LD_LIBRARY_PATH:-}"
export COCCL_ENABLE=${COCCL_ENABLE:-1}
export COCCL_BUFFER_BACKEND=${COCCL_BUFFER_BACKEND:-legacy}
export COCCL_CONFIG_FILE=${SMOKE_CFG:-$DEFAULT_CFG}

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
    echo "       install them into $libdir (codecs: coccl-codecs-dcu), or set" >&2
    echo "       SMOKE_CFG=$ROOT/configs/1n4r-native.toml for a native-only smoke" >&2
    exit 2
  fi
fi
export COCCL_STAGE_GPU_TIME=${COCCL_STAGE_GPU_TIME:-1}
export NCCL_DEBUG=${NCCL_DEBUG:-WARN}
# Must be identical on every node.
export NCCL_NCHANNELS_PER_PEER=${NCCL_NCHANNELS_PER_PEER:-8}

OUT=${SMOKE_OUT:-$ROOT/results}
mkdir -p "$OUT"
LOG=$OUT/smoke_allgather_${TOPO}.log
CSV=$OUT/smoke_allgather_${TOPO}.csv
SMOKE_ARGS=${SMOKE_ARGS:--d float -L "$SIZE" -i "$ITERS" -w 1 -v -t 1e-3 -e relative_err,mae -c -o "$CSV"}

echo "==> $MPIRUN -np $NP $TOPO  ($SIZE bytes, $ITERS iters)"
echo "    config: $COCCL_CONFIG_FILE"
timeout -s KILL ${SMOKE_TIMEOUT:-300} "$MPIRUN" --allow-run-as-root -np "$NP" \
  --bind-to none "${HOST_ARGS[@]}" \
  ${MPI_RSH_AGENT:+--mca plm_rsh_agent "$MPI_RSH_AGENT"} \
  -x LD_LIBRARY_PATH -x COCCL_ENABLE -x COCCL_BUFFER_BACKEND \
  -x COCCL_CONFIG_FILE -x COCCL_STAGE_GPU_TIME -x NCCL_DEBUG \
  -x NCCL_NCHANNELS_PER_PEER \
  "$SMOKE_BIN" $SMOKE_ARGS >"$LOG" 2>&1
rc=$?

echo "rc=$rc log=$LOG"
grep -E "Correct:|RESULT|relative_err:|mae:|Size:" "$LOG" | tail -8
echo "native fallback WARNs: $(grep -c "COCCL native fallback" "$LOG")"
if [ "$rc" = 0 ] && grep -qE "Correct: *YES|correct=yes" "$LOG"; then
  echo "COCCL_SMOKE: PASS"
else
  echo "COCCL_SMOKE: FAIL"
  exit 1
fi
