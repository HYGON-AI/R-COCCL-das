#!/bin/bash
# Template Slurm job: one AllGather with compression on 2 nodes x 4 DCU.
# Adjust --partition/--gres for your cluster and set COCCL_ROOT before
# submitting:
#   COCCL_ROOT=/opt/coccl SMOKE_BIN=/path/to/allgather sbatch slurm-smoke.sbatch
#SBATCH --job-name=coccl-smoke
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=4
#SBATCH --gres=dcu:4
#SBATCH --time=00:10:00

set -euo pipefail
: "${COCCL_ROOT:?set COCCL_ROOT to the packaged bundle}"
: "${SMOKE_BIN:?set SMOKE_BIN to a CC-Bench-compatible AllGather binary}"

source "$COCCL_ROOT/env.sh"
export COCCL_CONFIG_FILE=${COCCL_CONFIG_FILE:-$COCCL_ROOT/cfg/2n8r-lossless-forced.toml}

srun --mpi=pmix -n 8 --ntasks-per-node=4 --bind-to none \
  "$SMOKE_BIN" -d float -L 67108864 -i 5 -w 1 -v -t 1e-3 \
  -e relative_err,mae -c -o "$COCCL_ROOT/results/slurm-smoke.csv"
