#!/bin/bash
# Template Slurm job: one AllGather with compression on 2 nodes x 4 DCU.
# Adjust --partition/--gres for your cluster. Build first with `make new` and
# `make tests`, then:
#   COCCL_ROOT=/path/to/build \
#   ALL_GATHER_PERF=/path/to/build/tests/all_gather_perf \
#   sbatch examples/slurm-smoke.sbatch
#SBATCH --job-name=coccl-smoke
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=4
#SBATCH --gres=dcu:4
#SBATCH --time=00:10:00

set -euo pipefail
: "${COCCL_ROOT:?set COCCL_ROOT to build/ or a packaged bundle}"
: "${ALL_GATHER_PERF:?set ALL_GATHER_PERF to the built tests/all_gather_perf}"

source "$COCCL_ROOT/env.sh"
export COCCL_CONFIG_FILE=${COCCL_CONFIG_FILE:-$COCCL_ROOT/cfg/2n8r-lossless-forced.toml}
mkdir -p "$COCCL_ROOT/results"

srun --mpi=pmix -n 8 --ntasks-per-node=4 --bind-to none \
  "$ALL_GATHER_PERF" -b 67108864 -e 67108864 -i 1 -n 5 -w 1 -c 1 \
  -d float -g 1 -t 1
