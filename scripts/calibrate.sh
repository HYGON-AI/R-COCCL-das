#!/usr/bin/env bash
# Thin wrapper: the planner/runner is tools/calibrate/run.py.
#
#   scripts/calibrate.sh [plan.toml] [run.py options]
#
# With no argument, tools/calibrate/sweep.toml is used. Build first with
# `make calibrate`, or use `make calibrate-run SWEEP=plan.toml`.

set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
PYTHON=${PYTHON:-python3}
CALIBRATE_BUILD=${COCCL_BUILD:-$ROOT/build}
# DTK's LD_LIBRARY_PATH takes precedence over the binary's RUNPATH; prepend the
# staged runtime so calibration measures this build, not /opt/dtk/lib/librccl.
if [ -d "$CALIBRATE_BUILD/lib" ]; then
  export LD_LIBRARY_PATH="$CALIBRATE_BUILD/lib:$CALIBRATE_BUILD/plugins:${LD_LIBRARY_PATH:-}"
fi
exec "$PYTHON" "$ROOT/tools/calibrate/run.py" "$@"
