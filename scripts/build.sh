#!/usr/bin/env bash
# Build the prepared RCCL tree.
#
#   ./scripts/build.sh /path/to/rccl [jobs]
#
# Produces build-extend/librccl.so.1.0 and the in-tree plugins
# build-extend/coccl_plugins/lib{raw,p2p}.so. `make new` uses this script and
# then stages the artifacts into build/{lib,include,plugins,cfg}.
set -euo pipefail

RCCL=${1:-${RCCL_DIR:-}}
JOBS=${2:-${JOBS:-$(nproc)}}
if [ -z "$RCCL" ] || [ ! -d "$RCCL" ]; then
  echo "usage: $0 /path/to/prepared-rccl [jobs]" >&2
  exit 2
fi
RCCL=$(cd -- "$RCCL" && pwd)

if [ ! -d "$RCCL/src/coccl-extend" ]; then
  echo "error: $RCCL has no src/coccl-extend; run scripts/prepare.sh first" >&2
  exit 1
fi

HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd "$RCCL"
echo "==> make -j$JOBS new (in $RCCL)"
bash "$HERE/hcu-build-log.sh" make -j"$JOBS" new

echo "==> artifacts"
ls -l build-extend/librccl.so.1.0 build-extend/coccl_plugins/*.so 2>/dev/null || true
