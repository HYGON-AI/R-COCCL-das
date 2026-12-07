#!/usr/bin/env bash
# Assemble a runnable deployment directory from a built tree.
#
#   ./scripts/package.sh /path/to/prepared-rccl /opt/coccl \
#       [extra-plugin.so ...]
#
# Layout:
#   <out>/lib/librccl.so*      patched RCCL
#   <out>/plugins/*.so         in-tree + external codecs
#   <out>/cfg/*.toml           reference configurations (library_path=../plugins)
#   <out>/check.sh             deploy-time self check
#   <out>/env.sh               environment helper
#   <out>/LICENSE, NOTICE
set -euo pipefail

HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(dirname "$HERE")
RCCL=${1:-}
OUT=${2:-}
shift 2 2>/dev/null || true
EXTRA=("$@")

if [ -z "$RCCL" ] || [ -z "$OUT" ]; then
  echo "usage: $0 /path/to/prepared-rccl /path/to/output [extra-plugin.so ...]" >&2
  exit 2
fi
RCCL=$(cd -- "$RCCL" && pwd)
LIB=$RCCL/build-extend/librccl.so.1.0
PLUGDIR=$RCCL/build-extend/coccl_plugins
[ -f "$LIB" ] || { echo "error: $LIB not found; build the tree first" >&2; exit 1; }

mkdir -p "$OUT"/{lib,plugins,cfg}
cp -a "$LIB" "$OUT/lib/"
ln -sf librccl.so.1.0 "$OUT/lib/librccl.so.1"
ln -sf librccl.so.1.0 "$OUT/lib/librccl.so"
cp -a "$PLUGDIR"/*.so "$OUT/plugins/" 2>/dev/null || true
for p in "${EXTRA[@]}"; do
  [ -f "$p" ] || { echo "error: $p not found" >&2; exit 1; }
  cp -a "$p" "$OUT/plugins/"
done
cp -a "$ROOT"/configs/*.toml "$OUT/cfg/"
cp -a "$HERE/check.sh" "$OUT/check.sh"
cp -a "$ROOT/examples/env.sh" "$OUT/env.sh"
cp -a "$ROOT/LICENSE" "$ROOT/NOTICE" "$OUT/"

echo "==> packaged $OUT"
find "$OUT" -maxdepth 2 -type f -o -type l | sort
