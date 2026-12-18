#!/usr/bin/env bash
# Assemble a runnable deployment directory from the staged build.
#
#   ./scripts/package.sh [build-dir] /opt/coccl [extra-plugin.so ...]
#
# Layout:
#   <out>/lib/librccl.so*      patched RCCL
#   <out>/plugins/*.so         in-tree + codec plugins
#   <out>/cfg/*.toml           reference configs (library_path=../plugins)
#   <out>/check.sh             deploy-time self check
#   <out>/env.sh               environment helper
#   <out>/LICENSE, LICENSE.txt, NOTICE, THIRD_PARTY_NOTICES.md, licenses/tomlplusplus.txt
# External plugin licenses and notices must be supplied by the distributor.
set -euo pipefail

HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(dirname "$HERE")
BUILD=${1:-}
OUT=${2:-}
shift 2 2>/dev/null || true
EXTRA=("$@")

if [ -z "$BUILD" ] || [ -z "$OUT" ]; then
  echo "usage: $0 /path/to/build /path/to/output [extra-plugin.so ...]" >&2
  exit 2
fi
BUILD=$(cd -- "$BUILD" 2>/dev/null && pwd) || { echo "error: no build dir $1" >&2; exit 2; }
LIB=$BUILD/lib/librccl.so.1.0
PLUGDIR=$BUILD/plugins
CFGDIR=$BUILD/cfg
[ -f "$LIB" ] || { echo "error: $LIB not found; run 'make new' first" >&2; exit 1; }
[ -d "$PLUGDIR" ] || { echo "error: $PLUGDIR not found" >&2; exit 1; }

mkdir -p "$OUT"/{lib,plugins,cfg,licenses}
cp -a "$BUILD/lib"/librccl.so* "$OUT/lib/"
cp -a "$PLUGDIR"/*.so "$OUT/plugins/" 2>/dev/null || true
for p in "${EXTRA[@]}"; do
  [ -f "$p" ] || { echo "error: $p not found" >&2; exit 1; }
  cp -a "$p" "$OUT/plugins/"
done
cp -a "$CFGDIR"/*.toml "$OUT/cfg/"
cp -a "$HERE/check.sh" "$OUT/check.sh"
cp -a "$ROOT/examples/env.sh" "$OUT/env.sh"
cp -a "$ROOT/LICENSE" "$ROOT/LICENSE.txt" "$ROOT/NOTICE" "$ROOT/THIRD_PARTY_NOTICES.md" "$OUT/"
cp -a "$ROOT/src/coccl-extend/core/config/third_party/tomlplusplus/LICENSE" \
  "$OUT/licenses/tomlplusplus.txt"

echo "==> packaged $OUT"
find "$OUT" -maxdepth 2 \( -type f -o -type l \) | sort
