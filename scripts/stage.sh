#!/usr/bin/env bash
# Stage the freshly built RCCL runtime into the repository's build/ directory.
#
#   ./scripts/stage.sh /path/to/prepared-rccl [/path/to/build]
#
# Layout produced:
#   <build>/lib/       librccl.so.1.0 and symlinks
#   <build>/include/   generated nccl.h / rccl.h / rccl/rccl.h
#   <build>/plugins/   in-tree libraw.so / libp2p.so
#   <build>/cfg/       reference configs (library_path = "../plugins")
#   <build>/env.sh     environment helper for this build
set -euo pipefail

HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(dirname "$HERE")
RCCL=${1:-${RCCL_SRC:-}}
BUILD=${2:-${BUILD_DIR:-$ROOT/build}}
if [ -z "$RCCL" ] || [ ! -d "$RCCL" ]; then
  echo "usage: $0 /path/to/prepared-rccl [/path/to/build]" >&2
  exit 2
fi
RCCL=$(cd -- "$RCCL" && pwd)
SRC=$RCCL/build-extend
LIB=$SRC/librccl.so.1.0
[ -f "$LIB" ] || { echo "error: $LIB not found; build RCCL first" >&2; exit 1; }
mkdir -p "$BUILD/lib" "$BUILD/include" "$BUILD/plugins" "$BUILD/cfg"

cp -a "$LIB" "$BUILD/lib/"
ln -sf librccl.so.1.0 "$BUILD/lib/librccl.so.1"
ln -sf librccl.so.1.0 "$BUILD/lib/librccl.so"
rm -rf "$BUILD/include"/*
cp -a "$SRC/include/." "$BUILD/include/"
cp -a "$SRC/coccl_plugins/"*.so "$BUILD/plugins/" 2>/dev/null || true

# Reference configs only; skip machine-generated configs/calibrated-*.toml.
rm -f "$BUILD/cfg/"*.toml
for f in "$ROOT"/configs/*.toml; do
  [ -f "$f" ] || continue
  case $(basename "$f") in calibrated-*) continue ;; esac
  cp -a "$f" "$BUILD/cfg/"
done
cp -a "$ROOT/examples/env.sh" "$BUILD/env.sh"
