#!/usr/bin/env bash
# Build the external codec plugins (coccl-codecs-dcu) against this runtime's
# headers and copy them into the build's plugin directory.
#
#   ./scripts/build-codecs.sh /path/to/coccl-codecs-dcu [/path/to/build] [jobs]
set -euo pipefail

HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(dirname "$HERE")
CODECS=${1:-${CODECS_DIR:-}}
BUILD=${2:-${BUILD_DIR:-$ROOT/build}}
JOBS=${3:-${JOBS:-$(nproc 2>/dev/null || echo 4)}}

if [ -z "$CODECS" ] || [ ! -f "$CODECS/Makefile" ]; then
  echo "error: CODECS_DIR=$(CODECS:-<unset>) is not a coccl-codecs-dcu checkout" >&2
  exit 2
fi
CODECS=$(cd -- "$CODECS" && pwd)
if [ ! -d "$BUILD/include" ] || [ ! -f "$BUILD/include/nccl.h" ]; then
  echo "error: $BUILD/include/nccl.h not found; run prepare/build/stage first" >&2
  exit 1
fi
if [ ! -d "$ROOT/src/coccl-extend/include/compressor_plugin" ]; then
  echo "error: $ROOT/src/coccl-extend has no compressor_plugin headers" >&2
  exit 1
fi

echo "==> building codecs from $CODECS"
make -C "$CODECS" -j"$JOBS" \
  COCCL_ROOT="$ROOT/src/coccl-extend" \
  NCCL_INCLUDE="$BUILD/include" \
  BUILD="$BUILD/codecs"

mkdir -p "$BUILD/plugins"
for so in "$BUILD/codecs"/lib*.so; do
  [ -f "$so" ] || { echo "error: no lib*.so produced in $BUILD/codecs" >&2; exit 1; }
  cp -a "$so" "$BUILD/plugins/"
done
echo "==> installed codec plugins:"
ls -1 "$BUILD/codecs"/lib*.so | xargs -n1 basename
