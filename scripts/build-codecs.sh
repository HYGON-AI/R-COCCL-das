#!/usr/bin/env bash
# Build the external codec plugins (coccl-codecs-dcu) against this runtime's
# headers and copy them into the build's plugin directory.
#
#   ./scripts/build-codecs.sh /path/to/coccl-codecs-dcu [/path/to/build] [jobs]
#
# Optional environment variables:
#   ARCH / HIP_ARCH   GPU target architecture (default: local GPU, else gfx936)
#   CODECS_TARGETS    make targets in CODECS_DIR (default: all; e.g. dietgpu)
set -euo pipefail

HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(dirname "$HERE")
CODECS=${1:-${CODECS_DIR:-}}
BUILD=${2:-${BUILD_DIR:-$ROOT/build}}
JOBS=${3:-${JOBS:-$(nproc 2>/dev/null || echo 4)}}

if [ -z "$CODECS" ] || [ ! -f "$CODECS/Makefile" ]; then
  echo "error: CODECS_DIR=${CODECS:-<unset>} is not a coccl-codecs-dcu checkout" >&2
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

TARGET_ARCH="${HIP_ARCH:-${ARCH:-}}"
if [ -z "$TARGET_ARCH" ]; then
  DTK_BIN="${DTK:-/opt/dtk}/bin/rocminfo"
  if [ -x "$DTK_BIN" ]; then
    TARGET_ARCH=$("$DTK_BIN" 2>/dev/null | sed -n 's/^ *Name: *\(gfx[0-9a-zA-Z]*\)$/\1/p' | head -1 || true)
  fi
  TARGET_ARCH="${TARGET_ARCH:-gfx936}"
fi
TARGETS="${CODECS_TARGETS:-all}"

echo "==> building codecs ($TARGETS, arch=$TARGET_ARCH) from $CODECS"
# shellcheck disable=SC2086
make -C "$CODECS" -j"$JOBS" $TARGETS \
  COCCL_ROOT="$ROOT/src/coccl-extend" \
  NCCL_INCLUDE="$BUILD/include" \
  HIP_ARCH="$TARGET_ARCH" \
  BUILD="$BUILD/codecs"

mkdir -p "$BUILD/plugins"
for so in "$BUILD/codecs"/lib*.so; do
  [ -f "$so" ] || { echo "error: no lib*.so produced in $BUILD/codecs" >&2; exit 1; }
  cp -a "$so" "$BUILD/plugins/"
done
echo "==> installed codec plugins:"
ls -1 "$BUILD/codecs"/lib*.so | xargs -n1 basename
