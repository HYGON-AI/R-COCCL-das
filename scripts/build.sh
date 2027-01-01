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

# Default to the single local GPU architecture so DTK's multi-arch
# AMDGPU_TARGETS environment variable does not trigger a 5-arch build.
TARGET_ARCH="${ARCH:-${HIP_ARCH:-}}"
if [ -z "$TARGET_ARCH" ]; then
  DTK_BIN="${DTK:-/opt/dtk}/bin/rocminfo"
  if [ -x "$DTK_BIN" ]; then
    TARGET_ARCH=$("$DTK_BIN" 2>/dev/null | sed -n 's/^ *Name: *\(gfx[0-9a-zA-Z]*\)$/\1/p' | head -1 || true)
  fi
  TARGET_ARCH="${TARGET_ARCH:-gfx936}"
fi

HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd "$RCCL"
echo "==> make -j$JOBS new ARCH=$TARGET_ARCH (in $RCCL)"
# Prevent the outer Makefile's BUILD_DIR/MAKEFLAGS and DTK's multi-arch
# AMDGPU_TARGETS from overriding RCCL's single-arch build-extend/ output.
env -u BUILD_DIR -u MAKEFLAGS -u MFLAGS -u AMDGPU_TARGETS -u GPU_TARGETS \
  bash "$HERE/hcu-build-log.sh" make -j"$JOBS" new BUILD_DIR=build-extend ARCH="$TARGET_ARCH"

echo "==> artifacts"
ls -l build-extend/librccl.so.1.0 build-extend/coccl_plugins/*.so 2>/dev/null || true
