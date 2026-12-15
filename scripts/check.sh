#!/usr/bin/env bash
# Validate a staged build or packaged bundle without running a collective:
#   - library and plugin files exist and resolve all shared-library deps
#   - every plugin exports cocclGetCompressorPlugin
#   - the library and every plugin can be dlopen'ed
#
#   ./scripts/check.sh /path/to/build        (make new output)
#   ./scripts/check.sh /opt/coccl            (package.sh output)
#   ./scripts/check.sh /path/to/prepared-rccl  (raw RCCL build tree)
set -u

DIR=${1:-${BUILD_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)/build}}
if [ -z "$DIR" ] || [ ! -d "$DIR" ]; then
  echo "usage: $0 /path/to/build-or-package" >&2
  exit 2
fi
DIR=$(cd -- "$DIR" && pwd)
if [ -f "$DIR/lib/librccl.so.1.0" ]; then
  LIB=$DIR/lib/librccl.so.1.0
  PLUGDIR=$DIR/plugins
elif [ -f "$DIR/build-extend/librccl.so.1.0" ]; then
  LIB=$DIR/build-extend/librccl.so.1.0
  PLUGDIR=$DIR/build-extend/coccl_plugins
else
  echo "FAIL no librccl.so.1.0 under $DIR (run 'make new')" >&2
  exit 1
fi
fail=0

[ -f "$LIB" ] || { echo "FAIL missing $LIB"; exit 1; }
[ -d "$PLUGDIR" ] || { echo "FAIL missing $PLUGDIR"; exit 1; }

echo "== files"
ls -l "$LIB" "$PLUGDIR"/*.so 2>/dev/null
for f in "$LIB" "$PLUGDIR"/*.so; do
  [ -e "$f" ] || { echo "FAIL no plugin .so in $PLUGDIR"; fail=1; continue; }
  miss=$(ldd "$f" 2>&1 | grep "not found")
  if [ -n "$miss" ]; then
    echo "FAIL $f"; echo "$miss"; fail=1
  else
    echo "OK   $(basename "$f") dependencies"
  fi
done

echo "== plugin entry symbols"
for f in "$PLUGDIR"/*.so; do
  [ -e "$f" ] || continue
  if nm -D --defined-only "$f" 2>/dev/null | grep -q " T cocclGetCompressorPlugin$"; then
    echo "OK   $(basename "$f")"
  else
    echo "FAIL $(basename "$f") missing cocclGetCompressorPlugin"; fail=1
  fi
done

echo "== dlopen"
python3 - "$LIB" "$PLUGDIR" <<'PY' || fail=1
import ctypes, glob, os, sys
lib, plugdir = sys.argv[1], sys.argv[2]
paths = [lib] + sorted(glob.glob(os.path.join(plugdir, "*.so")))
for p in paths:
    try:
        ctypes.CDLL(p, mode=ctypes.RTLD_GLOBAL)
        print("OK   dlopen", os.path.basename(p))
    except OSError as e:
        print("FAIL dlopen", p, ":", e)
        sys.exit(1)
PY

echo
if [ "$fail" = 0 ]; then echo "COCCL_CHECK: PASS"; else echo "COCCL_CHECK: FAIL"; fi
exit "$fail"
