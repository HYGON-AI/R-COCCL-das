#!/usr/bin/env bash
# Apply the COCCL integration patch to an RCCL 2.22.3 source tree and install
# the compression runtime (src/coccl-extend) into it.
#
#   ./scripts/prepare.sh /path/to/rccl
#
# Safe to run repeatedly: if the patch is already applied the script skips the
# patch step and only refreshes src/coccl-extend from this repository.
#
# The tree must be Hygon rccl-dtk branch dtk-26.04 (commit recorded in BASE)
# or a clean RCCL 2.22.3. A different base is refused unless
# COCCL_ALLOW_BASE_MISMATCH=1.
set -euo pipefail

HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(dirname "$HERE")
PATCH="$ROOT/patches/rccl-2.22.3-coccl-hooks.patch"
BASE_FILE="$ROOT/BASE"
legacy_comment='  # DCUs) even though GPU_TARGETS is a single arch.  Keep the cached value in'
current_comment='  # GPU architectures) even though GPU_TARGETS is a single arch. Keep the cached value in'

usage() {
  echo "usage: $0 /path/to/rccl-2.22.3" >&2
  exit 2
}

[ $# -eq 1 ] || usage
RCCL=$(cd -- "$1" 2>/dev/null && pwd) || { echo "error: no such directory: $1" >&2; exit 2; }

[ -f "$RCCL/src/collectives.cc" ] && [ -f "$RCCL/CMakeLists.txt" ] &&
  [ -f "$RCCL/makefiles/version.mk" ] || {
  echo "error: $RCCL does not look like an RCCL source tree" >&2
  exit 2
}

# ---- version check ----------------------------------------------------------
version=$(sed -n 's/^NCCL_MAJOR *:= *//p;s/^NCCL_MINOR *:= *//p;s/^NCCL_PATCH *:= *//p' \
          "$RCCL/makefiles/version.mk" | paste -sd. -)
want_version=$(sed -n 's/^RCCL_VERSION=//p' "$BASE_FILE")
if [ "$version" != "$want_version" ]; then
  echo "error: RCCL version is $version, this release targets $want_version" >&2
  exit 1
fi

# ---- base commit check (git trees only) ------------------------------------
want_commit=$(sed -n 's/^RCCL_COMMIT=//p' "$BASE_FILE")
if git -C "$RCCL" rev-parse --git-dir >/dev/null 2>&1; then
  # BASE records a full SHA for public checkouts; accept an abbreviated
  # prefix too (compare at the recorded length).
  have=$(git -C "$RCCL" rev-parse HEAD)
  if [ "${#want_commit}" -eq 40 ]; then
    have_cmp=$have
  else
    have_cmp=$(git -C "$RCCL" rev-parse --short="${#want_commit}" HEAD)
  fi
  if [ "$have_cmp" != "$want_commit" ]; then
    if [ "${COCCL_ALLOW_BASE_MISMATCH:-0}" = "1" ]; then
      echo "warning: RCCL HEAD $have differs from recorded base $want_commit; continuing" >&2
    else
      echo "error: RCCL HEAD is $have, recorded base is $want_commit" >&2
      echo "       use the dtk-26.04 branch, or set COCCL_ALLOW_BASE_MISMATCH=1" >&2
      exit 1
    fi
  fi
fi

# ---- apply the integration patch (idempotent) ------------------------------
if git -C "$RCCL" apply --check "$PATCH" 2>/dev/null; then
  echo "==> applying $PATCH to $RCCL"
  git -C "$RCCL" apply "$PATCH"
elif (cd "$RCCL" && patch -p1 --forward --dry-run < "$PATCH" >/dev/null 2>&1); then
  echo "==> applying $PATCH to $RCCL"
  (cd "$RCCL" && patch -p1 --forward < "$PATCH")
elif git -C "$RCCL" apply --reverse --check "$PATCH" 2>/dev/null; then
  echo "==> integration patch already applied to $RCCL"
# Recognize the previous patch before editing only its superseded comment.
elif sed "s|^+$current_comment$|+$legacy_comment|" "$PATCH" |
    git -C "$RCCL" apply --reverse --check - 2>/dev/null; then
  sed -i "s|^$legacy_comment$|$current_comment|" "$RCCL/CMakeLists.txt"
  echo "==> updated integration patch comment in $RCCL"
elif (cd "$RCCL" && patch -p1 --reverse --dry-run < "$PATCH" >/dev/null 2>&1); then
  echo "==> integration patch already applied to $RCCL"
else
  echo "error: the integration patch does not apply to this tree" >&2
  echo "       it is generated against rccl-dtk dtk-26.04 ($want_commit)" >&2
  exit 1
fi

# ---- install the runtime ----------------------------------------------------
echo "==> installing src/coccl-extend"
rm -rf "$RCCL/src/coccl-extend"
cp -a "$ROOT/src/coccl-extend" "$RCCL/src/"

echo "==> prepared $RCCL"
