#!/usr/bin/env bash
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
fail() { printf 'compliance check: %s\n' "$*" >&2; exit 1; }

# COCCL comparison revision 03ba23d499f2da29382823b2678091751b9c1437.
license_blob=bcd1867a02a6a8c1e592b92e2e50f34e531f2d87
[ "$(git hash-object --path=LICENSE.txt LICENSE.txt)" = "$license_blob" ] ||
  fail 'LICENSE.txt does not match the preserved COCCL upstream license'

# Assert the real parameters reach the command, then exercise its visible output.
log=$(bash scripts/hcu-build-log.sh bash -c '
  [ "$1" = -D__HIP_PLATFORM_AMD__=1 ] && [ "$2" = -lamdhip64 ] || exit 1
  printf "compiler %s %s\n" "$1" "$2"
  printf "unrelated diagnostic\n" >&2
' fixture -D__HIP_PLATFORM_AMD__=1 -lamdhip64) || fail 'success path failed'
[[ $log == *'compiler -D<HIP platform macro>=1 <HIP runtime library>'* &&
   $log == *'unrelated diagnostic'* ]] || fail 'argument display or unrelated diagnostics changed'

status=0
log=$(bash scripts/hcu-build-log.sh bash -c '
  printf "%s\n" "/opt/dtk/bin/amdclang: not found" \
    "hip/amd_detail/amd_hip_bf16.h: file not found" >&2
  exit 17
') || status=$?
[[ $status == 17 ]] || fail "expected build exit 17, got $status"
[[ $log == *'<DTK C compiler; check DTK path>: not found'* &&
   $log == *'<HIP BF16 header; check DTK version>: file not found'* &&
   $log != *amdclang* && $log != *amd_detail* ]] || fail 'missing-toolchain diagnostics were not translated'
printf 'Local license and HCU build-output checks passed.\n'
