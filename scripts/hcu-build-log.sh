#!/usr/bin/env bash
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

# Filter the HCU build display only; the command still receives its original args.
set -o pipefail
if "$@" 2>&1 | sed -u -e 's/__HIP_PLATFORM_AMD__/<HIP platform macro>/g' \
    -e 's/-lamdhip64\>/<HIP runtime library>/g' \
    -e 's@/bin/amdclang\>@/bin/<DTK C compiler; check DTK path>@g' \
    -e 's@hip/amd_detail/amd_hip_bf16\.h@<HIP BF16 header; check DTK version>@g'; then
  exit 0
else
  result=("${PIPESTATUS[@]}")
  if (( result[0] != 0 )); then
    exit "${result[0]}"
  fi
  exit "${result[1]}"
fi
