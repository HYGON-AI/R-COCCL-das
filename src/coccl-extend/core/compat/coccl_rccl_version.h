// SPDX-License-Identifier: BSD-3-Clause
//
// Compile-time guard for the RCCL version this COCCL build targets.
// Include this header from the runtime entry points once the adapter layer
// exists; for now it is intentionally not part of the build.

#pragma once

#include "nccl.h"

#if !defined(NCCL_VERSION_CODE) || NCCL_VERSION_CODE != NCCL_VERSION(2, 22, 3)
#error "COCCL targets RCCL 2.22.3; add core/compat/rccl-X.Y before building against another version"
#endif
