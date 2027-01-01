// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

#ifndef COCCL_PLAN_H_
#define COCCL_PLAN_H_

#include <stddef.h>

#include "nccl.h"
#include "runtime/coccl_operation.h"
#include "runtime/coccl_runtime.h"
#include "core/config/coccl_config.h"
#include "core/backend/coccl_backend_collectives.h"
#include "core/pipeline/coccl_pipeline.h"

// M2.2: a tiny declarative plan compiler over the existing pipeline stage
// list. A plan describes the wire-state intent of each communication leg; the
// compiler lowers the linear state machine to ordinary cocclPipelineStage
// entries. Execution stays in the existing pipeline executor.
constexpr int kCocclPlanMaxLegs = 8;

enum cocclPlanWireState {
  Raw = 0,
  Compressed = 1,
};

using cocclPlanCommScope = cocclCompressionScope;

enum cocclPlanOp {
  AG = 0,
  A2A = 1,
  RS = 2,
  AR = 3,
  SendRecv = 4,
  cocclPlanOpCount = 5,
  cocclPlanOpAG = AG,
  cocclPlanOpA2A = A2A,
  cocclPlanOpRS = RS,
  cocclPlanOpAR = AR,
  cocclPlanOpSendRecv = SendRecv,
};

enum cocclPlanCompileResult {
  cocclPlanCompileSuccess = 0,
  cocclPlanCompileFallback = 1,
};

struct cocclPlanLeg {
  cocclCompressionScope commScope = cocclCompressionScope::Default;
  ncclComm_t comm = nullptr;
  void* compressor = nullptr;
  // State of the payload on the wire for this leg. The compiler inserts any
  // codec required to reach this state from the previous leg's state.
  cocclPlanWireState wireState = Raw;
  cocclPlanOp op = AG;
  bool isReduce = false;
  size_t reduceChunks = 0;
  // Stored by value: every stage lowered from this leg receives a full copy
  // in the caller-supplied stageConfigs array.
  cocclCollectiveConfig config{};
  int peer = 0;
  cocclPipelineSendRecvDirection direction = cocclPipelineSend;
};

struct cocclPlan {
  cocclPlanLeg legs[kCocclPlanMaxLegs];
  int legCount = 0;
  // Optional name; a stable default is derived when null.
  const char* name = nullptr;
  // Zero values are derived from info when possible.
  size_t rawChunkCount = 0;
  size_t inputChunks = 0;
  cocclPipelineInPlaceLayout inPlaceLayout = cocclPipelineInPlaceNone;
  cocclPipelineInputLayout inputLayout = cocclPipelineInputContiguous;
  cocclPipelineOutputLayout outputLayout = cocclPipelineOutputContiguous;
  const int* inputChunkPosition = nullptr;
  const int* outputChunkOwner = nullptr;
  cocclAllGatherTransport agTransport = cocclAllGatherTransport::FramedP2p;
  // Reserved for the M2.3 overlap scheduler.
  size_t sliceBytes = 0;
  int ringSlots = 0;
};

// Lowers a plan into the existing pipeline stage representation. Every emitted
// stage gets its full cocclCollectiveConfig by value in stageConfigs[i] and
// stages[i].config points at it. On any invalid state transition, unsupported
// shape/layout or capacity overflow, returns a non-success result, fills
// outReason with a specific cocclFallbackReason and leaves outSpec empty.
ncclResult_t cocclCompilePlanToPipelineSpec(
    const cocclInfo& info, const cocclPlan& plan,
    cocclPipelineStage* stages, int maxStages,
    cocclCollectiveConfig* stageConfigs,
    cocclPipelineSpec* outSpec,
    cocclFallbackReason* outReason);

#endif  // COCCL_PLAN_H_
