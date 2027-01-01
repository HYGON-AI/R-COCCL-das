// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

#include "core/pipeline/coccl_plan.h"

#include "comm.h"

#include <stdint.h>

namespace {

constexpr int kCompileTempStages = 64;

void failCompile(cocclFallbackReason* outReason, cocclFallbackReason reason,
                 cocclPipelineSpec* outSpec) {
  if (outReason != nullptr) *outReason = reason;
  if (outSpec != nullptr) {
    *outSpec = cocclPipelineSpec{};
    outSpec->stageCount = 0;
  }
}

bool validWireState(cocclPlanWireState state) {
  return state == Raw || state == Compressed;
}

bool validOp(cocclPlanOp op) {
  return op == AG || op == A2A || op == RS || op == AR ||
      op == SendRecv;
}

bool validCommScope(cocclCompressionScope scope) {
  switch (scope) {
    case cocclCompressionScope::Default:
    case cocclCompressionScope::Intra:
    case cocclCompressionScope::Inter:
      return true;
    case cocclCompressionScope::Count:
      break;
  }
  return false;
}

bool validInPlaceLayout(cocclPipelineInPlaceLayout layout) {
  return layout == cocclPipelineInPlaceNone ||
      layout == cocclPipelineInPlaceSameBuffer ||
      layout == cocclPipelineInPlaceInputRankChunk ||
      layout == cocclPipelineInPlaceOutputRankChunk;
}

bool validInputLayout(cocclPipelineInputLayout layout) {
  return layout == cocclPipelineInputContiguous ||
      layout == cocclPipelineInputHierarchicalSwizzle;
}

bool validOutputLayout(cocclPipelineOutputLayout layout) {
  return layout == cocclPipelineOutputContiguous ||
      layout == cocclPipelineOutputHierarchicalAllGather;
}

cocclPipelineStage transportStage(const cocclPlanLeg& leg,
                                  cocclPlanWireState state,
                                  cocclFallbackReason* reason) {
  if (reason != nullptr) *reason = cocclFallbackReason::cocclFallbackCount;
  switch (leg.op) {
    case AG:
      return cocclPipelineAllGather(leg.comm);
    case A2A:
      return cocclPipelineAllToAll(leg.comm);
    case RS:
      if (state == Compressed) {
        // Compressed ReduceScatter uses AllToAll for the wire exchange and a
        // local DecompressReduce stage for the reduction.
        return cocclPipelineAllToAll(leg.comm);
      }
      return cocclPipelineReduceScatter(leg.comm);
    case AR:
      if (state == Compressed) {
        // A single compressed AR leg is the one-shot decomposition
        // (AllGather + local DecompressReduce). Multi-leg AR plans use
        // explicit A2A/AG legs.
        return cocclPipelineAllGather(leg.comm);
      }
      if (reason != nullptr) {
        *reason = cocclFallbackPlanUnsupportedOperation;
      }
      return cocclPipelineAllGather(leg.comm);
    case SendRecv:
      return cocclPipelineSendRecv(
          leg.comm, leg.peer, leg.direction,
          state == Compressed ? leg.compressor : nullptr);
    case cocclPlanOpCount:
      break;
  }
  if (reason != nullptr) *reason = cocclFallbackPlanUnsupportedOperation;
  return cocclPipelineAllGather(leg.comm);
}

}  // namespace

ncclResult_t cocclCompilePlanToPipelineSpec(
    const cocclInfo& info, const cocclPlan& plan,
    cocclPipelineStage* stages, int maxStages,
    cocclCollectiveConfig* stageConfigs,
    cocclPipelineSpec* outSpec,
    cocclFallbackReason* outReason) {
  if (outSpec != nullptr) {
    *outSpec = cocclPipelineSpec{};
    outSpec->stageCount = 0;
  }
  if (outReason != nullptr) *outReason = cocclFallbackCount;

  if (outSpec == nullptr || stages == nullptr || maxStages <= 0 ||
      plan.legCount <= 0 || plan.legCount > kCocclPlanMaxLegs) {
    failCompile(outReason, cocclFallbackPlanInvalid, outSpec);
    return ncclInvalidArgument;
  }
  if (!validInPlaceLayout(plan.inPlaceLayout) ||
      !validInputLayout(plan.inputLayout) ||
      !validOutputLayout(plan.outputLayout)) {
    failCompile(outReason, cocclFallbackPlanUnsupportedLayout, outSpec);
    return ncclInvalidArgument;
  }
  if (ncclTypeSize(info.datatype) <= 0) {
    failCompile(outReason, cocclFallbackUnsupportedDatatype, outSpec);
    return ncclInvalidArgument;
  }

  bool hasAR = false;
  bool hasA2A = false;
  bool hasRS = false;
  for (int i = 0; i < plan.legCount; ++i) {
    const cocclPlanLeg& leg = plan.legs[i];
    if (!validWireState(leg.wireState)) {
      failCompile(outReason, cocclFallbackPlanIllegalTransition, outSpec);
      return ncclInvalidArgument;
    }
    if (!validOp(leg.op)) {
      failCompile(outReason, cocclFallbackPlanUnsupportedOperation, outSpec);
      return ncclInvalidArgument;
    }
    if (!validCommScope(leg.commScope) || leg.comm == nullptr) {
      failCompile(outReason, cocclFallbackPlanInvalidLeg, outSpec);
      return ncclInvalidArgument;
    }
    if (leg.wireState == Compressed && leg.compressor == nullptr) {
      failCompile(outReason, cocclFallbackPlanMissingCompressor, outSpec);
      return ncclInvalidArgument;
    }
    if (leg.isReduce && leg.reduceChunks == 0) {
      failCompile(outReason, cocclFallbackPlanInvalidReduce, outSpec);
      return ncclInvalidArgument;
    }
    if (leg.op == SendRecv &&
        (leg.peer < 0 ||
         (leg.direction != cocclPipelineSend &&
          leg.direction != cocclPipelineRecv))) {
      failCompile(outReason, cocclFallbackPlanInvalidLeg, outSpec);
      return ncclInvalidArgument;
    }
    if (leg.op == AR) hasAR = true;
    if (leg.op == A2A) hasA2A = true;
    if (leg.op == RS) hasRS = true;
  }

  size_t ranks = 0;
  const bool needRanks =
      (plan.rawChunkCount == 0 && hasAR) ||
      (plan.inputChunks == 0 && (hasAR || hasA2A || hasRS));
  if (needRanks && info.comm != nullptr) {
    ranks = info.comm->nRanks > 0 ? (size_t)info.comm->nRanks : 0;
  }
  if (plan.rawChunkCount != 0) {
    if (plan.rawChunkCount == 0) {
      failCompile(outReason, cocclFallbackPlanUnsupportedShape, outSpec);
      return ncclInvalidArgument;
    }
  }
  if (plan.rawChunkCount == 0 && info.count == 0) {
    failCompile(outReason, cocclFallbackPlanUnsupportedShape, outSpec);
    return ncclInvalidArgument;
  }
  if (hasAR && ranks > 1 && info.count % ranks != 0 &&
      plan.rawChunkCount == 0) {
    failCompile(outReason, cocclFallbackPlanUnsupportedShape, outSpec);
    return ncclInvalidArgument;
  }
  size_t rawChunkCount = plan.rawChunkCount;
  if (rawChunkCount == 0) {
    rawChunkCount = hasAR && ranks > 1 ? info.count / ranks : info.count;
  }
  if (rawChunkCount == 0) {
    failCompile(outReason, cocclFallbackPlanUnsupportedShape, outSpec);
    return ncclInvalidArgument;
  }
  size_t inputChunks = plan.inputChunks;
  if (inputChunks == 0) {
    inputChunks = (hasAR || hasA2A || hasRS) && ranks > 0 ? ranks : 1;
  }
  if (inputChunks == 0) {
    failCompile(outReason, cocclFallbackPlanUnsupportedShape, outSpec);
    return ncclInvalidArgument;
  }

  cocclPipelineStage temp[kCompileTempStages] = {};
  int tempLeg[kCompileTempStages] = {};
  int count = 0;
  auto addStage = [&](const cocclPipelineStage& stage, int legIndex) -> bool {
    if (count >= kCompileTempStages) return false;
    temp[count] = stage;
    temp[count].config = nullptr;
    tempLeg[count] = legIndex;
    ++count;
    return true;
  };

  bool compressed = false;
  for (int i = 0; i < plan.legCount; ++i) {
    const cocclPlanLeg& leg = plan.legs[i];
    const bool wantCompressed = leg.wireState == Compressed;

    // Linear edge-state transition into this leg's wire state.
    if (compressed != wantCompressed) {
      if (wantCompressed) {
        if (!addStage(cocclPipelineCompress(leg.compressor), i)) {
          failCompile(outReason, cocclFallbackPlanStageOverflow, outSpec);
          return ncclInvalidArgument;
        }
      } else {
        if (!addStage(cocclPipelineDecompress(), i)) {
          failCompile(outReason, cocclFallbackPlanStageOverflow, outSpec);
          return ncclInvalidArgument;
        }
      }
      compressed = wantCompressed;
    }

    if (leg.isReduce && compressed) {
      if (leg.op == SendRecv) {
        failCompile(outReason, cocclFallbackPlanIllegalTransition, outSpec);
        return ncclInvalidArgument;
      }
      cocclFallbackReason reason = cocclFallbackCount;
      cocclPipelineStage transport =
          transportStage(leg, Compressed, &reason);
      if (reason != cocclFallbackCount) {
        failCompile(outReason, reason, outSpec);
        return ncclInvalidArgument;
      }
      if (!addStage(transport, i)) {
        failCompile(outReason, cocclFallbackPlanStageOverflow, outSpec);
        return ncclInvalidArgument;
      }
      const cocclPlanWireState nextState =
          i + 1 < plan.legCount
              ? plan.legs[i + 1].wireState : Raw;
      if (nextState == Compressed) {
        // Compressed -> Compressed reduction: fused decompress+reduce+compress
        // using the compressor required by the next compressed leg.
        void* const nextCompressor = plan.legs[i + 1].compressor;
        if (nextCompressor == nullptr) {
          failCompile(outReason, cocclFallbackPlanMissingCompressor,
                      outSpec);
          return ncclInvalidArgument;
        }
        if (!addStage(cocclPipelineDecompReduceComp(
                          leg.reduceChunks, nextCompressor),
                      i)) {
          failCompile(outReason, cocclFallbackPlanStageOverflow, outSpec);
          return ncclInvalidArgument;
        }
        compressed = true;
      } else {
        if (!addStage(cocclPipelineDecompressReduce(leg.reduceChunks), i)) {
          failCompile(outReason, cocclFallbackPlanStageOverflow, outSpec);
          return ncclInvalidArgument;
        }
        compressed = false;
      }
      continue;
    }

    if (leg.isReduce) {
      // Raw reduce node. It reduces over the leg comm directly, including the
      // raw hierarchical reduction legs (op RS/AR over a sub-communicator).
      if (leg.op == SendRecv) {
        failCompile(outReason, cocclFallbackPlanIllegalTransition, outSpec);
        return ncclInvalidArgument;
      }
      if (!addStage(cocclPipelineReduceScatter(leg.comm), i)) {
        failCompile(outReason, cocclFallbackPlanStageOverflow, outSpec);
        return ncclInvalidArgument;
      }
      compressed = false;
      continue;
    }

    cocclFallbackReason reason = cocclFallbackCount;
    cocclPipelineStage transport =
        transportStage(leg, compressed ? Compressed : Raw, &reason);
    if (reason != cocclFallbackCount) {
      failCompile(outReason, reason, outSpec);
      return ncclInvalidArgument;
    }
    if (!addStage(transport, i)) {
      failCompile(outReason, cocclFallbackPlanStageOverflow, outSpec);
      return ncclInvalidArgument;
    }
    // Non-reduce legs keep the current wire state; op=RS on a raw edge is a
    // raw ReduceScatter and restores the raw state.
    if (compressed && leg.op == RS) {
      compressed = true;
    }
  }

  // A plan that ends compressed restores Raw for the caller.
  if (compressed) {
    if (!addStage(cocclPipelineDecompress(),
                  plan.legCount > 0 ? plan.legCount - 1 : 0)) {
      failCompile(outReason, cocclFallbackPlanStageOverflow, outSpec);
      return ncclInvalidArgument;
    }
    compressed = false;
  }

  if (count > maxStages) {
    failCompile(outReason, cocclFallbackPlanStageOverflow, outSpec);
    return ncclInvalidArgument;
  }

  for (int i = 0; i < count; ++i) {
    stages[i] = temp[i];
    const int legIndex = tempLeg[i];
    if (stageConfigs != nullptr) {
      stageConfigs[i] = plan.legs[legIndex].config;
      stages[i].config = &stageConfigs[i];
    } else {
      stages[i].config = &plan.legs[legIndex].config;
    }
  }

  outSpec->name = plan.name != nullptr ? plan.name : "coccl-plan";
  outSpec->input = info.sendbuff;
  outSpec->output = info.recvbuff;
  outSpec->rawChunkCount = rawChunkCount;
  outSpec->inputChunks = inputChunks;
  outSpec->datatype = info.datatype;
  outSpec->ownerComm =
      info.comm != nullptr ? info.comm : plan.legs[0].comm;
  outSpec->stream = info.stream;
  outSpec->stages = stages;
  outSpec->stageCount = count;
  outSpec->inPlaceLayout = plan.inPlaceLayout;
  outSpec->inputLayout = plan.inputLayout;
  outSpec->outputLayout = plan.outputLayout;
  outSpec->inputChunkPosition = plan.inputChunkPosition;
  outSpec->outputChunkOwner = plan.outputChunkOwner;
  outSpec->agTransport = plan.agTransport;
  outSpec->sliceBytes = plan.sliceBytes;
  outSpec->ringSlots = plan.ringSlots;
  if (outReason != nullptr) *outReason = cocclFallbackCount;
  return ncclSuccess;
}
