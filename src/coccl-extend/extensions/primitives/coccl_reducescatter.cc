#include "core/runtime/coccl_primitive_dispatch.h"

#include <stdlib.h>
#include <string.h>

#include "checks.h"
#include "extensions/primitives/coccl_hierarchical_reduction.h"
#include "core/pipeline/coccl_pipeline.h"
#include "core/pipeline/coccl_plan.h"
#include "core/runtime/coccl_comm.h"
#include "core/runtime/coccl_prepared_call.h"
#include "comm.h"

namespace {

// Leg isolation for diagnosis: "intra" drops the cross-node exchange (stage
// index 3), "inter" drops the in-node one (stage index 1). Both keep the
// chunk ladder ending at the real output shape, so neither can write out of
// bounds; the data is not a correct ReduceScatter and only the timing is used.
const char* legVariant() {
  const char* value = getenv("COCCL_RS_TWOSHOT_LEGS");
  return value == nullptr ? "" : value;
}

ncclResult_t runPlan(const cocclInfo& info, const cocclPlan& plan,
                     cocclPipelineStage* stages,
                     cocclCollectiveConfig* stageConfigs,
                     cocclPipelineSpec* spec) {
  cocclFallbackReason reason = cocclFallbackCount;
  if (cocclCompilePlanToPipelineSpec(
          info, plan, stages, kCocclPipelineExplicitStages, stageConfigs,
          spec, &reason) != ncclSuccess) {
    cocclWarnFallback(info.comm, info.operation, reason,
                      "reduce-scatter plan");
    return cocclReplayNativeCall(info);
  }
  return ncclSuccess;
}

cocclPlanLeg reduceLeg(cocclCompressionScope scope, ncclComm_t comm,
                       void* compressor, cocclPlanWireState wireState,
                       cocclPlanOp op, size_t reduceChunks,
                       const cocclCollectiveConfig& config) {
  cocclPlanLeg leg;
  leg.commScope = scope;
  leg.comm = comm;
  leg.compressor = compressor;
  leg.wireState = wireState;
  leg.op = op;
  leg.isReduce = true;
  leg.reduceChunks = reduceChunks;
  leg.config = config;
  leg.config.agVarlenTransportSet = false;
  return leg;
}

ncclResult_t runOneShot(const cocclPreparedCall* prepared) {
  const cocclInfo& info = prepared->info;
  const cocclCompressionScope scope = info.comm->nNodes == 1
      ? cocclCompressionScope::Intra
      : cocclCompressionScope::Default;
  void* const compressor = prepared->compressors.get(scope);
  const cocclCollectiveConfig config = cocclResolveCollectiveConfig();

  cocclPlan plan;
  plan.name = "reducescatter-oneshot";
  plan.rawChunkCount = info.count;
  plan.inputChunks = (size_t)info.comm->nRanks;
  plan.inPlaceLayout = cocclPipelineInPlaceOutputRankChunk;
  plan.inputLayout = cocclPipelineInputContiguous;
  plan.outputLayout = cocclPipelineOutputContiguous;
  plan.legs[0] = reduceLeg(
      scope, info.comm, compressor,
      compressor != nullptr ? Compressed : Raw, A2A,
      (size_t)info.comm->nRanks, config);
  plan.legCount = 1;

  cocclPipelineStage stages[kCocclPipelineExplicitStages];
  cocclCollectiveConfig stageConfigs[kCocclPipelineExplicitStages];
  cocclPipelineSpec spec = {};
  NCCLCHECK(runPlan(info, plan, stages, stageConfigs, &spec));
  return cocclRunPipeline(&spec);
}

ncclResult_t runTwoShot(const cocclPreparedCall* prepared) {
  const cocclInfo& info = prepared->info;
  ncclComm_t comm = info.comm;
  cocclHierarchicalComms hierarchy;
  NCCLCHECK(cocclCommGetHierarchicalComms(comm, &hierarchy));

  void* const intra =
      prepared->compressors.get(cocclCompressionScope::Intra);
  void* const inter =
      prepared->compressors.get(cocclCompressionScope::Inter);
  const cocclCollectiveConfig config = cocclResolveCollectiveConfig();

  cocclPlan plan;
  plan.name = "reducescatter-twoshot";
  plan.rawChunkCount = info.count;
  plan.inputChunks = (size_t)comm->nRanks;
  plan.inPlaceLayout = cocclPipelineInPlaceOutputRankChunk;
  plan.inputLayout = cocclPipelineInputHierarchicalSwizzle;
  plan.outputLayout = cocclPipelineOutputContiguous;
  plan.inputChunkPosition = hierarchy.inputChunkPosition;
  plan.outputChunkOwner = hierarchy.outputChunkOwner;
  int legCount = 0;
  if (intra != nullptr) {
    plan.legs[legCount++] = reduceLeg(
        cocclCompressionScope::Intra, hierarchy.intraComm, intra, Compressed,
        A2A, (size_t)hierarchy.intraComm->nRanks, config);
  } else {
    plan.legs[legCount++] = reduceLeg(
        cocclCompressionScope::Intra, hierarchy.intraComm, nullptr, Raw, RS,
        (size_t)hierarchy.intraComm->nRanks, config);
  }
  if (inter != nullptr) {
    plan.legs[legCount++] = reduceLeg(
        cocclCompressionScope::Inter, hierarchy.interComm, inter, Compressed,
        A2A, (size_t)hierarchy.interComm->nRanks, config);
  } else {
    plan.legs[legCount++] = reduceLeg(
        cocclCompressionScope::Inter, hierarchy.interComm, nullptr, Raw, RS,
        (size_t)hierarchy.interComm->nRanks, config);
  }
  plan.legCount = legCount;

  cocclPipelineStage stages[kCocclPipelineExplicitStages];
  cocclCollectiveConfig stageConfigs[kCocclPipelineExplicitStages];
  cocclPipelineSpec spec = {};
  NCCLCHECK(runPlan(info, plan, stages, stageConfigs, &spec));

  int dropAt = -1;
  const char* legs = legVariant();
  if (strcmp(legs, "intra") == 0) {
    dropAt = 3;
  } else if (strcmp(legs, "inter") == 0) {
    dropAt = 1;
  }
  if (dropAt >= 0 && dropAt < spec.stageCount) {
    for (int i = dropAt; i + 1 < spec.stageCount; ++i) {
      stageConfigs[i] = stageConfigs[i + 1];
      stages[i] = stages[i + 1];
      stages[i].config = &stageConfigs[i];
    }
    --spec.stageCount;
  }
  return cocclRunPipeline(&spec);
}

}  // namespace

ncclResult_t cocclExecuteReduceScatter(const cocclPreparedCall* prepared) {
  if (prepared->algorithm == cocclAlgorithmReduceScatterOneShot) {
    return runOneShot(prepared);
  }
  ncclComm_t comm = prepared->info.comm;
  if (comm->localRanks <= 0 || comm->nRanks % comm->localRanks != 0) {
    return ncclInvalidArgument;
  }
  return runTwoShot(prepared);
}
