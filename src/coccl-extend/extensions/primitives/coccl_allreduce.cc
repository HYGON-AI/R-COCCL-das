#include "core/runtime/coccl_primitive_dispatch.h"

#include <stdlib.h>

#include "checks.h"
#include "extensions/primitives/coccl_hierarchical_reduction.h"
#include "core/pipeline/coccl_pipeline.h"
#include "core/pipeline/coccl_plan.h"
#include "core/runtime/coccl_comm.h"
#include "core/runtime/coccl_prepared_call.h"
#include "comm.h"

namespace {

cocclCollectiveConfig reduceBaseConfig() {
  cocclCollectiveConfig config = cocclResolveCollectiveConfig();
  config.agVarlenTransportSet = false;
  return config;
}

cocclPlanLeg reduceLeg(ncclComm_t comm, void* compressor,
                       cocclPlanWireState wireState, cocclPlanOp op,
                       size_t reduceChunks,
                       const cocclCollectiveConfig& config) {
  cocclPlanLeg leg;
  leg.commScope = cocclCompressionScope::Default;
  leg.comm = comm;
  leg.compressor = compressor;
  leg.wireState = wireState;
  leg.op = op;
  leg.isReduce = true;
  leg.reduceChunks = reduceChunks;
  leg.config = config;
  return leg;
}

cocclPlanLeg gatherLeg(ncclComm_t comm, void* compressor,
                       cocclPlanWireState wireState,
                       const cocclCollectiveConfig& config) {
  cocclPlanLeg leg;
  leg.commScope = cocclCompressionScope::Default;
  leg.comm = comm;
  leg.compressor = compressor;
  leg.wireState = wireState;
  leg.op = AG;
  leg.isReduce = false;
  leg.reduceChunks = 0;
  leg.config = config;
  return leg;
}

ncclResult_t runPlan(const cocclInfo& info, const cocclPlan& plan,
                     cocclPipelineStage* stages,
                     cocclCollectiveConfig* stageConfigs,
                     cocclPipelineSpec* spec) {
  cocclFallbackReason reason = cocclFallbackCount;
  if (cocclCompilePlanToPipelineSpec(
          info, plan, stages, kCocclPipelineExplicitStages, stageConfigs,
          spec, &reason) != ncclSuccess) {
    cocclWarnFallback(info.comm, info.operation, reason, "all-reduce plan");
    return cocclReplayNativeCall(info);
  }
  return ncclSuccess;
}

ncclResult_t runOneShot(const cocclPreparedCall* prepared) {
  const cocclInfo& info = prepared->info;
  const size_t chunkCount = info.count / (size_t)info.comm->nRanks;
  const cocclCompressionScope scope = info.comm->nNodes == 1
      ? cocclCompressionScope::Intra
      : cocclCompressionScope::Default;
  void* const compressor = prepared->compressors.get(scope);
  const cocclCollectiveConfig config = reduceBaseConfig();

  cocclPlan plan;
  plan.name = "allreduce-oneshot";
  plan.rawChunkCount = chunkCount;
  plan.inputChunks = (size_t)info.comm->nRanks;
  plan.inPlaceLayout = cocclPipelineInPlaceSameBuffer;
  plan.inputLayout = cocclPipelineInputContiguous;
  plan.outputLayout = cocclPipelineOutputContiguous;
  plan.legs[0] = reduceLeg(
      info.comm, compressor, compressor != nullptr ? Compressed : Raw, AG,
      (size_t)info.comm->nRanks, config);
  plan.legs[0].commScope = scope;
  plan.legCount = 1;

  cocclPipelineStage stages[kCocclPipelineExplicitStages];
  cocclCollectiveConfig stageConfigs[kCocclPipelineExplicitStages];
  cocclPipelineSpec spec = {};
  NCCLCHECK(runPlan(info, plan, stages, stageConfigs, &spec));
  return cocclRunPipeline(&spec);
}

ncclResult_t runTwoShot(const cocclPreparedCall* prepared) {
  const cocclInfo& info = prepared->info;
  const size_t chunkCount = info.count / (size_t)info.comm->nRanks;
  const cocclCompressionScope scope = info.comm->nNodes == 1
      ? cocclCompressionScope::Intra
      : cocclCompressionScope::Default;
  void* const compressor = prepared->compressors.get(scope);
  const cocclCollectiveConfig config = reduceBaseConfig();

  cocclPlan plan;
  plan.name = "allreduce-twoshot";
  plan.rawChunkCount = chunkCount;
  plan.inputChunks = (size_t)info.comm->nRanks;
  plan.inPlaceLayout = cocclPipelineInPlaceSameBuffer;
  plan.inputLayout = cocclPipelineInputContiguous;
  plan.outputLayout = cocclPipelineOutputContiguous;
  plan.legs[0] = reduceLeg(
      info.comm, compressor, compressor != nullptr ? Compressed : Raw, A2A,
      (size_t)info.comm->nRanks, config);
  plan.legs[0].commScope = scope;
  plan.legs[1] = gatherLeg(
      info.comm, compressor, compressor != nullptr ? Compressed : Raw,
      config);
  plan.legs[1].commScope = scope;
  plan.legCount = 2;

  cocclPipelineStage stages[kCocclPipelineExplicitStages];
  cocclCollectiveConfig stageConfigs[kCocclPipelineExplicitStages];
  cocclPipelineSpec spec = {};
  NCCLCHECK(runPlan(info, plan, stages, stageConfigs, &spec));
  return cocclRunPipeline(&spec);
}

ncclResult_t runTripleShot(const cocclPreparedCall* prepared) {
  const cocclInfo& info = prepared->info;
  ncclComm_t comm = info.comm;
  cocclHierarchicalComms hierarchy;
  NCCLCHECK(cocclCommGetHierarchicalComms(comm, &hierarchy));

  const size_t chunkCount = info.count / (size_t)comm->nRanks;
  void* const intra =
      prepared->compressors.get(cocclCompressionScope::Intra);
  void* const inter =
      prepared->compressors.get(cocclCompressionScope::Inter);
  void* const finalCompressor =
      prepared->compressors.get(cocclCompressionScope::Default);
  const cocclCollectiveConfig config = reduceBaseConfig();
  // Gather phase. The hierarchical stack ships the already-reduced local chunk
  // 1:1 across the node boundary and then distributes the (own, remote) pair
  // inside each node -- the same stack that made the standalone AllGather
  // 1.44x native. The flat variant gathers over all nRanks peers at once, which
  // was 83% of this primitive's cross-node traffic. Set COCCL_AR_FLAT_AG=1 to
  // restore it for A/B.
  const char* flatAg = getenv("COCCL_AR_FLAT_AG");  // NOLINT
  const bool flatGather = finalCompressor == nullptr ||
      (flatAg != nullptr && flatAg[0] != '\0' && flatAg[0] != '0');

  cocclPlan plan;
  plan.name = "allreduce-tripleshot";
  plan.rawChunkCount = chunkCount;
  plan.inputChunks = (size_t)comm->nRanks;
  plan.inPlaceLayout = cocclPipelineInPlaceSameBuffer;
  plan.inputLayout = cocclPipelineInputHierarchicalSwizzle;
  plan.outputLayout = flatGather
      ? cocclPipelineOutputContiguous
      : cocclPipelineOutputHierarchicalAllGather;
  plan.inputChunkPosition = hierarchy.inputChunkPosition;
  plan.outputChunkOwner = hierarchy.outputChunkOwner;
  int legCount = 0;
  if (intra != nullptr) {
    plan.legs[legCount++] = reduceLeg(
        hierarchy.intraComm, intra, Compressed, A2A,
        (size_t)hierarchy.intraComm->nRanks, config);
  } else {
    plan.legs[legCount++] = reduceLeg(
        hierarchy.intraComm, nullptr, Raw, RS,
        (size_t)hierarchy.intraComm->nRanks, config);
  }
  if (inter != nullptr) {
    plan.legs[legCount++] = reduceLeg(
        hierarchy.interComm, inter, Compressed, A2A,
        (size_t)hierarchy.interComm->nRanks, config);
  } else {
    plan.legs[legCount++] = reduceLeg(
        hierarchy.interComm, nullptr, Raw, RS,
        (size_t)hierarchy.interComm->nRanks, config);
  }
  if (finalCompressor != nullptr) {
    if (flatGather) {
      plan.legs[legCount++] = gatherLeg(
          comm, finalCompressor, Compressed, config);
    } else {
      plan.legs[legCount++] = gatherLeg(
          hierarchy.interComm, finalCompressor, Compressed, config);
      plan.legs[legCount++] = gatherLeg(
          hierarchy.intraComm, finalCompressor, Compressed, config);
    }
  } else {
    plan.legs[legCount++] = gatherLeg(comm, nullptr, Raw, config);
  }
  plan.legCount = legCount;

  cocclPipelineStage stages[kCocclPipelineExplicitStages];
  cocclCollectiveConfig stageConfigs[kCocclPipelineExplicitStages];
  cocclPipelineSpec spec = {};
  NCCLCHECK(runPlan(info, plan, stages, stageConfigs, &spec));
  return cocclRunPipeline(&spec);
}

}  // namespace

ncclResult_t cocclExecuteAllReduce(const cocclPreparedCall* prepared) {
  const cocclInfo& info = prepared->info;
  if (info.count % (size_t)info.comm->nRanks != 0) {
    return ncclInvalidArgument;
  }
  if (prepared->algorithm == cocclAlgorithmAllReduceTripleShot &&
      (info.comm->localRanks <= 0 ||
       info.comm->nRanks % info.comm->localRanks != 0)) {
    return ncclInvalidArgument;
  }
  switch (prepared->algorithm) {
    case cocclAlgorithmAllReduceOneShot:
      return runOneShot(prepared);
    case cocclAlgorithmAllReduceTwoShot:
      return runTwoShot(prepared);
    case cocclAlgorithmAllReduceTripleShot:
      return runTripleShot(prepared);
    default:
      return ncclInternalError;
  }
}
