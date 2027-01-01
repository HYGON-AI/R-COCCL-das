#include "core/runtime/coccl_primitive_dispatch.h"

#include "core/pipeline/coccl_pipeline.h"
#include "core/pipeline/coccl_plan.h"
#include "core/runtime/coccl_prepared_call.h"
#include "comm.h"

ncclResult_t cocclExecuteAllToAll(const cocclPreparedCall* prepared) {
  const cocclInfo& info = prepared->info;
  const cocclCompressionScope scope = info.comm->nNodes == 1
      ? cocclCompressionScope::Intra
      : cocclCompressionScope::Default;
  void* const compressor = prepared->compressors.get(scope);
  const cocclCollectiveConfig config = cocclResolveCollectiveConfig();

  cocclPlan plan;
  plan.name = "alltoall";
  plan.rawChunkCount = info.count;
  plan.inputChunks = (size_t)info.comm->nRanks;
  plan.inPlaceLayout = cocclPipelineInPlaceNone;
  plan.inputLayout = cocclPipelineInputContiguous;
  plan.outputLayout = cocclPipelineOutputContiguous;
  cocclPlanLeg& leg = plan.legs[0];
  leg.commScope = scope;
  leg.comm = info.comm;
  leg.compressor = compressor;
  leg.wireState = compressor != nullptr ? Compressed : Raw;
  leg.op = A2A;
  leg.isReduce = false;
  leg.reduceChunks = 0;
  leg.config = config;
  leg.config.agVarlenTransportSet = false;
  plan.legCount = 1;

  cocclPipelineStage stages[kCocclPipelineExplicitStages];
  cocclCollectiveConfig stageConfigs[kCocclPipelineExplicitStages];
  cocclPipelineSpec spec = {};
  cocclFallbackReason reason = cocclFallbackCount;
  if (cocclCompilePlanToPipelineSpec(
          info, plan, stages, kCocclPipelineExplicitStages, stageConfigs,
          &spec, &reason) != ncclSuccess) {
    cocclWarnFallback(info.comm, info.operation, reason, "all-to-all plan");
    return cocclReplayNativeCall(info);
  }
  return cocclRunPipeline(&spec);
}
