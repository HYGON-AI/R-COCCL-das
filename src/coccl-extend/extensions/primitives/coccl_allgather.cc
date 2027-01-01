#include "core/runtime/coccl_primitive_dispatch.h"

#include "core/pipeline/coccl_pipeline.h"
#include "core/pipeline/coccl_plan.h"
#include "core/runtime/coccl_comm.h"
#include "core/runtime/coccl_prepared_call.h"
#include "comm.h"
#include "core/config/coccl_config.h"
#include "debug.h"

#include <stdlib.h>
#include <string.h>

namespace {

// Leg isolation for diagnosis: "inter" or "intra" runs one gather only. The
// result is not a correct AllGather, so timing is all those modes are for.
const char* legVariant() {
  const char* value = getenv("COCCL_AG_TWOSHOT_LEGS");
  return value == nullptr ? "" : value;
}

cocclAllGatherTransport selectedAgTransport() {
  const cocclAllGatherTransport configured =
      cocclGetConfig().pipeline.allGatherTransport;
  const char* value = getenv("COCCL_AG_VARLEN_TRANSPORT");
  if (value == nullptr || value[0] == '\0') return configured;
  if (strcmp(value, "framed_p2p") == 0) {
    return cocclAllGatherTransport::FramedP2p;
  }
  if (strcmp(value, "lmax_pad_ring") == 0) {
    return cocclAllGatherTransport::LmaxPadRing;
  }
  WARN("COCCL_AG_VARLEN_TRANSPORT=%s is invalid; using pipeline config", value);
  return configured;
}

// M2.2 raw-leg trigger for the cross-node mixed two-shot plan. The env var
// wins; otherwise [normal.all_gather.intra] configured with compressor "raw"
// (or "none") clears this scope's compressor and marks it disabled.
bool agIntraRawConfigured() {
  const cocclPrimitivePolicy& policy = cocclGetConfig().normal.allGather;
  const cocclCompressorScopeEntry& intra =
      policy.scopes[static_cast<size_t>(cocclCompressionScope::Intra)];
  return intra.configured && !intra.enabled;
}

bool agIntraRawEnabled() {
  const char* value = getenv("COCCL_AG_INTRA_COMPRESS");
  if (value != nullptr && value[0] != '\0') {
    if (strcmp(value, "0") == 0 || strcmp(value, "false") == 0 ||
        strcmp(value, "no") == 0 || strcmp(value, "off") == 0 ||
        strcmp(value, "raw") == 0 || strcmp(value, "none") == 0) {
      return true;
    }
    if (strcmp(value, "1") == 0 || strcmp(value, "true") == 0 ||
        strcmp(value, "yes") == 0 || strcmp(value, "on") == 0 ||
        strcmp(value, "compress") == 0) {
      return false;
    }
    WARN("COCCL_AG_INTRA_COMPRESS=%s is invalid; using config", value);
  }
  return agIntraRawConfigured();
}

cocclCollectiveConfig agCollectiveConfig() {
  cocclCollectiveConfig config = cocclResolveCollectiveConfig();
  config.agVarlenTransport = selectedAgTransport();
  config.agVarlenTransportSet = true;
  return config;
}

cocclPlanLeg allGatherLeg(cocclCompressionScope scope, ncclComm_t comm,
                          void* compressor, cocclPlanWireState wireState,
                          const cocclCollectiveConfig& config) {
  cocclPlanLeg leg;
  leg.commScope = scope;
  leg.comm = comm;
  leg.compressor = compressor;
  leg.wireState = wireState;
  leg.op = AG;
  leg.isReduce = false;
  leg.reduceChunks = 0;
  leg.config = config;
  return leg;
}

bool uniformHierarchy(ncclComm_t comm) {
  if (comm->nNodes <= 1 || comm->localRanks <= 1 ||
      comm->nRanks != comm->nNodes * comm->localRanks) {
    return false;
  }
  for (int node = 0; node < comm->nNodes; ++node) {
    if (comm->nodeRanks[node].localRanks != comm->localRanks) return false;
  }
  return true;
}

ncclResult_t runPlan(const cocclInfo& info, const cocclPlan& plan,
                     cocclPipelineStage* stages,
                     cocclCollectiveConfig* stageConfigs,
                     cocclPipelineSpec* spec) {
  cocclFallbackReason reason = cocclFallbackCount;
  if (cocclCompilePlanToPipelineSpec(
          info, plan, stages, kCocclPipelineExplicitStages, stageConfigs,
          spec, &reason) != ncclSuccess) {
    cocclWarnFallback(info.comm, info.operation, reason, "all-gather plan");
    return cocclReplayNativeCall(info);
  }
  return ncclSuccess;
}

ncclResult_t executeOneShot(const cocclPreparedCall* prepared) {
  const cocclInfo& info = prepared->info;
  const cocclCompressionScope scope = info.comm->nNodes == 1
      ? cocclCompressionScope::Intra
      : cocclCompressionScope::Default;
  void* const compressor = prepared->compressors.get(scope);
  const cocclCollectiveConfig config = agCollectiveConfig();

  cocclPlan plan;
  plan.name = compressor != nullptr ? "allgather" : "allgather-native";
  plan.rawChunkCount = info.count;
  plan.inputChunks = 1;
  plan.inPlaceLayout = cocclPipelineInPlaceInputRankChunk;
  plan.inputLayout = cocclPipelineInputContiguous;
  plan.outputLayout = cocclPipelineOutputContiguous;
  plan.agTransport = selectedAgTransport();
  plan.legs[0] = allGatherLeg(
      scope, info.comm, compressor,
      compressor != nullptr ? Compressed : Raw, config);
  plan.legCount = 1;

  cocclPipelineStage stages[kCocclPipelineExplicitStages];
  cocclCollectiveConfig stageConfigs[kCocclPipelineExplicitStages];
  cocclPipelineSpec spec = {};
  NCCLCHECK(runPlan(info, plan, stages, stageConfigs, &spec));
  return cocclRunPipeline(&spec);
}

// Two-shot AllGather: ship the compressed local chunk 1:1 across the node
// boundary, then distribute the (own, remote) pair inside each node. The two
// gather legs leave the chunks in child-comm order, so the trailing decompress
// reorders them to global rank order. The permutation comes from the
// topology-derived tables (see coccl_comm.h): rank arithmetic only matches a
// node-major mapping and misroutes a round-robin one.
ncclResult_t executeTwoShot(const cocclPreparedCall* prepared) {
  const cocclInfo& info = prepared->info;
  if (!uniformHierarchy(info.comm)) return ncclInvalidUsage;

  cocclHierarchicalComms hierarchy;
  NCCLCHECK(cocclCommGetHierarchicalComms(info.comm, &hierarchy));
  // Two-shot exchanges compressed local chunks across the node boundary;
  // use the Inter scope with policy fallback to Default when not configured.
  void* const interCompressor =
      prepared->compressors.get(cocclCompressionScope::Inter);
  const bool intraRaw = agIntraRawEnabled();
  const cocclCollectiveConfig config = agCollectiveConfig();

  cocclPlan plan;
  plan.name = "allgather-twoshot";
  plan.rawChunkCount = info.count;
  plan.inputChunks = 1;
  plan.inPlaceLayout = cocclPipelineInPlaceInputRankChunk;
  plan.inputLayout = cocclPipelineInputContiguous;
  plan.outputLayout = cocclPipelineOutputHierarchicalAllGather;
  plan.inputChunkPosition = hierarchy.inputChunkPosition;
  plan.outputChunkOwner = hierarchy.outputChunkOwner;
  plan.agTransport = selectedAgTransport();
  plan.legs[0] = allGatherLeg(
      cocclCompressionScope::Inter, hierarchy.interComm, interCompressor,
      Compressed, config);
  if (intraRaw) {
    plan.legs[1] = allGatherLeg(
        cocclCompressionScope::Intra, hierarchy.intraComm, nullptr, Raw,
        config);
  } else {
    plan.legs[1] = allGatherLeg(
        cocclCompressionScope::Intra, hierarchy.intraComm, interCompressor,
        Compressed, config);
  }
  plan.legCount = 2;

  cocclPipelineStage stages[kCocclPipelineExplicitStages];
  cocclCollectiveConfig stageConfigs[kCocclPipelineExplicitStages];
  cocclPipelineSpec spec = {};
  NCCLCHECK(runPlan(info, plan, stages, stageConfigs, &spec));

  if (strcmp(legVariant(), "inter") == 0) {
    spec.stageCount = 2;
  } else if (strcmp(legVariant(), "intra") == 0) {
    int secondGather = -1;
    int seen = 0;
    for (int i = 0; i < spec.stageCount; ++i) {
      if (stages[i].kind != cocclPipelineStageAllGather) continue;
      if (++seen == 2) {
        secondGather = i;
        break;
      }
    }
    if (secondGather >= 0) {
      stageConfigs[1] = stageConfigs[secondGather];
      stages[1] = stages[secondGather];
      stages[1].config = &stageConfigs[1];
      spec.stageCount = 2;
    }
  }
  return cocclRunPipeline(&spec);
}

}  // namespace

cocclPipelineSpec cocclBuildAllGatherSpec(
    const cocclInfo& info, cocclAlgorithmKind algorithm, void* compressor,
    ncclComm_t gatherComm, ncclComm_t intraComm,
    cocclPipelineStage* stages, const cocclCollectiveConfig* config) {
  const bool twoShot = algorithm == cocclAlgorithmAllGatherTwoShot;
  const bool intraRaw = twoShot && agIntraRawEnabled();
  const bool encoded = twoShot || compressor != nullptr;
  int stageCount = 0;
  if (encoded) stages[stageCount++] = cocclPipelineCompress(compressor);
  stages[stageCount++] = cocclPipelineAllGather(gatherComm, config);
  if (twoShot) {
    if (intraRaw) stages[stageCount++] = cocclPipelineDecompress();
    stages[stageCount++] = cocclPipelineAllGather(intraComm, config);
    if (!intraRaw) stages[stageCount++] = cocclPipelineDecompress();
  } else if (encoded) {
    stages[stageCount++] = cocclPipelineDecompress();
  }
  return {
      twoShot ? "allgather-twoshot" : encoded ? "allgather" : "allgather-native",
      info.sendbuff, info.recvbuff, info.count, 1,
      info.datatype, info.comm, info.stream, stages, stageCount,
      cocclPipelineInPlaceInputRankChunk,
      cocclPipelineInputContiguous,
      twoShot ? cocclPipelineOutputHierarchicalAllGather
              : cocclPipelineOutputContiguous,
      nullptr,
      nullptr,
      selectedAgTransport()};
}

ncclResult_t cocclExecuteAllGather(const cocclPreparedCall* prepared) {
  switch (prepared->algorithm) {
    case cocclAlgorithmAllGatherOneShot:
      return executeOneShot(prepared);
    case cocclAlgorithmAllGatherTwoShot:
      return executeTwoShot(prepared);
    default:
      return ncclInvalidArgument;
  }
}
