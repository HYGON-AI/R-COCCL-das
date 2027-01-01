// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

#include "compressor_plugin/detail/coccl_compressor_abi.h"
#include <cuda_runtime.h>
#include "core/runtime/coccl_probe_api.h"

#include "checks.h"
#include "comm.h"
#include "core/backend/coccl_backend_collectives.h"
#include "core/compression/coccl_compressor_runtime.h"
#include "core/compression/compress.h"
#include "core/config/coccl_config.h"
#include "core/pipeline/coccl_pipeline.h"
#include "core/pipeline/coccl_plan.h"
#include "core/runtime/coccl_comm.h"
#include "core/tuning/coccl_autotune_pipeline.h"
#include "runtime/coccl_runtime.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

namespace {

constexpr uint32_t kM3SliceBytesAlignment = 32;

bool parseNativeAlgo(const char* text, cocclNativeAlgo* out) {
  if (text == nullptr || text[0] == '\0' || strcasecmp(text, "auto") == 0) {
    *out = cocclNativeAlgo::Auto;
    return true;
  }
  if (strcasecmp(text, "ring") == 0) {
    *out = cocclNativeAlgo::Ring;
    return true;
  }
  if (strcasecmp(text, "tree") == 0) {
    *out = cocclNativeAlgo::Tree;
    return true;
  }
  return false;
}

bool parseTransport(const char* text, cocclAllGatherTransport* out) {
  if (text == nullptr || text[0] == '\0' || strcasecmp(text, "auto") == 0) {
    *out = cocclGetConfig().pipeline.allGatherTransport;
    return true;
  }
  if (strcasecmp(text, "framed_p2p") == 0) {
    *out = cocclAllGatherTransport::FramedP2p;
    return true;
  }
  if (strcasecmp(text, "lmax_pad_ring") == 0) {
    *out = cocclAllGatherTransport::LmaxPadRing;
    return true;
  }
  return false;
}

// Builds the per-stage collective config from a probe leg recipe. The
// agTransport output is resolved for every leg so invalid spellings are
// rejected even on operations that ignore it.
ncclResult_t legConfig(const cocclProbeLegSpec& spec, bool isAllGather,
                       cocclCollectiveConfig* config,
                       cocclAllGatherTransport* transport) {
  *config = cocclResolveCollectiveConfig();
  if (!parseNativeAlgo(spec.nativeAlgo, &config->nativeAlgo)) {
    return ncclInvalidArgument;
  }
  if (!parseTransport(spec.agVarlenTransport, transport)) {
    return ncclInvalidArgument;
  }
  if (spec.agVarlenTransport != nullptr && spec.agVarlenTransport[0] != '\0' &&
      strcasecmp(spec.agVarlenTransport, "auto") != 0) {
    config->agVarlenTransport = *transport;
    config->agVarlenTransportSet = true;
  } else if (isAllGather) {
    config->agVarlenTransport = *transport;
    config->agVarlenTransportSet = true;
  } else {
    config->agVarlenTransport = cocclAllGatherTransport::FramedP2p;
    config->agVarlenTransportSet = false;
  }
  config->rawP2p = spec.rawP2p != 0;
  config->lmaxBreakerRatio =
      spec.lmaxBreakerRatio > 0.0 ? spec.lmaxBreakerRatio : 0.98;
  return ncclSuccess;
}

cocclPlanLeg planLeg(cocclCompressionScope scope, ncclComm_t comm,
                     void* compressor, bool compressed, cocclPlanOp op,
                     bool isReduce, size_t reduceChunks,
                     const cocclCollectiveConfig& config) {
  cocclPlanLeg leg;
  leg.commScope = scope;
  leg.comm = comm;
  leg.compressor = compressor;
  leg.wireState = compressed ? Compressed : Raw;
  leg.op = op;
  leg.isReduce = isReduce;
  leg.reduceChunks = reduceChunks;
  leg.config = config;
  return leg;
}

bool uniformHierarchy(ncclComm_t comm) {
  if (comm == nullptr || comm->nNodes <= 1 || comm->localRanks <= 1 ||
      comm->nRanks != comm->nNodes * comm->localRanks) {
    return false;
  }
  for (int node = 0; node < comm->nNodes; ++node) {
    if (comm->nodeRanks[node].localRanks != comm->localRanks) return false;
  }
  return true;
}

struct CodecShape {
  bool framed = false;
  size_t bound = 0;
  size_t rawBytes = 0;
  size_t stride = 0;
  size_t capacity = 0;
};

ncclResult_t codecShape(void* compressor, const cocclProbeCodecRequest* req,
                        CodecShape* shape) {
  const int typeBytes = ncclTypeSize(req->datatype);
  if (typeBytes <= 0) return ncclInvalidArgument;
  shape->framed = cocclCompressorSupports(
      compressor, cocclCompressorCapabilityFramed);
  if (req->count == 0 ||
      req->count > SIZE_MAX / static_cast<size_t>(typeBytes)) {
    return ncclInvalidArgument;
  }
  shape->rawBytes = req->count * static_cast<size_t>(typeBytes);
  NCCLCHECK(cocclGetCompressorEncodedSizeBound(
      compressor, cocclCompressorOperationCompress, req->count, 1,
      req->datatype, &shape->bound));
  if (shape->framed) {
    // Framed slots must hold at least the raw frame and follow the same
    // 32-byte alignment the autotune profiler uses for chunked frames.
    size_t base = shape->bound > shape->rawBytes ? shape->bound
                                                 : shape->rawBytes;
    if (base > SIZE_MAX - (kM3SliceBytesAlignment - 1)) {
      return ncclInvalidArgument;
    }
    shape->stride =
        (base + (kM3SliceBytesAlignment - 1)) & ~(size_t)(kM3SliceBytesAlignment - 1);
    shape->capacity = req->scratchBytes > shape->stride
        ? req->scratchBytes : shape->stride;
  } else {
    shape->stride = 0;
    shape->capacity = req->scratchBytes > shape->bound
        ? req->scratchBytes : shape->bound;
  }
  return ncclSuccess;
}

ncclResult_t runCodecQuery(void* compressor, const cocclProbeCodecRequest* req,
                           cocclProbeCodecResult* out) {
  if (compressor == nullptr) return ncclInvalidArgument;
  CodecShape shape;
  NCCLCHECK(codecShape(compressor, req, &shape));
  out->encodedSizeBound = shape.framed ? shape.stride : shape.bound;
  out->metadataBytes =
      shape.framed ? sizeof(cocclCompressorFrameMetadata) : 0;
  return ncclSuccess;
}

ncclResult_t runCodecCompress(ncclComm_t comm, void* compressor,
                              const cocclProbeCodecRequest* req,
                              cocclProbeCodecResult* out) {
  if (compressor == nullptr || req->input == nullptr ||
      req->output == nullptr) {
    return ncclInvalidArgument;
  }
  CodecShape shape;
  NCCLCHECK(codecShape(compressor, req, &shape));
  cocclCompressorFrameMetadata* metadata = nullptr;
  if (shape.framed) {
    if (req->metadataBuf == nullptr) return ncclInvalidArgument;
    metadata = static_cast<cocclCompressorFrameMetadata*>(req->metadataBuf);
  }
  CUDACHECK(cudaSetDevice(comm->cudaDev));
  const cocclCompressorView input = {
      const_cast<void*>(req->input), shape.rawBytes, shape.rawBytes,
      req->count, 1, req->datatype, nullptr, 0};
  cocclCompressorView output = {
      req->output, shape.capacity, 0, 0, 1, ncclInt8, metadata, shape.stride};
  NCCLCHECK(ncclCompress(compressor, input, &output, comm->rank,
                         req->stream));
  out->encodedSizeBound = shape.bound;
  out->encodedBytes = output.bytes;
  out->metadataBytes = 0;
  out->encoding = output.datatype == COCCL_COMPRESSOR_RAW_PASSTHROUGH
      ? cocclCompressorFrameRaw : cocclCompressorFrameEncoded;
  if (req->readEncodedBytes != 0 && shape.framed) {
    CUDACHECK(cudaStreamSynchronize(req->stream));
    cocclCompressorFrameMetadata hostMetadata = {};
    CUDACHECK(cudaMemcpy(&hostMetadata, metadata, sizeof(hostMetadata),
                         cudaMemcpyDeviceToHost));
    out->encodedBytes = static_cast<size_t>(hostMetadata.payloadBytes);
    out->metadataBytes = sizeof(hostMetadata);
    out->encoding = static_cast<int>(hostMetadata.encoding);
  }
  return ncclSuccess;
}

ncclResult_t runCodecDecompress(ncclComm_t comm, void* compressor,
                                const cocclProbeCodecRequest* req,
                                cocclProbeCodecResult* out) {
  if (compressor == nullptr || req->input == nullptr ||
      req->output == nullptr) {
    return ncclInvalidArgument;
  }
  CodecShape shape;
  NCCLCHECK(codecShape(compressor, req, &shape));
  cocclCompressorFrameMetadata* metadata = nullptr;
  if (shape.framed) {
    if (req->metadataBuf == nullptr) return ncclInvalidArgument;
    metadata = static_cast<cocclCompressorFrameMetadata*>(req->metadataBuf);
  }
  const size_t encodedBytes = shape.framed ? shape.stride : shape.bound;
  CUDACHECK(cudaSetDevice(comm->cudaDev));
  const cocclCompressorView input = {
      const_cast<void*>(req->input), encodedBytes, encodedBytes, encodedBytes,
      1, ncclInt8, metadata, shape.stride};
  cocclCompressorView output = {
      req->output, shape.rawBytes, 0, req->count, 1, req->datatype, nullptr,
      0};
  NCCLCHECK(ncclDecompress(compressor, input, &output, req->stream));
  out->encodedSizeBound = shape.bound;
  out->encodedBytes = encodedBytes;
  out->metadataBytes = 0;
  out->encoding = 0;
  return ncclSuccess;
}

}  // namespace

extern "C" {

ncclResult_t cocclProbeGetSubComms(ncclComm_t comm,
                                   cocclProbeSubComms* out) {
  if (comm == nullptr || out == nullptr) return ncclInvalidArgument;
  *out = {};
  cocclHierarchicalComms hierarchy;
  NCCLCHECK(cocclCommGetHierarchicalComms(comm, &hierarchy));
  out->intraComm = hierarchy.intraComm;
  out->interComm = hierarchy.interComm;
  out->nNodes = hierarchy.nNodes;
  out->ranksPerNode = hierarchy.ranksPerNode;
  out->rank = comm->rank;
  out->nRanks = comm->nRanks;
  return ncclSuccess;
}

ncclResult_t cocclProbeResetPlanCaches(ncclComm_t comm) {
  if (comm == nullptr) return ncclInvalidArgument;
  ncclResult_t result = ncclSuccess;
  cocclHierarchicalComms hierarchy;
  if (cocclCommPeekHierarchicalComms(comm, &hierarchy)) {
    if (hierarchy.intraComm != nullptr && hierarchy.intraComm != comm) {
      cocclAutotunePipelineCommDestroy(hierarchy.intraComm);
      const ncclResult_t intra = cocclPipelineCommDestroy(hierarchy.intraComm);
      if (result == ncclSuccess) result = intra;
    }
    if (hierarchy.interComm != nullptr && hierarchy.interComm != comm) {
      cocclAutotunePipelineCommDestroy(hierarchy.interComm);
      const ncclResult_t inter = cocclPipelineCommDestroy(hierarchy.interComm);
      if (result == ncclSuccess) result = inter;
    }
  }
  // Never destroy the owning communicator itself; only its plan caches.
  cocclAutotunePipelineCommDestroy(comm);
  const ncclResult_t own = cocclPipelineCommDestroy(comm);
  if (result == ncclSuccess) result = own;
  return result;
}

ncclResult_t cocclProbeEnqueueWithPlan(const cocclProbeCall* call,
                                       const cocclProbePlan* plan) {
  if (call == nullptr || plan == nullptr || call->comm == nullptr) {
    return ncclInvalidArgument;
  }
  if (call->op < 0 || call->op > 3) return ncclInvalidArgument;
  if (plan->mode < 0 || plan->mode > 2) return ncclInvalidArgument;
  if (plan->depth < 1 || plan->ringSlots < 1) return ncclInvalidArgument;
  CUDACHECK(cudaSetDevice(call->comm->cudaDev));

  // Probe calls already run inside COCCL; keep the native bypass active for
  // the direct native path (mode 0) and uncompressed pipeline legs alike.
  cocclCallerGuardScope callerGuard;

  cocclInfo info;
  info.sendbuff = call->sendbuff;
  info.recvbuff = call->recvbuff;
  info.count = call->count;
  info.datatype = call->datatype;
  info.op = call->redOp;
  info.comm = call->comm;
  info.stream = call->stream;
  switch (call->op) {
    case 0: info.operation = cocclOperation::AllGather; break;
    case 1: info.operation = cocclOperation::ReduceScatter; break;
    case 2: info.operation = cocclOperation::AllReduce; break;
    default: info.operation = cocclOperation::AllToAll; break;
  }

  const bool isAllGather = call->op == 0;
  cocclCollectiveConfig interConfig;
  cocclAllGatherTransport interTransport =
      cocclAllGatherTransport::FramedP2p;
  NCCLCHECK(legConfig(plan->interLeg, isAllGather, &interConfig,
                      &interTransport));
  cocclCollectiveConfig intraConfig;
  cocclAllGatherTransport intraTransport =
      cocclAllGatherTransport::FramedP2p;
  NCCLCHECK(legConfig(plan->intraLeg, isAllGather, &intraConfig,
                      &intraTransport));

  // Native mode bypasses the plan compiler and pipeline entirely.
  if (plan->mode == 0) {
    switch (call->op) {
      case 0:
        return cocclBackendAllGather(call->sendbuff, call->recvbuff,
                                     call->count, call->datatype, call->comm,
                                     call->stream, &interConfig);
      case 1:
        return cocclBackendReduceScatter(
            call->sendbuff, call->recvbuff, call->count, call->datatype,
            call->redOp, call->comm, call->stream, &interConfig);
      case 2:
        return cocclBackendAllReduce(
            call->sendbuff, call->recvbuff, call->count, call->datatype,
            call->redOp, call->comm, call->stream, &interConfig);
      default:
        return cocclBackendAllToAll(call->sendbuff, call->recvbuff,
                                    call->count, call->datatype, call->comm,
                                    call->stream, &interConfig);
    }
  }

  ncclComm_t comm = call->comm;
  void* interCompressor = nullptr;
  NCCLCHECK(cocclResolveNamedCompressor(
      comm, plan->interLeg.compressorName, &interCompressor));
  void* intraCompressor = nullptr;
  NCCLCHECK(cocclResolveNamedCompressor(
      comm, plan->intraLeg.compressorName, &intraCompressor));

  const bool twoShot = plan->mode == 2;
  cocclPlan pipelinePlan;
  pipelinePlan.rawChunkCount = call->count;
  pipelinePlan.inputChunks = 1;
  pipelinePlan.inPlaceLayout = cocclPipelineInPlaceInputRankChunk;
  pipelinePlan.inputLayout = cocclPipelineInputContiguous;
  pipelinePlan.outputLayout = cocclPipelineOutputContiguous;
  pipelinePlan.agTransport = interTransport;
  pipelinePlan.sliceBytes = plan->sliceBytes;
  pipelinePlan.ringSlots = plan->ringSlots;

  auto setLeg = [&](int index, cocclCompressionScope scope, ncclComm_t legComm,
                    void* compressor, cocclPlanOp op, bool isReduce,
                    size_t reduceChunks, const cocclCollectiveConfig& config) {
    pipelinePlan.legs[index] = planLeg(
        scope, legComm, compressor, compressor != nullptr, op, isReduce,
        reduceChunks, config);
  };

  const size_t nRanks = static_cast<size_t>(comm->nRanks);
  if (nRanks == 0) return ncclInvalidArgument;

  if (!twoShot) {
    switch (call->op) {
      case 0: {
        const cocclCompressionScope scope = comm->nNodes == 1
            ? cocclCompressionScope::Intra : cocclCompressionScope::Default;
        pipelinePlan.name = "allgather-oneshot-probe";
        pipelinePlan.rawChunkCount = call->count;
        pipelinePlan.inputChunks = 1;
        pipelinePlan.inPlaceLayout = cocclPipelineInPlaceInputRankChunk;
        pipelinePlan.outputLayout = cocclPipelineOutputContiguous;
        setLeg(0, scope, comm, interCompressor, AG, false, 0, interConfig);
        pipelinePlan.legCount = 1;
        break;
      }
      case 1: {
        const cocclCompressionScope scope = comm->nNodes == 1
            ? cocclCompressionScope::Intra : cocclCompressionScope::Default;
        pipelinePlan.name = "reducescatter-oneshot-probe";
        pipelinePlan.rawChunkCount = call->count;
        pipelinePlan.inputChunks = nRanks;
        pipelinePlan.inPlaceLayout = cocclPipelineInPlaceOutputRankChunk;
        pipelinePlan.outputLayout = cocclPipelineOutputContiguous;
        const cocclPlanOp rsOp = interCompressor != nullptr ? A2A : RS;
        setLeg(0, scope, comm, interCompressor, rsOp, true, nRanks,
               interConfig);
        pipelinePlan.legCount = 1;
        break;
      }
      case 2: {
        if (call->count % nRanks != 0) return ncclInvalidArgument;
        const cocclCompressionScope scope = comm->nNodes == 1
            ? cocclCompressionScope::Intra : cocclCompressionScope::Default;
        pipelinePlan.name = "allreduce-oneshot-probe";
        pipelinePlan.rawChunkCount = call->count / nRanks;
        pipelinePlan.inputChunks = nRanks;
        pipelinePlan.inPlaceLayout = cocclPipelineInPlaceSameBuffer;
        pipelinePlan.outputLayout = cocclPipelineOutputContiguous;
        setLeg(0, scope, comm, interCompressor, AG, true, nRanks,
               interConfig);
        pipelinePlan.legCount = 1;
        break;
      }
      default: {
        const cocclCompressionScope scope = comm->nNodes == 1
            ? cocclCompressionScope::Intra : cocclCompressionScope::Default;
        pipelinePlan.name = "alltoall-oneshot-probe";
        pipelinePlan.rawChunkCount = call->count;
        pipelinePlan.inputChunks = nRanks;
        pipelinePlan.inPlaceLayout = cocclPipelineInPlaceSameBuffer;
        pipelinePlan.outputLayout = cocclPipelineOutputContiguous;
        setLeg(0, scope, comm, interCompressor, A2A, false, 0, interConfig);
        pipelinePlan.legCount = 1;
        break;
      }
    }
  } else {
    switch (call->op) {
      case 0: {
        if (!uniformHierarchy(comm)) return ncclInvalidUsage;
        cocclHierarchicalComms hierarchy;
        NCCLCHECK(cocclCommGetHierarchicalComms(comm, &hierarchy));
        pipelinePlan.name = "allgather-twoshot-probe";
        pipelinePlan.rawChunkCount = call->count;
        pipelinePlan.inputChunks = 1;
        pipelinePlan.inPlaceLayout = cocclPipelineInPlaceInputRankChunk;
        pipelinePlan.outputLayout =
            cocclPipelineOutputHierarchicalAllGather;
        pipelinePlan.inputChunkPosition = hierarchy.inputChunkPosition;
        pipelinePlan.outputChunkOwner = hierarchy.outputChunkOwner;
        setLeg(0, cocclCompressionScope::Inter, hierarchy.interComm,
               interCompressor, AG, false, 0, interConfig);
        setLeg(1, cocclCompressionScope::Intra, hierarchy.intraComm,
               intraCompressor, AG, false, 0, intraConfig);
        pipelinePlan.legCount = 2;
        break;
      }
      case 1: {
        if (!uniformHierarchy(comm)) return ncclInvalidUsage;
        if (comm->localRanks <= 0 ||
            comm->nRanks % comm->localRanks != 0) {
          return ncclInvalidArgument;
        }
        cocclHierarchicalComms hierarchy;
        NCCLCHECK(cocclCommGetHierarchicalComms(comm, &hierarchy));
        pipelinePlan.name = "reducescatter-twoshot-probe";
        pipelinePlan.rawChunkCount = call->count;
        pipelinePlan.inputChunks = nRanks;
        pipelinePlan.inPlaceLayout = cocclPipelineInPlaceOutputRankChunk;
        pipelinePlan.inputLayout =
            cocclPipelineInputHierarchicalSwizzle;
        pipelinePlan.outputLayout = cocclPipelineOutputContiguous;
        pipelinePlan.inputChunkPosition = hierarchy.inputChunkPosition;
        pipelinePlan.outputChunkOwner = hierarchy.outputChunkOwner;
        const cocclPlanOp intraOp =
            intraCompressor != nullptr ? A2A : RS;
        const cocclPlanOp interOp =
            interCompressor != nullptr ? A2A : RS;
        setLeg(0, cocclCompressionScope::Intra, hierarchy.intraComm,
               intraCompressor, intraOp, true,
               static_cast<size_t>(hierarchy.intraComm->nRanks),
               intraConfig);
        setLeg(1, cocclCompressionScope::Inter, hierarchy.interComm,
               interCompressor, interOp, true,
               static_cast<size_t>(hierarchy.interComm->nRanks),
               interConfig);
        pipelinePlan.legCount = 2;
        break;
      }
      case 2: {
        if (call->count % nRanks != 0) return ncclInvalidArgument;
        const cocclCompressionScope scope = comm->nNodes == 1
            ? cocclCompressionScope::Intra : cocclCompressionScope::Default;
        pipelinePlan.name = "allreduce-twoshot-probe";
        pipelinePlan.rawChunkCount = call->count / nRanks;
        pipelinePlan.inputChunks = nRanks;
        pipelinePlan.inPlaceLayout = cocclPipelineInPlaceSameBuffer;
        pipelinePlan.outputLayout = cocclPipelineOutputContiguous;
        const cocclPlanOp arInterOp =
            interCompressor != nullptr ? A2A : RS;
        const bool useIntraLeg =
            plan->intraLeg.compressorName != nullptr ||
            plan->intraLeg.agVarlenTransport != nullptr ||
            plan->intraLeg.nativeAlgo != nullptr;
        setLeg(0, scope, comm, interCompressor, arInterOp, true, nRanks,
               interConfig);
        setLeg(1, scope, comm,
               useIntraLeg ? intraCompressor : interCompressor, AG, false, 0,
               useIntraLeg ? intraConfig : interConfig);
        pipelinePlan.legCount = 2;
        break;
      }
      default:
        // AllToAll has no two-shot decomposition.
        return ncclInvalidArgument;
    }
  }

  cocclPipelineStage stages[kCocclPipelineExplicitStages];
  cocclCollectiveConfig stageConfigs[kCocclPipelineExplicitStages];
  cocclPipelineSpec spec = {};
  cocclFallbackReason reason = cocclFallbackCount;
  NCCLCHECK(cocclCompilePlanToPipelineSpec(
      info, pipelinePlan, stages, kCocclPipelineExplicitStages, stageConfigs,
      &spec, &reason));
  spec.depth = plan->depth;
  spec.ringSlots = plan->ringSlots;
  spec.sliceBytes = plan->sliceBytes;
  return cocclRunPipeline(&spec);
}

ncclResult_t cocclProbeRunCodec(ncclComm_t comm,
                                const cocclProbeCodecRequest* req,
                                cocclProbeCodecResult* out) {
  if (comm == nullptr || req == nullptr || out == nullptr) {
    return ncclInvalidArgument;
  }
  if (req->action < 0 || req->action > 2) return ncclInvalidArgument;
  *out = {};
  void* compressor = nullptr;
  NCCLCHECK(cocclResolveNamedCompressor(comm, req->compressorName,
                                        &compressor));
  switch (req->action) {
    case 0:
      return runCodecQuery(compressor, req, out);
    case 1:
      return runCodecCompress(comm, compressor, req, out);
    default:
      return runCodecDecompress(comm, compressor, req, out);
  }
}

}  // extern "C"
