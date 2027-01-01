#include "core/pipeline/coccl_pipeline_internal.h"

#include "checks.h"
#include "collectives.h"
#include "comm.h"
#include "core/compression/compress.h"
#include "core/pipeline/coccl_pipeline_layout.h"
#include "debug.h"
#include "runtime/coccl_runtime.h"

#include <math.h>
#include <stdlib.h>

#include <atomic>

namespace {

cocclAllGatherTransport stageAgTransport(
    const cocclPipelineStage& stage, const cocclPipelineSpec* spec,
    cocclAllGatherTransport fallback) {
  if (stage.config != nullptr &&
      (stage.config->agVarlenTransportSet ||
       stage.config->agVarlenTransport !=
           cocclAllGatherTransport::FramedP2p)) {
    return stage.config->agVarlenTransport;
  }
  if (spec != nullptr) return spec->agTransport;
  return fallback;
}
bool buffersOverlap(const void* first, size_t firstBytes,
                    const void* second, size_t secondBytes) {
  const uintptr_t firstBegin = reinterpret_cast<uintptr_t>(first);
  const uintptr_t secondBegin = reinterpret_cast<uintptr_t>(second);
  return firstBegin < secondBegin + secondBytes &&
      secondBegin < firstBegin + firstBytes;
}

ncclResult_t ensureFrameMetadataCapacity(
    cocclPipelineFrameResources* resources, int slot, size_t frames) {
  if (resources == nullptr || slot < 0 || slot >= kCocclMaxRingSlots) {
    return ncclInvalidArgument;
  }
  if (resources->metadataCapacity[slot] >= frames) return ncclSuccess;
  const size_t bytes =
      frames * sizeof(cocclCompressorFrameMetadata);
  cocclCompressorFrameMetadata* sendMetadata = nullptr;
  cocclCompressorFrameMetadata* recvMetadata = nullptr;
  CUDACHECK(cudaHostAlloc(
      reinterpret_cast<void**>(&sendMetadata), bytes,
      cudaHostAllocPortable));
  const cudaError_t recvResult = cudaHostAlloc(
      reinterpret_cast<void**>(&recvMetadata), bytes,
      cudaHostAllocPortable);
  if (recvResult != cudaSuccess) {
    (void)cudaFreeHost(sendMetadata);
    return ncclUnhandledCudaError;
  }
  if (resources->sendMetadata[slot] != nullptr) {
    (void)cudaFreeHost(resources->sendMetadata[slot]);
  }
  if (resources->recvMetadata[slot] != nullptr) {
    (void)cudaFreeHost(resources->recvMetadata[slot]);
  }
  resources->sendMetadata[slot] = sendMetadata;
  resources->recvMetadata[slot] = recvMetadata;
  resources->metadataCapacity[slot] = frames;
  return ncclSuccess;
}

ncclResult_t ensureFrameExchangeCapacity(
    cocclPipelineFrameResources* resources, int slot, size_t count) {
  if (resources == nullptr || slot < 0 || slot >= kCocclMaxRingSlots) {
    return ncclInvalidArgument;
  }
  if (resources->exchangeCapacity[slot] >= count) return ncclSuccess;
  void* storage = realloc(resources->exchanges[slot],
                          count * sizeof(cocclFrameExchange));
  if (storage == nullptr) return ncclSystemError;
  resources->exchanges[slot] = static_cast<cocclFrameExchange*>(storage);
  resources->exchangeCapacity[slot] = count;
  return ncclSuccess;
}

int stageRingSlot(const cocclPipelineStageContext* context) {
  if (context == nullptr || context->frameResources == nullptr ||
      context->ringSlot < 0 || context->ringSlot >= kCocclMaxRingSlots) {
    return -1;
  }
  return context->ringSlot;
}

ncclResult_t synchronizeMetadataCopy(cocclPipelineFrameResources* resources,
                                     int slot, cudaStream_t stream) {
  if (resources == nullptr || slot < 0 || slot >= kCocclMaxRingSlots) {
    return ncclInvalidArgument;
  }
  CUDACHECK(cudaEventRecord(resources->evMetaCopy[slot], stream));
  CUDACHECK(cudaEventSynchronize(resources->evMetaCopy[slot]));
  return ncclSuccess;
}

constexpr size_t kLmaxPadAlignment = 32;

bool agBreakerTraceEnabled() {
  const char* value = getenv("COCCL_PIPELINE_TRACE");
  return value != nullptr && value[0] != '\0' && value[0] != '0';
}

std::atomic<uint64_t> agBreakerCount{0};

size_t alignUpLmax(size_t value) {
  if (value > SIZE_MAX - (kLmaxPadAlignment - 1)) return 0;
  return (value + (kLmaxPadAlignment - 1)) &
      ~(kLmaxPadAlignment - 1);
}

// Configurable breaker (default 0.98): wireSlotBytes >= floor(raw * ratio).
// Keep the exact M1 integer arithmetic for the default 0.98 threshold.
bool lmaxBreakerTriggered(size_t wireSlotBytes, size_t rawSliceBytes,
                          double ratio) {
  if (rawSliceBytes == 0) return false;
  if (!(ratio > 0.0) || ratio > 1.0) ratio = 0.98;
  if (ratio == 0.98) {
    const size_t twoPercentCeil =
        rawSliceBytes / 50 + (rawSliceBytes % 50 != 0 ? 1 : 0);
    const size_t threshold = rawSliceBytes - twoPercentCeil;
    return wireSlotBytes >= threshold;
  }
  const long double threshold =
      floor((long double)rawSliceBytes * (long double)ratio);
  return (long double)wireSlotBytes >= threshold;
}

ncclResult_t ensureLmaxScratch(cocclPipelineFrameResources* resources,
                               int slot) {
  if (resources == nullptr || slot < 0 || slot >= kCocclMaxRingSlots) {
    return ncclInvalidUsage;
  }
  if (resources->lmaxScratch[slot] == nullptr) {
    CUDACHECK(cudaMalloc(
        reinterpret_cast<void**>(&resources->lmaxScratch[slot]),
        sizeof(uint64_t)));
  }
  if (resources->lmaxHost[slot] == nullptr) {
    CUDACHECK(cudaHostAlloc(
        reinterpret_cast<void**>(&resources->lmaxHost[slot]),
        sizeof(uint64_t), cudaHostAllocPortable));
  }
  return ncclSuccess;
}

ncclResult_t ensureLmaxExpandCapacity(cocclPipelineFrameResources* resources,
                                      int slot, size_t bytes) {
  if (resources == nullptr || slot < 0 || slot >= kCocclMaxRingSlots ||
      bytes == 0) {
    return ncclInvalidUsage;
  }
  if (resources->lmaxExpandCapacityBytes[slot] >= bytes) return ncclSuccess;
  // Do not drain the stream: retire the old allocation and free it at
  // communicator teardown after all queued codec work has completed.
  if (resources->lmaxExpandBuf[slot] != nullptr) {
    resources->lmaxExpandRetired[slot].push_back(
        resources->lmaxExpandBuf[slot]);
    resources->lmaxExpandBuf[slot] = nullptr;
    resources->lmaxExpandCapacityBytes[slot] = 0;
  }
  CUDACHECK(cudaMalloc(
      reinterpret_cast<void**>(&resources->lmaxExpandBuf[slot]), bytes));
  resources->lmaxExpandCapacityBytes[slot] = bytes;
  return ncclSuccess;
}

ncclResult_t globalLmaxPayload(const cocclPipelineStageContext* context,
                               uint64_t localMax, uint64_t* globalMax,
                               const cocclCollectiveConfig* config,
                               cudaStream_t stream) {
  const int slot = stageRingSlot(context);
  if (context->ownerComm == nullptr || slot < 0) {
    return ncclInvalidUsage;
  }
  cocclPipelineFrameResources* resources = context->frameResources;
  NCCLCHECK(ensureLmaxScratch(resources, slot));
  uint64_t* scratch = resources->lmaxScratch[slot];
  uint64_t* result = resources->lmaxHost[slot];
  NCCLCHECK(cocclCopyHostToDeviceSafeSlot(
      scratch, &localMax, sizeof(localMax), stream, slot));
  NCCLCHECK(cocclBackendAllReduce(
      scratch, scratch, 1, ncclUint64, ncclMax, context->ownerComm, stream,
      config));
  NCCLCHECK(cocclCopyDeviceToHostSafeSlot(
      result, scratch, sizeof(*result), stream, slot));
  NCCLCHECK(synchronizeMetadataCopy(resources, slot, stream));
  *globalMax = *result;
  return ncclSuccess;
}

ncclResult_t readAgOutputMetadata(
    const cocclPipelineStageContext* context, const cocclPipelineEdge* edge,
    const cocclPipelineStageOutput* output, size_t outputFrames,
    uint64_t* maxPayload, cudaStream_t stream) {
  const int slot = stageRingSlot(context);
  if (slot < 0 || output->frameMetadata == nullptr ||
      edge->frameStrideBytes == 0 || outputFrames == 0 ||
      outputFrames > SIZE_MAX / sizeof(cocclCompressorFrameMetadata)) {
    return ncclInvalidUsage;
  }
  cocclPipelineFrameResources* resources = context->frameResources;
  NCCLCHECK(ensureFrameMetadataCapacity(resources, slot, outputFrames));
  NCCLCHECK(cocclCopyDeviceToHostSafeSlot(
      resources->recvMetadata[slot], output->frameMetadata,
      outputFrames * sizeof(cocclCompressorFrameMetadata), stream, slot));
  NCCLCHECK(synchronizeMetadataCopy(resources, slot, stream));
  uint64_t maxValue = 0;
  for (size_t i = 0; i < outputFrames; ++i) {
    const cocclCompressorFrameMetadata& metadata =
        resources->recvMetadata[slot][i];
    if (!cocclFrameMetadataValid(metadata, edge->frameStrideBytes)) {
      WARN("COCCL lmax_pad_ring invalid frame metadata: idx=%zu payload=%llu "
           "encoding=%u stride=%zu frames=%zu",
           i, (unsigned long long)metadata.payloadBytes, metadata.encoding,
           edge->frameStrideBytes, outputFrames);
      return ncclInvalidUsage;
    }
    if (metadata.payloadBytes > maxValue) maxValue = metadata.payloadBytes;
  }
  *maxPayload = maxValue;
  return ncclSuccess;
}

ncclResult_t runAllGatherRaw(const cocclPipelineStageContext* context,
                             const cocclPipelineStage* stage,
                             cocclPipelineEdge* edge,
                             const cocclPipelineStageOutput* output,
                             cudaStream_t stream) {
  if (stage->comm == nullptr || stage->comm->nRanks <= 0 ||
      context->rawSliceBytes == 0) {
    return ncclInvalidUsage;
  }
  const size_t ranks = (size_t)stage->comm->nRanks;
  const void* source = nullptr;
  size_t inputFrames = 0;
  if (edge->rawPassthrough) {
    if (edge->ptr == nullptr || edge->logicalChunks == 0) {
      return ncclInvalidUsage;
    }
    source = edge->ptr;
    inputFrames = edge->logicalChunks;
  } else {
    if (context->pipelineSpec == nullptr ||
        context->pipelineSpec->inputChunks != 1 ||
        context->inputLayout != cocclPipelineInputContiguous ||
        context->rawInputSlice == nullptr) {
      return ncclInvalidUsage;
    }
    source = context->rawInputSlice;
    inputFrames = 1;
  }
  size_t sendBytes = 0;
  size_t outFrames = 0;
  size_t outBytes = 0;
  if (!cocclPipelineCheckedMultiply(
          inputFrames, context->rawSliceBytes, &sendBytes) ||
      !cocclPipelineCheckedMultiply(inputFrames, ranks, &outFrames) ||
      !cocclPipelineCheckedMultiply(sendBytes, ranks, &outBytes) ||
      outBytes > output->capacityBytes) {
    return ncclInvalidUsage;
  }
  NCCLCHECK(cocclBackendAllGather(
      source, output->ptr, sendBytes, ncclUint8, stage->comm, stream,
      stage->config));
  size_t totalElements = 0;
  if (!cocclPipelineCheckedMultiply(
          context->rawSliceCount, outFrames, &totalElements)) {
    return ncclInvalidUsage;
  }
  edge->ptr = output->ptr;
  edge->bytes = outBytes;
  edge->totalElements = totalElements;
  edge->datatype = context->rawDatatype;
  edge->logicalChunks = outFrames;
  edge->compressor = nullptr;
  edge->frameMetadata = nullptr;
  edge->frameStrideBytes = 0;
  edge->lmaxWireSlotBytes = context->rawSliceBytes;
  edge->rawPassthrough = true;
  return ncclSuccess;
}

ncclResult_t runAllGatherLmax(const cocclPipelineStageContext* context,
                              const cocclPipelineStage* stage,
                              cocclPipelineEdge* edge,
                              const cocclPipelineStageOutput* output,
                              cudaStream_t stream) {
  if (stage->comm == nullptr || stage->comm->nRanks <= 0 ||
      edge->frameMetadata == nullptr || output->frameMetadata == nullptr ||
      context->frameResources == nullptr || context->rawSliceBytes == 0) {
    return ncclInvalidUsage;
  }
  const size_t ranks = (size_t)stage->comm->nRanks;
  size_t outputFrames = 0;
  size_t metadataBytes = 0;
  if (!cocclPipelineCheckedMultiply(
          edge->logicalChunks, ranks, &outputFrames) ||
      !cocclPipelineCheckedMultiply(
          edge->logicalChunks, sizeof(cocclCompressorFrameMetadata),
          &metadataBytes)) {
    return ncclInvalidUsage;
  }
  // Step 1: gather every frame's metadata over the stage comm. On a twoshot
  // second leg, the first leg already validated all frames and fixed a
  // globally consistent wire slot, so skip the host read-back/sync here and
  // keep both AllGather hops in flight asynchronously; the GPU metadata AG
  // above is stream-ordered before the following decompress stage.
  NCCLCHECK(cocclBackendAllGather(
      edge->frameMetadata, output->frameMetadata, metadataBytes, ncclUint8,
      stage->comm, stream, stage->config));

  size_t wireSlotBytes = 0;
  if (edge->lmaxWireSlotBytes != 0) {
    wireSlotBytes = edge->lmaxWireSlotBytes;
    if (wireSlotBytes > edge->frameStrideBytes) {
      WARN("COCCL lmax_pad_ring carried wireSlot exceeds frameStride: "
           "wireSlot=%zu frameStride=%zu",
           wireSlotBytes, edge->frameStrideBytes);
      return ncclInvalidUsage;
    }
  } else {
    uint64_t maxPayload = 0;
    NCCLCHECK(readAgOutputMetadata(
        context, edge, output, outputFrames, &maxPayload, stream));
    uint64_t globalMax = maxPayload;
    // Twoshot (or any multi-AG pipeline): inter AG only sees one lane, so all
    // ranks must agree on the world max before choosing the shared slot.
    if (context->multiAllGatherStages) {
      NCCLCHECK(globalLmaxPayload(context, maxPayload, &globalMax,
                                  stage->config, stream));
      if (globalMax < maxPayload) globalMax = maxPayload;
    }
    if (globalMax > SIZE_MAX - (kLmaxPadAlignment - 1)) {
      return ncclInvalidUsage;
    }
    wireSlotBytes = alignUpLmax((size_t)globalMax);
    if (wireSlotBytes == 0) return ncclInvalidUsage;
    if (wireSlotBytes > edge->frameStrideBytes) {
      wireSlotBytes = edge->frameStrideBytes;
    }
  }

  // Step 2: 0.98 incompressible breaker. All ranks see the same wireSlot and
  // rawSliceBytes, so they take the same branch.
  const double breakerRatio = stage->config != nullptr
      ? stage->config->lmaxBreakerRatio : 0.98;
  if (edge->lmaxWireSlotBytes == 0 &&
      lmaxBreakerTriggered(wireSlotBytes, context->rawSliceBytes,
                           breakerRatio)) {
    const uint64_t count = agBreakerCount.fetch_add(1) + 1;
    if (agBreakerTraceEnabled()) {
      WARN("COCCL lmax_pad_ring breaker raw_passthrough count=%llu "
           "wireSlot=%zu rawSlice=%zu ranks=%d",
           (unsigned long long)count, wireSlotBytes, context->rawSliceBytes,
           stage->comm->nRanks);
    }
    size_t rawOutBytes = 0;
    const bool rawFallbackSafe =
        context->pipelineSpec != nullptr &&
        context->pipelineSpec->inputChunks == 1 &&
        context->inputLayout == cocclPipelineInputContiguous &&
        context->rawInputSlice != nullptr &&
        edge->logicalChunks == 1 &&
        edge->frameStrideBytes >= context->rawSliceBytes &&
        cocclPipelineCheckedMultiply(
            context->rawSliceBytes, outputFrames, &rawOutBytes) &&
        output->capacityBytes >= rawOutBytes;
    if (rawFallbackSafe) {
      return runAllGatherRaw(context, stage, edge, output, stream);
    }
    // Original input cannot be replayed safely: keep the compressed path but
    // still only transmit wireSlotBytes (never more than frameStrideBytes);
    // all-RAW frames have wireSlot >= rawSliceBytes and pass through the
    // single batched decoder unchanged.
  }
  if (edge->lmaxWireSlotBytes == 0 && agBreakerTraceEnabled()) {
    WARN("COCCL lmax_pad_ring compressed wireSlot=%zu rawSlice=%zu ranks=%d",
         wireSlotBytes, context->rawSliceBytes, stage->comm->nRanks);
  }

  // Step 3: zero-copy native multi-ring AllGather of the tightly packed wire
  // slots. Single local frame is already at offset 0; a later twoshot leg
  // receives frames packed at wireSlotBytes stride from the previous leg.
  size_t sendBytes = 0;
  if (edge->logicalChunks == 1) {
    sendBytes = wireSlotBytes;
    if (sendBytes > edge->frameStrideBytes) return ncclInvalidUsage;
  } else {
    if (edge->frameStrideBytes != wireSlotBytes ||
        !cocclPipelineCheckedMultiply(
            edge->logicalChunks, wireSlotBytes, &sendBytes)) {
      return ncclInvalidUsage;
    }
  }
  size_t outBytes = 0;
  if (!cocclPipelineCheckedMultiply(sendBytes, ranks, &outBytes) ||
      outBytes > output->capacityBytes) {
    return ncclInvalidUsage;
  }
  NCCLCHECK(cocclBackendAllGather(
      edge->ptr, output->ptr, sendBytes, ncclInt8, stage->comm, stream,
      stage->config));

  edge->ptr = output->ptr;
  edge->frameStrideBytes = wireSlotBytes;
  edge->bytes = outBytes;
  edge->totalElements = outBytes;
  edge->logicalChunks = outputFrames;
  edge->frameMetadata = output->frameMetadata;
  edge->datatype = ncclInt8;
  edge->lmaxWireSlotBytes = wireSlotBytes;
  edge->rawPassthrough = false;
  return ncclSuccess;
}

ncclResult_t readFrameMetadata(
    const cocclPipelineStageContext* context,
    const cocclPipelineEdge* edge,
    const cocclPipelineStageOutput* output, size_t outputFrames,
    cudaStream_t stream) {
  const int slot = stageRingSlot(context);
  if (slot < 0) return ncclInvalidUsage;
  const size_t capacity = edge->logicalChunks > outputFrames
      ? edge->logicalChunks : outputFrames;
  cocclPipelineFrameResources* resources = context->frameResources;
  NCCLCHECK(ensureFrameMetadataCapacity(resources, slot, capacity));
  NCCLCHECK(cocclCopyDeviceToHostSafeSlot(
      resources->sendMetadata[slot], edge->frameMetadata,
      edge->logicalChunks * sizeof(cocclCompressorFrameMetadata), stream,
      slot));
  NCCLCHECK(cocclCopyDeviceToHostSafeSlot(
      resources->recvMetadata[slot], output->frameMetadata,
      outputFrames * sizeof(cocclCompressorFrameMetadata), stream, slot));
  NCCLCHECK(synchronizeMetadataCopy(resources, slot, stream));
  return ncclSuccess;
}

ncclResult_t runCompress(const cocclPipelineStageContext* context,
                         const cocclPipelineStage* stage,
                         cocclPipelineEdge* edge,
                         const cocclPipelineStageOutput* output,
                         cudaStream_t stream) {
  const cocclCompressorView input = {
      edge->ptr, edge->bytes, edge->bytes, edge->totalElements,
      edge->logicalChunks, edge->datatype, edge->frameMetadata,
      edge->frameStrideBytes};
  cocclCompressorView encoded = {
      output->ptr, output->capacityBytes, 0, 0, edge->logicalChunks,
      ncclInt8, output->frameMetadata, output->frameStrideBytes};
  NCCLCHECK(ncclCompress(
      stage->compressor, input, &encoded, context->ownerComm->rank,
      stream, &context->compressorScope));
  if (output->frameMetadata != nullptr &&
      !cocclCompressorSupports(
          stage->compressor, cocclCompressorCapabilityFramed)) {
    const cocclCompressorFrameMetadata metadata = {
        encoded.bytes,
        encoded.datatype == COCCL_COMPRESSOR_RAW_PASSTHROUGH
            ? cocclCompressorFrameRaw
            : cocclCompressorFrameEncoded,
        0};
    NCCLCHECK(cocclCopyHostToDeviceSafeSlot(
        output->frameMetadata, &metadata, sizeof(metadata), stream,
        context->ringSlot));
    encoded.frameMetadata = output->frameMetadata;
    encoded.frameStrideBytes = output->frameStrideBytes;
  }
  edge->ptr = encoded.data;
  edge->bytes = encoded.bytes;
  edge->totalElements = encoded.elements;
  edge->datatype = encoded.datatype;
  edge->logicalChunks = encoded.chunks;
  edge->compressor = stage->compressor;
  edge->frameMetadata = encoded.frameMetadata;
  edge->frameStrideBytes = encoded.frameStrideBytes;
  // A fresh compressed edge is not a raw passthrough carried from an earlier
  // lmax_pad_ring leg, and no slot from a previous compressed edge applies.
  edge->rawPassthrough = false;
  edge->lmaxWireSlotBytes = 0;
  return ncclSuccess;
}

ncclResult_t runAllToAll(const cocclPipelineStageContext* context,
                         const cocclPipelineStage* stage,
                         cocclPipelineEdge* edge,
                         const cocclPipelineStageOutput* output,
                         cudaStream_t stream) {
  if (edge->frameMetadata != nullptr) {
    NCCLCHECK(cocclPreparePipelineFrameExchange(
        context, stage, edge, output, stream));
    return cocclCommitPipelineFrameExchange(
        context, stage, edge, output, stream);
  }
  const size_t sendBytes = edge->bytes / (size_t)stage->comm->nRanks;
  const ncclResult_t nativeResult = cocclBackendAllToAll(
      edge->ptr, output->ptr, sendBytes, ncclUint8, stage->comm, stream,
      stage->config);
  if (nativeResult != ncclSuccess) {
    WARN("COCCL native a2a failed (no frame metadata): result=%d ranks=%d "
         "edgeBytes=%zu sendBytes=%zu chunks=%zu send=%p recv=%p",
         (int)nativeResult, stage->comm->nRanks, edge->bytes, sendBytes,
         edge->logicalChunks, edge->ptr, output->ptr);
  }
  NCCLCHECK(nativeResult);
  edge->ptr = output->ptr;
  return ncclSuccess;
}

ncclResult_t runAllGather(const cocclPipelineStageContext* context,
                          const cocclPipelineStage* stage,
                          cocclPipelineEdge* edge,
                          const cocclPipelineStageOutput* output,
                          cudaStream_t stream) {
  const cocclAllGatherTransport agTransport = stageAgTransport(
      *stage, context->pipelineSpec, context->agTransport);
  if (agTransport == cocclAllGatherTransport::LmaxPadRing) {
    if (edge->rawPassthrough) {
      return runAllGatherRaw(context, stage, edge, output, stream);
    }
    if (edge->frameMetadata != nullptr &&
        (edge->logicalChunks == 1 || edge->lmaxWireSlotBytes != 0)) {
      return runAllGatherLmax(context, stage, edge, output, stream);
    }
  }
  if (edge->frameMetadata != nullptr) {
    NCCLCHECK(cocclPreparePipelineFrameExchange(
        context, stage, edge, output, stream));
    return cocclCommitPipelineFrameExchange(
        context, stage, edge, output, stream);
  }
  NCCLCHECK(cocclBackendAllGather(edge->ptr, output->ptr, edge->bytes,
                                  ncclUint8, stage->comm, stream,
                                  stage->config));
  const size_t ranks = (size_t)stage->comm->nRanks;
  edge->ptr = output->ptr;
  edge->bytes *= ranks;
  edge->totalElements *= ranks;
  edge->logicalChunks *= ranks;
  return ncclSuccess;
}

// Decodes every gathered frame in one batched ncclDecompress call. Permuted
// multi-chunk outputs (hierarchical AllGather layouts) are staged in the
// planner's outputStagingTemp and then scattered into the owner positions of
// the caller's buffer by the trailing Unpack stage with a single GPU kernel
// (cocclLaunchUnpackSlice in coccl_pipeline_layout.cu). This keeps one codec
// launch and one permute launch per slice instead of one ncclDecompress per
// chunk. A single-chunk output needs no permute: the planner skips staging and
// this stage decodes straight into the caller's buffer.
ncclResult_t runDecompress(const cocclPipelineStageContext* context,
                           const cocclPipelineStage*,
                           cocclPipelineEdge* edge,
                           const cocclPipelineStageOutput* output,
                           cudaStream_t stream) {
  if (edge->rawPassthrough) {
    if (context->rawSliceBytes == 0 || edge->logicalChunks == 0 ||
        edge->ptr == nullptr) {
      return ncclInvalidUsage;
    }
    size_t totalBytes = 0;
    size_t totalElements = 0;
    if (!cocclPipelineCheckedMultiply(
            context->rawSliceBytes, edge->logicalChunks, &totalBytes) ||
        !cocclPipelineCheckedMultiply(
            context->rawSliceCount, edge->logicalChunks, &totalElements) ||
        totalBytes > output->capacityBytes) {
      return ncclInvalidUsage;
    }
    NCCLCHECK(cocclLaunchUnpackSlice(
        edge->ptr, output->ptr, context->rawSliceBytes,
        context->rawSliceBytes, edge->logicalChunks,
        cocclPipelineOutputContiguous, 1, 1, nullptr, stream));
    edge->ptr = output->ptr;
    edge->bytes = totalBytes;
    edge->totalElements = totalElements;
    edge->datatype = context->rawDatatype;
    edge->compressor = nullptr;
    edge->frameMetadata = nullptr;
    edge->frameStrideBytes = 0;
    edge->lmaxWireSlotBytes = 0;
    edge->rawPassthrough = false;
    return ncclSuccess;
  }
  size_t totalElements = 0;
  if (!cocclPipelineCheckedMultiply(context->rawSliceCount,
                                    edge->logicalChunks, &totalElements)) {
    return ncclInvalidArgument;
  }
  if (edge->frameMetadata != nullptr &&
      edge->frameStrideBytes < context->rawSliceBytes) {
    // dietgpu (and framed codecs generally) reject output frameBytes larger
    // than input frameStrideBytes. lmax_pad_ring deliberately packs wire
    // frames at the much smaller align32(Lmax payload) stride, so first
    // expand every frame into a 32B-aligned local stride >= rawSliceBytes
    // with one GPU kernel, then issue one batched ncclDecompress call.
    if (edge->compressor == nullptr || context->rawSliceBytes == 0 ||
        edge->logicalChunks == 0 || edge->ptr == nullptr ||
        context->frameResources == nullptr ||
        edge->frameStrideBytes == 0 ||
        edge->frameStrideBytes > context->rawSliceBytes) {
      return ncclInvalidUsage;
    }
    const size_t decodeStride = alignUpLmax(context->rawSliceBytes);
    if (decodeStride == 0 || decodeStride < context->rawSliceBytes) {
      return ncclInvalidUsage;
    }
    size_t expandBytes = 0;
    if (!cocclPipelineCheckedMultiply(
            edge->logicalChunks, decodeStride, &expandBytes) ||
        expandBytes == 0) {
      return ncclInvalidUsage;
    }
    const int slot = stageRingSlot(context);
    if (slot < 0) return ncclInvalidUsage;
    NCCLCHECK(ensureLmaxExpandCapacity(
        context->frameResources, slot, expandBytes));
    unsigned char* expandBuf = context->frameResources->lmaxExpandBuf[slot];
    NCCLCHECK(cocclLaunchExpandFrames(
        edge->ptr, edge->frameStrideBytes, expandBuf, decodeStride,
        edge->frameStrideBytes, edge->logicalChunks, stream));
    if (agBreakerTraceEnabled()) {
      WARN("COCCL lmax_pad_ring expand_batched frames=%zu wireSlot=%zu "
           "decodeStride=%zu rawSlice=%zu",
           edge->logicalChunks, edge->frameStrideBytes, decodeStride,
           context->rawSliceBytes);
    }
    const cocclCompressorView input = {
        expandBuf, expandBytes, expandBytes, expandBytes,
        edge->logicalChunks, edge->datatype, edge->frameMetadata,
        decodeStride};
    cocclCompressorView decoded = {
        output->ptr, output->capacityBytes, 0, totalElements,
        edge->logicalChunks, context->rawDatatype, nullptr, 0};
    NCCLCHECK(ncclDecompress(
        edge->compressor, input, &decoded, stream,
        &context->compressorScope));
    edge->ptr = decoded.data;
    edge->bytes = decoded.bytes;
    edge->totalElements = decoded.elements;
    edge->datatype = decoded.datatype;
    edge->logicalChunks = decoded.chunks;
    edge->compressor = nullptr;
    edge->frameMetadata = nullptr;
    edge->frameStrideBytes = 0;
    edge->lmaxWireSlotBytes = 0;
    edge->rawPassthrough = false;
    return ncclSuccess;
  }
  const cocclCompressorView input = {
      edge->ptr, edge->bytes, edge->bytes, edge->totalElements,
      edge->logicalChunks, edge->datatype, edge->frameMetadata,
      edge->frameStrideBytes};
  cocclCompressorView decoded = {
      output->ptr, output->capacityBytes, 0, totalElements,
      edge->logicalChunks, context->rawDatatype, nullptr, 0};
  NCCLCHECK(ncclDecompress(
      edge->compressor, input, &decoded, stream, &context->compressorScope));
  edge->ptr = decoded.data;
  edge->bytes = decoded.bytes;
  edge->totalElements = decoded.elements;
  edge->datatype = decoded.datatype;
  edge->logicalChunks = decoded.chunks;
  edge->compressor = nullptr;
  edge->frameMetadata = nullptr;
  edge->frameStrideBytes = 0;
  edge->lmaxWireSlotBytes = 0;
  edge->rawPassthrough = false;
  return ncclSuccess;
}

ncclResult_t runDecompReduceComp(
    const cocclPipelineStageContext* context,
    const cocclPipelineStage* stage, cocclPipelineEdge* edge,
    const cocclPipelineStageOutput* output, cudaStream_t stream) {
  const size_t outputChunks = edge->logicalChunks / stage->reduceChunks;
  size_t reductionElements = 0;
  if (!cocclPipelineCheckedMultiply(context->rawSliceCount, outputChunks,
                                    &reductionElements)) {
    return ncclInvalidArgument;
  }

  const cocclCompressorView input = {
      edge->ptr, edge->bytes, edge->bytes, edge->totalElements,
      edge->logicalChunks, edge->datatype, edge->frameMetadata,
      edge->frameStrideBytes};
  cocclCompressorView encoded = {
      output->ptr, output->capacityBytes, 0, 0, outputChunks,
      ncclInt8, output->frameMetadata, output->frameStrideBytes};
  NCCLCHECK(ncclDecompReduceComp(
      edge->compressor, stage->compressor, context->ownerComm,
      input, &encoded,
      stage->reduceChunks, context->rawDatatype, reductionElements,
      stream));
  edge->ptr = encoded.data;
  edge->bytes = encoded.bytes;
  edge->totalElements = encoded.elements;
  edge->datatype = encoded.datatype;
  edge->logicalChunks = encoded.chunks;
  edge->compressor = stage->compressor;
  edge->frameMetadata = encoded.frameMetadata;
  edge->frameStrideBytes = encoded.frameStrideBytes;
  edge->lmaxWireSlotBytes = 0;
  edge->rawPassthrough = false;
  return ncclSuccess;
}

ncclResult_t runDecompressReduce(
    const cocclPipelineStageContext* context,
    const cocclPipelineStage* stage, cocclPipelineEdge* edge,
    const cocclPipelineStageOutput* output, cudaStream_t stream) {
  const size_t outputChunks = edge->logicalChunks / stage->reduceChunks;
  size_t reductionElements = 0;
  if (!cocclPipelineCheckedMultiply(context->rawSliceCount, outputChunks,
                                    &reductionElements)) {
    return ncclInvalidArgument;
  }
  const cocclCompressorView input = {
      edge->ptr, edge->bytes, edge->bytes, edge->totalElements,
      edge->logicalChunks, edge->datatype, edge->frameMetadata,
      edge->frameStrideBytes};
  cocclCompressorView reduced = {
      output->ptr, output->capacityBytes, 0, reductionElements,
      outputChunks, context->rawDatatype, nullptr, 0};
  NCCLCHECK(ncclDecompressReduce(
      edge->compressor, context->ownerComm, input, &reduced,
      stage->reduceChunks, stream));
  edge->ptr = reduced.data;
  edge->bytes = reduced.bytes;
  edge->totalElements = reduced.elements;
  edge->datatype = reduced.datatype;
  edge->logicalChunks = reduced.chunks;
  edge->compressor = nullptr;
  edge->frameMetadata = nullptr;
  edge->frameStrideBytes = 0;
  edge->lmaxWireSlotBytes = 0;
  edge->rawPassthrough = false;
  return ncclSuccess;
}

ncclResult_t runReduceScatter(
    const cocclPipelineStageContext* context,
    const cocclPipelineStage* stage, cocclPipelineEdge* edge,
    const cocclPipelineStageOutput* output, cudaStream_t stream) {
  const size_t outputChunks =
      edge->logicalChunks / (size_t)stage->comm->nRanks;
  const size_t recvcount = context->rawSliceCount * outputChunks;
  NCCLCHECK(cocclBackendReduceScatter(
      edge->ptr, output->ptr, recvcount, context->rawDatatype, ncclSum,
      stage->comm, stream, stage->config));
  edge->ptr = output->ptr;
  edge->bytes = recvcount * (size_t)ncclTypeSize(context->rawDatatype);
  edge->totalElements = recvcount;
  edge->datatype = context->rawDatatype;
  edge->logicalChunks = outputChunks;
  edge->compressor = nullptr;
  edge->frameMetadata = nullptr;
  edge->frameStrideBytes = 0;
  edge->lmaxWireSlotBytes = 0;
  edge->rawPassthrough = false;
  return ncclSuccess;
}

ncclResult_t runPack(const cocclPipelineStageContext* context,
                     const cocclPipelineStage*, cocclPipelineEdge* edge,
                     const cocclPipelineStageOutput* output,
                     cudaStream_t stream) {
  NCCLCHECK(cocclLaunchPackSlice(
      edge->ptr, context->rawChunkBytes, output->ptr,
      context->rawSliceBytes, edge->logicalChunks, context->inputLayout,
      context->nNodes, context->ranksPerNode,
      context->inputLayout == cocclPipelineInputHierarchicalSwizzle
          ? context->inputChunkPosition
          : nullptr,
      stream));
  edge->ptr = output->ptr;
  return ncclSuccess;
}

ncclResult_t runUnpack(const cocclPipelineStageContext* context,
                       const cocclPipelineStage*, cocclPipelineEdge* edge,
                       const cocclPipelineStageOutput* output,
                       cudaStream_t stream) {
  NCCLCHECK(cocclLaunchUnpackSlice(
      edge->ptr, output->ptr, context->rawChunkBytes,
      context->rawSliceBytes, edge->logicalChunks,
      context->outputLayout, context->nNodes,
      context->ranksPerNode,
      context->outputLayout == cocclPipelineOutputHierarchicalAllGather
          ? context->outputChunkOwner
          : nullptr,
      stream));
  edge->ptr = output->ptr;
  return ncclSuccess;
}

ncclResult_t runSendRecv(const cocclPipelineStageContext* context,
                         const cocclPipelineStage* stage,
                         cocclPipelineEdge* edge,
                         const cocclPipelineStageOutput* output,
                         cudaStream_t stream) {
  NCCLCHECK(cocclPreparePipelineFrameExchange(
      context, stage, edge, output, stream));
  return cocclCommitPipelineFrameExchange(
      context, stage, edge, output, stream);
}

typedef ncclResult_t (*StageHandler)(
    const cocclPipelineStageContext*, const cocclPipelineStage*,
    cocclPipelineEdge*, const cocclPipelineStageOutput*, cudaStream_t);

static_assert(cocclPipelineStageCompress == 0 &&
                  cocclPipelineStageAllToAll == 1 &&
                  cocclPipelineStageAllGather == 2 &&
                  cocclPipelineStageDecompReduceComp == 3 &&
                  cocclPipelineStageDecompressReduce == 4 &&
                  cocclPipelineStageDecompress == 5 &&
                  cocclPipelineStageReduceScatter == 6 &&
                  cocclPipelineStagePack == 7 &&
                  cocclPipelineStageUnpack == 8,
              "pipeline stage kinds must match the handler table");

const StageHandler handlers[kCocclPipelineStageKindCount] = {
    runCompress, runAllToAll, runAllGather,
    runDecompReduceComp, runDecompressReduce, runDecompress,
    runReduceScatter, runPack, runUnpack, runSendRecv};

}  // namespace

// Both receive executors call this after validating the wire metadata.
void cocclPipelineApplyReceivedFrame(
    const cocclPipelineStage& stage,
    const cocclCompressorFrameMetadata& metadata,
    cocclPipelineEdge* edge, const cocclPipelineStageOutput& output) {
  edge->ptr = output.ptr;
  edge->compressor = stage.compressor;
  if (cocclCompressorSupports(
          stage.compressor, cocclCompressorCapabilityFramed)) {
    edge->bytes = output.capacityBytes;
    edge->totalElements = output.capacityBytes;
    edge->datatype = ncclInt8;
    edge->frameMetadata = output.frameMetadata;
    edge->frameStrideBytes = output.frameStrideBytes;
  } else {
    edge->bytes = (size_t)metadata.payloadBytes;
    edge->totalElements = edge->bytes;
    edge->datatype = metadata.encoding == cocclCompressorFrameRaw
        ? COCCL_COMPRESSOR_RAW_PASSTHROUGH : ncclInt8;
    edge->frameMetadata = nullptr;
    edge->frameStrideBytes = 0;
  }
}

bool cocclPipelineStageUsesFrameExchange(
    const cocclPipelineStage& stage, const cocclPipelineEdge& edge,
    const cocclPipelineSpec* spec) {
  const cocclAllGatherTransport agTransport = stageAgTransport(
      stage, spec, cocclAllGatherTransport::FramedP2p);
  if (stage.kind == cocclPipelineStageAllGather &&
      agTransport == cocclAllGatherTransport::LmaxPadRing) {
    return false;
  }
  return (edge.frameMetadata != nullptr &&
          (stage.kind == cocclPipelineStageAllToAll ||
           stage.kind == cocclPipelineStageAllGather)) ||
      stage.kind == cocclPipelineStageSendRecv;
}

// RCCL implements AllToAll as grouped ncclSend/ncclRecv, so the self pair
// becomes a same-rank p2p with distinct send and recv buffers. NCCL only
// special-cases that pair when the buffers are equal ("sent to self in-place"),
// so exercise it as little as possible: copy our own metadata block device to
// device and put only real peers on the wire.
ncclResult_t exchangeFrameMetadataAllToAll(
    cocclCompressorFrameMetadata* send, cocclCompressorFrameMetadata* recv,
    size_t metadataBytes, ncclComm_t comm, cudaStream_t stream) {
  const int ranks = comm->nRanks;
  // ncclAllToAll's count is the number of bytes exchanged with each peer.
  const size_t perPeer = metadataBytes;
  const int self = comm->rank;
  if (send == nullptr || recv == nullptr || ranks <= 0 || perPeer == 0 ||
      perPeer % sizeof(cocclCompressorFrameMetadata) != 0) {
    return ncclInvalidUsage;
  }
  if (cudaMemcpyAsync(static_cast<char*>(static_cast<void*>(recv)) +
                          (size_t)self * perPeer,
                      static_cast<const char*>(static_cast<const void*>(send)) +
                          (size_t)self * perPeer,
                      perPeer, cudaMemcpyDeviceToDevice, stream) !=
      cudaSuccess) {
    return ncclUnhandledCudaError;
  }
  ncclResult_t ret = ncclGroupStart();
  if (ret != ncclSuccess) return ret;
  for (int peer = 0; peer < ranks && ret == ncclSuccess; ++peer) {
    if (peer == self) continue;
    cocclInfo info;
    info.recvbuff = static_cast<char*>(static_cast<void*>(recv)) +
        (size_t)peer * perPeer;
    info.count = perPeer;
    info.datatype = ncclUint8;
    info.peer = peer;
    info.func = ncclFuncRecv;
    info.operation = cocclOperation::SendRecv;
    info.comm = comm;
    info.stream = stream;
    ret = cocclReplayNativeCall(info);
  }
  for (int peer = 0; peer < ranks && ret == ncclSuccess; ++peer) {
    if (peer == self) continue;
    cocclInfo info;
    info.sendbuff = static_cast<char*>(static_cast<void*>(send)) +
        (size_t)peer * perPeer;
    info.count = perPeer;
    info.datatype = ncclUint8;
    info.peer = peer;
    info.func = ncclFuncSend;
    info.operation = cocclOperation::SendRecv;
    info.comm = comm;
    info.stream = stream;
    ret = cocclReplayNativeCall(info);
  }
  const ncclResult_t endResult = ncclGroupEnd();
  return ret == ncclSuccess ? endResult : ret;
}

ncclResult_t cocclPreparePipelineFrameExchange(
    const cocclPipelineStageContext*,
    const cocclPipelineStage* stage, const cocclPipelineEdge* edge,
    const cocclPipelineStageOutput* output, cudaStream_t stream) {
  if (!(stage->kind == cocclPipelineStageSendRecv &&
        stage->direction == cocclPipelineSend) && buffersOverlap(
          edge->ptr, edge->bytes, output->ptr, output->capacityBytes)) {
    WARN("COCCL frame-exchange overlap (prepare): kind=%d direction=%d "
         "edge=%p edgeBytes=%zu out=%p outCapacity=%zu chunks=%zu",
         (int)stage->kind, (int)stage->direction, edge->ptr, edge->bytes,
         output->ptr, output->capacityBytes, edge->logicalChunks);
    return ncclInvalidUsage;
  }
  if (stage->kind == cocclPipelineStageSendRecv) {
    cocclCompressorFrameMetadata* metadata =
        stage->direction == cocclPipelineSend
        ? edge->frameMetadata : output->frameMetadata;
    const cocclFrameExchange exchange = {
        stage->peer,
        stage->direction == cocclPipelineSend ? metadata : nullptr,
        stage->direction == cocclPipelineRecv ? metadata : nullptr,
        stage->direction == cocclPipelineSend ? sizeof(*metadata) : 0,
        stage->direction == cocclPipelineRecv ? sizeof(*metadata) : 0,
        sizeof(*metadata), stage->comm, stream};
    return cocclCommitFrameExchange(&exchange, 1);
  }
  if (stage->kind == cocclPipelineStageAllToAll) {
    const size_t metadataBytes =
        edge->logicalChunks / (size_t)stage->comm->nRanks *
        sizeof(cocclCompressorFrameMetadata);
    const ncclResult_t metadataResult = exchangeFrameMetadataAllToAll(
        edge->frameMetadata, output->frameMetadata, metadataBytes,
        stage->comm, stream);
    if (metadataResult != ncclSuccess) {
      WARN("COCCL metadata a2a failed: result=%d ranks=%d bytes=%zu "
           "chunks=%zu send=%p recv=%p",
           (int)metadataResult, stage->comm->nRanks, metadataBytes,
           edge->logicalChunks, edge->frameMetadata, output->frameMetadata);
    }
    return metadataResult;
  }
  const size_t metadataBytes =
      edge->logicalChunks * sizeof(cocclCompressorFrameMetadata);
  return cocclBackendAllGather(
      edge->frameMetadata, output->frameMetadata, metadataBytes,
      ncclUint8, stage->comm, stream, stage->config);
}

ncclResult_t cocclCommitPipelineFrameExchange(
    const cocclPipelineStageContext* context,
    const cocclPipelineStage* stage, cocclPipelineEdge* edge,
    const cocclPipelineStageOutput* output, cudaStream_t stream) {
  size_t outputFrames = edge->logicalChunks;
  const int slot = stageRingSlot(context);
  if (slot < 0) return ncclInvalidUsage;
  cocclPipelineFrameResources* resources = context->frameResources;
  if (stage->kind == cocclPipelineStageSendRecv) {
    NCCLCHECK(ensureFrameMetadataCapacity(resources, slot, 1));
    cocclCompressorFrameMetadata* metadata =
        stage->direction == cocclPipelineSend
        ? resources->sendMetadata[slot]
        : resources->recvMetadata[slot];
    cocclCompressorFrameMetadata* device =
        stage->direction == cocclPipelineSend
        ? edge->frameMetadata : output->frameMetadata;
    NCCLCHECK(cocclCopyDeviceToHostSafeSlot(
        metadata, device, sizeof(*metadata), stream, slot));
    NCCLCHECK(synchronizeMetadataCopy(resources, slot, stream));
    const size_t slotBytes = stage->direction == cocclPipelineSend
        ? edge->frameStrideBytes : output->frameStrideBytes;
    if (!cocclFrameMetadataValid(*metadata, slotBytes)) {
      return ncclInvalidUsage;
    }
    const cocclFrameExchange exchange = {
        stage->peer,
        stage->direction == cocclPipelineSend ? edge->ptr : nullptr,
        stage->direction == cocclPipelineRecv ? output->ptr : nullptr,
        stage->direction == cocclPipelineSend
            ? (size_t)metadata->payloadBytes : 0,
        stage->direction == cocclPipelineRecv
            ? (size_t)metadata->payloadBytes : 0,
        slotBytes, stage->comm, stream};
    NCCLCHECK(cocclCommitFrameExchange(&exchange, 1));
    if (stage->direction == cocclPipelineRecv) {
      cocclPipelineApplyReceivedFrame(*stage, *metadata, edge, *output);
    }
    return ncclSuccess;
  }
  if (stage->kind == cocclPipelineStageAllGather) {
    outputFrames *= (size_t)stage->comm->nRanks;
  }
  NCCLCHECK(readFrameMetadata(
      context, edge, output, outputFrames, stream));
  NCCLCHECK(ensureFrameExchangeCapacity(resources, slot, outputFrames));

  size_t exchangeCount = 0;
  if (stage->kind == cocclPipelineStageAllToAll) {
    NCCLCHECK(cocclBuildAllToAllFrameExchanges(
        edge->ptr, output->ptr, edge->logicalChunks,
        edge->frameStrideBytes, stage->comm, stream,
        resources->sendMetadata[slot], resources->recvMetadata[slot],
        resources->exchanges[slot], resources->exchangeCapacity[slot],
        &exchangeCount));
  } else {
    NCCLCHECK(cocclBuildAllGatherFrameExchanges(
        edge->ptr, output->ptr, edge->logicalChunks,
        edge->frameStrideBytes, stage->comm, stream,
        resources->sendMetadata[slot], resources->recvMetadata[slot],
        resources->exchanges[slot], resources->exchangeCapacity[slot],
        &exchangeCount));
  }
  NCCLCHECK(cocclCommitFrameExchange(
      resources->exchanges[slot], exchangeCount));
  if (stage->kind == cocclPipelineStageAllGather) {
    edge->bytes *= (size_t)stage->comm->nRanks;
    edge->totalElements *= (size_t)stage->comm->nRanks;
    edge->logicalChunks = outputFrames;
  }
  edge->ptr = output->ptr;
  edge->frameMetadata = output->frameMetadata;
  edge->frameStrideBytes = output->frameStrideBytes;
  return ncclSuccess;
}

ncclResult_t cocclExecutePipelineStage(
    const cocclPipelineStageContext* context,
    const cocclPipelineStage* stage, cocclPipelineEdge* edge,
    const cocclPipelineStageOutput* output, cudaStream_t stream) {
  size_t inputSpan = edge->bytes;
  size_t outputSpan = output->capacityBytes;
  if (stage->kind == cocclPipelineStagePack ||
      stage->kind == cocclPipelineStageUnpack) {
    const size_t pitchedSpan =
        (edge->logicalChunks - 1) * context->rawChunkBytes +
        context->rawSliceBytes;
    if (stage->kind == cocclPipelineStagePack) {
      inputSpan = pitchedSpan;
      outputSpan = edge->bytes;
    } else {
      outputSpan = pitchedSpan;
    }
  }
  if (!(stage->kind == cocclPipelineStageSendRecv &&
        stage->direction == cocclPipelineSend) &&
      buffersOverlap(edge->ptr, inputSpan, output->ptr, outputSpan)) {
    WARN("COCCL stage buffer overlap (execute): kind=%d edge=%p inSpan=%zu "
         "out=%p outSpan=%zu chunks=%zu",
         (int)stage->kind, edge->ptr, inputSpan, output->ptr, outputSpan,
         edge->logicalChunks);
    return ncclInvalidUsage;
  }
  const ncclResult_t result =
      handlers[(int)stage->kind](context, stage, edge, output, stream);
  if (result != ncclSuccess) {
    WARN("COCCL pipeline stage %d failed with result %d bytes %zu "
         "elements %zu datatype %d chunks %zu",
         (int)stage->kind, (int)result, edge->bytes,
         edge->totalElements, (int)edge->datatype, edge->logicalChunks);
  }
  return result;
}
