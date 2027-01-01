#ifndef COCCL_PIPELINE_INTERNAL_H_
#define COCCL_PIPELINE_INTERNAL_H_

#include <stdint.h>

#include <vector>

#include "core/communication/coccl_frame_exchange.h"
#include "core/compression/coccl_compressor_runtime.h"
#include "core/pipeline/coccl_pipeline.h"

// kCocclPipelineExplicitStages lives in coccl_pipeline.h: primitives size
// their explicit stage arrays with it but do not include this header.
constexpr int kCocclPipelinePhysicalStages = 10;
constexpr int kCocclPipelineStageKindCount = 10;
constexpr int kCocclPipelineMaxTemps = 9;
constexpr int kCocclPipelineMaxDepth = 16;
// M2.3: ringSlots is decoupled from numSlices (context.depth). Every
// per-slice control buffer is addressed by slot = slice % ringSlots so at
// most ringSlots copies exist even when depth is larger.
constexpr int kCocclMaxRingSlots = 16;
constexpr size_t kCocclPipelineSliceAlignment = 16;
constexpr size_t kCocclPipelineAlignment = 256;

struct cocclPipelineEdge {
  void* ptr;
  size_t bytes;
  size_t totalElements;
  ncclDataType_t datatype;
  size_t logicalChunks;
  void* compressor;
  cocclCompressorFrameMetadata* frameMetadata;
  size_t frameStrideBytes;
  // lmax_pad_ring state carried between AG legs of one pipeline call.
  // lmaxWireSlotBytes == 0 means the global Lmax slot has not been chosen yet.
  size_t lmaxWireSlotBytes;
  // Set when the 0.98 breaker switched the pipeline to raw passthrough.
  bool rawPassthrough;
};

struct cocclPipelineStageOutput {
  void* ptr;
  size_t capacityBytes;
  cocclCompressorFrameMetadata* frameMetadata;
  size_t frameStrideBytes;
};

struct cocclPipelineFrameResources {
  // All host/device scratch is isolated per ring slot: with two streams and
  // rolling lookahead, slot k+ringSlots may be prepared while slot k still
  // has metadata copies or payload exchanges in flight.
  cocclCompressorFrameMetadata* sendMetadata[kCocclMaxRingSlots];
  cocclCompressorFrameMetadata* recvMetadata[kCocclMaxRingSlots];
  cocclFrameExchange* exchanges[kCocclMaxRingSlots];
  size_t metadataCapacity[kCocclMaxRingSlots];
  size_t exchangeCapacity[kCocclMaxRingSlots];
  // Single 8-byte device slot for the ownerComm AllReduce(MAX) that makes the
  // twoshot AG lmax_pad_ring wireSlotBytes identical on every rank.
  uint64_t* lmaxScratch[kCocclMaxRingSlots];
  // Pinned host mirror of lmaxScratch so the MAX result D2H is genuinely
  // async (no pageable-host fallback) and per-slot isolated.
  uint64_t* lmaxHost[kCocclMaxRingSlots];
  // Reusable decoded-frame staging buffer for lmax_pad_ring: frames are
  // expanded from their compact wire slots into a 32B-aligned decode stride
  // by one GPU kernel before a single batched ncclDecompress call.
  unsigned char* lmaxExpandBuf[kCocclMaxRingSlots];
  size_t lmaxExpandCapacityBytes[kCocclMaxRingSlots];
  // Previous expand allocations waiting for queued codec work; freed only at
  // communicator teardown so no host synchronization is needed on resize.
  std::vector<unsigned char*> lmaxExpandRetired[kCocclMaxRingSlots];
  // Per-slot completion events used by the rolling dual-stream schedule.
  // evEnc: codec prefix (Pack/Compress) finished on codecStream.
  // evMetaCopy: metadata D2H safe copy finished on commStream.
  // evPayloadDone: all payload communication for the slice finished on
  // commStream.
  // evSlotFree: codec suffix (Expand/Decompress/Unpack) released the slot on
  // codecStream; a later slice reusing this slot waits on it GPU-side.
  cudaEvent_t evEnc[kCocclMaxRingSlots];
  cudaEvent_t evMetaCopy[kCocclMaxRingSlots];
  cudaEvent_t evPayloadDone[kCocclMaxRingSlots];
  cudaEvent_t evSlotFree[kCocclMaxRingSlots];
};

struct cocclPipelineStageContext {
  size_t rawSliceCount;
  size_t rawSliceBytes;
  size_t rawChunkBytes;
  ncclDataType_t rawDatatype;
  ncclComm_t ownerComm;
  cocclPipelineFrameResources* frameResources;
  // Ring slot (slice % ringSlots) this stage context addresses.
  int ringSlot;
  cocclPipelineInputLayout inputLayout;
  cocclPipelineOutputLayout outputLayout;
  int nNodes;
  int ranksPerNode;
  const int* inputChunkPosition;
  const int* outputChunkOwner;
  cocclCompressorScope compressorScope;
  const cocclPipelineSpec* pipelineSpec;
  cocclAllGatherTransport agTransport;
  bool multiAllGatherStages;
  // Slice-local original user input pointer, used only by the lmax
  // raw-passthrough fallback when the input layout is contiguous.
  const void* rawInputSlice;
};

enum cocclPipelineTempRole {
  cocclPipelineTempInputStaging,
  cocclPipelineTempCompressOutput,
  cocclPipelineTempAllToAllOutput,
  cocclPipelineTempAllGatherOutput,
  cocclPipelineTempDecompReduceCompOutput,
  cocclPipelineTempDecompressReduceOutput,
  cocclPipelineTempReduceScatterOutput,
  cocclPipelineTempSendRecvOutput,
  cocclPipelineTempOutputStaging,
};

enum cocclPipelineWorkspaceKind {
  cocclPipelineWorkspaceUnified,
  cocclPipelineWorkspaceSplit,
};

enum cocclPipelineTempStorage {
  cocclPipelineRegisteredArena,
  cocclPipelineRawRing,
};

struct cocclPipelineTempPlan {
  cocclPipelineTempRole role;
  size_t offset;
  size_t logicalBytes;
  size_t alignedBytes;
  size_t payloadBytes;
  size_t frameMetadataOffset;
  // Slice-relative offset of this temp's frame-metadata array when it lives in
  // the dedicated slab past the temp windows; SIZE_MAX means it sits inside
  // the temp itself (raw-ring storage).
  size_t frameMetadataSliceOffset;
  size_t frameMetadataBytes;
  size_t frameStrideBytes;
  cocclPipelineTempStorage storage;
};

struct cocclPipelinePlan {
  cocclPipelineWorkspaceKind workspaceKind;
  int tempCount;
  int inputStagingTemp;
  int outputStagingTemp;
  int stageOutputTemp[kCocclPipelineExplicitStages];
  size_t stageOutputCapacityBytes[kCocclPipelineExplicitStages];
  cocclPipelineTempPlan temps[kCocclPipelineMaxTemps];
  size_t finalChunks;
  size_t registeredSliceBytes;
  size_t registeredBytes;
  size_t rawBytes;
  size_t totalBytes;
};

struct cocclPipelineSliceShape {
  size_t elementOffset;
  size_t elementCount;
  size_t byteOffset;
  size_t bytes;
};

struct cocclPipelineContext {
  const cocclPipelineSpec* spec;
  // Number of logical slices (numSlices).
  int depth;
  // Number of physical workspace/control slots independently selected from
  // numSlices (1 <= ringSlots <= depth).
  int ringSlots;
  cocclPipelineSliceShape slices[kCocclPipelineMaxDepth];
  size_t maxSliceCount;
  size_t maxSliceBytes;
  size_t sliceStageOutputBytes[kCocclPipelineMaxDepth]
                              [kCocclPipelineExplicitStages];
  size_t sliceStageFrameStrideBytes[kCocclPipelineMaxDepth]
                                   [kCocclPipelineExplicitStages];
  cocclPipelineStageContext stageContext;
  cocclPipelinePlan plan;
};

inline bool cocclPipelineCheckedMultiply(size_t lhs, size_t rhs,
                                         size_t* result) {
  if (lhs != 0 && rhs > SIZE_MAX / lhs) return false;
  *result = lhs * rhs;
  return true;
}

inline bool cocclPipelineCheckedAdd(size_t lhs, size_t rhs,
                                    size_t* result) {
  if (rhs > SIZE_MAX - lhs) return false;
  *result = lhs + rhs;
  return true;
}

inline bool cocclAlignPipelineBytes(size_t bytes, size_t* aligned) {
  size_t padded = 0;
  if (!cocclPipelineCheckedAdd(bytes, kCocclPipelineAlignment - 1,
                               &padded)) {
    return false;
  }
  *aligned = padded / kCocclPipelineAlignment * kCocclPipelineAlignment;
  return true;
}

ncclResult_t cocclPreparePipeline(const cocclPipelineSpec* spec,
                                  int requestedDepth,
                                  cocclPipelineContext* context);
ncclResult_t cocclPreparePipelineForSlice(
    const cocclPipelineSpec* spec, size_t targetSliceBytes, int maxDepth,
    cocclPipelineContext* context);
ncclResult_t cocclPipelineUserBuffersRequireSerial(
    const void* input, size_t inputChunks, void* output, size_t outputChunks,
    size_t rawChunkBytes, int rank,
    cocclPipelineInPlaceLayout inPlaceLayout, bool* requireSerial);
ncclResult_t cocclPlanPipelineWorkspace(cocclPipelinePlan* plan,
                                        int ringSlots);
ncclResult_t cocclPipelineStageOutputChunks(
    const cocclPipelineStage& stage, size_t inputChunks,
    size_t* outputChunks);
ncclResult_t cocclExecutePipelineStage(
    const cocclPipelineStageContext* context,
    const cocclPipelineStage* stage, cocclPipelineEdge* edge,
    const cocclPipelineStageOutput* output, cudaStream_t stream);
bool cocclPipelineStageUsesFrameExchange(
    const cocclPipelineStage& stage, const cocclPipelineEdge& edge,
    const cocclPipelineSpec* spec);
ncclResult_t cocclPreparePipelineFrameExchange(
    const cocclPipelineStageContext* context,
    const cocclPipelineStage* stage, const cocclPipelineEdge* edge,
    const cocclPipelineStageOutput* output, cudaStream_t stream);
ncclResult_t cocclCommitPipelineFrameExchange(
    const cocclPipelineStageContext* context,
    const cocclPipelineStage* stage, cocclPipelineEdge* edge,
    const cocclPipelineStageOutput* output, cudaStream_t stream);
void cocclPipelineApplyReceivedFrame(
    const cocclPipelineStage& stage,
    const cocclCompressorFrameMetadata& metadata,
    cocclPipelineEdge* edge, const cocclPipelineStageOutput& output);


#endif
