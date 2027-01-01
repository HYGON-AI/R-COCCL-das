#include "core/pipeline/coccl_pipeline_internal.h"

#include "checks.h"
#include "collectives.h"
#include "comm.h"
#include "core/compression/compress.h"
#include "core/config/coccl_config.h"
#include "debug.h"

#include <stdlib.h>

#include <algorithm>
#include <cerrno>
#include <climits>

namespace {

struct cocclPipelinePlannedEdge {
  size_t bytes;
  size_t totalElements;
  ncclDataType_t datatype;
  size_t logicalChunks;
  void* compressor;
  bool framed;
  size_t frameStrideBytes;
};

bool boundaryTemp(const cocclPipelinePlan& plan, int temp) {
  return temp == plan.inputStagingTemp || temp == plan.outputStagingTemp;
}

// Temps whose bytes are delivered by the p2p receive path (frame exchange or
// native alltoall/allgather). In rccl 2.22.3 a registered (direct/user-buffer)
// receive is posted and completed by the proxy thread, gated by the p2p credit
// handshake rather than by the compute stream position of the stage that issued
// it. The payload can therefore land in the user buffer while an earlier stage
// is still reading the temp the ping-pong bank overlapped with it. That is
// exactly what poisoned ReduceScatter->compress->alltoall: the alltoall receive
// (a peer's compressed bytes) landed inside the reduce-scatter output the
// compress stage was reading, and sdp4bit turned the stray bytes into NaNs.
// Give these temps their own window past the bank instead of aliasing them.
bool networkRecvTemp(const cocclPipelineTempPlan& temp) {
  switch (temp.role) {
    case cocclPipelineTempAllToAllOutput:
    case cocclPipelineTempAllGatherOutput:
    case cocclPipelineTempSendRecvOutput:
      return true;
    default:
      return false;
  }
}

// Assigns every network-receive temp its own slot in a window appended after
// the ping-pong bank and grows registeredSliceBytes to cover it. Must run after
// the bank is laid out and before relocateFrameMetadata, which appends its own
// slab at the end of registeredSliceBytes.
bool isolateNetworkRecvTemps(cocclPipelinePlan* plan, size_t bankBytes) {
  size_t cursor = bankBytes;
  for (int temp = 0; temp < plan->tempCount; ++temp) {
    cocclPipelineTempPlan& item = plan->temps[temp];
    if (!networkRecvTemp(item)) continue;
    size_t at = 0;
    if (!cocclAlignPipelineBytes(cursor, &at)) return false;
    item.storage = cocclPipelineRegisteredArena;
    item.offset = at;
    if (!cocclPipelineCheckedAdd(at, item.alignedBytes, &cursor)) {
      return false;
    }
  }
  plan->registeredSliceBytes = cursor;
  return true;
}

// Bank size for the remaining (non-network-receive) temps: a temp must never
// overlap the one placed next to it, so the bank covers the largest single temp
// and the largest sum of consecutively placed temps. Consecutively placed means
// consecutive in this list, which is what the alternating offsets below use.
bool pingPongBankBytes(const cocclPipelinePlan& plan, size_t* bankBytes) {
  size_t bank = 0;
  size_t previous = 0;
  bool havePrevious = false;
  for (int temp = 0; temp < plan.tempCount; ++temp) {
    const cocclPipelineTempPlan& item = plan.temps[temp];
    if (item.storage == cocclPipelineRawRing || networkRecvTemp(item)) continue;
    if (item.alignedBytes > bank) bank = item.alignedBytes;
    if (havePrevious) {
      size_t adjacentBytes = 0;
      if (!cocclPipelineCheckedAdd(previous, item.alignedBytes,
                                   &adjacentBytes)) {
        return false;
      }
      if (adjacentBytes > bank) bank = adjacentBytes;
    }
    previous = item.alignedBytes;
    havePrevious = true;
  }
  *bankBytes = bank;
  return true;
}

// Alternating low/high placement inside the bank for the non-network temps;
// network receivers are skipped (isolateNetworkRecvTemps places them later).
void placePingPongTemps(cocclPipelinePlan* plan) {
  int position = 0;
  for (int temp = 0; temp < plan->tempCount; ++temp) {
    cocclPipelineTempPlan& item = plan->temps[temp];
    if (item.storage == cocclPipelineRawRing || networkRecvTemp(item)) continue;
    item.storage = cocclPipelineRegisteredArena;
    item.offset = position++ % 2 == 0
        ? 0 : plan->registeredSliceBytes - item.alignedBytes;
  }
}

// Frame metadata is exchanged into the temp it describes, so it used to live at
// the end of the temp's payload. Adjacent temps share overlapping bank windows
// (the planner only bounds neighbours), so that slot could land inside another
// temp's payload -- notably the ReduceScatter output the next call encodes.
// Move every arena temp's metadata into a slab appended after the temp
// windows; no temp or stage ever writes there.
bool relocateFrameMetadata(cocclPipelinePlan* plan) {
  size_t slab = 0;
  for (int temp = 0; temp < plan->tempCount; ++temp) {
    cocclPipelineTempPlan& item = plan->temps[temp];
    if (item.frameMetadataBytes == 0 ||
        item.storage != cocclPipelineRegisteredArena) {
      continue;
    }
    size_t slot = 0;
    size_t at = 0;
    if (!cocclAlignPipelineBytes(item.frameMetadataBytes, &slot) ||
        !cocclPipelineCheckedAdd(plan->registeredSliceBytes, slab, &at)) {
      return false;
    }
    item.frameMetadataSliceOffset = at;
    slab += slot;
  }
  if (slab != 0) {
    size_t total = 0;
    if (!cocclPipelineCheckedAdd(plan->registeredSliceBytes, slab, &total) ||
        !cocclAlignPipelineBytes(total, &plan->registeredSliceBytes)) {
      return false;
    }
  }
  return true;
}

bool buildUnifiedWorkspace(const cocclPipelinePlan& logical, int ringSlots,
                           cocclPipelinePlan* candidate) {
  *candidate = logical;
  candidate->workspaceKind = cocclPipelineWorkspaceUnified;
  candidate->rawBytes = 0;

  size_t bankBytes = 0;
  if (!pingPongBankBytes(*candidate, &bankBytes)) return false;
  candidate->registeredSliceBytes = bankBytes;
  placePingPongTemps(candidate);
  if (!isolateNetworkRecvTemps(candidate, candidate->registeredSliceBytes)) {
    return false;
  }
  if (!relocateFrameMetadata(candidate)) return false;
  if (!cocclPipelineCheckedMultiply(candidate->registeredSliceBytes,
                                    (size_t)ringSlots,
                                    &candidate->registeredBytes)) {
    return false;
  }
  candidate->totalBytes = candidate->registeredBytes;
  return true;
}

bool buildSplitWorkspace(const cocclPipelinePlan& logical, int ringSlots,
                         cocclPipelinePlan* candidate) {
  *candidate = logical;
  candidate->workspaceKind = cocclPipelineWorkspaceSplit;
  candidate->registeredSliceBytes = 0;
  candidate->registeredBytes = 0;
  candidate->rawBytes = 0;

  const int boundaryTemps[] = {
      candidate->inputStagingTemp, candidate->outputStagingTemp};
  for (int tempIndex : boundaryTemps) {
    if (tempIndex < 0) continue;
    cocclPipelineTempPlan& item = candidate->temps[tempIndex];
    item.storage = cocclPipelineRawRing;
    item.offset = candidate->rawBytes;
    size_t ringBytes = 0;
    if (!cocclPipelineCheckedMultiply(
            item.alignedBytes, (size_t)ringSlots, &ringBytes) ||
        !cocclPipelineCheckedAdd(candidate->rawBytes, ringBytes,
                                 &candidate->rawBytes)) {
      return false;
    }
  }

  size_t bankBytes = 0;
  if (!pingPongBankBytes(*candidate, &bankBytes)) return false;
  bool haveArenaTemp = false;
  for (int temp = 0; temp < candidate->tempCount; ++temp) {
    if (!boundaryTemp(*candidate, temp)) { haveArenaTemp = true; break; }
  }
  if (!haveArenaTemp) return false;
  candidate->registeredSliceBytes = bankBytes;
  placePingPongTemps(candidate);
  if (!isolateNetworkRecvTemps(candidate, candidate->registeredSliceBytes)) {
    return false;
  }
  if (!relocateFrameMetadata(candidate)) return false;
  if (!cocclPipelineCheckedMultiply(candidate->registeredSliceBytes,
                                    (size_t)ringSlots,
                                    &candidate->registeredBytes) ||
      !cocclPipelineCheckedAdd(candidate->registeredBytes,
                               candidate->rawBytes,
                               &candidate->totalBytes)) {
    return false;
  }
  return true;
}

cocclPipelineTempRole outputRole(cocclPipelineStageKind kind) {
  switch (kind) {
    case cocclPipelineStageCompress:
      return cocclPipelineTempCompressOutput;
    case cocclPipelineStageAllToAll:
      return cocclPipelineTempAllToAllOutput;
    case cocclPipelineStageAllGather:
      return cocclPipelineTempAllGatherOutput;
    case cocclPipelineStageDecompReduceComp:
      return cocclPipelineTempDecompReduceCompOutput;
    case cocclPipelineStageDecompressReduce:
      return cocclPipelineTempDecompressReduceOutput;
    case cocclPipelineStageReduceScatter:
      return cocclPipelineTempReduceScatterOutput;
    case cocclPipelineStageSendRecv:
      return cocclPipelineTempSendRecvOutput;
    case cocclPipelineStageDecompress:
    case cocclPipelineStagePack:
    case cocclPipelineStageUnpack:
      return cocclPipelineTempOutputStaging;
  }
  __builtin_unreachable();
}

ncclResult_t addTemp(cocclPipelinePlan* plan, cocclPipelineTempRole role,
                     const cocclPipelinePlannedEdge& edge, int* tempIndex) {
  cocclPipelineTempPlan& temp = plan->temps[plan->tempCount];
  temp.role = role;
  temp.payloadBytes = edge.bytes;
  temp.frameStrideBytes = edge.frameStrideBytes;
  temp.frameMetadataSliceOffset = SIZE_MAX;
  temp.logicalBytes = edge.bytes;
  if (edge.framed) {
    if (!cocclAlignPipelineBytes(
            temp.payloadBytes, &temp.frameMetadataOffset) ||
        !cocclPipelineCheckedMultiply(
            edge.logicalChunks, sizeof(cocclCompressorFrameMetadata),
            &temp.frameMetadataBytes) ||
        !cocclPipelineCheckedAdd(
            temp.frameMetadataOffset, temp.frameMetadataBytes,
            &temp.logicalBytes)) {
      return ncclInvalidArgument;
    }
  }
  if (!cocclAlignPipelineBytes(temp.logicalBytes, &temp.alignedBytes)) {
    return ncclInvalidArgument;
  }
  *tempIndex = plan->tempCount++;
  return ncclSuccess;
}

ncclResult_t planRawEdge(const cocclPipelineContext* context, size_t chunks,
                         cocclPipelinePlannedEdge* output) {
  if (!cocclPipelineCheckedMultiply(
          context->stageContext.rawSliceCount, chunks,
          &output->totalElements) ||
      !cocclPipelineCheckedMultiply(
          context->stageContext.rawSliceBytes, chunks, &output->bytes)) {
    return ncclInvalidArgument;
  }
  output->datatype = context->spec->datatype;
  output->logicalChunks = chunks;
  output->compressor = nullptr;
  output->framed = false;
  output->frameStrideBytes = 0;
  return ncclSuccess;
}

ncclResult_t queryEncodedBound(
    void* compressor,
    cocclCompressorOperation operation,
    const cocclPipelinePlannedEdge& rawShape, size_t* encodedBytes) {
  return cocclGetCompressorEncodedSizeBound(
      compressor, operation, rawShape.totalElements,
      rawShape.logicalChunks, rawShape.datatype, encodedBytes);
}

// Framed stage outputs store chunk i at i * stride. The stride is rounded up
// to the 32-byte slot alignment required by the framed codecs (16 B for float
// archives, 32 B for byte ANS headers); the output capacity must cover every
// chunk at that rounded stride, otherwise a stage writing the last frame would
// run past stageOutputCapacityBytes.
constexpr size_t kCocclFramedStrideAlignment = 32;

ncclResult_t planFramedEdge(size_t boundBytes, size_t chunks,
                            size_t* strideBytes, size_t* capacityBytes) {
  if (chunks == 0 || boundBytes == 0) return ncclInvalidUsage;
  size_t stride = boundBytes / chunks;
  if (boundBytes % chunks != 0) {
    if (!cocclPipelineCheckedAdd(stride, 1, &stride)) {
      return ncclInvalidArgument;
    }
  }
  if (stride > SIZE_MAX - (kCocclFramedStrideAlignment - 1)) {
    return ncclInvalidArgument;
  }
  stride = (stride + (kCocclFramedStrideAlignment - 1)) &
           ~(kCocclFramedStrideAlignment - 1);
  size_t capacity = 0;
  if (!cocclPipelineCheckedMultiply(stride, chunks, &capacity) ||
      capacity < boundBytes) {
    return ncclInvalidArgument;
  }
  *strideBytes = stride;
  *capacityBytes = capacity;
  return ncclSuccess;
}

ncclResult_t planStageOutput(
    const cocclPipelineContext* context, const cocclPipelineStage& stage,
    size_t outputChunks, const cocclPipelinePlannedEdge& input,
    cocclPipelinePlannedEdge* output) {
  switch (stage.kind) {
    case cocclPipelineStageCompress: {
      const bool framed = cocclCompressorSupports(
          stage.compressor, cocclCompressorCapabilityFramed);
      size_t encodedBytes = 0;
      NCCLCHECK(queryEncodedBound(
          stage.compressor, cocclCompressorOperationCompress, input,
          &encodedBytes));
      if (!framed && encodedBytes > input.bytes) {
        encodedBytes = input.bytes;
      }
      size_t frameStrideBytes = 0;
      size_t capacityBytes = encodedBytes;
      if (framed) {
        NCCLCHECK(planFramedEdge(encodedBytes, input.logicalChunks,
                                 &frameStrideBytes, &capacityBytes));
      }
      *output = {capacityBytes, capacityBytes, ncclInt8, outputChunks,
                 stage.compressor,
                 framed, frameStrideBytes};
      break;
    }
    case cocclPipelineStageAllToAll:
    case cocclPipelineStagePack:
    case cocclPipelineStageUnpack:
      *output = input;
      output->logicalChunks = outputChunks;
      break;
    case cocclPipelineStageSendRecv:
      if (stage.direction == cocclPipelineSend) {
        *output = input;
      } else {
        size_t encodedBytes = 0;
        NCCLCHECK(queryEncodedBound(
            stage.compressor, cocclCompressorOperationCompress, input,
            &encodedBytes));
        if (encodedBytes > input.bytes) encodedBytes = input.bytes;
        size_t frameStrideBytes = 0;
        size_t capacityBytes = 0;
        NCCLCHECK(planFramedEdge(encodedBytes, outputChunks,
                                 &frameStrideBytes, &capacityBytes));
        *output = {capacityBytes, capacityBytes, ncclInt8, outputChunks,
                   stage.compressor, true, frameStrideBytes};
      }
      break;
    case cocclPipelineStageAllGather:
      if (!cocclPipelineCheckedMultiply(
              input.bytes, (size_t)stage.comm->nRanks, &output->bytes) ||
          !cocclPipelineCheckedMultiply(
              input.totalElements, (size_t)stage.comm->nRanks,
              &output->totalElements)) {
        return ncclInvalidArgument;
      }
      output->datatype = input.datatype;
      output->logicalChunks = outputChunks;
      output->compressor = input.compressor;
      output->framed = input.framed;
      output->frameStrideBytes = input.frameStrideBytes;
      break;
    case cocclPipelineStageDecompReduceComp: {
      cocclPipelinePlannedEdge rawOutput = {};
      NCCLCHECK(planRawEdge(context, outputChunks, &rawOutput));
      size_t genericBytes = 0;
      NCCLCHECK(queryEncodedBound(
          stage.compressor, cocclCompressorOperationCompress, rawOutput,
          &genericBytes));
      size_t plannedBytes = genericBytes < rawOutput.bytes
          ? genericBytes : rawOutput.bytes;

      if (cocclCompressorDescriptor(input.compressor) ==
              cocclCompressorDescriptor(stage.compressor) &&
          cocclCompressorSupports(
              stage.compressor,
              cocclCompressorCapabilityDecompressReduceCompress)) {
        size_t fusedBytes = 0;
        NCCLCHECK(queryEncodedBound(
            stage.compressor,
            cocclCompressorOperationDecompressReduceCompress,
            rawOutput, &fusedBytes));
        if (fusedBytes <= rawOutput.bytes && fusedBytes > plannedBytes) {
          plannedBytes = fusedBytes;
        }
      }
      const bool framed = cocclCompressorSupports(
          stage.compressor, cocclCompressorCapabilityFramed);
      size_t frameStrideBytes = 0;
      size_t capacityBytes = plannedBytes;
      if (framed) {
        NCCLCHECK(planFramedEdge(genericBytes, rawOutput.logicalChunks,
                                 &frameStrideBytes, &capacityBytes));
        plannedBytes = capacityBytes;
      }
      *output = {plannedBytes, plannedBytes, ncclInt8, outputChunks,
                 stage.compressor,
                 framed, frameStrideBytes};
      break;
    }
    case cocclPipelineStageDecompressReduce:
    case cocclPipelineStageDecompress:
    case cocclPipelineStageReduceScatter:
      NCCLCHECK(planRawEdge(context, outputChunks, output));
      break;
  }
  return ncclSuccess;
}

ncclResult_t buildLogicalPlan(
    const cocclPipelineContext* context,
    const size_t stageChunks[kCocclPipelineExplicitStages],
    const cocclPipelineSliceShape& slice, cocclPipelinePlan* plan) {
  cocclPipelineContext planning = *context;
  planning.stageContext.rawSliceCount = slice.elementCount;
  planning.stageContext.rawSliceBytes = slice.bytes;

  *plan = {};
  plan->inputStagingTemp = -1;
  plan->outputStagingTemp = -1;
  for (int stage = 0; stage < kCocclPipelineExplicitStages; ++stage) {
    plan->stageOutputTemp[stage] = -1;
  }

  cocclPipelinePlannedEdge edge = {};
  NCCLCHECK(planRawEdge(&planning, context->spec->inputChunks, &edge));
  if (context->spec->inputChunks > 1 &&
      (context->depth > 1 || context->stageContext.inputLayout ==
                                 cocclPipelineInputHierarchicalSwizzle)) {
    NCCLCHECK(addTemp(plan, cocclPipelineTempInputStaging, edge,
                      &plan->inputStagingTemp));
  }

  for (int stage = 0; stage < context->spec->stageCount; ++stage) {
    cocclPipelinePlannedEdge output = {};
    NCCLCHECK(planStageOutput(&planning, context->spec->stages[stage],
                              stageChunks[stage], edge, &output));
    if (context->spec->stages[stage].kind ==
            cocclPipelineStageCompress &&
        stage + 1 < context->spec->stageCount &&
        context->spec->stages[stage + 1].kind ==
            cocclPipelineStageSendRecv) {
      output.framed = true;
      output.frameStrideBytes = output.bytes;
    }
    // Framed outputs reserve the full slot span the planner used for
    // frameStrideBytes, so the last frame always fits.
    if (output.framed && output.frameStrideBytes > 0) {
      size_t slotSpan = 0;
      if (!cocclPipelineCheckedMultiply(output.frameStrideBytes,
                                        output.logicalChunks, &slotSpan) ||
          output.bytes < slotSpan) {
        return ncclInvalidArgument;
      }
    }
    plan->stageOutputCapacityBytes[stage] = output.bytes;
    const bool finalStage = stage + 1 == context->spec->stageCount;
    // Permuted multi-chunk outputs stage the single batched decode in
    // outputStagingTemp and let the trailing Unpack stage scatter all chunks
    // to their owner positions with one GPU kernel. chunks == 1 needs no
    // permutation, so a depth-1 final stage decodes straight into the caller's
    // output without a staging temp.
    const bool singleChunkFinal =
        finalStage && context->depth == 1 && output.logicalChunks == 1;
    if (finalStage) {
      if (!singleChunkFinal &&
          (context->spec->outputLayout != cocclPipelineOutputContiguous ||
           (context->depth > 1 && output.logicalChunks > 1))) {
        NCCLCHECK(addTemp(plan, cocclPipelineTempOutputStaging,
                          output, &plan->outputStagingTemp));
        plan->stageOutputTemp[stage] = plan->outputStagingTemp;
      }
    } else {
      NCCLCHECK(addTemp(plan, outputRole(context->spec->stages[stage].kind),
                        output, &plan->stageOutputTemp[stage]));
    }
    edge = output;
  }
  plan->finalChunks = edge.logicalChunks;
  return ncclSuccess;
}

void mergeLogicalPlan(const cocclPipelinePlan& source,
                      cocclPipelinePlan* target) {
  for (int stage = 0; stage < kCocclPipelineExplicitStages; ++stage) {
    if (source.stageOutputCapacityBytes[stage] >
        target->stageOutputCapacityBytes[stage]) {
      target->stageOutputCapacityBytes[stage] =
          source.stageOutputCapacityBytes[stage];
    }
  }
  for (int temp = 0; temp < target->tempCount; ++temp) {
    if (source.temps[temp].payloadBytes > target->temps[temp].payloadBytes) {
      target->temps[temp] = source.temps[temp];
    }
  }
}

}  // namespace

ncclResult_t cocclPlanPipelineWorkspace(cocclPipelinePlan* plan,
                                        int ringSlots) {
  if (ringSlots < 1 || ringSlots > kCocclMaxRingSlots) {
    return ncclInvalidArgument;
  }
  cocclPipelinePlan unified = {};
  cocclPipelinePlan split = {};
  const bool unifiedValid =
      buildUnifiedWorkspace(*plan, ringSlots, &unified);
  const bool splitValid = buildSplitWorkspace(*plan, ringSlots, &split);
  if (!unifiedValid && !splitValid) return ncclInvalidArgument;
  *plan = splitValid && (!unifiedValid || split.totalBytes < unified.totalBytes)
      ? split : unified;
  return ncclSuccess;
}

ncclResult_t cocclPipelineUserBuffersRequireSerial(
    const void* input, size_t inputChunks, void* output, size_t outputChunks,
    size_t rawChunkBytes, int rank,
    cocclPipelineInPlaceLayout inPlaceLayout, bool* requireSerial) {
  size_t inputBytes = 0;
  size_t outputBytes = 0;
  if (!cocclPipelineCheckedMultiply(rawChunkBytes, inputChunks, &inputBytes) ||
      !cocclPipelineCheckedMultiply(rawChunkBytes, outputChunks,
                                    &outputBytes)) {
    return ncclInvalidArgument;
  }

  const uintptr_t inputBegin = reinterpret_cast<uintptr_t>(input);
  const uintptr_t outputBegin = reinterpret_cast<uintptr_t>(output);
  if (inputBytes > UINTPTR_MAX - inputBegin ||
      outputBytes > UINTPTR_MAX - outputBegin) {
    return ncclInvalidArgument;
  }
  const uintptr_t inputEnd = inputBegin + inputBytes;
  const uintptr_t outputEnd = outputBegin + outputBytes;
  if (inputBegin >= outputEnd || outputBegin >= inputEnd) {
    *requireSerial = false;
    return ncclSuccess;
  }

  bool matches = false;
  switch (inPlaceLayout) {
    case cocclPipelineInPlaceNone:
      break;
    case cocclPipelineInPlaceSameBuffer:
      // Each slice reads and writes disjoint chunk ranges of the user buffer;
      // within a slice Pack/Compress run before Unpack/Decompress on the two
      // streams, so multiple in-place slices are safe to overlap.
      matches = inputChunks == outputChunks && inputBegin == outputBegin;
      break;
    case cocclPipelineInPlaceInputRankChunk:
    case cocclPipelineInPlaceOutputRankChunk: {
      const size_t availableChunks =
          inPlaceLayout == cocclPipelineInPlaceInputRankChunk
          ? outputChunks : inputChunks;
      size_t rankOffset = 0;
      if (rank < 0 || (size_t)rank >= availableChunks ||
          !cocclPipelineCheckedMultiply(rawChunkBytes, (size_t)rank,
                                        &rankOffset)) {
        return ncclInvalidArgument;
      }
      if (inPlaceLayout == cocclPipelineInPlaceInputRankChunk) {
        if (rankOffset > UINTPTR_MAX - outputBegin) {
          return ncclInvalidArgument;
        }
        matches = inputChunks == 1 &&
            inputBegin == outputBegin + rankOffset;
      } else {
        if (rankOffset > UINTPTR_MAX - inputBegin) {
          return ncclInvalidArgument;
        }
        matches = outputChunks == 1 &&
            outputBegin == inputBegin + rankOffset;
      }
      break;
    }
  }
  *requireSerial = !matches;
  return ncclSuccess;
}

namespace {

int resolveRingSlots(const cocclPipelineSpec* spec, int numSlices) {
  if (numSlices <= 1) return 1;
  int slots = 0;
  if (spec->ringSlots > 0) {
    slots = spec->ringSlots;
  } else {
    slots = cocclGetConfig().pipeline.ringSlots;
    const char* env = getenv("COCCL_PIPELINE_RING_SLOTS");
    if (env != nullptr && env[0] != '\0') {
      char* end = nullptr;
      errno = 0;
      const long parsed = strtol(env, &end, 10);
      if (errno == 0 && end != env && *end == '\0' &&
          parsed >= kCocclMinPipelineRingSlots &&
          parsed <= kCocclMaxPipelineRingSlots) {
        slots = (int)parsed;
      } else {
        WARN("COCCL_PIPELINE_RING_SLOTS=%s is invalid; using pipeline config "
             "ring_slots=%d", env, slots);
      }
    }
  }
  if (slots < kCocclMinPipelineRingSlots) slots = kCocclMinPipelineRingSlots;
  if (slots > kCocclMaxPipelineRingSlots) slots = kCocclMaxPipelineRingSlots;
  if (slots > numSlices) slots = numSlices;
  return slots;
}

}  // namespace

ncclResult_t cocclPipelineStageOutputChunks(
    const cocclPipelineStage& stage, size_t inputChunks,
    size_t* outputChunks) {
  switch (stage.kind) {
    case cocclPipelineStageCompress:
    case cocclPipelineStageAllToAll:
    case cocclPipelineStageDecompress:
    case cocclPipelineStagePack:
    case cocclPipelineStageUnpack:
    case cocclPipelineStageSendRecv:
      *outputChunks = inputChunks;
      return ncclSuccess;
    case cocclPipelineStageAllGather:
      if (!cocclPipelineCheckedMultiply(
              inputChunks, (size_t)stage.comm->nRanks, outputChunks)) {
        return ncclInvalidArgument;
      }
      return ncclSuccess;
    case cocclPipelineStageDecompReduceComp:
    case cocclPipelineStageDecompressReduce:
      if (stage.reduceChunks == 0 ||
          inputChunks % stage.reduceChunks != 0) {
        return ncclInvalidArgument;
      }
      *outputChunks = inputChunks / stage.reduceChunks;
      return ncclSuccess;
    case cocclPipelineStageReduceScatter:
      *outputChunks = inputChunks / (size_t)stage.comm->nRanks;
      return ncclSuccess;
  }
  __builtin_unreachable();
}

static ncclResult_t preparePipeline(const cocclPipelineSpec* spec,
                                    int requestedDepth,
                                    size_t targetSliceBytes,
                                    int maxDepth,
                                    cocclPipelineContext* context) {
  if (spec == nullptr || context == nullptr || spec->input == nullptr ||
      spec->output == nullptr || spec->ownerComm == nullptr ||
      spec->rawChunkCount == 0 || spec->inputChunks == 0 ||
      spec->stages == nullptr || spec->stageCount <= 0 ||
      spec->stageCount > kCocclPipelineExplicitStages) {
    return ncclInvalidArgument;
  }

  const int typeBytes = ncclTypeSize(spec->datatype);
  if (typeBytes <= 0) return ncclInvalidArgument;

  *context = {};
  context->spec = spec;
  if (!cocclPipelineCheckedMultiply(
          spec->rawChunkCount, (size_t)typeBytes,
          &context->stageContext.rawChunkBytes)) {
    return ncclInvalidArgument;
  }

  context->depth = requestedDepth > 1 ? requestedDepth : 1;
  if (targetSliceBytes != 0) {
    size_t totalBytes = 0;
    if (!cocclPipelineCheckedMultiply(
            context->stageContext.rawChunkBytes, spec->inputChunks,
            &totalBytes)) {
      return ncclInvalidArgument;
    }
    context->depth = (int)std::min<size_t>(
        (size_t)maxDepth,
        totalBytes / targetSliceBytes +
            (totalBytes % targetSliceBytes != 0));
  } else if (context->depth > kCocclPipelineMaxDepth) {
    context->depth = 1;
  }
  if (spec->rawChunkCount < (size_t)context->depth) {
    context->depth = (int)spec->rawChunkCount;
  }
  if (context->depth < 1) context->depth = 1;

  size_t stageChunks[kCocclPipelineExplicitStages] = {};
  size_t chunks = spec->inputChunks;
  for (int stage = 0; stage < spec->stageCount; ++stage) {
    NCCLCHECK(cocclPipelineStageOutputChunks(
        spec->stages[stage], chunks, &stageChunks[stage]));
    chunks = stageChunks[stage];
  }
  bool requireSerial = false;
  NCCLCHECK(cocclPipelineUserBuffersRequireSerial(
      spec->input, spec->inputChunks, spec->output, chunks,
      context->stageContext.rawChunkBytes, spec->ownerComm->rank,
      spec->inPlaceLayout, &requireSerial));
  if (requireSerial) context->depth = 1;

  const size_t alignmentElements =
      kCocclPipelineSliceAlignment / (size_t)typeBytes;
  size_t regularSliceCount = spec->rawChunkCount;
  if (context->depth > 1 && targetSliceBytes != 0) {
    regularSliceCount = targetSliceBytes / spec->inputChunks /
        (size_t)typeBytes;
    regularSliceCount = regularSliceCount / alignmentElements *
        alignmentElements;
    if (regularSliceCount == 0) regularSliceCount = alignmentElements;
    size_t derivedDepth = spec->rawChunkCount / regularSliceCount +
        (spec->rawChunkCount % regularSliceCount != 0);
    if (derivedDepth > (size_t)context->depth) {
      regularSliceCount = spec->rawChunkCount / (size_t)context->depth +
          (spec->rawChunkCount % (size_t)context->depth != 0);
      regularSliceCount =
          (regularSliceCount + alignmentElements - 1) /
          alignmentElements * alignmentElements;
      derivedDepth = spec->rawChunkCount / regularSliceCount +
          (spec->rawChunkCount % regularSliceCount != 0);
    }
    context->depth = (int)derivedDepth;
  } else if (context->depth > 1) {
    regularSliceCount = spec->rawChunkCount / (size_t)context->depth;
    regularSliceCount =
        regularSliceCount / alignmentElements * alignmentElements;
    if (regularSliceCount == 0) {
      context->depth = 1;
      regularSliceCount = spec->rawChunkCount;
    }
  }

  for (int slice = 0; slice < context->depth; ++slice) {
    cocclPipelineSliceShape& shape = context->slices[slice];
    shape.elementOffset = (size_t)slice * regularSliceCount;
    shape.elementCount = slice + 1 == context->depth
        ? spec->rawChunkCount - shape.elementOffset
        : regularSliceCount;
    if (!cocclPipelineCheckedMultiply(
            shape.elementOffset, (size_t)typeBytes, &shape.byteOffset) ||
        !cocclPipelineCheckedMultiply(
            shape.elementCount, (size_t)typeBytes, &shape.bytes)) {
      return ncclInvalidArgument;
    }
    if (shape.elementCount > context->maxSliceCount) {
      context->maxSliceCount = shape.elementCount;
      context->maxSliceBytes = shape.bytes;
    }
  }
  context->ringSlots = resolveRingSlots(spec, context->depth);
  context->stageContext.rawSliceCount = context->maxSliceCount;
  context->stageContext.rawSliceBytes = context->maxSliceBytes;
  context->stageContext.rawDatatype = spec->datatype;
  context->stageContext.ownerComm = spec->ownerComm;
  context->stageContext.frameResources = nullptr;
  context->stageContext.inputLayout =
      spec->inputLayout == cocclPipelineInputHierarchicalSwizzle &&
          !(spec->stages[0].kind == cocclPipelineStageCompress &&
            cocclCompressorSupports(
              spec->stages[0].compressor,
              cocclCompressorCapabilityFusedHierarchicalSwizzle)
          )
      ? cocclPipelineInputHierarchicalSwizzle
      : cocclPipelineInputContiguous;
  context->stageContext.outputLayout = spec->outputLayout;
  context->stageContext.nNodes = 1;
  context->stageContext.ranksPerNode = 1;
  context->stageContext.inputChunkPosition = spec->inputChunkPosition;
  context->stageContext.outputChunkOwner = spec->outputChunkOwner;
  context->stageContext.pipelineSpec = spec;
  context->stageContext.agTransport = spec->agTransport;
  // Only compressed AllGather legs take part in the wire-slot agreement. A
  // cross-leg mixed plan (e.g. compressed inter AG followed by a mid-plan
  // Decompress and a raw intra AG) has one compressed AG leg: the inter leg
  // must not force an ownerComm-wide MAX that belongs to a shared compressed
  // slot across multiple AG legs.
  bool stageEncoded = false;
  int compressedAllGatherStages = 0;
  for (int stage = 0; stage < spec->stageCount; ++stage) {
    switch (spec->stages[stage].kind) {
      case cocclPipelineStageCompress:
      case cocclPipelineStageDecompReduceComp:
        stageEncoded = true;
        break;
      case cocclPipelineStageDecompress:
      case cocclPipelineStageDecompressReduce:
      case cocclPipelineStageReduceScatter:
        stageEncoded = false;
        break;
      case cocclPipelineStageAllGather:
        if (stageEncoded) ++compressedAllGatherStages;
        break;
      default:
        break;
    }
  }
  context->stageContext.multiAllGatherStages = compressedAllGatherStages > 1;
  if (context->stageContext.inputLayout ==
          cocclPipelineInputHierarchicalSwizzle ||
      context->stageContext.outputLayout ==
          cocclPipelineOutputHierarchicalAllGather) {
    context->stageContext.ranksPerNode = spec->ownerComm->localRanks;
    context->stageContext.nNodes =
        spec->ownerComm->nRanks / spec->ownerComm->localRanks;
  }

  cocclPipelinePlan regular = {};
  cocclPipelinePlan tail = {};
  NCCLCHECK(buildLogicalPlan(
      context, stageChunks, context->slices[0], &regular));
  if (context->slices[context->depth - 1].elementCount !=
      context->slices[0].elementCount) {
    NCCLCHECK(buildLogicalPlan(
        context, stageChunks, context->slices[context->depth - 1], &tail));
    context->plan = regular;
    mergeLogicalPlan(tail, &context->plan);
  } else {
    tail = regular;
    context->plan = regular;
  }
  for (int slice = 0; slice < context->depth; ++slice) {
    const cocclPipelinePlan& slicePlan = slice + 1 == context->depth
        ? tail : regular;
    for (int stage = 0; stage < spec->stageCount; ++stage) {
      context->sliceStageOutputBytes[slice][stage] =
          slicePlan.stageOutputCapacityBytes[stage];
      const int tempIndex = slicePlan.stageOutputTemp[stage];
      context->sliceStageFrameStrideBytes[slice][stage] = tempIndex < 0
          ? 0 : slicePlan.temps[tempIndex].frameStrideBytes;
    }
  }
  return cocclPlanPipelineWorkspace(&context->plan, context->ringSlots);
}

ncclResult_t cocclPreparePipeline(const cocclPipelineSpec* spec,
                                  int requestedDepth,
                                  cocclPipelineContext* context) {
  return preparePipeline(
      spec, requestedDepth, 0, kCocclPipelineMaxDepth, context);
}

ncclResult_t cocclPreparePipelineForSlice(
    const cocclPipelineSpec* spec, size_t targetSliceBytes, int maxDepth,
    cocclPipelineContext* context) {
  return preparePipeline(spec, 1, targetSliceBytes, maxDepth, context);
}
