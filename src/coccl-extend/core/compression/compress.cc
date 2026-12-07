#include "core/compression/compress.h"

#include "comm.h"
#include "debug.h"
#include "core/compression/reduce_extend.h"
#include "core/memory/coccl_buffer_management.h"

#include <stdlib.h>
#include <string.h>
#include <unistd.h>

namespace {

// P6: decode the framed input one frame at a time and accumulate into the
// destination instead of materialising originalElements * reduceChunks of
// scratch. The loop only runs on the shapes the in-tree codecs already accept
// frame-by-frame (framed input, ncclFloat32) and reproduces the old reducing
// order exactly: frame 0 is decoded straight into the destination chunk and
// every later frame is added in index order, like reduceChunk's `sum +=`
// loop. COCCL_P6_FULL_SCRATCH=1 forces the original full-workspace path.
bool p6FullScratch() {
  const char* value = getenv("COCCL_P6_FULL_SCRATCH");
  return value != nullptr && *value != '\0' && strcmp(value, "0") != 0;
}

bool p6LoopEligible(const cocclCompressorView& input, size_t reduceChunks,
                    ncclDataType_t datatype) {
  if (p6FullScratch()) return false;
  if (input.frameMetadata == nullptr || input.frameStrideBytes == 0) {
    return false;
  }
  if (datatype != ncclFloat32) return false;
  if (input.chunks == 0 || reduceChunks == 0) return false;
  return input.chunks % reduceChunks == 0;
}

// The full-workspace path decodes every frame into one linear buffer and lets
// reduceChunk sum `reduceChunks` contiguous rows of `originalElements` floats.
// A row is therefore one peer's whole output, i.e. the frame layout is
// peer-major: output chunk o takes frames {o, o + groups, o + 2*groups, ...},
// where groups = input.chunks / reduceChunks. The loop must reproduce exactly
// that arithmetic order (k ascending), or the sums would be partitioned
// differently (only coinciding when groups == reduceChunks).
size_t p6FrameIndex(size_t group, size_t k, size_t groups) {
  return group + k * groups;
}

// Decode frame `chunk` of a framed stream into `dst` (chunkElements floats).
ncclResult_t decodeFrameInto(void* compressor, const cocclCompressorView& input,
                             size_t chunk, void* dst, size_t chunkElements,
                             cudaStream_t stream) {
  const size_t chunkBytes = chunkElements * sizeof(float);
  const size_t stride = input.frameStrideBytes;
  cocclCompressorView frame = {
      static_cast<char*>(input.data) + chunk * stride,
      stride, stride, stride, 1, input.datatype,
      input.frameMetadata + chunk, stride};
  cocclCompressorView decoded = {
      dst, chunkBytes, chunkBytes, chunkElements, 1, ncclFloat32, nullptr, 0};
  return ncclDecompress(compressor, frame, &decoded, stream);
}

ncclResult_t accumulateFloat(void* dst, const void* src, size_t elements,
                             cudaStream_t stream) {
  return ncclReductionColl(src, dst, dst, ncclFloat32, ncclSum, elements,
                           stream);
}

}  // namespace

ncclResult_t ncclCompress(
    void* compressor, const cocclCompressorView& input,
    cocclCompressorView* output, int rank, cudaStream_t stream,
    const cocclCompressorScope* scope) {
  return cocclExecuteCompressor(
      compressor, compressor, cocclCompressorOperationCompress, input,
      output, rank, 0, input.datatype, input.elements, stream, scope);
}

ncclResult_t ncclDecompress(
    void* compressor, const cocclCompressorView& input,
    cocclCompressorView* output, cudaStream_t stream,
    const cocclCompressorScope* scope) {
  if (input.datatype == COCCL_COMPRESSOR_RAW_PASSTHROUGH) {
    if (input.bytes > output->capacityBytes) return ncclInvalidUsage;
    CUDACHECK(cudaMemcpyAsync(output->data, input.data, input.bytes,
                              cudaMemcpyDeviceToDevice, stream));
    output->bytes = input.bytes;
    return ncclSuccess;
  }
  return cocclExecuteCompressor(
      compressor, compressor, cocclCompressorOperationDecompress, input,
      output, -1, 0, output->datatype, output->elements, stream, scope);
}

ncclResult_t ncclDecompressReduce(
    void* compressor, ncclComm_t ownerComm,
    const cocclCompressorView& input, cocclCompressorView* output,
    size_t reduceChunks, cudaStream_t stream) {
  if (input.frameMetadata == nullptr &&
      input.datatype != COCCL_COMPRESSOR_RAW_PASSTHROUGH &&
      cocclCompressorSupports(
          compressor, cocclCompressorCapabilityDecompressReduce)) {
    return cocclExecuteCompressor(
        compressor, compressor,
        cocclCompressorOperationDecompressReduce, input, output, -1,
        reduceChunks, output->datatype, output->elements, stream);
  }

  const size_t decompressedElements = output->elements * reduceChunks;
  const size_t decompressedBytes =
      decompressedElements * (size_t)ncclTypeSize(output->datatype);
  if (p6LoopEligible(input, reduceChunks, output->datatype) &&
      decompressedElements % input.chunks == 0) {
    const size_t chunkElements = decompressedElements / input.chunks;
    const size_t groups = input.chunks / reduceChunks;
    if (output->elements == chunkElements * groups) {
      cocclBufferHandle scratch = {};
      ncclResult_t loopResult = ncclSuccess;
      if (reduceChunks > 1) {
        loopResult = cocclGetUnregisteredBuffer(
            ownerComm, chunkElements * (size_t)ncclTypeSize(output->datatype),
            stream, &scratch);
      }
      float* dst = static_cast<float*>(output->data);
      for (size_t group = 0;
           loopResult == ncclSuccess && group < groups; ++group) {
        for (size_t k = 0; k < reduceChunks; ++k) {
          float* chunkDst = dst + group * chunkElements;
          void* target = (k == 0) ? static_cast<void*>(chunkDst) : scratch.ptr;
          loopResult = decodeFrameInto(
              compressor, input, p6FrameIndex(group, k, groups), target,
              chunkElements, stream);
          if (loopResult != ncclSuccess) break;
          if (k != 0) {
            loopResult =
                accumulateFloat(chunkDst, scratch.ptr, chunkElements, stream);
          }
        }
      }
      const ncclResult_t loopRelease = cocclReleaseBuffer(&scratch, stream);
      if (loopResult == ncclSuccess && loopRelease == ncclSuccess) {
        output->bytes = output->elements * (size_t)ncclTypeSize(
            output->datatype);
        output->chunks = groups;
        return ncclSuccess;
      }
      // The codec refused the frame-by-frame shape. Rejected calls validate
      // before launching, and the full path below rewrites every output
      // element, so falling through is safe.
    }
  }
  cocclBufferHandle workspace = {};
  ncclResult_t result = cocclGetUnregisteredBuffer(
      ownerComm, decompressedBytes, stream, &workspace);
  if (result == ncclSuccess) {
    cocclCompressorView decompressed = {
        workspace.ptr, workspace.bytes, decompressedBytes,
        decompressedElements, input.chunks, output->datatype, nullptr, 0};
    result = ncclDecompress(compressor, input, &decompressed, stream);
  }
  if (result == ncclSuccess) {
    result = ncclReduceChunk(
        workspace.ptr, output->elements, output->data, output->datatype,
        reduceChunks, stream);
  }
  if (result == ncclSuccess) {
    output->bytes =
        output->elements * (size_t)ncclTypeSize(output->datatype);
    output->chunks = input.chunks / reduceChunks;
  }
  const ncclResult_t releaseResult = cocclReleaseBuffer(&workspace, stream);
  return result == ncclSuccess ? releaseResult : result;
}

ncclResult_t ncclDecompReduceComp(
    void* decoder, void* encoder, ncclComm_t ownerComm,
    const cocclCompressorView& input, cocclCompressorView* output,
    size_t reduceChunks, ncclDataType_t originalDatatype,
    size_t originalElements, cudaStream_t stream) {
  // Deviation from 2.27: 2.27 fuses whenever decoder/encoder share a plugin
  // descriptor and hands the decoder policy to the plugin via inputConfig.
  // Our in-tree codecs (sdp4bit) still decode with `config()` only, so fusing
  // distinct policy instances would decode with the encoder's settings. Keep
  // the pointer-equality gate until the codec-side DRC split is ported.
  if (input.frameMetadata == nullptr &&
      input.datatype != COCCL_COMPRESSOR_RAW_PASSTHROUGH &&
      decoder == encoder &&
      cocclCompressorSupports(
          decoder, cocclCompressorCapabilityDecompressReduceCompress)) {
    const ncclResult_t fused = cocclExecuteCompressor(
        encoder, decoder,
        cocclCompressorOperationDecompressReduceCompress, input, output,
        -1, reduceChunks, originalDatatype, originalElements, stream);
    if (fused != ncclInvalidUsage) return fused;
  }

  const size_t decompressedElements = originalElements * reduceChunks;
  const size_t decompressedBytes =
      decompressedElements * (size_t)ncclTypeSize(originalDatatype);
  const size_t reducedBytes =
      originalElements * (size_t)ncclTypeSize(originalDatatype);
  if (p6LoopEligible(input, reduceChunks, originalDatatype) &&
      decompressedElements % input.chunks == 0) {
    const size_t chunkElements = decompressedElements / input.chunks;
    const size_t groups = input.chunks / reduceChunks;
    if (originalElements == chunkElements * groups) {
      cocclBufferHandle reduced = {};
      ncclResult_t loopResult = cocclGetUnregisteredBuffer(
          ownerComm, reducedBytes, stream, &reduced);
      cocclBufferHandle scratch = {};
      if (loopResult == ncclSuccess && reduceChunks > 1) {
        loopResult = cocclGetUnregisteredBuffer(
            ownerComm, chunkElements * (size_t)ncclTypeSize(originalDatatype),
            stream, &scratch);
      }
      float* dst = static_cast<float*>(reduced.ptr);
      for (size_t group = 0;
           loopResult == ncclSuccess && group < groups; ++group) {
        for (size_t k = 0; k < reduceChunks; ++k) {
          float* chunkDst = dst + group * chunkElements;
          void* target = (k == 0) ? static_cast<void*>(chunkDst) : scratch.ptr;
          loopResult = decodeFrameInto(
              decoder, input, p6FrameIndex(group, k, groups), target,
              chunkElements, stream);
          if (loopResult != ncclSuccess) break;
          if (k != 0) {
            loopResult =
                accumulateFloat(chunkDst, scratch.ptr, chunkElements, stream);
          }
        }
      }
      if (loopResult == ncclSuccess) {
        const cocclCompressorView reducedView = {
            reduced.ptr, reducedBytes, reducedBytes, originalElements, groups,
            originalDatatype, nullptr, 0};
        loopResult = ncclCompress(
            encoder, reducedView, output, ownerComm->rank, stream);
      }
      const ncclResult_t scratchRelease =
          cocclReleaseBuffer(&scratch, stream);
      const ncclResult_t reducedRelease =
          cocclReleaseBuffer(&reduced, stream);
      if (loopResult == ncclSuccess && scratchRelease == ncclSuccess &&
          reducedRelease == ncclSuccess) {
        return ncclSuccess;
      }
      // Fall through to the full-workspace path; see ncclDecompressReduce.
    }
  }
  cocclBufferHandle workspace = {};
  ncclResult_t result = cocclGetUnregisteredBuffer(
      ownerComm, decompressedBytes, stream, &workspace);
  if (result == ncclSuccess) {
    cocclCompressorView decompressed = {
        workspace.ptr, workspace.bytes, decompressedBytes,
        decompressedElements, input.chunks, originalDatatype, nullptr, 0};
    result = ncclDecompress(decoder, input, &decompressed, stream);
  }
  if (result == ncclSuccess) {
    result = ncclReduceChunk(
        workspace.ptr, originalElements, workspace.ptr, originalDatatype,
        reduceChunks, stream);
  }
  if (result == ncclSuccess) {
    const cocclCompressorView reduced = {
        workspace.ptr, reducedBytes, reducedBytes, originalElements,
        input.chunks / reduceChunks, originalDatatype, nullptr, 0};
    result = ncclCompress(
        encoder, reduced, output, ownerComm->rank, stream);
  }
  const ncclResult_t releaseResult = cocclReleaseBuffer(&workspace, stream);
  return result == ncclSuccess ? releaseResult : result;
}
