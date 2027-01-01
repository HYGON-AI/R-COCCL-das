#ifndef COCCL_PIPELINE_LAYOUT_H_
#define COCCL_PIPELINE_LAYOUT_H_

#include <stddef.h>

#include "core/pipeline/coccl_pipeline.h"
#include "nccl.h"

// Small host<->device control transfers (frame metadata, pipeline plans) must
// not use the copy engine directly on a VMM range: on DTK 26.04 the CE keeps a
// stale translation for ranges that were unmapped and remapped (D2H reads and
// H2D writes reach the previous physical pages while kernels see the new
// ones). These helpers bounce the transfer through a plain cudaMalloc scratch
// with a kernel copy, which always sees the live mapping. Both are async on
// `stream`; the host side is valid once the stream is synchronized.
constexpr int kCocclSafeCopyMaxSlots = 16;

// Per-slot safe-copy entry points used by the rolling dual-stream pipeline.
// Bounce device scratch and pinned host bounce memory are isolated by
// (device, stream, slot), so metadata copies from different slots can overlap
// without clobbering each other. The non-slot entry points delegate to slot 0
// for legacy direct SendRecv/batch callers.
ncclResult_t cocclCopyHostToDeviceSafe(void* device, const void* host,
                                       size_t bytes, cudaStream_t stream);
ncclResult_t cocclCopyDeviceToHostSafe(void* host, const void* device,
                                       size_t bytes, cudaStream_t stream);
ncclResult_t cocclCopyHostToDeviceSafeSlot(void* device, const void* host,
                                           size_t bytes, cudaStream_t stream,
                                           int slot);
ncclResult_t cocclCopyDeviceToHostSafeSlot(void* host, const void* device,
                                           size_t bytes, cudaStream_t stream,
                                           int slot);

// Expands frameCount tightly packed frames (each copyBytes bytes at
// source + frame * sourcePitchBytes) into destination slots of
// destinationPitchBytes. One GPU kernel launch for the whole batch.
ncclResult_t cocclLaunchExpandFrames(const void* source,
                                     size_t sourcePitchBytes,
                                     void* destination,
                                     size_t destinationPitchBytes,
                                     size_t copyBytes, size_t frameCount,
                                     cudaStream_t stream);

// Packs one slice from rank-major pitched chunks into one contiguous edge.
// chunkPosition, when non-null, is a device-readable table giving the
// destination slot of each source chunk (the topology-derived layout). It
// overrides the (sourceChunk % ranksPerNode) * nNodes + sourceChunk /
// ranksPerNode arithmetic, which is only correct for a node-major rank mapping.
ncclResult_t cocclLaunchPackSlice(const void* source,
                                  size_t sourcePitchBytes, void* destination,
                                  size_t sliceBytes, size_t chunkCount,
                                  cocclPipelineInputLayout inputLayout,
                                  int nNodes, int ranksPerNode,
                                  const int* chunkPosition,
                                  cudaStream_t stream);

// Scatters one contiguous edge back into the same slice of each rank chunk.
// chunkOwner, when non-null, is a device-readable table giving, for each
// source slot, the chunk it must be scattered to (same caveat as above).
ncclResult_t cocclLaunchUnpackSlice(const void* source, void* destination,
                                    size_t destinationPitchBytes,
                                    size_t sliceBytes, size_t chunkCount,
                                    cocclPipelineOutputLayout outputLayout,
                                    int nNodes, int ranksPerNode,
                                    const int* chunkOwner,
                                    cudaStream_t stream);

#endif
